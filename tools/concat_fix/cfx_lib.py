#!/usr/bin/env python3
# cfx_lib.py -- Concat fix-point analysis of a quantized xir graph, shared by cfx_concat_int.py and fix_concat_fp_all.py.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
import xir

# resize/upsample (nearest) keep the values and, after compile, the fix point of their input (upsample-fix in_fp ==
# out_fp in every compiled graph we checked), so a concat input that comes through one is quantized by the fix op
# BEFORE it (a walk that stops at the resize misses, for example, the YOLO26n SegB QConcat ML4).
TRANSPARENT = {"strided_slice", "reshape", "identity", "flatten", "squeeze", "resize", "upsample"}


def op_fp(op):
    """Fix point carried by a non-fix op (a quantized segment input `data` op), or None."""
    # has_attr first: a missing xir attribute is a FATAL abort (SIGABRT, rc 134), not a Python exception
    if op.has_attr("fix_point"):
        return int(op.get_attr("fix_point"))
    t = op.get_output_tensor()
    if t.has_attr("fix_point"):
        return int(t.get_attr("fix_point"))
    return None


def prod(d):
    p = 1
    for x in d:
        p *= int(x)
    return p


def src_fix(t):
    """Walk a concat input upstream through value-preserving ops. Returns (fix op or None, first non-transparent op)."""
    op = t.producer
    while op.get_type() in TRANSPARENT:
        op = op.get_input_tensors()[0].producer
    return (op if op.get_type() == "fix" else None), op


def fanout_desc(op):
    return [(c.get_type(), c.get_name()) for c in op.get_fanout_ops()]


def reaches_output(op, depth=0):
    """True if op's value leaves the graph (a leaf op), directly or through transparent ops / identity taps."""
    f = op.get_fanout_ops()
    if not f:
        return True
    if depth > 6:
        return False
    for c in f:
        ty = c.get_type()
        if ty in TRANSPARENT or ty == "fix":
            if reaches_output(c, depth + 1):
                return True
        if ty in ("maxpool2d", "pool") and c.has_attr("kernel") and list(c.get_attr("kernel")) == [1, 1]:
            if reaches_output(c, depth + 1):     # identity MaxPool tap to the attention engine
                return True
    return False


def upstream_of_fix(fix_op):
    """The op that the fix op quantizes and the fix ops one level above it (for resize/upsample chains)."""
    ins = fix_op.get_input_tensors()
    return ins[0].producer if ins else None


def analyze(g):
    """List every concat with input/output fix points. Returns a list of dicts."""
    res = []
    for o in g.toposort():
        if o.get_type() != "concat":
            continue
        outs = [c for c in o.get_fanout_ops() if c.get_type() == "fix"]
        ofps = sorted(set(int(c.get_attr("fix_point")) for c in outs))
        ofp = ofps[0] if len(ofps) == 1 else None
        dims = list(o.get_output_tensor().dims)
        ins = []
        for t in o.get_input_tensors():
            f, first = src_fix(t)
            if f is not None:
                fp = int(f.get_attr("fix_point"))
            elif first.get_type() == "data" and op_fp(first) is not None:
                fp = op_fp(first)        # segment input: its own fix point
            else:
                fp = ofp                 # eltwise add etc.: the compiler gives it the concat fix point
            ins.append({"dims": list(t.dims), "bytes": prod(t.dims[1:]), "fix": f.get_name() if f is not None else None,
                        "fp": fp, "src_type": first.get_type(), "src": first.get_name(),
                        "mismatch": (ofp is not None and fp != ofp)})
        rq = sum(i["bytes"] for i in ins if i["mismatch"])
        res.append({"name": o.get_name(), "dims": dims, "out_fix": [c.get_name() for c in outs], "out_fps": ofps,
                    "out_fp": ofp, "ins": ins, "mismatch": any(i["mismatch"] for i in ins), "requant_bytes": rq,
                    "ambiguous_out": ofp is None})
    return res


def line(c):
    """One printable line per concat, in the style of xm_concat.py plus dims and requantized bytes."""
    return "  concat in_fp=%-16s out_fp=%s %-9s dims=%-20s rq_bytes=%-9d %s" % (
        [i["fp"] for i in c["ins"]], c["out_fp"], "MISMATCH" if c["mismatch"] else "", c["dims"], c["requant_bytes"],
        c["name"][-75:])
