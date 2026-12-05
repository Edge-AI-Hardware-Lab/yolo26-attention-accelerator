#!/usr/bin/env python3
# xm_concat_dims.py -- Lists the concat, eltwise, pool and upsample ops of the DPU subgraph with input and output fix points, output dims and bytes.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: python3 xm_concat_dims.py <xmodel> [...]
"""
import sys
import xir


def fp(t):
    return t.get_attr("fix_point") if t.has_attr("fix_point") else None


for path in sys.argv[1:]:
    g = xir.Graph.deserialize(path)
    dpu = [s for s in g.get_root_subgraph().toposort_child_subgraph()
           if s.has_attr("device") and s.get_attr("device") == "DPU"][0]
    print("=== %s" % path)
    nmis = 0
    for o in dpu.toposort():
        ty = o.get_type()
        if ty in ("concat-fix", "eltwise-fix", "pool-fix", "upsample-fix", "depthwise-conv2d-fix"):
            ins = [fp(t) for t in o.get_input_tensors() if t.producer.get_type() != "const-fix"]
            out = fp(o.get_output_tensor())
            mis = any(i != out for i in ins) if ty == "concat-fix" else False
            nmis += mis
            extra = ""
            if ty == "eltwise-fix" and o.has_attr("nonlinear"):
                extra = " nl=%s" % o.get_attr("nonlinear")
            if ty == "pool-fix":
                extra = " k=%s s=%s" % (o.get_attr("kernel") if o.has_attr("kernel") else "?", o.get_attr("stride") if o.has_attr("stride") else "?")
            dims = list(o.get_output_tensor().dims)
            nb = 1
            for v in dims:
                nb *= v
            print("  %-22s in_fp=%-16s out_fp=%s %s%s %s dims=%s bytes=%d" % (ty, ins, out, "MISMATCH " if mis else "", extra,
                                                       o.get_name()[-60:], dims, nb))
    print("  concat_mismatches %d" % nmis)
