#!/usr/bin/env python3
# cfx_xcheck.py -- Checks that the concat analysis of the quantized graph agrees with the compiled xmodel, concat by concat.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: python cfx_xcheck.py <label> <int.xmodel> <compiled.xmodel> [<label> <int> <compiled> ...]
"""
import sys

import xir

import cfx_lib as L


def compiled_concats(path):
    g = xir.Graph.deserialize(path)
    dpu = [s for s in g.get_root_subgraph().toposort_child_subgraph() if s.has_attr("device") and s.get_attr("device") == "DPU"][0]
    out = {}
    for o in dpu.toposort():
        if o.get_type() == "concat-fix":
            ins = sorted(int(t.get_attr("fix_point")) for t in o.get_input_tensors() if t.producer.get_type() != "const-fix")
            out[o.get_name()] = (ins, int(o.get_output_tensor().get_attr("fix_point")))
    return out


a = sys.argv[1:]
ndiff = 0
for k in range(0, len(a), 3):
    lab, pi, pc = a[k:k + 3]
    ia = {c["name"]: (sorted(i["fp"] for i in c["ins"]), c["out_fp"]) for c in L.analyze(xir.Graph.deserialize(pi))}
    ca = compiled_concats(pc)
    d = 0
    for n in sorted(set(ia) | set(ca)):
        if n in ia and n in ca and ia[n] == ca[n]:
            continue
        # the compiler may rename/merge a concat; report it
        print("  XCHECK_DIFF %s %s int=%s compiled=%s" % (lab, n[-70:], ia.get(n), ca.get(n)))
        d += 1
    print("XCHECK %s int_concats %d compiled_concats %d diff %d %s" % (lab, len(ia), len(ca), d, "AGREE" if d == 0 else "DIFF"))
    ndiff += d
sys.exit(5 if ndiff else 0)
