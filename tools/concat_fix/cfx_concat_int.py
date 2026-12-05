#!/usr/bin/env python3
# cfx_concat_int.py -- Reports every concat of quantized *_int.xmodel segments with input and output fix points, sizes and the fix ops behind mismatched inputs.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: python cfx_concat_int.py <out.json> <label>=<int.xmodel> [...]
"""
import json
import sys

import xir

import cfx_lib as L

out = {}
for a in sys.argv[2:]:
    lab, p = a.split("=", 1)
    g = xir.Graph.deserialize(p)
    res = L.analyze(g)
    ops = {o.get_name(): o for o in g.toposort()}
    print("=== %s  %s" % (lab, p))
    for c in res:
        print(L.line(c))
        if c["mismatch"]:
            for i in c["ins"]:
                if not i["mismatch"]:
                    continue
                f = ops[i["fix"]]
                up = L.upstream_of_fix(f)
                print("      in fp=%d dims=%s bytes=%d fix=%s" % (i["fp"], i["dims"], i["bytes"], i["fix"]))
                print("         quantizes %s %s ; fix fanout %s ; interface=%s" % (
                    up.get_type() if up else None, (up.get_name()[-60:] if up else ""),
                    [(t, n[-50:]) for t, n in L.fanout_desc(f)], L.reaches_output(f)))
    nm = sum(c["mismatch"] for c in res)
    print("  concats %d mismatches %d max_rq_bytes %d" % (len(res), nm, max([c["requant_bytes"] for c in res] or [0])))
    out[lab] = {"path": p, "concats": res}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("CFX_CONCAT_INT_DONE", len(out))
