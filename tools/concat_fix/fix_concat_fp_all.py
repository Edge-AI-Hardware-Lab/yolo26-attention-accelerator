#!/usr/bin/env python3
# fix_concat_fp_all.py -- Sets the fix point of the producers of large requantizing concat inputs to the concat's own fix point in a quantized *_int.xmodel.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: python fix_concat_fp_all.py <in_int.xmodel> <out_int.xmodel> --min_bytes N [--dry]
"""
import argparse
import sys

import xir

import cfx_lib as L

RESIZE = {"upsample", "resize", "upsample-fix", "resize-fix"}

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--min_bytes", type=int, required=True)
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()

g = xir.Graph.deserialize(a.src)
ops = {o.get_name(): o for o in g.toposort()}
before = L.analyze(g)
sel = [c for c in before if c["mismatch"] and c["requant_bytes"] > a.min_bytes]
print("FIXALL %s: concats %d, mismatches %d, selected (> %d B) %d" % (
    a.src, len(before), sum(c["mismatch"] for c in before), a.min_bytes, len(sel)))
changes, why, refuse = {}, {}, []


def want(fname, fp, reason):
    if fname in changes and changes[fname] != fp:
        refuse.append("AMBIGUOUS %s asked %d by %s and %d by %s" % (fname, changes[fname], why[fname], fp, reason))
        return
    changes[fname] = fp
    why[fname] = reason


for c in sel:
    if c["ambiguous_out"]:
        refuse.append("CONCAT_OUT_AMBIGUOUS %s out fps %s" % (c["name"], c["out_fps"]))
        continue
    for i in c["ins"]:
        if not i["mismatch"]:
            continue
        if i["fix"] is None:
            refuse.append("SEGMENT_INPUT %s (%s) feeds %s at fp %d, concat fp %d" % (i["src"], i["src_type"], c["name"], i["fp"], c["out_fp"]))
            continue
        f = ops[i["fix"]]
        up = L.upstream_of_fix(f)
        if up is None or up.get_type() == "data":
            refuse.append("SEGMENT_INPUT %s (quantizes the segment input %s) feeds %s" % (f.get_name(), up.get_name() if up else None, c["name"]))
            continue
        if L.reaches_output(f):
            refuse.append("INTERFACE %s leaves the segment (output / attention tap), feeds %s" % (f.get_name(), c["name"]))
            continue
        want(f.get_name(), c["out_fp"], c["name"])

if refuse:
    for r in refuse:
        print("FIXALL_REFUSE", r)
    sys.exit(3)

old = {}
for n, fp in sorted(changes.items()):
    o = ops[n]
    old[n] = int(o.get_attr("fix_point"))
    if old[n] == fp:
        continue
    o.set_attr("fix_point", fp)
    up = L.upstream_of_fix(o)
    print("FIXALL_CHANGE %s fix_point %d -> %d  (quantizes %s %s; for %s; dims %s)" % (
        n, old[n], fp, up.get_type(), up.get_name()[-60:], why[n][-70:], list(o.get_output_tensor().dims)))

after = L.analyze(g)
bm = {c["name"] for c in before if c["mismatch"]}
am = {c["name"]: c for c in after if c["mismatch"]}
new = sorted(set(am) - bm)
left = [n for n in am if am[n]["requant_bytes"] > a.min_bytes]
for c in after:
    if c["mismatch"]:
        print("FIXALL_LEFT", L.line(c).strip())
if new or left:
    print("FIXALL_FAIL new mismatches %s, selected left %s" % (new, left))
    sys.exit(4)
print("FIXALL_OK changes %d, mismatches before %d after %d, max rq bytes after %d" % (
    sum(1 for n in changes if old[n] != changes[n]), len(bm), len(am), max([c["requant_bytes"] for c in after] or [0])))
if a.dry or not changes:
    print("FIXALL_NOWRITE (dry run or nothing to change)")
    sys.exit(0)
g.serialize(a.dst)
g2 = xir.Graph.deserialize(a.dst)
o2 = {o.get_name(): o for o in g2.toposort()}
for n, fp in changes.items():
    assert int(o2[n].get_attr("fix_point")) == fp, n
print("FIXALL_CHECK reread ok, %d fix ops at the new fix point; written %s" % (len(changes), a.dst))
