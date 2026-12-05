#!/usr/bin/env python3
# cfx_eval_patched.py -- Simulates the accuracy cost of a concat fix: the INT8 score of the QAT deployable model with the fix-point changes of fix_concat_fp_all.py applied.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: python cfx_eval_patched.py --cfx_patch <patch.json> <eval_coco.py> <its arguments...>
       patch.json = {"SegA": {"<xir fix op name>": <new fix_point>, ...}, "SegB": {...}}
"""
import glob
import json
import os
import re
import runpy
import sys

assert sys.argv[1] == "--cfx_patch", __doc__
PATCH = json.load(open(sys.argv[2]))
SCRIPT = sys.argv[3]
sys.argv = [SCRIPT] + sys.argv[4:]
print("CFX_PATCH_FILE", PATCH, flush=True)


def norm(s):
    return re.sub(r"[^A-Za-z0-9]", "", s)


def scope_map(pys):
    m2 = {}
    for py in pys:
        for line in open(py):
            m = re.search(r"#(\S+)\((\S+?)\)\s*$", line.rstrip())
            if m:
                m2.setdefault(norm(m.group(1)), set()).add(m.group(2))
    return m2


from pytorch_nndct import QatProcessor  # noqa: E402

_orig = QatProcessor.to_deployable
APPLIED = []


def _patched(self, model, output_dir, *a, **k):
    r = _orig(self, model, output_dir, *a, **k)
    gname = os.path.basename(os.path.normpath(output_dir))
    gname = gname[4:] if gname.startswith("qat_") else gname
    want = PATCH.get(gname, {})
    if not want:
        print("CFX_PATCH none for graph", gname, flush=True)
        return r
    # to_deployable has written quant_info.json but not yet <graph>.py (deployable_model writes it), so the names
    # come from the original export (PATCH["_pyref"][graph]); _deploy_check() confirms them on the new <graph>.py.
    pys = glob.glob(os.path.join(output_dir, "*.py")) or [PATCH["_pyref"][gname]]
    scope2node = scope_map(pys)
    files = [f for f in (os.path.join(output_dir, "quant_info.json"), os.path.join(output_dir, "test", "quant_info.json"))
             if os.path.isfile(f)]
    for f in files:
        qi = json.load(open(f))
        for xname, val in want.items():
            old_x, fp = (val if isinstance(val, list) else (None, val))
            key = norm(xname[:-4] if xname.endswith("_fix") else xname)
            nodes = scope2node.get(key, set())
            if len(nodes) != 1:
                raise SystemExit("CFX_PATCH_FAIL %s matches nodes %s" % (xname, sorted(nodes)))
            node = next(iter(nodes))
            if node not in qi["output"]:
                raise SystemExit("CFX_PATCH_FAIL node %s (for %s) not in %s output" % (node, xname, f))
            old = qi["output"][node]
            if old_x is not None and int(old[0][1]) != int(old_x):
                raise SystemExit("CFX_PATCH_FAIL %s node %s has fix %s, the xmodel had %s" % (xname, node, old, old_x))
            qi["output"][node] = [[old[0][0], int(fp)]]
            print("CFX_PATCH %s %s %s -> %s  (%s)" % (f, node, old, qi["output"][node], xname), flush=True)
            APPLIED.append((gname, node, fp, norm(xname[:-4] if xname.endswith("_fix") else xname)))
        tmp = f + ".cfx_tmp"
        json.dump(qi, open(tmp, "w"))
        os.replace(tmp, f)
    return r


QatProcessor.to_deployable = _patched
_orig_dm = QatProcessor.deployable_model


def _deploy_check(self, output_dir, *a, **k):
    r = _orig_dm(self, output_dir, *a, **k)
    gname = os.path.basename(os.path.normpath(output_dir))
    gname = gname[4:] if gname.startswith("qat_") else gname
    m2 = scope_map(glob.glob(os.path.join(output_dir, "*.py")))
    for g, node, fp, key in APPLIED:
        if g == gname:
            ok = m2.get(key) == {node}
            print("CFX_PATCH_NAMECHECK %s %s %s" % (gname, node, "OK" if ok else "FAIL %s" % m2.get(key)), flush=True)
            if not ok:
                raise SystemExit("CFX_PATCH_FAIL name check")
    return r


QatProcessor.deployable_model = _deploy_check
try:
    runpy.run_path(SCRIPT, run_name="__main__")
finally:
    print("CFX_PATCH_APPLIED", APPLIED, flush=True)
