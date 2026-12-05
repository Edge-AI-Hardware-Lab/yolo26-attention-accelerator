#!/usr/bin/env python3
# eng_cases.py -- Measures the engine time per attention block on the KV260 with golden vectors, every output checked against the golden files.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: bash harness/run_py.sh kria_session/s26/eng_cases.py --cases <dir> [<dir> ...] --reps 25 --out <csv>
"""
import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, "/home/ubuntu/yolo26_amd/integ")
import integ_bringup as ib  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", default="integ/overlay/B150/dpu.bit")
    ap.add_argument("--fclk0_mhz", type=float, default=100.0)
    ap.add_argument("--eng_mhz", type=float, default=150.0, help="engine clock at fclk0 = 100 MHz")
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--marker", default="kria_session/s26/eng_cases_stage.txt")
    ap.add_argument("--tag", default="eng_cases")
    ib.A = args = ap.parse_args()
    args.summary = ""
    ib.load_overlay(args.bit, args.fclk0_mhz)
    eng_mhz = args.eng_mhz * ib.SUMMARY["fclk0_mhz"] / 100.0
    eng = ib.Engine(eng_mhz)
    idv, build = eng.rd("ID"), eng.rd("BUILD")
    print("ENGINE ID 0x%08x BUILD 0x%08x clock %.3f MHz" % (idv, build, eng_mhz), flush=True)
    if idv != ib.ID_VAL:
        ib.fail("engine ID 0x%08x" % idv)
    nbad = 0
    new = not os.path.exists(args.out)
    with open(args.out, "a") as f:
        if new:
            f.write("date,case,label,n,nh,reps,cycles_median,cycles_min,cycles_max,ms_median,ms_min,ms_max,wall_ms_median,bit_exact_runs,eng_mhz\n")
        for d in args.cases:
            c = ib.load_case(d)
            cyc, wall, ok = [], [], 0
            for r in range(args.reps):
                ms, cy, prob, st = eng.run_case(c, guards=True)
                cyc.append(cy)
                wall.append(ms)
                ok += 0 if prob else 1
                if prob:
                    print("ENGINE_CASE_PROBLEM %s run %d: %s" % (c["name"], r, prob), flush=True)
            nbad += args.reps - ok
            med = statistics.median(cyc)
            print("ENGINE_CASE %-20s %-26s N=%3d NH=%d reps %d cycles median %d min %d max %d = %.4f ms (min %.4f max %.4f) at %.3f MHz | "
                  "wall median %.3f ms | bit-exact+CHK %d of %d" %
                  (c["name"], c["label"], c["n"], c["nh"], args.reps, med, min(cyc), max(cyc), med / (eng_mhz * 1e3),
                   min(cyc) / (eng_mhz * 1e3), max(cyc) / (eng_mhz * 1e3), eng_mhz, statistics.median(wall), ok, args.reps), flush=True)
            f.write("%s,%s,%s,%d,%d,%d,%d,%d,%d,%.5f,%.5f,%.5f,%.4f,%d,%.3f\n" %
                    (time.strftime("%Y-%m-%d %H:%M:%S"), c["name"], c["label"], c["n"], c["nh"], args.reps, med, min(cyc), max(cyc),
                     med / (eng_mhz * 1e3), min(cyc) / (eng_mhz * 1e3), max(cyc) / (eng_mhz * 1e3), statistics.median(wall), ok,
                     eng_mhz))
    print("ENG_CASES_%s %d failing runs" % ("PASS" if nbad == 0 else "FAIL", nbad), flush=True)
    sys.exit(0 if nbad == 0 else 1)


if __name__ == "__main__":
    main()
