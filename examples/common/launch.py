#!/usr/bin/env python3
# launch.py -- Loads an overlay on the Kria with PYNQ, sets PL clock 0 and then replaces itself with the given C++ program.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: bash harness/run_py.sh cpp/launch.py --bit <dpu.bit> --fclk0_mhz 100 -- <program> <args>
"""
import hashlib
import os
import sys
import time

sys.path.insert(0, "/usr/lib/python3.10/site-packages")
sys.path.insert(0, "/home/ubuntu/DPU-PYNQ/build/lib")


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: launch.py --bit <dpu.bit> [--fclk0_mhz 100] -- <binary> <args...>")
    k = argv.index("--")
    mine, cmd = argv[:k], argv[k + 1:]
    opt = {"--bit": "/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit", "--fclk0_mhz": "100"}
    for i in range(0, len(mine), 2):
        opt[mine[i]] = mine[i + 1]
    bit, want = opt["--bit"], float(opt["--fclk0_mhz"])
    trio = [os.path.splitext(bit)[0] + e for e in (".bit", ".hwh", ".xclbin")]
    for p in trio:
        if not os.path.isfile(p):
            raise SystemExit("missing %s" % p)
    md5 = hashlib.md5(open(trio[0], "rb").read()).hexdigest()
    import pynq
    from pynq_dpu import DpuOverlay
    print("LAUNCH overlay_load %s md5=%s" % (bit, md5), flush=True)
    ov = DpuOverlay(bit)                                    # programs the PL
    before = float(pynq.Clocks.fclk0_mhz)
    if want > 0 and abs(before - want) > 0.01:
        pynq.Clocks.fclk0_mhz = want                        # before any runner or engine access exists
        time.sleep(1.5)                                     # MMCM relock + reset release
    after = float(pynq.Clocks.fclk0_mhz)
    print("PL_CLOCK fclk0 %.3f MHz -> %.3f MHz (DPU aclk = 3 x fclk0 = %.1f MHz; design 100 -> 300)" %
          (before, after, 3 * after), flush=True)
    if want > 0 and abs(after - want) > 0.5:
        raise SystemExit("fclk0 reads %.3f MHz, wanted %.3f" % (after, want))
    memidx = int(pynq.Device.active_device.default_memory.idx)
    print("LAUNCH xrt default memory idx %d" % memidx, flush=True)
    os.environ["XLNX_VART_FIRMWARE"] = trio[2]
    full = cmd + ["--fclk0_read", "%.3f" % after, "--bit", bit, "--bit_md5", md5, "--xrt_memidx", str(memidx)]
    print("LAUNCH exec %s" % " ".join(full), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(full[0], full)


if __name__ == "__main__":
    main()
