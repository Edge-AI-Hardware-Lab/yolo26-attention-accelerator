# kv260_env.sh -- Settings and helper functions shared by the example scripts (paths, overlay, engine clock, root check, PYNQ environment), sourced, not run.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
YOLO26_HOME=${YOLO26_HOME:-/home/ubuntu/yolo26_amd}                       # work folder on the Kria
MODELS_DIR=${MODELS_DIR:-$YOLO26_HOME/xm}                                 # the compiled .xmodel files
OVERLAY=${OVERLAY:-$YOLO26_HOME/integ/overlay/B150/dpu.bit}               # DPU B4096 + attention engine (dpu.bit/.hwh/.xclbin)
STOCK_OVERLAY=${STOCK_OVERLAY:-/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit}   # AMD's DPU-PYNQ overlay (restore)
ENGINE_MHZ=${ENGINE_MHZ:-150}                                             # engine clock of the B150 overlay
EX=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                       # the examples folder

need_root() {                       # the DPU, the engine registers and the PL clock need root
  [ "$(id -u)" = 0 ] || { echo "Please run with sudo, for example:  sudo bash $0 $*"; exit 1; }
}

pynq_env() {                        # PYNQ's Python environment and the XRT runtime (as the board's run_py.sh)
  source /etc/profile.d/pynq_venv.sh > /dev/null 2>&1
  export XILINX_XRT=/usr LD_LIBRARY_PATH=/usr/lib BOARD=KV260
}

display_env() {                     # windows go to the monitor plugged into the Kria (X server on :0)
  export DISPLAY=${DISPLAY:-:0}
  if [ -z "${XAUTHORITY:-}" ]; then
    local xa
    xa=$(ps -o args= -C Xorg 2>/dev/null | sed -n 's/.*-auth \([^ ]*\).*/\1/p' | head -1)
    [ -n "$xa" ] && export XAUTHORITY=$xa
  fi
  command -v xset > /dev/null && { xset s off -dpms 2>/dev/null; xset s reset 2>/dev/null; } || true   # keep the monitor awake
}

check_files() {                     # the overlay trio must exist
  local p
  for p in "${OVERLAY%.bit}.bit" "${OVERLAY%.bit}.hwh" "${OVERLAY%.bit}.xclbin"; do
    [ -f "$p" ] || { echo "Missing $p (set OVERLAY in common/kv260_env.sh)"; exit 1; }
  done
  [ -d "$MODELS_DIR" ] || { echo "Missing models folder $MODELS_DIR (set MODELS_DIR in common/kv260_env.sh)"; exit 1; }
}
