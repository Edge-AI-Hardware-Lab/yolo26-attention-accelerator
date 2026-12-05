#!/usr/bin/env bash
# build.sh -- Builds overlay B150 (AMD DPU B4096 plus the INT8 attention engine in one KV260 bitstream) with the DPU-PYNQ / Vitis v++ flow, Vivado and Vitis 2023.1.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: scripts/build.sh <variant> <engclk> <dpu_mhz> <step> [step ...]
V=${1:?variant}; ENGCLK=${2:?engclk}; DPUMHZ=${3:?dpu MHz}; shift 3
STEPS="$*"; [ "$STEPS" = "all" ] && STEPS="fetch ip xo platform link collect reports"

Y26=$HOME/yolo26_amd
INTEG=$Y26/integ
S=$INTEG/scripts
DP=$Y26/DPU-PYNQ
export TRD_PATH=$DP/boards/DPUCZDX8G            # package_dpu_kernel.tcl reads it (no sed on the script)
SCR=/tmp/y26_integ_$USER
WD=$SCR/$V
KV=$WD/boards/kv260_som
XOD=$SCR/xo/boards/kv260_som
OUT=$INTEG/out/$V
LOG=$INTEG/logs
ST=$LOG/$V.status
case $ENGCLK in
  clk_out5) ENGRST=proc_sys_reset_4; ENGMHZ=200 ;;
  clk_out1) ENGRST=proc_sys_reset_0; ENGMHZ=150 ;;
  clk_out4) ENGRST=proc_sys_reset_3; ENGMHZ=100 ;;
  *) echo "unknown engine clock $ENGCLK"; exit 2 ;;
esac
mkdir -p "$LOG" "$OUT" "$SCR" "$INTEG/ip_repo"
source ${VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2023.1/settings64.sh}
source ${VITIS_SETTINGS:-/tools/Xilinx/Vitis/2023.1/settings64.sh}
set -u
ulimit -v 157286400      # 150 GB per process: a runaway tool dies, not the server (above the usual 125 GB as a margin for the JVMs v++ starts; 125 GB was not tried)

say()  { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
fail() { say "STEP $1 FAIL $2"; exit 1; }

do_fetch() {
  cd "$Y26" || return 1
  [ -d DPU-PYNQ ] || git clone --depth 1 -b design_contest_3.5 https://github.com/Xilinx/DPU-PYNQ || return 1
  cd DPU-PYNQ/boards || return 1
  if [ ! -d DPUCZDX8G ]; then
    wget -q -O DPUCZDX8G.tar.gz "https://www.xilinx.com/bin/public/openDownload?filename=DPUCZDX8G_VAI_v3.0.tar.gz" &&
    tar xf DPUCZDX8G.tar.gz && mv DPUCZDX8G_VAI_v3.0 DPUCZDX8G && rm DPUCZDX8G.tar.gz || return 1
  fi
  [ -d XilinxBoardStore ] || git clone --depth 1 -b 2023.1 https://github.com/Xilinx/XilinxBoardStore || return 1
  { echo "DPU-PYNQ $(git -C "$DP" rev-parse HEAD) branch $(git -C "$DP" rev-parse --abbrev-ref HEAD)"
    echo "XilinxBoardStore $(git -C XilinxBoardStore rev-parse HEAD)"
    md5sum kv260_som/gen_platform.tcl kv260_som/dpu_conf.vh kv260_som/prj_config DPUCZDX8G/prj/Vitis/syslink/strip_interconnects.tcl
  } > "$INTEG/out/sources_versions.txt"
}

do_ip() {   # package the engine from the frozen RTL snapshot (md5 list beside it)
  cd "$INTEG" || return 1
  [ -f rtl_snapshot/y26_attn_top.v ] || return 1
  ( cd rtl_snapshot && md5sum *.v ) > "$INTEG/out/rtl_snapshot_md5.txt"
  REV=$(cat ip_repo/REVISION 2>/dev/null || echo 0); REV=$((REV + 1))
  [ -d ip_repo/y26_attn ] && mv ip_repo/y26_attn "ip_repo/y26_attn_rev$((REV - 1))_$(date +%H%M%S)"
  vivado -mode batch -nojournal -log "$LOG/pack_ip.log" -source "$S/pack_ip.tcl" \
         -tclargs "$INTEG/rtl_snapshot" "$INTEG/ip_repo/y26_attn" "$REV" > /dev/null 2>&1
  grep -q "^Y26_PKG_DONE" "$LOG/pack_ip.log" || return 1
  echo "$REV" > ip_repo/REVISION
  grep -E "^Y26_PKG" "$LOG/pack_ip.log" | tee -a "$ST"
}

stage_kv() {   # $1 = kv260_som work dir: recipe files + TRD kernel scripts (Makefile rules, no sed: TRD_PATH)
  mkdir -p "$1/scripts" "$1/kernel_xml/dpu" "$1/binary_container_1" || return 1
  local B; B=$(dirname "$1")
  [ -e "$B/XilinxBoardStore" ] || ln -s "$DP/boards/XilinxBoardStore" "$B/XilinxBoardStore"
  [ -e "$B/DPUCZDX8G" ]        || ln -s "$DP/boards/DPUCZDX8G" "$B/DPUCZDX8G"
  cp -f "$DP/boards/kv260_som/dpu_conf.vh" "$1/" &&
  cp -f "$TRD_PATH"/prj/Vitis/scripts/{gen_dpu_xo,package_dpu_kernel,bip_proc}.tcl "$1/scripts/" &&
  cp -f "$TRD_PATH/prj/Vitis/kernel_xml/dpu/kernel.xml" "$1/kernel_xml/dpu/"
}

do_xo() {   # the DPU kernel object is platform-independent: built once, reused by every variant
  [ -f "$INTEG/out/dpu.xo" ] && { say "dpu.xo exists, reused"; return 0; }
  stage_kv "$XOD" || return 1
  cd "$XOD" || return 1
  rm -rf packaged_kernel_* tmp_kernel_pack_* binary_container_1/dpu.xo
  vivado -mode batch -nojournal -log "$LOG/gen_dpu_xo.log" -source scripts/gen_dpu_xo.tcl -notrace \
         -tclargs binary_container_1/dpu.xo DPUCZDX8G hw kv260_som > /dev/null 2>&1
  [ -s binary_container_1/dpu.xo ] || return 1
  cp -f binary_container_1/dpu.xo "$INTEG/out/dpu.xo"
  find . -name arch.json | head -1 | xargs -r -I{} cp {} "$INTEG/out/arch_from_xo.json"
}

do_platform() {
  stage_kv "$KV" || return 1
  [ -L "$INTEG/build_$V" ] || ln -s "$WD" "$INTEG/build_$V"
  cd "$KV" || return 1
  rm -rf platform_project platform.xsa .Xil
  # stock gen_platform.tcl + ip repo + injection + address block; HP2 and HPM1_FPD leave PFM.AXI_PORT
  awk -v inj="$S/inject_y26.tcl" -v adr="$S/addr_y26.tcl" -v repo="$INTEG/ip_repo/y26_attn" \
      -v engclk="$ENGCLK" -v engrst="$ENGRST" '
    function paste(f,   l) { while ((getline l < f) > 0) { gsub(/@ENGCLK@/, engclk, l); gsub(/@ENGRST@/, engrst, l); print l } close(f) }
    /^create_project / { print; print "set_property ip_repo_paths [list " repo "] [current_project]"; print "update_ip_catalog"
                         print "puts \"Y26_IP_CATALOG [get_ipdefs *y26_attn_top*]\""; next }
    /^assign_bd_address / { if (!inj_done) { paste(inj); inj_done = 1 } print; pending = 1; next }
    pending { paste(adr); pending = 0 }
    /^set_property PFM.AXI_PORT / && /get_bd_cells \/ps_e\]/ {
        gsub(/M_AXI_HPM1_FPD [{]memport "M_AXI_GP"[}] /, "")
        gsub(/S_AXI_HP2_FPD [{]memport "S_AXI_HP" sptag "HP2" memory "ps_e HP2_DDR_LOW"[}] /, "") }
    { print }' "$DP/boards/kv260_som/gen_platform.tcl" > gen_platform.tcl || return 1
  # the edit must have happened exactly as intended, or stop here
  grep -q "^puts \"Y26_INJECT_CONNECTED\"" gen_platform.tcl || return 1
  grep -q "^puts \"Y26_ADDR_DONE\"" gen_platform.tcl || return 1
  grep -q "^set y26_clk \[get_bd_pins clk_wiz_0/$ENGCLK\]" gen_platform.tcl || return 1
  L=$(grep "^set_property PFM.AXI_PORT .*get_bd_cells /ps_e\]" gen_platform.tcl)
  echo "$L" | grep -q "HPM1_FPD\|HP2" && return 1
  echo "$L" | grep -q "S_AXI_HPC1_FPD.*S_AXI_HP0_FPD.*S_AXI_HP1_FPD" || return 1
  cp -f gen_platform.tcl "$OUT/gen_platform_$V.tcl"
  diff "$DP/boards/kv260_som/gen_platform.tcl" gen_platform.tcl | cut -c1-400 > "$OUT/gen_platform_$V.diff"
  vivado -mode batch -nojournal -log "$LOG/platform_$V.log" -source gen_platform.tcl > /dev/null 2>&1
  grep -E "^Y26_|^ERROR|CRITICAL WARNING: \[BD" "$LOG/platform_$V.log" | cut -c1-300 | tee -a "$ST"
  grep -q "^Y26_ADDR_DONE" "$LOG/platform_$V.log" || return 1
  [ -s platform.xsa ] || return 1
}

do_link() {
  cd "$KV" || return 1
  [ -s platform.xsa ] && [ -s "$INTEG/out/dpu.xo" ] || return 1
  cp -f "$INTEG/out/dpu.xo" binary_container_1/dpu.xo
  # prj_config: stock, with the DPU clock of this variant
  sed -e "s/^freqHz=300000000:DPUCZDX8G_1.aclk/freqHz=$((DPUMHZ * 1000000)):DPUCZDX8G_1.aclk/" \
      -e "s/^freqHz=600000000:DPUCZDX8G_1.ap_clk_2/freqHz=$((DPUMHZ * 2000000)):DPUCZDX8G_1.ap_clk_2/" \
      "$DP/boards/kv260_som/prj_config" > prj_config
  [ -n "${Y26_STRATEGY:-}" ] && sed -i "s/^prop=run.impl_1.strategy=.*/prop=run.impl_1.strategy=$Y26_STRATEGY/" prj_config
  grep -q "^freqHz=$((DPUMHZ * 1000000)):DPUCZDX8G_1.aclk" prj_config || return 1
  # the strip-interconnects Tcl goes in a config file (sys_syslink.ini)
  printf '[advanced]\nparam=compiler.userPostSysLinkOverlayTcl=%s/prj/Vitis/syslink/strip_interconnects.tcl\n' "$TRD_PATH" > y26_syslink.ini
  cp -f prj_config "$OUT/prj_config_$V"; cp -f y26_syslink.ini "$OUT/"
  rm -rf binary_container_1/link binary_container_1/logs binary_container_1/dpu.xclbin* dpu.bit dpu.hwh dpu.xclbin
  say "v++ link engine=$ENGCLK($ENGMHZ MHz) dpu=$DPUMHZ/$((DPUMHZ * 2)) MHz strategy=$(grep '^prop=run.impl_1.strategy' prj_config)"
  v++ -t hw --platform "$KV/platform.xsa" --save-temps --config prj_config --config y26_syslink.ini \
      -l --temp_dir binary_container_1 --log_dir binary_container_1/logs --package.no_image \
      --remote_ip_cache binary_container_1/ip_cache --jobs 16 \
      -o "$KV/binary_container_1/dpu.xclbin" binary_container_1/dpu.xo > "$LOG/vpp_link_$V.log" 2>&1
  RC=$?
  say "v++ rc=$RC"
  [ $RC -eq 0 ] && [ -s binary_container_1/dpu.xclbin ] || return 1
}

do_collect() {
  cd "$KV" || return 1
  P=binary_container_1/link/vivado/vpl/prj
  cp -f $P/prj.gen/sources_1/bd/*/hw_handoff/*.hwh "$OUT/dpu.hwh" &&
  cp -f $P/prj.runs/impl_1/*.bit "$OUT/dpu.bit" &&
  cp -f binary_container_1/dpu.xclbin "$OUT/dpu.xclbin" || return 1
  cp -f $P/prj.runs/impl_1/*_utilization_placed.rpt $P/prj.runs/impl_1/*_timing_summary_*.rpt \
        $P/prj.runs/impl_1/runme.log "$OUT/" 2>/dev/null
  cp -f binary_container_1/link/vivado/vpl/vivado.log "$OUT/vpl_vivado.log" 2>/dev/null
  find binary_container_1 -name arch.json | head -1 | xargs -r -I{} cp {} "$OUT/arch.json"
  ( cd "$OUT" && md5sum dpu.bit dpu.hwh dpu.xclbin > trio_md5.txt && cat trio_md5.txt ) | tee -a "$ST"
  grep -o 'FULLNAME="/y26_attn_0"[^>]*' "$OUT/dpu.hwh" | head -1 | cut -c1-200 | tee -a "$ST"
  grep -o 'BASEVALUE="0x[0-9A-F]*"[^>]*INSTANCE="[^"]*"' "$OUT/dpu.hwh" | sort -u | head -40 > "$OUT/hwh_address_map.txt"
  return 0
}

do_reports() {   # routed checkpoint -> full-design utilization, per-module utilization, WNS per clock
  cd "$KV" || return 1
  D=$(ls -t binary_container_1/link/vivado/vpl/prj/prj.runs/impl_1/*_postroute_physopt.dcp \
            binary_container_1/link/vivado/vpl/prj/prj.runs/impl_1/*_routed.dcp 2>/dev/null | head -1)
  [ -n "$D" ] || return 1
  vivado -mode batch -nojournal -log "$LOG/reports_$V.log" -source "$S/post_reports.tcl" -tclargs "$D" "$OUT" > /dev/null 2>&1
  grep -E "^Y26_" "$LOG/reports_$V.log" | tee -a "$ST"
  grep -q "^Y26_REPORTS_DONE" "$LOG/reports_$V.log" || return 1
}

say "RUN variant=$V engclk=$ENGCLK($ENGMHZ MHz) dpu=$DPUMHZ MHz steps=[$STEPS] pid=$$ host=$(hostname)"
for s in $STEPS; do
  say "STEP $s BEGIN"
  "do_$s" || fail "$s" "(see $LOG)"
  say "STEP $s OK"
done
say "RUN DONE variant=$V"
