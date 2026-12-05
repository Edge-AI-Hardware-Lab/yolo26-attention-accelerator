#!/usr/bin/env bash
# build_B150G.sh -- Builds overlay B150G (B150 plus a BUFGCE clock enable on the engine clock) with the same flow, engine IP and DPU as build.sh.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: scripts/build_B150G.sh <variant> <engclk> <dpu_mhz> <step> [step ...]
V=${1:?variant}; ENGCLK=${2:?engclk}; DPUMHZ=${3:?dpu MHz}; shift 3
STEPS="$*"

Y26=$HOME/yolo26_amd
INTEG=$Y26/integ
S=$INTEG/scripts
DP=$Y26/DPU-PYNQ
export TRD_PATH=$DP/boards/DPUCZDX8G
SCR=/tmp/y26_integ_$USER
WD=$SCR/$V
KV=$WD/boards/kv260_som
OUT=$INTEG/out/$V
LOG=$INTEG/logs
ST=$LOG/$V.status
B150DCP=$SCR/B150/boards/kv260_som/binary_container_1/link/vivado/vpl/prj/prj.runs/impl_1/design_1_wrapper_routed.dcp
case $ENGCLK in
  clk_out1) ENGRST=proc_sys_reset_0; ENGMHZ=150 ;;
  *) echo "B150G is defined on clk_out1 (150 MHz) only"; exit 2 ;;
esac
mkdir -p "$LOG" "$OUT" "$SCR"
source ${VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2023.1/settings64.sh}
source ${VITIS_SETTINGS:-/tools/Xilinx/Vitis/2023.1/settings64.sh}
set -u
ulimit -v 157286400      # 150 GB per process (as build.sh)

say()  { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
fail() { say "STEP $1 FAIL $2"; exit 1; }

stage_kv() {   # as build.sh
  mkdir -p "$1/scripts" "$1/kernel_xml/dpu" "$1/binary_container_1" || return 1
  local B; B=$(dirname "$1")
  [ -e "$B/XilinxBoardStore" ] || ln -s "$DP/boards/XilinxBoardStore" "$B/XilinxBoardStore"
  [ -e "$B/DPUCZDX8G" ]        || ln -s "$DP/boards/DPUCZDX8G" "$B/DPUCZDX8G"
  cp -f "$DP/boards/kv260_som/dpu_conf.vh" "$1/" &&
  cp -f "$TRD_PATH"/prj/Vitis/scripts/{gen_dpu_xo,package_dpu_kernel,bip_proc}.tcl "$1/scripts/" &&
  cp -f "$TRD_PATH/prj/Vitis/kernel_xml/dpu/kernel.xml" "$1/kernel_xml/dpu/"
}

do_platform() {
  stage_kv "$KV" || return 1
  [ -L "$INTEG/build_$V" ] || ln -s "$WD" "$INTEG/build_$V"
  cd "$KV" || return 1
  rm -rf platform_project platform.xsa .Xil
  ( cd "$INTEG" && md5sum scripts/build_B150G.sh scripts/inject_y26_B150G.tcl scripts/addr_y26_B150G.tcl \
      scripts/post_reports_B150G.tcl out/dpu.xo; find ip_repo/y26_attn -type f | sort | xargs md5sum ) > "$OUT/inputs_md5.txt"
  awk -v inj="$S/inject_y26_B150G.tcl" -v adr="$S/addr_y26_B150G.tcl" -v repo="$INTEG/ip_repo/y26_attn" \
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
  grep -q "^puts \"Y26_INJECT_CONNECTED\"" gen_platform.tcl || return 1
  grep -q "^puts \"Y26G_GATE_CONNECTED\"" gen_platform.tcl || return 1
  grep -q "^puts \"Y26G_ADDR_DONE\"" gen_platform.tcl || return 1
  grep -q "^set y26_clk \[get_bd_pins clk_wiz_0/$ENGCLK\]" gen_platform.tcl || return 1
  L=$(grep "^set_property PFM.AXI_PORT .*get_bd_cells /ps_e\]" gen_platform.tcl)
  echo "$L" | grep -q "HPM1_FPD\|HP2" && return 1
  echo "$L" | grep -q "S_AXI_HPC1_FPD.*S_AXI_HP0_FPD.*S_AXI_HP1_FPD" || return 1
  cp -f gen_platform.tcl "$OUT/gen_platform_$V.tcl"
  diff "$DP/boards/kv260_som/gen_platform.tcl" gen_platform.tcl | cut -c1-400 > "$OUT/gen_platform_$V.diff"
  diff "$INTEG/out/B150/gen_platform_B150.tcl" gen_platform.tcl > "$OUT/gen_platform_B150_vs_$V.diff"
  vivado -mode batch -nojournal -log "$LOG/platform_$V.log" -source gen_platform.tcl > /dev/null 2>&1
  grep -E "^Y26_|^Y26G_|^ERROR|CRITICAL WARNING: \[BD" "$LOG/platform_$V.log" | cut -c1-300 | tee -a "$ST"
  grep -q "^Y26G_ADDR_DONE" "$LOG/platform_$V.log" || return 1
  [ -s platform.xsa ] || return 1
}

do_link() {   # as build.sh, same prj_config (stock, DPU 300/600 MHz, Performance_Explore)
  cd "$KV" || return 1
  [ -s platform.xsa ] && [ -s "$INTEG/out/dpu.xo" ] || return 1
  cp -f "$INTEG/out/dpu.xo" binary_container_1/dpu.xo
  sed -e "s/^freqHz=300000000:DPUCZDX8G_1.aclk/freqHz=$((DPUMHZ * 1000000)):DPUCZDX8G_1.aclk/" \
      -e "s/^freqHz=600000000:DPUCZDX8G_1.ap_clk_2/freqHz=$((DPUMHZ * 2000000)):DPUCZDX8G_1.ap_clk_2/" \
      "$DP/boards/kv260_som/prj_config" > prj_config
  grep -q "^freqHz=$((DPUMHZ * 1000000)):DPUCZDX8G_1.aclk" prj_config || return 1
  printf '[advanced]\nparam=compiler.userPostSysLinkOverlayTcl=%s/prj/Vitis/syslink/strip_interconnects.tcl\n' "$TRD_PATH" > y26_syslink.ini
  cp -f prj_config "$OUT/prj_config_$V"; cp -f y26_syslink.ini "$OUT/"
  cmp -s prj_config "$INTEG/out/B150/prj_config_B150" && say "prj_config identical to B150" || say "prj_config DIFFERS from B150"
  rm -rf binary_container_1/link binary_container_1/logs binary_container_1/dpu.xclbin* dpu.bit dpu.hwh dpu.xclbin
  say "v++ link engine=$ENGCLK($ENGMHZ MHz, gated) dpu=$DPUMHZ/$((DPUMHZ * 2)) MHz strategy=$(grep '^prop=run.impl_1.strategy' prj_config)"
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
  D=$(ls -t $P/prj.runs/impl_1/*_postroute_physopt.dcp $P/prj.runs/impl_1/*_routed.dcp 2>/dev/null | head -1)
  [ -n "$D" ] && cp -f "$D" "$OUT/routed_$V.dcp"
  find binary_container_1 -name arch.json | head -1 | xargs -r -I{} cp {} "$OUT/arch.json"
  ( cd "$OUT" && md5sum dpu.bit dpu.hwh dpu.xclbin > trio_md5.txt && cat trio_md5.txt ) | tee -a "$ST"
  cat "$OUT/arch.json" | tee -a "$ST"; echo | tee -a "$ST"
  grep -o 'FULLNAME="/y26_attn_0"[^>]*' "$OUT/dpu.hwh" | head -1 | cut -c1-200 | tee -a "$ST"
  grep -o 'FULLNAME="/y26g_gpio"[^>]*' "$OUT/dpu.hwh" | head -1 | cut -c1-200 | tee -a "$ST"
  grep -o 'BASEVALUE="0x[0-9A-F]*"[^>]*INSTANCE="[^"]*"' "$OUT/dpu.hwh" | sort -u | head -40 > "$OUT/hwh_address_map.txt"
  cat "$OUT/hwh_address_map.txt" | tee -a "$ST"
  diff "$INTEG/out/B150/hwh_address_map.txt" "$OUT/hwh_address_map.txt" > "$OUT/hwh_address_map_B150_vs_$V.diff"
  return 0
}

do_reports() {
  D="$OUT/routed_$V.dcp"; [ -s "$D" ] || return 1
  vivado -mode batch -nojournal -log "$LOG/reports_$V.log" -source "$S/post_reports_B150G.tcl" -tclargs "$D" "$OUT" > /dev/null 2>&1
  grep -E "^Y26_|^Y26G_" "$LOG/reports_$V.log" | tee -a "$ST"
  grep -q "^Y26_REPORTS_DONE" "$LOG/reports_$V.log" || return 1
}

do_refreports() {   # the same report script on the B150 routed checkpoint
  [ -s "$B150DCP" ] || return 1
  md5sum "$B150DCP" > "$OUT/ref_B150_dcp_md5.txt"
  vivado -mode batch -nojournal -log "$LOG/reports_${V}_refB150.log" -source "$S/post_reports_B150G.tcl" -tclargs "$B150DCP" "$OUT/ref_B150" > /dev/null 2>&1
  grep -E "^Y26_|^Y26G_" "$LOG/reports_${V}_refB150.log" | sed 's/^/REF_B150 /' | tee -a "$ST"
  grep -q "^Y26_REPORTS_DONE" "$LOG/reports_${V}_refB150.log" || return 1
}

say "RUN variant=$V engclk=$ENGCLK($ENGMHZ MHz, gated) dpu=$DPUMHZ MHz steps=[$STEPS] pid=$$ host=$(hostname)"
for s in $STEPS; do
  say "STEP $s BEGIN"
  "do_$s" || fail "$s" "(see $LOG)"
  say "STEP $s OK"
done
say "RUN DONE variant=$V"
