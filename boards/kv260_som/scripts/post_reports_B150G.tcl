# post_reports_B150G.tcl -- Writes the post_reports.tcl reports plus per-clock setup and hold, DRC counts, clock utilization and the BUFGCE checks of one routed checkpoint (B150G or B150).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: vivado -mode batch -nojournal -source post_reports_B150G.tcl -tclargs <routed.dcp> <out_dir>
set dcp [lindex $argv 0]
set out [lindex $argv 1]
file mkdir $out
open_checkpoint $dcp
puts "Y26_DCP $dcp"
report_utilization -file $out/util_routed.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $out/util_routed_hier.rpt
report_timing_summary -max_paths 10 -file $out/timing_routed.rpt
report_clocks -file $out/clocks.rpt
report_clock_utilization -file $out/clock_util.rpt
report_drc -file $out/drc_routed.rpt
set sev [dict create]
foreach v [get_drc_violations -quiet] {
  set s [get_property SEVERITY $v]; set n [get_property NAME $v]
  dict incr sev $s
  dict incr sev "$s:[lindex [split $n _] 0]"
}
foreach k [lsort [dict keys $sev]] { puts "Y26_DRC $k [dict get $sev $k]" }
set eng [get_cells -hierarchical -filter {NAME =~ *y26_attn_0 && IS_PRIMITIVE == 0}]
set dpu [get_cells -hierarchical -filter {NAME =~ *DPUCZDX8G_1 && IS_PRIMITIVE == 0}]
puts "Y26_CELLS engine=[lindex $eng 0] dpu=[lindex $dpu 0]"
if {[llength $eng]} {
  report_utilization -cells [lindex $eng 0] -file $out/util_engine.rpt
  set seq [get_cells -hierarchical -filter "NAME =~ [lindex $eng 0]/* && IS_SEQUENTIAL == 1"]
  puts "Y26_ENGINE_SEQ_CELLS [llength $seq]"
  foreach {dir opt} {to -to from -from} {
    set p [get_timing_paths -setup -max_paths 1 $opt $seq]
    puts "Y26_ENGINE_WNS_$dir [get_property SLACK $p] clock=[get_property ENDPOINT_CLOCK $p] req=[get_property REQUIREMENT $p]"
  }
}
if {[llength $dpu]} { report_utilization -cells [lindex $dpu 0] -file $out/util_dpu.rpt }
foreach c [get_clocks] {
  set ps [get_timing_paths -setup -max_paths 1 -group $c -quiet]
  set ph [get_timing_paths -hold  -max_paths 1 -group $c -quiet]
  set ws [expr {[llength $ps] ? [get_property SLACK $ps] : "none"}]
  set wh [expr {[llength $ph] ? [get_property SLACK $ph] : "none"}]
  puts "Y26_CLOCK $c period=[get_property PERIOD $c] ns  WNS=$ws  WHS=$wh"
}
set ps [get_timing_paths -setup -max_paths 1]
set ph [get_timing_paths -hold  -max_paths 1]
puts "Y26_WNS [get_property SLACK $ps] (setup, whole design) endpoint_clock=[get_property ENDPOINT_CLOCK $ps]"
puts "Y26_WHS [get_property SLACK $ph] (hold, whole design) endpoint_clock=[get_property ENDPOINT_CLOCK $ph]"
set pw [get_timing_paths -setup -max_paths 1 -quiet]
catch { puts "Y26_FAILING_ENDPOINTS setup=[llength [get_timing_paths -setup -slack_lesser_than 0 -max_paths 100000 -quiet]] hold=[llength [get_timing_paths -hold -slack_lesser_than 0 -max_paths 100000 -quiet]]" }
foreach {name pat} {LUT {CLB LUTs} FF {CLB Registers} BRAM {Block RAM Tile} URAM {URAM} DSP {DSPs} BUFG {BUFGCE}} {
  set fh [open $out/util_routed.rpt r]
  while {[gets $fh line] >= 0} {
    if {[regexp "^\\| $pat +\\|" $line]} { puts "Y26_UTIL $name [string trim $line]"; break }
  }
  close $fh
}
# --- B150G: the engine clock enable ---
proc top_of {c} { return [lindex [split $c /] 1] }
proc loads_by_top {net} {
  set d [dict create]
  foreach p [get_pins -leaf -of_objects $net -filter {DIRECTION == IN} -quiet] { dict incr d [top_of [get_cells -of_objects $p]] }
  set s ""; foreach k [lsort [dict keys $d]] { append s "$k:[dict get $d $k] " }
  return $s
}
set bg [get_cells -hierarchical -filter {REF_NAME =~ BUFGCE* && NAME =~ *y26g_bufgce*} -quiet]
puts "Y26G_BUFGCE_COUNT [llength $bg]"
foreach b $bg {
  puts "Y26G_BUFGCE $b REF=[get_property REF_NAME $b] CE_TYPE=[get_property CE_TYPE $b] IS_CE_INVERTED=[get_property IS_CE_INVERTED $b] LOC=[get_property LOC $b]"
  set gi [get_nets -of_objects [get_pins $b/I]]
  set go [get_nets -of_objects [get_pins $b/O]]
  puts "Y26G_GATED_NET $go loads=[llength [get_pins -leaf -of_objects $go -filter {DIRECTION == IN} -quiet]] by_top: [loads_by_top $go]"
  puts "Y26G_UNGATED_NET $gi loads=[llength [get_pins -leaf -of_objects $gi -filter {DIRECTION == IN} -quiet]] by_top: [loads_by_top $gi]"
  set drv [get_cells -of_objects [get_pins -leaf -of_objects $gi -filter {DIRECTION == OUT}]]
  puts "Y26G_UNGATED_DRIVER $drv REF=[get_property REF_NAME $drv]"
  foreach t {setup hold} {
    set p [get_timing_paths -$t -max_paths 1 -to [get_pins $b/CE] -quiet]
    if {[llength $p]} { puts "Y26G_CE_PATH $t slack=[get_property SLACK $p] from=[get_property STARTPOINT_PIN $p] clocks=[get_property STARTPOINT_CLOCK $p]->[get_property ENDPOINT_CLOCK $p]" } else { puts "Y26G_CE_PATH $t none" }
  }
  # every sequential cell of the engine must be clocked by the gated net
  if {[llength $eng]} {
    set bad 0
    foreach c [get_cells -hierarchical -filter "NAME =~ [lindex $eng 0]/* && IS_SEQUENTIAL == 1"] {
      set cp [get_pins -of_objects $c -filter {IS_CLOCK == 1} -quiet]
      foreach q $cp { if {[get_nets -segments -of_objects $q] ne "" && [lsearch -exact [get_nets -segments -of_objects $q] $go] < 0} { incr bad } }
    }
    puts "Y26G_ENGINE_CLOCK_PINS_NOT_ON_GATED_NET $bad"
  }
  # worst paths between the ungated part and the gated island (same clock, different buffers)
  set gseq [get_cells -of_objects [get_pins -leaf -of_objects $go -filter {DIRECTION == IN} -quiet] -quiet]
  set useq [get_cells -of_objects [get_pins -leaf -of_objects $gi -filter {DIRECTION == IN} -quiet] -quiet]
  foreach {lab f t} [list ungated_to_gated $useq $gseq gated_to_ungated $gseq $useq] {
    foreach tt {setup hold} {
      set p [get_timing_paths -$tt -max_paths 1 -from $f -to $t -quiet]
      if {[llength $p]} { puts "Y26G_CROSS $lab $tt slack=[get_property SLACK $p] skew=[get_property SKEW $p] to=[get_property ENDPOINT_PIN $p]" } else { puts "Y26G_CROSS $lab $tt none" }
    }
  }
}
set gp [get_cells -hierarchical -filter {NAME =~ *y26g_gpio* && IS_SEQUENTIAL == 1} -quiet]
puts "Y26G_GPIO_SEQ_CELLS [llength $gp]"
catch { report_methodology -file $out/methodology.rpt }
puts "Y26_REPORTS_DONE"
