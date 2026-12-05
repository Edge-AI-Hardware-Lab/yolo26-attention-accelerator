# post_reports.tcl -- Writes utilization, timing and clock reports of the routed v++ link checkpoint and prints Y26_* summary lines.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: vivado -mode batch -source post_reports.tcl -tclargs <routed.dcp> <out_dir>
set dcp [lindex $argv 0]
set out [lindex $argv 1]
open_checkpoint $dcp
puts "Y26_DCP $dcp"
report_utilization -file $out/util_routed.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $out/util_routed_hier.rpt
report_timing_summary -max_paths 10 -file $out/timing_routed.rpt
report_clocks -file $out/clocks.rpt
set eng [get_cells -hierarchical -filter {NAME =~ *y26_attn_0 && IS_PRIMITIVE == 0}]
set dpu [get_cells -hierarchical -filter {NAME =~ *DPUCZDX8G_1 && IS_PRIMITIVE == 0}]
puts "Y26_CELLS engine=[lindex $eng 0] dpu=[lindex $dpu 0]"
if {[llength $eng]} {
    report_utilization -cells [lindex $eng 0] -file $out/util_engine.rpt
    report_timing -setup -max_paths 10 -nworst 1 -cells [lindex $eng 0] -file $out/paths_engine.rpt
    # get_timing_paths has no -cells option (first run stopped here): worst path ending in, and worst
    # path starting from, a sequential cell of the engine
    set seq [get_cells -hierarchical -filter "NAME =~ [lindex $eng 0]/* && IS_SEQUENTIAL == 1"]
    puts "Y26_ENGINE_SEQ_CELLS [llength $seq]"
    foreach {dir opt} {to -to from -from} {
        set p [get_timing_paths -setup -max_paths 1 $opt $seq]
        puts "Y26_ENGINE_WNS_$dir [get_property SLACK $p] clock=[get_property ENDPOINT_CLOCK $p] req=[get_property REQUIREMENT $p] from=[get_property STARTPOINT_PIN $p] to=[get_property ENDPOINT_PIN $p]"
    }
}
if {[llength $dpu]} { report_utilization -cells [lindex $dpu 0] -file $out/util_dpu.rpt }
foreach c [get_clocks] {
    set p [get_timing_paths -setup -max_paths 1 -group $c -quiet]
    if {[llength $p]} {
        puts "Y26_CLOCK $c period=[get_property PERIOD $c] ns  WNS=[get_property SLACK $p]"
    } else {
        puts "Y26_CLOCK $c period=[get_property PERIOD $c] ns  (no setup path in its group)"
    }
}
set ps [get_timing_paths -setup -max_paths 1]
set ph [get_timing_paths -hold  -max_paths 1]
puts "Y26_WNS [get_property SLACK $ps] (setup, whole design) endpoint_clock=[get_property ENDPOINT_CLOCK $ps]"
puts "Y26_WHS [get_property SLACK $ph] (hold, whole design)"
foreach {name pat} {LUT {CLB LUTs} FF {CLB Registers} BRAM {Block RAM Tile} URAM {URAM} DSP {DSPs}} {
    set fh [open $out/util_routed.rpt r]
    while {[gets $fh line] >= 0} {
        if {[regexp "^\\| $pat +\\|" $line]} { puts "Y26_UTIL $name [string trim $line]"; break }
    }
    close $fh
}
puts "Y26_REPORTS_DONE"
