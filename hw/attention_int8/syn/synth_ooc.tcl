# synth_ooc.tcl -- Out-of-context synthesis and optional place and route of y26_attn_top for the K26 SOM, with utilization and timing reports.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: vivado -mode batch -source syn/synth_ooc.tcl -tclargs <period_ns> <Q_PAR> <EB> <ram_style> <impl 0|1> [tag suffix] [io budget ns]
set period [format %.3f [expr {[llength $argv] > 0 ? [lindex $argv 0] : 5.000}]]
set qpar   [expr {[llength $argv] > 1 ? [lindex $argv 1] : 4}]
set eb     [expr {[llength $argv] > 2 ? [lindex $argv 2] : 10}]
set rs     [expr {[llength $argv] > 3 ? [lindex $argv 3] : "block"}]
set impl   [expr {[llength $argv] > 4 ? [lindex $argv 4] : 0}]
set sfx    [expr {[llength $argv] > 5 ? [lindex $argv 5] : ""}]
set iodly  [expr {[llength $argv] > 6 ? [lindex $argv 6] : 0}]   ;# ns budget outside the block on every port (0 = ports untimed)
set tag    "q${qpar}_eb${eb}_${rs}_[string map {. p} $period]ns_impl${impl}${sfx}"
set out    syn/out/$tag
file mkdir $out
puts "Y26_SYNTH period=$period Q_PAR=$qpar EB=$eb RAM_STYLE=$rs impl=$impl iodly=$iodly out=$out"
create_project -in_memory -part xck26-sfvc784-2LV-c
set fl [open tb/files.f r]
foreach f [split [string trim [read $fl]] "\n"] { read_verilog $f }
close $fl
synth_design -top y26_attn_top -mode out_of_context \
    -generic Q_PAR=$qpar -generic EB=$eb -generic "RAM_STYLE=\"$rs\""
# unconditional: a checkpoint or an earlier constraint must never decide the period
create_clock -period $period -name aclk [get_ports aclk]
puts "Y26_CLOCK_PERIOD [get_property PERIOD [get_clocks aclk]]"
# Out of context the ports are untimed unless a budget is given: with iodly > 0 every input
# arrives iodly ns after the clock edge and every output must be valid iodly ns before the next one.
# Setup only (-max): a -min value against the modelled clock insertion delay (HD.CLK_SRC) creates
# hold violations that exist only in this model and sends the router into hold fixing (first
# attempt: WHS -0.737 ns, THS -844 ns, run stopped). Port hold is left to the in-context build.
if {$iodly > 0} {
    set_input_delay  -max -clock aclk $iodly [get_ports -filter {DIRECTION == IN && NAME != aclk}]
    set_output_delay -max -clock aclk $iodly [all_outputs]
}
catch {set_property HD.CLK_SRC BUFGCE_X0Y0 [get_ports aclk]} clksrc_msg
puts "Y26_IO_BUDGET iodly=$iodly ns  HD.CLK_SRC: $clksrc_msg"
report_utilization -file $out/util_synth.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $out/util_synth_hier.rpt
report_timing_summary -max_paths 20 -file $out/timing_synth.rpt
report_timing -setup -max_paths 30 -nworst 1 -unique_pins -file $out/paths_synth.rpt
puts "Y26_SYNTH_WNS period=$period WNS=[get_property SLACK [get_timing_paths -max_paths 1 -setup]] (post-synthesis estimate, not a timing result)"
puts "Y26_PRIMS DSP48E2=[llength [get_cells -hier -filter {REF_NAME == DSP48E2}]] RAMB36=[llength [get_cells -hier -filter {REF_NAME =~ RAMB36*}]] RAMB18=[llength [get_cells -hier -filter {REF_NAME =~ RAMB18*}]] URAM288=[llength [get_cells -hier -filter {REF_NAME =~ URAM288*}]] LUTRAM=[llength [get_cells -hier -filter {REF_NAME =~ RAM*M* || REF_NAME =~ RAM*X1D}]]"
write_checkpoint -force $out/synth.dcp
if {$impl} {
    opt_design
    place_design
    phys_opt_design
    route_design
    report_utilization -file $out/util_route.rpt
    report_timing_summary -max_paths 20 -file $out/timing_route.rpt
    report_timing -setup -max_paths 30 -nworst 1 -unique_pins -file $out/paths_route.rpt
    report_utilization -hierarchical -hierarchical_depth 3 -file $out/util_route_hier.rpt
    puts "Y26_ROUTED period=$period WNS=[get_property SLACK [get_timing_paths -max_paths 1 -setup]] WHS=[get_property SLACK [get_timing_paths -max_paths 1 -hold]]"
    write_checkpoint -force $out/route.dcp
}
puts "Y26_SYNTH_DONE $tag"
