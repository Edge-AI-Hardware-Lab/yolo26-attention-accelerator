# check_gate_B150G.tcl -- Checks the routed B150G checkpoint: lists engine clock pins that are not on the gated net and reports setup / hold between the ungated and the gated clock.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: vivado -mode batch -nojournal -source check_gate_B150G.tcl -tclargs <routed.dcp>
open_checkpoint [lindex $argv 0]
set b [get_cells -hierarchical -filter {REF_NAME =~ BUFGCE* && NAME =~ *y26g_bufgce*}]
set go [get_nets -of_objects [get_pins $b/O]]
set eng [lindex [get_cells -hierarchical -filter {NAME =~ *y26_attn_0 && IS_PRIMITIVE == 0}] 0]
foreach c [get_cells -hierarchical -filter "NAME =~ $eng/* && IS_SEQUENTIAL == 1"] {
  foreach q [get_pins -of_objects $c -filter {IS_CLOCK == 1} -quiet] {
    set segs [get_nets -segments -of_objects $q -quiet]
    if {[lsearch -exact $segs $go] < 0} {
      set n [get_nets -of_objects $q -quiet]
      set d [get_pins -leaf -of_objects $n -filter {DIRECTION == OUT} -quiet]
      puts "CHK_ENGINE_CLKPIN_OFF_GATED cell=$c ref=[get_property REF_NAME $c] pin=$q net=$n type=[get_property TYPE $n] driver=$d"
    }
  }
}
# always-on side: the net that drives proc_sys_reset_0 (clk_out1 after the clk_wiz BUFG)
set psr [get_cells -hierarchical -filter {NAME =~ *proc_sys_reset_0/U0/* && IS_SEQUENTIAL == 1}]
set un [get_nets -of_objects [get_pins -of_objects [lindex $psr 0] -filter {IS_CLOCK == 1}]]
set ud [get_pins -leaf -of_objects $un -filter {DIRECTION == OUT}]
puts "CHK_ALWAYS_ON_NET $un driver=$ud ref=[get_property REF_NAME [get_cells -of_objects $ud]] loads=[llength [get_pins -leaf -of_objects $un -filter {DIRECTION == IN}]]"
set d [dict create]
foreach p [get_pins -leaf -of_objects $un -filter {DIRECTION == IN}] { dict incr d [lindex [split [get_cells -of_objects $p] /] 1] }
puts "CHK_ALWAYS_ON_LOADS_BY_TOP $d"
set useq [get_cells -of_objects [get_pins -leaf -of_objects $un -filter {DIRECTION == IN}]]
set gseq [get_cells -of_objects [get_pins -leaf -of_objects $go -filter {DIRECTION == IN}]]
foreach {lab f t} [list always_on_to_gated $useq $gseq gated_to_always_on $gseq $useq] {
  foreach tt {setup hold} {
    set p [get_timing_paths -$tt -max_paths 1 -from $f -to $t -quiet]
    if {[llength $p]} {
      puts "CHK_CROSS $lab $tt slack=[get_property SLACK $p] skew=[get_property SKEW $p] from=[get_property STARTPOINT_PIN $p] to=[get_property ENDPOINT_PIN $p]"
    } else { puts "CHK_CROSS $lab $tt none" }
  }
}
puts "CHK_DONE"
