# power_B150.tcl -- Vivado vectorless power estimate of the routed B150 design (default settings, flat and hierarchical reports).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: vivado -mode batch -nojournal -source power_B150.tcl -tclargs <routed.dcp> <out_dir>
set dcp [lindex $argv 0]
set out [lindex $argv 1]
file mkdir $out
open_checkpoint $dcp
# Default Vivado settings (vectorless, default toggle rates), so the number is comparable with a plain report_power.
report_power -file $out/power_B150_default.rpt
report_power -hierarchical_depth 4 -file $out/power_B150_hier.rpt
puts "POWER_DONE"
