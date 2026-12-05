# addr_y26.tcl -- Address map of the attention engine in overlay B150 (control at 0xB000_0000, data master limited to HP2 DDR_LOW), pasted by build.sh after the base assign_bd_address lines of gen_platform.tcl.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
puts "Y26_ADDR_BEGIN"
assign_bd_address -offset 0xB0000000 -range 4K [get_bd_addr_segs y26_attn_0/s_axi/reg0]
# data master: DDR_LOW only (32-bit addresses; buffers must lie below 2 GB), assigned explicitly
# like the base script does for its own masters; nothing else is auto-assigned.
assign_bd_address -target_address_space [get_bd_addr_spaces y26_attn_0/m_axi] [get_bd_addr_segs ps_e/SAXIGP4/HP2_DDR_LOW]
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces y26_attn_0/m_axi]] {
  if {![string match *DDR_LOW* [get_property NAME $seg]]} { catch { exclude_bd_addr_seg $seg } }
}
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps_e/Data]] {
  catch { puts "Y26_CTRL_MAP [get_property NAME $seg] OFFSET=[get_property OFFSET $seg] RANGE=[get_property RANGE $seg]" }
}
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces y26_attn_0/m_axi]] {
  catch { puts "Y26_DATA_MAP [get_property NAME $seg] OFFSET=[get_property OFFSET $seg] RANGE=[get_property RANGE $seg]" }
}
set y26_ok [expr {[get_property OFFSET [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps_e/Data] -filter {NAME =~ *y26_attn_0*}]] == 0xB0000000}]
if {!$y26_ok} { error "Y26_ADDR_FAIL engine control is not at 0xB0000000" }
validate_bd_design
puts "Y26_ADDR_DONE"
