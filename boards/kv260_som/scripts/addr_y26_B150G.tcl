# addr_y26_B150G.tcl -- Address map of overlay B150G: the B150 map plus the clock-enable GPIO at 0xB001_0000, pasted by build_B150G.sh into gen_platform.tcl.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
puts "Y26_ADDR_BEGIN"
assign_bd_address -offset 0xB0000000 -range 4K [get_bd_addr_segs y26_attn_0/s_axi/reg0]
assign_bd_address -offset 0xB0010000 -range 4K [get_bd_addr_segs y26g_gpio/S_AXI/Reg]
# data master: DDR_LOW only (32-bit addresses; buffers must lie below 2 GB), assigned explicitly (as B150)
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
set y26g_ok [expr {[get_property OFFSET [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps_e/Data] -filter {NAME =~ *y26g_gpio*}]] == 0xB0010000}]
if {!$y26g_ok} { error "Y26G_ADDR_FAIL clock-enable GPIO is not at 0xB0010000" }
validate_bd_design
# after validation: the gated clock must carry the clock domain and frequency of the engine clock (no converter)
foreach p [list y26g_bufgce/BUFGCE_I y26g_bufgce/BUFGCE_O y26_attn_0/aclk y26_ctrl_ic/M00_ACLK y26_ctrl_ic/S00_ACLK ps_e/saxihp2_fpd_aclk ps_e/maxihpm1_fpd_aclk] {
  catch { puts "Y26G_CLKPIN $p FREQ_HZ=[get_property CONFIG.FREQ_HZ [get_bd_pins $p]] CLK_DOMAIN=[get_property CONFIG.CLK_DOMAIN [get_bd_pins $p]]" }
}
set y26g_di [get_property CONFIG.CLK_DOMAIN [get_bd_pins y26g_bufgce/BUFGCE_I]]
set y26g_do [get_property CONFIG.CLK_DOMAIN [get_bd_pins y26g_bufgce/BUFGCE_O]]
if {$y26g_di ne $y26g_do} { error "Y26G_DOMAIN_FAIL gated clock domain $y26g_do differs from $y26g_di" }
puts "Y26G_ADDR_DONE"
puts "Y26_ADDR_DONE"
