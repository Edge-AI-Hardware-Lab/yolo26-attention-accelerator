# inject_y26.tcl -- Block-design commands that add the INT8 attention engine as a static IP to the DPU-PYNQ KV260 platform (clock, reset, HPM1_FPD control and HP2 data ports), pasted by build.sh into gen_platform.tcl.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
puts "Y26_INJECT_BEGIN engclk=@ENGCLK@ engrst=@ENGRST@"
set y26_clk [get_bd_pins clk_wiz_0/@ENGCLK@]
set y26_prst [get_bd_pins @ENGRST@/peripheral_aresetn]
set y26_irst [get_bd_pins @ENGRST@/interconnect_aresetn]

# --- free PS ports: M_AXI_HPM1_FPD (control), S_AXI_HP2_FPD (data, 128 bit) ---
set_property -dict [list \
  CONFIG.PSU__USE__M_AXI_GP1 {1} \
  CONFIG.PSU__USE__S_AXI_GP4 {1} \
  CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
] [get_bd_cells ps_e]

# --- the engine (default parameters: Q_PAR 4, N_MAX 512, EB 10, RAM_STYLE block) ---
create_bd_cell -type ip -vlnv user:ip:y26_attn_top:1.0 y26_attn_0
foreach p {Q_PAR N_MAX EB ADDR_W RAM_STYLE} {
  catch { puts "Y26_PARAM $p=[get_property CONFIG.$p [get_bd_cells y26_attn_0]]" }
}
connect_bd_net $y26_clk  [get_bd_pins y26_attn_0/aclk]
connect_bd_net $y26_prst [get_bd_pins y26_attn_0/aresetn]
connect_bd_net $y26_clk  [get_bd_pins ps_e/maxihpm1_fpd_aclk]
connect_bd_net $y26_clk  [get_bd_pins ps_e/saxihp2_fpd_aclk]

# --- control: PS M_AXI_HPM1_FPD (AXI4, 128 bit) -> interconnect (width + protocol conversion) -> s_axi ---
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 y26_ctrl_ic
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells y26_ctrl_ic]
foreach p {ACLK S00_ACLK M00_ACLK} { connect_bd_net $y26_clk [get_bd_pins y26_ctrl_ic/$p] }
connect_bd_net $y26_irst [get_bd_pins y26_ctrl_ic/ARESETN]
foreach p {S00_ARESETN M00_ARESETN} { connect_bd_net $y26_prst [get_bd_pins y26_ctrl_ic/$p] }
connect_bd_intf_net [get_bd_intf_pins ps_e/M_AXI_HPM1_FPD] [get_bd_intf_pins y26_ctrl_ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins y26_ctrl_ic/M00_AXI] [get_bd_intf_pins y26_attn_0/s_axi]

# --- data: m_axi -> full register slice -> interconnect -> PS S_AXI_HP2_FPD ---
# The slice registers every channel in both directions (no throughput loss): it cuts the two
# unregistered paths of SPEC 6.3 (write-FIFO LUTRAM -> WDATA, FIFO level -> RREADY) from the PS pins.
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_register_slice:2.1 y26_data_rs
connect_bd_net $y26_clk  [get_bd_pins y26_data_rs/aclk]
connect_bd_net $y26_prst [get_bd_pins y26_data_rs/aresetn]
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 y26_data_ic
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells y26_data_ic]
foreach p {ACLK S00_ACLK M00_ACLK} { connect_bd_net $y26_clk [get_bd_pins y26_data_ic/$p] }
connect_bd_net $y26_irst [get_bd_pins y26_data_ic/ARESETN]
foreach p {S00_ARESETN M00_ARESETN} { connect_bd_net $y26_prst [get_bd_pins y26_data_ic/$p] }
connect_bd_intf_net [get_bd_intf_pins y26_attn_0/m_axi]     [get_bd_intf_pins y26_data_rs/S_AXI]
connect_bd_intf_net [get_bd_intf_pins y26_data_rs/M_AXI]    [get_bd_intf_pins y26_data_ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins y26_data_ic/M00_AXI]  [get_bd_intf_pins ps_e/S_AXI_HP2_FPD]
puts "Y26_INJECT_CONNECTED"
