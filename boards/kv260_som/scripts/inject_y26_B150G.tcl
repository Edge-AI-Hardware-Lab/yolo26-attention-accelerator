# inject_y26_B150G.tcl -- Block-design commands of overlay B150G: the B150 engine injection plus a BUFGCE clock enable, its AXI GPIO control and a gated-clock witness counter.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
puts "Y26_INJECT_BEGIN engclk=@ENGCLK@ engrst=@ENGRST@ variant=B150G"
set y26_clk [get_bd_pins clk_wiz_0/@ENGCLK@]
set y26_prst [get_bd_pins @ENGRST@/peripheral_aresetn]
set y26_irst [get_bd_pins @ENGRST@/interconnect_aresetn]

# --- free PS ports: M_AXI_HPM1_FPD (control), S_AXI_HP2_FPD (data, 128 bit) (as B150) ---
set_property -dict [list \
  CONFIG.PSU__USE__M_AXI_GP1 {1} \
  CONFIG.PSU__USE__S_AXI_GP4 {1} \
  CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
] [get_bd_cells ps_e]

# --- clock enable of the engine island ---
create_bd_cell -type ip -vlnv xilinx.com:ip:util_ds_buf:2.2 y26g_bufgce
set_property CONFIG.C_BUF_TYPE {BUFGCE} [get_bd_cells y26g_bufgce]
connect_bd_net $y26_clk [get_bd_pins y26g_bufgce/BUFGCE_I]
set y26_gclk [get_bd_pins y26g_bufgce/BUFGCE_O]

create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 y26g_gpio
set_property -dict [list CONFIG.C_GPIO_WIDTH {1} CONFIG.C_ALL_OUTPUTS {1} CONFIG.C_DOUT_DEFAULT {0x00000000} \
  CONFIG.C_IS_DUAL {1} CONFIG.C_GPIO2_WIDTH {8} CONFIG.C_ALL_INPUTS_2 {1}] [get_bd_cells y26g_gpio]
connect_bd_net $y26_clk  [get_bd_pins y26g_gpio/s_axi_aclk]
connect_bd_net $y26_prst [get_bd_pins y26g_gpio/s_axi_aresetn]
create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic:2.0 y26g_not
set_property -dict [list CONFIG.C_OPERATION {not} CONFIG.C_SIZE {1}] [get_bd_cells y26g_not]
connect_bd_net [get_bd_pins y26g_gpio/gpio_io_o] [get_bd_pins y26g_not/Op1]
connect_bd_net [get_bd_pins y26g_not/Res] [get_bd_pins y26g_bufgce/BUFGCE_CE]

create_bd_cell -type ip -vlnv xilinx.com:ip:c_counter_binary:12.0 y26g_alive
set_property -dict [list CONFIG.Output_Width {24} CONFIG.CE {false} CONFIG.SCLR {false}] [get_bd_cells y26g_alive]
create_bd_cell -type ip -vlnv xilinx.com:ip:xlslice:1.0 y26g_alive_sl
set_property -dict [list CONFIG.DIN_WIDTH {24} CONFIG.DIN_FROM {23} CONFIG.DIN_TO {16}] [get_bd_cells y26g_alive_sl]
connect_bd_net $y26_gclk [get_bd_pins y26g_alive/CLK]
connect_bd_net [get_bd_pins y26g_alive/Q] [get_bd_pins y26g_alive_sl/Din]
connect_bd_net [get_bd_pins y26g_alive_sl/Dout] [get_bd_pins y26g_gpio/gpio2_io_i]

# --- the engine (default parameters: Q_PAR 4, N_MAX 512, EB 10, RAM_STYLE block), on the gated clock ---
create_bd_cell -type ip -vlnv user:ip:y26_attn_top:1.0 y26_attn_0
foreach p {Q_PAR N_MAX EB ADDR_W RAM_STYLE} {
  catch { puts "Y26_PARAM $p=[get_property CONFIG.$p [get_bd_cells y26_attn_0]]" }
}
connect_bd_net $y26_gclk [get_bd_pins y26_attn_0/aclk]
connect_bd_net $y26_prst [get_bd_pins y26_attn_0/aresetn]
connect_bd_net $y26_clk  [get_bd_pins ps_e/maxihpm1_fpd_aclk]
connect_bd_net $y26_gclk [get_bd_pins ps_e/saxihp2_fpd_aclk]

# --- control: PS M_AXI_HPM1_FPD -> interconnect 1x2: M00 engine s_axi (gated side), M01 GPIO (always on) ---
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 y26_ctrl_ic
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {2}] [get_bd_cells y26_ctrl_ic]
foreach p {ACLK S00_ACLK M01_ACLK} { connect_bd_net $y26_clk [get_bd_pins y26_ctrl_ic/$p] }
connect_bd_net $y26_gclk [get_bd_pins y26_ctrl_ic/M00_ACLK]
connect_bd_net $y26_irst [get_bd_pins y26_ctrl_ic/ARESETN]
foreach p {S00_ARESETN M00_ARESETN M01_ARESETN} { connect_bd_net $y26_prst [get_bd_pins y26_ctrl_ic/$p] }
connect_bd_intf_net [get_bd_intf_pins ps_e/M_AXI_HPM1_FPD] [get_bd_intf_pins y26_ctrl_ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins y26_ctrl_ic/M00_AXI] [get_bd_intf_pins y26_attn_0/s_axi]
connect_bd_intf_net [get_bd_intf_pins y26_ctrl_ic/M01_AXI] [get_bd_intf_pins y26g_gpio/S_AXI]

# --- data: m_axi -> full register slice -> interconnect -> PS S_AXI_HP2_FPD (as B150), all on the gated clock ---
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_register_slice:2.1 y26_data_rs
connect_bd_net $y26_gclk [get_bd_pins y26_data_rs/aclk]
connect_bd_net $y26_prst [get_bd_pins y26_data_rs/aresetn]
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 y26_data_ic
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells y26_data_ic]
foreach p {ACLK S00_ACLK M00_ACLK} { connect_bd_net $y26_gclk [get_bd_pins y26_data_ic/$p] }
connect_bd_net $y26_irst [get_bd_pins y26_data_ic/ARESETN]
foreach p {S00_ARESETN M00_ARESETN} { connect_bd_net $y26_prst [get_bd_pins y26_data_ic/$p] }
connect_bd_intf_net [get_bd_intf_pins y26_attn_0/m_axi]     [get_bd_intf_pins y26_data_rs/S_AXI]
connect_bd_intf_net [get_bd_intf_pins y26_data_rs/M_AXI]    [get_bd_intf_pins y26_data_ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins y26_data_ic/M00_AXI]  [get_bd_intf_pins ps_e/S_AXI_HP2_FPD]
foreach p [list y26g_bufgce/BUFGCE_O y26g_bufgce/BUFGCE_I] {
  catch { puts "Y26G_CLKPIN $p FREQ_HZ=[get_property CONFIG.FREQ_HZ [get_bd_pins $p]] CLK_DOMAIN=[get_property CONFIG.CLK_DOMAIN [get_bd_pins $p]]" }
}
puts "Y26G_GATE_CONNECTED"
puts "Y26_INJECT_CONNECTED"
