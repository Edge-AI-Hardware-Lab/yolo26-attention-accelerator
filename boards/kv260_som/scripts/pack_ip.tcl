# pack_ip.tcl -- Packages the RTL of the attention engine (y26_attn_top) as a Vivado IP (user:ip:y26_attn_top:1.0) for the platform block design.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: vivado -mode batch -source pack_ip.tcl -tclargs <rtl_dir> <ip_out_dir> <core_revision>
set rtl [lindex $argv 0]
set out [lindex $argv 1]
set rev [lindex $argv 2]
set part xck26-sfvc784-2LV-c
set files {y26_attn_top.v y26_axil_regs.v y26_attn_core.v y26_axi_rd.v y26_axi_wr.v y26_fifo.v
           y26_ram_sdp.v y26_qk_pair.v y26_addtree.v y26_expu.v y26_exp_lut.v y26_macc.v y26_norm.v}
file mkdir $out
create_project -force pkg_y26 ${out}_pkgprj -part $part
foreach f $files { add_files -norecurse $rtl/$f }
set_property top y26_attn_top [current_fileset]
update_compile_order -fileset sources_1
ipx::package_project -root_dir $out -vendor user -library ip -taxonomy /UserIP -import_files -force [current_project]
set core [ipx::current_core]
set_property name y26_attn_top $core
set_property version 1.0 $core
set_property display_name "YOLO26 INT8 attention engine" $core
set_property description "INT8 attention core (QK, softmax, AV) for YOLO26 n/s/m beside the DPUCZDX8G" $core
foreach bi {s_axi m_axi} { catch { ipx::associate_bus_interfaces -busif $bi -clock aclk $core } }
catch { ipx::associate_bus_interfaces -clock aclk -reset aresetn $core }
set_property core_revision $rev $core
puts "Y26_PKG_BUSIFS [get_property NAME [ipx::get_bus_interfaces -of_objects $core]]"
foreach mm [ipx::get_memory_maps -of_objects $core] {
    foreach ab [ipx::get_address_blocks -of_objects $mm] {
        puts "Y26_PKG_MEMMAP [get_property NAME $mm]/[get_property NAME $ab] range=[get_property RANGE $ab]"
    }
}
foreach as [ipx::get_address_spaces -of_objects $core] {
    puts "Y26_PKG_ADDRSPACE [get_property NAME $as] width=[get_property WIDTH $as] range=[get_property RANGE $as]"
}
foreach p [ipx::get_user_parameters -of_objects $core] {
    puts "Y26_PKG_PARAM [get_property NAME $p]=[get_property VALUE $p]"
}
ipx::create_xgui_files $core
ipx::update_checksums $core
ipx::check_integrity $core
ipx::save_core $core
close_project
puts "Y26_PKG_DONE rev=$rev out=$out"
