# KV260 build: DPU B4096 + y26_attn in one bitstream (overlay B150)

Flow and reasons: `../../docs/COEXISTENCE.md`.

Layout the script expects (a Linux build server with Vivado and Vitis 2023.1):

```bash
mkdir -p $HOME/yolo26_amd/integ/{scripts,rtl_snapshot}
cp scripts/* $HOME/yolo26_amd/integ/scripts/
cp ../../hw/attention_int8/rtl/*.v $HOME/yolo26_amd/integ/rtl_snapshot/
export VIVADO_SETTINGS=<path>/Vivado/2023.1/settings64.sh VITIS_SETTINGS=<path>/Vitis/2023.1/settings64.sh
cd $HOME/yolo26_amd/integ
scripts/build.sh B150 clk_out1 300 all      # fetch ip xo platform link collect reports; about 1 h for the link
```

Steps: `fetch` clones DPU-PYNQ `design_contest_3.5` and XilinxBoardStore 2023.1 and downloads the DPU TRD;
`ip` packages the engine (`pack_ip.tcl`); `xo` builds the DPU kernel; `platform` makes the platform with the engine
injected (`inject_y26.tcl`, `addr_y26.tcl`); `link` runs `v++ -l`; `collect` copies `dpu.bit`, `dpu.hwh`,
`dpu.xclbin`; `reports` writes utilization, timing and clocks. `power_B150.tcl` gives the vectorless power estimate.
Vivado work directories go to `/tmp/y26_integ_$USER/<variant>`.

`build_record_B150/` is the record of the released build: the generated `gen_platform_B150.tcl` and its diff
against the stock file, `prj_config_B150`, `y26_syslink.ini`, `arch.json`, the address map, and the routed
utilization, timing, clock and power reports. Release binaries: SHA256 in the Release `SHA256SUMS`
(`dpu.bit` md5 dbc608d7...).

## Overlay B150G (optional, FPS/W line only)

`scripts/build_B150G.sh` builds B150G = B150 plus one BUFGCE clock enable on the engine clock and an AXI GPIO at
0xB001_0000 that switches it (`inject_y26_B150G.tcl`, `addr_y26_B150G.tcl`, `post_reports_B150G.tcl`,
`check_gate_B150G.tcl`). It reuses the engine IP, `dpu.xo` and `prj_config` of the B150 build:

```bash
scripts/build_B150G.sh B150G clk_out1 300 platform link collect reports refreports
```

`build_record_B150G/` is the record of the released B150G build (generated platform Tcl and its diffs against the
stock file and against B150, address map, routed timing, utilization, clock, DRC and methodology reports;
`dpu.bit` md5 2596b706...). B150G is used only for the FPS/W line of AMD's yolox-nano; every other result uses B150
(`../../docs/B150G.md`).
