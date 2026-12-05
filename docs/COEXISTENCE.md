# A custom PL accelerator next to the AMD DPU on the Kria KV260

This is the recipe that produced overlay B150 (DPU B4096 + the INT8 attention engine) and ran on the board with the
DPU output bit-identical to the stock DPU-PYNQ overlay. Scripts: `boards/kv260_som/scripts/`.

## 1. Build with the official DPU-PYNQ / Vitis flow

- Start from DPU-PYNQ branch `design_contest_3.5`, `boards/kv260_som`, with Vivado and Vitis 2023.1, the
  `XilinxBoardStore` branch 2023.1 and the DPUCZDX8G TRD of the Vitis AI 3.0 release (`build.sh fetch`).
- Keep the stock `dpu_conf.vh` (B4096) and the stock `prj_config` DPU connectivity (`M_AXI_GP0:HPC0`,
  `M_AXI_HP0:HP0`, `M_AXI_HP2:HP1`, 300 / 600 MHz). The DPU fingerprint stays 0x101000056010407, so every xmodel
  compiled for the stock KV260 arch runs unchanged.
- Hand-built block designs that bypass this flow gave bitstreams that hung the APU on the first DPU run in our earlier
  attempts; the official flow did not.

## 2. Put the custom IP in the platform, not in the v++ link

`build.sh platform` pastes `inject_y26.tcl` and `addr_y26.tcl` into a copy of `gen_platform.tcl`:

- The engine is a static block-design IP of the platform. A v++ RTL kernel would be listed as a compute unit, XRT /
  zocl would own register 0x00 as `ap_ctrl`, and v++ would place its control slave itself.
- Control: `M_AXI_HPM1_FPD` -> AXI interconnect -> engine `s_axi` at **0xB000_0000** (4 KB). Keep custom control
  slaves inside the 32-bit HPM apertures; a DPU control slave auto-assigned above 4 GB (0x4_0000_0000) wedged the APU
  on the first VART execute in an earlier build.
- Data: engine `m_axi` -> full AXI register slice -> interconnect -> `S_AXI_HP2_FPD` (128 bit), DDR_LOW only (buffers
  below 2 GB). The DPU keeps HPC0, HP0 and HP1.
- `HP2` and `HPM1_FPD` are removed from `PFM.AXI_PORT`, so v++ cannot give them to the DPU.
- One clock for control and data (platform `clk_out1`, 150 MHz with fclk0 = 100 MHz): no clock converter.

Address map of B150 (from the hwh): DPU 0x8001_0000, interrupt controller 0x8000_0000, engine 0xB000_0000.

## 3. Board side

- **Set PL clock 0 after loading the overlay.** PYNQ leaves fclk0 at 66.67 MHz with this overlay family, so the DPU
  runs at 200 instead of 300 MHz (and the engine at 100 instead of 150). `kv260/cpp/launch.py` writes
  `pynq.Clocks.fclk0_mhz = 100` right after `DpuOverlay(...)` and before any runner exists. Measured effect: 1.5x DPU
  throughput, outputs bit-identical.
- **Use cacheable buffers.** `pynq.allocate` buffers are write-combined by default: reading 64 KB took 452 us against
  20 us with `cacheable=1`, and VART input arrays in such buffers slowed two DPU graphs by about 0.8 ms each. The C++
  program allocates XRT buffer objects with the cacheable flag and flushes / invalidates explicitly.
- Drive the engine by MMIO (`/dev/mem` at 0xB000_0000): write the descriptors, START, sleep for the known run time,
  then poll STATUS. Start the engine before the host glue of the next stage to hide its latency.
- Check the DPU against the stock overlay on fixed inputs before trusting a new bitstream (`kv260/integ/integ_bringup.py`
  does this, then runs the engine golden cases and a concurrent DPU + engine stress).

## 4. What timing allowed

The engine closes at 200 MHz out of context but not beside the DPU B4096 (the DPU 600 MHz clock and 83 % DSP use
leave no margin; WNS -1.011 ns after the first router pass). 150 MHz closed (engine clock +0.148 ns) and costs under
2 % end-to-end FPS.

## 5. DPU hangs that are not caused by the custom IP

A model can hang the DPU by itself: concats whose inputs need requantization at a large feature map (see
`CONCAT_FIX.md`). On the KV260 this ends in a VART timeout; on a board running VART without XRT it froze the whole
board. Check every xmodel before the first board run.
