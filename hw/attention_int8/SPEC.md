# y26_attn: INT8 attention engine for YOLO26 n/s/m on the KV260

Status of every part:

| Part | Status |
|---|---|
| Integer math (section 2) | **Defined and run**: `golden/attn_golden.py` |
| Accuracy against float attention (section 8) | **Measured** (error metrics and COCO mAP) |
| RTL (`rtl/`) | **Simulated bit-exact against the golden vectors (Icarus, Verilator, xsim) and synthesized, placed and routed out of context** (`README.md`, section "Verification status"). Built beside the DPU in overlay B150 and run on the board (`README.md`) |
| Testbench (`tb/`) | **Run and extended** until every non-equivalent mutant of the mutation test died (same README section) |
| Cycle counts, clock, resources (section 6) | Section 6 holds the arithmetic and the estimates. **Measured:** cycle counts from simulation (n 182,920 clocks for both blocks, s and m 365,836, ideal bus), and the out-of-context result (200 MHz met, 7,832 LUT, 12,223 FF, 325 DSP48E2, 16 RAMB36 + 4 RAMB18). Clock and area beside the DPU: `README.md` and `boards/kv260_som/` |
| Integration (section 7) | Recipe; built as overlay B150 (`boards/kv260_som/`) |

## 1. What the engine does

The model keeps the real YOLO26 attention. The DPU runs every convolution in the split graphs of `train/train_qat.py` (`SegA`, `SegB`, `SegC`, with the head merged into `SegB` and `SegC`); the two attention cores run here. `qkv` is a DPU output tensor of `SegA` (block 1) and of `SegB` (block 2). One engine run = one attention block:

```
o[i, c] = sum_j v[j, c] * softmax_j( scale * q[i, :] . k[j, :] )      per head
```

Input: the INT8 `qkv` tensor that a DPU graph wrote (NHWC, one fix_point `fq`). Outputs: `o` as INT8 at the fix_point `fo` that the next DPU graph expects for its `o` input, and `v` re-quantised to that graph's `fv` (pass-through). The `pe` conv, `proj` and the FFN stay on the DPU.

Dimensions, read from Ultralytics 8.4.0 (`extract_real.py`):

| Model | Attention blocks | Heads | key_dim | head_dim | Tokens (640 px) | qkv channels | MACs per block |
|---|---|---|---|---|---|---|---|
| YOLO26n | 2 (layers 10, 22) | 2 | 32 | 64 | 400 | 256 | 30.72 M |
| YOLO26s | 2 | 4 | 32 | 64 | 400 | 512 | 61.44 M |
| YOLO26m | 2 | 4 | 32 | 64 | 400 | 512 | 61.44 M |

key_dim 32 and head_dim 64 are the same for every size (heads = dim / 64, key_dim = head_dim / 2), so they are constants of the RTL. Heads and tokens are registers: **one bitstream serves n, s and m** and other input sizes (169 tokens at 416 px, up to `N_MAX` = 512).

## 2. Integer math (the definition; `golden/attn_golden.py` is the executable copy)

Constants: `KD` = 32, `HD` = 64, `FB` = 8 (fraction bits of the exponent), `EB` = 10 (bits of a softmax weight; 8 is supported), `>>` is an arithmetic shift (floor). All values are integers.

Registers of a run: `N` (tokens), `NH` (heads), `KMUL` (16 bit, unsigned), `KSH` (0..31), `OSH` (signed 5 bit) = `fo - fq`, `VSH` (signed 4 bit) = `fv - fq`.

For each head, with `q[i,d]`, `k[j,d]`, `v[j,c]` signed INT8:

| Step | Definition | Range, width in the RTL |
|---|---|---|
| 2.1 score | `S[i,j] = sum_{d<32} q[i,d] * k[j,d]` | \|S\| <= 2^19, signed 21 bit |
| 2.2 maximum | `M[i] = max_j S[i,j]` | signed 21 bit |
| 2.3 distance | `T[i,j] = M[i] - S[i,j]` | 0 <= T < 2^20, 21 bit |
| 2.4 exponent | `U[i,j] = min( (T * KMUL) >> KSH , 8191 )` | product 37 bit, U 13 bit; `f = U & 255`, `g = U >> 8` |
| 2.5 weight | `E[i,j] = 0` if `g > EB + 1`, else `(LUT[f] + 2^(15-EB+g)) >> (16-EB+g)` | 0 <= E <= 2^EB, EB+1 bit; round half up |
| 2.6 sums | `Z[i] = sum_j E[i,j]` ; `A[i,c] = sum_j E[i,j] * v[j,c]` | 2^EB <= Z <= N * 2^EB (EB+10 bit); \|A\| <= N * 2^(EB+7) (signed EB+17 bit, N <= 512) |
| 2.7 reciprocal | `bl = bit_length(Z)` ; `R = min( floor(2^(16+bl) / Z) , 131071 )` | 65536 <= R <= 131071, 17 bit |
| 2.8 output | `sh = min(16 + bl - OSH, EB + 34)` ; `o[i,c] = clip( (A[i,c] * R + 2^(sh-1)) >> sh , -128, 127 )` | product signed EB+35 bit; round half up; saturate |
| 2.9 v pass-through | `w[j,c] = clip( v << VSH , -128, 127)` if `VSH >= 0`, else `clip( (v + 2^(-VSH-1)) >> -VSH , -128, 127)` | round half up; saturate |

- **LUT**: `LUT[f]` = the integer nearest to `2^16 * 2^(-f/256)`, f = 0..255 (`LUT[0]` = 65536, `LUT[128]` = 46341, `LUT[255]` = 32857). `exp_lut()` builds it with integer arithmetic only: x is the entry iff `(2x-1)^256 <= 2^(4352-f) < (2x+1)^256`. The table is in `golden/vectors/exp_lut.txt` and in the generated `rtl/y26_exp_lut.v` (sha256 of the comma-joined values `2896eda4...11ca`).
- **KMUL, KSH** (`kmul_ksh(scale, fq)`): `beta = scale * 2^(-2 fq) * log2(e) * 256`, `KSH = 15 - floor(log2(beta))` clamped to 0..31, `KMUL = round(beta * 2^KSH)`. With `scale` = 32^-0.5 and `fq` = 4: KMUL = 33428, KSH = 17. `U` is the softmax exponent in units of 1/256 octave, so `E` is `2^EB * exp(-(x_max - x))`.
- The largest weight of a row is always exactly `2^EB` (T = 0), so `Z >= 2^EB` and the division never sees 0.
- `R` is a 17-bit reciprocal normalised by `bl`; its relative error is below 2^-16, and the clamp to 131071 only acts when Z is a power of two.
- Rounding everywhere is "half up" (`floor(x + 0.5)`), the rule vai_q_pytorch uses for activations.
- No step can overflow its register: the bounds in the right column are asserted on every call of the golden model.

Every head is independent. The block result is the concatenation over heads (section 3).

## 3. Tensors in DDR

All tensors are the NHWC INT8 buffers the DPU graphs use; token `n = y * W + x`.

| Tensor | Bytes per token | Byte address |
|---|---|---|
| qkv (input) | `NH * 128` | `IN_ADDR + n * NH * 128 + h * 128 + r`; r in 0..31 = q, 32..63 = k, 64..127 = v |
| o (output) | `NH * 64` | `OUT_O + n * NH * 64 + h * 64 + c` |
| v (output) | `NH * 64` | `OUT_V + n * NH * 64 + h * 64 + c` |

- This is the channel order of `qkv.view(B, heads, 2*key_dim + head_dim, N)` in Ultralytics and of `attention_core()` in `train_qat.py`.
- 128-bit AXI beats, byte `a` of a 16-byte word in bits `[8*(a % 16) +: 8]`.
- `IN_ADDR` must be a multiple of 128 and `OUT_O`, `OUT_V` multiples of 64 (page-aligned `pynq.allocate` buffers are). Then no burst crosses a 4 KB boundary. A wrong alignment, N = 0, N > N_MAX, heads = 0 or heads > 8 ends the run at once with `ERR[0]`.
- 32-bit addresses: the buffers must lie below 4 GB (the HP port sees DDR_LOW).

## 4. Microarchitecture

### 4.1 Blocks (files in `rtl/`)

| Module | Function |
|---|---|
| `y26_attn_top` | AXI4-Lite slave + core + soft-reset sequencer; one clock |
| `y26_axil_regs` | register map; write channel = canonical AXI4-Lite write FSM (AW and W accepted in either order) |
| `y26_attn_core` | scheduler, Q/K/V/score memories, QK pass, AV pass, v pass-through |
| `y26_axi_rd` | AXI4 read master: one 8-beat burst per (token, head), up to 4 outstanding |
| `y26_axi_wr` + `y26_fifo` | AXI4 write master: 4-beat bursts, store and forward, checksum |
| `y26_qk_pair` + `y26_addtree` | two query lanes against one key word, two INT8 products per DSP48E2 |
| `y26_expu` + `y26_exp_lut` | steps 2.3 to 2.5 for one lane |
| `y26_macc` | one multiply-accumulate of step 2.6 (accumulator inside the DSP48E2) |
| `y26_norm` | snapshot of the accumulators, steps 2.7 and 2.8, output beats |
| `y26_ram_sdp` | simple dual-port RAM with output register |

### 4.2 Schedule of one head

`Q_PAR` = 4 queries are processed at once; `NB = ceil(N / Q_PAR)` batches.

1. **Load**: N bursts of 8 beats (q 2 beats, k 2, v 4) fill the Q, K and V memories. Each v beat is re-quantised (2.9) and goes to the write FIFO: the v output tensor is written during the load.
2. **Sweeps** b = 0 .. NB. A sweep addresses token j = 0 .. N-1, one per clock, and runs two passes at once:
   - QK pass for batch b: one key word per clock, `Q_PAR` dot products (2.1) into the score memory, running maximum (2.2);
   - AV pass for batch b-1: scores back from the score memory, steps 2.3 to 2.5, then `Q_PAR * 64` multiply-accumulates with one value word per clock (2.6).
   The passes overlap, so a head costs `NB + 1` sweeps and the engine does `Q_PAR * 96` = 384 INT8 multiplies per clock.
3. **Gap** of 17 clocks between sweeps: the Q registers of the next batch are loaded (gap clocks 2 to 7), and at gap clock 16 the maxima go to the AV pass and the accumulators go to the normaliser (snapshot). The sweep waits here if the normaliser is still busy.
4. **Normaliser** (`y26_norm`), in the background of the next sweep: per lane the 18-step divide of 2.7, then 64 outputs through one DSP48E2 (2.8), 4 beats per token into the write FIFO. About 96 clocks per lane.
5. **Flush**: after the last batch the head waits until the normaliser is idle, the FIFO is empty and every B response has arrived.

Lanes beyond the last token (N not a multiple of `Q_PAR`) get q = 0 and are not written out.

### 4.3 Memories

| Memory | Width x depth | Primitive (N_MAX = 512) | Written | Read |
|---|---|---|---|---|
| Q | 256 x 512 | 4 BRAM36 (or 4 URAM) | load | gap (next batch) |
| K | 256 x 512 | 4 BRAM36 (or 4 URAM) | load | every sweep clock |
| V | 512 x 512 | 8 BRAM36 (or 8 URAM) | load | every sweep clock |
| scores | `Q_PAR * 21` x 512 | 1.5 BRAM36 | QK pass, address j at clock j + 11 | AV pass, address j at clock j |
| write FIFO | 128 x 32, 32 x 8 | LUTRAM | | |

- `RAM_STYLE` = "block" or "ultra" selects BRAM or URAM for Q, K and V. The choice waits for the utilization report of the B4096 platform build.
- Every RAM has a registered read (latency 2) and one write port. No RAM is read and written at the same address in the same clock: Q/K/V are written only during the load; the score memory is read 11 clocks before the same address is rewritten.

### 4.4 Pipelines

Counted from the clock c in which token j is addressed:

| Path | Stages | Clock |
|---|---|---|
| key address to score | RAM 2, key register, multiply, product, 5 adder-tree levels, final add | c + 11 |
| score address to weight E | RAM 2, T, multiply by KMUL, product, U, table, round | c + 8 |
| value word | addressed at c + 7, valid at c + 9, together with E | c + 9 |
| E * v into the accumulator | DSP input, multiply, accumulate | c + 12 |
| normaliser | index, 2-stage 256:1 multiplexer, DSP input, multiply, add rounding constant, shift x8, shift 0..7, saturate, byte | 8 |

- **Two products per DSP in the QK pass**: `x = qa * 2^18 + qb` (27 bit, constant during a sweep), `p = x * k`; then `qb * k = p[15:0]` and `qa * k = p[33:18] + p[17]`. The `+ p[17]` corrections of the 32 dimensions are added once as a population count.
- **AV pass**: 256 `y26_macc`, written as the UG901 template so that A/B, M and P registers and the synchronous load stay inside the DSP48E2. E is copied 4 times per lane (fan-out 16 each).
- Valid bits travel in shift registers that are reset; data registers are not reset.
- No `%` or `/` anywhere; addresses advance by adding strides.

### 4.5 AXI4 master and soft reset

- Read: `ARLEN` = 7, `ARSIZE` = 4, INCR, at most 4 bursts outstanding, one ID. `RREADY` follows the room in the write FIFO, so the bus is paused, never overrun.
- Write: `AWLEN` = 3, all strobes on. A burst address is queued together with the last of its 4 beats, so AW is issued only when the whole burst is stored. `BREADY` = 1.
- `CHK`: rotate-xor checksum of every W beat in bus order (per head: v of all tokens, then o of all tokens). The golden model computes the same value, so a board run can be checked without reading the buffers.
- Soft reset (`CTRL[1]`): no new AR or AW; the beats still due are accepted and dropped; a W burst in flight is completed; when nothing is outstanding the core is reset for 4 clocks. `STATUS[3]` (RIP) is high during the sequence. `aresetn` must not be pulsed during a run.

### 4.6 Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `Q_PAR` | 4 | query lanes, 2 or 4 (even) |
| `N_MAX` | 512 | token memory depth, a power of two, at most 512 (accumulator and DSP widths) |
| `EB` | 10 | weight bits, 8 to 10 (the normaliser product must fit one 27 x 18 DSP) |
| `RAM_STYLE` | "block" | "block" or "ultra" for Q, K, V |
| `ADDR_W` | 32 | AXI address width |

## 5. Register map (AXI4-Lite, base 0xB000_0000 on `M_AXI_HPM1_FPD`, range 4 KB)

| Offset | Name | Access | Content |
|---|---|---|---|
| 0x00 | CTRL | W | [0] START (pulse; ignored while BUSY or RIP), [1] SRST (pulse), [2] IRQ_EN (RW) |
| 0x04 | STATUS | R | [0] BUSY, [1] DONE (sticky; write 1 to clear; cleared by START), [2] ERR, [3] RIP, [4] IDLE |
| 0x08 | ID | R | 0x59323641 ("Y26A") |
| 0x0C | VERSION | R | 0x00010000 |
| 0x10 | SCRATCH | RW | |
| 0x14 / 0x18 / 0x1C | IN_ADDR / OUT_O / OUT_V | RW | physical addresses (section 3) |
| 0x20 / 0x24 | N_TOK / N_HEADS | RW | 1..N_MAX / 1..8 |
| 0x28 / 0x2C | KMUL / KSH | RW | [15:0] / [4:0] |
| 0x30 / 0x34 | OSH / VSH | RW | [4:0] / [3:0], two's complement |
| 0x38 | CYCLES | R | clocks of the last run |
| 0x3C | ERR | R | [0] bad configuration, [1] RRESP, [2] RLAST position, [3] BRESP, [4] FIFO overflow, [5] push collision, [6] START ignored |
| 0x40 | BUILD | R | {EB[7:0], Q_PAR[7:0], N_MAX[15:0]} |
| 0x44 | CHK | R | checksum of the last run |
| 0x48 | BUILD2 | R | {32, 64} (key_dim, head_dim) |
| 0x4C | IRQ_STAT | R/W1C | [0] run finished; `irq = IRQ_EN & IRQ_STAT[0]` |
| 0x50 | DBG | R | core state word |

The configuration is copied at START (a write during a run has no effect on it). Every register is in the read mux, zero-extended.

## 6. Speed and size (arithmetic and estimates, to be replaced by measurements)

### 6.1 Cycle model (from the RTL schedule; N = 400, Q_PAR = 4)

`cycles(head) = load + 17 + (NB + 1) * (max(N, 368) + 17) + about 440`, with `load = 8 N * r` and r = clocks per read beat (1.0 for an ideal bus, 1.25 assumed for the PS HP port). For N = 400: 3,200 to 4,000 + 42,117 + 457 = 45,800 to 46,600 clocks per head.

| Model | Heads x blocks | Clocks, both blocks | 200 MHz | 250 MHz | Target |
|---|---|---|---|---|---|
| YOLO26n | 2 x 2 | 183,000 to 186,000 | **0.92 to 0.93 ms** | 0.73 to 0.75 ms | 1 ms |
| YOLO26s | 4 x 2 | 366,000 to 373,000 | **1.83 to 1.86 ms** | 1.46 to 1.49 ms | (4 ms) |
| YOLO26m | 4 x 2 | 366,000 to 373,000 | **1.83 to 1.86 ms** | 1.46 to 1.49 ms | 4 ms |

- The `max(N, 368)` term: below about 368 tokens the single normaliser (about 96 clocks per lane) sets the sweep period, not N.
- Not in the table: the two register set-ups and polls per frame on the ARM, and the buffer hand-over between VART and the engine (section 7). They are measured on the board.
- `Q_PAR` = 2 halves the DSP count and doubles the sweeps: n 1.76 ms, s and m 3.5 ms at 200 MHz (m still inside 4 ms, n outside 1 ms).

### 6.2 Resources (estimates, not synthesized; XCK26 = 117,120 LUT, 234,240 FF, 144 BRAM36, 64 URAM, 1,248 DSP)

| Build | DSP48E2 | BRAM36 | URAM (if `RAM_STYLE` = "ultra") | LUT | FF |
|---|---|---|---|---|---|
| `Q_PAR` 4, `EB` 10 (default; n, s, m) | **325** (64 QK + 256 AV + 4 exponent + 1 normaliser), 26 % | 17.5, 12 % | 16 + 1.5 BRAM | 8k to 12k, about 9 % | about 14k, 6 % |
| `Q_PAR` 2, `EB` 10 | 163, 13 % | 17 | 16 + 1 BRAM | 5k to 7k | about 8k |

Largest LUT items in the default build (estimates): two-stage 256:1 multiplexer of the 27-bit snapshot 2.3k, adder trees 2.3k, exponent units 1.1k, v re-quantiser 0.6k, query packing adders 0.6k. The snapshot bank is 6.9k FF.

Beside the DPU: the B4096 figures of our platform were not known yet (the first platform build gives them). With the nominal B4096 (about 700 DSP at DSP48_USAGE_HIGH) the engine's 325 DSP leave about 220 free. If DSP or LUT is short, `Q_PAR` = 2 is the fallback for s and m.

### 6.3 Clock

- One clock for the engine and its two AXI ports. First build at **200 MHz** (`clk_wiz_0/clk_out5` of the DPU-PYNQ platform, which already exists at 200 MHz); then a bracket toward 250 MHz with a closing and a failing period.
- Every multiply has input, M and P registers; adder trees are registered per level; the normaliser's 46-bit shift is split in two stages.
- Paths to watch in the first timing report (not pipelined on purpose): the LUTRAM read of the write FIFO to `WDATA`, and FIFO level to `RREADY`. If they limit the clock, add an AXI register slice in the block design before changing the RTL.

## 7. Integration with the DPU-PYNQ official flow

Only the official flow gives a bit/hwh/xclbin trio that zocl accepts (hand-built block designs hung the APU). The engine is a static IP of the platform:

| Item | y26_attn |
|---|---|
| DPU | **B4096**, stock KV260 `dpu_conf.vh` (fingerprint 0x101000056010407, the zoo's) |
| IP clock | `clk_wiz_0/clk_out5` 200 MHz in the first build, `proc_sys_reset_4` (the released overlay B150 runs the engine at 150 MHz) |
| Control | `M_AXI_HPM1_FPD` clocked by `clk_out5`, **0xB000_0000** (inside the HPM1_FPD aperture), 4 KB |
| Data | `S_AXI_HP2_FPD`, 128 bit, DDR_LOW only, clocked by `clk_out5` |
| Interrupt | `irq` left open (the host polls STATUS) |

Build steps (Vivado and Vitis 2023.1; the scripts are in `boards/kv260_som/`):

1. Package `rtl/` as an IP (`ipx::package_project`, VLNV `user:ip:y26_attn_top:1.0`). The AXI interfaces are inferred from the `s_axi_*` / `m_axi_*` names; the clock carries `ASSOCIATED_BUSIF s_axi:m_axi`. Bump the revision after every RTL edit.
2. DPU-PYNQ branch `design_contest_3.5`, `boards/kv260_som`: keep the stock B4096 `dpu_conf.vh`; in `gen_platform.tcl` insert the injection block before `assign_bd_address`: enable `PSU__USE__M_AXI_GP1` and `PSU__USE__S_AXI_GP4` (128 bit), connect `maxihpm1_fpd_aclk` and `saxihp2_fpd_aclk` to `clk_out5`, one interconnect for control and one for data, then `assign_bd_address -offset 0xB0000000 -range 4K [get_bd_addr_segs y26_attn_0/s_axi/reg0]`, exclude every data segment except `HP2_DDR_LOW`, and remove HP2 and HPM1_FPD from `PFM.AXI_PORT` so that v++ cannot take them.
3. `gen_dpu_xo.tcl`, then `v++ -l` with `prj_config` and the strip-interconnects Tcl given in a config file (`sys_syslink.ini`, not on the command line). DPU clock 300/600 MHz first; if routing stalls in Phase 10 with strongly negative slack, lower the DPU clock, do not wait.
4. Check in `dpu.hwh`: engine at 0xB000_0000, DPU control at its stock 32-bit address, DPU fingerprint equal to the xmodels'.
5. Read the utilization and timing of the build: this fixes `RAM_STYLE` and confirms or changes `Q_PAR`.

Board run time (PYNQ 3.0.1):

- `DpuOverlay("dpu.bit")`; the three single-subgraph xmodels of the split model; `MMIO(0xB0000000, 0x1000)`. First read ID (0x59323641), then write and read SCRATCH (the first write tests the AXI4-Lite write channel on silicon).
- Three `pynq.allocate` buffers per block (qkv, o, v), physical addresses below 4 GB. `SegA` output qkv is copied (or produced) into the qkv buffer and flushed; engine run; o and v are invalidated and given to `SegB` as inputs; the same for block 2 between `SegB` and `SegC`.
- Registers per block, constant for a model: `fq` = fix_point of the qkv output tensor, `fo`, `fv` = fix_points of the o and v input tensors of the next graph (all from `tensor.get_attr("fix_point")`); `KMUL, KSH = kmul_ksh(key_dim ** -0.5, fq)`; `OSH = fo - fq`; `VSH = fv - fq`. `kmul_ksh` is plain Python and runs on the board.
- Bit-exact check on silicon: load `in.hex` of a golden case into the buffer, run, compare the buffers with `exp_o.hex` / `exp_v.hex` and `CHK` with the golden value, for 10 or more real images.

## 8. Accuracy of the integer attention (measured)

### 8.1 Integer attention against float attention, real tensors

Stock YOLO26 n/s/m, FP32, 4 COCO val2017 images, both blocks (24 tensors); fix_points from 64 train2017 images (rule "mse": `fq` = `fo` = `fv` = 4 for every block; rule "noclip": 3). Worst case over the 8 tensors of a size, errors in output LSB (`golden/vectors/metrics.json`):

| Size | EB | Max error, same INT8 input | Mean error | Max difference from the ideally rounded INT8 output | Outputs equal to the ideal | Cosine |
|---|---|---|---|---|---|---|
| n | 8 | 2.67 | 0.260 | 3 | 92.4 % | 0.99940 |
| n | **10** | 1.28 | 0.250 | 1 | 98.0 % | 0.99942 |
| s | 8 | 3.83 | 0.264 | 4 | 91.9 % | 0.99953 |
| s | **10** | 1.38 | 0.252 | 1 | 97.6 % | 0.99956 |
| m | 8 | 3.72 | 0.262 | 4 | 93.2 % | 0.99957 |
| m | **10** | 1.67 | 0.251 | 2 | 98.0 % | 0.99960 |

A mean error of 0.25 LSB is the rounding of an INT8 output itself. EB = 10 is the default because it removes the 3 to 4 LSB outliers of EB = 8 at almost no hardware cost; EB = 12 would gain little (max 0.7 LSB) and does not fit one DSP in the normaliser.

Against the float attention on the float (not yet quantised) qkv tensor the worst output differs by 11 to 24 LSB with the "mse" fix_point (it clips the largest qkv values) and by 2 to 4 LSB with "noclip", while the mean stays at 0.26 to 0.28 LSB. That difference belongs to the INT8 interface of the DPU graph, not to the engine; the mAP below shows it does not matter.

### 8.2 COCO val2017 mAP with the engine's integer attention patched in

Stock weights, FP32 everywhere except the two attention cores, accuracy harness (`harness/eval_coco.py --mode pt --stock`: 5000 images, 640 square, NMS-free decode, pycocotools). mAP50-95:

| Attention cores | YOLO26n | YOLO26s | YOLO26m |
|---|---|---|---|
| float, through the patched forward (reproduces the harness numbers: the patch is neutral) | 40.25 | 47.70 | 52.47 |
| INT8 qkv in, float softmax, INT8 o and v out | 40.27 | 47.65 | 52.45 |
| engine integer math, EB = 8 | 40.26 | 47.65 | 52.44 |
| **engine integer math, EB = 10 (default)** | **40.28** | **47.66** | **52.45** |
| EB = 10, fix_points by the "noclip" rule | 40.29 | 47.67 | 52.46 |
| **Change, engine (EB = 10) against float** | **+0.03** | **-0.04** | **-0.02** |

- The engine costs at most 0.05 mAP50-95 on any size; that is inside the run-to-run meaning of the second decimal (the INT8 interface alone moves the number by the same amount).
- These runs use the stock SiLU weights. They measure the engine, not the deployed model, whose convs are also INT8 and whose activation is LeakyReLU.
- Fix_points are static per block, calibrated on 64 train2017 images (never on val).


## 9. What has been checked, and what has not

| Check | Result |
|---|---|
| Golden model against an independent pure-Python-int implementation | equal on 1,794 queries of 28 synthetic cases, EB 8 and 10 |
| Torch port used for the mAP runs against the golden model | bit-equal on 10 cases (every mAP run) |
| RTL + bench, syntax and elaboration (slang 12.2 via pyslang) | 0 errors for the default build, for EB 8 / Q_PAR 2, and with all fault hooks; with `-Wextra` one width note in a function and one shadowed bench variable. **A lint: nothing was simulated** |
| RTL simulation (Icarus, Verilator, xsim) | **run, bit-exact on all cases** (`README.md`, "Verification status") |
| Mutation test of the bench (`verify_rtl.sh`), fault mode | **run**: 10 of 10 faults, 148 of 159 mutants killed and 11 equivalent, 42 of 44 hand mutants killed and 2 equivalent |
| Synthesis, DSP and RAM inference, timing | **run out of context** (Vivado 2023.1): inference as intended, 200 MHz met. Beside the DPU (overlay B150): timing met at 150 MHz, 200 MHz did not close |
| Board | 56 of 56 golden cases bit-exact in overlay B150 (`README.md`) |

Risks that only the tools can settle: DSP inference of the packed QK multiply and of the MACC with synchronous load; BRAM/URAM inference of the 512-bit V memory; hierarchical references into generate blocks (`y26_addtree`) in all three simulators; the `string` plusargs of the bench in Icarus; timing of the two unregistered FIFO paths (6.3).

Settled by the verification run: the packed QK multiply and the MACC with synchronous load each became one DSP48E2 (64 + 256), Q and K became 4 RAMB36 each, V 7 RAMB36 + 1 RAMB18, the score memory 1 RAMB36 + 1 RAMB18, and Vivado put the exponential table into 2 RAMB18 used as ROM, one per pair of lanes (16 RAMB36 + 4 RAMB18 in all), the hierarchical references and the `string` plusargs work in Icarus, Verilator and xsim, and the two FIFO paths meet 200 MHz out of context with 1.5 ns left outside the block on each side (+0.312 ns). Inside the platform build the engine runs at 150 MHz.

## 10. Contract with the training code

- **Training needs no change for accuracy.** With float attention in training and calibration and the integer engine at inference, the mAP moves by the amounts of section 8.2. `--attn_ebits` can stay 0.
- The legacy `attention_core(ebits > 0)` of `train_qat.py` (`round(e * (2^ebits - 1))`) is **not** the engine's math. For exact scoring of the deployed model use `patches/train_qat_integer_attention.patch` (proposed, not applied, not run): it calls `golden/y26_attn_torch.int_core` with the fix_points `(fq, fo, fv)` of the quantized graphs and keeps the float gradient (straight-through).
- What the engine requires from the DPU graphs: the qkv tensor is one INT8 tensor with one fix_point; o and v are separate INT8 inputs of the next graph with their own fix_points; `-16 <= fo - fq <= 15`, `-8 <= fv - fq <= 7` (in the measurements both differences are 0 or 1).
