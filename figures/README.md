# Figures

Vector PDF for print, PNG for the web. Every number in a chart is a board measurement of `RESULTS.md` (row in
brackets there). The scripts that drew the charts read the raw measurement files and are not part of this repository.

| File | What it shows |
|---|---|
| `hero/hero_banner.png` | banner: the KV260 board, three headline numbers and a frame of the live camera demo |
| `hero/hero_board.jpg` | photo of our KV260 |
| `amd_scoreboard/fig_headline_amd.{pdf,png}` | left: board COCO mAP50-95 against end-to-end FPS for our YOLO26 n / s / m / l (B150) and the eight AMD Model Zoo detectors (AMD stock overlay); right: the four AMD metrics (highest mAP, mAP at 30+ FPS, highest FPS and FPS/W of yolox-nano on stock, B150 and B150G) |
| `amd_scoreboard/fig_power.{pdf,png}` | KV260 board power (K26 SOM input rail) against worker threads for YOLO26 n / s / m / l and YOLO11s |
| `results/fig_acc_vs_fps.{pdf,png}` | our models (board mAP) next to published FPGA YOLO results (Karki et al., Qian et al., Danilowicz and Kryjak); model and input size differ between works (see `RESULTS.md`) |
| `results/fig_abl_engine_vs_cpu.{pdf,png}` | end-to-end FPS of YOLO26s against worker threads with the attention on our engine and on four CPU paths (NEON INT8 with 1 and 4 threads per block, OpenBLAS float32, scalar C++) |
| `results/fig_time_per_frame.{pdf,png}` | time per frame at 1 thread for YOLO26 n / s / m / l and YOLO11s, split into JPEG decode, pre-processing, DPU graphs, hand-off + attention and post-processing |
| `results/fig_time_per_frame_attn.{pdf,png}` | the same for YOLO26s with the attention on our engine and on the four CPU paths |
| `results/fig_abl_real_vs_approx.{pdf,png}` | attention computed on the engine (legend "real attention") against our own approximated attention (one DPU graph, no engine), YOLO26s at 512 px, two seeds, simulation and board |
| `results/fig_abl_ptq_vs_qat.{pdf,png}` | post-training quantization against quantization-aware training per model (open markers INT8 simulation, filled markers board) |
| `results/fig_examples.{pdf,png}` | detections of YOLO26s on six COCO val2017 images, made on the board |
| `diagrams/fig_system.pdf` | the B150 overlay: Zynq UltraScale+ PS, AMD DPU B4096, our engine, interconnects and clocks |
| `diagrams/fig_split.pdf` | how a YOLO26 frame is split between the DPU graphs, the engine and the Arm CPU |
| `diagrams/fig_engine_datapath.pdf` | datapath of the INT8 attention engine |
| `diagrams/fig_b150g.pdf` | B150G: the clock enable added to B150 for the FPS/W line |
| `demo/yolo26s_kv260_live.mp4` | 45 s of the live camera demo (1,350 frames, 1.06 MB), recorded on the board |
| `demo/frame_t20.jpg` | the frame at 20 s of that clip |

The COCO images in `fig_examples` keep their own licences (COCO dataset terms, Flickr licences per image).
