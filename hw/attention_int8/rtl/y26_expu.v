// y26_expu.v -- Integer exponential of one lane: t = max - s, scaled and clamped, table lookup and shift to EB fraction bits.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module y26_expu #(
    parameter EB = 10,
    parameter SW = 21
)(
    input  wire                 clk,
    input  wire signed [SW-1:0] s,
    input  wire signed [SW-1:0] mx,
    input  wire [15:0]          kmul,
    input  wire [4:0]           ksh,
    output reg  [EB:0]          e
);
    localparam [5:0] E_BASE = 16 - EB;        // shift of the table value at g = 0
    localparam [4:0] G_MAX  = EB + 1;         // above this g the weight is 0
    // deliberate-fault hook for tb/run_faults.sh (the harness skips `ifdef ..MUT.. blocks)
`ifdef Y26_MUT_EXP_NO_ROUND
    localparam MUT_NO_ROUND = 1;
`else
    localparam MUT_NO_ROUND = 0;
`endif

    reg  [SW-1:0] t_r;
    (* use_dsp = "yes" *) reg [SW+15:0] m_r;
    reg  [SW+15:0] p_r;
    reg  [12:0]    u_r;
    reg  [16:0]    lut_r;
    reg  [4:0]     g_r;

    wire signed [SW-1:0] t_w = mx - s;                       // never negative: mx is the row maximum
    wire [SW+15:0] sh_w  = p_r >> ksh;
    wire           ovf_w = |sh_w[SW+15:13];
    wire [16:0]    lut_w;
    y26_exp_lut u_lut (.f(u_r[7:0]), .y(lut_w));

    wire [5:0]  she_w  = E_BASE + {1'b0, g_r};               // 16-EB .. 47-EB, always >= 1
    wire [5:0]  shm_w  = she_w - 6'd1;
    wire [17:0] one_w  = 18'd1;
    wire [17:0] rnd_w  = one_w << shm_w;                     // 2^(she-1); 0 when she-1 >= 18
    wire [17:0] sum_w  = {1'b0, lut_r} + rnd_w;
    wire [17:0] q_w    = sum_w >> she_w;
    wire        zero_w = (g_r > G_MAX);
    wire [17:0] t_w2   = {1'b0, lut_r} >> she_w;                 // truncating variant, fault hook only

    always @(posedge clk) begin
        t_r   <= t_w;
        m_r   <= t_r * kmul;
        p_r   <= m_r;
        u_r   <= ovf_w ? 13'h1FFF : sh_w[12:0];
        lut_r <= lut_w;
        g_r   <= u_r[12:8];
        e     <= zero_w ? {(EB+1){1'b0}} : (MUT_NO_ROUND ? t_w2[EB:0] : q_w[EB:0]);
    end
endmodule
