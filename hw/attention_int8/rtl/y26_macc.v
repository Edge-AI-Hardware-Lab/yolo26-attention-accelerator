// y26_macc.v -- Multiply-accumulate of one output channel of one lane, written as the UG901 MACC template so the accumulator stays inside the DSP48E2.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
(* use_dsp = "yes" *)
module y26_macc #(
    parameter EW = 11,
    parameter AW = 27
)(
    input  wire                 clk,
    input  wire [EW-1:0]        e,
    input  wire signed [7:0]    v,
    input  wire                 ce_p,
    input  wire                 sload_p,
    output wire signed [AW-1:0] acc
);
    reg signed [EW:0]   a_r;
    reg signed [7:0]    b_r;
    reg signed [EW+8:0] m_r;
    reg signed [AW-1:0] p_r;
    wire signed [AW-1:0] old_w = sload_p ? {AW{1'b0}} : p_r;
    always @(posedge clk) begin
        a_r <= {1'b0, e};
        b_r <= v;
        m_r <= a_r * b_r;
        if (ce_p) p_r <= old_w + m_r;
    end
    assign acc = p_r;
endmodule
