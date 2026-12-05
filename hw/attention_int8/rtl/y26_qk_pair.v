// y26_qk_pair.v -- Two query lanes against one key word, both INT8 products of a dimension packed into one DSP48E2.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module y26_qk_pair #(
    parameter KD   = 32,
    parameter LV   = 5,                  // log2(KD)
    parameter SW   = 21                  // score width (16 + LV)
)(
    input  wire               clk,
    input  wire [KD*8-1:0]    qa,        // lane a query, byte d in [8d +: 8]
    input  wire [KD*8-1:0]    qb,        // lane b query
    input  wire [KD*8-1:0]    kw,        // key word
    output reg  signed [SW-1:0] sa,
    output reg  signed [SW-1:0] sb
);
    wire [KD*16-1:0] hi_flat;
    wire [KD*16-1:0] lo_flat;
    wire [KD*2-1:0]  sg_flat;
    genvar d;
    generate
        for (d = 0; d < KD; d = d + 1) begin : g_d
            wire signed [7:0]  qa_d = qa[8*d +: 8];
            wire signed [7:0]  qb_d = qb[8*d +: 8];
            wire signed [26:0] qa_sh = {qa_d[7], qa_d, 18'd0};   // explicit sign extension to 27 bits
            wire signed [26:0] x_d   = qa_sh + qb_d;
            reg  signed [7:0]  k_r;
            (* use_dsp = "yes" *) reg signed [34:0] m_r;
            reg  signed [34:0] p_r;
            always @(posedge clk) begin
                k_r <= kw[8*d +: 8];
                m_r <= x_d * k_r;
                p_r <= m_r;
            end
            assign hi_flat[16*d +: 16] = p_r[33:18];
            assign lo_flat[16*d +: 16] = p_r[15:0];
            assign sg_flat[2*d +: 2]   = {1'b0, p_r[17]};
        end
    endgenerate

    wire signed [15+LV:0] hi_sum;
    wire signed [15+LV:0] lo_sum;
    wire signed [1+LV:0]  sg_sum;
    y26_addtree #(.N(KD), .W(16), .LV(LV)) u_hi (.clk(clk), .din(hi_flat), .dout(hi_sum));
    y26_addtree #(.N(KD), .W(16), .LV(LV)) u_lo (.clk(clk), .din(lo_flat), .dout(lo_sum));
    y26_addtree #(.N(KD), .W(2),  .LV(LV)) u_sg (.clk(clk), .din(sg_flat), .dout(sg_sum));

    always @(posedge clk) begin
        sa <= hi_sum + sg_sum;
        sb <= lo_sum;
    end
endmodule
