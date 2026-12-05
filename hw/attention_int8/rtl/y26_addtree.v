// y26_addtree.v -- Registered binary adder tree of N signed W-bit inputs, one register per level.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
(* use_dsp = "no" *)
module y26_addtree #(
    parameter N  = 32,
    parameter W  = 16,
    parameter LV = 5                     // = log2(N)
)(
    input  wire              clk,
    input  wire [N*W-1:0]    din,        // element i in bits [i*W +: W], signed
    output wire signed [W+LV-1:0] dout
);
    genvar l, i;
    generate
        for (l = 0; l < LV; l = l + 1) begin : g_lv
            reg signed [W+l:0] r [0:(N>>(l+1))-1];
            for (i = 0; i < (N>>(l+1)); i = i + 1) begin : g_i
                if (l == 0) begin : g_first
                    wire signed [W-1:0] a0 = din[(2*i)*W +: W];
                    wire signed [W-1:0] a1 = din[(2*i+1)*W +: W];
                    always @(posedge clk) r[i] <= a0 + a1;
                end else begin : g_next
                    always @(posedge clk) r[i] <= g_lv[l-1].r[2*i] + g_lv[l-1].r[2*i+1];
                end
            end
        end
    endgenerate
    assign dout = g_lv[LV-1].r[0];
endmodule
