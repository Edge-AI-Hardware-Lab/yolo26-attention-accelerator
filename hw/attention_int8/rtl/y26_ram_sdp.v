// y26_ram_sdp.v -- Simple dual-port RAM with one write port and one read port, read latency 2, for block RAM or URAM inference.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module y26_ram_sdp #(
    parameter DW = 256,
    parameter AW = 9,
    parameter RAM_STYLE = "block"
)(
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] wa,
    input  wire [DW-1:0] wd,
    input  wire [AW-1:0] ra,
    output reg  [DW-1:0] rq
);
    (* ram_style = RAM_STYLE *) reg [DW-1:0] mem [0:(1<<AW)-1];
    reg [DW-1:0] rd1;
    always @(posedge clk) begin
        if (we) mem[wa] <= wd;
        rd1 <= mem[ra];
        rq  <= rd1;
    end
endmodule
