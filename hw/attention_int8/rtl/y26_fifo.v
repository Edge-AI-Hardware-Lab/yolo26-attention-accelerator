// y26_fifo.v -- Synchronous first-word-fall-through FIFO in distributed RAM with asynchronous read.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module y26_fifo #(
    parameter DW = 128,
    parameter AW = 5
)(
    input  wire          clk,
    input  wire          rst,
    input  wire          wr,
    input  wire [DW-1:0] din,
    input  wire          rd,
    output wire [DW-1:0] dout,
    output wire          empty,
    output wire          full,
    output wire [AW:0]   level
);
    (* ram_style = "distributed" *) reg [DW-1:0] mem [0:(1<<AW)-1];
    reg [AW:0] wp;
    reg [AW:0] rp;
    wire do_wr = wr & ~full;
    wire do_rd = rd & ~empty;
    assign level = wp - rp;
    assign empty = (wp == rp);
    assign full  = (wp[AW] != rp[AW]) && (wp[AW-1:0] == rp[AW-1:0]);
    assign dout  = mem[rp[AW-1:0]];
    always @(posedge clk) begin
        if (do_wr) mem[wp[AW-1:0]] <= din;
    end
    always @(posedge clk) begin
        if (rst) begin
            wp <= {(AW+1){1'b0}};
            rp <= {(AW+1){1'b0}};
        end else begin
            if (do_wr) wp <= wp + 1'b1;
            if (do_rd) rp <= rp + 1'b1;
        end
    end
endmodule
