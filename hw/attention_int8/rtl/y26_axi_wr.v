// y26_axi_wr.v -- AXI4 write master fed by a data FIFO and a command FIFO, store and forward per burst.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module y26_axi_wr #(
    parameter ADDR_W = 32,
    parameter DATA_W = 128,
    parameter BEATS  = 4,
    parameter FAW    = 5,                // data FIFO depth 2^FAW beats
    parameter CAW    = 3                 // command FIFO depth 2^CAW bursts (>= 2^FAW / BEATS)
)(
    input  wire              clk,
    input  wire              rst,
    input  wire              halt,
    input  wire              push,
    input  wire [DATA_W-1:0] push_data,
    input  wire              push_cmd,
    input  wire [ADDR_W-1:0] push_addr,
    output wire [FAW:0]      free,
    output wire              idle,
    output wire              empty,
    output reg               err_resp,           // pulse: a B response came with BRESP != OKAY
    output reg               err_ovf,            // pulse: push into a full FIFO
    input  wire              chk_clr,
    output reg  [31:0]       chk,
    // AXI4 write channels
    output reg  [ADDR_W-1:0] m_axi_awaddr,
    output wire [7:0]        m_axi_awlen,
    output wire [2:0]        m_axi_awsize,
    output wire [1:0]        m_axi_awburst,
    output reg               m_axi_awvalid,
    input  wire              m_axi_awready,
    output wire [DATA_W-1:0] m_axi_wdata,
    output wire [DATA_W/8-1:0] m_axi_wstrb,
    output wire              m_axi_wlast,
    output wire              m_axi_wvalid,
    input  wire              m_axi_wready,
    input  wire [1:0]        m_axi_bresp,
    input  wire              m_axi_bvalid,
    output wire              m_axi_bready
);
    localparam [7:0] LEN   = BEATS - 1;
    localparam [3:0] LASTB = BEATS - 1;
    localparam [1:0] W_IDLE = 2'd0, W_ADDR = 2'd1, W_DATA = 2'd2;

    wire [DATA_W-1:0] d_out;
    wire              d_empty, d_full;
    wire [FAW:0]      d_level;
    wire [ADDR_W-1:0] c_out;
    wire              c_empty, c_full;
    wire [CAW:0]      c_level;
    reg  [1:0]        st;
    reg  [3:0]        cnt;
    reg  [3:0]        b_out;

    wire w_hs  = m_axi_wvalid & m_axi_wready;
    wire aw_hs = m_axi_awvalid & m_axi_awready;
    wire b_hs  = m_axi_bvalid & m_axi_bready;
    wire take  = (st == W_IDLE) & ~c_empty & ~halt & (b_out < 4'd8);

    y26_fifo #(.DW(DATA_W), .AW(FAW)) u_dat (.clk(clk), .rst(rst), .wr(push), .din(push_data),
        .rd(w_hs), .dout(d_out), .empty(d_empty), .full(d_full), .level(d_level));
    y26_fifo #(.DW(ADDR_W), .AW(CAW)) u_cmd (.clk(clk), .rst(rst), .wr(push & push_cmd), .din(push_addr),
        .rd(take), .dout(c_out), .empty(c_empty), .full(c_full), .level(c_level));

    assign free          = {1'b1, {FAW{1'b0}}} - d_level;
    assign empty         = d_empty & c_empty;
    assign idle          = (st == W_IDLE) & (b_out == 4'd0) & ~m_axi_awvalid;
    assign m_axi_awlen   = LEN;
    assign m_axi_awsize  = (DATA_W == 128) ? 3'd4 : (DATA_W == 64) ? 3'd3 : 3'd2;
    assign m_axi_awburst = 2'b01;
    assign m_axi_wdata   = d_out;
    assign m_axi_wstrb   = {(DATA_W/8){1'b1}};
    assign m_axi_wvalid  = (st == W_DATA) & ~d_empty;
    assign m_axi_wlast   = (st == W_DATA) & (cnt == LASTB);
    assign m_axi_bready  = 1'b1;

    wire [31:0] fold = d_out[31:0] ^ d_out[63:32] ^ d_out[95:64] ^ d_out[127:96];

    always @(posedge clk) begin
        if (rst) begin
            st            <= W_IDLE;
            cnt           <= 4'd0;
            b_out         <= 4'd0;
            m_axi_awvalid <= 1'b0;
            m_axi_awaddr  <= {ADDR_W{1'b0}};
            err_resp      <= 1'b0;
            err_ovf       <= 1'b0;
            chk           <= 32'd0;
        end else begin
            case (st)
                W_IDLE: if (take) begin
                    m_axi_awaddr  <= c_out;
                    m_axi_awvalid <= 1'b1;
                    cnt           <= 4'd0;
                    st            <= W_ADDR;
                end
                W_ADDR: if (aw_hs) begin
                    m_axi_awvalid <= 1'b0;
                    st            <= W_DATA;
                end
                W_DATA: if (w_hs) begin
                    if (cnt == LASTB) st <= W_IDLE;
                    else cnt <= cnt + 4'd1;
                end
                default: st <= W_IDLE;
            endcase
            if (aw_hs & ~b_hs)      b_out <= b_out + 4'd1;
            else if (~aw_hs & b_hs) b_out <= b_out - 4'd1;
            // err_resp and err_ovf are one-clock pulses; the core keeps the sticky ERR bits of a run and
            // clears them at START. As sticky flags cleared only by reset, one BRESP error set ERR[3] in
            // every later run until a soft reset (found by the bench).
            err_resp <= b_hs & (m_axi_bresp != 2'b00);
            err_ovf  <= (push & d_full) | (push & push_cmd & c_full);
            if (chk_clr)   chk <= 32'd0;
            else if (w_hs) chk <= {chk[30:0], chk[31]} ^ fold;
        end
    end
endmodule
