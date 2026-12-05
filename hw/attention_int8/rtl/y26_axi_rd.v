// y26_axi_rd.v -- AXI4 read master of the head loader: bursts of fixed length at a base address plus a stride, several outstanding, beats out on a valid/ready stream.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module y26_axi_rd #(
    parameter ADDR_W  = 32,
    parameter DATA_W  = 128,
    parameter CNT_W   = 10,
    parameter BEATS   = 8,
    parameter MAX_OUT = 4
)(
    input  wire              clk,
    input  wire              rst,
    input  wire              go,
    input  wire [ADDR_W-1:0] base,
    input  wire [ADDR_W-1:0] stride,
    input  wire [CNT_W-1:0]  count,
    input  wire              halt,
    // beat stream
    output wire              s_valid,
    input  wire              s_ready,
    output wire [DATA_W-1:0] s_data,
    output wire [3:0]        s_beat,
    output wire              s_last,
    output reg               done,
    output wire              idle,
    output reg               err_resp,           // pulse: a beat came with RRESP != OKAY
    output reg               err_last,           // pulse: RLAST at the wrong beat
    // AXI4 read channels
    output reg  [ADDR_W-1:0] m_axi_araddr,
    output wire [7:0]        m_axi_arlen,
    output wire [2:0]        m_axi_arsize,
    output wire [1:0]        m_axi_arburst,
    output reg               m_axi_arvalid,
    input  wire              m_axi_arready,
    input  wire [DATA_W-1:0] m_axi_rdata,
    input  wire [1:0]        m_axi_rresp,
    input  wire              m_axi_rlast,
    input  wire              m_axi_rvalid,
    output wire              m_axi_rready
);
    localparam [7:0] LEN = BEATS - 1;
    localparam [3:0] LASTB = BEATS - 1;
    assign m_axi_arlen   = LEN;
    assign m_axi_arsize  = (DATA_W == 128) ? 3'd4 : (DATA_W == 64) ? 3'd3 : 3'd2;
    assign m_axi_arburst = 2'b01;

    reg               active;
    reg [ADDR_W-1:0]  next_addr;
    reg [ADDR_W-1:0]  stride_r;
    reg [CNT_W-1:0]   ar_left;
    reg [CNT_W-1:0]   rx_left;
    reg [3:0]         outst;
    reg [3:0]         beat;

    wire ar_hs   = m_axi_arvalid & m_axi_arready;
    wire r_hs    = m_axi_rvalid & m_axi_rready;
    wire r_end   = r_hs & m_axi_rlast;
    wire can_ar  = active & ~halt & (ar_left != {CNT_W{1'b0}}) & (outst < MAX_OUT) & ~m_axi_arvalid;

    assign m_axi_rready = (outst != 4'd0) & (halt | s_ready);
    assign s_valid = m_axi_rvalid & (outst != 4'd0) & ~halt;
    assign s_data  = m_axi_rdata;
    assign s_beat  = beat;
    assign s_last  = (beat == LASTB);
    assign idle    = ~m_axi_arvalid & (outst == 4'd0);

    always @(posedge clk) begin
        if (rst) begin
            active        <= 1'b0;
            m_axi_arvalid <= 1'b0;
            m_axi_araddr  <= {ADDR_W{1'b0}};
            next_addr     <= {ADDR_W{1'b0}};
            stride_r      <= {ADDR_W{1'b0}};
            ar_left       <= {CNT_W{1'b0}};
            rx_left       <= {CNT_W{1'b0}};
            outst         <= 4'd0;
            beat          <= 4'd0;
            done          <= 1'b0;
            err_resp      <= 1'b0;
            err_last      <= 1'b0;
        end else begin
            done <= 1'b0;
            if (go & ~active) begin
                active    <= 1'b1;
                next_addr <= base;
                stride_r  <= stride;
                ar_left   <= count;
                rx_left   <= count;
            end
            // ---- address channel
            if (can_ar) begin
                m_axi_arvalid <= 1'b1;
                m_axi_araddr  <= next_addr;
                next_addr     <= next_addr + stride_r;
                ar_left       <= ar_left - 1'b1;
            end else if (ar_hs) begin
                m_axi_arvalid <= 1'b0;
            end
            // ---- outstanding bursts (issued and not yet finished)
            if (ar_hs & ~r_end)      outst <= outst + 4'd1;
            else if (~ar_hs & r_end) outst <= outst - 4'd1;
            // ---- data channel
            // err_resp and err_last are one-clock pulses; the core keeps the sticky ERR bits of a run and
            // clears them at START. As sticky flags cleared only at `go` they were still high in the first
            // clocks of the next run and set its ERR[1] / ERR[2] again (found by the bench).
            err_resp <= r_hs & (m_axi_rresp != 2'b00);
            err_last <= r_hs & (m_axi_rlast != (beat == LASTB));
            if (r_hs) beat <= m_axi_rlast ? 4'd0 : (beat + 4'd1);
            if (r_end & active & ~halt) begin
                rx_left <= rx_left - 1'b1;
                if (rx_left == {{(CNT_W-1){1'b0}}, 1'b1}) begin
                    active <= 1'b0;
                    done   <= 1'b1;
                end
            end
        end
    end
endmodule
