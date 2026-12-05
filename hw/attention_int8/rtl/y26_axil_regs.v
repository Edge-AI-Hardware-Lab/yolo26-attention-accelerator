// y26_axil_regs.v -- AXI4-Lite control slave and register map of the attention engine.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module y26_axil_regs #(
    parameter ADDR_W = 32,
    parameter [15:0] N_MAX = 16'd512,
    parameter [7:0]  Q_PAR = 8'd4,
    parameter [7:0]  EB    = 8'd10
)(
    input  wire              aclk,
    input  wire              aresetn,
    input  wire [11:0]       s_axi_awaddr,
    input  wire              s_axi_awvalid,
    output reg               s_axi_awready,
    input  wire [31:0]       s_axi_wdata,
    input  wire [3:0]        s_axi_wstrb,
    input  wire              s_axi_wvalid,
    output reg               s_axi_wready,
    output wire [1:0]        s_axi_bresp,
    output reg               s_axi_bvalid,
    input  wire              s_axi_bready,
    input  wire [11:0]       s_axi_araddr,
    input  wire              s_axi_arvalid,
    output reg               s_axi_arready,
    output reg  [31:0]       s_axi_rdata,
    output wire [1:0]        s_axi_rresp,
    output reg               s_axi_rvalid,
    input  wire              s_axi_rready,
    // engine side
    output reg               start,
    output reg               srst_req,
    output reg  [ADDR_W-1:0] cfg_in_addr,
    output reg  [ADDR_W-1:0] cfg_o_addr,
    output reg  [ADDR_W-1:0] cfg_v_addr,
    output reg  [15:0]       cfg_n,
    output reg  [3:0]        cfg_nh,
    output reg  [15:0]       cfg_kmul,
    output reg  [4:0]        cfg_ksh,
    output reg  [4:0]        cfg_osh,
    output reg  [3:0]        cfg_vsh,
    input  wire              busy,
    input  wire              done,
    input  wire              rip,
    input  wire              soft_clr,
    input  wire [7:0]        err,
    input  wire [31:0]       cycles,
    input  wire [31:0]       chk,
    input  wire [31:0]       dbg,
    output wire              irq
);
    localparam [31:0] ID_WORD  = 32'h59323641;
    localparam [31:0] VER_WORD = 32'h00010000;
    localparam [5:0] A_CTRL = 6'h00, A_STATUS = 6'h01, A_ID = 6'h02, A_VER = 6'h03, A_SCRATCH = 6'h04,
                     A_IN = 6'h05, A_OUTO = 6'h06, A_OUTV = 6'h07, A_N = 6'h08, A_NH = 6'h09,
                     A_KMUL = 6'h0A, A_KSH = 6'h0B, A_OSH = 6'h0C, A_VSH = 6'h0D, A_CYC = 6'h0E,
                     A_ERR = 6'h0F, A_BUILD = 6'h10, A_CHK = 6'h11, A_BUILD2 = 6'h12, A_IRQ = 6'h13,
                     A_DBG = 6'h14;

    assign s_axi_bresp = 2'b00;
    assign s_axi_rresp = 2'b00;

    // ---------------- write channel: canonical FSM
    reg        aw_en;
    reg [11:0] awaddr_r;
    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_awready <= 1'b0;
            s_axi_wready  <= 1'b0;
            awaddr_r      <= 12'd0;
            aw_en         <= 1'b1;
        end else if (~s_axi_awready && s_axi_awvalid && s_axi_wvalid && aw_en) begin
            s_axi_awready <= 1'b1;
            s_axi_wready  <= 1'b1;
            awaddr_r      <= s_axi_awaddr;
            aw_en         <= 1'b0;
        end else begin
            s_axi_awready <= 1'b0;
            s_axi_wready  <= 1'b0;
            if (s_axi_bready && s_axi_bvalid) aw_en <= 1'b1;
        end
    end
    wire wr_en = s_axi_awready & s_axi_wready & s_axi_awvalid & s_axi_wvalid;
    always @(posedge aclk) begin
        if (!aresetn)                           s_axi_bvalid <= 1'b0;
        else if (wr_en)                         s_axi_bvalid <= 1'b1;
        else if (s_axi_bready && s_axi_bvalid)  s_axi_bvalid <= 1'b0;
    end

    // byte strobes
    function [31:0] mrg;
        input [31:0] cur;
        input [31:0] nxt;
        input [3:0]  sb;
        begin
            mrg = {sb[3] ? nxt[31:24] : cur[31:24], sb[2] ? nxt[23:16] : cur[23:16],
                   sb[1] ? nxt[15:8]  : cur[15:8],  sb[0] ? nxt[7:0]   : cur[7:0]};
        end
    endfunction
    wire [5:0]  wa = awaddr_r[7:2];
    wire [31:0] wd = s_axi_wdata;
    wire [3:0]  ws = s_axi_wstrb;

    reg [31:0] scratch;
    reg        irq_en;
    reg        done_l;
    reg        irq_pend;
    reg        start_ign;
    wire [31:0] in_w   = cfg_in_addr;
    wire [31:0] oo_w   = cfg_o_addr;
    wire [31:0] ov_w   = cfg_v_addr;
    wire [31:0] n_m    = mrg({16'd0, cfg_n}, wd, ws);
    wire [31:0] nh_m   = mrg({28'd0, cfg_nh}, wd, ws);
    wire [31:0] km_m   = mrg({16'd0, cfg_kmul}, wd, ws);
    wire [31:0] ks_m   = mrg({27'd0, cfg_ksh}, wd, ws);
    wire [31:0] os_m   = mrg({27'd0, cfg_osh}, wd, ws);
    wire [31:0] vs_m   = mrg({28'd0, cfg_vsh}, wd, ws);
    wire [31:0] in_m   = mrg(in_w, wd, ws);
    wire [31:0] oo_m   = mrg(oo_w, wd, ws);
    wire [31:0] ov_m   = mrg(ov_w, wd, ws);
    wire [31:0] sc_m   = mrg(scratch, wd, ws);
    wire        ctrl_w = wr_en & (wa == A_CTRL) & ws[0];
    wire        go_w   = ctrl_w & wd[0];

    always @(posedge aclk) begin
        if (!aresetn) begin
            start       <= 1'b0;
            srst_req    <= 1'b0;
            scratch     <= 32'd0;
            irq_en      <= 1'b0;
            done_l      <= 1'b0;
            irq_pend    <= 1'b0;
            start_ign   <= 1'b0;
            cfg_in_addr <= {ADDR_W{1'b0}};
            cfg_o_addr  <= {ADDR_W{1'b0}};
            cfg_v_addr  <= {ADDR_W{1'b0}};
            cfg_n       <= 16'd0;
            cfg_nh      <= 4'd0;
            cfg_kmul    <= 16'd0;
            cfg_ksh     <= 5'd0;
            cfg_osh     <= 5'd0;
            cfg_vsh     <= 4'd0;
        end else begin
            start    <= 1'b0;
            srst_req <= 1'b0;
            if (done) begin
                done_l   <= 1'b1;
                irq_pend <= 1'b1;
            end
            if (wr_en) begin
                case (wa)
                    A_CTRL: if (ws[0]) begin
                        irq_en <= wd[2];
                        if (wd[1]) srst_req <= 1'b1;
                    end
                    A_STATUS:  if (ws[0] && wd[1]) done_l <= 1'b0;
                    A_SCRATCH: scratch     <= sc_m;
                    A_IN:      cfg_in_addr <= in_m[ADDR_W-1:0];
                    A_OUTO:    cfg_o_addr  <= oo_m[ADDR_W-1:0];
                    A_OUTV:    cfg_v_addr  <= ov_m[ADDR_W-1:0];
                    A_N:       cfg_n       <= n_m[15:0];
                    A_NH:      cfg_nh      <= nh_m[3:0];
                    A_KMUL:    cfg_kmul    <= km_m[15:0];
                    A_KSH:     cfg_ksh     <= ks_m[4:0];
                    A_OSH:     cfg_osh     <= os_m[4:0];
                    A_VSH:     cfg_vsh     <= vs_m[3:0];
                    A_IRQ:     if (ws[0] && wd[0]) irq_pend <= 1'b0;
                    default: ;
                endcase
            end
            if (go_w) begin
                if (busy | rip) begin
                    start_ign <= 1'b1;
                end else begin
                    start     <= 1'b1;
                    done_l    <= 1'b0;
                    irq_pend  <= 1'b0;
                    start_ign <= 1'b0;
                end
            end
            if (soft_clr) begin
                done_l    <= 1'b0;
                irq_pend  <= 1'b0;
                start_ign <= 1'b0;
            end
        end
    end
    assign irq = irq_en & irq_pend;

    // ---------------- read channel
    reg [11:0] araddr_r;
    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_arready <= 1'b0;
            araddr_r      <= 12'd0;
        end else if (~s_axi_arready && s_axi_arvalid && ~s_axi_rvalid) begin
            s_axi_arready <= 1'b1;
            araddr_r      <= s_axi_araddr;
        end else begin
            s_axi_arready <= 1'b0;
        end
    end
    wire rd_en = s_axi_arready & s_axi_arvalid & ~s_axi_rvalid;
    wire [7:0]  err_all = {1'b0, start_ign, err[5:0]};
    // DONE shows in the same clock in which BUSY falls (done is the core's one-clock pulse, done_l its
    // sticky copy one clock later). Without `| done` STATUS read 0x10 (IDLE, not DONE) for one clock at
    // the end of every run.
    wire [31:0] status_w = {27'd0, (~busy & ~rip), rip, (err_all != 8'd0), (done_l | done), busy};
    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_rvalid <= 1'b0;
            s_axi_rdata  <= 32'd0;
        end else if (rd_en) begin
            s_axi_rvalid <= 1'b1;
            case (araddr_r[7:2])
                A_CTRL:    s_axi_rdata <= {29'd0, irq_en, 2'b00};
                A_STATUS:  s_axi_rdata <= status_w;
                A_ID:      s_axi_rdata <= ID_WORD;
                A_VER:     s_axi_rdata <= VER_WORD;
                A_SCRATCH: s_axi_rdata <= scratch;
                A_IN:      s_axi_rdata <= in_w;
                A_OUTO:    s_axi_rdata <= oo_w;
                A_OUTV:    s_axi_rdata <= ov_w;
                A_N:       s_axi_rdata <= {16'd0, cfg_n};
                A_NH:      s_axi_rdata <= {28'd0, cfg_nh};
                A_KMUL:    s_axi_rdata <= {16'd0, cfg_kmul};
                A_KSH:     s_axi_rdata <= {27'd0, cfg_ksh};
                A_OSH:     s_axi_rdata <= {27'd0, cfg_osh};
                A_VSH:     s_axi_rdata <= {28'd0, cfg_vsh};
                A_CYC:     s_axi_rdata <= cycles;
                A_ERR:     s_axi_rdata <= {24'd0, err_all};
                A_BUILD:   s_axi_rdata <= {EB, Q_PAR, N_MAX};
                A_CHK:     s_axi_rdata <= chk;
                A_BUILD2:  s_axi_rdata <= {16'd32, 16'd64};
                A_IRQ:     s_axi_rdata <= {31'd0, irq_pend};
                A_DBG:     s_axi_rdata <= dbg;
                default:   s_axi_rdata <= 32'd0;
            endcase
        end else if (s_axi_rvalid && s_axi_rready) begin
            s_axi_rvalid <= 1'b0;
        end
    end
endmodule
