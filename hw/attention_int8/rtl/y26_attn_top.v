// y26_attn_top.v -- Top level of the INT8 attention engine: AXI4-Lite control slave, engine core, AXI4 master and soft-reset sequencer on one clock.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module y26_attn_top #(
    parameter Q_PAR     = 4,
    parameter N_MAX     = 512,
    parameter EB        = 10,
    parameter ADDR_W    = 32,
    parameter RAM_STYLE = "block"
)(
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:m_axi, ASSOCIATED_RESET aresetn" *)
    input  wire              aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire              aresetn,
    // ---- AXI4-Lite slave (control)
    input  wire [11:0]       s_axi_awaddr,
    input  wire [2:0]        s_axi_awprot,
    input  wire              s_axi_awvalid,
    output wire              s_axi_awready,
    input  wire [31:0]       s_axi_wdata,
    input  wire [3:0]        s_axi_wstrb,
    input  wire              s_axi_wvalid,
    output wire              s_axi_wready,
    output wire [1:0]        s_axi_bresp,
    output wire              s_axi_bvalid,
    input  wire              s_axi_bready,
    input  wire [11:0]       s_axi_araddr,
    input  wire [2:0]        s_axi_arprot,
    input  wire              s_axi_arvalid,
    output wire              s_axi_arready,
    output wire [31:0]       s_axi_rdata,
    output wire [1:0]        s_axi_rresp,
    output wire              s_axi_rvalid,
    input  wire              s_axi_rready,
    // ---- AXI4 master (data, to a PS HP port, 128 bit)
    output wire [ADDR_W-1:0] m_axi_araddr,
    output wire [7:0]        m_axi_arlen,
    output wire [2:0]        m_axi_arsize,
    output wire [1:0]        m_axi_arburst,
    output wire              m_axi_arlock,
    output wire [3:0]        m_axi_arcache,
    output wire [2:0]        m_axi_arprot,
    output wire [3:0]        m_axi_arqos,
    output wire              m_axi_arvalid,
    input  wire              m_axi_arready,
    input  wire [127:0]      m_axi_rdata,
    input  wire [1:0]        m_axi_rresp,
    input  wire              m_axi_rlast,
    input  wire              m_axi_rvalid,
    output wire              m_axi_rready,
    output wire [ADDR_W-1:0] m_axi_awaddr,
    output wire [7:0]        m_axi_awlen,
    output wire [2:0]        m_axi_awsize,
    output wire [1:0]        m_axi_awburst,
    output wire              m_axi_awlock,
    output wire [3:0]        m_axi_awcache,
    output wire [2:0]        m_axi_awprot,
    output wire [3:0]        m_axi_awqos,
    output wire              m_axi_awvalid,
    input  wire              m_axi_awready,
    output wire [127:0]      m_axi_wdata,
    output wire [15:0]       m_axi_wstrb,
    output wire              m_axi_wlast,
    output wire              m_axi_wvalid,
    input  wire              m_axi_wready,
    input  wire [1:0]        m_axi_bresp,
    input  wire              m_axi_bvalid,
    output wire              m_axi_bready,
    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire              irq
);
    localparam [1:0] SR_IDLE = 2'd0, SR_DRAIN = 2'd1, SR_PULSE = 2'd2;

    assign m_axi_arlock  = 1'b0;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot  = 3'b000;
    assign m_axi_arqos   = 4'b0000;
    assign m_axi_awlock  = 1'b0;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot  = 3'b000;
    assign m_axi_awqos   = 4'b0000;

    wire              start, srst_req;
    wire [ADDR_W-1:0] cfg_in_addr, cfg_o_addr, cfg_v_addr;
    wire [15:0]       cfg_n;
    wire [3:0]        cfg_nh;
    wire [15:0]       cfg_kmul;
    wire [4:0]        cfg_ksh, cfg_osh;
    wire [3:0]        cfg_vsh;
    wire              busy, done;
    wire [7:0]        err;
    wire [31:0]       cycles, chk, dbg;
    wire              rd_idle, wr_idle;

    // ---------------- soft-reset sequencer
    reg [1:0] sr;
    reg [2:0] sr_cnt;
    reg       halt;
    reg       srst_fire;
    reg       core_rst;
    wire      rip = (sr != SR_IDLE);
    always @(posedge aclk) begin
        if (!aresetn) begin
            sr        <= SR_IDLE;
            sr_cnt    <= 3'd0;
            halt      <= 1'b0;
            srst_fire <= 1'b0;
        end else begin
            case (sr)
                SR_IDLE: begin
                    srst_fire <= 1'b0;
                    if (srst_req) begin
                        halt <= 1'b1;
                        sr   <= SR_DRAIN;
                    end
                end
                SR_DRAIN: if (rd_idle && wr_idle) begin
                    srst_fire <= 1'b1;
                    sr_cnt    <= 3'd0;
                    sr        <= SR_PULSE;
                end
                SR_PULSE: begin
                    sr_cnt <= sr_cnt + 3'd1;
                    if (sr_cnt == 3'd3) begin
                        srst_fire <= 1'b0;
                        halt      <= 1'b0;
                        sr        <= SR_IDLE;
                    end
                end
                default: sr <= SR_IDLE;
            endcase
        end
    end
    always @(posedge aclk) core_rst <= ~aresetn | srst_fire;

    y26_axil_regs #(.ADDR_W(ADDR_W), .N_MAX(N_MAX), .Q_PAR(Q_PAR), .EB(EB)) u_regs (
        .aclk(aclk), .aresetn(aresetn),
        .s_axi_awaddr(s_axi_awaddr), .s_axi_awvalid(s_axi_awvalid), .s_axi_awready(s_axi_awready),
        .s_axi_wdata(s_axi_wdata), .s_axi_wstrb(s_axi_wstrb), .s_axi_wvalid(s_axi_wvalid), .s_axi_wready(s_axi_wready),
        .s_axi_bresp(s_axi_bresp), .s_axi_bvalid(s_axi_bvalid), .s_axi_bready(s_axi_bready),
        .s_axi_araddr(s_axi_araddr), .s_axi_arvalid(s_axi_arvalid), .s_axi_arready(s_axi_arready),
        .s_axi_rdata(s_axi_rdata), .s_axi_rresp(s_axi_rresp), .s_axi_rvalid(s_axi_rvalid), .s_axi_rready(s_axi_rready),
        .start(start), .srst_req(srst_req),
        .cfg_in_addr(cfg_in_addr), .cfg_o_addr(cfg_o_addr), .cfg_v_addr(cfg_v_addr),
        .cfg_n(cfg_n), .cfg_nh(cfg_nh), .cfg_kmul(cfg_kmul), .cfg_ksh(cfg_ksh), .cfg_osh(cfg_osh), .cfg_vsh(cfg_vsh),
        .busy(busy), .done(done), .rip(rip), .soft_clr(srst_fire), .err(err), .cycles(cycles), .chk(chk), .dbg(dbg),
        .irq(irq));

    y26_attn_core #(.Q_PAR(Q_PAR), .N_MAX(N_MAX), .EB(EB), .ADDR_W(ADDR_W), .RAM_STYLE(RAM_STYLE)) u_core (
        .clk(aclk), .rst(core_rst), .start(start), .halt(halt),
        .cfg_in_addr(cfg_in_addr), .cfg_o_addr(cfg_o_addr), .cfg_v_addr(cfg_v_addr),
        .cfg_n(cfg_n), .cfg_nh(cfg_nh), .cfg_kmul(cfg_kmul), .cfg_ksh(cfg_ksh), .cfg_osh(cfg_osh), .cfg_vsh(cfg_vsh),
        .busy(busy), .done(done), .err(err), .cycles(cycles), .chk(chk), .dbg(dbg),
        .rd_idle(rd_idle), .wr_idle(wr_idle),
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen), .m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst), .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp), .m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid), .m_axi_rready(m_axi_rready),
        .m_axi_awaddr(m_axi_awaddr), .m_axi_awlen(m_axi_awlen), .m_axi_awsize(m_axi_awsize),
        .m_axi_awburst(m_axi_awburst), .m_axi_awvalid(m_axi_awvalid), .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata), .m_axi_wstrb(m_axi_wstrb), .m_axi_wlast(m_axi_wlast),
        .m_axi_wvalid(m_axi_wvalid), .m_axi_wready(m_axi_wready),
        .m_axi_bresp(m_axi_bresp), .m_axi_bvalid(m_axi_bvalid), .m_axi_bready(m_axi_bready));
endmodule
