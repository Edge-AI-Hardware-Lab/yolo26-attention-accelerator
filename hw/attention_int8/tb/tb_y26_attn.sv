// tb_y26_attn.sv -- Self-checking system testbench of y26_attn_top: every output word against the golden vectors, AXI rule checks, register, soft-reset, error-flag and speed tests.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module tb_y26_attn;
    parameter EB    = 10;
    parameter Q_PAR = 4;
    parameter N_MAX = 512;

    localparam MAXW = 16384;                         // 128-bit words per memory region
    localparam [31:0] IN_BASE = 32'h1000_0000;
    localparam [31:0] O_BASE  = 32'h1010_0000;
    localparam [31:0] V_BASE  = 32'h1020_0000;
    localparam [127:0] SENT   = 128'hDEADBEEF0BADF00DDEADBEEF0BADF00D;
    localparam [11:0] R_CTRL = 12'h000, R_STATUS = 12'h004, R_ID = 12'h008, R_VER = 12'h00C,
                      R_SCRATCH = 12'h010, R_IN = 12'h014, R_OUTO = 12'h018, R_OUTV = 12'h01C,
                      R_N = 12'h020, R_NH = 12'h024, R_KMUL = 12'h028, R_KSH = 12'h02C,
                      R_OSH = 12'h030, R_VSH = 12'h034, R_CYC = 12'h038, R_ERR = 12'h03C,
                      R_BUILD = 12'h040, R_CHK = 12'h044, R_BUILD2 = 12'h048, R_IRQ = 12'h04C,
                      R_DBG = 12'h050;

    // ------------------------------------------------------------------ clock, reset
    reg clk = 1'b0;
    always #2.5 clk = ~clk;
    reg aresetn = 1'b0;

    // ------------------------------------------------------------------ DUT connections
    reg  [11:0]  awaddr = 12'd0;
    reg          awvalid = 1'b0;
    wire         awready;
    reg  [31:0]  wdata = 32'd0;
    reg  [3:0]   wstrb = 4'd0;
    reg          wvalid = 1'b0;
    wire         wready;
    wire [1:0]   bresp;
    wire         bvalid;
    reg          bready = 1'b0;
    reg  [11:0]  araddr = 12'd0;
    reg          arvalid = 1'b0;
    wire         arready;
    wire [31:0]  rdata;
    wire [1:0]   rresp;
    wire         rvalid;
    reg          rready = 1'b0;

    wire [31:0]  m_araddr;
    wire [7:0]   m_arlen;
    wire [2:0]   m_arsize;
    wire [1:0]   m_arburst;
    wire         m_arvalid;
    reg          m_arready = 1'b0;
    reg  [127:0] m_rdata = 128'd0;
    reg  [1:0]   m_rresp = 2'b00;
    reg          m_rlast = 1'b0;
    reg          m_rvalid = 1'b0;
    wire         m_rready;
    wire [31:0]  m_awaddr;
    wire [7:0]   m_awlen;
    wire [2:0]   m_awsize;
    wire [1:0]   m_awburst;
    wire         m_awvalid;
    reg          m_awready = 1'b0;
    wire [127:0] m_wdata;
    wire [15:0]  m_wstrb;
    wire         m_wlast;
    wire         m_wvalid;
    reg          m_wready = 1'b0;
    reg  [1:0]   m_bresp = 2'b00;
    reg          m_bvalid = 1'b0;
    wire         m_bready;
    wire         irq;
    wire         m_arlock, m_awlock;                 // constant sideband outputs of the master
    wire [3:0]   m_arcache, m_awcache, m_arqos, m_awqos;
    wire [2:0]   m_arprot, m_awprot;

    y26_attn_top #(.Q_PAR(Q_PAR), .N_MAX(N_MAX), .EB(EB)) dut (
        .aclk(clk), .aresetn(aresetn),
        .s_axi_awaddr(awaddr), .s_axi_awprot(3'b000), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(wstrb), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arprot(3'b000), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize), .m_axi_arburst(m_arburst),
        .m_axi_arlock(m_arlock), .m_axi_arcache(m_arcache), .m_axi_arprot(m_arprot), .m_axi_arqos(m_arqos),
        .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready),
        .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast), .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready),
        .m_axi_awaddr(m_awaddr), .m_axi_awlen(m_awlen), .m_axi_awsize(m_awsize), .m_axi_awburst(m_awburst),
        .m_axi_awlock(m_awlock), .m_axi_awcache(m_awcache), .m_axi_awprot(m_awprot), .m_axi_awqos(m_awqos),
        .m_axi_awvalid(m_awvalid), .m_axi_awready(m_awready),
        .m_axi_wdata(m_wdata), .m_axi_wstrb(m_wstrb), .m_axi_wlast(m_wlast), .m_axi_wvalid(m_wvalid), .m_axi_wready(m_wready),
        .m_axi_bresp(m_bresp), .m_axi_bvalid(m_bvalid), .m_axi_bready(m_bready),
        .irq(irq));

    // ------------------------------------------------------------------ bench state
    reg [127:0] mem_in [0:MAXW-1];
    reg [127:0] mem_o  [0:MAXW-1];
    reg [127:0] mem_v  [0:MAXW-1];
    reg [127:0] exp_o  [0:MAXW-1];
    reg [127:0] exp_v  [0:MAXW-1];
    reg [1:0]   cnt_o  [0:MAXW-1];
    reg [1:0]   cnt_v  [0:MAXW-1];
    reg [31:0]  cfg    [0:15];
    reg [31:0]  lst    [0:4095];

    integer errors    = 0;
    integer n_cyc_chk = 0;                           // runs whose cycle count was checked against the SPEC model
    integer executed  = 0;
    integer words_chk = 0;
    integer stall_arg = -1;
    integer fault     = 0;
    integer pct       = 0;                           // stall threshold, 0..255
    integer fz_cnt    = 0;                           // clock counter of the write-freeze pattern
    reg     frz_on    = 1'b0;                        // this entry runs with write-side freezes (stall mode 3)
    reg     frz       = 1'b0;                        // the memory slave accepts no AW / W and returns no B in this clock
    integer sr_rounds = 6;                           // soft resets per mode-1 list entry (+srounds=)
    integer rd_seq    = 0;                           // AXI-Lite reads done (varies the RREADY delay)
    reg [31:0] srnd   = 32'h5EED_2026;               // random delays of the soft-reset rounds
    integer inj_rresp = 0;                           // > 0: that R beat of the run carries SLVERR
    integer inj_bresp = 0;                           // > 0: that B response of the run carries SLVERR
    integer inj_rlast = 0;                           // != 0: the first read burst of the run ends without RLAST
    integer in_words  = 0;
    integer out_words = 0;
    reg     quiet     = 1'b1;                        // the engine must not touch the bus
    integer n_ar = 0, n_r = 0, n_aw = 0, n_w = 0, n_b = 0;
    string  root;
    string  lname;
    string  xroot;                                   // extra directed cases (golden/vectors_kw)
    string  sname;                                   // "main" or "extra": which vector set the running case is from
    integer noextra   = 0;
    integer nx        = 0;
    reg [31:0]  lst2   [0:1023];

    task note_err;
        input string msg;
        begin
            errors = errors + 1;
            if (errors <= 40) $display("MISMATCH %0s (t=%0t)", msg, $time);
            if (errors == 200) begin
                $display("FAIL errors=%0d (stopped after 200)", errors);
                $finish;
            end
        end
    endtask

    // ------------------------------------------------------------------ AXI4 memory slave with random stalls
    integer rq_idx [0:15];
    integer rq_h = 0, rq_t = 0, rq_n = 0, r_beat = 0;
    integer wq_idx [0:15];
    reg     wq_isv [0:15];
    integer wq_h = 0, wq_t = 0, wq_n = 0, w_beat = 0, b_pend = 0;
    reg [31:0] lfsr = 32'h2026_1120;
    reg        p_arv = 1'b0, p_arr = 1'b0, p_awv = 1'b0, p_awr = 1'b0, p_wv = 1'b0, p_wr = 1'b0;
    reg [31:0] p_araddr = 32'd0, p_awaddr = 32'd0;
    reg [127:0] p_wdata = 128'd0;
    reg        p_wlast = 1'b0;

    function [31:0] xs32;
        input [31:0] s;
        reg [31:0] t;
        begin
            t = s ^ (s << 13);
            t = t ^ (t >> 17);
            t = t ^ (t << 5);
            xs32 = t;
        end
    endfunction

    always @(posedge clk) begin : slave
        integer idx;
        if (!aresetn) begin
            m_arready <= 1'b0; m_rvalid <= 1'b0; m_rlast <= 1'b0;
            m_awready <= 1'b0; m_wready <= 1'b0; m_bvalid <= 1'b0;
            rq_h = 0; rq_t = 0; rq_n = 0; r_beat = 0;
            wq_h = 0; wq_t = 0; wq_n = 0; w_beat = 0; b_pend = 0;
            p_arv <= 1'b0; p_arr <= 1'b0; p_awv <= 1'b0; p_awr <= 1'b0; p_wv <= 1'b0; p_wr <= 1'b0;
        end else begin
            // ---- VALID and payload must hold until READY
            if (p_arv && !p_arr && (!m_arvalid || (m_araddr != p_araddr))) note_err("AR changed before ARREADY");
            if (p_awv && !p_awr && (!m_awvalid || (m_awaddr != p_awaddr))) note_err("AW changed before AWREADY");
            if (p_wv && !p_wr && (!m_wvalid || (m_wdata != p_wdata) || (m_wlast != p_wlast))) note_err("W changed before WREADY");
            p_arv <= m_arvalid; p_arr <= m_arready; p_araddr <= m_araddr;
            p_awv <= m_awvalid; p_awr <= m_awready; p_awaddr <= m_awaddr;
            p_wv  <= m_wvalid;  p_wr  <= m_wready;  p_wdata  <= m_wdata; p_wlast <= m_wlast;
            if (quiet && (m_arvalid || m_awvalid || m_wvalid)) note_err("bus activity while the engine must be idle");
            // stall mode 3: of every 2048 clocks the WRITE side of the slave is frozen for 1792 (no AW, W, B)
            // while reads keep flowing, so the write FIFO fills and the engine has to hold back the loader
            // (RREADY), the normaliser and the sweeps. Without it the FIFO never fills.
            frz = frz_on && ((fz_cnt & 2047) >= 256);
            fz_cnt = fz_cnt + 1;

            // ---- AR
            if (m_arvalid && m_arready) begin
                n_ar = n_ar + 1;
                if (m_arlen != 8'd7 || m_arsize != 3'd4 || m_arburst != 2'b01) note_err("AR burst shape (want 8 beats of 16 bytes, INCR)");
                if (m_arlock !== 1'b0 || m_arcache !== 4'b0011 || m_arprot !== 3'b000 || m_arqos !== 4'b0000) note_err("AR sideband (want LOCK 0, CACHE 0011, PROT 000, QOS 0)");
                if (m_araddr[31:20] != IN_BASE[31:20] || m_araddr[6:0] != 7'd0) note_err("AR address outside the input region or not a multiple of 128");
                idx = m_araddr[19:4];
                if (idx + 8 > in_words) note_err("AR burst beyond the input tensor");
                rq_idx[rq_t] = idx;
                rq_t = (rq_t + 1) % 16;
                rq_n = rq_n + 1;
                if (rq_n > 4) note_err("more than 4 read bursts outstanding");
            end
            // ---- R
            if (m_rvalid && m_rready) begin
                n_r = n_r + 1;
                r_beat = r_beat + 1;
                if (r_beat == 8) begin
                    r_beat = 0;
                    rq_h = (rq_h + 1) % 16;
                    rq_n = rq_n - 1;
                end
            end
            lfsr = xs32(lfsr);
            if (!m_rvalid || m_rready) begin
                if (rq_n > 0 && !(lfsr[7:0] < pct)) begin
                    idx = (rq_idx[rq_h] + r_beat) % MAXW;
                    m_rvalid <= 1'b1;
                    m_rdata  <= mem_in[idx];
                    m_rlast  <= (r_beat == 7) && !(inj_rlast != 0 && n_r < 8);
                    m_rresp  <= (inj_rresp != 0 && (n_r + 1) == inj_rresp) ? 2'b10 : 2'b00;
                end else begin
                    m_rvalid <= 1'b0;
                end
            end
            lfsr = xs32(lfsr);
            m_arready <= !(lfsr[7:0] < pct);

            // ---- AW
            if (m_awvalid && m_awready) begin
                n_aw = n_aw + 1;
                if (m_awlen != 8'd3 || m_awsize != 3'd4 || m_awburst != 2'b01) note_err("AW burst shape (want 4 beats of 16 bytes, INCR)");
                if (m_awlock !== 1'b0 || m_awcache !== 4'b0011 || m_awprot !== 3'b000 || m_awqos !== 4'b0000) note_err("AW sideband (want LOCK 0, CACHE 0011, PROT 000, QOS 0)");
                if ((m_awaddr[31:20] != O_BASE[31:20] && m_awaddr[31:20] != V_BASE[31:20]) || m_awaddr[5:0] != 6'd0)
                    note_err("AW address outside the output regions or not a multiple of 64");
                idx = m_awaddr[19:4];
                if (idx + 4 > out_words) note_err("AW burst beyond the output tensor");
                wq_idx[wq_t] = idx;
                wq_isv[wq_t] = (m_awaddr[31:20] == V_BASE[31:20]);
                wq_t = (wq_t + 1) % 16;
                wq_n = wq_n + 1;
            end
            // ---- W
            if (m_wvalid && m_wready) begin
                n_w = n_w + 1;
                if (wq_n == 0) begin
                    note_err("W beat without an address");
                end else begin
                    idx = (wq_idx[wq_h] + w_beat) % MAXW;
                    if (m_wstrb != 16'hFFFF) note_err("WSTRB not all ones");
                    if (m_wlast != (w_beat == 3)) note_err("WLAST at the wrong beat");
                    if (wq_isv[wq_h]) begin
                        mem_v[idx] = m_wdata;
                        if (cnt_v[idx] != 2'd3) cnt_v[idx] = cnt_v[idx] + 2'd1;
                    end else begin
                        mem_o[idx] = m_wdata;
                        if (cnt_o[idx] != 2'd3) cnt_o[idx] = cnt_o[idx] + 2'd1;
                    end
                    w_beat = w_beat + 1;
                    if (w_beat == 4) begin
                        w_beat = 0;
                        wq_h = (wq_h + 1) % 16;
                        wq_n = wq_n - 1;
                        b_pend = b_pend + 1;
                    end
                end
            end
            // ---- B
            if (m_bvalid && m_bready) begin
                n_b = n_b + 1;
                b_pend = b_pend - 1;
            end
            lfsr = xs32(lfsr);
            if (!m_bvalid || m_bready) begin
                m_bvalid <= (b_pend > 0) && !(frz || (lfsr[7:0] < pct));
                m_bresp  <= (inj_bresp != 0 && (n_b + 1) == inj_bresp) ? 2'b10 : 2'b00;
            end
            lfsr = xs32(lfsr);
            m_awready <= (wq_n < 8) && !(frz || (lfsr[7:0] < pct));
            lfsr = xs32(lfsr);
            m_wready  <= (wq_n > 0) && !(frz || (lfsr[7:0] < pct));
        end
    end

    // soft reset: the core reset pulse is exactly 4 clocks long (SPEC 4.5), one pulse per SRST
    // The whole sequence (RIP high: drain + pulse) is bounded by what is outstanding at SRST: at most 4
    // read bursts, one write burst and its B responses. 400 clocks is far above that with random stalls;
    // with write freezes a burst in flight can wait 1792 clocks.
    // STATUS: DONE must show in the very clock in which BUSY falls at the end of a run.
    reg     busy_d = 1'b0;
    always @(posedge clk) begin
        if (aresetn && busy_d && !dut.busy && !dut.core_rst && !dut.u_regs.status_w[1])
            note_err("STATUS shows neither BUSY nor DONE at the end of a run");
        busy_d = aresetn & dut.busy;
    end
    integer rst_len = 0, n_srst = 0, n_srst_want = 0, halt_len = 0, halt_max = 0;
    reg     rst_armed = 1'b0;
    always @(posedge clk) begin
        if (!aresetn) begin
            halt_len = 0;
        end else if (dut.rip) begin
            halt_len = halt_len + 1;
        end else if (halt_len != 0) begin
            if (halt_len > halt_max) halt_max = halt_len;
            if (halt_len > (frz_on ? 2600 : 400)) note_err($sformatf("soft reset took %0d clocks from SRST to the end of the core reset (RIP high)", halt_len));
            halt_len = 0;
        end
    end
    always @(posedge clk) begin
        if (!aresetn) begin
            rst_len = 0;
            rst_armed = 1'b0;
        end else if (!rst_armed) begin
            if (!dut.core_rst) rst_armed = 1'b1;             // the power-up reset has ended
        end else if (dut.core_rst) begin
            rst_len = rst_len + 1;
        end else if (rst_len != 0) begin
            n_srst = n_srst + 1;
            if (rst_len != 4) note_err($sformatf("core reset pulse of %0d clocks, expected 4", rst_len));
            rst_len = 0;
        end
    end

    // No transaction may be open when the core is reset by a soft reset, nor when a run reports DONE
    //. Sampled on the falling edge, between the updates of the memory slave.
    reg core_rst_q = 1'b0;
    always @(negedge clk) begin
        if (aresetn && rst_armed && dut.core_rst && !core_rst_q &&
            (rq_n != 0 || r_beat != 0 || wq_n != 0 || w_beat != 0 || b_pend != 0 || m_rvalid || m_bvalid || m_arvalid || m_awvalid || m_wvalid))
            note_err($sformatf("core reset with a transaction open: reads %0d (beat %0d), writes %0d (beat %0d), B pending %0d", rq_n, r_beat, wq_n, w_beat, b_pend));
        core_rst_q = dut.core_rst;
        if (aresetn && dut.done && (rq_n != 0 || wq_n != 0 || w_beat != 0 || b_pend != 0 || m_bvalid || m_awvalid || m_wvalid))
            note_err($sformatf("DONE with a transaction open: reads %0d, writes %0d (beat %0d), B pending %0d", rq_n, wq_n, w_beat, b_pend));
    end

    // AWREADY and WREADY of the control slave must always rise together
    always @(posedge clk) begin
        if (aresetn && (awready != wready)) note_err("AXI-Lite AWREADY and WREADY differ");
    end

    // ------------------------------------------------------------------ AXI4-Lite master tasks (drive on the falling edge)
    task axil_wr;
        input [11:0]  a;
        input [31:0]  d;
        input [3:0]   sb;
        input integer lag;                           // > 0: W after AW by lag cycles, < 0: AW after W
        integer t;
        integer k;
        integer alag;
        begin
            alag = (lag < 0) ? -lag : lag;
            @(negedge clk);
            if (lag >= 0) begin
                awaddr = a; awvalid = 1'b1;
                for (k = 0; k < alag; k = k + 1) @(negedge clk);
                wdata = d; wstrb = sb; wvalid = 1'b1;
            end else begin
                wdata = d; wstrb = sb; wvalid = 1'b1;
                for (k = 0; k < alag; k = k + 1) @(negedge clk);
                awaddr = a; awvalid = 1'b1;
            end
            t = 0;
            while (!(awready && wready) && t < 100) begin
                @(negedge clk);
                t = t + 1;
            end
            if (t >= 100) note_err($sformatf("AXI-Lite write: no AWREADY/WREADY within 100 cycles, addr %h lag %0d", a, lag));
            @(negedge clk);
            awvalid = 1'b0; wvalid = 1'b0;
            t = 0;
            while (!bvalid && t < 100) begin
                @(negedge clk);
                t = t + 1;
            end
            if (t >= 100) note_err($sformatf("AXI-Lite write: no BVALID within 100 cycles, addr %h lag %0d", a, lag));
            for (k = 0; k < (alag % 3); k = k + 1) @(negedge clk);
            // BVALID must hold until BREADY and fall after the handshake
            if (bvalid !== 1'b1) note_err($sformatf("AXI-Lite write: BVALID dropped before BREADY, addr %h lag %0d", a, lag));
            bready = 1'b1;
            @(negedge clk);
            bready = 1'b0;
            if (bvalid !== 1'b0) note_err($sformatf("AXI-Lite write: BVALID still high after the handshake, addr %h", a));
        end
    endtask

    task axil_rd;
        input  [11:0] a;
        output [31:0] d;
        integer t;
        integer k;
        begin
            @(negedge clk);
            araddr = a; arvalid = 1'b1; rready = 1'b0;
            t = 0;
            while (!arready && t < 100) begin
                @(negedge clk);
                t = t + 1;
            end
            if (t >= 100) note_err($sformatf("AXI-Lite read: no ARREADY within 100 cycles, addr %h", a));
            @(negedge clk);
            arvalid = 1'b0;
            t = 0;
            while (!rvalid && t < 100) begin
                @(negedge clk);
                t = t + 1;
            end
            if (t >= 100) note_err($sformatf("AXI-Lite read: no RVALID within 100 cycles, addr %h", a));
            d = rdata;
            // RREADY 0, 1 or 2 clocks late: RVALID and RDATA must hold until the handshake, then RVALID
            // must fall
            for (k = 0; k < (rd_seq % 3); k = k + 1) begin
                @(negedge clk);
                if (rvalid !== 1'b1 || rdata !== d) note_err($sformatf("AXI-Lite read: RVALID or RDATA changed before RREADY, addr %h", a));
            end
            rd_seq = rd_seq + 1;
            rready = 1'b1;
            @(negedge clk);
            rready = 1'b0;
            if (rvalid !== 1'b0) note_err($sformatf("AXI-Lite read: RVALID still high after the handshake, addr %h", a));
        end
    endtask

    task expect_reg;
        input [11:0]  a;
        input [31:0]  want;
        input string  what;
        reg [31:0] got;
        begin
            axil_rd(a, got);
            if (got !== want) note_err($sformatf("%0s: register %h reads %h, expected %h", what, a, got, want));
        end
    endtask

    task bad_cfg;                                     // a run with one bad register must end at once with ERR[0]
        input integer n;
        input integer nh;
        input [31:0]  a_in;
        input [31:0]  a_o;
        input [31:0]  a_v;
        input string  what;
        begin
            axil_wr(R_N, n, 4'hF, 0);
            axil_wr(R_NH, nh, 4'hF, 0);
            axil_wr(R_IN, a_in, 4'hF, 0);
            axil_wr(R_OUTO, a_o, 4'hF, 0);
            axil_wr(R_OUTV, a_v, 4'hF, 0);
            axil_wr(R_CTRL, 32'h1, 4'hF, 0);
            repeat (20) @(negedge clk);
            expect_reg(R_STATUS, 32'h00000016, $sformatf("STATUS after a run with %0s", what));
            expect_reg(R_ERR, 32'h00000001, $sformatf("ERR after a run with %0s", what));
        end
    endtask

    // ------------------------------------------------------------------ register tests
    task reg_tests;
        integer lag;
        reg [31:0] pat;
        begin
            expect_reg(R_ID, 32'h59323641, "ID");
            expect_reg(R_VER, 32'h00010000, "VERSION");
            expect_reg(R_BUILD, {EB[7:0], Q_PAR[7:0], N_MAX[15:0]}, "BUILD");
            expect_reg(R_BUILD2, {16'd32, 16'd64}, "BUILD2");
            expect_reg(R_STATUS, 32'h00000010, "STATUS after reset (IDLE only)");
            expect_reg(R_ERR, 32'd0, "ERR after reset");
            // every register at its reset value; DBG = idle core: both masters idle, FIFO empty
            expect_reg(R_CTRL, 32'd0, "CTRL after reset");
            expect_reg(R_SCRATCH, 32'd0, "SCRATCH after reset");
            expect_reg(R_IN, 32'd0, "IN_ADDR after reset");
            expect_reg(R_OUTO, 32'd0, "OUT_O after reset");
            expect_reg(R_OUTV, 32'd0, "OUT_V after reset");
            expect_reg(R_N, 32'd0, "N_TOK after reset");
            expect_reg(R_NH, 32'd0, "N_HEADS after reset");
            expect_reg(R_KMUL, 32'd0, "KMUL after reset");
            expect_reg(R_KSH, 32'd0, "KSH after reset");
            expect_reg(R_OSH, 32'd0, "OSH after reset");
            expect_reg(R_VSH, 32'd0, "VSH after reset");
            expect_reg(R_CYC, 32'd0, "CYCLES after reset");
            expect_reg(R_CHK, 32'd0, "CHK after reset");
            expect_reg(R_IRQ, 32'd0, "IRQ_STAT after reset");
            expect_reg(R_DBG, 32'h00700000, "DBG after reset");
            // AW and W on different cycles, both orders, lags 0..4
            for (lag = -4; lag <= 4; lag = lag + 1) begin
                pat = 32'hA5000000 + (lag + 8) * 32'h01010101;
                axil_wr(R_SCRATCH, pat, 4'hF, lag);
                expect_reg(R_SCRATCH, pat, "SCRATCH with AW/W lag");
            end
            axil_wr(R_SCRATCH, 32'hAABBCCDD, 4'hF, 0);
            axil_wr(R_SCRATCH, 32'h11223344, 4'b0101, 1);
            expect_reg(R_SCRATCH, 32'hAA22CC44, "SCRATCH byte strobes");
            // every writable register reads back, zero-extended; neighbours keep their value
            axil_wr(R_IN,   32'h12345680, 4'hF, 2);
            axil_wr(R_OUTO, 32'h23456740, 4'hF, -1);
            axil_wr(R_OUTV, 32'h345678C0, 4'hF, 3);
            axil_wr(R_N,    32'hFFFF01F3, 4'hF, -2);
            axil_wr(R_NH,   32'hFFFFFFF5, 4'hF, 1);
            axil_wr(R_KMUL, 32'hFFFF8294, 4'hF, -3);
            axil_wr(R_KSH,  32'hFFFFFFF1, 4'hF, 4);
            axil_wr(R_OSH,  32'hFFFFFFFE, 4'hF, -4);
            axil_wr(R_VSH,  32'hFFFFFFF9, 4'hF, 0);
            expect_reg(R_IN,   32'h12345680, "IN_ADDR");
            expect_reg(R_OUTO, 32'h23456740, "OUT_O");
            expect_reg(R_OUTV, 32'h345678C0, "OUT_V");
            expect_reg(R_N,    32'h000001F3, "N_TOK");
            expect_reg(R_NH,   32'h00000005, "N_HEADS");
            expect_reg(R_KMUL, 32'h00008294, "KMUL");
            expect_reg(R_KSH,  32'h00000011, "KSH");
            expect_reg(R_OSH,  32'h0000001E, "OSH");
            expect_reg(R_VSH,  32'h00000009, "VSH");
            expect_reg(R_SCRATCH, 32'hAA22CC44, "SCRATCH unchanged");
            // read-only registers ignore writes
            axil_wr(R_ID, 32'hFFFFFFFF, 4'hF, 1);
            expect_reg(R_ID, 32'h59323641, "ID after a write");
            // bad configuration: N = 0 -> the run ends at once with ERR[0], no bus activity
            axil_wr(R_N, 32'd0, 4'hF, 0);
            axil_wr(R_CTRL, 32'h1, 4'hF, 2);
            repeat (20) @(negedge clk);
            expect_reg(R_STATUS, 32'h00000016, "STATUS after a run with N = 0 (IDLE, ERR, DONE)");
            expect_reg(R_ERR, 32'h00000001, "ERR after a run with N = 0");
            if (irq !== 1'b0) note_err("irq high although IRQ_EN = 0");
            axil_wr(R_STATUS, 32'h2, 4'hF, -1);
            expect_reg(R_STATUS, 32'h00000014, "STATUS after clearing DONE");
            // misaligned address -> ERR[0]
            axil_wr(R_N, 32'd8, 4'hF, 0);
            axil_wr(R_NH, 32'd1, 4'hF, 0);
            axil_wr(R_IN, IN_BASE + 32'd16, 4'hF, 0);
            axil_wr(R_OUTO, O_BASE, 4'hF, 0);
            axil_wr(R_OUTV, V_BASE, 4'hF, 0);
            axil_wr(R_CTRL, 32'h1, 4'hF, 0);
            repeat (20) @(negedge clk);
            expect_reg(R_ERR, 32'h00000001, "ERR after a run with a misaligned IN_ADDR");
            // every other configuration check of the core, one at a time
            bad_cfg(N_MAX + 1, 1, IN_BASE, O_BASE, V_BASE, "N = N_MAX + 1");
            bad_cfg(8, 0, IN_BASE, O_BASE, V_BASE, "heads = 0");
            bad_cfg(8, 9, IN_BASE, O_BASE, V_BASE, "heads = 9");
            bad_cfg(8, 1, IN_BASE + 32'd64, O_BASE, V_BASE, "IN_ADDR not a multiple of 128");
            bad_cfg(8, 1, IN_BASE, O_BASE + 32'd32, V_BASE, "OUT_O not a multiple of 64");
            bad_cfg(8, 1, IN_BASE, O_BASE, V_BASE + 32'd16, "OUT_V not a multiple of 64");
            axil_wr(R_IRQ, 32'h1, 4'hF, 0);
            $display("INFO register tests finished, mismatches so far %0d", errors);
        end
    endtask

    // ------------------------------------------------------------------ case handling
    function integer file_ok;
        input string fn;
        integer fd;
        begin
            fd = $fopen(fn, "r");
            file_ok = (fd != 0);
            if (fd != 0) $fclose(fd);
        end
    endfunction

    integer c_n, c_nh, c_kmul, c_ksh, c_osh, c_vsh;
    reg [31:0] c_chk;

    task load_case;
        input integer cid;
        string dir;
        string f_cfg;
        string f_in;
        string f_o;
        string f_v;
        integer k;
        integer okc;
        begin
            dir   = $sformatf("%0s/c%03d", root, cid);
            f_cfg = $sformatf("%0s/cfg.hex", dir);
            f_in  = $sformatf("%0s/in.hex", dir);
            f_o   = $sformatf("%0s/exp_o.hex", dir);
            f_v   = $sformatf("%0s/exp_v.hex", dir);
            okc = file_ok(f_cfg);
            if (okc != 0) okc = file_ok(f_in);
            if (okc != 0) okc = file_ok(f_o);
            if (okc != 0) okc = file_ok(f_v);
            if (okc == 0) begin
                $display("FAIL cannot open the vector files of %0s", dir);
                $finish;
            end
            for (k = 0; k < 16; k = k + 1) cfg[k] = 32'd0;
            $readmemh(f_cfg, cfg, 0, 11);
            if (cfg[0] !== 32'h59323643) note_err($sformatf("%0s/cfg.hex has no magic word", dir));
            if (cfg[7] != EB) begin
                $display("FAIL vectors of %0s were made for EB=%0d, the DUT is built with EB=%0d", dir, cfg[7], EB);
                $finish;
            end
            c_n = cfg[1]; c_nh = cfg[2]; c_kmul = cfg[3]; c_ksh = cfg[4]; c_osh = cfg[5]; c_vsh = cfg[6];
            c_chk = cfg[8];
            in_words = cfg[9]; out_words = cfg[10];
            if (in_words != c_n * c_nh * 8 || out_words != c_n * c_nh * 4 || in_words > MAXW)
                note_err($sformatf("%0s/cfg.hex word counts do not fit N and heads", dir));
            for (k = 0; k < MAXW; k = k + 1) begin
                mem_in[k] = {4{32'hA5A5A5A5}};
                mem_o[k]  = SENT;
                mem_v[k]  = SENT;
                exp_o[k]  = 128'd0;
                exp_v[k]  = 128'd0;
                cnt_o[k]  = 2'd0;
                cnt_v[k]  = 2'd0;
            end
            $readmemh(f_in, mem_in, 0, in_words - 1);
            $readmemh(f_o, exp_o, 0, out_words - 1);
            $readmemh(f_v, exp_v, 0, out_words - 1);
            if (fault == 1) mem_in[2] = mem_in[2] ^ 128'h40;         // bit 6 of k[0][0] of token 0 (a change of 64)
            n_ar = 0; n_r = 0; n_aw = 0; n_w = 0; n_b = 0;
        end
    endtask

    task program_regs;
        input integer sel;                           // varies the AW/W lag per register
        begin
            axil_wr(R_IN,   IN_BASE, 4'hF, (sel % 9) - 4);
            axil_wr(R_OUTO, O_BASE,  4'hF, ((sel + 3) % 9) - 4);
            axil_wr(R_OUTV, V_BASE,  4'hF, ((sel + 5) % 9) - 4);
            axil_wr(R_N,    (fault == 4) ? (c_n - 1) : c_n, 4'hF, ((sel + 1) % 9) - 4);
            axil_wr(R_NH,   c_nh,    4'hF, ((sel + 7) % 9) - 4);
            axil_wr(R_KMUL, (fault == 2) ? (c_kmul / 2) : c_kmul, 4'hF, ((sel + 2) % 9) - 4);
            axil_wr(R_KSH,  c_ksh,   4'hF, ((sel + 4) % 9) - 4);
            axil_wr(R_OSH,  (fault == 3) ? ((c_osh + 1) & 31) : c_osh, 4'hF, ((sel + 6) % 9) - 4);
            axil_wr(R_VSH,  c_vsh,   4'hF, ((sel + 8) % 9) - 4);
        end
    endtask

    task wait_run;                                    // wait for the end of a run: irq, or STATUS polling
        input integer use_irq;
        integer tmo;
        integer t;
        integer nb;
        reg [31:0] s;
        reg fin;
        begin
            nb  = (c_n + Q_PAR - 1) / Q_PAR;
            tmo = 5000 + c_nh * ((nb + 2) * (c_n + 600) + c_n * 120) * 3;
            if (frz_on) tmo = tmo * 16 + 20000;
            t = 0;
            fin = 1'b0;
            while (!fin && t < tmo) begin
                if (use_irq != 0) begin
                    @(negedge clk);
                    t = t + 1;
                    fin = irq;
                end else begin
                    if (irq !== 1'b0) note_err("irq high although IRQ_EN = 0");
                    axil_rd(R_STATUS, s);
                    t = t + 8;
                    if (!s[1] && s !== (((inj_rresp != 0 || inj_bresp != 0) && s[2]) ? 32'h5 : 32'h1))
                        note_err($sformatf("STATUS %h during a run, expected 00000001 (BUSY only)", s));
                    fin = s[1];
                end
            end
            if (!fin) begin
                $display("MISMATCH run did not finish within %0d cycles (N=%0d heads=%0d)", tmo, c_n, c_nh);
                $display("FAIL errors=%0d (time-out)", errors + 1);
                $finish;
            end
        end
    endtask

    task check_results;
        input integer cid;
        integer w;
        integer nbk;
        integer lim;
        integer bad;
        integer per_tok;
        reg [31:0] got;
        begin
            repeat (4) @(negedge clk);
            quiet = 1'b1;
            expect_reg(R_STATUS, 32'h00000012, "STATUS at the end of a run (IDLE, DONE)");
            expect_reg(R_ERR, 32'd0, "ERR at the end of a run");
            expect_reg(R_CHK, c_chk, "CHK");
            axil_rd(R_CYC, got);
            per_tok = c_nh * 4;
            bad = 0;
            for (w = 0; w < out_words; w = w + 1) begin
                if (mem_o[w] !== exp_o[w] || cnt_o[w] !== 2'd1) begin
                    bad = bad + 1;
                    if (bad <= 6) note_err($sformatf("case c%03d o tensor token %0d head %0d beat %0d: got %h (written %0d times), expected %h",
                                                     cid, w / per_tok, (w / 4) % c_nh, w % 4, mem_o[w], cnt_o[w], exp_o[w]));
                    else errors = errors + 1;
                end
                if (mem_v[w] !== exp_v[w] || cnt_v[w] !== 2'd1) begin
                    bad = bad + 1;
                    if (bad <= 6) note_err($sformatf("case c%03d v tensor token %0d head %0d beat %0d: got %h (written %0d times), expected %h",
                                                     cid, w / per_tok, (w / 4) % c_nh, w % 4, mem_v[w], cnt_v[w], exp_v[w]));
                    else errors = errors + 1;
                end
            end
            for (w = out_words; w < out_words + 256 && w < MAXW; w = w + 1) begin
                if (cnt_o[w] !== 2'd0 || cnt_v[w] !== 2'd0 || mem_o[w] !== SENT || mem_v[w] !== SENT)
                    note_err($sformatf("case c%03d: word %0d beyond the output tensors was written", cid, w));
            end
            if (n_ar != c_n * c_nh || n_r != in_words) note_err($sformatf("case c%03d: %0d AR / %0d R transfers, expected %0d / %0d", cid, n_ar, n_r, c_n * c_nh, in_words));
            if (n_aw != 2 * c_n * c_nh || n_w != 2 * out_words || n_b != n_aw)
                note_err($sformatf("case c%03d: %0d AW / %0d W / %0d B transfers, expected %0d / %0d / %0d", cid, n_aw, n_w, n_b, 2 * c_n * c_nh, 2 * out_words, 2 * c_n * c_nh));
            // speed guard: with an ideal bus a full-size run stays inside the cycle model of SPEC 6.1
            // (one sweep too many, or a sweep waiting for the normaliser, breaks it)
            nbk = (c_n + Q_PAR - 1) / Q_PAR;
            lim = c_nh * (8 * c_n + 17 + (nbk + 1) * (c_n + 17) + 440);
            if (pct == 0 && !frz_on && c_n >= 368) begin
                n_cyc_chk = n_cyc_chk + 1;
                if (got > lim) note_err($sformatf("case c%03d: %0d clocks with an ideal bus, the SPEC 6.1 model allows %0d", cid, got, lim));
            end
            words_chk = words_chk + 2 * out_words;
            $display("INFO case %0s c%03d N=%0d heads=%0d stall=%0d wfreeze=%0d cycles=%0d words_compared=%0d wrong=%0d", sname, cid, c_n, c_nh, pct, frz_on, got, 2 * out_words, bad);
        end
    endtask

    task set_stall;                                   // stall mode of an entry or of a soft-reset round
        input integer sel;
        integer m;
        begin
            m = (stall_arg >= 0) ? stall_arg : (sel % 4);    // default: rotates 0, 1, 2, 3
            pct    = (m == 0) ? 0 : (m == 2) ? 150 : 64;
            frz_on = (m == 3);
        end
    endtask

    task run_entry;
        input integer li;
        input integer mode;
        input integer cid;
        input integer arg;
        integer use_irq;
        integer t;
        integer r;
        integer d;
        integer est;
        integer nb;
        integer u;
        reg [31:0] s;
        begin
            use_irq = (li % 2 == 0);
            if (mode == 1) begin
                // ---- soft resets: sr_rounds starts of the case, each cut by SRST at a
                // different moment and under a different stall mode; every drain must be clean.
                //   round 0: the list's delay, with a second START while busy (ERR[6])
                //   round 1: 20 clocks after START, early in the load (many reads outstanding)
                //   odd rounds: a random moment of the load phase; even rounds: anywhere in the run
                nb  = (c_n + Q_PAR - 1) / Q_PAR;
                for (r = 0; r < sr_rounds; r = r + 1) begin
                    set_stall(li + r);
                    load_case(cid);
                    nb  = (c_n + Q_PAR - 1) / Q_PAR;
                    est = c_nh * (c_n * 10 + (nb + 1) * (((c_n > 96) ? c_n : 96) + 17) + 500);
                    srnd = xs32(srnd);
                    u = srnd[31:1];
                    d = (r == 0) ? arg : (r == 1) ? 20 : ((r % 2) == 1) ? (8 + (u % (8 * c_n))) : (8 + (u % est));
                    program_regs(li + r);
                    quiet = 1'b0;
                    axil_wr(R_CTRL, 32'h5, 4'hF, 0);
                    if (r == 0) axil_wr(R_CTRL, 32'h5, 4'hF, 1);     // ignored: sets ERR[6]
                    repeat (d) @(negedge clk);
                    if (r == 0) expect_reg(R_ERR, 32'h00000040, "ERR[6] after a START while busy");
                    axil_wr(R_CTRL, 32'h2, 4'hF, -2);                // SRST
                    n_srst_want = n_srst_want + 1;
                    t = 0;
                    s = 32'h8;
                    while (s[3] && t < 4000) begin
                        axil_rd(R_STATUS, s);
                        if (s[3] && s[4]) note_err($sformatf("STATUS %h: IDLE together with RIP", s));
                        t = t + 1;
                    end
                    if (s[3]) begin
                        $display("MISMATCH soft reset did not finish (STATUS %h)", s);
                        $display("FAIL errors=%0d (time-out)", errors + 1);
                        $finish;
                    end
                    quiet = 1'b1;
                    repeat (300) @(negedge clk);
                    expect_reg(R_STATUS, 32'h00000010, "STATUS after a soft reset (IDLE only)");
                    expect_reg(R_ERR, 32'd0, "ERR after a soft reset");
                    if (rq_n != 0 || r_beat != 0 || wq_n != 0 || w_beat != 0 || b_pend != 0 || m_rvalid || m_bvalid)
                        note_err($sformatf("soft reset (round %0d, %0d clocks after START) left a transaction open: reads %0d (beat %0d), writes %0d (beat %0d), B pending %0d",
                                           r, d, rq_n, r_beat, wq_n, w_beat, b_pend));
                    if (irq !== 1'b0) note_err("irq high after a soft reset");
                end
            end
            set_stall(li);
            load_case(cid);
            program_regs(li + 4);
            quiet = 1'b0;
            axil_wr(R_CTRL, (use_irq != 0) ? 32'h5 : 32'h1, 4'hF, (li % 5) - 2);
            expect_reg(R_STATUS, 32'h00000001, "STATUS right after START (BUSY only)");
            wait_run(use_irq);
            check_results(cid);
            if (use_irq != 0) begin
                expect_reg(R_IRQ, 32'h1, "IRQ_STAT at the end of a run");
                axil_wr(R_IRQ, 32'h1, 4'hF, 0);
                @(negedge clk);
                if (irq !== 1'b0) note_err("irq still high after IRQ_STAT was cleared");
            end
            executed = executed + 1;
        end
    endtask

    // ------------------------------------------------------------------ error flags
    // The memory slave answers one R beat, then one B response, with SLVERR: the run must still end
    // and report ERR[1] / ERR[3]. Then the first read burst ends without RLAST: ERR[2] must rise.
    // That run cannot end (the slave broke the protocol), so the bench closes it with aresetn.
    integer n_err_tests = 0;
    task err_tests;
        input integer cid;
        integer t;
        reg [31:0] s;
        begin
            set_stall(1);
            load_case(cid);
            program_regs(2);
            inj_rresp = 5;
            quiet = 1'b0;
            axil_wr(R_CTRL, 32'h1, 4'hF, 0);
            wait_run(0);
            repeat (4) @(negedge clk);
            quiet = 1'b1;
            inj_rresp = 0;
            expect_reg(R_STATUS, 32'h00000016, "STATUS after a run with an RRESP error (IDLE, ERR, DONE)");
            expect_reg(R_ERR, 32'h00000002, "ERR[1] after an RRESP error");
            n_err_tests = n_err_tests + 1;
            load_case(cid);
            program_regs(5);
            inj_bresp = 3;
            quiet = 1'b0;
            axil_wr(R_CTRL, 32'h1, 4'hF, 0);
            wait_run(0);
            repeat (4) @(negedge clk);
            quiet = 1'b1;
            inj_bresp = 0;
            expect_reg(R_STATUS, 32'h00000016, "STATUS after a run with a BRESP error (IDLE, ERR, DONE)");
            expect_reg(R_ERR, 32'h00000008, "ERR[3] after a BRESP error");
            n_err_tests = n_err_tests + 1;
            load_case(cid);
            program_regs(7);
            inj_rlast = 1;
            quiet = 1'b0;
            axil_wr(R_CTRL, 32'h1, 4'hF, 0);
            t = 0;
            s = 32'd0;
            while (!s[2] && t < 200) begin
                axil_rd(R_ERR, s);
                t = t + 1;
            end
            if (s !== 32'h00000004) note_err($sformatf("ERR %h after a read burst without RLAST, expected 00000004", s));
            n_err_tests = n_err_tests + 1;
            @(negedge clk);
            aresetn = 1'b0;
            inj_rlast = 0;
            quiet = 1'b1;
            repeat (8) @(negedge clk);
            aresetn = 1'b1;
            repeat (4) @(negedge clk);
            expect_reg(R_ID, 32'h59323641, "ID after the hardware reset that closes the RLAST test");
            expect_reg(R_STATUS, 32'h00000010, "STATUS after that reset (IDLE only)");
            $display("INFO error-flag tests finished, mismatches so far %0d", errors);
        end
    endtask

    // ------------------------------------------------------------------ main
    integer nlist;
    integer li;
    string  lfile;
    initial begin
        if (!$value$plusargs("root=%s", root)) root = (EB == 8) ? "golden/vectors/eb8" : "golden/vectors/eb10";
        if (!$value$plusargs("list=%s", lname)) lname = "quick";
        if (!$value$plusargs("stall=%d", stall_arg)) stall_arg = -1;
        if (!$value$plusargs("fault=%d", fault)) fault = 0;
        if (!$value$plusargs("srounds=%d", sr_rounds)) sr_rounds = 6;
        if (!$value$plusargs("xroot=%s", xroot)) xroot = (EB == 8) ? "golden/vectors_kw/eb8" : "golden/vectors_kw/eb10";
        if (!$value$plusargs("noextra=%d", noextra)) noextra = 0;
        sname = "main";
        lfile = $sformatf("%0s/list_%0s.hex", root, lname);
        $display("INFO tb_y26_attn EB=%0d Q_PAR=%0d N_MAX=%0d list=%0s stall=%0d fault=%0d", EB, Q_PAR, N_MAX, lfile, stall_arg, fault);
        if (!file_ok(lfile)) begin
            $display("FAIL cannot open %0s (run from the attn_engine folder)", lfile);
            $finish;
        end
        lst[0] = 32'd0;
        $readmemh(lfile, lst);
        nlist = lst[0];
        if (nlist < 1 || nlist > 1300) begin
            $display("FAIL list %0s holds %0d entries", lfile, nlist);
            $finish;
        end
        repeat (8) @(negedge clk);
        aresetn = 1'b1;
        repeat (4) @(negedge clk);
        reg_tests;
        err_tests(lst[2]);
        for (li = 0; li < nlist; li = li + 1)
            run_entry(li, lst[1 + 3*li], lst[2 + 3*li], lst[3 + 3*li]);
        // extra directed cases (golden/make_kw_extra.py): always run after the list;
        // a missing set is a FAIL, +noextra=1 leaves them out on purpose
        if (noextra == 0) begin
            lfile = $sformatf("%0s/list_extra.hex", xroot);
            if (!file_ok(lfile)) begin
                $display("FAIL cannot open %0s (extra directed cases; +noextra=1 leaves them out)", lfile);
                $finish;
            end
            lst2[0] = 32'd0;
            $readmemh(lfile, lst2);
            nx = lst2[0];
            if (nx < 1 || nx > 300) begin
                $display("FAIL list %0s holds %0d entries", lfile, nx);
                $finish;
            end
            root = xroot;
            sname = "extra";
            for (li = 0; li < nx; li = li + 1)
                run_entry(nlist + li, lst2[1 + 3*li], lst2[2 + 3*li], lst2[3 + 3*li]);
        end
        repeat (50) @(negedge clk);
        if (executed != nlist + nx) begin
            errors = errors + 1;
            $display("MISMATCH %0d cases executed, the lists hold %0d + %0d", executed, nlist, nx);
        end
        if (n_err_tests != 3) begin
            errors = errors + 1;
            $display("MISMATCH %0d error-flag tests executed, expected 3", n_err_tests);
        end
        if (n_srst != n_srst_want) begin
            errors = errors + 1;
            $display("MISMATCH %0d core reset pulses seen, %0d soft resets issued", n_srst, n_srst_want);
        end
        if (errors == 0) $display("PASS cases=%0d (list %0d + extra %0d) words_compared=%0d list=%0s soft_resets=%0d drain_max=%0d cycle_checks=%0d", executed, nlist, nx, words_chk, lname, n_srst, halt_max, n_cyc_chk);
        else             $display("FAIL errors=%0d cases=%0d list=%0s", errors, executed, lname);
        $finish;
    end
endmodule
