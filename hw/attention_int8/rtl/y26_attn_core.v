// y26_attn_core.v -- Core of the INT8 attention engine: loads Q, K and V of each head, computes Q·Kᵀ, the integer softmax and A·V, and writes o and the v pass-through.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module y26_attn_core #(
    parameter Q_PAR     = 4,
    parameter N_MAX     = 512,
    parameter EB        = 10,
    parameter ADDR_W    = 32,
    parameter RAM_STYLE = "block"
)(
    input  wire              clk,
    input  wire              rst,
    input  wire              start,
    input  wire              halt,
    input  wire [ADDR_W-1:0] cfg_in_addr,
    input  wire [ADDR_W-1:0] cfg_o_addr,
    input  wire [ADDR_W-1:0] cfg_v_addr,
    input  wire [15:0]       cfg_n,
    input  wire [3:0]        cfg_nh,
    input  wire [15:0]       cfg_kmul,
    input  wire [4:0]        cfg_ksh,
    input  wire [4:0]        cfg_osh,
    input  wire [3:0]        cfg_vsh,
    output reg               busy,
    output reg               done,
    output reg  [7:0]        err,
    output reg  [31:0]       cycles,
    output wire [31:0]       chk,
    output wire [31:0]       dbg,
    output wire              rd_idle,
    output wire              wr_idle,
    // AXI4 master, read
    output wire [ADDR_W-1:0] m_axi_araddr,
    output wire [7:0]        m_axi_arlen,
    output wire [2:0]        m_axi_arsize,
    output wire [1:0]        m_axi_arburst,
    output wire              m_axi_arvalid,
    input  wire              m_axi_arready,
    input  wire [127:0]      m_axi_rdata,
    input  wire [1:0]        m_axi_rresp,
    input  wire              m_axi_rlast,
    input  wire              m_axi_rvalid,
    output wire              m_axi_rready,
    // AXI4 master, write
    output wire [ADDR_W-1:0] m_axi_awaddr,
    output wire [7:0]        m_axi_awlen,
    output wire [2:0]        m_axi_awsize,
    output wire [1:0]        m_axi_awburst,
    output wire              m_axi_awvalid,
    input  wire              m_axi_awready,
    output wire [127:0]      m_axi_wdata,
    output wire [15:0]       m_axi_wstrb,
    output wire              m_axi_wlast,
    output wire              m_axi_wvalid,
    input  wire              m_axi_wready,
    input  wire [1:0]        m_axi_bresp,
    input  wire              m_axi_bvalid,
    output wire              m_axi_bready
);
    // ------------------------------------------------------------------ constants
    localparam KD     = 32;                  // key_dim  (bytes of q and of k per head)
    localparam HD     = 64;                  // head_dim (bytes of v and of o per head)
    localparam LVK    = 5;                   // log2(KD)
    localparam DATA_W = 128;
    localparam NW     = $clog2(N_MAX);
    localparam LQ     = $clog2(Q_PAR);
    localparam SW     = 21;                  // score width
    localparam EW     = EB + 1;              // e is 0 .. 2^EB
    localparam AW     = EB + 17;             // accumulator, |A| <= N_MAX * 2^(EB+7), N_MAX <= 512
    localparam ZW     = EB + NW + 1;         // Z <= N_MAX * 2^EB
    localparam QW     = KD * 8;
    localparam VW     = HD * 8;
    localparam FAW    = 5;                   // write FIFO: 32 beats
    localparam NREP   = 4;                   // copies of e per lane (fan-out)
    localparam L_S    = 11;
    localparam L_E    = 8;
    localparam L_VA   = 7;
    localparam L_P    = 11;
    localparam [5:0] G_Q0   = 6'd2;          // gap cycle of the first Q RAM read
    localparam [5:0] G_SNAP = 6'd16;         // gap cycle of the hand-over
    localparam [2:0] S_IDLE = 3'd0, S_CHECK = 3'd1, S_LOADGO = 3'd2, S_LOAD = 3'd3,
                     S_GAP = 3'd4, S_SWEEP = 3'd5, S_FLUSH = 3'd6, S_DONE = 3'd7;
    // deliberate-fault hooks for tb/run_faults.sh (the harness skips `ifdef ..MUT.. blocks)
`ifdef Y26_MUT_MASK_ALL
    localparam MUT_MASK_ALL = 1;
`else
    localparam MUT_MASK_ALL = 0;
`endif
`ifdef Y26_MUT_VSH_TRUNC
    localparam MUT_VSH_TRUNC = 1;
`else
    localparam MUT_VSH_TRUNC = 0;
`endif
`ifdef Y26_MUT_MAX_FROM_ZERO
    localparam MUT_MAX_FROM_ZERO = 1;
`else
    localparam MUT_MAX_FROM_ZERO = 0;
`endif

    // ------------------------------------------------------------------ run configuration (latched at start)
    reg  [2:0]        st;
    reg  [NW:0]       n_r;
    reg  [3:0]        nh_r;
    reg  [3:0]        head;
    reg  [15:0]       kmul_r;
    reg  [4:0]        ksh_r;
    reg  [4:0]        osh_r;
    reg  [3:0]        vsh_r;
    reg               bad_r;
    reg  [ADDR_W-1:0] in_head;               // address of token 0 of the current head, input tensor
    reg  [ADDR_W-1:0] v_head;
    reg  [ADDR_W-1:0] o_head;
    reg  [ADDR_W-1:0] in_stride;             // heads * 128 bytes
    reg  [ADDR_W-1:0] o_stride;              // heads * 64 bytes
    reg  [ADDR_W-1:0] v_addr;
    reg  [ADDR_W-1:0] o_addr;
    reg  [NW:0]       nb;                    // batches per head
    reg  [NW+1:0]     b;                     // sweep index 0 .. nb+1
    reg  [NW:0]       j;                     // token of the running sweep
    reg  [5:0]        g;                     // gap cycle
    reg  [NW-1:0]     jw;                    // score write address
    reg  [NW-1:0]     jv;                    // value read address
    reg  [NW:0]       ld_tok;                // token being loaded

    wire [NW:0]   n_m1     = n_r - 1'b1;
    wire [3:0]    nh_m1    = nh_r - 4'd1;
    wire [NW+1:0] nb_p1    = {1'b0, nb} + 1'b1;
    wire cfg_bad = (cfg_n == 16'd0) || (cfg_n > N_MAX) || (cfg_nh == 4'd0) || (cfg_nh > 4'd8) ||
                   (cfg_in_addr[6:0] != 7'd0) || (cfg_o_addr[5:0] != 6'd0) || (cfg_v_addr[5:0] != 6'd0);

    // ------------------------------------------------------------------ AXI masters
    wire               rd_go = (st == S_LOADGO);
    wire               ld_valid;
    wire [DATA_W-1:0]  ld_data;
    wire [3:0]         ld_beat;
    wire               ld_last;
    wire               rd_done;
    wire               rd_err_resp, rd_err_last;
    wire [FAW:0]       w_free;
    wire               w_empty;
    wire               w_err_resp, w_err_ovf;
    wire               ld_ready = (w_free >= 6'd3);          // room for the v beat in flight plus one
    wire               ld_hs    = ld_valid & ld_ready;

    y26_axi_rd #(.ADDR_W(ADDR_W), .DATA_W(DATA_W), .CNT_W(NW+1), .BEATS(8), .MAX_OUT(4)) u_rd (
        .clk(clk), .rst(rst), .go(rd_go), .base(in_head), .stride(in_stride), .count(n_r), .halt(halt),
        .s_valid(ld_valid), .s_ready(ld_ready), .s_data(ld_data), .s_beat(ld_beat), .s_last(ld_last),
        .done(rd_done), .idle(rd_idle), .err_resp(rd_err_resp), .err_last(rd_err_last),
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen), .m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst), .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp), .m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid), .m_axi_rready(m_axi_rready));

    // v pass-through: re-quantise the 16 bytes of a v beat (SPEC 2.7)
    function [7:0] rq8;
        input [7:0] vin;
        input [3:0] sh;                      // signed: fv - fq
        input       trunc;                   // fault hook: no rounding
        reg signed [15:0] vx;
        reg signed [15:0] t;
        reg [3:0] rs;
        begin
            vx = {{8{vin[7]}}, vin};
            rs = ~sh + 4'd1;                 // -sh, 1 .. 8, used when sh < 0
            if (!sh[3])     t = vx <<< sh[2:0];
            else if (trunc) t = vx >>> rs;
            else            t = (vx + (16'sd1 <<< (rs - 4'd1))) >>> rs;
            if (t > 16'sd127)       rq8 = 8'h7F;
            else if (t < -16'sd128) rq8 = 8'h80;
            else                    rq8 = t[7:0];
        end
    endfunction
    wire [DATA_W-1:0] vrq_w;
    genvar gb;
    generate
        for (gb = 0; gb < 16; gb = gb + 1) begin : g_vrq
            assign vrq_w[8*gb +: 8] = rq8(ld_data[8*gb +: 8], vsh_r, MUT_VSH_TRUNC != 0);
        end
    endgenerate

    reg               v_push;
    reg               v_push_cmd;
    reg [DATA_W-1:0]  v_push_data;
    wire              o_push;
    wire [DATA_W-1:0] o_data;
    wire              o_last;
    wire              w_push      = v_push | o_push;
    wire [DATA_W-1:0] w_push_data = v_push ? v_push_data : o_data;
    wire              w_push_cmd  = (v_push & v_push_cmd) | (o_push & o_last);
    wire [ADDR_W-1:0] w_push_addr = v_push ? v_addr : o_addr;
    wire              chk_clr     = start & (st == S_IDLE);

    y26_axi_wr #(.ADDR_W(ADDR_W), .DATA_W(DATA_W), .BEATS(HD/16), .FAW(FAW), .CAW(3)) u_wr (
        .clk(clk), .rst(rst), .halt(halt), .push(w_push), .push_data(w_push_data),
        .push_cmd(w_push_cmd), .push_addr(w_push_addr), .free(w_free), .idle(wr_idle), .empty(w_empty),
        .err_resp(w_err_resp), .err_ovf(w_err_ovf), .chk_clr(chk_clr), .chk(chk),
        .m_axi_awaddr(m_axi_awaddr), .m_axi_awlen(m_axi_awlen), .m_axi_awsize(m_axi_awsize),
        .m_axi_awburst(m_axi_awburst), .m_axi_awvalid(m_axi_awvalid), .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata), .m_axi_wstrb(m_axi_wstrb), .m_axi_wlast(m_axi_wlast),
        .m_axi_wvalid(m_axi_wvalid), .m_axi_wready(m_axi_wready),
        .m_axi_bresp(m_axi_bresp), .m_axi_bvalid(m_axi_bvalid), .m_axi_bready(m_axi_bready));

    // ------------------------------------------------------------------ token RAMs
    // record of a (token, head): beats 0-1 = q, 2-3 = k, 4-7 = v (byte 0 of a beat in bits [7:0])
    reg  [DATA_W-1:0] asm0, asm1, asm2;      // earlier beats of the field being received (asm2 = newest)
    wire              q_we  = ld_hs & (ld_beat == 4'd1);
    wire              k_we  = ld_hs & (ld_beat == 4'd3);
    wire              v_we  = ld_hs & (ld_beat == 4'd7);
    wire [QW-1:0]     qk_wd = {ld_data, asm2};
    wire [VW-1:0]     v_wd  = {ld_data, asm2, asm1, asm0};
    wire [NW-1:0]     q_ra;
    wire [QW-1:0]     q_rq;
    wire [QW-1:0]     k_rq;
    wire [VW-1:0]     v_rq;
    wire [Q_PAR*SW-1:0] s_wd;
    wire [Q_PAR*SW-1:0] s_rq;

    always @(posedge clk) begin
        if (ld_hs) begin
            asm0 <= asm1;
            asm1 <= asm2;
            asm2 <= ld_data;
        end
        v_push_data <= vrq_w;
    end

    y26_ram_sdp #(.DW(QW), .AW(NW), .RAM_STYLE(RAM_STYLE)) u_qram (
        .clk(clk), .we(q_we), .wa(ld_tok[NW-1:0]), .wd(qk_wd), .ra(q_ra), .rq(q_rq));
    y26_ram_sdp #(.DW(QW), .AW(NW), .RAM_STYLE(RAM_STYLE)) u_kram (
        .clk(clk), .we(k_we), .wa(ld_tok[NW-1:0]), .wd(qk_wd), .ra(j[NW-1:0]), .rq(k_rq));
    y26_ram_sdp #(.DW(VW), .AW(NW), .RAM_STYLE(RAM_STYLE)) u_vram (
        .clk(clk), .we(v_we), .wa(ld_tok[NW-1:0]), .wd(v_wd), .ra(jv), .rq(v_rq));

    // ------------------------------------------------------------------ sweep control and valid pipes
    wire sw_run = (st == S_SWEEP);
    wire qk_act = sw_run & (b < {1'b0, nb});
    wire av_act = sw_run & (b != {(NW+2){1'b0}});
    wire first  = (j == {(NW+1){1'b0}});
    reg  [L_S:1] vq;                         // vq[k]: the QK data of cycle c is at stage k
    reg  [L_S:1] fq;                         // same, first token of the sweep
    reg  [L_P:1] va;
    reg  [L_P:1] fa;
    always @(posedge clk) begin
        if (rst) begin
            vq <= {L_S{1'b0}};
            fq <= {L_S{1'b0}};
            va <= {L_P{1'b0}};
            fa <= {L_P{1'b0}};
        end else begin
            vq <= {vq[L_S-1:1], qk_act};
            fq <= {fq[L_S-1:1], qk_act & first};
            va <= {va[L_P-1:1], av_act};
            fa <= {fa[L_P-1:1], av_act & first};
        end
    end

    y26_ram_sdp #(.DW(Q_PAR*SW), .AW(NW), .RAM_STYLE("block")) u_sram (
        .clk(clk), .we(vq[L_S]), .wa(jw), .wd(s_wd), .ra(j[NW-1:0]), .rq(s_rq));

    // ------------------------------------------------------------------ Q registers (loaded in the gap)
    reg  [QW-1:0] qreg [0:Q_PAR-1];
    wire          in_gap  = (st == S_GAP);
    wire [5:0]    gq      = g - G_Q0;
    wire [5:0]    gl      = g - (G_Q0 + 6'd2);
    wire          q_ld_ph = in_gap & (g >= (G_Q0 + 6'd2)) & (g < (G_Q0 + 6'd2 + Q_PAR));
    assign q_ra = {b[NW-LQ-1:0], gq[LQ-1:0]};               // b * Q_PAR + lane (only read in the gap)
    // A lane beyond the last token gets q = 0. Its results are never written out, but the two
    // lanes of a pair share one multiplier operand, so an undefined q there would turn the
    // valid lane into X in a 4-state simulation (the hardware would not care).
    wire [NW+LQ+1:0] q_tok    = {b, gl[LQ-1:0]};
    wire             q_tok_ok = (q_tok < {{(LQ+1){1'b0}}, n_r});
    always @(posedge clk) begin
        if (q_ld_ph) qreg[gl[LQ-1:0]] <= q_tok_ok ? q_rq : {QW{1'b0}};
    end

    // ------------------------------------------------------------------ QK pass
    wire signed [SW-1:0] s_now [0:Q_PAR-1];
    reg  signed [SW-1:0] mx    [0:Q_PAR-1];  // running maximum of the batch in the QK pass
    reg  signed [SW-1:0] mx2   [0:Q_PAR-1];  // maximum of the batch in the AV pass
    genvar gp, gc, gr;
    generate
        for (gp = 0; gp < Q_PAR/2; gp = gp + 1) begin : g_pair
            y26_qk_pair #(.KD(KD), .LV(LVK), .SW(SW)) u_qk (
                .clk(clk), .qa(qreg[2*gp]), .qb(qreg[2*gp+1]), .kw(k_rq),
                .sa(s_now[2*gp]), .sb(s_now[2*gp+1]));
        end
    endgenerate

    // ------------------------------------------------------------------ hand-over in the gap
    wire snap_need = (b >= 2);                               // the sweep that just ended had an AV pass
    wire norm_busy;
    wire handover  = in_gap & (g == G_SNAP) & (~snap_need | ~norm_busy);
    wire snap_load = handover & snap_need;
    wire [NW+1:0]    bs   = b - 2'd2;                        // batch that the AV pass just finished
    wire [NW+LQ+1:0] tok0 = {bs, {LQ{1'b0}}};
    wire [Q_PAR-1:0] lane_mask;

    // ------------------------------------------------------------------ AV pass
    wire [EW-1:0]          e_now [0:Q_PAR-1];
    reg  [ZW-1:0]          z     [0:Q_PAR-1];
    wire [Q_PAR*HD*AW-1:0] acc_flat;
    wire [Q_PAR*ZW-1:0]    z_flat;
    generate
        for (gp = 0; gp < Q_PAR; gp = gp + 1) begin : g_lane
            localparam [NW+LQ+1:0] LANE = gp;
            assign s_wd[gp*SW +: SW] = s_now[gp];
            assign lane_mask[gp] = (MUT_MASK_ALL != 0) | ((tok0 + LANE) < {{(LQ+1){1'b0}}, n_r});
            wire signed [SW-1:0] s_rd = s_rq[gp*SW +: SW];
            always @(posedge clk) begin
                if (vq[L_S]) begin
                    if (fq[L_S])                  mx[gp] <= (MUT_MAX_FROM_ZERO != 0) ? ((s_now[gp] > 0) ? s_now[gp] : {SW{1'b0}}) : s_now[gp];
                    else if (s_now[gp] > mx[gp])  mx[gp] <= s_now[gp];
                end
                if (handover) mx2[gp] <= mx[gp];
            end
            y26_expu #(.EB(EB), .SW(SW)) u_exp (
                .clk(clk), .s(s_rd), .mx(mx2[gp]), .kmul(kmul_r), .ksh(ksh_r), .e(e_now[gp]));
            always @(posedge clk) begin
                if (va[L_E]) z[gp] <= (fa[L_E] ? {ZW{1'b0}} : z[gp]) + e_now[gp];
            end
            assign z_flat[gp*ZW +: ZW] = z[gp];
            for (gr = 0; gr < NREP; gr = gr + 1) begin : g_rep
                (* keep = "true" *) reg [EW-1:0] e_rep;
                always @(posedge clk) e_rep <= e_now[gp];
                for (gc = 0; gc < HD/NREP; gc = gc + 1) begin : g_ch
                    localparam CH = gr*(HD/NREP) + gc;
                    wire signed [7:0] v_c = v_rq[8*CH +: 8];
                    y26_macc #(.EW(EW), .AW(AW)) u_macc (
                        .clk(clk), .e(e_rep), .v(v_c), .ce_p(va[L_P]), .sload_p(fa[L_P]),
                        .acc(acc_flat[(gp*HD + CH)*AW +: AW]));
                end
            end
        end
    endgenerate

    y26_norm #(.Q_PAR(Q_PAR), .HD(HD), .EB(EB), .AW(AW), .ZW(ZW), .FREE_W(FAW+1)) u_norm (
        .clk(clk), .rst(rst), .snap_load(snap_load), .lane_mask(lane_mask), .acc_flat(acc_flat),
        .z_flat(z_flat), .osh(osh_r), .o_free(w_free), .busy(norm_busy),
        .o_push(o_push), .o_data(o_data), .o_last(o_last));

    // ------------------------------------------------------------------ main state machine
    assign dbg = {st, 1'b0, head, norm_busy, rd_idle, wr_idle, w_empty, {(18-NW){1'b0}}, b};

    always @(posedge clk) begin
        if (rst) begin
            st         <= S_IDLE;
            busy       <= 1'b0;
            done       <= 1'b0;
            err        <= 8'd0;
            cycles     <= 32'd0;
            head       <= 4'd0;
            b          <= {(NW+2){1'b0}};
            j          <= {(NW+1){1'b0}};
            g          <= 6'd0;
            jw         <= {NW{1'b0}};
            jv         <= {NW{1'b0}};
            ld_tok     <= {(NW+1){1'b0}};
            v_push     <= 1'b0;
            v_push_cmd <= 1'b0;
            bad_r      <= 1'b0;
        end else begin
            done <= 1'b0;
            if (busy) cycles <= cycles + 32'd1;

            // ---- loader bookkeeping
            v_push     <= ld_hs & ld_beat[2];
            v_push_cmd <= ld_hs & (ld_beat == 4'd7);
            if (ld_hs & ld_last) ld_tok <= ld_tok + 1'b1;
            if (v_push & v_push_cmd) v_addr <= v_addr + o_stride;
            if (o_push & o_last)     o_addr <= o_addr + o_stride;

            // ---- pipeline counters
            if (vq[L_S])  jw <= jw + 1'b1;
            if (va[L_VA]) jv <= jv + 1'b1;

            // ---- sticky error flags of the run
            if (rd_err_resp)     err[1] <= 1'b1;
            if (rd_err_last)     err[2] <= 1'b1;
            if (w_err_resp)      err[3] <= 1'b1;
            if (w_err_ovf)       err[4] <= 1'b1;
            if (v_push & o_push) err[5] <= 1'b1;

            case (st)
                S_IDLE: if (start) begin
                    n_r     <= cfg_n[NW:0];
                    nh_r    <= cfg_nh;
                    kmul_r  <= cfg_kmul;
                    ksh_r   <= cfg_ksh;
                    osh_r   <= cfg_osh;
                    vsh_r   <= cfg_vsh;
                    in_head <= cfg_in_addr;
                    v_head  <= cfg_v_addr;
                    o_head  <= cfg_o_addr;
                    bad_r   <= cfg_bad;
                    err     <= 8'd0;
                    cycles  <= 32'd0;
                    busy    <= 1'b1;
                    head    <= 4'd0;
                    st      <= S_CHECK;
                end
                S_CHECK: begin
                    in_stride <= {{(ADDR_W-11){1'b0}}, nh_r, 7'd0};
                    o_stride  <= {{(ADDR_W-10){1'b0}}, nh_r, 6'd0};
                    nb        <= (n_r + (Q_PAR - 1)) >> LQ;
                    if (bad_r) begin
                        err[0] <= 1'b1;
                        st     <= S_DONE;
                    end else begin
                        st <= S_LOADGO;
                    end
                end
                S_LOADGO: begin                              // rd_go is high in this state
                    v_addr <= v_head;
                    o_addr <= o_head;
                    ld_tok <= {(NW+1){1'b0}};
                    st     <= S_LOAD;
                end
                S_LOAD: if (rd_done) begin
                    b  <= {(NW+2){1'b0}};
                    g  <= 6'd0;
                    st <= S_GAP;
                end
                S_GAP: begin
                    if (g != G_SNAP) begin
                        g <= g + 6'd1;
                    end else if (handover) begin
                        if (b == nb_p1) begin
                            st <= S_FLUSH;
                        end else begin
                            j  <= {(NW+1){1'b0}};
                            jw <= {NW{1'b0}};
                            jv <= {NW{1'b0}};
                            st <= S_SWEEP;
                        end
                    end
                end
                S_SWEEP: begin
                    if (j == n_m1) begin
                        b  <= b + 1'b1;
                        g  <= 6'd0;
                        st <= S_GAP;
                    end else begin
                        j <= j + 1'b1;
                    end
                end
                S_FLUSH: if (~norm_busy & ~o_push & w_empty & wr_idle) begin
                    if (head == nh_m1) begin
                        st <= S_DONE;
                    end else begin
                        head    <= head + 4'd1;
                        in_head <= in_head + 2*KD + HD;
                        v_head  <= v_head + HD;
                        o_head  <= o_head + HD;
                        st      <= S_LOADGO;
                    end
                end
                S_DONE: begin
                    done <= 1'b1;
                    busy <= 1'b0;
                    st   <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
