// y26_norm.v -- Snapshot bank and normaliser of the attention engine: reciprocal of the weight sum, output shift, rounding and saturation to INT8.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
`timescale 1ns/1ps
module y26_norm #(
    parameter Q_PAR = 4,
    parameter HD    = 64,
    parameter EB    = 10,
    parameter AW    = 27,                // accumulator width (EB + 17)
    parameter ZW    = 20,                // width of Z (EB + log2(N_MAX) + 1)
    parameter FREE_W = 6
)(
    input  wire                     clk,
    input  wire                     rst,
    input  wire                     snap_load,
    input  wire [Q_PAR-1:0]         lane_mask,       // lanes that hold a real token
    input  wire [Q_PAR*HD*AW-1:0]   acc_flat,        // lane p, channel c at [(p*HD+c)*AW +: AW]
    input  wire [Q_PAR*ZW-1:0]      z_flat,
    input  wire [4:0]               osh,             // signed, fo - fq
    input  wire [FREE_W-1:0]        o_free,          // free beats in the write FIFO
    output wire                     busy,
    output reg                      o_push,
    output reg  [127:0]             o_data,
    output reg                      o_last
);
    localparam NSNAP = Q_PAR * HD;
    localparam IW    = $clog2(NSNAP);                // index width, NSNAP a power of two >= 16
    localparam LW    = $clog2(Q_PAR);
    localparam CW    = $clog2(HD);
    localparam PW    = AW + 19;                      // product + rounding constant
    localparam [5:0] SH_MAX = EB + 34;
    localparam [FREE_W-1:0] NEED = HD/16 + 2;
    localparam [2:0] N_IDLE = 3'd0, N_LANE = 3'd1, N_BL = 3'd2, N_PREP = 3'd3,
                     N_DIV = 3'd4, N_WAIT = 3'd5, N_RUN = 3'd6, N_DRAIN = 3'd7;
    // deliberate-fault hooks for tb/run_faults.sh (the harness skips `ifdef ..MUT.. blocks)
`ifdef Y26_MUT_NO_RCLAMP
    localparam MUT_NO_RCLAMP = 1;
`else
    localparam MUT_NO_RCLAMP = 0;
`endif
`ifdef Y26_MUT_NO_SAT
    localparam MUT_NO_SAT = 1;
`else
    localparam MUT_NO_SAT = 0;
`endif

    // ---------------- snapshot bank (no reset)
    reg signed [AW-1:0] snap [0:NSNAP-1];
    reg [ZW-1:0]        zs   [0:Q_PAR-1];
    reg [Q_PAR-1:0]     mask_r;
    reg [4:0]           osh_r;
    genvar gi;
    generate
        for (gi = 0; gi < NSNAP; gi = gi + 1) begin : g_snap
            always @(posedge clk) if (snap_load) snap[gi] <= acc_flat[gi*AW +: AW];
        end
        for (gi = 0; gi < Q_PAR; gi = gi + 1) begin : g_z
            always @(posedge clk) if (snap_load) zs[gi] <= z_flat[gi*ZW +: ZW];
        end
    endgenerate

    // ---------------- control
    reg [2:0]      st;
    reg [LW:0]     lane;
    reg [ZW-1:0]   z_cur;
    reg [5:0]      bl_r;
    reg [ZW-1:0]   zn_r;
    reg [ZW:0]     rem_r;
    reg [17:0]     quo_r;
    reg [4:0]      it_r;
    reg [16:0]     r_r;
    reg [5:0]      sh_r;
    reg [PW-1:0]   half_r;
    reg [CW:0]     c_cnt;
    reg [8:0]      vp;                               // valid pipe of the multiply chain

    function [5:0] bitlen;
        input [ZW-1:0] z;
        integer i;
        begin
            bitlen = 6'd0;
            for (i = 0; i < ZW; i = i + 1)
                if (z[i]) bitlen = i + 1;
        end
    endfunction

    wire [5:0]  bl_w   = bitlen(z_cur);
    wire [5:0]  zsh_w  = ZW - bl_r;                          // 0 .. ZW-1 (Z >= 2^EB > 0)
    wire [ZW:0] rem2_w = {rem_r[ZW-1:0], 1'b0};
    wire        ge_w   = (rem2_w >= {1'b0, zn_r});
    wire [ZW:0] sub_w  = rem2_w - {1'b0, zn_r};
    // sh = 16 + bl - osh, osh signed 5 bit: 16 + bl - osh is in 10 .. 52
    wire signed [7:0] bl_s  = {2'b00, bl_r};
    wire signed [7:0] osh_s = {{3{osh_r[4]}}, osh_r};
    wire signed [7:0] shf_w = 8'sd16 + bl_s - osh_s;
    wire [5:0]  shc_w  = (shf_w > $signed({2'b00, SH_MAX})) ? SH_MAX : shf_w[5:0];
    wire [5:0]  shm1_w = sh_r - 6'd1;
    wire [PW-1:0] one_w = {{(PW-1){1'b0}}, 1'b1};
    wire        lane_ok = (lane < Q_PAR);
    wire        lane_v  = mask_r[lane[LW-1:0]];

    assign busy = (st != N_IDLE);

    always @(posedge clk) begin
        if (rst) begin
            st     <= N_IDLE;
            lane   <= {(LW+1){1'b0}};
            c_cnt  <= {(CW+1){1'b0}};
            mask_r <= {Q_PAR{1'b0}};
            osh_r  <= 5'd0;
            it_r   <= 5'd0;
        end else begin
            case (st)
                N_IDLE: if (snap_load) begin
                    mask_r <= lane_mask;
                    osh_r  <= osh;
                    lane   <= {(LW+1){1'b0}};
                    st     <= N_LANE;
                end
                N_LANE: begin
                    if (!lane_ok) st <= N_IDLE;
                    else if (!lane_v) lane <= lane + 1'b1;
                    else begin
                        z_cur <= zs[lane[LW-1:0]];
                        st    <= N_BL;
                    end
                end
                N_BL: begin
                    bl_r <= bl_w;
                    st   <= N_PREP;
                end
                N_PREP: begin
                    zn_r  <= z_cur << zsh_w;
                    rem_r <= {3'b001, {(ZW-2){1'b0}}};       // 2^(ZW-2): the dividend 2^(ZW+16) after its first ZW-1 bits
                    quo_r <= 18'd0;
                    it_r  <= 5'd0;
                    sh_r  <= shc_w;
                    st    <= N_DIV;
                end
                N_DIV: begin
                    rem_r <= ge_w ? sub_w : rem2_w;
                    quo_r <= {quo_r[16:0], ge_w};
                    it_r  <= it_r + 5'd1;
                    if (it_r == 5'd17) st <= N_WAIT;
                end
                N_WAIT: begin
                    r_r    <= (quo_r[17] && !MUT_NO_RCLAMP) ? 17'h1FFFF : quo_r[16:0];
                    half_r <= one_w << shm1_w;
                    c_cnt  <= {(CW+1){1'b0}};
                    if (o_free >= NEED) st <= N_RUN;
                end
                N_RUN: begin
                    c_cnt <= c_cnt + 1'b1;
                    if (c_cnt == HD - 1) st <= N_DRAIN;
                end
                N_DRAIN: begin
                    if (vp == 9'd0 && !o_push) begin
                        lane <= lane + 1'b1;
                        st   <= N_LANE;
                    end
                end
                default: st <= N_IDLE;
            endcase
        end
    end

    // ---------------- multiply chain (valid pipe reset, data not reset)
    //  stage 0: index valid (st == N_RUN)           idx = {lane, c_cnt}
    //  stage 1: m1[k] <= snap[{idx_hi, k}]          16 groups of 16:1 multiplexers
    //  stage 2: a_sel <= m1[idx_lo]
    //  stage 3: a_r, b_r   (DSP input registers)
    //  stage 4: m_r        (multiply)
    //  stage 5: p_r        (+ rounding constant)
    //  stage 6: s1_r       (coarse shift, multiples of 8)
    //  stage 7: s2_r       (fine shift 0..7)
    //  stage 8: byte       (saturate), shifted into the beat register
    wire [IW-1:0] idx_w = {lane[LW-1:0], c_cnt[CW-1:0]};
    reg  [3:0]    lo1_r;
    reg  signed [AW-1:0] m1 [0:15];
    reg  signed [AW-1:0] a_sel;
    reg  signed [AW-1:0] a_r;
    reg  signed [17:0]   b_r;
    (* use_dsp = "yes" *) reg signed [AW+17:0] m_r;
    reg  signed [PW-1:0] p_r;
    reg  signed [PW-1:0] s1_r;
    reg  signed [PW-1:0] s2_r;
    reg  [7:0]    byte_r;
    reg  [3:0]    bcnt;
    reg  [CW:0]   ocnt;
    wire          run_w = (st == N_RUN);

    generate
        for (gi = 0; gi < 16; gi = gi + 1) begin : g_m1
            localparam [3:0] GI = gi;
            wire [IW-1:0] sel_w = {idx_w[IW-1:4], GI};
            always @(posedge clk) m1[gi] <= snap[sel_w];
        end
    endgenerate

    wire signed [PW-1:0] half_s = half_r;
    wire [5:0] sh_hi = {sh_r[5:3], 3'b000};
    wire signed [8:0] lim_hi = 9'sd127;
    wire signed [8:0] lim_lo = -9'sd128;
    wire sat_hi = (s2_r > lim_hi);
    wire sat_lo = (s2_r < lim_lo);

    always @(posedge clk) begin
        lo1_r <= idx_w[3:0];
        a_sel <= m1[lo1_r];
        a_r   <= a_sel;
        b_r   <= {1'b0, r_r};
        m_r   <= a_r * b_r;
        p_r   <= m_r + half_s;
        s1_r  <= p_r >>> sh_hi;
        s2_r  <= s1_r >>> sh_r[2:0];
        byte_r <= (sat_hi && !MUT_NO_SAT) ? 8'h7F : ((sat_lo && !MUT_NO_SAT) ? 8'h80 : s2_r[7:0]);
    end

    always @(posedge clk) begin
        if (rst) begin
            vp     <= 9'd0;
            bcnt   <= 4'd0;
            ocnt   <= {(CW+1){1'b0}};
            o_push <= 1'b0;
            o_last <= 1'b0;
        end else begin
            vp     <= {vp[7:0], run_w};
            o_push <= 1'b0;
            o_last <= 1'b0;
            if (vp[7]) begin                                  // byte_r holds a valid output byte
                o_data <= {byte_r, o_data[127:8]};
                bcnt   <= bcnt + 4'd1;
                if (bcnt == 4'd15) begin
                    o_push <= 1'b1;
                    o_last <= (ocnt == HD - 1);
                end
                ocnt <= (ocnt == HD - 1) ? {(CW+1){1'b0}} : (ocnt + 1'b1);
            end
        end
    end
endmodule
