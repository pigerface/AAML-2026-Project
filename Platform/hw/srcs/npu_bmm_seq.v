// npu_bmm_seq: the beat source of kOpBmm, the legacy BATCH_MATMUL opcode.
//
// Purpose: kOpBmm reuses the FC datapath (npu_mac_array_v2, npu_fc_drain, the
// row writes of NPU.v) and only replaces where the beats come from. An FC
// streams its weights from DDR (npu_fc_reader); a BMM has both operands in
// the stores, put there by the CPU: X in F (lane = row of X, the query) and
// W in S2 (lane = row of W). This module walks W and turns it into the same
// beat stream the FC consumer produces:
//
//   flush beat (w = 0, row end), then for every row i of W:
//     data beats k = 0..K-1:   read F word src + k/4; the broadcast is
//                              W[i][k] (S2 word w_base + k, lane i) in
//                              slot k % 4, 0 in the other slots;
//     offset beats:            P passes of ceil(K/4) beats t: read F word
//                              src + t; every slot s with 4t + s < K gets
//                              v. v = -zw, P = 1; for zw = -128, v = 64 and
//                              P = 2 (128 does not fit the int8 broadcast).
//   The last offset beat ends the row; its bias is
//     io * (sum of every byte broadcast in the row) = io * (sum W - K zw).
//   With the MAC's sum over the beats that gives the drain
//     sum_k X[j][k] W[i][k] - zw sum_k X[j][k] + io sum_k (W[i][k] - zw)
//       = sum_k (W[i][k] - zw) (X[j][k] + io),
//   TFLM's BATCH_MATMUL sum, exactly.
//
// Why only one W byte per beat: F feeds X every cycle, so W cannot come
// from F too, and S2 gives one byte per lane per cycle. Every row is
// held up by the drain anyway (it reads one lane per cycle, so row ends are
// at least `lanes` cycles apart: Q.K^T needs 80 beats a row and waits 125).
//
// Interface (cycle t = the beat leaves the generator):
//   start_i      one cycle: latch nothing (the inputs are NPU registers,
//                stable for the whole op) and start with the flush beat.
//   abort_i      stop generating (the NPU timeout).
//   lanes_i      active lanes; a row end waits until the previous one is at
//                least lanes_i cycles old (the drain's spacing rule).
//   k_i 1..512, rows_i 1..125, src_word_i (Src / 4), w_base_i, zw_i, in_off_i
//                (io, signed 16 bits): the op's registers.
//   s2_re_o, s2_raddr_o, s2_rdata_i: S2's read port (data 2 cycles later).
//   issue_*      the beat at t + ISSUE_DELAY, in the FC consumer's form:
//                valid, last (row end), flush, the 4 broadcast bytes, the F
//                word to read and the row's bias (valid with `last`).
// Only the generator state and the valid pipeline use rst_n.
module npu_bmm_seq #(
  parameter LANES = 125
) (
  input                  clk,
  input                  rst_n,
  input                  start_i,
  input                  abort_i,
  input      [6:0]       lanes_i,
  input      [9:0]       k_i,
  input      [11:0]      rows_i,
  input      [8:0]       src_word_i,
  input      [8:0]       w_base_i,
  input      [7:0]       zw_i,
  input      [15:0]      in_off_i,
  output                 s2_re_o,
  output     [8:0]       s2_raddr_o,
  input      [8*LANES-1:0] s2_rdata_i,
  output                 issue_valid_o,
  output                 issue_last_o,
  output                 issue_flush_o,
  output     [31:0]      issue_w_o,
  output     [8:0]       issue_word_o,
  output     [31:0]      issue_bias_o
);

  // Pipeline after the generator (cycle t):
  //   t+2  S2 word in s2_rdata_i
  //   t+3  the byte of lane `row` in each group of 8 lanes (registered)
  //   t+4  the byte of lane `row` (registered)
  //   t+5  the 4 broadcast bytes and their sum (registered)
  //   t+6  the row's running byte sum (registered)
  //   t+7  io * row sum (registered): the beat issues now
  localparam ISSUE_DELAY = 7;
  localparam GROUP = 8;
  localparam GROUPS = (LANES + GROUP - 1) / GROUP;

  // ------------------------------------------------------- the generator
  localparam [1:0] G_IDLE   = 2'd0;
  localparam [1:0] G_FLUSH  = 2'd1;
  localparam [1:0] G_DATA   = 2'd2;
  localparam [1:0] G_OFFSET = 2'd3;

  reg [1:0]  g_state_r;
  reg [11:0] row_r;        // Row i of W.
  reg [9:0]  k_r;          // Data beat k.
  reg [7:0]  t_r;          // Offset beat t.
  reg        pass_r;       // Second offset pass (zw = -128 only).
  reg [6:0]  since_end_r;  // Cycles since the last row end, saturating.

  wire       two_passes = zw_i == 8'h80;
  wire [7:0] offset_value = two_passes ? 8'd64 : 8'd0 - zw_i;
  wire [7:0] t_last = k_i[9:2] + {7'd0, |k_i[1:0]} - 8'd1;
  wire       off_last_beat = t_r == t_last && pass_r == two_passes;
  wire       end_allowed = since_end_r >= lanes_i;

  wire emit_flush  = g_state_r == G_FLUSH;
  wire emit_data   = g_state_r == G_DATA;
  wire emit_offset = g_state_r == G_OFFSET && (!off_last_beat || end_allowed);
  wire emit        = emit_flush || emit_data || emit_offset;
  wire emit_last   = emit_flush || (emit_offset && off_last_beat);
  wire emit_first  = emit_flush || (emit_data && k_r == 10'd0);

  // Slots of offset beat t that hold a column below K.
  wire [9:0] left = k_i - {t_r, 2'b00};
  wire [3:0] offset_mask = (left >= 10'd4) ? 4'b1111 :
                           (left == 10'd3) ? 4'b0111 :
                           (left == 10'd2) ? 4'b0011 : 4'b0001;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      g_state_r <= G_IDLE;
    end else if (abort_i) begin
      g_state_r <= G_IDLE;
    end else if (start_i) begin
      g_state_r <= G_FLUSH;
    end else begin
      case (g_state_r)
        G_FLUSH: g_state_r <= G_DATA;
        G_DATA:  if (k_r == k_i - 10'd1) g_state_r <= G_OFFSET;
        G_OFFSET: begin
          if (emit_offset && off_last_beat) begin
            g_state_r <= (row_r == rows_i - 12'd1) ? G_IDLE : G_DATA;
          end
        end
        default: ;
      endcase
    end
  end

  always @(posedge clk) begin
    if (start_i) begin
      row_r       <= 12'd0;
      k_r         <= 10'd0;
      since_end_r <= 7'd0;
    end else begin
      if (emit && emit_last) begin
        since_end_r <= 7'd1;
      end else if (since_end_r != 7'h7F) begin
        since_end_r <= since_end_r + 7'd1;
      end
      if (emit_data) begin
        k_r <= k_r + 10'd1;
        t_r <= 8'd0;
        pass_r <= 1'b0;
      end
      if (emit_offset) begin
        k_r <= 10'd0;
        if (off_last_beat) begin
          row_r <= row_r + 12'd1;
        end else if (t_r == t_last) begin
          t_r <= 8'd0;
          pass_r <= 1'b1;
        end else begin
          t_r <= t_r + 8'd1;
        end
      end
    end
  end

  assign s2_re_o    = emit_data;
  assign s2_raddr_o = w_base_i + k_r[8:0];

  // ------------------------------------------- the beat's description
  // What the generator decided at t, carried to the stage that needs it.
  // Index d of a pipe is the value at t + 1 + d.
  reg [ISSUE_DELAY-1:0] valid_pipe;
  reg [ISSUE_DELAY-1:0] last_pipe;
  reg [ISSUE_DELAY-1:0] flush_pipe;
  reg [ISSUE_DELAY-1:0] first_pipe;
  reg [ISSUE_DELAY-1:0] data_pipe;    // A data beat (else offset or flush).
  reg [8:0]  word_pipe [0:ISSUE_DELAY-1];
  reg [1:0]  slot_pipe [0:3];         // Used at t+4.
  reg [3:0]  mask_pipe [0:3];
  reg [6:0]  row_pipe  [0:2];         // Lane select: level 1 at t+2,
                                      // level 2 at t+3.
  integer i;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_pipe <= {ISSUE_DELAY{1'b0}};
    end else if (start_i) begin
      valid_pipe <= {ISSUE_DELAY{1'b0}};  // Nothing left of an aborted op.
    end else begin
      valid_pipe <= {valid_pipe[ISSUE_DELAY-2:0], emit};
    end
  end

  always @(posedge clk) begin
    last_pipe  <= {last_pipe[ISSUE_DELAY-2:0], emit_last};
    flush_pipe <= {flush_pipe[ISSUE_DELAY-2:0], emit_flush};
    first_pipe <= {first_pipe[ISSUE_DELAY-2:0], emit_first};
    data_pipe  <= {data_pipe[ISSUE_DELAY-2:0], emit_data};
    word_pipe[0] <= src_word_i + (emit_data ? {1'b0, k_r[9:2]} : {1'b0, t_r});
    slot_pipe[0] <= k_r[1:0];
    mask_pipe[0] <= emit_offset ? offset_mask : 4'b0000;
    row_pipe[0]  <= row_r[6:0];
    for (i = 1; i < ISSUE_DELAY; i = i + 1) word_pipe[i] <= word_pipe[i-1];
    for (i = 1; i < 4; i = i + 1) begin
      slot_pipe[i] <= slot_pipe[i-1];
      mask_pipe[i] <= mask_pipe[i-1];
    end
    for (i = 1; i < 3; i = i + 1) row_pipe[i] <= row_pipe[i-1];
  end

  // --------------------------------------------------- the lane select
  // The 125:1 byte multiplexer in two registered levels, like the drain's
  // snapshot mux (the S2 word is 1,000 bits from 16 BRAMs spread over the
  // array): level 1 picks lane row % 8 in every group of 8 lanes, each
  // group with its own copy of the select; level 2 picks the group.
  wire [8*GROUP*GROUPS-1:0] s2_pad;
  wire [8*16-1:0]           group_pad;
  wire [8*GROUPS-1:0]       group_byte;

  genvar g;
  generate
    if (GROUP * GROUPS > LANES) begin : g_s2_pad
      assign s2_pad = {{(8*(GROUP*GROUPS-LANES)){1'b0}}, s2_rdata_i};
    end else begin : g_s2_full
      assign s2_pad = s2_rdata_i;
    end
    if (GROUPS < 16) begin : g_group_pad
      assign group_pad = {{(8*(16-GROUPS)){1'b0}}, group_byte};
    end else begin : g_group_full
      assign group_pad = group_byte;
    end

    for (g = 0; g < GROUPS; g = g + 1) begin : g_group
      wire [8*GROUP-1:0] lanes_of_group = s2_pad[8*GROUP*g +: 8*GROUP];
      (* dont_touch = "true" *) reg [2:0] sel_r;   // Row % 8 at t+2.
      reg [7:0] byte_r;
      always @(posedge clk) begin
        sel_r  <= row_pipe[0][2:0];
        byte_r <= lanes_of_group[8*sel_r +: 8];
      end
      assign group_byte[8*g +: 8] = byte_r;
    end
  endgenerate

  reg [7:0] w_byte_r;   // W[row][k] at t+4.
  always @(posedge clk) begin
    w_byte_r <= group_pad[8*row_pipe[2][6:3] +: 8];
  end

  // ------------------------------------------- broadcast and the bias
  // t+4: the 4 broadcast bytes. A data beat puts W in its slot; an offset
  // beat puts v in the slots its mask allows; a flush beat is all 0.
  reg [31:0] w_next;
  reg signed [9:0] beat_sum_next;
  integer s;
  always @(*) begin
    for (s = 0; s < 4; s = s + 1) begin
      if (data_pipe[3]) begin
        w_next[8*s +: 8] = (slot_pipe[3] == s[1:0]) ? w_byte_r : 8'd0;
      end else begin
        w_next[8*s +: 8] = mask_pipe[3][s] ? offset_value : 8'd0;
      end
    end
    beat_sum_next = {{2{w_next[7]}}, w_next[7:0]} +
                    {{2{w_next[15]}}, w_next[15:8]} +
                    {{2{w_next[23]}}, w_next[23:16]} +
                    {{2{w_next[31]}}, w_next[31:24]};
  end

  reg [31:0]        w_r [0:2];      // The broadcast at t+5, t+6, t+7.
  reg signed [9:0]  beat_sum_r;     // t+5.
  // |row sum| <= 2 * 512 * 128 = 2^17 (data bytes plus offset bytes).
  reg signed [19:0] row_sum_r;      // t+6: this row's bytes so far.
  reg signed [15:0] in_off_r;
  reg signed [35:0] bias_r;         // t+7.

  always @(posedge clk) begin
    w_r[0]     <= w_next;
    w_r[1]     <= w_r[0];
    w_r[2]     <= w_r[1];
    beat_sum_r <= beat_sum_next;
    if (valid_pipe[4]) begin
      row_sum_r <= (first_pipe[4] ? 20'sd0 : row_sum_r) +
                   {{10{beat_sum_r[9]}}, beat_sum_r};
    end
    in_off_r <= in_off_i;
    bias_r   <= in_off_r * row_sum_r;
  end

  assign issue_valid_o = valid_pipe[ISSUE_DELAY-1];
  assign issue_last_o  = last_pipe[ISSUE_DELAY-1];
  assign issue_flush_o = flush_pipe[ISSUE_DELAY-1];
  assign issue_w_o     = w_r[2];
  assign issue_word_o  = word_pipe[ISSUE_DELAY-1];
  assign issue_bias_o  = bias_r[31:0];

endmodule
