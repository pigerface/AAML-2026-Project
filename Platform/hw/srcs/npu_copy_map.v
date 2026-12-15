// npu_copy_map: the COPY and MAP engine.
//
// Purpose:
//   kOpCopy (4): F[column Dst + w] = S2[word Src + w], w = 0 .. K - 1. One
//     S2 word a cycle, written to F as a whole word (all 125 lanes) through
//     the NPU's word-write port. Used once per layer to move the FFN's
//     middle columns 0..511 from S2 to F.p0.
//   kOpMap (8): F[column Dst + w][l] = table[S2[word Src + w][l] + 128] for
//     the active lanes l < Lanes. The 256-byte table (64 beats at
//     ParamAddr) is read through the DDR reader into LUT RAM first. Two
//     lanes a cycle (E = 2): ceil(Lanes / 2) cycles a word, through the
//     NPU's shared S2 lane-pair multiplexer and its lane-byte write port.
//     Used for the pooler's TANH.
//   Lanes outside 0 .. Lanes - 1 of a written F word are undefined
//   (no op relies on them): COPY copies them, MAP leaves the word
//   register's old bytes there.
//
// Interface: npu_engines.v shares the common engine ports
// among COPY/MAP, GATHER, LayerNorm, QK (via npu_qk_seam) and npu_pv.
// This engine uses start_i,
// opcode_i, abort_i, done_o, regs_i (Lanes, Src, Dst, K, ParamAddr), the
// DDR reader, the S2 word read, the S2 lane-pair select, the lane-byte and
// the word writes; every other output is 0. Every output is 0 while no op
// of this engine runs (NPU.v ORs the engines' outputs together).
//
// Cycle by cycle (cycle 0 = start_i):
//   COPY  cycles 1 .. K: schedule column w = cycle - 1. At +1 issue its
//         S2 read. At +2 send ww_valid_o and F column Dst + w. At +3 the
//         BRAM drives ww_data_o, and at +4 F commits. Done in cycle K + 4.
//   MAP   load: request 64 beats, pop them into the table, one a cycle.
//         run: one S2 read per word, P = ceil(Lanes / 2) cycles a word;
//         cycle c selects lane pair p of the word read in cycle c - 1 - p
//         (s2_pair_o), its bytes arrive in c + 3, are looked up and
//         registered, and leave as a lane-byte write in c + 4 (the word's
//         last pair with lb_last_o, so the NPU commits the F word in
//         c + 6). done_o 6 cycles after the last select.
//   The model's estimates: COPY K, MAP AR + 64 + K * ceil(Lanes / 2).
//
// Only the FSM and the valid bits use rst_n.
module npu_copy_map #(
  parameter MAC_LANES = 125
) (
  input                       clk,
  input                       rst_n,
  // Control.
  input                       start_i,
  input      [6:0]            opcode_i,
  input                       abort_i,
  output                      done_o,
  input      [32*18-1:0]      regs_i,
  // DDR reads (npu_ddr_reader).
  output                      dr_req_o,
  output     [31:0]           dr_addr_o,
  output     [8:0]            dr_beats_o,
  input                       dr_ack_i,
  input                       dr_valid_i,
  input      [31:0]           dr_data_i,
  output                      dr_pop_o,
  // Store word reads (data two cycles after the address).
  output                      f_re_o,
  output     [8:0]            f_raddr_o,
  input      [32*125-1:0]     f_rdata_i,
  output                      s1_re_o,
  output     [8:0]            s1_raddr_o,
  input      [8*125-1:0]      s1_rdata_i,
  output                      s2_re_o,
  output     [8:0]            s2_raddr_o,
  input      [8*125-1:0]      s2_rdata_i,
  output     [5:0]            s2_pair_o,
  input      [15:0]           s2_pair_data_i,
  // Lane-byte writes.
  output     [1:0]            lb_valid_o,
  output     [5:0]            lb_pair_o,
  output     [15:0]           lb_data_o,
  output                      lb_last_o,
  output                      lb_to_f_o,
  output     [10:0]           lb_f_col_o,
  output                      lb_to_s1_o,
  output                      lb_to_s2_o,
  output     [8:0]            lb_s_word_o,
  output                      lb_s2_lane_o,
  // Word writes (data one cycle after ww_valid_o).
  output                      ww_valid_o,
  output                      ww_to_f_o,
  output     [10:0]           ww_f_col_o,
  output                      ww_to_s1_o,
  output                      ww_to_s2_o,
  output     [8:0]            ww_s_word_o,
  output     [8*125-1:0]      ww_data_o,
  // MAC array.
  output                      mac_valid_o,
  output                      mac_last_o,
  output     [31:0]           mac_w_o,
  output     [32:0]           mac_tag_o,
  input                       snap_valid_i,
  input      [26*MAC_LANES-1:0] snap_i,
  input      [32:0]           snap_tag_i,
  // Lane sums (npu_lane_sum).
  output                      ls_we_o,
  output     [6:0]            ls_lane_o,
  output     [19:0]           ls_addend_o,
  output                      ls_clear_o,
  output     [6:0]            ls_rd_lane_o,
  input      [31:0]           ls_rd_sum_i,
  // Token ids.
  output     [6:0]            id_token_o,
  input      [15:0]           id_i,
  // Attention state (npu_attn_hook).
  output     [127:0]          attn_req_o,
  input      [127:0]          attn_rsp_i
);

  localparam LANES = 125;
  localparam [6:0] OP_COPY = 7'd4;   // kOpCopy
  localparam [6:0] OP_MAP  = 7'd8;   // kOpMap
  localparam MAP_BEATS = 64;         // NPU_MAP_WORDS
  localparam [5:0] LAST_BEAT = 6'd63;

  // The registers (stable during the op).
  wire [6:0]  reg_lanes = regs_i[32*0 +: 7];
  wire [8:0]  src_word  = regs_i[32*2 +: 9];
  wire [10:0] dst_col   = regs_i[32*3 +: 11];
  wire [9:0]  k_words   = regs_i[32*4 +: 10];
  wire [31:0] table_addr = regs_i[32*13 +: 32];
  // Active lanes, 1..125; P = lane pairs per word.
  wire [6:0]  lanes = (reg_lanes == 7'd0) ? 7'd1 :
                      (reg_lanes > LANES) ? LANES[6:0] : reg_lanes;
  wire [6:0]  lanes_m1 = lanes - 7'd1;
  wire [5:0]  last_pair = lanes_m1[6:1];

  // ------------------------------------------------------------ the FSM
  localparam [2:0] S_IDLE  = 3'd0;
  localparam [2:0] S_COPY  = 3'd1;   // COPY: one S2 read a cycle
  localparam [2:0] S_REQ   = 3'd2;   // MAP: ask for the table
  localparam [2:0] S_LOAD  = 3'd3;   // MAP: table beats into LUT RAM
  localparam [2:0] S_MAP   = 3'd4;   // MAP: words, lane pairs
  localparam [2:0] S_TAIL  = 3'd5;   // the last writes leave the pipeline

  reg [2:0] state_r;
  reg [9:0] w_r;         // Word w (COPY, MAP).
  reg [5:0] p_r;         // Lane pair p (MAP).
  reg [5:0] beat_r;      // Table beat (MAP load).
  reg [2:0] tail_r;      // Cycles until done in S_TAIL.

  wire copy_last = w_r == k_words - 10'd1;
  wire map_word_end = p_r == last_pair;
  wire map_last = map_word_end && w_r == k_words - 10'd1;
  wire load_pop = state_r == S_LOAD && dr_valid_i;

  // COPY: read in the cycle; MAP: read word 0 when the table is in, then
  // word w + 1 in the cycle of word w's last pair (its data replaces word
  // w's in the S2 read register just after word w's last select).
  wire copy_read = state_r == S_COPY;
  wire map_first_read = load_pop && beat_r == LAST_BEAT &&
                        k_words != 10'd0;
  wire map_next_read = state_r == S_MAP && map_word_end && !map_last;
  wire map_select = state_r == S_MAP;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_r <= S_IDLE;
    end else if (abort_i) begin
      state_r <= S_IDLE;
    end else begin
      case (state_r)
        S_IDLE: begin
          if (start_i && opcode_i == OP_COPY) begin
            state_r <= (k_words == 10'd0) ? S_TAIL : S_COPY;
          end else if (start_i && opcode_i == OP_MAP) begin
            state_r <= S_REQ;
          end
        end
        S_COPY: if (copy_last) state_r <= S_TAIL;
        S_REQ:  if (dr_ack_i) state_r <= S_LOAD;
        S_LOAD: begin
          if (load_pop && beat_r == LAST_BEAT) begin
            state_r <= (k_words == 10'd0) ? S_TAIL : S_MAP;
          end
        end
        S_MAP:  if (map_last) state_r <= S_TAIL;
        S_TAIL: if (tail_r == 3'd0) state_r <= S_IDLE;
        default: state_r <= S_IDLE;
      endcase
    end
  end

  // done_o in the cycle the last F word is written (S_TAIL, tail_r = 0).
  assign done_o = state_r == S_TAIL && tail_r == 3'd0;

  always @(posedge clk) begin
    if (start_i) begin
      w_r    <= 10'd0;
      p_r    <= 6'd0;
      beat_r <= 6'd0;
      // K = 0: nothing in flight (MAP still loads its table first).
      tail_r <= 3'd0;
    end else begin
      if (load_pop) beat_r <= beat_r + 6'd1;
      if (copy_read) begin
        w_r <= w_r + 10'd1;
        if (copy_last) tail_r <= 3'd3;   // done 4 cycles after the read
      end
      if (map_select) begin
        if (map_word_end) begin
          p_r <= 6'd0;
          w_r <= w_r + 10'd1;
        end else begin
          p_r <= p_r + 6'd1;
        end
        if (map_last) tail_r <= 3'd5;    // done 6 cycles after the select
      end
      if (state_r == S_TAIL && tail_r != 3'd0) tail_r <= tail_r - 3'd1;
    end
  end

  // ----------------------------------------------------- DDR and S2 reads
  assign dr_req_o   = state_r == S_REQ;
  assign dr_addr_o  = (state_r == S_REQ) ? table_addr : 32'd0;
  assign dr_beats_o = (state_r == S_REQ) ? MAP_BEATS[8:0] : 9'd0;
  assign dr_pop_o   = load_pop;

  // COPY delays its BRAM address by one edge so that S2's own registered
  // output arrives at c1, when NPU loads its assembly register. The column
  // and commit schedule stays at c0 and c2, even for consecutive columns.
  reg [2:0] copy_d_r;
  reg [8:0] copy_addr_r;
  reg [10:0] copy_col_d_r [0:1];
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) copy_d_r <= 0;
    else if (abort_i) copy_d_r <= 0;
    else copy_d_r <= {copy_d_r[1:0], copy_read};
  end
  always @(posedge clk) begin
    copy_addr_r <= src_word + w_r[8:0];
    copy_col_d_r[0] <= dst_col + {1'b0, w_r};
    copy_col_d_r[1] <= copy_col_d_r[0];
  end

  wire [9:0] map_read_word = map_first_read ? 10'd0 : w_r + 10'd1;
  assign s2_re_o    = copy_d_r[0] || map_first_read || map_next_read;
  assign s2_raddr_o = copy_d_r[0] ? copy_addr_r
                    : s2_re_o ? src_word + map_read_word[8:0] : 9'd0;
  assign s2_pair_o  = map_select ? p_r : 6'd0;
  assign ww_valid_o = copy_d_r[1];
  assign ww_to_f_o  = copy_d_r[1];
  assign ww_f_col_o = copy_d_r[1] ? copy_col_d_r[1] : 11'd0;
  assign ww_to_s1_o = 1'b0;
  assign ww_to_s2_o = 1'b0;
  assign ww_s_word_o = 9'd0;
  assign ww_data_o  = copy_d_r[2] ? s2_rdata_i : {8*LANES{1'b0}};

  // ---------------------------------------------------- MAP: the table
  // 64 words of 4 entries in LUT RAM; entry e is byte e % 4 of word e / 4.
  reg [31:0] table_mem [0:MAP_BEATS-1];
  always @(posedge clk) begin
    if (load_pop) table_mem[beat_r] <= dr_data_i;
  end

  // Entry for code x: table[x + 128], i.e. index x with its sign bit
  // flipped.
  function [7:0] lookup;
    input [7:0]  code;
    input [31:0] word;
    begin
      lookup = word[8*code[1:0] +: 8];
    end
  endfunction

  // ------------------------------------------- MAP: the lane-byte writes
  // The select of cycle c travels 3 cycles with the pair data; c+3: look
  // up and register; c+4: the write.
  localparam SEL_DELAY = 3;
  reg [SEL_DELAY-1:0] sel_valid_d_r;
  reg [5:0]  sel_pair_d_r [0:SEL_DELAY-1];
  reg [10:0] sel_col_d_r  [0:SEL_DELAY-1];
  reg [SEL_DELAY-1:0] sel_last_d_r;
  integer i;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      sel_valid_d_r <= {SEL_DELAY{1'b0}};
    end else if (abort_i) begin
      sel_valid_d_r <= {SEL_DELAY{1'b0}};
    end else begin
      sel_valid_d_r <= {sel_valid_d_r[SEL_DELAY-2:0], map_select};
    end
  end

  always @(posedge clk) begin
    sel_pair_d_r[0] <= p_r;
    sel_col_d_r[0]  <= dst_col + {1'b0, w_r};
    sel_last_d_r    <= {sel_last_d_r[SEL_DELAY-2:0], map_word_end};
    for (i = 1; i < SEL_DELAY; i = i + 1) begin
      sel_pair_d_r[i] <= sel_pair_d_r[i-1];
      sel_col_d_r[i]  <= sel_col_d_r[i-1];
    end
  end

  wire [7:0] code_lo = s2_pair_data_i[7:0] ^ 8'h80;
  wire [7:0] code_hi = s2_pair_data_i[15:8] ^ 8'h80;
  wire [7:0] map_lo = lookup(code_lo, table_mem[code_lo[7:2]]);
  wire [7:0] map_hi = lookup(code_hi, table_mem[code_hi[7:2]]);
  wire       out_now = sel_valid_d_r[SEL_DELAY-1];
  wire [5:0] out_pair = sel_pair_d_r[SEL_DELAY-1];
  // Lane 2p + 1 is written only when it is active.
  wire       hi_active = {out_pair, 1'b1} < lanes;

  reg [1:0]  lb_valid_r;
  reg [5:0]  lb_pair_r;
  reg [15:0] lb_data_r;
  reg        lb_last_r;
  reg [10:0] lb_col_r;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      lb_valid_r <= 2'b00;
    end else if (abort_i) begin
      lb_valid_r <= 2'b00;
    end else begin
      lb_valid_r <= out_now ? {hi_active, 1'b1} : 2'b00;
    end
  end

  // Data and destination are 0 when no write leaves (synchronous reset).
  always @(posedge clk) begin
    if (out_now) begin
      lb_pair_r <= out_pair;
      lb_data_r <= {map_hi, map_lo};
      lb_last_r <= sel_last_d_r[SEL_DELAY-1];
      lb_col_r  <= sel_col_d_r[SEL_DELAY-1];
    end else begin
      lb_pair_r <= 6'd0;
      lb_data_r <= 16'd0;
      lb_last_r <= 1'b0;
      lb_col_r  <= 11'd0;
    end
  end

  assign lb_valid_o   = lb_valid_r;
  assign lb_pair_o    = lb_pair_r;
  assign lb_data_o    = lb_data_r;
  assign lb_last_o    = lb_last_r;
  assign lb_to_f_o    = |lb_valid_r;
  assign lb_f_col_o   = lb_col_r;
  assign lb_to_s1_o   = 1'b0;
  assign lb_to_s2_o   = 1'b0;
  assign lb_s_word_o  = 9'd0;
  assign lb_s2_lane_o = 1'b0;

  // ------------------------------------------------- unused engine ports
  assign f_re_o       = 1'b0;
  assign f_raddr_o    = 9'd0;
  assign s1_re_o      = 1'b0;
  assign s1_raddr_o   = 9'd0;
  assign mac_valid_o  = 1'b0;
  assign mac_last_o   = 1'b0;
  assign mac_w_o      = 32'd0;
  assign mac_tag_o    = 33'd0;
  assign ls_we_o      = 1'b0;
  assign ls_lane_o    = 7'd0;
  assign ls_addend_o  = 20'd0;
  assign ls_clear_o   = 1'b0;
  assign ls_rd_lane_o = 7'd0;
  assign id_token_o   = 7'd0;
  assign attn_req_o   = 128'd0;

endmodule
