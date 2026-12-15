// One S2 word contains 125 bytes. A request at c selects a pair from the
// BRAM output at c+1. CPU reads take the combinational result then. Engines
// use the same selection registered in two levels, at c+3.
module npu_s2_pairs (
  input clk,
  input [999:0] word_i,
  input [5:0] pair_i,
  output [15:0] pair_now_o, pair_data_o,
  output reg [31:0] quad_data_o
);
  wire [1023:0] padded = {24'd0, word_i};
  wire [127:0] parts;
  reg [5:0] pair_r;
  reg [1:0] quarter_r;
  reg half_d1_r, half_d2_r;
  reg [127:0] parts_r;
  genvar q;
  generate for (q = 0; q < 4; q = q + 1) begin : g_quarter
    wire [255:0] quarter = padded[256*q +: 256];
    assign parts[32*q +: 32] = quarter[32*pair_r[3:1] +: 32];
  end endgenerate
  always @(posedge clk) begin
    pair_r <= pair_i;
    parts_r <= parts;
    quarter_r <= pair_r[5:4];
    half_d1_r <= pair_r[0];
    half_d2_r <= half_d1_r;
    quad_data_o <= parts_r[32*quarter_r +: 32];
  end
  wire [31:0] quad_now = parts[32*pair_r[5:4] +: 32];
  assign pair_now_o = pair_r[0] ? quad_now[31:16] : quad_now[15:0];
  assign pair_data_o = half_d2_r ? quad_data_o[31:16] : quad_data_o[15:0];
endmodule

// The QK sequencer uses a two-byte S2 read port. It requests a pair one
// cycle after issuing the BRAM address and consumes the pair at t+4.
module npu_qk_core #(
  parameter MAC_LANES = 125,
  // With the shared drain, snap_i carries the registered pair selected by
  // qaddr_o[5:0] one edge earlier. Standalone uses the full held snapshot.
  parameter SHARED_PAIR = 0,
  parameter DELAY_WORD = 0
) (
  input clk, rst_n, start_i, abort_i,
  input [6:0] lanes_i,
  input [8:0] src_word_i,
  input [10:0] dst_col_i,
  input [31:0] param_addr_i,
  output done_o, req_o,
  output [31:0] addr_o,
  output [8:0] beats_o,
  input req_ready_i, beat_valid_i,
  input [31:0] beat_i,
  output s2_re_o,
  output [8:0] s2_addr_o,
  output [5:0] s2_pair_o,
  input [15:0] s2_pair_data_i,
  output issue_o, last_o,
  output [31:0] weight_o,
  output [8:0] word_o,
  output [32:0] tag_o,
  input snap_valid_i,
  input [32:0] snap_tag_i,
  input [26*(SHARED_PAIR ? 2 : MAC_LANES)-1:0] snap_i,
  output wr_o,
  output [10:0] col_o,
  output [999:0] data_o,
  output [8:0] qaddr_o,
  input [27:0] qsum_i,
  output [1:0] pwe_o,
  output [8:0] paddr_o,
  output [29:0] pdata_o
);
  localparam IDLE = 3'd0, REQUEST = 3'd1, PARAMS = 3'd2, FLUSH = 3'd3,
             STREAM = 3'd4, WAIT_HEAD = 3'd5;
  reg [2:0] state;
  reg [7:0] param_index, burst_left;
  reg signed [7:0] zq, zk;
  reg [1:0] threshold_count;
  reg [31:0] threshold [0:2];
  reg [2:0] head;
  reg [6:0] key;
  reg [5:0] dim;
  wire head_ready;
  wire writing;
  wire [9:0] write_offset;

  // Split even an unaligned-to-page parameter block at a 4 KiB boundary.
  // req/addr/beats stay stable until accepted. The returned stream can gap.
  assign addr_o = param_addr_i + {22'd0, param_index, 2'd0};
  wire [10:0] page_left = 11'd1024 - {1'b0, addr_o[11:2]};
  wire [8:0] block_left = 9'd132 - {1'b0, param_index};
  assign beats_o = page_left < {2'd0, block_left} ? page_left[8:0] : block_left;
  assign req_o = state == REQUEST && !abort_i;
  wire take = state == PARAMS && beat_valid_i;
  assign wr_o = writing && !abort_i;
  assign col_o = dst_col_i + {1'b0, write_offset};
  assign done_o = wr_o && (&write_offset);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) state <= IDLE;
    else if (abort_i) state <= IDLE;
    else case (state)
      IDLE: if (start_i) state <= REQUEST;
      REQUEST: if (req_ready_i) state <= PARAMS;
      PARAMS: if (take && burst_left == 1)
        state <= param_index == 131 ? FLUSH : REQUEST;
      FLUSH: state <= STREAM;
      STREAM: if (dim == 63 && key == 124) state <= WAIT_HEAD;
      WAIT_HEAD: if (done_o) state <= IDLE;
                 else if (head_ready && head != 7) state <= STREAM;
      default: state <= IDLE;
    endcase
  end

  always @(posedge clk) begin
    if (start_i) begin
      param_index <= 0;
      head <= 0;
      dim <= 0;
      key <= 0;
    end
    if (req_o && req_ready_i) burst_left <= beats_o[7:0];
    if (take) begin
      burst_left <= burst_left - 1'b1;
      param_index <= param_index + 1'b1;
      case (param_index)
        0: zq <= beat_i[7:0];
        1: zk <= beat_i[7:0];
        2: threshold_count <= beat_i[1:0];
        3: threshold[0] <= beat_i;
        4: threshold[1] <= beat_i;
        5: threshold[2] <= beat_i;
        default: ;
      endcase
    end
    if (state == STREAM) begin
      dim <= dim + 1'b1;
      if (dim == 63) key <= key == 124 ? 0 : key + 1'b1;
    end
    if (head_ready) head <= head + 1'b1;
  end

  assign s2_re_o = state == STREAM && !abort_i;
  assign s2_addr_o = {head, dim};
  npu_qk_issue issue (
    .clk(clk), .rst_n(rst_n), .abort_i(abort_i), .read_i(s2_re_o),
    .flush_i(state == FLUSH), .head_i(head), .key_i(key), .dim_i(dim),
    .src_word_i(src_word_i), .s2_pair_o(s2_pair_o), .s2_pair_data_i(s2_pair_data_i),
    .zq_i(zq), .zk_i(zk),
    .issue_o(issue_o), .last_o(last_o), .word_o(word_o), .weight_o(weight_o),
    .tag_o(tag_o)
  );
  wire classify = (state == STREAM || state == WAIT_HEAD) &&
                  snap_valid_i && !snap_tag_i[32];
  npu_qk_classify #(.MAC_LANES(MAC_LANES), .SHARED_PAIR(SHARED_PAIR),
                    .DELAY_WORD(DELAY_WORD)) classify_pairs (
    .clk(clk), .rst_n(rst_n), .abort_i(abort_i), .lanes_i(lanes_i),
    .snap_valid_i(classify), .snap_tag_i(snap_tag_i[31:0]), .snap_i(snap_i),
    .zk_i(zk), .count_i(threshold_count),
    .threshold_i({threshold[2], threshold[1], threshold[0]}),
    .table_we_i(take && param_index >= 6),
    .table_addr_i(param_index[6:0] - 7'd6), .table_data_i(beat_i[7:0]),
    .qaddr_o(qaddr_o), .qsum_i(qsum_i), .pwe_o(pwe_o),
    .paddr_o(paddr_o), .pdata_o(pdata_o), .head_ready_o(head_ready),
    .writing_o(writing), .write_offset_o(write_offset), .data_o(data_o)
  );
endmodule

// K broadcast and key zero-point correction for the existing NPU MAC.
// t: issue S2 read. t+1: request the key pair. t+2..t+3: select the pair.
// t+4: place signed K in its Q bank slot and add K to this key's sum.
// t+5: multiply zq * (64*zk - sumK). t+6: issue with the result as tag.
// Tags, weights and F addresses traverse the same pipeline, including flush.
module npu_qk_issue (
  input clk, rst_n, abort_i, read_i, flush_i,
  input [2:0] head_i,
  input [6:0] key_i,
  input [5:0] dim_i,
  input [8:0] src_word_i,
  output [5:0] s2_pair_o,
  input [15:0] s2_pair_data_i,
  input signed [7:0] zq_i, zk_i,
  output issue_o, last_o,
  output [8:0] word_o,
  output [31:0] weight_o,
  output [32:0] tag_o
);
  reg [5:0] valid;
  reg [5:0] flush;
  reg [15:0] index [0:5];  // {head, key, dim}
  integer i;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) valid <= 0;
    else if (abort_i) valid <= 0;
    else valid <= {valid[4:0], read_i || flush_i};
  end
  always @(posedge clk) begin
    flush <= {flush[4:0], flush_i};
    index[0] <= {head_i, key_i, dim_i};
    for (i = 1; i < 6; i = i + 1) index[i] <= index[i-1];
  end

  assign s2_pair_o = index[0][12:7];  // {head, key[6:1], key[0], dim}
  wire signed [7:0] kbyte = index[3][6] ? s2_pair_data_i[15:8]
                                        : s2_pair_data_i[7:0];
  reg signed [14:0] centered_sum;
  reg [31:0] broadcast, broadcast_d;
  reg signed [21:0] key_term;
  wire signed [14:0] scaled_zk = {zk_i[7], zk_i, 6'b0};
  always @(posedge clk) begin
    centered_sum <= (index[3][5:0] == 0 ? scaled_zk : centered_sum) -
                    {{7{kbyte[7]}}, kbyte};
    broadcast <= flush[3] ? 32'd0 :
                 ({24'd0, kbyte} << {index[3][1:0], 3'd0});
    broadcast_d <= broadcast;
  end
  // A single shared LUT multiplier for a key. The two per-lane
  // qsum*zk products in the classifier use the two DSPs.
  (* use_dsp = "no" *) wire signed [21:0] product = zq_i * centered_sum;
  always @(posedge clk) key_term <= product;
  assign issue_o = valid[5] && !abort_i;
  assign last_o = flush[5] || (&index[5][5:0]);
  assign word_o = src_word_i + {2'd0, index[5][15:13], index[5][5:2]};
  assign weight_o = broadcast_d;
  assign tag_o = {flush[5], index[5][15:6], key_term};
endmodule

// Drain a snapshot in ceil(MAC_LANES/2) clocks. Every key arrives 64 clocks
// apart. Per pair: select two dots and multiply Q sums, correct the dots,
// compare thresholds, update two (top, n) entries and save the key levels.
// On key 124 latch each lane's final top and W(n), and commit both psums.
// A 128-word block RAM packs all lanes' two-bit levels into one word per
// key. The last pair commits the packed word. After the last key,
// replay 128 P words while the MAC starts the next head. Its first snapshot
// arrives after P[0] has been consumed, and subsequent writes gain only one
// key per 64 clocks, so the level RAM can safely be reused without a copy.
module npu_qk_classify #(
  parameter MAC_LANES = 125,
  // With the shared drain, snap_i carries the registered pair selected by
  // qaddr_o[5:0] one edge earlier. Standalone uses the full held snapshot.
  parameter SHARED_PAIR = 0,
  parameter DELAY_WORD = 0
) (
  input clk, rst_n, abort_i,
  input [6:0] lanes_i,
  input snap_valid_i,
  input [31:0] snap_tag_i,
  input [26*(SHARED_PAIR ? 2 : MAC_LANES)-1:0] snap_i,
  input signed [7:0] zk_i,
  input [1:0] count_i,
  input [95:0] threshold_i,
  input table_we_i,
  input [6:0] table_addr_i,
  input [7:0] table_data_i,
  output [8:0] qaddr_o,
  input [27:0] qsum_i,
  output [1:0] pwe_o,
  output [8:0] paddr_o,
  output [29:0] pdata_o,
  output head_ready_o, writing_o,
  output [9:0] write_offset_o,
  output [999:0] data_o
);
  reg draining;
  reg [5:0] pair_index;
  reg [31:0] row_tag;
  // The MAC always snapshots every physical lane. A fixed scan keeps the
  // scheduler independent of the query count; only active psums commit.
  localparam integer LAST_PAIR = (MAC_LANES - 1) / 2;
  wire last_pair = pair_index == LAST_PAIR[5:0];
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) draining <= 0;
    else if (abort_i) draining <= 0;
    else if (snap_valid_i) draining <= 1;
    else if (last_pair) draining <= 0;
  end
  always @(posedge clk) begin
    if (snap_valid_i) begin
      row_tag <= snap_tag_i;
      pair_index <= 0;
    end else if (draining) pair_index <= pair_index + 1'b1;
  end

  // Metadata follows the selected dots through the arithmetic pipeline.
  reg [15:0] slot [0:2];  // {head, key, pair}
  reg [2:0] valid_pipe, end_pipe;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) valid_pipe <= 0;
    else if (abort_i) valid_pipe <= 0;
    else valid_pipe <= {valid_pipe[1:0], draining};
  end
  always @(posedge clk) begin
    slot[0] <= {row_tag[31:22], pair_index};
    slot[1] <= slot[0];
    slot[2] <= slot[1];
    end_pipe <= {end_pipe[1:0], last_pair};
  end
  assign qaddr_o = {row_tag[31:29], pair_index};
  wire [5:0] update_pair = slot[2][5:0];
  wire [6:0] update_key = slot[2][12:6];
  wire update = valid_pipe[2] && !abort_i;
  wire final_key = update_key == 124;
  assign head_ready_o = update && final_key && end_pipe[2];
  assign paddr_o = {slot[2][15:13], update_pair};

  reg writing;
  reg [6:0] write_key;
  reg [2:0] write_head;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) writing <= 0;
    else if (abort_i) writing <= 0;
    else if (head_ready_o) writing <= 1;
    else if (&write_key) writing <= 0;
  end
  always @(posedge clk) begin
    if (head_ready_o) begin
      write_head <= slot[2][15:13];
      write_key <= 0;
    end else if (writing) write_key <= write_key + 1'b1;
  end
  assign writing_o = writing;
  assign write_offset_o = {write_head, write_key};

  // Precompute n*W while loading the small DDR table, once per count.
  // Both lane lookups then return the byte and its sum in one LUTRAM read.
  (* use_dsp = "no" *) wire [14:0] table_sum = table_addr_i * table_data_i;
  reg [22:0] weights [0:127];
  always @(posedge clk) begin
    if (table_we_i) weights[table_addr_i] <= {table_sum, table_data_i};
  end
  wire [3:0] levels, tops;
  wire [15:0] codes;
  genvar side, p, lane;
  generate for (side = 0; side < 2; side = side + 1) begin : g_side
    wire signed [25:0] dot;
    if (SHARED_PAIR) begin : g_shared
      assign dot = snap_i[26*side +: 26];
    end else begin : g_local
      wire [25:0] snapshot [0:63];
      for (p = 0; p < 64; p = p + 1) begin : g_pair
        if (2*p + side < MAC_LANES) begin : g_active
          assign snapshot[p] = snap_i[26*(2*p + side) +: 26];
        end else begin : g_pad
          assign snapshot[p] = 0;
        end
      end
      reg signed [25:0] dot_r;
      always @(posedge clk) dot_r <= snapshot[pair_index];
      assign dot = dot_r;
    end
    reg signed [21:0] q_term, key_term;
    reg signed [26:0] full;
    wire signed [31:0] score = {{5{full[26]}}, full};
    reg [1:0] level;
    wire signed [13:0] qsum = qsum_i[14*side +: 14];
    always @(posedge clk) begin
      q_term <= qsum * zk_i;
      key_term <= row_tag[21:0];
      full <= {dot[25], dot} + {{5{key_term[21]}}, key_term} -
              {{5{q_term[21]}}, q_term};
      if (count_i >= 3 && $signed(threshold_i[95:64]) <= score) level <= 3;
      else if (count_i >= 2 && $signed(threshold_i[63:32]) <= score) level <= 2;
      else if (count_i >= 1 && $signed(threshold_i[31:0]) <= score) level <= 1;
      else level <= 0;
    end
    reg [8:0] peaks [0:63];  // {top, number of keys at top}
    wire [8:0] prior = peaks[update_pair];
    wire higher = update_key == 0 || level > prior[8:7];
    wire [1:0] top = higher ? level : prior[8:7];
    wire [6:0] n = higher ? 7'd1 :
                   prior[6:0] + {6'b0, level == prior[8:7]};
    wire [22:0] entry = weights[n];
    always @(posedge clk) begin
      if (update) peaks[update_pair] <= {top, n};
    end
    assign levels[2*side +: 2] = level;
    assign tops[2*side +: 2] = top;
    assign codes[8*side +: 8] = entry[7:0] ^ 8'h80;
    assign pdata_o[15*side +: 15] = entry[22:8];
    assign pwe_o[side] = update && final_key &&
                         {update_pair, side[0]} < lanes_i;
  end

  // Classify one pair per update. On the last pair the low bits of
  // assembled hold the earliest lanes and the high bits hold this pair.
  // Store all 125 levels at the key address with a single BRAM write.
  localparam PAIRS = (MAC_LANES + 1) / 2;
  wire [4*PAIRS-1:0] assembled;
  assign assembled[4*(PAIRS-1) +: 4] = levels;
  for (p = 0; p < PAIRS-1; p = p + 1) begin : g_assemble
    reg [3:0] held;
    always @(posedge clk) begin
      if (update) held <= assembled[4*(p+1) +: 4];
    end
    assign assembled[4*p +: 4] = held;
  end

  // head_ready starts the read of key zero on the same edge that starts
  // replay. Each following edge fetches the next key while the current
  // key drives the F write. Keys 125..127 are gated to the padding code.
  (* ram_style = "block" *) reg [2*MAC_LANES-1:0] levels_by_key [0:127];
  reg [2*MAC_LANES-1:0] replay_levels;
  wire [6:0] next_read_key = head_ready_o ? 7'd0 : write_key + 7'd1;
  always @(posedge clk) begin
    if (update && end_pipe[2])
      levels_by_key[update_key] <= assembled[2*MAC_LANES-1:0];
    replay_levels <= levels_by_key[next_read_key];
  end

  // A head's final codes stay fixed throughout replay. The NPU needs its
  // word one edge after wr_o, so delay the hit flags and reconstruct all
  // bytes there. Standalone exposes the original same-edge data interface.
  reg writing_d;
  always @(posedge clk) writing_d <= writing && !abort_i;

  for (lane = 0; lane < MAC_LANES; lane = lane + 1) begin : g_lane
    localparam SIDE = lane % 2;
    localparam [5:0] PAIR_INDEX = lane[6:1];
    reg [1:0] final_top;
    reg [7:0] final_code;
    always @(posedge clk) begin
      if (update && final_key && update_pair == PAIR_INDEX) begin
        final_top <= tops[2*SIDE +: 2];
        final_code <= codes[8*SIDE +: 8];
      end
    end
    wire hit = write_key < 125 && replay_levels[2*lane +: 2] == final_top;
    if (DELAY_WORD) begin : g_delayed
      reg hit_r;
      always @(posedge clk) hit_r <= writing && !abort_i && hit;
      assign data_o[8*lane +: 8] = hit_r ? final_code : {writing_d, 7'd0};
    end else begin : g_direct
      assign data_o[8*lane +: 8] = hit ? final_code : 8'h80;
    end
  end
  if (MAC_LANES < 125) begin : g_unused
    wire pad_sign = DELAY_WORD ? writing_d : 1'b1;
    assign data_o[999:8*MAC_LANES] = {(125-MAC_LANES){pad_sign, 7'd0}};
  end endgenerate
endmodule
