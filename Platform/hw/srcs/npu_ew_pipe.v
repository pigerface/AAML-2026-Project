// LayerNorm arithmetic of kOpLayerNorm. E=1 or 2 token lanes share a column.
// Address cfg_addr_i in 32-bit WORDS of the 2,394-word block (npu_isa.h).
// Assert cfg_we_i once per word, in order (npu_layernorm
// registers each accepted DDR beat first); gaps are fine. A word is written
// at the edge that samples cfg_we_i. Drain before reloading. Words below
// VAR (mean staircase, SQDIFF block) must be written before mean requests
// and pass 2. Words VAR..END_BLOCK may load under them:
// they write only the variance bank of the staircase (the mean reads bank 0;
// count is used only by writes), the RSQRT bytes (read but unused for a
// mean), and the pass-3 memories (gamma, beta, MUL parameters, SUB/ADD
// tables at u_shift/u_out), whose outputs value_o ignores in square mode.
// Variance requests and pass 3 need all.
//
// Element stream: valid_i accepts E packed signed bytes per clock, lane 0 in
// bits [7:0]. For an odd lane count the caller masks the unused output lane.
// Drain the current pass before accepting elements of the other pass.
// square_i, column_i and operand bytes are ignored on bubbles. Edge 1 is the
// rising edge that accepts an element:
//   pass 2 (square_i=1): 1 table reads; 2 difference; 3 square;
//                         4..10 MBQM; 11 zp/clamp -> value_o (sq).
//   pass 3 (square_i=0): 1 gamma read; 2 center; 3 product; 4..11 gain;
//                         12..21 scaled x and mean in parallel;
//                         22..31 beta minus scaled mean; 32..41 final ADD.
// x_i and mean_i are required in both passes; pass 3 also takes r_i and
// column_i (0..511). Delay destination tags/lane masks by 11 or 41 stages.
//
// Independent token stream: token_valid_i accepts one signed sum per clock;
// variance_i selects mean (0) or variance (1) per request. After edge 10,
// token_valid_o qualifies stair_o and rsqrt_o = table[stair_o + 128].
// Use stair_o for mean, rsqrt_o for the inverse standard deviation.
// No ready/stalls on either stream. rst_n synchronously flushes validity.
// Data, tables and parameters have no reset.
module npu_ew_pipe #(parameter E = 2) (
    input clk, input rst_n,
    input cfg_we_i, input [11:0] cfg_addr_i, input [31:0] cfg_data_i,
    input valid_i, input square_i, input [8:0] column_i,
    input [8*E-1:0] x_i, input [8*E-1:0] mean_i, input [8*E-1:0] r_i,
    output valid_o, output [8*E-1:0] value_o,
    input token_valid_i, input variance_i, input signed [31:0] sum_i,
    output token_valid_o, output [7:0] stair_o, output [7:0] rsqrt_o
);
  // Block-relative word offsets, in the order sent by Prepare.
  // npu_layernorm.v's PASS2_WORDS repeats VAR: keep the two equal.
  localparam SQ = 12'd257, VAR = 12'd772, RSQRT = 12'd1029;
  localparam GAIN = 12'd1093, SX = 12'd1098, SM = 12'd1103;
  localparam SUB = 12'd1108, ADD = 12'd1623;
  localparam GAMMA = 12'd2138, BETA = 12'd2266, END_BLOCK = 12'd2394;

  wire load_var = cfg_addr_i >= VAR && cfg_addr_i < RSQRT;
  wire [8:0] stair_addr = load_var ? cfg_addr_i[8:0] - VAR[8:0]
                                   : cfg_addr_i[8:0];
  wire [7:0] code;
  npu_ew_stair u_stair (
      .clk(clk), .we_i(cfg_we_i && (cfg_addr_i < SQ || load_var)),
      .bank_i(load_var), .addr_i(stair_addr), .data_i(cfg_data_i),
      .sum_i(sum_i), .variance_i(variance_i), .code_o(code));
  // Stage 10 aligns the staircase byte with its RSQRT lookup.
  npu_ew_delay #(.WIDTH(8), .STAGES(1)) u_code (
      .clk(clk), .data_i(code), .data_o(stair_o));
  npu_ew_bytes #(.WORD_BITS(6)) u_rsqrt (
      .clk(clk), .we_i(cfg_we_i && cfg_addr_i >= RSQRT && cfg_addr_i < GAIN),
      .addr_i(cfg_addr_i[5:0] - RSQRT[5:0]), .word_i(cfg_data_i),
      .index_i(code ^ 8'h80), .byte_o(rsqrt_o));
  npu_ew_valid #(.STAGES(10)) u_token_valid (
      .clk(clk), .rst_n(rst_n), .valid_i(token_valid_i), .valid_o(token_valid_o));

  wire [7:0] gamma, beta;
  npu_ew_bytes u_gamma (
      .clk(clk), .we_i(cfg_we_i && cfg_addr_i >= GAMMA && cfg_addr_i < BETA),
      .addr_i(cfg_addr_i[6:0] - GAMMA[6:0]), .word_i(cfg_data_i),
      .index_i(column_i), .byte_o(gamma));
  wire [8:0] column20;
  npu_ew_delay #(.WIDTH(9), .STAGES(20)) u_column (
      .clk(clk), .data_i(column_i), .data_o(column20));
  npu_ew_bytes u_beta (
      .clk(clk), .we_i(cfg_we_i && cfg_addr_i >= BETA && cfg_addr_i < END_BLOCK),
      .addr_i(cfg_addr_i[6:0] - BETA[6:0]), .word_i(cfg_data_i),
      .index_i(column20), .byte_o(beta));

  // Each SQDIFF table has two read ports during compute. Both operands
  // and their difference fit signed 15 bits.
  wire [9:0] sq_addr = cfg_addr_i[9:0] - SQ[9:0];
  wire load_sq = cfg_we_i && cfg_addr_i >= SQ && cfg_addr_i < VAR;
  wire [15*E-1:0] sq_a, sq_b;
  npu_ew_sq_table #(.E(E)) u_sq_a (
      .clk(clk), .we_i(load_sq && sq_addr[9:8] == 0),
      .addr_i(sq_addr[7:0]), .data_i(cfg_data_i[14:0]),
      .indices_i(x_i ^ {E{8'h80}}), .values_o(sq_a));
  npu_ew_sq_table #(.E(E)) u_sq_b (
      .clk(clk), .we_i(load_sq && sq_addr[9:8] == 1),
      .addr_i(sq_addr[7:0]), .data_i(cfg_data_i[14:0]),
      .indices_i(mean_i ^ {E{8'h80}}), .values_o(sq_b));

  wire [30:0] sq_mult;
  wire [4:0] sq_rshift;
  wire [7:0] sq_zp;
  npu_ew_quant_params u_sq_params (
      .clk(clk), .we_i(load_sq && sq_addr[9]), .addr_i(sq_addr[1:0]),
      .data_i(cfg_data_i), .mult_o(sq_mult), .rshift_o(sq_rshift), .zp_o(sq_zp));

  // Each MUL block supplies two offsets and the three requant parameters.
  wire [8:0] off_a [0:2], off_b [0:2];
  wire [30:0] mult [0:2];
  wire [4:0] rshift [0:2];
  wire [7:0] zp [0:2];
  genvar m;
  generate
    for (m = 0; m < 3; m = m + 1) begin : g_params
      localparam [11:0] BASE = (m == 0) ? GAIN : (m == 1) ? SX : SM;
      wire [2:0] offset = cfg_addr_i[2:0] - BASE[2:0];
      wire we = cfg_we_i && cfg_addr_i >= BASE && cfg_addr_i < BASE + 12'd5;
      reg [8:0] a, b;
      always @(posedge clk) begin
        if (we && offset == 0) a <= cfg_data_i[8:0];
        if (we && offset == 1) b <= cfg_data_i[8:0];
      end
      assign off_a[m] = a;
      assign off_b[m] = b;
      npu_ew_quant_params u_params (
          .clk(clk), .we_i(we && offset >= 2), .addr_i(offset[1:0] - 2'd2),
          .data_i(cfg_data_i), .mult_o(mult[m]), .rshift_o(rshift[m]),
          .zp_o(zp[m]));
    end
  endgenerate

  wire [8*E-1:0] r1, x11, mean11;
  npu_ew_delay #(.WIDTH(8*E), .STAGES(1)) u_r (
      .clk(clk), .data_i(r_i), .data_o(r1));
  npu_ew_delay #(.WIDTH(8*E), .STAGES(11)) u_x (
      .clk(clk), .data_i(x_i), .data_o(x11));
  npu_ew_delay #(.WIDTH(8*E), .STAGES(11)) u_mean (
      .clk(clk), .data_i(mean_i), .data_o(mean11));

  // The two passes share one multiplier and MBQM. Hold the active pass
  // through bubbles; the next pass starts only after this one drains.
  reg square_mode;
  always @(posedge clk) begin
    if (valid_i) square_mode <= square_i;
  end

  wire [8*E-1:0] first, scaled_x, scaled_mean;
  genvar l;
  generate
    for (l = 0; l < E; l = l + 1) begin : g_lane
      // Passes are disjoint: the same DSP squares d or multiplies the
      // centered r and gamma, and the same MBQM produces sq or gain.
      wire signed [14:0] diff = sq_a[15*l +: 15] - sq_b[15*l +: 15];
      wire signed [8:0] centered_r = $signed(r1[8*l +: 8]) + $signed(off_a[0]);
      wire signed [8:0] centered_gamma = $signed(gamma) + $signed(off_b[0]);
      reg signed [14:0] lhs, rhs;
      (* use_dsp = "yes" *) reg signed [28:0] product;
      always @(posedge clk) begin
        lhs <= square_mode ? diff : {{6{centered_r[8]}}, centered_r};
        rhs <= square_mode ? diff : {{6{centered_gamma[8]}}, centered_gamma};
        product <= lhs * rhs;
      end
      npu_ew_requant u_first (
          .clk(clk), .raw_i(product), .mult_i(square_mode ? sq_mult : mult[0]),
          .rshift_i(square_mode ? sq_rshift : rshift[0]),
          .zp_i(square_mode ? sq_zp : zp[0]), .byte_o(first[8*l +: 8]));

      npu_ew_mul u_scaled_x (
          .clk(clk), .a_i(x11[8*l +: 8]), .b_i(first[8*l +: 8]),
          .off_a_i(off_a[1]), .off_b_i(off_b[1]), .mult_i(mult[1]),
          .rshift_i(rshift[1]), .zp_i(zp[1]), .byte_o(scaled_x[8*l +: 8]));
      npu_ew_mul u_scaled_mean (
          .clk(clk), .a_i(mean11[8*l +: 8]), .b_i(first[8*l +: 8]),
          .off_a_i(off_a[2]), .off_b_i(off_b[2]), .mult_i(mult[2]),
          .rshift_i(rshift[2]), .zp_i(zp[2]), .byte_o(scaled_mean[8*l +: 8]));
    end
  endgenerate

  wire [8*E-1:0] sh, sx31, normalized;
  npu_ew_add #(.E(E), .SUBTRACT(1)) u_shift (
      .clk(clk), .cfg_we_i(cfg_we_i && cfg_addr_i >= SUB && cfg_addr_i < ADD),
      .addr_i(cfg_addr_i[9:0] - SUB[9:0]), .data_i(cfg_data_i),
      .a_i({E{beta}}), .b_i(scaled_mean), .y_o(sh));
  npu_ew_delay #(.WIDTH(8*E), .STAGES(10)) u_align_x (
      .clk(clk), .data_i(scaled_x), .data_o(sx31));
  npu_ew_add #(.E(E)) u_out (
      .clk(clk), .cfg_we_i(cfg_we_i && cfg_addr_i >= ADD && cfg_addr_i < GAMMA),
      .addr_i(cfg_addr_i[9:0] - ADD[9:0]), .data_i(cfg_data_i),
      .a_i(sx31), .b_i(sh), .y_o(normalized));

  wire square_valid, normal_valid;
  npu_ew_valid #(.STAGES(11)) u_first_valid (
      .clk(clk), .rst_n(rst_n), .valid_i(valid_i && square_i), .valid_o(square_valid));
  npu_ew_valid #(.STAGES(41)) u_normal_valid (
      .clk(clk), .rst_n(rst_n), .valid_i(valid_i && !square_i),
      .valid_o(normal_valid));
  assign valid_o = square_valid || normal_valid;
  assign value_o = square_valid ? first : normalized;
endmodule

// Align data with another fixed-latency branch. Validity travels separately,
// so registers may infer SRLs and no reset is needed.
module npu_ew_delay #(parameter WIDTH = 8, parameter STAGES = 1) (
    input clk, input [WIDTH-1:0] data_i, output [WIDTH-1:0] data_o
);
  reg [WIDTH-1:0] delay [0:STAGES-1];
  integer i;
  always @(posedge clk) begin
    delay[0] <= data_i;
    for (i = 1; i < STAGES; i = i + 1) delay[i] <= delay[i-1];
  end
  assign data_o = delay[STAGES-1];
endmodule

// Load four little-endian bytes per beat. Return one selected byte per edge.
// Gamma/beta have 128 words; RSQRT has 64.
module npu_ew_bytes #(parameter WORD_BITS = 7) (
    input clk, input we_i, input [WORD_BITS-1:0] addr_i, input [31:0] word_i,
    input [WORD_BITS+1:0] index_i, output [7:0] byte_o
);
  (* ram_style = "block" *) reg [31:0] words [0:(1<<WORD_BITS)-1];
  reg [31:0] word;
  reg [1:0] byte_index;
  always @(posedge clk) begin
    if (we_i) words[addr_i] <= word_i;
    word <= words[index_i[WORD_BITS+1:2]];
    byte_index <= index_i[1:0];
  end
  assign byte_o = word[8*byte_index +: 8];
endmodule

// Narrow SQDIFF operand table. One configuration write or E independent
// signed-code lookups per cycle; each read has one registered stage.
module npu_ew_sq_table #(parameter E = 2) (
    input clk, input we_i, input [7:0] addr_i, input [14:0] data_i,
    input [8*E-1:0] indices_i, output [15*E-1:0] values_o
);
  (* ram_style = "block" *) reg [14:0] mem [0:255];
  // Lane 0 lends its address port to the loader between passes.
  wire [7:0] port_a = we_i ? addr_i : indices_i[7:0];
  reg [14:0] first;
  always @(posedge clk) begin
    if (we_i) mem[port_a] <= data_i;
    first <= mem[port_a];
  end
  assign values_o[14:0] = first;
  generate if (E == 2) begin : g_second
    reg [14:0] second;
    always @(posedge clk) second <= mem[indices_i[15:8]];
    assign values_o[29:15] = second;
  end endgenerate
endmodule

// Ten stages: center two signed bytes (1), LUT 9x9 multiply (2), then
// MBQM and clamp (3..10). Leave the wide products to the DSPs.
module npu_ew_mul (
    input clk, input signed [7:0] a_i, b_i,
    input signed [8:0] off_a_i, off_b_i, input [30:0] mult_i,
    input [4:0] rshift_i, input [7:0] zp_i, output [7:0] byte_o
);
  reg signed [8:0] a, b;
  (* use_dsp = "no" *) reg signed [17:0] product;
  always @(posedge clk) begin
    a <= a_i + off_a_i;
    b <= b_i + off_b_i;
    product <= a * b;
  end
  // The signed 9x9 product fits the 18-bit DSP48E1 input. Requant can
  // multiply its full width using two DSPs without a fabric partial product.
  npu_ew_requant #(.DSP_BITS(18)) u_quant (
      .clk(clk), .raw_i({{11{product[17]}}, product}), .mult_i(mult_i),
      .rshift_i(rshift_i), .zp_i(zp_i), .byte_o(byte_o));
endmodule

// Fixed-throughput upper-bound search. Tree level k stores 2^k thresholds
// per bank. At each rising edge, accept the next bit of the largest 1-based
// threshold index whose value is <= sum. After 8 comparisons the index is the
// count (including duplicate thresholds). Edge 9 returns lowest + count.
// Consecutive queries may address different banks. During the sequential
// load, lowest and count precede all thresholds. Store an enable bit so an
// unused threshold can never match, even at INT32_MAX.
module npu_ew_stair (
    input clk, input we_i, input bank_i, input [8:0] addr_i,
    input [31:0] data_i, input signed [31:0] sum_i, input variance_i,
    output reg [7:0] code_o
);
  reg [7:0] lowest [0:1];
  reg [7:0] count;
  always @(posedge clk) begin
    if (we_i && addr_i == 0) lowest[bank_i] <= data_i[7:0];
    if (we_i && addr_i == 1) count <= data_i[7:0];
  end
  // Block offset 2 is threshold 1; offset 256 is threshold 255.
  wire [7:0] number = addr_i[7:0] - 8'd1;
  wire [7:0] prefix [0:8];
  wire [7:0] candidate [0:7];
  wire [31:0] sum [0:8];
  wire bank [0:8];
  assign prefix[0] = 0;
  assign sum[0] = sum_i;
  assign bank[0] = variance_i;

  genvar k;
  generate
    for (k = 0; k < 8; k = k + 1) begin : g_level
      localparam BIT = 7-k;
      // Example: 128 at level 0; 64,192 at level 1; odd numbers at level 7.
      wire at_level = number[BIT:0] == (1 << BIT);
      wire [k:0] wr_index, rd_index;
      if (k == 0) begin : g_root
        assign wr_index = bank_i;
        assign rd_index = bank[k];
      end else begin : g_branch
        assign wr_index = {bank_i, number[7:BIT+1]};
        assign rd_index = {bank[k], prefix[k][7:BIT+1]};
      end
      wire write_node = we_i && addr_i >= 2 && at_level;
      wire [32:0] threshold = {number <= count, data_i};
      wire [32:0] node;
      if (k < 5) begin : g_small
        (* ram_style = "distributed" *) reg [32:0] nodes [0:(2<<k)-1];
        always @(posedge clk) if (write_node) nodes[wr_index] <= threshold;
        assign node = nodes[rd_index];
      end else begin : g_large
        // Edge k: the previous comparison selects the child. Read that
        // child on the same edge that registers its sum, prefix and bank.
        (* ram_style = "block" *) reg [32:0] nodes [0:(2<<k)-1];
        reg [32:0] child;
        always @(posedge clk) begin
          if (write_node) nodes[wr_index] <= threshold;
          child <= nodes[{bank[k-1], candidate[k-1][7:BIT+1]}];
        end
        assign node = child;
      end
      wire take = node[32] && $signed(sum[k]) >= $signed(node[31:0]);
      assign candidate[k] = prefix[k] | ({7'd0, take} << BIT);
      reg [7:0] next_prefix;
      reg [31:0] next_sum;
      reg next_bank;
      always @(posedge clk) begin
        next_prefix <= candidate[k];
        next_sum <= sum[k];
        next_bank <= bank[k];
      end
      assign prefix[k+1] = next_prefix;
      assign sum[k+1] = next_sum;
      assign bank[k+1] = next_bank;
    end
  endgenerate
  always @(posedge clk) code_o <= lowest[bank[8]] + prefix[8];
endmodule
