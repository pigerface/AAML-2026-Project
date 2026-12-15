// E=2 LayerNorm RUN controller (kOpLayerNorm).
// Load all 2,394 parameter words into npu_ew_pipe's arithmetic. Obtain each
// token's mean from the previous op's signed lane sum. Walk S2 twice, first
// summing square bytes for the RSQRT lookup, then normalizing pairs for F/S1.
// The load overlaps pass 2: MEAN and SQUARE start once words
// 0..771 (mean staircase, SQDIFF block) are written, while words 772..2393
// (variance staircase, RSQRT, pass-3 tables) keep loading. VAR waits for the
// last word. See npu_ew_pipe.v for why those writes cannot disturb pass 2.
// NPU.v owns the S2 pair mux, store assembly, and physical word writes.
// Register inputs stay stable throughout RUN; all shared output buses are
// zero when unused so NPU.v can OR them across engines.
module npu_layernorm #(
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
  // Attention state (npu_attn_state).
  output     [127:0]          attn_req_o,
  input      [127:0]          attn_rsp_i
);

  localparam [11:0] BLOCK_WORDS = 12'd2394;
  // Words MEAN and pass 2 need: npu_ew_pipe.v's VAR offset (NPU_LN_VARIANCE).
  // Keep the two equal.
  localparam [11:0] PASS2_WORDS = 12'd772;
  localparam [3:0] IDLE = 0, LOAD = 1, MEAN = 2, WAIT_MEAN = 3,
                   SQUARE = 4, WAIT_SQUARE = 5, VAR = 6, WAIT_VAR = 7,
                   NORMALIZE = 8, WAIT_NORMALIZE = 9, GROUP = 10, COMMIT = 11,
                   WAIT_LOAD = 12;
  reg [3:0] state;
  wire running = rst_n && !abort_i;
  wire [6:0] lanes = regs_i[32*0 +: 7];  // Legal RUNs specify 1..125.
  wire [8:0] src = regs_i[32*2 +: 9];
  wire [10:0] dst = regs_i[32*3 +: 11];
  wire [31:0] param_addr = regs_i[32*13 +: 32];

  // The reader splits at AXI burst and 4 KiB boundaries. Issue nine
  // 256-word requests plus a 90-word tail; advance on ack, independently
  // of FIFO pops. Advancing only on pop keeps config gaps out of the table.
  // The load runs in every state but IDLE until the last word, so it goes
  // on under MEAN and SQUARE. A word accepted at edge t is written at t+1
  // (the cfg_* registers below), so cfg_index == n at an edge means words
  // 0..n-1 are written by that edge:
  //   LOAD     words 0..771       MEAN at the edge that writes word 771
  //   MEAN..   words 772..2393, one per valid FIFO head, gaps allowed
  //   WAIT_SQUARE -> VAR only once params_ready (else WAIT_LOAD first)
  reg [3:0] request;
  reg [11:0] cfg_index;
  wire params_ready = cfg_index == BLOCK_WORDS;
  wire load_beat = state != IDLE && !params_ready && dr_valid_i && running;
  assign dr_pop_o = load_beat;
  assign dr_req_o = state != IDLE && request < 10 && running;
  assign dr_beats_o = dr_req_o ? (request == 9 ? 9'd90 : 9'd256) : 9'd0;
  assign dr_addr_o = dr_req_o ? param_addr + {18'd0, request, 10'd0} : 32'd0;
  always @(posedge clk) begin
    if (state == IDLE) begin
      request <= 0;
      cfg_index <= 0;
    end else begin
      if (dr_req_o && dr_ack_i) request <= request + 1'b1;
      if (load_beat) cfg_index <= cfg_index + 1'b1;
    end
  end
  wire [6:0] last_lane = lanes - 1'b1;
  wire [5:0] last_pair = last_lane[6:1];
  reg [6:0] token_in, token_out;
  wire token_issue = state == MEAN || state == VAR;
  wire token_result;
  wire [7:0] mean, rsqrt;
  // npu_lane_sum registers its output. The private variance RAM reads
  // asynchronously, so only the mean request needs the extra valid edge.
  assign ls_rd_lane_o = state == MEAN && running ? token_in : 7'd0;
  reg mean_valid;
  always @(posedge clk) mean_valid <= running && state == MEAN;

  // One S2 read per column, including lanes <= 2 (new word on every edge).
  //   t:   issue (column, pair), request S2 only on pair zero
  //   t+1: present delayed pair index to NPU.v's shared selector
  //   t+2: registered pair index selects from S2's returned word
  //   t+4: s2_pair_data_i, mean, r and column enter EW together
  reg [8:0] column_in, column_out;
  reg [5:0] pair_in, pair_out;
  wire element_issue = state == SQUARE || state == NORMALIZE;
  wire square_pass = state == SQUARE || state == WAIT_SQUARE;
  wire last_input = pair_in == last_pair && column_in == 511;
  wire last_output = pair_out == last_pair && column_out == 511;
  assign s2_re_o = running && element_issue && pair_in == 0;
  assign s2_raddr_o = s2_re_o ? src + column_in : 9'd0;

  // Counting *valid* responses avoids sending address tags through 41
  // stages. Each request stream restarts at zero for its next traversal.
  wire element_result;
  always @(posedge clk) begin
    if (state == IDLE) begin
      token_in <= 0;
      token_out <= 0;
      column_in <= 0;
      column_out <= 0;
      pair_in <= 0;
      pair_out <= 0;
    end else begin
      if (token_issue)
        token_in <= token_in == last_lane ? 7'd0 : token_in + 1'b1;
      if (token_result)
        token_out <= token_out == last_lane ? 7'd0 : token_out + 1'b1;
      if (element_issue) begin
        pair_in <= pair_in == last_pair ? 6'd0 : pair_in + 1'b1;
        if (pair_in == last_pair) column_in <= column_in + 1'b1;
      end
      if (element_result) begin
        pair_out <= pair_out == last_pair ? 6'd0 : pair_out + 1'b1;
        if (pair_out == last_pair) column_out <= column_out + 1'b1;
      end
    end
  end

  reg select_valid;
  reg [5:0] select_pair;
  always @(posedge clk) begin
    select_valid <= element_issue && running;
    select_pair <= pair_in;
  end
  assign s2_pair_o = select_valid && running ? select_pair : 6'd0;

  wire [8:0] column;
  wire [5:0] pair_d3;
  npu_ew_delay #(.WIDTH(9), .STAGES(4)) u_column (
      .clk(clk), .data_i(column_in), .data_o(column));
  npu_ew_delay #(.WIDTH(6), .STAGES(3)) u_pair (
      .clk(clk), .data_i(pair_in), .data_o(pair_d3));
  wire element_valid;
  npu_ew_valid #(.STAGES(4)) u_element_valid (
      .clk(clk), .rst_n(running), .valid_i(element_issue), .valid_o(element_valid));
  wire [15:0] means, inv_stds, value;
  wire signed [16:0] bank_sum [0:1];
  wire signed [16:0] variance_sum = bank_sum[token_in[0]];
  wire signed [31:0] sum = state == VAR
                           ? {{15{variance_sum[16]}}, variance_sum} : ls_rd_sum_i;
  // One register stage between the DDR FIFO and the parameter memories:
  // the FIFO output drives only these 32 bits, not ~40 RAM and DSP inputs
  // across the chip (75 MHz timing). cfg_we needs no reset: load_beat is
  // zero while !running, so it clears one edge after reset or abort.
  reg cfg_we;
  reg [11:0] cfg_addr;
  reg [31:0] cfg_data;
  always @(posedge clk) begin
    cfg_we <= load_beat;
    cfg_addr <= cfg_index;
    cfg_data <= dr_data_i;
  end
  npu_ew_pipe #(.E(2)) u_ew (
      .clk(clk), .rst_n(running), .cfg_we_i(cfg_we), .cfg_addr_i(cfg_addr),
      .cfg_data_i(cfg_data), .valid_i(element_valid), .square_i(square_pass),
      .column_i(column), .x_i(s2_pair_data_i), .mean_i(means), .r_i(inv_stds),
      .valid_o(element_result), .value_o(value),
      .token_valid_i(mean_valid || state == VAR),
      .variance_i(state == VAR), .sum_i(sum), .token_valid_o(token_result),
      .stair_o(mean), .rsqrt_o(rsqrt));

  // Both lanes read their mean and inverse stddev for the same pair at
  // t+3. One registered 32-bit read delivers all four bytes at t+4.
  // The token pass updates one byte per result, including an odd tail.
  wire variance_phase = state == VAR || state == WAIT_VAR;
  (* ram_style = "block" *) reg [31:0] token_params [0:63];
  reg [31:0] pair_params;
  always @(posedge clk) pair_params <= token_params[pair_d3];
  assign {inv_stds, means} = pair_params;
  genvar field;
  generate for (field = 0; field < 4; field = field + 1) begin : g_token_param
    always @(posedge clk) begin
      if (token_result && {variance_phase, token_out[0]} == field[1:0])
        token_params[token_out[6:1]][8*field +: 8] <= field < 2 ? mean : rsqrt;
    end
  end endgenerate

  // Keep the square sums in parity banks. Their asynchronous read feeds
  // the next accumulator write even on consecutive columns of a single pair.
  genvar lane;
  generate
    for (lane = 0; lane < 2; lane = lane + 1) begin : g_token_bank
      (* ram_style = "distributed" *) reg signed [16:0] sums_mem [0:63];
      wire [5:0] read_pair = variance_phase ? token_in[6:1] : pair_out;
      wire signed [16:0] previous = sums_mem[read_pair];
      wire signed [7:0] square_byte = value[8*lane +: 8];
      wire signed [16:0] addend = {{9{square_byte[7]}}, square_byte};
      always @(posedge clk) begin
        if (element_result && square_pass)
          sums_mem[pair_out] <= column_out == 0 ? addend : previous + addend;
      end
      assign bank_sum[lane] = previous;
    end
  endgenerate

  // At t the NPU samples these two lane bytes. Its group registers load
  // the word at t+1; lb_last commits both destinations at t+2. The final
  // pair follows the same path, so done is asserted in its commit cycle.
  wire write_pair = running && element_result &&
                    (state == NORMALIZE || state == WAIT_NORMALIZE);
  wire high_lane_active = {pair_out, 1'b1} < lanes;
  assign lb_valid_o = write_pair ? {high_lane_active, 1'b1} : 2'b00;
  assign lb_pair_o = write_pair ? pair_out : 6'd0;
  assign lb_data_o = write_pair ? value : 16'd0;
  assign lb_last_o = write_pair && pair_out == last_pair;
  assign lb_to_f_o = write_pair;
  assign lb_to_s1_o = write_pair;
  assign lb_f_col_o = write_pair ? dst + {2'b0, column_out} : 11'd0;
  assign lb_s_word_o = write_pair ? column_out : 9'd0;
  assign done_o = running && state == COMMIT;

  always @(posedge clk) begin
    if (!running) begin
      state <= IDLE;
    end else begin
      case (state)
        IDLE: if (start_i && opcode_i == 7'd3) state <= LOAD;
        LOAD: if (cfg_index == PASS2_WORDS) state <= MEAN;
        MEAN: if (token_in == last_lane) state <= WAIT_MEAN;
        WAIT_MEAN: if (token_result && token_out == last_lane) state <= SQUARE;
        SQUARE: if (last_input) state <= WAIT_SQUARE;
        WAIT_SQUARE:
          if (element_result && last_output)
            state <= params_ready ? VAR : WAIT_LOAD;
        WAIT_LOAD: if (params_ready) state <= VAR;
        VAR: if (token_in == last_lane) state <= WAIT_VAR;
        WAIT_VAR: if (token_result && token_out == last_lane) state <= NORMALIZE;
        NORMALIZE: if (last_input) state <= WAIT_NORMALIZE;
        WAIT_NORMALIZE: if (element_result && last_output) state <= GROUP;
        GROUP: state <= COMMIT;
        COMMIT: state <= IDLE;
        default: state <= IDLE;
      endcase
    end
  end

  // Unused shared request and data buses.
  assign f_re_o       = 1'b0;
  assign f_raddr_o    = 9'd0;
  assign s1_re_o      = 1'b0;
  assign s1_raddr_o   = 9'd0;
  assign lb_to_s2_o   = 1'b0;
  assign lb_s2_lane_o = 1'b0;
  assign ww_valid_o   = 1'b0;
  assign ww_to_f_o    = 1'b0;
  assign ww_f_col_o   = 11'd0;
  assign ww_to_s1_o   = 1'b0;
  assign ww_to_s2_o   = 1'b0;
  assign ww_s_word_o  = 9'd0;
  assign ww_data_o    = {8*125{1'b0}};
  assign mac_valid_o  = 1'b0;
  assign mac_last_o   = 1'b0;
  assign mac_w_o      = 32'd0;
  assign mac_tag_o    = 33'd0;
  assign ls_we_o      = 1'b0;
  assign ls_lane_o    = 7'd0;
  assign ls_addend_o  = 20'd0;
  assign ls_clear_o   = 1'b0;
  assign id_token_o   = 7'd0;
  assign attn_req_o   = 128'd0;
endmodule
