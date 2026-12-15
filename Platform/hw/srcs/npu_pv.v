// kOpPv engine. F and S2 use the two-cycle store read path; the MAC returns
// a held snapshot on each tagged row end. DRAIN is 2 (default) or 4.
module npu_pv #(
  parameter MAC_LANES = 125,
  parameter DRAIN = 2,
  parameter SHARED_S2 = 0,    // Integrated S2 selects all four V bytes.
  parameter SHARED_DRAIN = 0  // Integrated two-lane drain in npu_fc_drain.
) (
  input      [31:0]           shared_weights_i,
  input      [15:0]           shared_codes_i,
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

  // regs_i stays stable for the RUN. Store locations index columns in F.
  wire [6:0] reg_lanes = regs_i[32*0 +: 7];
  wire [6:0] lanes_i = reg_lanes == 0 ? 7'd1 :
                       reg_lanes > MAC_LANES[6:0] ? MAC_LANES[6:0] : reg_lanes;
  wire [8:0] src_word_i = regs_i[32*2+2 +: 9];
  wire [10:0] dst_col_i = regs_i[32*3 +: 11];
  wire [31:0] mult_i = regs_i[32*8 +: 32];
  wire [31:0] shift_i = regs_i[32*9 +: 32];
  wire [4:0] left = shift_i[31] ? 5'd0 : shift_i[4:0];
  wire [4:0] right = shift_i[31] ? -shift_i[4:0] : 5'd0;
  wire [31:0] out_zp_i = regs_i[32*10 +: 32];
  wire [7:0] zv_i = regs_i[32*16 +: 8];
  wire [29:0] psum_i = attn_rsp_i[29:0];
  wire [14:0] colsum_i = attn_rsp_i[44:30];
  wire start = start_i && opcode_i == 7'd6;

  // Unused outputs stay zero on npu_engines' OR of all engine outputs.
  assign {dr_req_o, dr_addr_o, dr_beats_o, dr_pop_o, s1_re_o, s1_raddr_o,
          lb_to_s1_o, lb_to_s2_o, lb_s_word_o, lb_s2_lane_o,
          ww_to_s1_o, ww_to_s2_o, ww_s_word_o, ls_we_o, ls_lane_o,
          ls_addend_o, ls_clear_o, ls_rd_lane_o, id_token_o} = 0;
  // S2 request at t, full V column at t+2. Capture the wide word once.
  // Groups 0..31 select four consecutive V bytes from that register. The
  // registered issue outputs feed the existing two-cycle F/MAC read path.
  // Space column starts far enough apart to consume each held MAC snapshot.
  wire [6:0] last_lane = lanes_i - 1'b1;
  wire [5:0] last_batch = DRAIN == 4 ? {1'b0, last_lane[6:2]} : last_lane[6:1];
  wire [5:0] last_phase = last_batch > 31 ? last_batch : 6'd31;
  reg issuing_r;
  reg [8:0] column_r;
  reg [5:0] phase_r;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) issuing_r <= 0;
    else if (abort_i) issuing_r <= 0;
    else if (start) issuing_r <= 1;
    else if (column_r == 511 && phase_r == 31) issuing_r <= 0;
  end
  always @(posedge clk) begin
    if (start) begin
      column_r <= 0;
      phase_r <= 0;
    end else if (issuing_r) begin
      if (phase_r == last_phase) begin
        column_r <= column_r + 1'b1;
        phase_r <= 0;
      end else phase_r <= phase_r + 1'b1;
    end
  end
  assign s2_re_o = issuing_r && phase_r == 0 && !abort_i;
  assign s2_raddr_o = s2_re_o ? column_r : 9'd0;
  reg [1:0] s2_read_r;
  reg [2:0] valid_r;
  reg issue_r, flush_r, last_r;
  reg [13:0] group_d1, group_d2, group_d3;  // {column, four-key group}
  wire [8:0] issue_column = group_d3[13:5];
  wire [4:0] issue_group = group_d3[4:0];
  reg [8:0] word_r, tag_column_r;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s2_read_r <= 0;
      valid_r <= 0;
      issue_r <= 0;
    end else if (abort_i) begin
      s2_read_r <= 0;
      valid_r <= 0;
      issue_r <= 0;
    end else begin
      s2_read_r <= {s2_read_r[0], s2_re_o};
      valid_r <= {valid_r[1:0], issuing_r && !phase_r[5]};
      issue_r <= start || valid_r[2];
    end
  end
  always @(posedge clk) begin
    group_d1 <= {column_r, phase_r[4:0]};
    group_d2 <= group_d1;
    group_d3 <= group_d2;
    flush_r <= start;
    last_r <= start || issue_group == 31;
    word_r <= src_word_i + {1'b0, issue_column[8:6], issue_group};
    tag_column_r <= issue_column;
  end
  assign mac_valid_o = issue_r && !abort_i;
  assign mac_last_o = mac_valid_o && last_r;
  assign mac_tag_o = !mac_valid_o ? 33'd0 : flush_r ? {1'b1, 32'd0} :
                     {24'd0, tag_column_r};
  generate if (SHARED_S2) begin : g_shared_weights
    // S2 holds a column until its next read. Group g selects a quartet
    // at t+1+g; the shared mux samples it at t+2+g and delivers it on
    // the original weight issue edge t+4+g. Select the first of its pairs.
    assign s2_pair_o = valid_r[0] && !abort_i ? {group_d1[4:0], 1'b0} : 6'd0;
    assign mac_w_o = mac_valid_o && !flush_r ? shared_weights_i : 32'd0;
  end else begin : g_local_weights
    reg [999:0] v_r;
    wire [1023:0] padded_v = {24'd0, v_r};
    reg [31:0] weight_r;
    always @(posedge clk) begin
      if (s2_read_r[1]) v_r <= s2_rdata_i;
      weight_r <= start ? 32'd0 : padded_v[32*issue_group +: 32];
    end
    assign s2_pair_o = 0;
    assign mac_w_o = mac_valid_o ? weight_r : 32'd0;
  end endgenerate
  assign f_re_o = mac_valid_o && !flush_r;
  assign f_raddr_o = f_re_o ? word_r : 9'd0;

  // Drop snapshots left in the MAC by an abort until this RUN's flush
  // returns. On a real snapshot pulse select batch zero immediately. The
  // last batch can be followed by the next column's snapshot on the next edge.
  localparam IDLE = 2'd0, WAIT_FLUSH = 2'd1, DRAINING = 2'd2;
  reg [1:0] drain_state_r;
  reg reading_r;
  reg [5:0] batch_r;
  wire [8:0] snap_column = snap_tag_i[8:0];
  wire real_snapshot = snap_valid_i && !snap_tag_i[32];
  wire take = drain_state_r == DRAINING && (real_snapshot || reading_r);
  wire last_batch_now = batch_r == last_batch;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) drain_state_r <= IDLE;
    else if (abort_i || done_o) drain_state_r <= IDLE;
    else if (start) drain_state_r <= WAIT_FLUSH;
    else if (drain_state_r == WAIT_FLUSH && snap_valid_i && snap_tag_i[32])
      drain_state_r <= DRAINING;
  end
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) reading_r <= 0;
    else reading_r <= take && !last_batch_now && !abort_i;
  end
  always @(posedge clk) begin
    if (start || !take || last_batch_now) batch_r <= 0;
    else batch_r <= batch_r + 1'b1;
  end
  wire [8:0] colread = take && !abort_i ? snap_column : 9'd0;
  wire [8:0] pread;
  assign attn_req_o = {110'd0, colread, pread};

  // PSum and ColSum both return one cycle after the address. Four-way
  // drain still uses npu_attn_hook's single pair port. Fetch a new head in
  // parallel with its first column: by the first snapshot, >32 of the
  // 64 pairs have arrived, enough lead to consume two pairs/clock.
  wire [15*DRAIN-1:0] psums;
  generate if (DRAIN == 2) begin : g_direct_psum
    assign pread = take && !abort_i ? {snap_column[8:6], batch_r} : 9'd0;
    assign psums = psum_i;
  end else begin : g_cached_psum
    reg fetching_r;
    reg [8:0] address_r, returned_r;
    reg returned_valid_r;
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        fetching_r <= 0;
        returned_valid_r <= 0;
      end else if (abort_i) begin
        fetching_r <= 0;
        returned_valid_r <= 0;
      end else begin
        if (s2_re_o && column_r[5:0] == 0) fetching_r <= 1;
        else if (address_r[5:0] == 63) fetching_r <= 0;
        returned_valid_r <= fetching_r;
      end
    end
    always @(posedge clk) begin
      if (s2_re_o && column_r[5:0] == 0) address_r <= {column_r[8:6], 6'd0};
      else if (fetching_r) address_r <= address_r + 1'b1;
      returned_r <= address_r;
    end
    assign pread = fetching_r && !abort_i ? address_r : 9'd0;
    genvar pair;
    for (pair = 0; pair < 2; pair = pair + 1) begin : g_pair
      // Alternate heads use separate halves while the prior head drains.
      (* ram_style = "distributed" *) reg [29:0] cache [0:63];
      reg [29:0] value_r;
      always @(posedge clk) begin
        if (returned_valid_r && returned_r[0] == pair)
          cache[returned_r[6:1]] <= psum_i;
        value_r <= cache[{snap_column[6], batch_r[4:0]}];
      end
      assign psums[30*pair +: 30] = value_r;
    end
  end endgenerate

  // Delay batch and column tags through the requant stages. The 2-lane
  // version uses the shared lane-byte assembly registers in NPU.v. Only the
  // optional 4-lane version assembles a column locally for the whole-word port.
  localparam DEPTH = 4 + 7;  // mux, select/bias, correction, shift, MBQM
  reg [DEPTH-1:0] batch_valid_r;
  reg [5:0] batch_pipe [0:DEPTH-1];
  reg [8:0] col_pipe [0:DEPTH-1];
  reg [DEPTH-1:0] batch_last_r;

  integer i;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      batch_valid_r <= 0;
    end else if (abort_i) begin
      batch_valid_r <= 0;
    end else begin
      batch_valid_r <= {batch_valid_r[DEPTH-2:0], take};
    end
  end
  always @(posedge clk) begin
    batch_pipe[0] <= batch_r;
    col_pipe[0] <= snap_column;
    batch_last_r <= {batch_last_r[DEPTH-2:0], last_batch_now};
    for (i = 1; i < DEPTH; i = i + 1) begin
      batch_pipe[i] <= batch_pipe[i-1];
      col_pipe[i] <= col_pipe[i-1];
    end
  end
  wire emit = batch_valid_r[DEPTH-1] && !abort_i;
  wire end_column = emit && batch_last_r[DEPTH-1];
  wire [5:0] out_batch = batch_pipe[DEPTH-1];
  wire [8:0] out_column = col_pipe[DEPTH-1];
  wire [10:0] destination = dst_col_i + {2'd0, out_column};
  wire [8*DRAIN-1:0] codes;

  genvar side, lane;
  generate if (SHARED_DRAIN) begin : g_shared
    assign codes = shared_codes_i;
  end else begin : g_local
    // Standalone PV, including the optional four-lane configuration.
    for (side = 0; side < DRAIN; side = side + 1) begin : g_drain
      wire [25:0] acc;
      wire [31:0] corrected;
      npu_snapshot_lane #(.LANES(MAC_LANES), .STRIDE(DRAIN), .SIDE(side)) sel (
        .clk(clk), .snap_i(snap_i), .batch_i(batch_r), .acc_o(acc)
      );
      npu_pv_sum correction (
        .clk(clk), .acc_i(acc), .fc_mode_i(1'b0), .fc_bias_i(32'd0),
        .colsum_i(colsum_i),
        .psum_i(psums[15*side +: 15]), .zv_i(zv_i), .sum_o(corrected)
      );
      npu_drain_scale #(.FULL_DSP(side < 2)) scale (
        .clk(clk), .sum_i(corrected), .mult_i(mult_i), .left_i(left), .right_i(right),
        .out_zp_i(out_zp_i), .act_min_i(-32'sd128), .code_o(codes[8*side +: 8])
      );
    end
  end endgenerate

  generate if (DRAIN == 2) begin : g_pair_write
    // Register the clamped bytes. Last at t, shared F commit at t+2.
    reg pair_valid_r;
    reg high_r, pair_last_r;
    reg [5:0] pair_r;
    reg [15:0] data_r;
    reg [10:0] col_r;
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) pair_valid_r <= 0;
      else pair_valid_r <= emit;
    end
    always @(posedge clk) begin
      high_r <= {out_batch, 1'b1} < lanes_i;
      data_r <= codes;
      pair_r <= out_batch;
      pair_last_r <= end_column;
      col_r <= destination;
    end
    wire send_pair = pair_valid_r && !abort_i;
    assign lb_valid_o = {send_pair && high_r, send_pair};
    assign lb_pair_o = send_pair ? pair_r : 6'd0;
    assign lb_data_o = send_pair ? data_r : 16'd0;
    assign lb_last_o = send_pair && pair_last_r;
    assign lb_to_f_o = send_pair;
    assign lb_f_col_o = send_pair ? col_r : 11'd0;
    assign {ww_valid_o, ww_to_f_o, ww_f_col_o, ww_data_o} = 0;
  end else begin : g_word_write
    // Address/valid at t; all four final bytes enter the assembly register
    // on that edge. The shared port samples ww_data_o at t+1, commits at t+2.
    reg word_valid_r;
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) word_valid_r <= 0;
      else word_valid_r <= end_column;
    end
    for (lane = 0; lane < MAC_LANES; lane = lane + 1) begin : g_byte
      localparam integer BATCH = lane / DRAIN;
      reg [7:0] byte_r;
      always @(posedge clk) begin
        if (emit && out_batch == BATCH[5:0])
          byte_r <= codes[8*(lane%DRAIN) +: 8];
      end
      assign ww_data_o[8*lane +: 8] = word_valid_r ? byte_r : 8'd0;
    end
    if (MAC_LANES < 125) begin : g_pad
      assign ww_data_o[999:8*MAC_LANES] = 0;
    end
    assign ww_valid_o = end_column;
    assign ww_to_f_o = end_column;
    assign ww_f_col_o = end_column ? destination : 11'd0;
    assign {lb_valid_o, lb_pair_o, lb_data_o, lb_last_o, lb_to_f_o, lb_f_col_o} = 0;
  end endgenerate

  reg [1:0] final_commit_r;
  wire last_write = (lb_last_o && lb_f_col_o == dst_col_i + 11'd511) ||
                    (ww_valid_o && out_column == 511);
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) final_commit_r <= 0;
    else if (abort_i) final_commit_r <= 0;
    else final_commit_r <= {final_commit_r[0], last_write};
  end
  assign done_o = final_commit_r[1] && !abort_i;
endmodule

// Select one lane from each interleaved set of accumulators. At edge t
// register the low three batch bits' selection. The upper bits then select
// the group combinationally, in time for the bias adder at edge t+1.
module npu_snapshot_lane #(
  parameter LANES = 125, STRIDE = 2, SIDE = 0
) (
  input clk,
  input [26*LANES-1:0] snap_i,
  input [5:0] batch_i,
  output [25:0] acc_o
);
  // Split the snapshot mux across two clock stages, eight batches per group.
  wire [25:0] groups [0:7];
  genvar g, b;
  generate for (g = 0; g < 8; g = g + 1) begin : g_group
    wire [25:0] values [0:7];
    for (b = 0; b < 8; b = b + 1) begin : g_input
      localparam LANE = STRIDE*(8*g+b) + SIDE;
      if (LANE < LANES) begin : g_lane
        assign values[b] = snap_i[26*LANE +: 26];
      end else begin : g_pad
        assign values[b] = 0;
      end
    end
    reg [25:0] selected_r;
    always @(posedge clk) selected_r <= values[batch_i[2:0]];
    assign groups[g] = selected_r;
  end endgenerate
  reg [2:0] group_r;
  always @(posedge clk) group_r <= batch_i[5:3];

  assign acc_o = groups[group_r];
endmodule

// At t+1 the snapshot lane and both synchronous attention-state reads
// arrive together. Stage one adds 128*ColSum and forms zv*PSum in
// parallel. Stage two subtracts the per-lane product.
module npu_pv_sum (
  input clk,
  input signed [25:0] acc_i,
  input fc_mode_i,
  input signed [31:0] fc_bias_i,
  input [14:0] colsum_i, psum_i,
  input [7:0] zv_i,
  output signed [31:0] sum_o
);
  wire signed [21:0] v_bias = {colsum_i, 7'b0};
  // FC supplies a 32-bit row bias at the same edge. It can use the
  // first registered sum immediately; PV also needs the subtraction.
  wire signed [31:0] bias = fc_mode_i ? fc_bias_i : {{10{v_bias[21]}}, v_bias};
  reg signed [31:0] biased_r, corrected_r;
  // PSum is unsigned, zv signed. Reserve DSPs for the wider requant product.
  (* use_dsp = "no" *) reg signed [23:0] p_bias_r;
  always @(posedge clk) begin
    biased_r <= {{6{acc_i[25]}}, acc_i} + bias;
    p_bias_r <= $signed({1'b0, psum_i}) * $signed(zv_i);
    corrected_r <= biased_r - {{8{p_bias_r[23]}}, p_bias_r};
  end
  assign sum_o = fc_mode_i ? biased_r : corrected_r;
endmodule

// One registered shift and the seven-edge MBQM, followed by output offset
// and clamp. The consumer registers code_o with its own lane/write tags.
module npu_drain_scale #(parameter FULL_DSP = 1) (
  input clk,
  input [31:0] sum_i, mult_i, out_zp_i, act_min_i,
  input [4:0] left_i, right_i,
  output [7:0] code_o
);
  reg [31:0] shifted_r;
  always @(posedge clk) begin
    shifted_r <= sum_i <<< left_i;
  end
  wire [31:0] scaled;
  // Spend four extra DSPs on the two default lanes. The optional four-way
  // drain keeps its additional lanes on the original seven-edge pipeline.
  generate if (FULL_DSP) begin : g_full_dsp
    npu_mbqm_dsp #(.X_BITS(32)) mbqm (
        .clk(clk), .x_i(shifted_r), .mult_i(mult_i),
        .rshift_i(right_i), .y_o(scaled));
  end else begin : g_split
    npu_mbqm mbqm (.clk(clk), .x_i(shifted_r), .mult_i(mult_i),
                   .rshift_i(right_i), .y_o(scaled));
  end endgenerate
  wire signed [32:0] result = $signed({scaled[31], scaled}) +
                              $signed({out_zp_i[31], out_zp_i});
  wire signed [32:0] low = {act_min_i[31], act_min_i};
  assign code_o = result < low ? low[7:0] : result > 127 ? 8'd127 : result[7:0];
endmodule
