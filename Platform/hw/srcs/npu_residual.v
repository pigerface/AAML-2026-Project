// Inline residual FC hook. The prologue fetches the ADD tables before FC
// takes the AXI port. Unflagged drain bytes bypass the pipeline in c0.
// c0 reads S1 on lane 0; c2 selects this lane from the returned word;
// c17 commits the ADD output with its original lane and end-of-row tag.
module npu_residual (
  input clk, input rst_n, input start_i, input abort_i, input in_fc_i,
  input [31:0] param_addr_i,
  input gather_start_i, input gather_issue_i,
  input [7:0] gather_a_i, input [7:0] gather_b_i,
  output add_valid_o, output [7:0] add_y_o,
  output [28:0] add_sum_o, output [30:0] add_mult_o,
  output [4:0] add_rshift_o, output [7:0] add_zp_o, input [7:0] add_code_i,
  output pre_busy_o,
  output dr_req_o, output [31:0] dr_addr_o, output [8:0] dr_beats_o,
  input dr_ack_i, input dr_valid_i, input [31:0] dr_data_i, output dr_pop_o,
  output s1_re_o, output [8:0] s1_raddr_o, output [6:0] s1_lane_o,
  input [7:0] s1_byte_i,
  input in_valid_i, input [7:0] in_byte_i, input [6:0] in_lane_i,
  input in_last_i, input [11:0] in_row_i,
  output out_valid_o, output [7:0] out_byte_o, output [6:0] out_lane_o,
  output out_last_o,
  output ls_we_o, output [6:0] ls_lane_o, output [19:0] ls_addend_o
);
  reg residual;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) residual <= 1'b0;
    else if (start_i) residual <= 1'b1;
    else if (abort_i || (!pre_busy_o && !in_fc_i)) residual <= 1'b0;
  end

  wire [9:0] cfg_word;
  npu_add_loader u_loader (
      .clk(clk), .rst_n(rst_n), .start_i(start_i || gather_start_i),
      .abort_i(abort_i),
      .base_i(param_addr_i), .busy_o(pre_busy_o), .req_o(dr_req_o),
      .addr_o(dr_addr_o), .beats_o(dr_beats_o), .ack_i(dr_ack_i),
      .valid_i(dr_valid_i), .pop_o(dr_pop_o), .word_o(cfg_word));

  wire issue = residual && in_valid_i;
  assign s1_re_o = issue && in_lane_i == 0;
  assign s1_raddr_o = in_row_i[8:0];
  wire [7:0] a;
  wire last;
  npu_ew_delay #(.WIDTH(16), .STAGES(2)) u_s1_tags (
      .clk(clk), .data_i({in_last_i, in_lane_i, in_byte_i}),
      .data_o({last, s1_lane_o, a}));
  wire add_in;
  npu_ew_valid #(.STAGES(2)) u_s1_valid (
      .clk(clk), .rst_n(rst_n && !abort_i), .valid_i(issue), .valid_o(add_in));

  wire valid;
  wire [7:0] value;
  npu_residual_add u_add (
      .clk(clk), .rst_n(rst_n && !abort_i), .cfg_we_i(dr_pop_o),
      .cfg_addr_i(cfg_word), .cfg_data_i(dr_data_i),
      .valid_i(add_in || gather_issue_i),
      .a_i(in_fc_i ? a : gather_a_i), .b_i(in_fc_i ? s1_byte_i : gather_b_i),
      .sum_o(add_sum_o), .mult_o(add_mult_o), .rshift_o(add_rshift_o),
      .zp_o(add_zp_o), .code_i(add_code_i), .valid_o(valid), .y_o(value));

  assign add_valid_o = valid;
  assign add_y_o = value;

  wire [6:0] lane;
  wire end_row;
  npu_ew_delay #(.WIDTH(8), .STAGES(15)) u_add_tags (
      .clk(clk), .data_i({last, s1_lane_o}), .data_o({end_row, lane}));
  assign out_valid_o = residual ? valid : in_valid_i;
  assign out_byte_o = residual ? value : in_byte_i;
  assign out_lane_o = residual ? lane : in_lane_i;
  assign out_last_o = residual ? end_row : in_last_i;

  assign ls_we_o = residual && valid;
  assign ls_lane_o = ls_we_o ? lane : 7'd0;
  assign ls_addend_o = ls_we_o ? {{12{value[7]}}, value} : 20'd0;
endmodule

// Read a 515-word ADD block in requests of 3, 256 and 256 beats. Request
// acceptance and FIFO pops can stall independently. Load the multiplier
// first so its small multiples are ready before the tables finish. Advance
// the block offset on pop so each valid data beat configures exactly one word in order.
module npu_add_loader (
  input clk, input rst_n, input start_i, input abort_i, input [31:0] base_i,
  output reg busy_o, output req_o, output [31:0] addr_o, output [8:0] beats_o,
  input ack_i, input valid_i, output pop_o, output reg [9:0] word_o
);
  reg [1:0] request;
  assign req_o = busy_o && request != 3;
  // Block pages 2 (scalar parameters), 0 (T1), 1 (T2).
  wire [1:0] page = request == 0 ? 2'd2 : {1'b0, request[1]};
  assign addr_o = req_o ? base_i + {20'd0, page, 10'd0} : 32'd0;
  assign beats_o = req_o ? (request == 0 ? 9'd3 : 9'd256) : 9'd0;
  assign pop_o = busy_o && valid_i;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) busy_o <= 1'b0;
    else if (abort_i || (pop_o && word_o == 511)) busy_o <= 1'b0;
    else if (start_i) busy_o <= 1'b1;
  end
  always @(posedge clk) begin
    if (start_i) begin
      request <= 0;
      word_o <= 10'd512;
    end else begin
      if (req_o && ack_i) request <= request + 1'b1;
      if (pop_o) word_o <= word_o == 514 ? 10'd0 : word_o + 1'b1;
    end
  end
endmodule

// Configure the scalar ADD tables for residual FC and GATHER. They issue
// one byte per edge. Edge 1 reads the tables, edge 2 adds their entries.
// The odd PV scaler is free in both ops. It registers the sum on edge 3
// and returns the clamped code after edge 10. Five byte registers preserve
// the 15-edge output timing of the original fabric ADD.
module npu_residual_add (
  input clk, input rst_n, input cfg_we_i, input [9:0] cfg_addr_i,
  input [31:0] cfg_data_i, input valid_i, input [7:0] a_i, input [7:0] b_i,
  output reg [28:0] sum_o, output [30:0] mult_o, output [4:0] rshift_o,
  output [7:0] zp_o, input [7:0] code_i, output valid_o, output [7:0] y_o
);
  wire [57:0] ta, tb;
  npu_ew_wide_table u_a (
      .clk(clk), .we_i(cfg_we_i && cfg_addr_i[9:8] == 0),
      .addr_i(cfg_addr_i[7:0]), .data_i(cfg_data_i[28:0]),
      .indices_i({8'd0, a_i ^ 8'h80}), .values_o(ta));
  npu_ew_wide_table u_b (
      .clk(clk), .we_i(cfg_we_i && cfg_addr_i[9:8] == 1),
      .addr_i(cfg_addr_i[7:0]), .data_i(cfg_data_i[28:0]),
      .indices_i({8'd0, b_i ^ 8'h80}), .values_o(tb));
  always @(posedge clk) sum_o <= ta[28:0] + tb[28:0];

  npu_ew_quant_params u_params (
      .clk(clk), .we_i(cfg_we_i && cfg_addr_i[9]),
      .addr_i(cfg_addr_i[1:0]), .data_i(cfg_data_i),
      .mult_o(mult_o), .rshift_o(rshift_o), .zp_o(zp_o));

  npu_ew_delay #(.WIDTH(8), .STAGES(5)) align_code (
      .clk(clk), .data_i(code_i), .data_o(y_o));
  npu_ew_valid #(.STAGES(15)) u_valid (
      .clk(clk), .rst_n(rst_n), .valid_i(valid_i), .valid_o(valid_o));
endmodule
