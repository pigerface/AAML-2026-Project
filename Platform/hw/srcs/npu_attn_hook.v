// Persistent attention state shared by the FC drain, QK and PV.
// Flags[2:1] independently qualify the Q and V sums of raw FC bytes.
// QK reads a Q pair combinationally; PV reads a P pair and V sum at t+1.
module npu_attn_hook (
  input                  clk,
  input                  rst_n,
  input                  reset_all_i,
  input                  fc_start_i,
  input      [32*18-1:0] regs_i,
  input                  tap_valid_i,
  input      [7:0]       tap_byte_i,
  input      [6:0]       tap_lane_i,
  input      [11:0]      tap_row_i,
  input      [127:0]     qk_req_i,
  output     [127:0]     qk_rsp_o,
  input      [127:0]     pv_req_i,
  output     [127:0]     pv_rsp_o
`ifdef NPU_TESTBENCH
  ,
  input                  tb_we_i,
  input      [2:0]       tb_kind_i,
  input      [11:0]      tb_i_i,
  input      [2:0]       tb_j_i,
  input      [31:0]      tb_value_i,
  output     [31:0]      tb_rdata_o
`endif
);

  wire qflag = regs_i[32*12+2];
  wire vflag = regs_i[32*12+1];
  wire [27:0] qsum;
  wire [29:0] psum;
  wire [14:0] colsum;

  npu_attn_state u_state (
    .clk(clk), .rst_n(rst_n), .clear_i(reset_all_i),
    .qstart_i(fc_start_i && qflag), .tap_i(tap_valid_i && qflag),
    .tap_lane_i(tap_lane_i), .tap_row_i(tap_row_i[8:0]), .tap_byte_i(tap_byte_i),
    .qaddr_i(qk_req_i[8:0]), .qsum_o(qsum), .pwe_i(qk_req_i[10:9]),
    .paddr_i(qk_req_i[19:11]), .pdata_i(qk_req_i[49:20]),
    .pread_i(pv_req_i[8:0]), .psum_o(psum)
  );

`ifdef NPU_TESTBENCH
  wire [31:0] tb_colsum;
`endif
  npu_fc_colsum u_colsum (
    .clk(clk), .rst_n(rst_n), .clear_i(reset_all_i),
    .vstart_i(fc_start_i && vflag), .tap_i(tap_valid_i && vflag),
    .tap_lane_i(tap_lane_i), .tap_row_i(tap_row_i[8:0]), .tap_byte_i(tap_byte_i),
    .addr_i(pv_req_i[17:9]), .sum_o(colsum)
`ifdef NPU_TESTBENCH
    , .tb_we_i(tb_we_i && tb_kind_i == 1), .tb_addr_i(tb_i_i[8:0]),
    .tb_value_i(tb_value_i[14:0]), .tb_rdata_o(tb_colsum)
`endif
  );
  assign qk_rsp_o = {100'd0, qsum};
  assign pv_rsp_o = {83'd0, colsum, psum};
`ifdef NPU_TESTBENCH
  // Simulation deposits touch the physical RAM only while the NPU is idle.
  // Use the falling edge, between native rising-edge writes. Zero any
  // formerly invalid pairs made visible by a sparse, out-of-order restore.
  wire [5:0] tb_pair = tb_i_i[6:1];
  wire [8:0] tb_addr = {tb_j_i, tb_pair};
  wire [31:0] tb_sum [0:1];
  genvar side;
  generate for (side = 0; side < 2; side = side + 1) begin : g_restore
    wire [6:0] q_length = u_state.g_side[side].q_valid[tb_j_i]
        ? {1'b0, u_state.g_side[side].q_last[tb_j_i]} + 7'd1 : 7'd0;
    wire [6:0] p_length = u_state.g_side[side].p_valid[tb_j_i]
        ? {1'b0, u_state.g_side[side].p_last[tb_j_i]} + 7'd1 : 7'd0;
    wire signed [13:0] q = u_state.g_side[side].qmem[tb_addr];
    wire [14:0] p = u_state.g_side[side].pmem[tb_addr];
    assign tb_sum[side] =
        tb_kind_i == 2 && {1'b0, tb_pair} < q_length ? {{18{q[13]}}, q} :
        tb_kind_i == 4 && {1'b0, tb_pair} < p_length ? {17'd0, p} : 0;
    integer pair;
    always @(negedge clk) begin
      if (tb_we_i && tb_i_i[0] == side && tb_kind_i == 2) begin
        for (pair = {25'd0, q_length}; pair < tb_pair; pair = pair + 1)
          u_state.g_side[side].qmem[64*tb_j_i + pair] = 0;
        u_state.g_side[side].qmem[tb_addr] = tb_value_i[13:0];
        if ({1'b0, tb_pair} >= q_length) begin
          u_state.g_side[side].q_valid[tb_j_i] = 1;
          u_state.g_side[side].q_last[tb_j_i] = tb_pair;
        end
      end
      if (tb_we_i && tb_i_i[0] == side && tb_kind_i == 4) begin
        for (pair = {25'd0, p_length}; pair < tb_pair; pair = pair + 1)
          u_state.g_side[side].pmem[64*tb_j_i + pair] = 0;
        u_state.g_side[side].pmem[tb_addr] = tb_value_i[14:0];
        if ({1'b0, tb_pair} >= p_length) begin
          u_state.g_side[side].p_valid[tb_j_i] = 1;
          u_state.g_side[side].p_last[tb_j_i] = tb_pair;
        end
      end
    end
  end endgenerate
  assign tb_rdata_o = tb_kind_i == 1 ? tb_colsum : tb_sum[tb_i_i[0]];
`endif
endmodule
