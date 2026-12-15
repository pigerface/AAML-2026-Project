// npu_lane_sum: the cross-op lane sum, one per token, kept from one RUN
// to the next.
//
// Purpose: the residual FC (kFcResidual) and GATHER
// add every byte they write for token l into sum[l]; the LayerNorm that
// follows reads sum[l] for its MEAN. RESET clears all of them.
//
// Interface:
//   reset_all_i  the RESET instruction: every sum reads 0 afterwards.
//   we_i         sum[lane_i] <= (clear_i ? 0 : sum[lane_i]) + addend_i at
//                this edge. One write a cycle; a write may follow a write
//                to the same lane in the next cycle. A writer sets clear_i
//                on its first write of each lane in an op (the op starts
//                the sum from 0).
//   rd_lane_i    sum[rd_lane_i] is in rd_sum_o one cycle later (sign
//                extended to 32 bits).
// The sum of 512 int8 values needs 18 bits; the store keeps 20.
//
// Layout: the sums are a 128 x 20 LUT RAM (one write port that is read for
// the read-modify-write, one read port for rd_lane_i). RESET cannot clear
// a LUT RAM in one cycle, so a valid bit per lane (flip-flops) says whether
// a sum was written since the last RESET; an invalid sum reads as 0.
module npu_lane_sum (
  input             clk,
  input             rst_n,
  input             reset_all_i,
  input             we_i,
  input      [6:0]  lane_i,
  input      [19:0] addend_i,
  input             clear_i,
  input      [6:0]  rd_lane_i,
  output reg [31:0] rd_sum_o
`ifdef NPU_TESTBENCH
  ,
  // The testbench backdoor (never synthesized): write sum[tb_lane_i] =
  // tb_value_i at the edge; tb_rdata_o is sum[tb_lane_i] now.
  input             tb_we_i,
  input      [6:0]  tb_lane_i,
  input      [31:0] tb_value_i,
  output     [31:0] tb_rdata_o
`endif
);

  reg [19:0]  sum_mem [0:127];
  reg [127:0] valid_r;

`ifdef NPU_TESTBENCH
  wire        bd_we = tb_we_i;
  wire [6:0]  bd_lane = tb_lane_i;
  wire [19:0] bd_value = tb_value_i[19:0];
  assign tb_rdata_o = {{12{sum_mem[tb_lane_i][19]}}, sum_mem[tb_lane_i]} &
                      {32{valid_r[tb_lane_i]}};
`else
  wire        bd_we = 1'b0;
  wire [6:0]  bd_lane = 7'd0;
  wire [19:0] bd_value = 20'd0;
`endif

  wire [19:0] old_sum = valid_r[lane_i] ? sum_mem[lane_i] : 20'd0;
  wire [19:0] new_sum = (clear_i ? 20'd0 : old_sum) + addend_i;

  always @(posedge clk) begin
    if (bd_we) begin
      sum_mem[bd_lane] <= bd_value;
    end else if (we_i) begin
      sum_mem[lane_i] <= new_sum;
    end
  end

  // The valid bits are cleared by an instruction, so they are handshake-like
  // state: reset with rst_n too.
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_r <= 128'd0;
    end else if (reset_all_i) begin
      valid_r <= 128'd0;
    end else if (bd_we) begin
      valid_r[bd_lane] <= 1'b1;
    end else if (we_i) begin
      valid_r[lane_i] <= 1'b1;
    end
  end

  always @(posedge clk) begin
    rd_sum_o <= valid_r[rd_lane_i]
                ? {{12{sum_mem[rd_lane_i][19]}}, sum_mem[rd_lane_i]}
                : 32'd0;
  end

endmodule
