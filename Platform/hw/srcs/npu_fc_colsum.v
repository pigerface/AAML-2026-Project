// kFcColSum state. The qualified V FC tap visits rows and lanes in order.
// vstart_i starts a fresh sum table; addr_i reads one signed sum next clock.
module npu_fc_colsum (
  input clk, rst_n, clear_i, vstart_i,
  input tap_i,
  input [8:0] tap_row_i, addr_i,
  input [6:0] tap_lane_i,
  input [7:0] tap_byte_i,
  output [14:0] sum_o
`ifdef NPU_TESTBENCH
  , input tb_we_i,
  input [8:0] tb_addr_i,
  input [14:0] tb_value_i,
  output [31:0] tb_rdata_o
`endif
);
  // FC drains all lanes of one row before starting the next. A register
  // carries the partial sum across tap gaps, so the RAM needs no RMW port.
  reg signed [14:0] partial_r;
  wire signed [14:0] prior = tap_lane_i == 0 ? 15'sd0 : partial_r;
  wire signed [14:0] total = prior + {{7{tap_byte_i[7]}}, tap_byte_i};
  (* ram_style = "block" *) reg [14:0] sums [0:511];
  reg [14:0] value_r;
  always @(posedge clk) begin
`ifdef NPU_TESTBENCH
    if (tb_we_i) sums[tb_addr_i] <= tb_value_i;
    else
`endif
    if (tap_i) begin
      partial_r <= total;
      sums[tap_row_i] <= total;
    end
    value_r <= sums[addr_i];
  end

  // A qualified FC start invalidates even the unwritten tail of an older,
  // longer FC. The 512 data words need neither a clear pass nor reset pins.
  reg [9:0] length_r;
  reg valid_r;
`ifdef NPU_TESTBENCH
  // Replay can restore sparse, out-of-order rows after RESET. A restored
  // row is visible to both the engine and the combinational testbench peek.
  reg [511:0] restored_r;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) restored_r <= 0;
    else if (vstart_i || clear_i) restored_r <= 0;
    else if (tb_we_i) restored_r[tb_addr_i] <= 1;
  end
  wire restored = restored_r[addr_i];
  wire [14:0] peek = sums[tb_addr_i];
  assign tb_rdata_o = ({1'b0, tb_addr_i} < length_r || restored_r[tb_addr_i]) ?
                      {{17{peek[14]}}, peek} : 32'd0;
`else
  wire restored = 1'b0;
`endif
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      length_r <= 0;
      valid_r <= 0;
    end else if (clear_i || vstart_i) begin
      length_r <= 0;
      valid_r <= 0;
    end else begin
      if (tap_i) length_r <= {1'b0, tap_row_i} + 10'd1;
      valid_r <= {1'b0, addr_i} < length_r || restored;
    end
  end
  assign sum_o = valid_r ? value_r : 15'd0;
endmodule
