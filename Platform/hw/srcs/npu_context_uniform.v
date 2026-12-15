// Broadcast one context byte per V column. The synchronous ColSum port and
// the first FC drain scaler are exclusively owned for the duration of RUN.
// c0 read address, c1 center, c2 multiply, c3 shift, c4..10 MBQM,
// c11 register byte, c12 group load, c13 word load, c14 store commit.
module npu_context_uniform (
  input clk, rst_n, start_i, abort_i,
  input [10:0] dst_i,
  input signed [7:0] zv_i,
  input [7:0] weight_i,
  input signed [14:0] colsum_i,
  input [7:0] scaled_i,
  output [8:0] read_addr_o,
  output signed [23:0] product_o,
  output write_o,
  output [10:0] write_col_o,
  output [7:0] write_byte_o,
  output done_o
);
  reg issuing_r;
  reg [8:0] read_col_r;
  reg [10:0] write_col_r;
  reg [11:0] valid_r;
  reg [2:0] finish_r;
  reg signed [15:0] zero_sum_r, centered_r;
  reg signed [23:0] product_r;
  reg [7:0] byte_r;

  always @(posedge clk) begin
    zero_sum_r <= 16'sd125 * zv_i;
    centered_r <= $signed({colsum_i[14], colsum_i}) - zero_sum_r;
    product_r <= centered_r * $signed({1'b0, weight_i});
    byte_r <= scaled_i;
    if (start_i) begin
      read_col_r <= 0;
      write_col_r <= dst_i;
    end else begin
      if (issuing_r) read_col_r <= read_col_r + 1'b1;
      if (write_o) write_col_r <= write_col_r + 1'b1;
    end
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      issuing_r <= 0;
      valid_r <= 0;
      finish_r <= 0;
    end else if (abort_i) begin
      issuing_r <= 0;
      valid_r <= 0;
      finish_r <= 0;
    end else begin
      issuing_r <= start_i || (issuing_r && !(&read_col_r));
      valid_r <= {valid_r[10:0], issuing_r};
      finish_r <= {finish_r[1:0], write_o && !valid_r[10]};
    end
  end

  assign read_addr_o = issuing_r ? read_col_r : 9'd0;
  assign product_o = product_r;
  assign write_o = valid_r[11];
  assign write_col_o = write_o ? write_col_r : 11'd0;
  assign write_byte_o = write_o ? byte_r : 8'd0;
  assign done_o = finish_r[2];
endmodule
