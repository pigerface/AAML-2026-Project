// npu_mbqm: TFLM's MultiplyByQuantizedMultiplier for a right shift, double
// rounding (the template does not set TFLITE_SINGLE_ROUNDING).
//
//   hm = SaturatingRoundingDoublingHighMul(x, m) = (x * m + 2^30) >>> 31
//   y  = RoundingDivideByPOT(hm, e)
//      = (hm + 2^(e-1) - (hm < 0)) >>> e   for e > 0, hm for e = 0
// m >= 0, so the saturating case of SRDHM never happens. A left shift
// (TFLM shift > 0) is the caller's job: it shifts x before this unit, as
// TFLM does (npu_fc_drain.v).
//
// The DSP-saving form (415 LUT + 2 DSP at 32 bits in synthesis;
// 224,885 cases against the real TFLM function, 0 wrong):
//   x = xh * 2^24 + xl   (xl = x[23:0] unsigned, fits the 25-bit A port)
//   m = mh * 2^17 + ml   (ml = m[16:0], mh = m[30:17])
//   DSP 1: a  = xl * ml
//   DSP 2: s  = xl * mh + (a >> 17)      (the DSP48E1 17-bit cascade shift)
//   LUT:   c  = xh * m                   (8 x 31 bits)
//   x * m + 2^30 = 2^17 * (s + c * 2^7 + 2^13) + a[16:0], and a[16:0] < 2^17
//   never carries into bit 31, so hm = (s + c * 2^7 + 2^13) >>> 14.
//
// Interface: x_i is signed 32 bits, mult_i[30:0] is m (bit 31 must be 0),
// rshift_i is e (0..31). Latency 7: y_o is valid 7 cycles after x_i.
// mult_i and rshift_i must be stable for the whole op (they are NPU
// registers), so they are not pipelined. No reset: datapath only.
module npu_mbqm (
  input         clk,
  input  [31:0] x_i,
  input  [31:0] mult_i,
  input  [4:0]  rshift_i,
  output [31:0] y_o
);

  // Width of hm and hm + rounding term: |hm| < 2^31 and the term is at most
  // 2^30, so 33 bits suffice; 34 keeps one spare sign bit.
  localparam HW = 34;

  // Stage 1: input registers. DSP 1 and DSP 2 each get their own copy of
  // x, kept in fabric. With one shared x register, Vivado 2024.1 in-context
  // synthesis of the SoC fed DSP 2 through the A cascade with AREG = 0
  // while the cascade came from DSP 1's first A register: DSP 2's product
  // arrived 2 cycles early and the board read bias-only outputs.
  // Out-of-context synthesis and every simulation of the RTL were
  // right, so only a routed-netlist simulation shows it. Two kept copies
  // leave nothing to cascade.
  (* dont_touch = "true" *) reg [23:0] xl1_r;   // DSP 1 A input
  (* dont_touch = "true" *) reg [23:0] xl2_r;   // DSP 2 A input
  reg signed [7:0]  xh_r;
  reg        [30:0] m_r;
  always @(posedge clk) begin
    xl1_r <= x_i[23:0];
    xl2_r <= x_i[23:0];
    xh_r  <= x_i[31:24];
    m_r   <= mult_i[30:0];
  end

  // Stages 2-5: hm.
  wire signed [7:0]  xh = xh_r;
  reg         [40:0] a2_r;   // xl * ml   (DSP 1, MREG)
  reg         [37:0] b2_r;   // xl * mh   (DSP 2, MREG)
  (* use_dsp = "no" *) reg signed [39:0] c2_r;
  reg         [40:0] a3_r;   // DSP 1, PREG
  reg         [37:0] b3_r;
  reg  signed [39:0] c3_r;
  reg         [38:0] s4_r;   // DSP 2, PREG: xl * mh + (a >> 17)
  reg  signed [39:0] c4_r;
  reg  signed [47:0] s5_r;
  always @(posedge clk) begin
    a2_r <= xl1_r * m_r[16:0];
    b2_r <= xl2_r * m_r[30:17];
    c2_r <= xh * $signed({1'b0, m_r});
    a3_r <= a2_r;
    b3_r <= b2_r;
    c3_r <= c2_r;
    s4_r <= {1'b0, b3_r} + {15'd0, a3_r[40:17]};
    c4_r <= c3_r;
    s5_r <= $signed({9'd0, s4_r}) + $signed({{1{c4_r[39]}}, c4_r, 7'd0}) +
            48'sd8192;
  end
  wire signed [HW-1:0] hm = s5_r[HW+13:14];

  // Stage 6: the RoundingDivideByPOT term. Stage 7: the arithmetic shift.
  wire signed [HW-1:0] half =
      (rshift_i == 5'd0) ? {HW{1'b0}}
                         : ({{(HW-1){1'b0}}, 1'b1} << (rshift_i - 5'd1));
  wire signed [HW-1:0] round_term =
      half - {{(HW-1){1'b0}}, (rshift_i != 5'd0) && hm[HW-1]};
  reg signed [HW-1:0] t6_r;
  reg signed [HW-1:0] y7_r;
  always @(posedge clk) begin
    t6_r <= hm + round_term;
    y7_r <= t6_r >>> rshift_i;
  end
  assign y_o = y7_r[31:0];

endmodule

// The full-DSP product for the engine requantizers. One signed X_BITS
// operand and one nonnegative 31-bit multiplier per edge. The caller holds
// rshift_i stable through drain. Same seven-edge latency as npu_mbqm.
module npu_mbqm_dsp #(parameter X_BITS = 32) (
  input clk,
  input signed [X_BITS-1:0] x_i,
  input [31:0] mult_i,
  input [4:0] rshift_i,
  output [31:0] y_o
);
  reg signed [X_BITS-1:0] x1;
  reg signed [31:0] m1;
  (* use_dsp = "yes" *) reg signed [X_BITS+30:0] product2;
  reg signed [X_BITS+30:0] product3, product4;
  reg signed [X_BITS-1:0] high5;
  always @(posedge clk) begin
    x1 <= x_i;
    m1 <= {1'b0, mult_i[30:0]};
    product2 <= x1 * m1;
    product3 <= product2;
    product4 <= product3;
    // Dropping 31 bits after adding 2^30 only carries product bit 30.
    high5 <= product4[X_BITS+30:31] + {{(X_BITS-1){1'b0}}, product4[30]};
  end

  // Round ties away from zero in the second division. The signed sum
  // fits 33 bits even for the largest positive x and a shift of 31.
  localparam HW = 33;
  wire signed [HW-1:0] half =
      rshift_i == 0 ? 33'sd0 : 33'sd1 <<< (rshift_i - 5'd1);
  wire signed [HW-1:0] round_term =
      half - {{(HW-1){1'b0}}, (rshift_i != 0) && high5[X_BITS-1]};
  wire signed [HW-1:0] high = {{(HW-X_BITS){high5[X_BITS-1]}}, high5};
  reg signed [HW-1:0] rounded6, result7;
  always @(posedge clk) begin
    rounded6 <= high + round_term;
    result7 <= rounded6 >>> rshift_i;
  end
  assign y_o = result7[31:0];
endmodule
