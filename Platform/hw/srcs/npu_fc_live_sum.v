`timescale 1ns / 1ps
// npu_fc_live_sum: the live weight-sum bias term of kFcLiveSumW
// for the sparse FFN output FC.
//
// Purpose
//   With kFcLiveSumW a row's bias is BiasAddr[r] + InOff * (the sum of the
//   weights the row actually sent to the MAC array), instead of a bias that
//   Prepare folded over every weight. A sparse FC skips dead beats, so only
//   this form is exact: sum (x - zp) w = sum x w + InOff sum w holds for the
//   beats that were read. This module computes
//     corr = InOff * sum of the 4 weight bytes of every beat of the row
//   and holds it while the drain requantizes that row; the NPU adds it to
//   the row's raw bias (the snapshot tag). It is 0 for every other op.
//
// Interface
//   start_i      the start cycle of every RUN; enable_i (kOpFc with
//                kFcLiveSumW) and in_off_i are sampled with it. InOff is
//                used as a 9-bit signed value (-256..255): an FC's input
//                offset is minus an int8 zero point, -127..128. The model
//                uses all 32 bits, so the firmware sets kFcLiveSumW only
//                inside this range (npu_plan.cc, SparseFfnOut).
//   abort_i      the watchdog or RESET (the NPU's flush): the beats in the
//                pipeline are dropped, so none reaches the next RUN's rows.
//   beat_valid_i, beat_last_i, beat_w_i
//                a beat the FC consumer sends to the MAC array (not the
//                op's flush beat), in its issue cycle t; last ends a row.
//   corr_o       the row's term, from cycle t + 8 of the row's last beat
//                (when npu_mac_array_v2 shows the row's snapshot) until the
//                next row's t + 8.
//
// Cycle by cycle, for the last beat of a row issued in cycle t:
//   t + 1  w1_r: the beat                     (the MAC array's w stage)
//   t + 2  sum2_r = w0 + w1 + w2 + w3         (10 bits signed)
//   t + 3  lo3_r + hi3_r = InOff * sum2_r      (radix-4 digits, no DSP)
//   t + 4  row_r = acc_r + lo3_r + hi3_r, acc_r = 0 (the row is complete)
//   t + 8  corr_o = row_r                     (with the MAC snapshot)
//   The snapshot is issue + 2 (the NPU's d1/d2 stages) + 6
//   (npu_mac_array_v2), hence the 4-cycle delay of the row-end pulse.
//   row_r must hold until t + 7, so the next row's last beat may come no
//   earlier than t + 4: the NPU spaces row ends at least MIN_ROW_GAP = 4
//   cycles apart when kFcLiveSumW is on (normally they are Lanes >= 4).
//
// Range: |sum2| <= 512, |InOff| <= 256, 512 beats a row:
//   |acc| <= 512 * 512 * 256 = 2^26, so 28 bits are enough.
//
// Only the valid / row-end pulses use rst_n.
module npu_fc_live_sum (
  input             clk,
  input             rst_n,

  input             start_i,
  input             abort_i,
  input             enable_i,
  input      [31:0] in_off_i,

  input             beat_valid_i,
  input             beat_last_i,
  input      [31:0] beat_w_i,

  output     [31:0] corr_o
);

  localparam ACC_W = 28;

  reg enable_r;
  reg signed [8:0] in_off_r;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) enable_r <= 1'b0;
    else if (start_i) enable_r <= enable_i;
  end

  // in_off3_r follows one cycle later; the first beat of a RUN comes
  // several cycles after its start (the AXI read).
  always @(posedge clk) begin
    if (start_i) in_off_r <= in_off_i[8:0];
  end

  // -------------------------------------------------------- the pipeline
  reg        v1_r, v2_r, v3_r;          // A beat in this stage.
  reg        l1_r, l2_r, l3_r;          // ... and it ends its row.
  reg [3:0]  end_r;                     // Row ends at t + 4 .. t + 7.
  reg [31:0] w1_r;
  reg signed [9:0]          sum2_r;
  reg signed [18:0]         lo3_r;      // sum2 bits 0-5 times InOff
  reg signed [18:0]         hi3_r;      // sum2 bits 6-9 times InOff
  reg signed [10:0]         in_off3_r;  // 3 * InOff
  reg signed [ACC_W-1:0]    acc_r;      // The open row's sum so far.
  reg signed [ACC_W-1:0]    row_r;      // The last complete row.
  reg signed [ACC_W-1:0]    corr_r;     // The row the drain works on.
  wire signed [ACC_W-1:0]   prod_wide =
      {{(ACC_W-19){lo3_r[18]}}, lo3_r} + {{(ACC_W-19){hi3_r[18]}}, hi3_r};

  // The product InOff * sum2 without a multiplier (0 DSP), one
  // radix-4 digit of sum2 at a time: digit d (0..3) picks 0, InOff,
  // 2 InOff or 3 InOff, shifted by its position. sum2 is signed, so its top
  // two bits are a signed digit (-2..1): bit 9 weighs -512.
  wire signed [18:0] in_off1 = {{10{in_off_r[8]}}, in_off_r};
  wire signed [18:0] in_off3 = {{8{in_off3_r[10]}}, in_off3_r};

  function signed [18:0] digit_times(input [1:0] digit,
                                     input signed [18:0] one,
                                     input signed [18:0] three);
    case (digit)
      2'd0: digit_times = 19'sd0;
      2'd1: digit_times = one;
      2'd2: digit_times = one <<< 1;
      default: digit_times = three;
    endcase
  endfunction

  wire signed [18:0] lo_terms =
      digit_times(sum2_r[1:0], in_off1, in_off3) +
      (digit_times(sum2_r[3:2], in_off1, in_off3) <<< 2) +
      (digit_times(sum2_r[5:4], in_off1, in_off3) <<< 4);
  wire signed [18:0] hi_terms =
      (digit_times(sum2_r[7:6], in_off1, in_off3) <<< 6) +
      (sum2_r[8] ? in_off1 <<< 8 : 19'sd0) -
      (sum2_r[9] ? in_off1 <<< 9 : 19'sd0);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      v1_r  <= 1'b0;
      v2_r  <= 1'b0;
      v3_r  <= 1'b0;
      end_r <= 4'd0;
    end else if (abort_i) begin
      v1_r  <= 1'b0;
      v2_r  <= 1'b0;
      v3_r  <= 1'b0;
      end_r <= 4'd0;
    end else begin
      v1_r  <= enable_r && beat_valid_i && !start_i;
      v2_r  <= v1_r;
      v3_r  <= v2_r;
      end_r <= {end_r[2:0], v3_r && l3_r};
    end
  end

  always @(posedge clk) begin
    l1_r <= beat_last_i;
    l2_r <= l1_r;
    l3_r <= l2_r;
    w1_r <= beat_w_i;
    sum2_r <= $signed({{2{w1_r[7]}}, w1_r[7:0]}) +
              $signed({{2{w1_r[15]}}, w1_r[15:8]}) +
              $signed({{2{w1_r[23]}}, w1_r[23:16]}) +
              $signed({{2{w1_r[31]}}, w1_r[31:24]});
    in_off3_r <= {{2{in_off_r[8]}}, in_off_r} +
                 {in_off_r[8], in_off_r, 1'b0};
    lo3_r <= lo_terms;
    hi3_r <= hi_terms;
    if (start_i) begin
      acc_r  <= {ACC_W{1'b0}};
      corr_r <= {ACC_W{1'b0}};
    end else begin
      if (v3_r) begin
        if (l3_r) begin
          row_r <= acc_r + prod_wide;
          acc_r <= {ACC_W{1'b0}};
        end else begin
          acc_r <= acc_r + prod_wide;
        end
      end
      if (end_r[3]) corr_r <= row_r;
    end
  end

  assign corr_o = {{(32-ACC_W){corr_r[ACC_W-1]}}, corr_r};

endmodule
