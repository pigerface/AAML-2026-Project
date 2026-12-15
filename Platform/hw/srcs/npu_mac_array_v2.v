// Four signed byte products per lane per beat. Each pair shares a three-DSP
// multiply-add chain across slots 0..2. Slot 3 seeds the first post-adder.
// The 17-bit low field keeps the two lanes independent through all three DSPs.
// Every intermediate low field stays in [511, 131071]: no borrow or carry.
//
// Pins and timing match the earlier MAC array. w_i arrives one clock before the
// bank-major x_i. A valid last beat updates the held snapshot and tag at c+6.
// A flush beat starts each operation. Only the valid/last pipeline is reset.
module npu_mac_array_v2 #(
  parameter LANES = 2,
  parameter GROUP = 8,
  parameter TAG_W = 33
) (
  input                   clk,
  input                   rst_n,
  input  [31:0]           w_i,
  input  [32*LANES-1:0]   x_i,
  input                   abort_i,  // Cancel pending beats and snapshots.
  input                   valid_i,
  input                   last_i,
  input  [TAG_W-1:0]      tag_i,
  output reg              snap_valid_o,
  output reg [TAG_W-1:0]  snap_tag_o,
  output [26*LANES-1:0]   snap_o
);
  reg [3:0] valid_pipe;
  reg [4:0] last_pipe;
  reg [TAG_W-1:0] tag_pipe [0:4];
  integer i;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_pipe <= 0;
      last_pipe <= 0;
      snap_valid_o <= 0;
    end else if (abort_i) begin
      valid_pipe <= 0;
      last_pipe <= 0;
      snap_valid_o <= 0;
    end else begin
      valid_pipe <= {valid_pipe[2:0], valid_i};
      last_pipe <= {last_pipe[3:0], valid_i && last_i};
      snap_valid_o <= last_pipe[4];
    end
  end

  always @(posedge clk) begin
    tag_pipe[0] <= tag_i;
    for (i = 1; i < 5; i = i + 1) tag_pipe[i] <= tag_pipe[i-1];
    if (last_pipe[4]) snap_tag_o <= tag_pipe[4];
  end

  // The packed low activation is x+128. All pairs use the same
  // cancellation of the three 128*w terms. Bias by 65535 so even
  // four (-128)*(-128) products fit in the unsigned low field.
  // One shared register at c+1; each group copies it at c+2 below,
  // so the long net into a group carries no logic.
  wire signed [9:0] weight_sum = $signed({{2{w_i[7]}}, w_i[7:0]}) +
                                 $signed({{2{w_i[15]}}, w_i[15:8]}) +
                                 $signed({{2{w_i[23]}}, w_i[23:16]});
  reg [16:0] shared_bias;
  always @(posedge clk) shared_bias <= 17'd65535 - {weight_sum, 7'b0};

  genvar g, pair_idx, slot, half;
  generate
    for (g = 0; g*GROUP < LANES; g = g + 1) begin : g_group
      localparam FIRST = g*GROUP;
      localparam COUNT = FIRST + GROUP > LANES ? LANES - FIRST : GROUP;
      (* dont_touch = "true" *) reg [31:0] weights;
      (* dont_touch = "true" *) reg update, finish;
      wire signed [7:0] next_w3 = w_i[31:24];
      (* dont_touch = "true" *) reg signed [9:0] triple;
      (* dont_touch = "true" *) reg signed [8:0] neg_w3;
      // dont_touch keeps one copy per group: a merged copy spans the chip.
      (* dont_touch = "true" *) reg [16:0] low_bias;

      always @(posedge clk) begin
        weights <= w_i;
        triple <= {next_w3[7], next_w3, 1'b0} + {{2{next_w3[7]}}, next_w3};
        neg_w3 <= -$signed({next_w3[7], next_w3});
        low_bias <= shared_bias;
        update <= valid_pipe[3];
        finish <= last_pipe[3];
      end

      for (pair_idx = 0; pair_idx < COUNT; pair_idx = pair_idx + 2) begin : g_pair
        localparam LO = FIRST + pair_idx;
        localparam TWO = pair_idx + 1 < COUNT;
        wire [16:0] seed_lo;
        wire [16:0] seed_hi;
        npu_mac_v2_slot3 u_low (
            .clk(clk), .x_i(x_i[8*(3*LANES + LO) +: 8]), .w_i(weights[31:24]),
            .triple_i(triple), .negative_i(neg_w3), .bias_i(low_bias),
            .field_o(seed_lo));
        if (TWO) begin : g_high_seed
          npu_mac_v2_slot3 u_high (
              .clk(clk), .x_i(x_i[8*(3*LANES + LO + 1) +: 8]), .w_i(weights[31:24]),
              .triple_i(triple), .negative_i(neg_w3), .bias_i(17'd0),
              .field_o(seed_hi));
        end else begin : g_single
          assign seed_hi = 0;
        end
        wire [47:0] seed = {{14{seed_hi[16]}}, seed_hi, seed_lo};

        // After c+3, c+4, c+5: add slots 0, 1, 2 in successive DSPs.
        // Delay both operands with their slot. Consecutive beats occupy
        // different stages of the chain, so even one-beat rows can abut.
        wire [47:0] subtotal [0:3];
        assign subtotal[0] = seed;
        for (slot = 0; slot < 3; slot = slot + 1) begin : g_slot
          wire [7:0] lo = x_i[8*(slot*LANES + LO) +: 8];
          wire [7:0] hi;
          if (TWO) begin : g_two_lanes
            assign hi = x_i[8*(slot*LANES + LO + 1) +: 8];
          end else begin : g_one_lane
            assign hi = 0;
          end
          wire [24:0] operands = {hi, 9'b0, ~lo[7], lo[6:0]};
          // dont_touch keeps each DSP's weight registers private, so Vivado
          // cannot chain them through BCOUT->BCIN; that cascade missed hold.
          (* dont_touch = "true" *)
          npu_mac_v2_madd #(.DELAY(slot)) u_mac (
              .clk(clk), .x_i(operands), .w_i(weights[8*slot +: 8]),
              .add_i(subtotal[slot]), .sum_o(subtotal[slot+1]));
        end

        for (half = 0; half < (TWO ? 2 : 1); half = half + 1) begin : g_lane
          reg signed [25:0] acc, snapshot;
          wire signed [25:0] sum;
          if (half == 0) begin : g_low_sum
            // enc = 65535 + dot. Flipping its low 16 bits represents
            // -dot in signed 17 bits, including -65536. One subtractor.
            wire signed [16:0] neg_dot = {subtotal[3][16], ~subtotal[3][15:0]};
            assign sum = acc - {{9{neg_dot[16]}}, neg_dot};
          end else begin : g_high_sum
            wire signed [17:0] dot = subtotal[3][34:17];
            assign sum = acc + {{8{dot[17]}}, dot};
          end
          // c+6: commit the row or keep accumulating modulo 2^26.
          always @(posedge clk) begin
            if (finish) acc <= 26'sd0;
            else if (update) acc <= sum;
            if (finish) snapshot <= sum;
          end
          assign snap_o[26*(LO+half) +: 26] = snapshot;
        end
      end
    end
  endgenerate
endmodule

// Fourth slot: two pipeline stages implement x*w+bias in fabric. Weights
// change each beat but every lane can select from the same signed multiples.
(* use_dsp = "no" *) module npu_mac_v2_slot3 (
  input clk,
  input [7:0] x_i,
  input signed [7:0] w_i,
  input signed [9:0] triple_i,
  input signed [8:0] negative_i,
  input [16:0] bias_i,  // Aligned with the nibble products at c+1.
  output reg [16:0] field_o
);
  // Each pair of bits selects one group-wide multiple. The top
  // digit contributes 0, w, -2w, -w; the lower digits use 0, w, 2w, 3w.
  function signed [11:0] multiple;
    input [1:0] digit;
    input signed [9:0] one, two, three;
    reg signed [9:0] selected;
    begin
      case (digit)
        2'd0: selected = 0;
        2'd1: selected = one;
        2'd2: selected = two;
        2'd3: selected = three;
      endcase
      multiple = {{2{selected[9]}}, selected};
    end
  endfunction

  wire [9:0] one = {{2{w_i[7]}}, w_i};
  wire [9:0] two = {w_i[7], w_i, 1'b0};
  reg [11:0] lower, upper;
  always @(posedge clk) begin
    // c+1: low unsigned nibble and high signed nibble, each times w.
    lower <= multiple(x_i[1:0], one, two, triple_i) +
             (multiple(x_i[3:2], one, two, triple_i) << 2);
    upper <= multiple(x_i[5:4], one, two, triple_i) +
             (multiple(x_i[7:6], one, {negative_i, 1'b0},
                       {negative_i[8], negative_i}) << 2);
    // c+2: assemble the field used at the head of the DSP chain.
    field_o <= {{5{lower[11]}}, lower} + {upper[11], upper, 4'b0} + bias_i;
  end
endmodule

// One signed 25x8 multiply followed by a 48-bit DSP post-add. DELAY is the
// slot index; the addend comes from the preceding registered stage.
module npu_mac_v2_madd #(parameter DELAY = 0) (
  input clk,
  input signed [24:0] x_i,
  input signed [7:0] w_i,
  input signed [47:0] add_i,
  (* use_dsp = "yes" *) output reg signed [47:0] sum_o
);
  reg signed [24:0] x [0:DELAY];
  reg signed [7:0] w [0:DELAY];
  reg signed [32:0] product;
  integer i;
  always @(posedge clk) begin
    x[0] <= x_i;
    w[0] <= w_i;
    for (i = 1; i <= DELAY; i = i + 1) begin
      x[i] <= x[i-1];
      w[i] <= w[i-1];
    end
    product <= x[DELAY] * w[DELAY];
    sum_o <= {{15{product[32]}}, product} + add_i;
  end
endmodule
