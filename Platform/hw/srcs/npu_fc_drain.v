// npu_fc_drain: turns one row of lane accumulators into int8 outputs
// (requantization, output zero point and clamp).
//
// Purpose: when the MAC array snapshots a row, read its lanes one per cycle
// and compute, for lane l,
//   out = clamp(MBQM(snap[l] + bias) + out_zp, act_min, 127)
// exactly like TFLM's int8 FULLY_CONNECTED: the 26-bit
// accumulator is sign-extended, the 32-bit bias is added at the requant
// input, a positive shift is a left shift of that sum
// before the multiply, a negative one the rounding right shift of npu_mbqm.
//
// Interface:
//   snap_valid_i  one-cycle pulse from npu_mac_array_v2: snap_i (26 bits per
//                 lane), snap_bias_i and snap_flush_i hold a new row. A
//                 flush row (the op's first, see npu_mac_array_v2) is dropped.
//   lanes_i       lanes to drain, 1..LANES. Lane 0 is read in the pulse
//                 cycle, lane lanes_i - 1 lanes_i - 1 cycles later; the
//                 snapshot must not change before that (the NPU spaces row
//                 ends at least lanes_i cycles apart).
//   out_valid_o   out_byte_o is lane out_lane_o of the next row in order;
//                 out_last_o marks the row's last lane. LATENCY cycles after
//                 that lane was read.
// During PV, engine_pair_i selects two lanes on the snapshot edge. The PSum
// pair and ColSum arrive one edge later. Both corrected lanes reach their
// PV write registers at t+12. FC retains its one-lane, t+11 write timing.
// mult_i, shift_i, out_zp_i, act_min_i are NPU registers, stable during
// the op. Only the valid bits use rst_n.
module npu_fc_drain #(
  parameter LANES = 2
) (
  input                  clk,
  input                  rst_n,
  input                  abort_i,
  input                  engine_mode_i, pv_active_i,
  input                  context_i,
  input signed [23:0]    context_product_i,
  input [28:0]           add_sum_i,
  input [30:0]           add_mult_i,
  input [4:0]            add_rshift_i,
  input [7:0]            add_zp_i,
  input  [5:0]           engine_pair_i,
  input  [29:0]          pv_psums_i,
  input  [14:0]          pv_colsum_i,
  input  [7:0]           pv_zv_i,
  output [15:0]          pv_codes_o,
  output [51:0]          snap_pair_o,
  input                  snap_valid_i,
  input  [26*LANES-1:0]  snap_i,
  input  [31:0]          snap_bias_i,
  input                  snap_flush_i,
  input  [6:0]           lanes_i,
  input  [31:0]          mult_i,
  input  [31:0]          shift_i,
  input  [31:0]          out_zp_i,
  input  [31:0]          act_min_i,
  output reg             out_valid_o,
  output reg [7:0]       out_byte_o,
  output reg [6:0]       out_lane_o,
  output reg             out_last_o
);

  localparam MBQM_LATENCY = 7;
  // Group read (1), group select and bias (1), left shift (1), npu_mbqm (7),
  // offset and clamp (1).
  localparam DEPTH = 3 + MBQM_LATENCY;
  // ------------------------------------------------------------ reading
  // read_lane_r is the lane read this cycle. It is 0 between rows, so lane
  // 0 is read in the snap_valid_i cycle without a multiplexer in front of
  // the lane number (the snapshot may change lanes_i cycles later).
  reg        reading_r;
  reg  [6:0] read_lane_r;
  wire       read_now = (snap_valid_i && !snap_flush_i) || reading_r;
  wire       read_last = read_lane_r == lanes_i - 7'd1;
  wire [6:0] next_lane = (read_now && !read_last) ? read_lane_r + 7'd1
                                                  : 7'd0;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      reading_r <= 1'b0;
    end else begin
      reading_r <= !abort_i && read_now && !read_last;
    end
  end

  always @(posedge clk) begin
    read_lane_r <= abort_i ? 7'd0 : next_lane;
  end

  // FC visits lanes sequentially. PV visits pairs on the same snapshot
  // bus. Both read the same two interleaved mux trees. After selection
  // only 26 bits per side cross into arithmetic.
  wire [5:0] batch = engine_mode_i ? engine_pair_i : read_lane_r[6:1];
  wire [25:0] acc [0:1];
  assign snap_pair_o = {acc[1], acc[0]};  // QK consumes both dots at t+1.
  wire [31:0] sum [0:1];
  reg odd_d1_r;
  reg [31:0] bias_d1_r;
  wire signed [25:0] fc_acc = odd_d1_r ? acc[1] : acc[0];
  always @(posedge clk) begin
    odd_d1_r <= read_lane_r[0];
    bias_d1_r <= snap_bias_i;
  end

  wire [4:0] left = shift_i[31] ? 5'd0 : shift_i[4:0];
  wire [4:0] right = shift_i[31] ? -shift_i[4:0] : 5'd0;
  genvar side;
  generate for (side = 0; side < 2; side = side + 1) begin : g_side
    npu_snapshot_lane #(.LANES(LANES), .STRIDE(2), .SIDE(side)) sel (
      .clk(clk), .snap_i(snap_i), .batch_i(batch), .acc_o(acc[side])
    );
    wire use_fc = side == 0 && !engine_mode_i;
    npu_pv_sum correction (
      .clk(clk), .acc_i(use_fc ? fc_acc : acc[side]),
      .fc_mode_i(use_fc), .fc_bias_i(bias_d1_r), .colsum_i(pv_colsum_i),
      .psum_i(pv_psums_i[15*side +: 15]), .zv_i(pv_zv_i), .sum_o(sum[side])
    );
    // FC bypasses the PV correction stage and uses the first scaler.
    // The second scaler serves the scalar ADD during GATHER and residual
    // FC. A PV RUN owns both lanes until its last F write commits.
    wire use_add = side == 1 && !pv_active_i;
    wire [31:0] main_sum = side == 0 && context_i ?
        {{8{context_product_i[23]}}, context_product_i} : sum[side];
    npu_drain_scale scale (
      .clk(clk), .sum_i(use_add ? {{3{add_sum_i[28]}}, add_sum_i} : main_sum),
      .mult_i(use_add ? {1'b0, add_mult_i} : mult_i),
      .left_i(use_add ? 5'd0 : left), .right_i(use_add ? add_rshift_i : right),
      .out_zp_i(use_add ? {{24{add_zp_i[7]}}, add_zp_i} : out_zp_i),
      .act_min_i(use_fc ? act_min_i : -32'sd128), .code_o(pv_codes_o[8*side +: 8])
    );
  end endgenerate

  // --------------------------------------------------------- the pipe
  reg [DEPTH-1:0] valid_pipe;
  reg [6:0]       lane_pipe [0:DEPTH-1];
  reg [DEPTH-1:0] last_pipe;
  integer i;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_pipe  <= {DEPTH{1'b0}};
      out_valid_o <= 1'b0;
    end else if (abort_i) begin
      valid_pipe  <= {DEPTH{1'b0}};
      out_valid_o <= 1'b0;
    end else begin
      valid_pipe  <= {valid_pipe[DEPTH-2:0], read_now};
      out_valid_o <= valid_pipe[DEPTH-1];
    end
  end

  always @(posedge clk) begin
    lane_pipe[0] <= read_lane_r;
    last_pipe    <= {last_pipe[DEPTH-2:0], read_last};
    for (i = 1; i < DEPTH; i = i + 1) lane_pipe[i] <= lane_pipe[i-1];
    out_lane_o <= lane_pipe[DEPTH-1];
    out_last_o <= last_pipe[DEPTH-1];
  end

  always @(posedge clk) begin
    out_byte_o <= pv_codes_o[7:0];
  end

endmodule
