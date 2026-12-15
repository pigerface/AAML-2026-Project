// npu_word_store: one whole-word activation store, LANES lanes x 512 words
// of int8.
//
// Purpose: each bank of F and S1. Unlike npu_lane_store
// there is no write enable per lane: a write always writes all lanes of one
// word. Lanes are packed 9 per RAM (9 x 8 = 72 bits, the parity bits used
// as data), so 125 lanes need ceil(1000 / 72) = 14 RAMB36 instead of the 16
// that a per-lane write enable costs (out-of-context synthesis: 14 RAMB36,
// 0 LUT). The NPU builds the word in a 125-lane word register first
// (NPU.v), which is how one lane can still be changed.
//
// Interface:
//   we_i     writes word waddr_i with wdata_i (lane l in bits 8l+7..8l).
//   re_i     reads word raddr_i; rdata_o holds all lanes two cycles later.
//
// Why the last RAM's unused bits repeat lane 0: tied to a constant, Vivado
// 2024.1 removed that whole RAM in an early SoC build ("write data stuck at
// zero", Synth 8-5785) although lanes 117..124 live there and change in
// simulation.
module npu_word_store #(
  parameter LANES = 125
) (
  input                clk,
  input                we_i,
  input  [8:0]         waddr_i,
  input  [8*LANES-1:0] wdata_i,
  input                re_i,
  input  [8:0]         raddr_i,
  output [8*LANES-1:0] rdata_o
);

  localparam RAMS = (8 * LANES + 71) / 72;
  localparam PAD = 72 * RAMS - 8 * LANES;

  wire [72*RAMS-1:0] wdata_pad;
  wire [72*RAMS-1:0] rdata_pad;

  generate
    if (PAD > 0) begin : g_pad
      assign wdata_pad = {wdata_i[PAD-1:0], wdata_i};
    end else begin : g_no_pad
      assign wdata_pad = wdata_i;
    end
  endgenerate

  genvar r;
  generate
    for (r = 0; r < RAMS; r = r + 1) begin : g_ram
      npu_sdp_512x72 u_ram (
        .clk    (clk),
        .we_i   ({8{we_i}}),
        .waddr_i(waddr_i),
        .wdata_i(wdata_pad[72*r +: 72]),
        .re_i   (re_i),
        .raddr_i(raddr_i),
        .rdata_o(rdata_pad[72*r +: 72])
      );
    end
  endgenerate

  assign rdata_o = rdata_pad[8*LANES-1:0];

endmodule
