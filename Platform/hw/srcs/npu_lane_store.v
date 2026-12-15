// npu_lane_store: one activation store, LANES lanes x 512 words of int8.
//
// Purpose: S2, the one store with a write enable per lane (F and S1 use
// npu_word_store). A word is the same address in every lane: one int8 per
// lane, so a word holds one column (or one row) of a [token][feature] tensor
// for all tokens at once.
//
// Interface:
//   lane_we_i[l]  writes lane l of word waddr_i with wdata_i[8l+7..8l]. Any
//                 set of lanes can be written in one cycle: all of them (a
//                 drain writing a whole word) or one (the CPU writing one
//                 token).
//   re_i          reads word raddr_i; rdata_o holds all lanes two cycles
//                 later.
//
// Why every lane has its own write enable: the CPU writes one token at a
// time, and a whole-word store would need a read-modify-write with a
// 1,000-bit merge multiplexer in front of every store. Eight lanes go into
// one RAM, one 9-bit byte each, so the RAM's 8 byte enables are the lane
// enables: ceil(125 / 8) = 16 RAMB36 per store, 0 LUT (measured in an
// out-of-context synthesis). The ninth bit of each byte is unused.
module npu_lane_store #(
  parameter LANES = 125
) (
  input                clk,
  input  [LANES-1:0]   lane_we_i,
  input  [8:0]         waddr_i,
  input  [8*LANES-1:0] wdata_i,
  input                re_i,
  input  [8:0]         raddr_i,
  output [8*LANES-1:0] rdata_o
);

  localparam RAMS = (LANES + 7) / 8;

  wire [8*RAMS-1:0]  lane_we_pad = {{(8*RAMS-LANES){1'b0}}, lane_we_i};
  wire [64*RAMS-1:0] wdata_pad = {{(64*RAMS-8*LANES){1'b0}}, wdata_i};
  wire [64*RAMS-1:0] rdata_pad;

  genvar r, k;
  generate
    for (r = 0; r < RAMS; r = r + 1) begin : g_ram
      wire [71:0] wword;
      wire [71:0] rword;
      for (k = 0; k < 8; k = k + 1) begin : g_lane
        assign wword[9*k +: 9] = {1'b0, wdata_pad[8*(8*r + k) +: 8]};
        assign rdata_pad[8*(8*r + k) +: 8] = rword[9*k +: 8];
      end
      npu_sdp_512x72 u_ram (
        .clk    (clk),
        .we_i   (lane_we_pad[8*r +: 8]),
        .waddr_i(waddr_i),
        .wdata_i(wword),
        .re_i   (re_i),
        .raddr_i(raddr_i),
        .rdata_o(rword)
      );
    end
  endgenerate

  assign rdata_o = rdata_pad[8*LANES-1:0];

endmodule
