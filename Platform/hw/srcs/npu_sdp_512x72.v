// npu_sdp_512x72: one RAMB36E1 in simple dual-port mode, 512 words x 72 bits.
//
// Purpose: the building block of every NPU store (npu_lane_store.v). Written
// so that Vivado infers exactly one RAMB36 with no logic around it.
//
// Interface:
//   we_i[b]   writes 9-bit byte b (bits 9b+8..9b) of word waddr_i. These are
//             the RAMB36 byte write enables of SDP mode, so the 8 parity bits
//             are used as data.
//   re_i      reads word raddr_i; rdata_o holds it two cycles later.
// One write port and one read port. The callers never read and write the
// same address in one cycle, so the read-during-write mode does not matter.
//
// Why two read cycles: the array output register plus the DO_REG output
// register gives a clock-to-out of about 0.9 ns instead of 2.5 ns, which the
// wide lane multiplexers behind the stores need.
module npu_sdp_512x72 (
  input             clk,
  input      [7:0]  we_i,
  input      [8:0]  waddr_i,
  input      [71:0] wdata_i,
  input             re_i,
  input      [8:0]  raddr_i,
  output reg [71:0] rdata_o
);

  (* ram_style = "block" *) reg [71:0] mem [0:511];
  reg [71:0] array_r;

  integer b;
  always @(posedge clk) begin
    for (b = 0; b < 8; b = b + 1) begin
      if (we_i[b]) mem[waddr_i][9*b +: 9] <= wdata_i[9*b +: 9];
    end
  end

  always @(posedge clk) begin
    if (re_i) array_r <= mem[raddr_i];
    rdata_o <= array_r;
  end

endmodule
