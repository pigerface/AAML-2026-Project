// Persistent attention sums, addressed by {head[2:0], lane_pair[5:0]}.
// The Q FC emits one signed drain byte, in row-major / ascending lane order.
// qstart logically clears all Q sums. Row 0 of each head initializes them.
// QK reads two signed 14-bit sums combinationally, and writes up to two
// unsigned 15-bit P sums per cycle. PV reads a P pair one clock later.
// clear_i (ISA RESET) invalidates both stores. Only the per-head valid
// prefixes reset; all data memories keep their normal RAM inference.
module npu_attn_state (
  input clk, rst_n, clear_i, qstart_i,
  input tap_i,
  input [6:0] tap_lane_i,
  input [8:0] tap_row_i,
  input [7:0] tap_byte_i,
  input [8:0] qaddr_i,
  output [27:0] qsum_o,
  input [1:0] pwe_i,
  input [8:0] paddr_i,
  input [29:0] pdata_i,
  input [8:0] pread_i,
  output [29:0] psum_o
);
  wire [8:0] tap_addr = {tap_row_i[8:6], tap_lane_i[6:1]};
  wire [8:0] qread = tap_i ? tap_addr : qaddr_i;
  genvar side;
  generate for (side = 0; side < 2; side = side + 1) begin : g_side
    // Per-head inclusive bounds live in small RAMs. A clear only
    // invalidates eight heads; the next write establishes a fresh bound.
    reg [5:0] q_last [0:7];
    reg [5:0] p_last [0:7];
    reg q_valid [0:7];
    reg p_valid [0:7];
    integer h;
    wire tap = tap_i && tap_lane_i[0] == side;
    wire first = tap_row_i[5:0] == 0;
    wire [2:0] qhead = tap_row_i[8:6];
    wire [2:0] phead = paddr_i[8:6];
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        for (h = 0; h < 8; h = h + 1) begin
          q_valid[h] <= 0;
          p_valid[h] <= 0;
        end
      end else begin
        if (clear_i || qstart_i) begin
          for (h = 0; h < 8; h = h + 1) q_valid[h] <= 0;
        end
        else if (tap && first) q_valid[qhead] <= 1;
        if (clear_i) begin
          for (h = 0; h < 8; h = h + 1) p_valid[h] <= 0;
        end
        else if (pwe_i[side]) p_valid[phead] <= 1;
      end
    end
    always @(posedge clk) begin
      if (tap && first) q_last[qhead] <= tap_addr[5:0];
      if (pwe_i[side] && (!p_valid[phead] || paddr_i[5:0] > p_last[phead]))
        p_last[phead] <= paddr_i[5:0];
    end

    // On every write qread already selects tap_addr. Use that same physical
    // address for the read-modify-write and the asynchronous QK lookup.
    (* ram_style = "distributed" *) reg [13:0] qmem [0:511];
    wire [13:0] prior = qmem[qread];
    always @(posedge clk) begin
      if (tap) qmem[qread] <= (first ? 14'd0 : prior) +
                                 {{6{tap_byte_i[7]}}, tap_byte_i};
    end
    assign qsum_o[14*side +: 14] =
        (q_valid[qaddr_i[8:6]] && qaddr_i[5:0] <= q_last[qaddr_i[8:6]]) ? prior : 14'd0;

    (* ram_style = "block" *) reg [14:0] pmem [0:511];
    reg [14:0] pvalue;
    reg pvalid;
    always @(posedge clk) begin
      if (pwe_i[side]) pmem[paddr_i] <= pdata_i[15*side +: 15];
      pvalue <= pmem[pread_i];
      pvalid <= p_valid[pread_i[8:6]] && pread_i[5:0] <= p_last[pread_i[8:6]];
    end
    assign psum_o[15*side +: 15] = pvalid ? pvalue : 15'd0;
  end endgenerate
endmodule
