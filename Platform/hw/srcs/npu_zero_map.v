`timescale 1ns / 1ps
// npu_zero_map: the zero map zero[2048] (kFcZeroMap), kept from one RUN
// to the next for the sparse FFN output FC.
//
// Purpose
//   zero[r] = 1 says that row r of the last FC with kFcZeroMap came out as
//   the output zero point in every active lane. The FFN input FC writes it,
//   so zero[c] says that column c of the FFN output FC's input is the zero
//   point in every token, and a beat whose 4 columns are all zero adds
//   nothing to that FC. npu_fc_runs reads it one beat (4
//   flags) a cycle before the FFN output FC starts.
//
// Interface
//   clear_i     the RESET instruction: every flag to 0. Clearing takes 512
//               cycles (one word of 4 flags a cycle) and also runs after the
//               hardware reset; busy_o is high meanwhile, and the NPU starts
//               no FC that uses the map (kFcZeroMap, kFcSparse) until it is
//               low. Other FCs run during the clear.
//   start_i     the start cycle of a RUN kOpFc; map_i says it has
//               kFcZeroMap. Only such an FC writes the map.
//   tap_*       the FC drain's bytes before the residual ADD (the byte the
//               model compares), lane 0 first; tap_last_i marks the row's
//               last active lane and tap_row_i is the row. out_zp_i is
//               kRegOutZp, compared as a 32-bit value like the model does.
//   beat_i      read address: dead_o is 1 when zero[4 beat_i + 0..3] are all
//               set, on the next cycle.
//
// Storage: four 512 x 1 LUT RAMs, flag r in RAM r % 4 at word r / 4, so one
// read gives the 4 flags of a beat and one write sets the flag of one row.
// The RAMs have one address: clearing, a row write and the beat read never
// happen in the same cycle (the reader runs before its FC streams; a map
// FC writes while it drains).
//
// Only the control bits (clearing, the clear counter, map_r) use rst_n.
module npu_zero_map (
  input             clk,
  input             rst_n,

  input             clear_i,
  output            busy_o,

  input             start_i,
  input             map_i,
  input             tap_valid_i,
  input      [7:0]  tap_byte_i,
  input             tap_last_i,
  input      [11:0] tap_row_i,
  input      [31:0] out_zp_i,

  input      [8:0]  beat_i,
  output reg        dead_o
`ifdef NPU_TESTBENCH
  ,
  // The testbench backdoor (never synthesized): write zero[tb_index_i] =
  // tb_value_i at the edge; tb_rdata_o is zero[tb_index_i] now.
  input             tb_we_i,
  input      [10:0] tb_index_i,
  input             tb_value_i,
  output            tb_rdata_o
`endif
);

  localparam WORDS = 512;   // 2048 flags / 4 RAMs.
  localparam [8:0] LAST_WORD = 9'd511;

  // ------------------------------------------------------------- clearing
  reg       clearing_r;
  reg [8:0] clear_word_r;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      clearing_r   <= 1'b1;
      clear_word_r <= 9'd0;
    end else if (clear_i) begin
      clearing_r   <= 1'b1;
      clear_word_r <= 9'd0;
    end else if (clearing_r) begin
      clearing_r   <= clear_word_r != LAST_WORD;
      clear_word_r <= clear_word_r + 9'd1;
    end
  end

  assign busy_o = clearing_r;

  // -------------------------------------------------------- the row flag
  // A row is zero when each of its active lanes is the zero point:
  //   lane 0:      row_zero = byte_zero
  //   lane l > 0:  row_zero = row_zero_r & byte_zero
  // and the row's last lane writes the result to zero[row].
  reg map_r;
  reg row_open_r;   // A lane of the current row was already seen.
  reg row_zero_r;   // All the row's lanes so far were the zero point.

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) map_r <= 1'b0;
    else if (start_i) map_r <= map_i;
  end

  wire byte_zero = {{24{tap_byte_i[7]}}, tap_byte_i} == out_zp_i;
  wire row_zero = byte_zero && (!row_open_r || row_zero_r);

  always @(posedge clk) begin
    if (start_i) begin
      row_open_r <= 1'b0;
    end else if (tap_valid_i) begin
      row_open_r <= !tap_last_i;
      row_zero_r <= row_zero;
    end
  end

  // Rows 2048 and up have no flag (the model's map has 2048).
  wire write_row = map_r && tap_valid_i && tap_last_i && tap_row_i[11] == 1'b0;

  // ------------------------------------------------------------ the RAMs
  wire [8:0] word = clearing_r ? clear_word_r
                  : write_row ? tap_row_i[10:2] : beat_i;
  wire [3:0] flags;
`ifdef NPU_TESTBENCH
  wire [3:0] tb_flags;
  assign tb_rdata_o = tb_flags[tb_index_i[1:0]];
`endif

  genvar ram;
  generate
    for (ram = 0; ram < 4; ram = ram + 1) begin : g_ram
      reg zero [0:WORDS-1];
      wire we = clearing_r || (write_row && tap_row_i[1:0] == ram);
      always @(posedge clk) begin
        if (we) zero[word] <= !clearing_r && row_zero;
`ifdef NPU_TESTBENCH
        if (tb_we_i && tb_index_i[1:0] == ram) zero[tb_index_i[10:2]] <= tb_value_i;
`endif
      end
      assign flags[ram] = zero[word];
`ifdef NPU_TESTBENCH
      assign tb_flags[ram] = zero[tb_index_i[10:2]];
`endif
    end
  endgenerate

  always @(posedge clk) begin
    dead_o <= &flags;
  end

endmodule
