// 1 or 2 parallel ADD/SUB bytes with one common 515-word block. Stage 1
// reads both tables, 2 adds/subtracts, 3..9 MBQM, 10 adds zp and clamps.
// Every real pre-MBQM sum/difference fits signed 29 bits.
module npu_ew_add #(parameter E = 1, parameter SUBTRACT = 0) (
    input clk, input cfg_we_i, input [9:0] addr_i, input [31:0] data_i,
    input [8*E-1:0] a_i, input [8*E-1:0] b_i, output [8*E-1:0] y_o
);
  wire [8*E-1:0] a_index = a_i ^ {E{8'h80}};
  wire [8*E-1:0] b_index = b_i ^ {E{8'h80}};
  wire [29*E-1:0] ta, tb;

  generate
    if (E == 1) begin : g_one
      // T1 and T2 share one true dual-port 512 x 29 memory. Port A
      // alternates between loading either half and reading T1.
      (* ram_style = "block" *) reg [28:0] tables [0:511];
      reg [28:0] a_q, b_q;
      wire write_table = cfg_we_i && !addr_i[9];
      wire [8:0] port_a = write_table ? addr_i[8:0] : {1'b0, a_index};
      always @(posedge clk) begin
        if (write_table) tables[port_a] <= data_i[28:0];
        a_q <= tables[port_a];
        b_q <= tables[{1'b1, b_index}];
      end
      assign ta = a_q;
      assign tb = b_q;
    end else begin : g_two
      // During compute, both lanes can read unrelated addresses in each table.
      npu_ew_wide_table u_t1 (
          .clk(clk), .we_i(cfg_we_i && addr_i[9:8] == 0),
          .addr_i(addr_i[7:0]), .data_i(data_i[28:0]), .indices_i(a_index),
          .values_o(ta));
      npu_ew_wide_table u_t2 (
          .clk(clk), .we_i(cfg_we_i && addr_i[9:8] == 1),
          .addr_i(addr_i[7:0]), .data_i(data_i[28:0]), .indices_i(b_index),
          .values_o(tb));
    end
  endgenerate

  wire [30:0] mult;
  wire [4:0] rshift;
  wire [7:0] zp;
  npu_ew_quant_params u_params (
      .clk(clk), .we_i(cfg_we_i && addr_i[9:2] == 8'd128),
      .addr_i(addr_i[1:0]), .data_i(data_i),
      .mult_o(mult), .rshift_o(rshift), .zp_o(zp));

  genvar l;
  generate
    for (l = 0; l < E; l = l + 1) begin : g_lane
      reg [28:0] raw;
      always @(posedge clk) begin
        if (SUBTRACT != 0) raw <= ta[29*l +: 29] - tb[29*l +: 29];
        else               raw <= ta[29*l +: 29] + tb[29*l +: 29];
      end
      npu_ew_requant #(.DSP_BITS(E == 2 ? 29 : 0)) u_quant (
          .clk(clk), .raw_i(raw), .mult_i(mult), .rshift_i(rshift), .zp_i(zp),
          .byte_o(y_o[8*l +: 8]));
    end
  endgenerate
endmodule

// Two independent 29-bit values per edge from one 256-entry T1 or T2
// table. Port A writes during configuration and reads lane 0 during compute.
// Port B reads lane 1. The registered reads infer true dual-port block RAM.
module npu_ew_wide_table (
    input clk, input we_i, input [7:0] addr_i, input [28:0] data_i,
    input [15:0] indices_i, output [57:0] values_o
);
  (* ram_style = "block" *) reg [28:0] mem [0:255];
  wire [7:0] port_a = we_i ? addr_i : indices_i[7:0];
  reg [28:0] first, second;
  always @(posedge clk) begin
    if (we_i) mem[port_a] <= data_i;
    first <= mem[port_a];
    second <= mem[indices_i[15:8]];
  end
  assign values_o = {second, first};
endmodule

// Capture the three consecutive MBQM fields of an ADD or MUL block. The
// prepared EW blocks all have shifts in [-31,0] and signed int8 zero points.
module npu_ew_quant_params (
    input clk, input we_i, input [1:0] addr_i, input [31:0] data_i,
    output reg [30:0] mult_o, output reg [4:0] rshift_o, output reg [7:0] zp_o
);
  always @(posedge clk) begin
    if (we_i) begin
      case (addr_i)
        0: mult_o <= data_i[30:0];
        1: rshift_o <= -data_i[4:0];
        2: zp_o <= data_i[7:0];
        default: ;
      endcase
    end
  end
endmodule

// Seven MBQM edges, then signed int8 zero point and saturation. DSP_BITS
// selects the direct signed product width when all higher bits of raw_i
// repeat the sign. Zero keeps the split product. Hold config through drain.
module npu_ew_requant #(parameter DSP_BITS = 0) (
    input clk, input signed [28:0] raw_i, input [30:0] mult_i,
    input [4:0] rshift_i, input signed [7:0] zp_i, output reg [7:0] byte_o
);
  wire signed [31:0] scaled;
  generate if (DSP_BITS > 0) begin : g_direct
    npu_mbqm_dsp #(.X_BITS(DSP_BITS)) u_mbqm (
        .clk(clk), .x_i(raw_i[DSP_BITS-1:0]), .mult_i({1'b0, mult_i}),
        .rshift_i(rshift_i), .y_o(scaled));
  end else begin : g_split
    npu_mbqm u_mbqm (
        .clk(clk), .x_i({{3{raw_i[28]}}, raw_i}), .mult_i({1'b0, mult_i}),
        .rshift_i(rshift_i), .y_o(scaled));
  end endgenerate
  wire signed [31:0] biased = scaled + {{24{zp_i[7]}}, zp_i};
  always @(posedge clk) begin
    if (biased > 127)       byte_o <= 8'h7f;
    else if (biased < -128) byte_o <= 8'h80;
    else                    byte_o <= biased[7:0];
  end
endmodule

// Delay a handshake by STAGES sampling edges. Reset only the valid bits.
module npu_ew_valid #(parameter STAGES = 10) (
    input clk, input rst_n, input valid_i, output valid_o
);
  reg [STAGES-1:0] valid;
  always @(posedge clk) begin
    if (!rst_n) valid <= 0;
    else valid <= {valid[STAGES-2:0], valid_i};
  end
  assign valid_o = valid[STAGES-1];
endmodule
