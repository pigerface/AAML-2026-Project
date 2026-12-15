// Adapter for opcode 5. Qualify npu_qk_core's payload pins before the shared
// OR buses, and align its P columns to the NPU word-write pipeline.
module npu_qk_seam #(
  parameter MAC_LANES = 125
) (
  input                       clk,
  input                       rst_n,
  // Control.
  input                       start_i,
  input      [6:0]            opcode_i,
  input                       abort_i,
  output                      done_o,
  input      [32*18-1:0]      regs_i,
  // DDR reads (npu_ddr_reader).
  output                      dr_req_o,
  output     [31:0]           dr_addr_o,
  output     [8:0]            dr_beats_o,
  input                       dr_ack_i,
  input                       dr_valid_i,
  input      [31:0]           dr_data_i,
  output                      dr_pop_o,
  // Store word reads (data two cycles after the address).
  output                      f_re_o,
  output     [8:0]            f_raddr_o,
  input      [32*125-1:0]     f_rdata_i,
  output                      s1_re_o,
  output     [8:0]            s1_raddr_o,
  input      [8*125-1:0]      s1_rdata_i,
  output                      s2_re_o,
  output     [8:0]            s2_raddr_o,
  input      [8*125-1:0]      s2_rdata_i,
  output     [5:0]            s2_pair_o,
  input      [15:0]           s2_pair_data_i,
  // Lane-byte writes.
  output     [1:0]            lb_valid_o,
  output     [5:0]            lb_pair_o,
  output     [15:0]           lb_data_o,
  output                      lb_last_o,
  output                      lb_to_f_o,
  output     [10:0]           lb_f_col_o,
  output                      lb_to_s1_o,
  output                      lb_to_s2_o,
  output     [8:0]            lb_s_word_o,
  output                      lb_s2_lane_o,
  // Word writes (data one cycle after ww_valid_o).
  output                      ww_valid_o,
  output                      ww_to_f_o,
  output     [10:0]           ww_f_col_o,
  output                      ww_to_s1_o,
  output                      ww_to_s2_o,
  output     [8:0]            ww_s_word_o,
  output     [8*125-1:0]      ww_data_o,
  // MAC array.
  output                      mac_valid_o,
  output                      mac_last_o,
  output     [31:0]           mac_w_o,
  output     [32:0]           mac_tag_o,
  input                       snap_valid_i,
  input      [51:0]           snap_pair_i,
  input      [32:0]           snap_tag_i,
  // Lane sums (npu_lane_sum).
  output                      ls_we_o,
  output     [6:0]            ls_lane_o,
  output     [19:0]           ls_addend_o,
  output                      ls_clear_o,
  output     [6:0]            ls_rd_lane_o,
  input      [31:0]           ls_rd_sum_i,
  // Token ids.
  output     [6:0]            id_token_o,
  input      [15:0]           id_i,
  // Attention state (npu_attn_hook).
  output     [127:0]          attn_req_o,
  input      [127:0]          attn_rsp_i
);

  wire [6:0] reg_lanes = regs_i[6:0];
  wire [6:0] lanes = reg_lanes == 0 ? 7'd1 :
                     reg_lanes > MAC_LANES[6:0] ? MAC_LANES[6:0] : reg_lanes;
  wire [31:0] addr, weight;
  wire [5:0] key_pair;
  wire [8:0] beats, s2_addr, word, qaddr, paddr;
  wire [32:0] tag;
  wire [1:0] pwe;
  wire [29:0] pdata;
  wire last, final_write;
  wire [10:0] col;
  wire [999:0] data;
  reg running;
  reg [1:0] commit;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      running <= 0;
      commit <= 0;
    end else if (abort_i) begin
      running <= 0;
      commit <= 0;
    end else begin
      if (start_i) running <= 1;
      else if (final_write) running <= 0;
      commit <= {commit[0], final_write};
    end
  end

  npu_qk_core #(.MAC_LANES(MAC_LANES), .SHARED_PAIR(1), .DELAY_WORD(1)) u_qk (
    .clk(clk), .rst_n(rst_n), .start_i(start_i), .abort_i(abort_i),
    .lanes_i(lanes), .src_word_i(regs_i[32*2+2 +: 9]),
    .dst_col_i(regs_i[32*3 +: 11]), .param_addr_i(regs_i[32*13 +: 32]),
    .done_o(final_write), .req_o(dr_req_o), .addr_o(addr), .beats_o(beats),
    .req_ready_i(dr_ack_i), .beat_valid_i(dr_pop_o), .beat_i(dr_data_i),
    .s2_re_o(s2_re_o), .s2_addr_o(s2_addr),
    .s2_pair_o(key_pair), .s2_pair_data_i(s2_pair_data_i),
    .issue_o(mac_valid_o), .last_o(last), .weight_o(weight), .word_o(word),
    .tag_o(tag), .snap_valid_i(snap_valid_i), .snap_tag_i(snap_tag_i),
    .snap_i(snap_pair_i), .wr_o(ww_valid_o), .col_o(col), .data_o(data),
    .qaddr_o(qaddr), .qsum_i(attn_rsp_i[27:0]), .pwe_o(pwe),
    .paddr_o(paddr), .pdata_o(pdata)
  );

  // Only this RUN owns the reader. Its next request follows consumption
  // of the previous request's final beat, even at a 4 KiB split.
  assign dr_pop_o = running && dr_valid_i && !abort_i;
  assign dr_addr_o = dr_req_o ? addr : 0;
  assign dr_beats_o = dr_req_o ? beats : 0;
  assign s2_pair_o = running ? key_pair : 6'd0;
  assign s2_raddr_o = s2_re_o ? s2_addr : 0;
  assign f_re_o = mac_valid_o;
  assign f_raddr_o = mac_valid_o ? word : 0;
  assign mac_last_o = mac_valid_o && last;
  assign mac_w_o = mac_valid_o ? weight : 0;
  assign mac_tag_o = mac_valid_o ? tag : 0;
  assign attn_req_o = running ? {78'd0, pdata, paddr, pwe, qaddr} : 128'd0;

  // c0: address + write enable. c1: P bytes enter the word register.
  // c2: the F bank commits the word; signal done on the last commit.
  assign ww_data_o = data;  // QK delays its per-lane hit flags to c1.
  assign ww_to_f_o = ww_valid_o;
  assign ww_f_col_o = ww_valid_o ? col : 0;
  assign done_o = commit[1] && !abort_i;

  assign {s1_re_o, s1_raddr_o, lb_valid_o, lb_pair_o,
          lb_data_o, lb_last_o, lb_to_f_o, lb_f_col_o, lb_to_s1_o,
          lb_to_s2_o, lb_s_word_o, lb_s2_lane_o, ww_to_s1_o, ww_to_s2_o,
          ww_s_word_o, ls_we_o, ls_lane_o, ls_addend_o, ls_clear_o,
          ls_rd_lane_o, id_token_o} = 0;
endmodule
