// npu_engines: dispatches RUN to the engines and connects their
// shared memory and MAC ports to NPU.v.
//
// Purpose: NPU.v starts one engine per RUN of an engine opcode and waits for
// its done; this module holds the engines and turns their outputs into one
// set of ports:
//   engine          opcodes
//   npu_copy_map    kOpCopy (4), kOpMap (8)
//   npu_gather      kOpGather (2)
//   npu_layernorm   kOpLayerNorm (3)
//   npu_qk_seam     kOpQkSoftmax (5)
//   npu_pv          kOpPv (6)                two-lane drain
//   npu_context_uniform kOpContextUniform (7)
// Inactive engines drive zero on the shared request/write ports. The
// context product is private to the FC scaler and is consumed only
// while context_selected_o is set.
//
// Interface: the common engine ports (npu_copy_map.v describes each), with
//   start_i     the NPU_start cycle of a RUN whose opcode is known_o;
//   known_o     opcode_i is an engine opcode (combinational);
//   done_o      the done of the engine that runs the op: valid in the start
//               cycle and while the op runs;
//   qk_attn_*, pv_attn_*  the attention buses of the QK and PV slots
//               (npu_attn_hook); the other engines' attention ports are
//               tied off.
module npu_engines #(
  parameter MAC_LANES = 125
) (
  output                      gather_start_o, pv_selected_o,
  output                      context_selected_o,
  output signed [23:0]        context_product_o,
  output [7:0]                context_byte_o,
  input [31:0]                pv_weights_i,
  input [51:0]            snap_pair_i,
  input [15:0]            pv_codes_i,
  input                       add_loading_i,
  output                      add_issue_o,
  output [7:0]                add_a_o, add_b_o,
  input                       add_valid_i,
  input  [7:0]                add_y_i,
  input                       clk,
  input                       rst_n,
  input                       start_i,
  input  [6:0]                opcode_i,
  input                       abort_i,
  output                      known_o,
  output                      done_o,
  input  [32*18-1:0]          regs_i,
  output                      dr_req_o,
  output [31:0]               dr_addr_o,
  output [8:0]                dr_beats_o,
  input                       dr_ack_i,
  input                       dr_valid_i,
  input  [31:0]               dr_data_i,
  output                      dr_pop_o,
  output                      f_re_o,
  output [8:0]                f_raddr_o,
  input  [32*125-1:0]         f_rdata_i,
  output                      s1_re_o,
  output [8:0]                s1_raddr_o,
  input  [8*125-1:0]          s1_rdata_i,
  output                      s2_re_o,
  output [8:0]                s2_raddr_o,
  input  [8*125-1:0]          s2_rdata_i,
  output [5:0]                s2_pair_o,
  input  [15:0]               s2_pair_data_i,
  output [1:0]                lb_valid_o,
  output [5:0]                lb_pair_o,
  output [15:0]               lb_data_o,
  output                      lb_last_o,
  output                      lb_to_f_o,
  output [10:0]               lb_f_col_o,
  output                      lb_to_s1_o,
  output                      lb_to_s2_o,
  output [8:0]                lb_s_word_o,
  output                      lb_s2_lane_o,
  output                      ww_valid_o,
  output                      ww_to_f_o,
  output [10:0]               ww_f_col_o,
  output                      ww_to_s1_o,
  output                      ww_to_s2_o,
  output [8:0]                ww_s_word_o,
  output [8*125-1:0]          ww_data_o,
  output                      mac_valid_o,
  output                      mac_last_o,
  output [31:0]               mac_w_o,
  output [32:0]               mac_tag_o,
  input                       snap_valid_i,
  input  [26*MAC_LANES-1:0]   snap_i,
  input  [32:0]               snap_tag_i,
  output                      ls_we_o,
  output [6:0]                ls_lane_o,
  output [19:0]               ls_addend_o,
  output                      ls_clear_o,
  output [6:0]                ls_rd_lane_o,
  input  [31:0]               ls_rd_sum_i,
  output [6:0]                id_token_o,
  input  [15:0]               id_i,
  output     [127:0]          qk_attn_req_o,
  input      [127:0]          qk_attn_rsp_i,
  output     [127:0]          pv_attn_req_o,
  input      [127:0]          pv_attn_rsp_i
);

  localparam ENGINES = 5;

  // Which engine runs an opcode (one-hot).
  reg [ENGINES-1:0] decode;
  always @(*) begin
    case (opcode_i)
      7'd4, 7'd8: decode = 5'b00001;
      7'd2: decode = 5'b00010;
      7'd3: decode = 5'b00100;
      7'd5: decode = 5'b01000;
      7'd6: decode = 5'b10000;
      default: decode = 5'b0;
    endcase
  end
  wire context_opcode = opcode_i == 7'd7;
  assign known_o = |decode || context_opcode;
  reg context_selected_r;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) context_selected_r <= 0;
    else if (abort_i || done_o) context_selected_r <= 0;
    else if (start_i) context_selected_r <= context_opcode;
  end
  assign context_selected_o = context_selected_r;

  // The running engine, latched at start_i.
  reg [ENGINES-1:0] sel_r;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      sel_r <= {ENGINES{1'b0}};
    end else if (start_i) begin
      sel_r <= decode;
    end
  end

  wire [ENGINES-1:0] start = start_i ? decode : {ENGINES{1'b0}};
  wire [ENGINES-1:0] done_all;
  assign pv_selected_o = sel_r[4];
  wire context_done, context_write;
  wire [8:0] context_read_addr;
  wire [10:0] context_write_col;
  npu_context_uniform u_context (
    .clk(clk), .rst_n(rst_n), .start_i(start_i && context_opcode),
    .abort_i(abort_i), .dst_i(regs_i[32*3 +: 11]),
    .zv_i(regs_i[32*16 +: 8]), .weight_i(regs_i[32*17 +: 8]),
    .colsum_i(pv_attn_rsp_i[44:30]), .scaled_i(pv_codes_i[7:0]),
    .product_o(context_product_o), .read_addr_o(context_read_addr),
    .write_o(context_write), .write_col_o(context_write_col),
    .write_byte_o(context_byte_o), .done_o(context_done)
  );
  assign done_o = context_done || |(done_all & (start_i ? decode : sel_r));

  // Every engine's outputs, engine k in slice k; ORed below.
  wire [ENGINES*1-1:0] all_dr_req_o;
  wire [ENGINES*32-1:0] all_dr_addr_o;
  wire [ENGINES*9-1:0] all_dr_beats_o;
  wire [ENGINES*1-1:0] all_dr_pop_o;
  wire [ENGINES*1-1:0] all_f_re_o;
  wire [ENGINES*9-1:0] all_f_raddr_o;
  wire [ENGINES*1-1:0] all_s1_re_o;
  wire [ENGINES*9-1:0] all_s1_raddr_o;
  wire [ENGINES*1-1:0] all_s2_re_o;
  wire [ENGINES*9-1:0] all_s2_raddr_o;
  wire [ENGINES*6-1:0] all_s2_pair_o;
  wire [ENGINES*2-1:0] all_lb_valid_o;
  wire [ENGINES*6-1:0] all_lb_pair_o;
  wire [ENGINES*16-1:0] all_lb_data_o;
  wire [ENGINES*1-1:0] all_lb_last_o;
  wire [ENGINES*1-1:0] all_lb_to_f_o;
  wire [ENGINES*11-1:0] all_lb_f_col_o;
  wire [ENGINES*1-1:0] all_lb_to_s1_o;
  wire [ENGINES*1-1:0] all_lb_to_s2_o;
  wire [ENGINES*9-1:0] all_lb_s_word_o;
  wire [ENGINES*1-1:0] all_lb_s2_lane_o;
  wire [ENGINES*1-1:0] all_ww_valid_o;
  wire [ENGINES*1-1:0] all_ww_to_f_o;
  wire [ENGINES*11-1:0] all_ww_f_col_o;
  wire [ENGINES*1-1:0] all_ww_to_s1_o;
  wire [ENGINES*1-1:0] all_ww_to_s2_o;
  wire [ENGINES*9-1:0] all_ww_s_word_o;
  wire [ENGINES*8*125-1:0] all_ww_data_o;
  wire [ENGINES*1-1:0] all_mac_valid_o;
  wire [ENGINES*1-1:0] all_mac_last_o;
  wire [ENGINES*32-1:0] all_mac_w_o;
  wire [ENGINES*33-1:0] all_mac_tag_o;
  wire [ENGINES*1-1:0] all_ls_we_o;
  wire [ENGINES*7-1:0] all_ls_lane_o;
  wire [ENGINES*20-1:0] all_ls_addend_o;
  wire [ENGINES*1-1:0] all_ls_clear_o;
  wire [ENGINES*7-1:0] all_ls_rd_lane_o;
  wire [ENGINES*7-1:0] all_id_token_o;
  wire [ENGINES*128-1:0] all_attn_req;

  npu_copy_map #(.MAC_LANES(MAC_LANES)) u_copy_map (
    .clk           (clk),
    .rst_n         (rst_n),
    .start_i       (start[0]),
    .opcode_i      (opcode_i),
    .abort_i       (abort_i),
    .done_o        (done_all[0]),
    .regs_i        (regs_i),
    .dr_req_o      (all_dr_req_o[0*1 +: 1]),
    .dr_addr_o     (all_dr_addr_o[0*32 +: 32]),
    .dr_beats_o    (all_dr_beats_o[0*9 +: 9]),
    .dr_ack_i      (dr_ack_i),
    .dr_valid_i    (dr_valid_i),
    .dr_data_i     (dr_data_i),
    .dr_pop_o      (all_dr_pop_o[0*1 +: 1]),
    .f_re_o        (all_f_re_o[0*1 +: 1]),
    .f_raddr_o     (all_f_raddr_o[0*9 +: 9]),
    .f_rdata_i     (f_rdata_i),
    .s1_re_o       (all_s1_re_o[0*1 +: 1]),
    .s1_raddr_o    (all_s1_raddr_o[0*9 +: 9]),
    .s1_rdata_i    (s1_rdata_i),
    .s2_re_o       (all_s2_re_o[0*1 +: 1]),
    .s2_raddr_o    (all_s2_raddr_o[0*9 +: 9]),
    .s2_rdata_i    (s2_rdata_i),
    .s2_pair_o     (all_s2_pair_o[0*6 +: 6]),
    .s2_pair_data_i(s2_pair_data_i),
    .lb_valid_o    (all_lb_valid_o[0*2 +: 2]),
    .lb_pair_o     (all_lb_pair_o[0*6 +: 6]),
    .lb_data_o     (all_lb_data_o[0*16 +: 16]),
    .lb_last_o     (all_lb_last_o[0*1 +: 1]),
    .lb_to_f_o     (all_lb_to_f_o[0*1 +: 1]),
    .lb_f_col_o    (all_lb_f_col_o[0*11 +: 11]),
    .lb_to_s1_o    (all_lb_to_s1_o[0*1 +: 1]),
    .lb_to_s2_o    (all_lb_to_s2_o[0*1 +: 1]),
    .lb_s_word_o   (all_lb_s_word_o[0*9 +: 9]),
    .lb_s2_lane_o  (all_lb_s2_lane_o[0*1 +: 1]),
    .ww_valid_o    (all_ww_valid_o[0*1 +: 1]),
    .ww_to_f_o     (all_ww_to_f_o[0*1 +: 1]),
    .ww_f_col_o    (all_ww_f_col_o[0*11 +: 11]),
    .ww_to_s1_o    (all_ww_to_s1_o[0*1 +: 1]),
    .ww_to_s2_o    (all_ww_to_s2_o[0*1 +: 1]),
    .ww_s_word_o   (all_ww_s_word_o[0*9 +: 9]),
    .ww_data_o     (all_ww_data_o[0*8*125 +: 8*125]),
    .mac_valid_o   (all_mac_valid_o[0*1 +: 1]),
    .mac_last_o    (all_mac_last_o[0*1 +: 1]),
    .mac_w_o       (all_mac_w_o[0*32 +: 32]),
    .mac_tag_o     (all_mac_tag_o[0*33 +: 33]),
    .snap_valid_i  (snap_valid_i),
    .snap_i        (snap_i),
    .snap_tag_i    (snap_tag_i),
    .ls_we_o       (all_ls_we_o[0*1 +: 1]),
    .ls_lane_o     (all_ls_lane_o[0*7 +: 7]),
    .ls_addend_o   (all_ls_addend_o[0*20 +: 20]),
    .ls_clear_o    (all_ls_clear_o[0*1 +: 1]),
    .ls_rd_lane_o  (all_ls_rd_lane_o[0*7 +: 7]),
    .ls_rd_sum_i   (ls_rd_sum_i),
    .id_token_o    (all_id_token_o[0*7 +: 7]),
    .id_i          (id_i),
    .attn_req_o    (all_attn_req[0*128 +: 128]),
    .attn_rsp_i    (128'd0)
  );

  assign gather_start_o = start[1];
  npu_gather #(.MAC_LANES(MAC_LANES)) u_gather (
    .add_loading_i (add_loading_i),
    .add_issue_o   (add_issue_o),
    .add_a_o       (add_a_o),
    .add_b_o       (add_b_o),
    .add_valid_i   (add_valid_i),
    .add_y_i       (add_y_i),
    .clk           (clk),
    .rst_n         (rst_n),
    .start_i       (start[1]),
    .opcode_i      (opcode_i),
    .abort_i       (abort_i),
    .done_o        (done_all[1]),
    .regs_i        (regs_i),
    .dr_req_o      (all_dr_req_o[1*1 +: 1]),
    .dr_addr_o     (all_dr_addr_o[1*32 +: 32]),
    .dr_beats_o    (all_dr_beats_o[1*9 +: 9]),
    .dr_ack_i      (dr_ack_i),
    .dr_valid_i    (dr_valid_i),
    .dr_data_i     (dr_data_i),
    .dr_pop_o      (all_dr_pop_o[1*1 +: 1]),
    .f_re_o        (all_f_re_o[1*1 +: 1]),
    .f_raddr_o     (all_f_raddr_o[1*9 +: 9]),
    .f_rdata_i     (f_rdata_i),
    .s1_re_o       (all_s1_re_o[1*1 +: 1]),
    .s1_raddr_o    (all_s1_raddr_o[1*9 +: 9]),
    .s1_rdata_i    (s1_rdata_i),
    .s2_re_o       (all_s2_re_o[1*1 +: 1]),
    .s2_raddr_o    (all_s2_raddr_o[1*9 +: 9]),
    .s2_rdata_i    (s2_rdata_i),
    .s2_pair_o     (all_s2_pair_o[1*6 +: 6]),
    .s2_pair_data_i(s2_pair_data_i),
    .lb_valid_o    (all_lb_valid_o[1*2 +: 2]),
    .lb_pair_o     (all_lb_pair_o[1*6 +: 6]),
    .lb_data_o     (all_lb_data_o[1*16 +: 16]),
    .lb_last_o     (all_lb_last_o[1*1 +: 1]),
    .lb_to_f_o     (all_lb_to_f_o[1*1 +: 1]),
    .lb_f_col_o    (all_lb_f_col_o[1*11 +: 11]),
    .lb_to_s1_o    (all_lb_to_s1_o[1*1 +: 1]),
    .lb_to_s2_o    (all_lb_to_s2_o[1*1 +: 1]),
    .lb_s_word_o   (all_lb_s_word_o[1*9 +: 9]),
    .lb_s2_lane_o  (all_lb_s2_lane_o[1*1 +: 1]),
    .ww_valid_o    (all_ww_valid_o[1*1 +: 1]),
    .ww_to_f_o     (all_ww_to_f_o[1*1 +: 1]),
    .ww_f_col_o    (all_ww_f_col_o[1*11 +: 11]),
    .ww_to_s1_o    (all_ww_to_s1_o[1*1 +: 1]),
    .ww_to_s2_o    (all_ww_to_s2_o[1*1 +: 1]),
    .ww_s_word_o   (all_ww_s_word_o[1*9 +: 9]),
    .ww_data_o     (all_ww_data_o[1*8*125 +: 8*125]),
    .mac_valid_o   (all_mac_valid_o[1*1 +: 1]),
    .mac_last_o    (all_mac_last_o[1*1 +: 1]),
    .mac_w_o       (all_mac_w_o[1*32 +: 32]),
    .mac_tag_o     (all_mac_tag_o[1*33 +: 33]),
    .snap_valid_i  (snap_valid_i),
    .snap_i        (snap_i),
    .snap_tag_i    (snap_tag_i),
    .ls_we_o       (all_ls_we_o[1*1 +: 1]),
    .ls_lane_o     (all_ls_lane_o[1*7 +: 7]),
    .ls_addend_o   (all_ls_addend_o[1*20 +: 20]),
    .ls_clear_o    (all_ls_clear_o[1*1 +: 1]),
    .ls_rd_lane_o  (all_ls_rd_lane_o[1*7 +: 7]),
    .ls_rd_sum_i   (ls_rd_sum_i),
    .id_token_o    (all_id_token_o[1*7 +: 7]),
    .id_i          (id_i),
    .attn_req_o    (all_attn_req[1*128 +: 128]),
    .attn_rsp_i    (128'd0)
  );

  npu_layernorm #(.MAC_LANES(MAC_LANES)) u_layernorm (
    .clk           (clk),
    .rst_n         (rst_n),
    .start_i       (start[2]),
    .opcode_i      (opcode_i),
    .abort_i       (abort_i),
    .done_o        (done_all[2]),
    .regs_i        (regs_i),
    .dr_req_o      (all_dr_req_o[2*1 +: 1]),
    .dr_addr_o     (all_dr_addr_o[2*32 +: 32]),
    .dr_beats_o    (all_dr_beats_o[2*9 +: 9]),
    .dr_ack_i      (dr_ack_i),
    .dr_valid_i    (dr_valid_i),
    .dr_data_i     (dr_data_i),
    .dr_pop_o      (all_dr_pop_o[2*1 +: 1]),
    .f_re_o        (all_f_re_o[2*1 +: 1]),
    .f_raddr_o     (all_f_raddr_o[2*9 +: 9]),
    .f_rdata_i     (f_rdata_i),
    .s1_re_o       (all_s1_re_o[2*1 +: 1]),
    .s1_raddr_o    (all_s1_raddr_o[2*9 +: 9]),
    .s1_rdata_i    (s1_rdata_i),
    .s2_re_o       (all_s2_re_o[2*1 +: 1]),
    .s2_raddr_o    (all_s2_raddr_o[2*9 +: 9]),
    .s2_rdata_i    (s2_rdata_i),
    .s2_pair_o     (all_s2_pair_o[2*6 +: 6]),
    .s2_pair_data_i(s2_pair_data_i),
    .lb_valid_o    (all_lb_valid_o[2*2 +: 2]),
    .lb_pair_o     (all_lb_pair_o[2*6 +: 6]),
    .lb_data_o     (all_lb_data_o[2*16 +: 16]),
    .lb_last_o     (all_lb_last_o[2*1 +: 1]),
    .lb_to_f_o     (all_lb_to_f_o[2*1 +: 1]),
    .lb_f_col_o    (all_lb_f_col_o[2*11 +: 11]),
    .lb_to_s1_o    (all_lb_to_s1_o[2*1 +: 1]),
    .lb_to_s2_o    (all_lb_to_s2_o[2*1 +: 1]),
    .lb_s_word_o   (all_lb_s_word_o[2*9 +: 9]),
    .lb_s2_lane_o  (all_lb_s2_lane_o[2*1 +: 1]),
    .ww_valid_o    (all_ww_valid_o[2*1 +: 1]),
    .ww_to_f_o     (all_ww_to_f_o[2*1 +: 1]),
    .ww_f_col_o    (all_ww_f_col_o[2*11 +: 11]),
    .ww_to_s1_o    (all_ww_to_s1_o[2*1 +: 1]),
    .ww_to_s2_o    (all_ww_to_s2_o[2*1 +: 1]),
    .ww_s_word_o   (all_ww_s_word_o[2*9 +: 9]),
    .ww_data_o     (all_ww_data_o[2*8*125 +: 8*125]),
    .mac_valid_o   (all_mac_valid_o[2*1 +: 1]),
    .mac_last_o    (all_mac_last_o[2*1 +: 1]),
    .mac_w_o       (all_mac_w_o[2*32 +: 32]),
    .mac_tag_o     (all_mac_tag_o[2*33 +: 33]),
    .snap_valid_i  (snap_valid_i),
    .snap_i        (snap_i),
    .snap_tag_i    (snap_tag_i),
    .ls_we_o       (all_ls_we_o[2*1 +: 1]),
    .ls_lane_o     (all_ls_lane_o[2*7 +: 7]),
    .ls_addend_o   (all_ls_addend_o[2*20 +: 20]),
    .ls_clear_o    (all_ls_clear_o[2*1 +: 1]),
    .ls_rd_lane_o  (all_ls_rd_lane_o[2*7 +: 7]),
    .ls_rd_sum_i   (ls_rd_sum_i),
    .id_token_o    (all_id_token_o[2*7 +: 7]),
    .id_i          (id_i),
    .attn_req_o    (all_attn_req[2*128 +: 128]),
    .attn_rsp_i    (128'd0)
  );

  npu_qk_seam #(.MAC_LANES(MAC_LANES)) u_qk_softmax (
    .clk           (clk),
    .rst_n         (rst_n),
    .start_i       (start[3]),
    .opcode_i      (opcode_i),
    .abort_i       (abort_i),
    .done_o        (done_all[3]),
    .regs_i        (regs_i),
    .dr_req_o      (all_dr_req_o[3*1 +: 1]),
    .dr_addr_o     (all_dr_addr_o[3*32 +: 32]),
    .dr_beats_o    (all_dr_beats_o[3*9 +: 9]),
    .dr_ack_i      (dr_ack_i),
    .dr_valid_i    (dr_valid_i),
    .dr_data_i     (dr_data_i),
    .dr_pop_o      (all_dr_pop_o[3*1 +: 1]),
    .f_re_o        (all_f_re_o[3*1 +: 1]),
    .f_raddr_o     (all_f_raddr_o[3*9 +: 9]),
    .f_rdata_i     (f_rdata_i),
    .s1_re_o       (all_s1_re_o[3*1 +: 1]),
    .s1_raddr_o    (all_s1_raddr_o[3*9 +: 9]),
    .s1_rdata_i    (s1_rdata_i),
    .s2_re_o       (all_s2_re_o[3*1 +: 1]),
    .s2_raddr_o    (all_s2_raddr_o[3*9 +: 9]),
    .s2_rdata_i    (s2_rdata_i),
    .s2_pair_o     (all_s2_pair_o[3*6 +: 6]),
    .s2_pair_data_i(s2_pair_data_i),
    .lb_valid_o    (all_lb_valid_o[3*2 +: 2]),
    .lb_pair_o     (all_lb_pair_o[3*6 +: 6]),
    .lb_data_o     (all_lb_data_o[3*16 +: 16]),
    .lb_last_o     (all_lb_last_o[3*1 +: 1]),
    .lb_to_f_o     (all_lb_to_f_o[3*1 +: 1]),
    .lb_f_col_o    (all_lb_f_col_o[3*11 +: 11]),
    .lb_to_s1_o    (all_lb_to_s1_o[3*1 +: 1]),
    .lb_to_s2_o    (all_lb_to_s2_o[3*1 +: 1]),
    .lb_s_word_o   (all_lb_s_word_o[3*9 +: 9]),
    .lb_s2_lane_o  (all_lb_s2_lane_o[3*1 +: 1]),
    .ww_valid_o    (all_ww_valid_o[3*1 +: 1]),
    .ww_to_f_o     (all_ww_to_f_o[3*1 +: 1]),
    .ww_f_col_o    (all_ww_f_col_o[3*11 +: 11]),
    .ww_to_s1_o    (all_ww_to_s1_o[3*1 +: 1]),
    .ww_to_s2_o    (all_ww_to_s2_o[3*1 +: 1]),
    .ww_s_word_o   (all_ww_s_word_o[3*9 +: 9]),
    .ww_data_o     (all_ww_data_o[3*8*125 +: 8*125]),
    .mac_valid_o   (all_mac_valid_o[3*1 +: 1]),
    .mac_last_o    (all_mac_last_o[3*1 +: 1]),
    .mac_w_o       (all_mac_w_o[3*32 +: 32]),
    .mac_tag_o     (all_mac_tag_o[3*33 +: 33]),
    .snap_valid_i  (snap_valid_i),
    .snap_pair_i   (snap_pair_i),
    .snap_tag_i    (snap_tag_i),
    .ls_we_o       (all_ls_we_o[3*1 +: 1]),
    .ls_lane_o     (all_ls_lane_o[3*7 +: 7]),
    .ls_addend_o   (all_ls_addend_o[3*20 +: 20]),
    .ls_clear_o    (all_ls_clear_o[3*1 +: 1]),
    .ls_rd_lane_o  (all_ls_rd_lane_o[3*7 +: 7]),
    .ls_rd_sum_i   (ls_rd_sum_i),
    .id_token_o    (all_id_token_o[3*7 +: 7]),
    .id_i          (id_i),
    .attn_req_o    (all_attn_req[3*128 +: 128]),
    .attn_rsp_i    (qk_attn_rsp_i)
  );

  npu_pv #(.MAC_LANES(MAC_LANES), .DRAIN(2), .SHARED_DRAIN(1), .SHARED_S2(1)) u_pv (
    .shared_codes_i(pv_codes_i), .shared_weights_i(pv_weights_i),
    .clk           (clk),
    .rst_n         (rst_n),
    .start_i       (start[4]),
    .opcode_i      (opcode_i),
    .abort_i       (abort_i),
    .done_o        (done_all[4]),
    .regs_i        (regs_i),
    .dr_req_o      (all_dr_req_o[4*1 +: 1]),
    .dr_addr_o     (all_dr_addr_o[4*32 +: 32]),
    .dr_beats_o    (all_dr_beats_o[4*9 +: 9]),
    .dr_ack_i      (dr_ack_i),
    .dr_valid_i    (dr_valid_i),
    .dr_data_i     (dr_data_i),
    .dr_pop_o      (all_dr_pop_o[4*1 +: 1]),
    .f_re_o        (all_f_re_o[4*1 +: 1]),
    .f_raddr_o     (all_f_raddr_o[4*9 +: 9]),
    .f_rdata_i     (f_rdata_i),
    .s1_re_o       (all_s1_re_o[4*1 +: 1]),
    .s1_raddr_o    (all_s1_raddr_o[4*9 +: 9]),
    .s1_rdata_i    (s1_rdata_i),
    .s2_re_o       (all_s2_re_o[4*1 +: 1]),
    .s2_raddr_o    (all_s2_raddr_o[4*9 +: 9]),
    .s2_rdata_i    (s2_rdata_i),
    .s2_pair_o     (all_s2_pair_o[4*6 +: 6]),
    .s2_pair_data_i(s2_pair_data_i),
    .lb_valid_o    (all_lb_valid_o[4*2 +: 2]),
    .lb_pair_o     (all_lb_pair_o[4*6 +: 6]),
    .lb_data_o     (all_lb_data_o[4*16 +: 16]),
    .lb_last_o     (all_lb_last_o[4*1 +: 1]),
    .lb_to_f_o     (all_lb_to_f_o[4*1 +: 1]),
    .lb_f_col_o    (all_lb_f_col_o[4*11 +: 11]),
    .lb_to_s1_o    (all_lb_to_s1_o[4*1 +: 1]),
    .lb_to_s2_o    (all_lb_to_s2_o[4*1 +: 1]),
    .lb_s_word_o   (all_lb_s_word_o[4*9 +: 9]),
    .lb_s2_lane_o  (all_lb_s2_lane_o[4*1 +: 1]),
    .ww_valid_o    (all_ww_valid_o[4*1 +: 1]),
    .ww_to_f_o     (all_ww_to_f_o[4*1 +: 1]),
    .ww_f_col_o    (all_ww_f_col_o[4*11 +: 11]),
    .ww_to_s1_o    (all_ww_to_s1_o[4*1 +: 1]),
    .ww_to_s2_o    (all_ww_to_s2_o[4*1 +: 1]),
    .ww_s_word_o   (all_ww_s_word_o[4*9 +: 9]),
    .ww_data_o     (all_ww_data_o[4*8*125 +: 8*125]),
    .mac_valid_o   (all_mac_valid_o[4*1 +: 1]),
    .mac_last_o    (all_mac_last_o[4*1 +: 1]),
    .mac_w_o       (all_mac_w_o[4*32 +: 32]),
    .mac_tag_o     (all_mac_tag_o[4*33 +: 33]),
    .snap_valid_i  (snap_valid_i),
    .snap_i        (snap_i),
    .snap_tag_i    (snap_tag_i),
    .ls_we_o       (all_ls_we_o[4*1 +: 1]),
    .ls_lane_o     (all_ls_lane_o[4*7 +: 7]),
    .ls_addend_o   (all_ls_addend_o[4*20 +: 20]),
    .ls_clear_o    (all_ls_clear_o[4*1 +: 1]),
    .ls_rd_lane_o  (all_ls_rd_lane_o[4*7 +: 7]),
    .ls_rd_sum_i   (ls_rd_sum_i),
    .id_token_o    (all_id_token_o[4*7 +: 7]),
    .id_i          (id_i),
    .attn_req_o    (all_attn_req[4*128 +: 128]),
    .attn_rsp_i    (pv_attn_rsp_i)
  );

  // The OR of the engines' outputs.
  integer k;
  reg dr_req_o_or;
  reg [31:0] dr_addr_o_or;
  reg [8:0] dr_beats_o_or;
  reg dr_pop_o_or;
  reg f_re_o_or;
  reg [8:0] f_raddr_o_or;
  reg s1_re_o_or;
  reg [8:0] s1_raddr_o_or;
  reg s2_re_o_or;
  reg [8:0] s2_raddr_o_or;
  reg [5:0] s2_pair_o_or;
  reg [1:0] lb_valid_o_or;
  reg [5:0] lb_pair_o_or;
  reg [15:0] lb_data_o_or;
  reg lb_last_o_or;
  reg lb_to_f_o_or;
  reg [10:0] lb_f_col_o_or;
  reg lb_to_s1_o_or;
  reg lb_to_s2_o_or;
  reg [8:0] lb_s_word_o_or;
  reg lb_s2_lane_o_or;
  reg ww_valid_o_or;
  reg ww_to_f_o_or;
  reg [10:0] ww_f_col_o_or;
  reg ww_to_s1_o_or;
  reg ww_to_s2_o_or;
  reg [8:0] ww_s_word_o_or;
  reg [8*125-1:0] ww_data_o_or;
  reg mac_valid_o_or;
  reg mac_last_o_or;
  reg [31:0] mac_w_o_or;
  reg [32:0] mac_tag_o_or;
  reg ls_we_o_or;
  reg [6:0] ls_lane_o_or;
  reg [19:0] ls_addend_o_or;
  reg ls_clear_o_or;
  reg [6:0] ls_rd_lane_o_or;
  reg [6:0] id_token_o_or;
  always @(*) begin
    dr_req_o_or = 0;
    dr_addr_o_or = 0;
    dr_beats_o_or = 0;
    dr_pop_o_or = 0;
    f_re_o_or = 0;
    f_raddr_o_or = 0;
    s1_re_o_or = 0;
    s1_raddr_o_or = 0;
    s2_re_o_or = 0;
    s2_raddr_o_or = 0;
    s2_pair_o_or = 0;
    lb_valid_o_or = 0;
    lb_pair_o_or = 0;
    lb_data_o_or = 0;
    lb_last_o_or = 0;
    lb_to_f_o_or = 0;
    lb_f_col_o_or = 0;
    lb_to_s1_o_or = 0;
    lb_to_s2_o_or = 0;
    lb_s_word_o_or = 0;
    lb_s2_lane_o_or = 0;
    ww_valid_o_or = 0;
    ww_to_f_o_or = 0;
    ww_f_col_o_or = 0;
    ww_to_s1_o_or = 0;
    ww_to_s2_o_or = 0;
    ww_s_word_o_or = 0;
    ww_data_o_or = 0;
    mac_valid_o_or = 0;
    mac_last_o_or = 0;
    mac_w_o_or = 0;
    mac_tag_o_or = 0;
    ls_we_o_or = 0;
    ls_lane_o_or = 0;
    ls_addend_o_or = 0;
    ls_clear_o_or = 0;
    ls_rd_lane_o_or = 0;
    id_token_o_or = 0;
    for (k = 0; k < ENGINES; k = k + 1) begin
      dr_req_o_or = dr_req_o_or | all_dr_req_o[k*1 +: 1];
      dr_addr_o_or = dr_addr_o_or | all_dr_addr_o[k*32 +: 32];
      dr_beats_o_or = dr_beats_o_or | all_dr_beats_o[k*9 +: 9];
      dr_pop_o_or = dr_pop_o_or | all_dr_pop_o[k*1 +: 1];
      f_re_o_or = f_re_o_or | all_f_re_o[k*1 +: 1];
      f_raddr_o_or = f_raddr_o_or | all_f_raddr_o[k*9 +: 9];
      s1_re_o_or = s1_re_o_or | all_s1_re_o[k*1 +: 1];
      s1_raddr_o_or = s1_raddr_o_or | all_s1_raddr_o[k*9 +: 9];
      s2_re_o_or = s2_re_o_or | all_s2_re_o[k*1 +: 1];
      s2_raddr_o_or = s2_raddr_o_or | all_s2_raddr_o[k*9 +: 9];
      s2_pair_o_or = s2_pair_o_or | all_s2_pair_o[k*6 +: 6];
      lb_valid_o_or = lb_valid_o_or | all_lb_valid_o[k*2 +: 2];
      lb_pair_o_or = lb_pair_o_or | all_lb_pair_o[k*6 +: 6];
      lb_data_o_or = lb_data_o_or | all_lb_data_o[k*16 +: 16];
      lb_last_o_or = lb_last_o_or | all_lb_last_o[k*1 +: 1];
      lb_to_f_o_or = lb_to_f_o_or | all_lb_to_f_o[k*1 +: 1];
      lb_f_col_o_or = lb_f_col_o_or | all_lb_f_col_o[k*11 +: 11];
      lb_to_s1_o_or = lb_to_s1_o_or | all_lb_to_s1_o[k*1 +: 1];
      lb_to_s2_o_or = lb_to_s2_o_or | all_lb_to_s2_o[k*1 +: 1];
      lb_s_word_o_or = lb_s_word_o_or | all_lb_s_word_o[k*9 +: 9];
      lb_s2_lane_o_or = lb_s2_lane_o_or | all_lb_s2_lane_o[k*1 +: 1];
      ww_valid_o_or = ww_valid_o_or | all_ww_valid_o[k*1 +: 1];
      ww_to_f_o_or = ww_to_f_o_or | all_ww_to_f_o[k*1 +: 1];
      ww_f_col_o_or = ww_f_col_o_or | all_ww_f_col_o[k*11 +: 11];
      ww_to_s1_o_or = ww_to_s1_o_or | all_ww_to_s1_o[k*1 +: 1];
      ww_to_s2_o_or = ww_to_s2_o_or | all_ww_to_s2_o[k*1 +: 1];
      ww_s_word_o_or = ww_s_word_o_or | all_ww_s_word_o[k*9 +: 9];
      ww_data_o_or = ww_data_o_or | all_ww_data_o[k*8*125 +: 8*125];
      mac_valid_o_or = mac_valid_o_or | all_mac_valid_o[k*1 +: 1];
      mac_last_o_or = mac_last_o_or | all_mac_last_o[k*1 +: 1];
      mac_w_o_or = mac_w_o_or | all_mac_w_o[k*32 +: 32];
      mac_tag_o_or = mac_tag_o_or | all_mac_tag_o[k*33 +: 33];
      ls_we_o_or = ls_we_o_or | all_ls_we_o[k*1 +: 1];
      ls_lane_o_or = ls_lane_o_or | all_ls_lane_o[k*7 +: 7];
      ls_addend_o_or = ls_addend_o_or | all_ls_addend_o[k*20 +: 20];
      ls_clear_o_or = ls_clear_o_or | all_ls_clear_o[k*1 +: 1];
      ls_rd_lane_o_or = ls_rd_lane_o_or | all_ls_rd_lane_o[k*7 +: 7];
      id_token_o_or = id_token_o_or | all_id_token_o[k*7 +: 7];
    end
  end
  assign dr_req_o = dr_req_o_or;
  assign dr_addr_o = dr_addr_o_or;
  assign dr_beats_o = dr_beats_o_or;
  assign dr_pop_o = dr_pop_o_or;
  assign f_re_o = f_re_o_or;
  assign f_raddr_o = f_raddr_o_or;
  assign s1_re_o = s1_re_o_or;
  assign s1_raddr_o = s1_raddr_o_or;
  assign s2_re_o = s2_re_o_or;
  assign s2_raddr_o = s2_raddr_o_or;
  assign s2_pair_o = s2_pair_o_or;
  assign lb_valid_o = lb_valid_o_or;
  assign lb_pair_o = lb_pair_o_or;
  assign lb_data_o = lb_data_o_or;
  assign lb_last_o = lb_last_o_or;
  assign lb_to_f_o = lb_to_f_o_or;
  assign lb_f_col_o = lb_f_col_o_or;
  assign lb_to_s1_o = lb_to_s1_o_or;
  assign lb_to_s2_o = lb_to_s2_o_or;
  assign lb_s_word_o = lb_s_word_o_or;
  assign lb_s2_lane_o = lb_s2_lane_o_or;
  assign ww_valid_o = ww_valid_o_or || context_write;
  assign ww_to_f_o = ww_to_f_o_or || context_write;
  assign ww_f_col_o = ww_f_col_o_or | context_write_col;
  assign ww_to_s1_o = ww_to_s1_o_or;
  assign ww_to_s2_o = ww_to_s2_o_or;
  assign ww_s_word_o = ww_s_word_o_or;
  assign ww_data_o = ww_data_o_or;
  assign mac_valid_o = mac_valid_o_or;
  assign mac_last_o = mac_last_o_or;
  assign mac_w_o = mac_w_o_or;
  assign mac_tag_o = mac_tag_o_or;
  assign ls_we_o = ls_we_o_or;
  assign ls_lane_o = ls_lane_o_or;
  assign ls_addend_o = ls_addend_o_or;
  assign ls_clear_o = ls_clear_o_or;
  assign ls_rd_lane_o = ls_rd_lane_o_or;
  assign id_token_o = id_token_o_or;
  assign qk_attn_req_o = all_attn_req[3*128 +: 128];
  assign pv_attn_req_o = all_attn_req[4*128 +: 128] | {110'd0, context_read_addr, 9'd0};

endmodule
