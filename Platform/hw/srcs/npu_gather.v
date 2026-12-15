// Embedding GATHER. Fetch embedding[id[t]] and position[t] in that order.
// Pair their words, issue four byte pairs into the shared residual ADD,
// and commit each result to one S2 lane and its cross-op sum. The DDR
// request, FIFO fill and ADD issue stages can all stall independently.
module npu_gather #(
  parameter MAC_LANES = 125
) (
  input                       clk,
  input                       rst_n,
  // Shared ADD: prologue busy, byte issue, and fixed-latency result.
  input                       add_loading_i,
  output reg                  add_issue_o,
  output     [7:0]            add_a_o, add_b_o,
  input                       add_valid_i,
  input      [7:0]            add_y_i,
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
  input      [26*MAC_LANES-1:0] snap_i,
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

  wire [6:0] lanes = regs_i[32*0 +: 7];
  wire [9:0] width_bytes = regs_i[32*4 +: 10];
  wire [7:0] row_beats = width_bytes[9:2];
  wire [31:0] table_base = regs_i[32*6 +: 32];
  wire [31:0] position_base = regs_i[32*17 +: 32];

  localparam IDLE = 0, ACTIVE = 1, COMMIT = 2, DONE = 3;
  reg [1:0] state;
  wire active = state == ACTIVE;
  wire writing = active && add_valid_i;
  wire empty_row = active && !add_loading_i && row_beats == 0;
  reg [8:0] column;
  reg [6:0] write_token;
  wire last_column = column == width_bytes[8:0] - 1'b1;
  wire end_row = (writing && last_column) || empty_row;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) state <= IDLE;
    else if (abort_i) state <= IDLE;
    else case (state)
      IDLE: if (start_i) state <= ACTIVE;
      ACTIVE: if (end_row && write_token == lanes - 1'b1) state <= COMMIT;
      COMMIT: state <= DONE;  // Last byte travels through group and word regs.
      DONE: state <= IDLE;
    endcase
  end
  assign done_o = state == DONE;

  // Token id is registered by NPU. Overlap an eight-edge Horner product
  // (id times row length in beats) with the previous DDR request. No DSP.
  localparam GET_ID = 0, OFFSET = 1, EMBEDDING = 2, POSITION = 3, FINISHED = 4;
  reg [2:0] request_state;
  reg [6:0] request_token;
  reg [2:0] bit_index;
  reg [23:0] word_offset;
  reg [31:0] position_addr;
  wire request = active && !add_loading_i && row_beats != 0 &&
                 (request_state == EMBEDDING || request_state == POSITION);
  wire [31:0] embedding_addr = table_base + {6'd0, word_offset, 2'b00};
  assign id_token_o = active ? request_token : 7'd0;
  assign dr_req_o = request;
  assign dr_addr_o = !request ? 32'd0 :
                     request_state == POSITION ? position_addr : embedding_addr;
  assign dr_beats_o = request ? {1'b0, row_beats} : 9'd0;

  always @(posedge clk) begin
    if (start_i) begin
      request_state <= GET_ID;
      request_token <= 0;
      position_addr <= position_base;
    end else if (active) begin
      case (request_state)
        GET_ID: begin
          word_offset <= 0;
          bit_index <= 7;
          request_state <= OFFSET;
        end
        OFFSET: begin
          word_offset <= {word_offset[22:0], 1'b0} +
                         (row_beats[bit_index] ? {8'd0, id_i} : 24'd0);
          bit_index <= bit_index - 1'b1;
          if (bit_index == 0) request_state <= EMBEDDING;
        end
        EMBEDDING: if (request && dr_ack_i) request_state <= POSITION;
        POSITION: if (request && dr_ack_i) begin
          request_state <= request_token == lanes - 1'b1 ? FINISHED : GET_ID;
          request_token <= request_token + 1'b1;
          position_addr <= position_addr + {22'd0, width_bytes};
        end
        default: ;
      endcase
    end
  end

  // Two 128-word rings. While token t's bytes issue, the reader can
  // already fill the freed entries with t+1. The wrap bit distinguishes
  // full and empty. Both heads advance together on the first byte.
  (* ram_style = "distributed" *) reg [31:0] embeddings [0:127];
  (* ram_style = "distributed" *) reg [31:0] positions [0:127];
  reg [7:0] emb_wr, pos_wr, rd;
  reg position_beat;
  reg [6:0] beat;
  wire [7:0] wr = position_beat ? pos_wr : emb_wr;
  wire full = wr == {~rd[7], rd[6:0]};
  assign dr_pop_o = active && !add_loading_i && dr_valid_i && !full;
  reg [1:0] slot;
  wire take = active && slot == 0 && rd != emb_wr && rd != pos_wr;
  always @(posedge clk) begin
    if (start_i) begin
      rd <= 0;
      emb_wr <= 0;
      pos_wr <= 0;
      position_beat <= 0;
      beat <= 0;
      slot <= 0;
    end else begin
      if (dr_pop_o) begin
        if (position_beat) pos_wr <= pos_wr + 1'b1;
        else emb_wr <= emb_wr + 1'b1;
        if (beat == row_beats[6:0] - 1'b1) begin
          position_beat <= !position_beat;
          beat <= 0;
        end else beat <= beat + 1'b1;
      end
      if (take) rd <= rd + 1'b1;
      if (take || slot != 0) slot <= slot + 1'b1;
    end
  end

  // c0: pop one word from each ring. c1..c4: low byte first into ADD.
  // Advance output coordinates only on valid results, including DDR bubbles.
  reg [31:0] emb_word, pos_word;
  always @(posedge clk) begin
    if (dr_pop_o && !position_beat) embeddings[emb_wr[6:0]] <= dr_data_i;
    if (dr_pop_o && position_beat) positions[pos_wr[6:0]] <= dr_data_i;
    emb_word <= take ? embeddings[rd[6:0]] : {8'd0, emb_word[31:8]};
    pos_word <= take ? positions[rd[6:0]] : {8'd0, pos_word[31:8]};
  end
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) add_issue_o <= 0;
    else add_issue_o <= !abort_i && active && (take || slot != 0);
  end
  assign add_a_o = add_issue_o ? emb_word[7:0] : 8'd0;
  assign add_b_o = add_issue_o ? pos_word[7:0] : 8'd0;

  always @(posedge clk) begin
    if (start_i) begin
      column <= 0;
      write_token <= 0;
    end else if (end_row) begin
      column <= 0;
      write_token <= write_token + 1'b1;
    end else if (writing) column <= column + 1'b1;
  end

  assign lb_valid_o = writing ? (write_token[0] ? 2'b10 : 2'b01) : 2'b00;
  assign lb_pair_o = writing ? write_token[6:1] : 6'd0;
  assign lb_data_o = writing ? {2{add_y_i}} : 16'd0;
  assign lb_to_s2_o = writing;
  assign lb_s_word_o = writing ? column : 9'd0;
  assign lb_s2_lane_o = writing;
  assign ls_we_o = writing || empty_row;
  assign ls_lane_o = ls_we_o ? write_token : 7'd0;
  assign ls_addend_o = writing ? {{12{add_y_i[7]}}, add_y_i} : 20'd0;
  assign ls_clear_o = ls_we_o && column == 0;

  assign f_re_o       = 1'b0;
  assign f_raddr_o    = 9'd0;
  assign s1_re_o      = 1'b0;
  assign s1_raddr_o   = 9'd0;
  assign s2_re_o      = 1'b0;
  assign s2_raddr_o   = 9'd0;
  assign s2_pair_o    = 6'd0;
  assign lb_last_o    = 1'b0;
  assign lb_to_f_o    = 1'b0;
  assign lb_f_col_o   = 11'd0;
  assign lb_to_s1_o   = 1'b0;
  assign ww_valid_o   = 1'b0;
  assign ww_to_f_o    = 1'b0;
  assign ww_f_col_o   = 11'd0;
  assign ww_to_s1_o   = 1'b0;
  assign ww_to_s2_o   = 1'b0;
  assign ww_s_word_o  = 9'd0;
  assign ww_data_o    = {8*125{1'b0}};
  assign mac_valid_o  = 1'b0;
  assign mac_last_o   = 1'b0;
  assign mac_w_o      = 32'd0;
  assign mac_tag_o    = 33'd0;
  assign ls_rd_lane_o = 7'd0;
  assign attn_req_o   = 128'd0;

endmodule
