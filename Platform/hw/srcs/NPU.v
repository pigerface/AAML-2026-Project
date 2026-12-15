`timescale 1ns / 1ps
// NPU: the BERT-Medium accelerator. It decodes the NPU instructions, owns
// the activation stores and runs the FC datapath (kOpFc) on
// NPU_MAC_LANES = 125 lanes, with the drain-side fanout cut (group
// registers in front of the word registers, a two-level snapshot mux).
// ENABLE_BMM=1 adds the legacy BATCH_MATMUL sequencer on the FC datapath.
// npu_engines dispatches the other implemented RUN opcodes and shares
// the store ports, engine DDR reader and lane sums with the FC hooks.
//
// Purpose
//   Decodes every NPU instruction (opcodes, registers and flags are
//   numbered in sw/tflm_patches/.../reference/npu/
//   npu_isa.h) and owns the three activation stores F (4 banks), S1 and S2,
//   125 lanes x 512 words each. The CPU moves data in and out of the stores
//   4 bytes at a time with STORE_WRITE and STORE_READ. RUN kOpFc streams an
//   FC's bias and weights from DDR (npu_fc_reader), multiplies them with F
//   (npu_mac_array_v2), requantizes each row (npu_fc_drain) and writes the
//   result to a store or to rd. With ENABLE_BMM=0 (default), kOpBmm ends as
//   an unknown RUN (one cycle, rd = 0). RUN starts the selected GATHER,
//   LayerNorm, COPY, QK-softmax, PV or MAP engine and waits for done. GATHER borrows
//   the residual ADD. npu_engines.v lists the engines and their opcodes.
//   kOpContextUniform broadcasts requantized V column sums.
//
// CPU interface (CUSTOM-0, .insn r 0x0B, funct3, funct7, rd, rs1, rs2)
//   Backend_top.v registers rs1_i, rs2_i, funct3_i and funct7_i and holds
//   them until the next NPU instruction; NPU_start is high for one cycle.
//   The CPU stalls until NPU_done, which is high for exactly one cycle per
//   NPU_start; NPU_out is rd and is valid while NPU_done is high.
//
//   funct3  name         cycles  effect
//   0       STUB         1       rd = rs1 + rs2 + funct7 (the template stub,
//                                kept for the l -> a platform test)
//   1       SETREG       1       reg[funct7] = rs1, reg[funct7 + 1] = rs2
//   2       RUN          1+      funct7 = opcode. kOpFc runs the FC,
//                                engine opcodes start their engine, and
//                                ENABLE_BMM=1 enables kOpBmm. Unknown opcodes
//                                return rd = 0.
//                                Opcode 127 (kOpHang, test only) never
//                                finishes: the timeout ends it
//   3       IDS          1       id[2p] = rs1[15:0], id[2p+1] = rs1[31:16],
//                                p = rs2 (0..62)
//   4       RESET        1       registers, ids, status and the cross-op
//                                state to 0; the stores and word registers
//                                keep their contents
//   5       STORE_WRITE  7       4 bytes of rs1 into one lane of a store
//   6       STORE_READ   4 or 7  rd = 4 bytes of one lane of a store; store
//                                0 returns the status word
//   7..15   undefined    1       rd = 0
//   "cycles" counts from the NPU_start cycle to the NPU_done cycle; for
//   STORE_READ the first number is F, the second S1/S2 (measured with
//   the testbench in simulation). STORE_WRITE F writes the 4
//   banks one after the other, like the words of S1 and S2
//   (the write path below).
//
//   rs2 of STORE_WRITE / STORE_READ: store in bits 31..28 (1 F, 2 S1, 3 S2),
//   lane in bits 22..16, index in bits 11..0. The 4 bytes are 4 entries in a
//   row of the lane: F columns 4w..4w+3 (word w = index[10:2], one byte from
//   each bank); S1/S2 words 4g..4g+3 (g = index[8:2]). Byte i of rs1 / rd
//   is entry i. Lanes 125..127 and stores 4..15 write nothing and read 0.
//
//   Status word bit 0: an instruction was ended by the timeout since the
//   last RESET (or hardware reset).
//
// Whole-word stores and the word registers
//   F's banks and S1 have no write enable per lane (14 RAMB36 each instead
//   of 16, npu_word_store.v); only S2 has one. Every store
//   write therefore takes its data from a 125-lane word register: wr[b] for
//   F bank b, wr[0] for S1 and S2. A write first loads the new bytes into
//   the register and then writes the register to the store word, so the
//   other lanes of an F or S1 word get what the register last held for
//   them. To fill F the CPU writes word by word, all lanes of a word back
//   to back. The C model mirrors the registers for
//   the CPU and the FC; an engine's writes leave the lanes past Lanes
//   undefined.
//
// The write path
//   Every store write goes through one pipeline. Cycle c0: a source puts a
//   load into it, one of
//     a lane-byte load: up to two bytes of lane pair p (lanes 2p, 2p + 1),
//       for the CPU (one byte a step), the FC drain (one byte a cycle) and
//       the engines' lane-byte port (lb_*, up to two a cycle);
//     a word load: all 125 lanes at once, the engines' word port (ww_*),
//       whose data comes one cycle after ww_valid_o;
//   with the word registers it loads (F bank b -> wr[b]; S1, S2 -> wr[0])
//   and, on the last load of a word, a commit (which stores and words to
//   write). c1: the group registers (16 groups of 8 lanes) hold the load
//   bits, the lane hits and the two bytes; the word registers load at the
//   end of c1. c2: the stores write from the word registers. S2 writes all
//   lanes, or only the lanes loaded in c1 (the CPU, and lb_s2_lane_o).
//
//   The word registers' input is D[l] = ww_data[l] | grp_bytes[8 (l % 2)],
//   the same for the 4 banks, with the clock enable grp_load[b] & hit[l].
//   This is the LUT-cheapest word path: one 2-input OR per lane bit (1,000,
//   which Vivado packs two to a LUT6), because
//     - the engines' word is 0 except in the cycle after ww_valid_o and the
//       group bytes are 0 in that cycle (a word load carries no bytes), so
//       an OR replaces a multiplexer and needs no select;
//     - the bytes are bank independent: the CPU's F write loads one bank a
//       step instead of 4 bytes into 4 banks at once, which would need a
//       byte per bank in the group registers and a 4 x 1,000-bit input
//       instead of 1,000;
//     - a multiplexer at the stores' write data (word or wr[b]) would cost
//       4,000 + 1,000 bits.
//   Rule: a lane-byte load and a word load never come in the same cycle.
//
// RUN kOpFc
//   Implemented: registers Lanes, Src (F), Dst (none, F, S1, S2), K, Rows,
//   WeightAddr, BiasAddr, Mult, Shift, OutZp, ActMin, Split, InOff, and
//   flags kFcResult, kFcResidual, kFcQSum and kFcColSum (see the hooks
//   below), kFcZeroMap, kFcLiveSumW and kFcSparse (sparse FC, below). The FC computes
//   lanes 0..min(Lanes, NPU_MAC_LANES)-1; the other bytes come from the word register
//   (undefined). F columns written by the FC must
//   not be among its input columns: a row's word is written up to
//   Lanes + 20 cycles after the row ended, while the next rows already read
//   F. Cycle by cycle:
//     1. wait until no read of an earlier op is still in flight, and until
//        the inline hook's prologue is done (pre_busy);
//     2. one flush beat (weight 0, row end) clears the accumulators, which
//        have no reset (they may hold old sums); the drain drops its row;
//     3. per row: pop the bias beat, then K / 4 weight beats; each weight
//        beat reads word Src / 4 + j of the 4 F banks (2 cycles), so the
//        beat waits 1 cycle in w_d1 before the MAC array's broadcast and
//        its control 2 cycles; the last beat ends the row. A row end waits
//        until the previous one is at least min(Lanes, NPU_MAC_LANES)
//        cycles old, so the drain has read every lane of the snapshot;
//     4. the drain's bytes go through the inline hook (npu_residual) into
//        the write path, lane by lane; the row's last lane commits the word;
//     5. NPU_done the cycle after the last row's word is written.
//   Per row that is K / 4 + 1 cycles when the reader keeps up (the bias
//   beat costs the extra cycle), as the model's cycle estimate assumes.
//
// The sparse FFN output FC
//   kFcZeroMap  npu_zero_map records, for each row, whether every active
//               lane's drain byte was OutZp: zero[row]. RESET clears the
//               map in 512 cycles; an FC waits for that.
//   kFcSparse   before the FC streams, npu_fc_runs turns the map into the
//               row's runs of live beats (beat j is dead when zero[4j ..
//               4j + 3] are all set), merged across single dead beats. The
//               reader requests only the runs; the consumer below sends the
//               live beats to the MAC array, drops a merged dead beat, and
//               ends a row without runs with one zero beat. The F word of a
//               beat stays Src / 4 + j. A dense FC is one run of every beat,
//               with the same requests and cycles as before.
//   kFcLiveSumW npu_fc_live_sum adds InOff * (the weights the row sent) to
//               the row's raw bias at the drain. Row ends are then at least
//               MIN_ROW_GAP cycles apart (only matters below 4 lanes).
//
// The FC drain's hooks
//   inline  npu_residual applies the configured ADD before the store write
//           and accumulates the written bytes for LayerNorm.
//   tap     npu_attn_hook accumulates raw Q and V projection bytes before
//           the inline hook. QK writes PSum alongside its P columns.
//
// Optional RUN kOpBmm (ENABLE_BMM=1)
//   X in F (lane j), W in S2 (lane i = row): out[j][i] =
//   clamp(MBQM(sum_k (W[i][k] - zw)(X[j][k] + io)) + OutZp). Registers
//   Lanes, Src (F), Dst, K (1..512), Rows (1..125), Mult, Shift, OutZp,
//   ActMin, InOff (io), Zp2 (zw), Aux (S2 word of W). It goes through the
//   same states as an FC (ST_FC_WAIT, ST_FC); npu_bmm_seq replaces the FC
//   consumer as the beat source (flush beat, per row K one-byte data beats
//   and ceil(K / 4) offset beats with -zw, bias io * the row's byte sum),
//   and Split and kFcResult are ignored. The reader stays idle.
//
// RUN of an engine opcode
//   NPU_start starts the selected engine (npu_engines.v). The NPU waits
//   in ST_ENG for its done_o. While an engine runs
//   it has the DDR reader, the store read ports, the S2 lane-pair
//   multiplexer, the write path, the MAC array's issue port, the lane sums
//   and the token ids.
//
// Timeout
//   Every instruction that takes more than one cycle counts its cycles. At
//   2^TIMEOUT_BITS cycles (26 bits: 0.89 s at 75 MHz; the longest real op
//   will be about 2^20) the NPU gives up: NPU_done with rd = 0 and the
//   status bit set, so a hung NPU can never stall the CPU forever.
//   An FC or an engine that times out stops issuing reads; the next op
//   waits for (FC reader) or drops (DDR reader) the reads already on the
//   bus.
//
// AXI master
//   Read only: AR and R carry the FC stream and the engines' reads; the NPU
//   never writes DDR (AW and W stay idle, BREADY high). The two readers
//   never have reads on the bus at the same time: an FC starts only when the
//   DDR reader is idle, and the DDR reader takes a request only while the
//   FC reader is idle; R goes to the FC reader while it is busy, else to
//   the DDR reader. RREADY is always high: each reader only asks for beats
//   its FIFO has room for. The port list is the template's, unchanged.
//
// Resets
//   Only the FSM and handshake bits use rst_n. Data registers (rd, the
//   latched command, the NPU registers, the ids, the word registers, the
//   datapath) do not; the RESET instruction clears what the interface says
//   it clears.
//
// Testbench backdoor (NPU_TESTBENCH, never synthesized)
//   The testbench writes and reads whole store words and the cross-op
//   state through the tb_* registers below, to load an op case. Built
//   without the define they are constant 0 and synthesis removes them.
module NPU (
  input clk,
  input rst_n,

  // CPU Interface //
  input      [31:0] rs1_i,
  input      [31:0] rs2_i,
  output reg [31:0] NPU_out,
  input             NPU_start,
  output reg        NPU_done,

  input [ 3:0] funct3_i,
  input [31:0] funct7_i,

  // AXI4 Master Interface (M_AXI) //
  // AW Channel
  output reg [31:0] M_AXI_AWADDR,
  output [7:0] M_AXI_AWLEN,
  output [2:0] M_AXI_AWSIZE,
  output [1:0] M_AXI_AWBURST,
  output M_AXI_AWLOCK,
  output [3:0] M_AXI_AWCACHE,
  output [2:0] M_AXI_AWPROT,
  output [3:0] M_AXI_AWQOS,
  output [15:0] M_AXI_AWUSER,
  output reg M_AXI_AWVALID,
  input M_AXI_AWREADY,
  // W Channel
  output reg [31:0] M_AXI_WDATA,
  output [3:0] M_AXI_WSTRB,
  output reg M_AXI_WLAST,
  output reg M_AXI_WVALID,
  input M_AXI_WREADY,

  // B Channel
  input [1:0] M_AXI_BRESP,
  input M_AXI_BVALID,
  output M_AXI_BREADY,

  // AR Channel
  output reg [31:0] M_AXI_ARADDR,
  output [7:0] M_AXI_ARLEN,
  output [2:0] M_AXI_ARSIZE,
  output [1:0] M_AXI_ARBURST,
  output M_AXI_ARLOCK,
  output [3:0] M_AXI_ARCACHE,
  output [2:0] M_AXI_ARPROT,
  output [3:0] M_AXI_ARQOS,
  output [15:0] M_AXI_ARUSER,
  output reg M_AXI_ARVALID,
  input M_AXI_ARREADY,

  // R Channel
  input [3:0] M_AXI_RID,
  input [31:0] M_AXI_RDATA,
  input [1:0] M_AXI_RRESP,
  input M_AXI_RLAST,
  input M_AXI_RVALID,
  output M_AXI_RREADY
);

  // 1 adds the legacy kOpBmm sequencer. The default firmware uses QK and PV.
  parameter ENABLE_BMM = 1'b0;


  // ----------------------------------------------------------- constants
  // The RTL testbench shortens the timeout with +define+NPU_TIMEOUT_BITS so
  // a hang ends after a few thousand cycles, and builds other lane counts
  // with +define+NPU_MAC_LANES. Defines, not parameters, so the block
  // design's module reference sees the template's NPU unchanged.
`ifdef NPU_TIMEOUT_BITS
  localparam TIMEOUT_BITS = `NPU_TIMEOUT_BITS;
`else
  localparam TIMEOUT_BITS = 26;
`endif
`ifdef NPU_MAC_LANES
  localparam MAC_LANES = `NPU_MAC_LANES;
`else
  localparam MAC_LANES = 125;
`endif

  localparam LANES = 125;
  localparam REG_COUNT = 18;  // kRegCount
  localparam ID_PAIRS = 63;   // IDS p = 0..62 carries ids 0..125
  localparam TAG_W = 33;      // MAC tag: {flush, bias[31:0]}

  // funct3 (NpuFunct3).
  localparam [3:0] F3_STUB        = 4'd0;
  localparam [3:0] F3_SET_REG     = 4'd1;
  localparam [3:0] F3_RUN         = 4'd2;
  localparam [3:0] F3_IDS         = 4'd3;
  localparam [3:0] F3_RESET       = 4'd4;
  localparam [3:0] F3_STORE_WRITE = 4'd5;
  localparam [3:0] F3_STORE_READ  = 4'd6;

  localparam [31:0] OP_FC   = 32'd1;    // kOpFc
  localparam [31:0] OP_BMM  = 32'd9;    // kOpBmm
  localparam [31:0] OP_HANG = 32'd127;  // kOpHang

  // Registers (NpuRegister) that the FC reads.
  localparam REG_LANES       = 0;
  localparam REG_SRC         = 2;
  localparam REG_DST         = 3;
  localparam REG_K           = 4;
  localparam REG_ROWS        = 5;
  localparam REG_WEIGHT_ADDR = 6;
  localparam REG_BIAS_ADDR   = 7;
  localparam REG_MULT        = 8;
  localparam REG_SHIFT       = 9;
  localparam REG_OUT_ZP      = 10;
  localparam REG_ACT_MIN     = 11;
  localparam REG_FLAGS       = 12;
  localparam REG_PARAM_ADDR  = 13;
  localparam REG_IN_OFF      = 14;
  localparam REG_SPLIT       = 15;
  localparam REG_ZP2         = 16;
  localparam REG_AUX         = 17;
  localparam FLAG_RESIDUAL   = 0;   // kFcResidual
  localparam FLAG_ZERO_MAP   = 3;   // kFcZeroMap
  localparam FLAG_LIVE_SUM_W = 4;   // kFcLiveSumW
  localparam FLAG_SPARSE     = 5;   // kFcSparse
  localparam FLAG_RESULT     = 6;   // kFcResult

  // Sparse FC: the run list's length (npu_fc_runs) and the shortest
  // distance between two row ends with kFcLiveSumW (npu_fc_live_sum).
  localparam RUN_SLOTS   = 128;
  localparam RUN_W       = $clog2(RUN_SLOTS);
  localparam [6:0] MIN_ROW_GAP = 7'd4;

  // Store numbers in rs2[31:28] and in kRegSrc / kRegDst (NpuStore).
  localparam [3:0] STORE_NONE = 4'd0;
  localparam [3:0] STORE_F    = 4'd1;
  localparam [3:0] STORE_S1   = 4'd2;
  localparam [3:0] STORE_S2   = 4'd3;

  localparam [2:0] ST_IDLE    = 3'd0;
  localparam [2:0] ST_WRITE   = 3'd1;  // STORE_WRITE: 4 loads, 4 writes
  localparam [2:0] ST_READ    = 3'd2;  // STORE_READ: issue, wait, collect
  localparam [2:0] ST_HANG    = 3'd3;  // kOpHang: wait for the timeout
  localparam [2:0] ST_FC_WAIT = 3'd4;  // kOpFc, kOpBmm: wait for idle
                                       // readers and the hook's prologue
  localparam [2:0] ST_FC      = 3'd5;  // kOpFc, kOpBmm: running
  localparam [2:0] ST_ENG     = 3'd6;  // an engine runs

  // ------------------------------------------------------- command decode
  // Instructions are decoded in the NPU_start cycle. Single-cycle ones take
  // effect at the end of that cycle; store instructions latch their operands
  // here so the stores see registered addresses and data.
  wire [3:0] start_store = rs2_i[31:28];
  wire [6:0] start_lane  = rs2_i[22:16];
  wire       start_store_valid = (start_store == STORE_F) ||
                                 (start_store == STORE_S1) ||
                                 (start_store == STORE_S2);

  reg [2:0]       state_r;
  reg [3:0]       cmd_store_r;
  reg [11:0]      cmd_index_r;
  reg [6:0]       cmd_lane_r;
  reg             cmd_lane_ok_r;   // Lane 0..124: the write changes a store.
  reg [31:0]      cmd_data_r;
  reg [2:0]       step_r;          // Cycle within a store instruction.
  reg [TIMEOUT_BITS-1:0] busy_cycles_r;
  reg             status_timeout_r;
  reg             op_bmm_r;        // The RUN is kOpBmm (else kOpFc).

  // The NPU registers (NpuRegister) and the token ids.
  reg [31:0]         reg_r [0:REG_COUNT-1];
  reg [31:0]         id_pair_r [0:ID_PAIRS-1];  // id[2p] | id[2p+1] << 16
  reg [ID_PAIRS-1:0] id_valid_r;  // Cleared by RESET: a cleared id reads 0.

  // The registers as one bus for the engines and the hooks: register r in
  // bits 32r + 31 .. 32r.
  wire [32*REG_COUNT-1:0] regs_flat;
  genvar ri;
  generate
    for (ri = 0; ri < REG_COUNT; ri = ri + 1) begin : g_regs_flat
      assign regs_flat[32*ri +: 32] = reg_r[ri];
    end
  endgenerate

  wire timed_out = &busy_cycles_r;
  wire idle_start = state_r == ST_IDLE && NPU_start;
  wire start_run = idle_start && funct3_i == F3_RUN;
  wire start_reset = idle_start && funct3_i == F3_RESET;
  // Discard in-flight control on the same edge that reports timeout or RESET.
  wire flush_command = start_reset || (state_r != ST_IDLE && timed_out);
  // in_fc: an FC or a BMM is running (they share the MAC array, the drain
  // and the row writes); in_fc_op / in_bmm tell which one feeds the beats.
  wire in_fc = state_r == ST_FC;
  wire in_fc_op = in_fc && !op_bmm_r;
  wire in_bmm = in_fc && op_bmm_r;
  wire in_fc_any = in_fc || state_r == ST_FC_WAIT;
  wire in_eng = state_r == ST_ENG;

  // ------------------------------------------------- FC: the registers
  // Stable for the whole op: SETREG cannot arrive while RUN is busy.
  wire [6:0] reg_lanes = reg_r[REG_LANES][6:0];
  // Lanes the datapath computes: min(Lanes, MAC_LANES), at least 1.
  wire [6:0] fc_lanes = (reg_lanes == 7'd0) ? 7'd1 :
                        (reg_lanes > MAC_LANES) ? MAC_LANES[6:0] : reg_lanes;
  wire [8:0]  fc_src_word = reg_r[REG_SRC][10:2];
  wire [3:0]  fc_dst_store = reg_r[REG_DST][31:28];
  wire [11:0] fc_dst_base = reg_r[REG_DST][11:0];
  wire [9:0]  fc_beats = reg_r[REG_K][11:2];
  wire [11:0] fc_rows = reg_r[REG_ROWS][11:0];
  wire [31:0] fc_split = reg_r[REG_SPLIT];
  wire        fc_result = reg_r[REG_FLAGS][FLAG_RESULT] && !op_bmm_r;
  wire        fc_live_sum = reg_r[REG_FLAGS][FLAG_LIVE_SUM_W] && !op_bmm_r;
  wire [9:0]  bmm_k = reg_r[REG_K][9:0];
  wire        mac_empty = fc_rows == 12'd0 ||
                          (op_bmm_r ? bmm_k == 10'd0 : fc_beats == 10'd0);

  // ------------------------------------------------- the two DDR readers
  // The FC reader streams kOpFc's bias and weights; the DDR reader serves
  // the engines and the inline hook. ST_FC_WAIT starts the MAC side only
  // when both are idle and the hook has finished its prologue.
  wire        rd_beat_valid;
  wire [31:0] rd_beat_data;
  wire        rd_beat_pop;
  wire        rd_idle;
  wire [31:0] rd_araddr;
  wire [7:0]  rd_arlen;
  wire        rd_arvalid;
  wire        dr_idle;
  wire        res_pre_busy;
  wire        runs_ready;
  wire        zm_busy;
  // Only an FC that writes the zero map waits for the clear after RESET
  // (512 cycles); a sparse FC waits through runs_ready (its scan stalls),
  // and every other FC never touches the map.
  wire        zm_wait = zm_busy && reg_r[REG_FLAGS][FLAG_ZERO_MAP] && !op_bmm_r;
  wire        fc_ready = rd_idle && dr_idle && !res_pre_busy && runs_ready &&
                         !zm_wait;
  wire        mac_start = (state_r == ST_FC_WAIT) && fc_ready &&
                          !mac_empty && !timed_out;
  wire        fc_start = mac_start && !op_bmm_r;
  wire        bmm_start = mac_start && op_bmm_r;
  wire        fc_abort = in_fc_any && timed_out;

  // ------------------------------------------ FC: which beats to read
  // Sparse FC. The zero map (written by a kFcZeroMap FC's drain, below)
  // and the run list built from it at the start of every FC.
  wire        fc_run_start = start_run && funct7_i == OP_FC;
  wire [8:0]  zm_beat;
  wire        zm_dead;
  wire [RUN_W:0]   runs_count;
  wire [8:0]       runs_last;
  wire [RUN_W-1:0] rd_run, cons_run;
  wire [8:0]       rd_run_first, rd_run_last, cons_run_first, cons_run_last;
  wire [8:0]       cons_live_beat;
  wire             cons_live;

  npu_fc_runs #(.SLOTS(RUN_SLOTS)) u_runs (
    .clk        (clk),
    .rst_n      (rst_n),
    .start_i    (fc_run_start),
    .sparse_i   (reg_r[REG_FLAGS][FLAG_SPARSE]),
    .beats_i    (fc_beats),
    .ready_o    (runs_ready),
    .zm_beat_o  (zm_beat),
    .zm_dead_i  (zm_dead),
    .zm_busy_i  (zm_busy),
    .runs_o     (runs_count),
    .last_o     (runs_last),
    .a_run_i    (rd_run),
    .a_first_o  (rd_run_first),
    .a_last_o   (rd_run_last),
    .b_run_i    (cons_run),
    .b_first_o  (cons_run_first),
    .b_last_o   (cons_run_last),
    .live_beat_i(cons_live_beat),
    .live_o     (cons_live)
  );

  npu_fc_reader #(.SLOTS(RUN_SLOTS)) u_reader (
    .clk          (clk),
    .rst_n        (rst_n),
    .start_i      (fc_start),
    .abort_i      (fc_abort),
    .bias_addr_i  (reg_r[REG_BIAS_ADDR]),
    .weight_addr_i(reg_r[REG_WEIGHT_ADDR]),
    .rows_i       (fc_rows),
    .beats_i      (fc_beats),
    .runs_i       (runs_count),
    .run_o        (rd_run),
    .run_first_i  (rd_run_first),
    .run_last_i   (rd_run_last),
    .beat_valid_o (rd_beat_valid),
    .beat_data_o  (rd_beat_data),
    .beat_pop_i   (rd_beat_pop),
    .idle_o       (rd_idle),
    .araddr_o     (rd_araddr),
    .arlen_o      (rd_arlen),
    .arvalid_o    (rd_arvalid),
    .arready_i    (M_AXI_ARREADY),
    .rdata_i      (M_AXI_RDATA),
    .rvalid_i     (M_AXI_RVALID && !rd_idle)
  );

  // The DDR reader's one request port: the running engine's or the hook's
  // (never both: engines run in ST_ENG, the hook in an FC). Each keeps its
  // request 0 while idle, so an OR joins them.
  wire        eng_dr_req, res_dr_req;
  wire [31:0] eng_dr_addr, res_dr_addr;
  wire [8:0]  eng_dr_beats, res_dr_beats;
  wire        eng_dr_pop, res_dr_pop;
  wire        dr_ack;
  wire        dr_valid;
  wire [31:0] dr_data;
  wire [31:0] dr_araddr;
  wire [7:0]  dr_arlen;
  wire        dr_arvalid;

  npu_ddr_reader u_ddr_reader (
    .clk         (clk),
    .rst_n       (rst_n),
    .clear_i     (start_run),
    .abort_i     (state_r != ST_IDLE && timed_out),
    // Not in the cycle an FC starts its reader.
    .allow_i     (rd_idle && !mac_start),
    .req_valid_i (eng_dr_req || res_dr_req),
    .req_addr_i  (eng_dr_addr | res_dr_addr),
    .req_beats_i (eng_dr_beats | res_dr_beats),
    .req_ack_o   (dr_ack),
    .beat_valid_o(dr_valid),
    .beat_data_o (dr_data),
    .beat_pop_i  (eng_dr_pop || res_dr_pop),
    .idle_o      (dr_idle),
    .araddr_o    (dr_araddr),
    .arlen_o     (dr_arlen),
    .arvalid_o   (dr_arvalid),
    .arready_i   (M_AXI_ARREADY),
    .rdata_i     (M_AXI_RDATA),
    .rvalid_i    (M_AXI_RVALID && rd_idle)
  );

  // ------------------------------------------------------------ AXI master
  assign M_AXI_AWLEN   = 8'h00;
  assign M_AXI_AWSIZE  = 3'b010;
  assign M_AXI_AWBURST = 2'b01;
  assign M_AXI_AWLOCK  = 1'b0;
  assign M_AXI_AWCACHE = 4'b0011;
  assign M_AXI_AWPROT  = 3'b000;
  assign M_AXI_AWQOS   = 4'b0000;
  assign M_AXI_AWUSER  = 16'h0000;
  assign M_AXI_WSTRB   = 4'b1111;
  assign M_AXI_BREADY  = 1'b1;

  assign M_AXI_ARLEN   = rd_arvalid ? rd_arlen : dr_arlen;
  assign M_AXI_ARSIZE  = 3'b010;   // 4 bytes a beat
  assign M_AXI_ARBURST = 2'b01;    // INCR
  assign M_AXI_ARLOCK  = 1'b0;
  assign M_AXI_ARCACHE = 4'b0011;
  assign M_AXI_ARPROT  = 3'b000;
  assign M_AXI_ARQOS   = 4'b0000;
  assign M_AXI_ARUSER  = 16'h0000;
  assign M_AXI_RREADY  = 1'b1;

  always @(*) begin
    M_AXI_AWADDR  = 32'd0;
    M_AXI_AWVALID = 1'b0;
    M_AXI_WDATA   = 32'd0;
    M_AXI_WLAST   = 1'b0;
    M_AXI_WVALID  = 1'b0;
    M_AXI_ARADDR  = rd_arvalid ? rd_araddr : dr_araddr;
    M_AXI_ARVALID = rd_arvalid || dr_arvalid;
  end

  // --------------------------------------------------- FC: the consumer
  // Takes the reader's beats in stream order: the row's bias, then the
  // beats of the row's runs (npu_fc_runs, port B: cons_run_r is the next
  // run, so moving to it costs no cycle). CONS_FLUSH sends the op's flush
  // beat first. In CONS_WEIGHT, beat j = cons_beat_r is
  //   live, not the row's last:  sent to the MAC array;
  //   live, the row's last:      sent once the previous row end is old
  //                              enough (end_allowed), with last = 1;
  //   dead (merged, sparse):     popped and dropped, no MAC beat, no F read.
  // A sparse row with no live beat sends one zero beat with last = 1
  // (CONS_EMPTY), so the drain still gets bias-only outputs.
  localparam [2:0] CONS_FLUSH  = 3'd0;
  localparam [2:0] CONS_BIAS   = 3'd1;
  localparam [2:0] CONS_WEIGHT = 3'd2;
  localparam [2:0] CONS_DONE   = 3'd3;
  localparam [2:0] CONS_EMPTY  = 3'd4;

  reg [2:0]       cons_r;
  reg [9:0]       cons_beat_r;      // Weight beat j within the row.
  reg [8:0]       cons_run_last_r;  // Last beat of the current run.
  reg [RUN_W:0]   cons_run_r;       // Next run of the row.
  reg [11:0]      cons_rows_r;      // Rows whose last beat has not been sent.
  reg [31:0]      row_bias_r;
  reg [6:0]       since_end_r;      // Cycles since the last row end, saturating.

  assign cons_run = cons_run_r[RUN_W-1:0];
  assign cons_live_beat = cons_beat_r[8:0];
  wire cons_last_beat = cons_beat_r[8:0] == runs_last;
  wire cons_run_end = cons_beat_r[8:0] == cons_run_last_r;
  reg s1_feedback_pending;
  // Row ends at least Lanes cycles apart (the drain reads one lane a
  // cycle), and MIN_ROW_GAP apart for the live weight sum.
  wire [6:0] end_gap = (fc_live_sum && fc_lanes < MIN_ROW_GAP)
                     ? MIN_ROW_GAP : fc_lanes;
  wire end_allowed = since_end_r >= end_gap && !s1_feedback_pending;
  wire pop_bias = in_fc_op && cons_r == CONS_BIAS && rd_beat_valid;
  wire send_weight = in_fc_op && cons_r == CONS_WEIGHT && rd_beat_valid &&
                     cons_live && (!cons_last_beat || end_allowed);
  wire drop_beat = in_fc_op && cons_r == CONS_WEIGHT && rd_beat_valid &&
                   !cons_live;
  wire send_empty = in_fc_op && cons_r == CONS_EMPTY && end_allowed;
  wire send_flush = in_fc_op && cons_r == CONS_FLUSH;
  wire row_done = send_empty || (send_weight && cons_last_beat);
  assign rd_beat_pop = pop_bias || send_weight || drop_beat;

  // ------------------------------------------------- BMM: the beat source
  // kOpBmm's beats come from S2 instead of the reader (npu_bmm_seq.v), in
  // the same form; the MAC array and the drain cannot tell them apart.
  wire        bmm_valid, bmm_last, bmm_flush;
  wire [31:0] bmm_w, bmm_bias;
  wire [8:0]  bmm_word;
  wire        bmm_s2_re;
  wire [8:0]  bmm_s2_raddr;
  wire [8*LANES-1:0] s2_rdata;

  generate if (ENABLE_BMM) begin : g_bmm
    npu_bmm_seq #(.LANES(LANES)) u_bmm (
      .clk          (clk),
      .rst_n        (rst_n),
      .start_i      (bmm_start),
      .abort_i      (fc_abort),
      .lanes_i      (fc_lanes),
      .k_i          (bmm_k),
      .rows_i       (fc_rows),
      .src_word_i   (fc_src_word),
      .w_base_i     (reg_r[REG_AUX][8:0]),
      .zw_i         (reg_r[REG_ZP2][7:0]),
      .in_off_i     (reg_r[REG_IN_OFF][15:0]),
      .s2_re_o      (bmm_s2_re),
      .s2_raddr_o   (bmm_s2_raddr),
      .s2_rdata_i   (s2_rdata),
      .issue_valid_o(bmm_valid),
      .issue_last_o (bmm_last),
      .issue_flush_o(bmm_flush),
      .issue_w_o    (bmm_w),
      .issue_word_o (bmm_word),
      .issue_bias_o (bmm_bias)
    );
  end else begin : g_no_bmm
    assign {bmm_valid, bmm_last, bmm_flush, bmm_w, bmm_word, bmm_bias,
            bmm_s2_re, bmm_s2_raddr} = 0;
  end endgenerate
  wire bmm_issue = in_bmm && bmm_valid;

  // ------------------------------------------------------------ engines
  // Every op that is neither an FC nor a BMM (npu_engines.v).
  // Inputs go to every engine; outputs are the ORs of the
  // engines' outputs, 0 while no engine runs.
  wire        eng_known;
  wire        eng_done;
  wire        eng_f_re;
  wire [8:0]  eng_f_raddr;
  wire        eng_s1_re;
  wire [8:0]  eng_s1_raddr;
  wire        eng_s2_re;
  wire [8:0]  eng_s2_raddr;
  wire [5:0]  eng_s2_pair;
  wire [1:0]  eng_lb_valid;
  wire [5:0]  eng_lb_pair;
  wire [15:0] eng_lb_data;
  wire        eng_lb_last;
  wire        eng_lb_to_f;
  wire [10:0] eng_lb_f_col;
  wire        eng_lb_to_s1;
  wire        eng_lb_to_s2;
  wire [8:0]  eng_lb_s_word;
  wire        eng_lb_s2_lane;
  wire        eng_ww_valid;
  wire        eng_ww_to_f;
  wire [10:0] eng_ww_f_col;
  wire        eng_ww_to_s1;
  wire        eng_ww_to_s2;
  wire [8:0]  eng_ww_s_word;
  wire [8*LANES-1:0] eng_ww_data;
  wire        eng_mac_valid;
  wire        eng_mac_last;
  wire [31:0] eng_mac_w;
  wire [TAG_W-1:0] eng_mac_tag;
  wire        eng_ls_we;
  wire [6:0]  eng_ls_lane;
  wire [19:0] eng_ls_addend;
  wire        eng_ls_clear;
  wire [6:0]  eng_ls_rd_lane;
  wire [31:0] ls_rd_sum;
  wire [6:0]  eng_id_token;
  reg  [15:0] id_rd_r;
  wire [127:0] qk_attn_req, qk_attn_rsp, pv_attn_req, pv_attn_rsp;
  wire [8*LANES-1:0] f_rdata [0:3];
  wire [8*LANES-1:0] s1_rdata;
  wire [15:0] s2_pair_data;
  wire                    snap_valid;
  wire [TAG_W-1:0]        snap_tag;
  wire [26*MAC_LANES-1:0] snap;

  // A RUN of an engine opcode (funct7 0..127 and known to npu_engines).
  wire eng_op = funct7_i[31:7] == 25'd0 && eng_known;
  wire eng_start = start_run && eng_op;

  // GATHER borrows the residual hook's ADD loader and arithmetic.
  wire gather_start, gather_issue, gather_result;
  wire [7:0] gather_a, gather_b, gather_y;
  wire pv_selected, context_selected;
  wire signed [23:0] context_product;
  wire [7:0] context_byte;
  wire [31:0] pv_weights;
  wire [51:0] snap_pair;
  wire [15:0] pv_codes;
  npu_engines #(.MAC_LANES(MAC_LANES)) u_engines (
    .pv_weights_i   (pv_weights),
    .snap_pair_i    (snap_pair),
    .pv_codes_i     (pv_codes),
    .gather_start_o (gather_start),
    .pv_selected_o  (pv_selected),
    .context_selected_o(context_selected), .context_product_o(context_product),
    .context_byte_o(context_byte),
    .add_loading_i  (res_pre_busy),
    .add_issue_o    (gather_issue),
    .add_a_o        (gather_a),
    .add_b_o        (gather_b),
    .add_valid_i    (gather_result),
    .add_y_i        (gather_y),
    .clk           (clk),
    .rst_n         (rst_n),
    .start_i       (eng_start),
    .opcode_i      (funct7_i[6:0]),
    .abort_i       (flush_command),
    .known_o       (eng_known),
    .done_o        (eng_done),
    .regs_i        (regs_flat),
    .dr_req_o      (eng_dr_req),
    .dr_addr_o     (eng_dr_addr),
    .dr_beats_o    (eng_dr_beats),
    .dr_ack_i      (dr_ack),
    .dr_valid_i    (dr_valid),
    .dr_data_i     (dr_data),
    .dr_pop_o      (eng_dr_pop),
    .f_re_o        (eng_f_re),
    .f_raddr_o     (eng_f_raddr),
    .f_rdata_i     ({f_rdata[3], f_rdata[2], f_rdata[1], f_rdata[0]}),
    .s1_re_o       (eng_s1_re),
    .s1_raddr_o    (eng_s1_raddr),
    .s1_rdata_i    (s1_rdata),
    .s2_re_o       (eng_s2_re),
    .s2_raddr_o    (eng_s2_raddr),
    .s2_rdata_i    (s2_rdata),
    .s2_pair_o     (eng_s2_pair),
    .s2_pair_data_i(s2_pair_data),
    .lb_valid_o    (eng_lb_valid),
    .lb_pair_o     (eng_lb_pair),
    .lb_data_o     (eng_lb_data),
    .lb_last_o     (eng_lb_last),
    .lb_to_f_o     (eng_lb_to_f),
    .lb_f_col_o    (eng_lb_f_col),
    .lb_to_s1_o    (eng_lb_to_s1),
    .lb_to_s2_o    (eng_lb_to_s2),
    .lb_s_word_o   (eng_lb_s_word),
    .lb_s2_lane_o  (eng_lb_s2_lane),
    .ww_valid_o    (eng_ww_valid),
    .ww_to_f_o     (eng_ww_to_f),
    .ww_f_col_o    (eng_ww_f_col),
    .ww_to_s1_o    (eng_ww_to_s1),
    .ww_to_s2_o    (eng_ww_to_s2),
    .ww_s_word_o   (eng_ww_s_word),
    .ww_data_o     (eng_ww_data),
    .mac_valid_o   (eng_mac_valid),
    .mac_last_o    (eng_mac_last),
    .mac_w_o       (eng_mac_w),
    .mac_tag_o     (eng_mac_tag),
    .snap_valid_i  (snap_valid),
    .snap_i        (snap),
    .snap_tag_i    (snap_tag),
    .ls_we_o       (eng_ls_we),
    .ls_lane_o     (eng_ls_lane),
    .ls_addend_o   (eng_ls_addend),
    .ls_clear_o    (eng_ls_clear),
    .ls_rd_lane_o  (eng_ls_rd_lane),
    .ls_rd_sum_i   (ls_rd_sum),
    .id_token_o    (eng_id_token),
    .id_i          (id_rd_r),
    .qk_attn_req_o (qk_attn_req),
    .qk_attn_rsp_i (qk_attn_rsp),
    .pv_attn_req_o (pv_attn_req),
    .pv_attn_rsp_i (pv_attn_rsp)
  );

  // ------------------------------------------------ the MAC issue port
  // The beat that enters the MAC pipeline this cycle (cycle t): the FC
  // consumer's, the BMM's, or a running engine's (mac_*; its F word read
  // comes with it on f_re_o / f_raddr_o).
  wire             issue_valid = send_flush || send_weight || send_empty ||
                                 bmm_issue || eng_mac_valid;
  wire             issue_last = in_bmm ? bmm_last
                              : in_fc ? send_flush || send_empty ||
                                        cons_last_beat
                                      : eng_mac_last;
  wire [31:0]      issue_w = in_bmm ? bmm_w
                           : in_fc ? ((send_flush || send_empty) ? 32'd0
                                                                 : rd_beat_data)
                                   : eng_mac_w;
  wire [TAG_W-1:0] issue_tag = in_bmm ? {bmm_flush, bmm_bias}
                             : in_fc ? {send_flush, row_bias_r}
                                     : eng_mac_tag;
  wire [8:0]       issue_word = in_bmm ? bmm_word
                                       : fc_src_word + cons_beat_r[8:0];

  always @(posedge clk) begin
    if (fc_start) begin
      cons_r      <= CONS_FLUSH;
      cons_rows_r <= fc_rows;
      cons_run_r  <= {(RUN_W+1){1'b0}};
      since_end_r <= 7'd0;
    end else begin
      if (issue_valid && issue_last) begin
        since_end_r <= 7'd1;
      end else if (since_end_r != 7'h7F) begin
        since_end_r <= since_end_r + 7'd1;
      end
      case (cons_r)
        CONS_FLUSH: cons_r <= CONS_BIAS;
        CONS_BIAS: begin
          if (pop_bias) begin
            row_bias_r <= rd_beat_data;
            if (runs_count == {(RUN_W+1){1'b0}}) begin
              cons_r <= CONS_EMPTY;
            end else begin
              // Run 0 of the row.
              cons_beat_r     <= {1'b0, cons_run_first};
              cons_run_last_r <= cons_run_last;
              cons_run_r      <= cons_run_r + 1'b1;
              cons_r          <= CONS_WEIGHT;
            end
          end
        end
        CONS_WEIGHT: begin
          if ((send_weight || drop_beat) && !cons_last_beat) begin
            if (cons_run_end) begin
              // The row's next run.
              cons_beat_r     <= {1'b0, cons_run_first};
              cons_run_last_r <= cons_run_last;
              cons_run_r      <= cons_run_r + 1'b1;
            end else begin
              cons_beat_r <= cons_beat_r + 10'd1;
            end
          end
        end
        default: ;
      endcase
      if (row_done) begin
        cons_rows_r <= cons_rows_r - 12'd1;
        cons_run_r  <= {(RUN_W+1){1'b0}};
        cons_r      <= (cons_rows_r == 12'd1) ? CONS_DONE : CONS_BIAS;
      end
    end
  end

  // The live weight sum of kFcLiveSumW: added to the row's raw bias when
  // the drain takes the row's snapshot (0 for every other op).
  wire [31:0] live_corr;
  npu_fc_live_sum u_live_sum (
    .clk         (clk),
    .rst_n       (rst_n),
    .start_i     (start_run),
    .abort_i     (flush_command),
    .enable_i    (funct7_i == OP_FC && reg_r[REG_FLAGS][FLAG_LIVE_SUM_W]),
    .in_off_i    (reg_r[REG_IN_OFF]),
    .beat_valid_i(send_weight || send_empty),
    .beat_last_i (issue_last),
    .beat_w_i    (issue_w),
    .corr_o      (live_corr)
  );

  // The weight waits one cycle (the MAC array registers its broadcast),
  // the control two (the F read takes two cycles).
  reg              mac_valid_d1_r, mac_valid_d2_r;
  reg              mac_last_d1_r, mac_last_d2_r;
  reg [TAG_W-1:0]  mac_tag_d1_r, mac_tag_d2_r;
  reg [31:0]       mac_w_d1_r;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      mac_valid_d1_r <= 1'b0;
      mac_valid_d2_r <= 1'b0;
    end else begin
      mac_valid_d1_r <= !flush_command && issue_valid;
      mac_valid_d2_r <= !flush_command && mac_valid_d1_r;
    end
  end

  always @(posedge clk) begin
    mac_last_d1_r <= issue_last;
    mac_last_d2_r <= mac_last_d1_r;
    mac_tag_d1_r  <= issue_tag;
    mac_tag_d2_r  <= mac_tag_d1_r;
    mac_w_d1_r    <= issue_w;
  end

  // ---------------------------------------- FC: MAC array and the drain
  wire [32*MAC_LANES-1:0] mac_x;
  genvar xb;
  generate
    for (xb = 0; xb < 4; xb = xb + 1) begin : g_mac_x
      assign mac_x[8*MAC_LANES*xb +: 8*MAC_LANES] =
          f_rdata[xb][8*MAC_LANES-1:0];
    end
  endgenerate

  npu_mac_array_v2 #(.LANES(MAC_LANES), .TAG_W(TAG_W)) u_mac (
    .abort_i     (flush_command),
    .clk         (clk),
    .rst_n       (rst_n),
    .w_i         (mac_w_d1_r),
    .x_i         (mac_x),
    .valid_i     (mac_valid_d2_r),
    .last_i      (mac_last_d2_r),
    .tag_i       (mac_tag_d2_r),
    .snap_valid_o(snap_valid),
    .snap_tag_o  (snap_tag),
    .snap_o      (snap)
  );

  wire       out_valid;
  wire [7:0] out_byte;
  wire [6:0] out_lane;
  wire       out_last;

  wire [28:0] add_sum;
  wire [30:0] add_mult;
  wire [4:0] add_rshift;
  wire [7:0] add_zp;
  npu_fc_drain #(.LANES(MAC_LANES)) u_drain (
    .abort_i     (flush_command),
    .clk         (clk),
    .rst_n       (rst_n),
    .context_i(context_selected), .context_product_i(context_product),
    .engine_mode_i(in_eng), .pv_active_i(in_eng && pv_selected),
    .add_sum_i(add_sum), .add_mult_i(add_mult), .add_rshift_i(add_rshift),
    .add_zp_i(add_zp),
    // Only one attention reader runs. The low six QSum/PSum address
    // bits select its current pair on the same edge as the state read.
    .engine_pair_i(qk_attn_req[5:0] | pv_attn_req[5:0]),
    .snap_pair_o (snap_pair),
    .pv_psums_i  (pv_attn_rsp[29:0]),
    .pv_colsum_i (pv_attn_rsp[44:30]),
    .pv_zv_i     (reg_r[REG_ZP2][7:0]),
    .pv_codes_o  (pv_codes),
    .snap_valid_i(in_fc && snap_valid),
    .snap_i      (snap),
    .snap_bias_i (snap_tag[31:0] + live_corr),
    .snap_flush_i(snap_tag[32]),
    .lanes_i     (fc_lanes),
    .mult_i      (reg_r[REG_MULT]),
    .shift_i     (reg_r[REG_SHIFT]),
    .out_zp_i    (reg_r[REG_OUT_ZP]),
    .act_min_i   (reg_r[REG_ACT_MIN]),
    .out_valid_o (out_valid),
    .out_byte_o  (out_byte),
    .out_lane_o  (out_lane),
    .out_last_o  (out_last)
  );

  // ------------------------------------------------ FC: the inline hook
  // npu_residual (the residual ADD) between the drain and everything that uses
  // its bytes. drain_row_r counts the drain's rows, out_row_r the hook's.
  wire        drain_byte = in_fc && out_valid;
  reg  [11:0] drain_row_r;
  wire        res_s1_re;
  wire [8:0]  res_s1_raddr;
  wire        hk_valid;
  wire [7:0]  hk_out_byte;
  wire [6:0]  hk_lane;
  wire        hk_last;
  wire        res_ls_we;
  wire [6:0]  res_ls_lane;
  wire [19:0] res_ls_addend;
  wire        residual_start = fc_run_start && reg_r[REG_FLAGS][FLAG_RESIDUAL];
  wire [6:0]  res_s1_lane;
  wire [7:0]  s1_lane_byte;

  npu_residual u_residual (
    .add_sum_o(add_sum), .add_mult_o(add_mult), .add_rshift_o(add_rshift),
    .add_zp_o(add_zp), .add_code_i(pv_codes[15:8]),
    .gather_start_i(gather_start),
    .gather_issue_i(gather_issue),
    .gather_a_i    (gather_a),
    .gather_b_i    (gather_b),
    .add_valid_o   (gather_result),
    .add_y_o       (gather_y),
    .clk        (clk),
    .rst_n      (rst_n),
    .start_i    (residual_start),
    .abort_i    ((in_fc_any || in_eng) && timed_out),
    .in_fc_i    (in_fc_any),
    .param_addr_i(reg_r[REG_PARAM_ADDR]),
    .pre_busy_o (res_pre_busy),
    .dr_req_o   (res_dr_req),
    .dr_addr_o  (res_dr_addr),
    .dr_beats_o (res_dr_beats),
    .dr_ack_i   (dr_ack),
    .dr_valid_i (dr_valid),
    .dr_data_i  (dr_data),
    .dr_pop_o   (res_dr_pop),
    .s1_re_o    (res_s1_re),
    .s1_raddr_o (res_s1_raddr),
    .s1_lane_o  (res_s1_lane),
    .s1_byte_i  (s1_lane_byte),
    .in_valid_i (drain_byte),
    .in_byte_i  (out_byte),
    .in_lane_i  (out_lane),
    .in_last_i  (out_last),
    .in_row_i   (drain_row_r),
    .out_valid_o(hk_valid),
    .out_byte_o (hk_out_byte),
    .out_lane_o (hk_lane),
    .out_last_o (hk_last),
    .ls_we_o    (res_ls_we),
    .ls_lane_o  (res_ls_lane),
    .ls_addend_o(res_ls_addend)
  );
  wire hk_byte = in_fc && hk_valid;

  // Dst=S1 with a positive overlapping offset feeds earlier ADD results
  // back as operands. Release the next snapshot after the last byte of
  // the preceding row. Its write commits before the new drain reads S1.
  wire s1_feedback = reg_r[REG_FLAGS][FLAG_RESIDUAL] &&
                     fc_dst_store == STORE_S1 && fc_dst_base != 0 &&
                     fc_dst_base < fc_rows;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) s1_feedback_pending <= 1'b0;
    else if (fc_start || fc_abort || (hk_byte && hk_last)) s1_feedback_pending <= 1'b0;
    else if (row_done) s1_feedback_pending <= s1_feedback;
  end

  // ------------------------------------------ FC: where each row goes
  // Rows below a positive Split go to S2 word
  // `row`; otherwise Dst F column base + row (bank column % 4, word
  // column / 4), or Dst S1 / S2 word base + row, or nowhere.
  reg [11:0] out_row_r;
  wire split_on = !fc_split[31] && fc_split != 32'd0 && !op_bmm_r;
  wire row_in_split = split_on &&
                      (fc_split[30:12] != 19'd0 || out_row_r < fc_split[11:0]);
  wire [11:0] out_column = fc_dst_base + out_row_r;
  reg [3:0] tgt_store;
  reg [1:0] tgt_bank;   // F bank; 0 for S1 and S2.
  reg [8:0] tgt_word;
  always @(*) begin
    tgt_store = STORE_NONE;
    tgt_bank  = 2'd0;
    tgt_word  = 9'd0;
    if (row_in_split) begin
      tgt_store = STORE_S2;
      tgt_word  = out_row_r[8:0];
    end else if (fc_dst_store == STORE_F) begin
      tgt_store = STORE_F;
      tgt_bank  = out_column[1:0];
      tgt_word  = out_column[10:2];
    end else if (fc_dst_store == STORE_S1 || fc_dst_store == STORE_S2) begin
      tgt_store = fc_dst_store;
      tgt_word  = fc_dst_base[8:0] + out_row_r[8:0];
    end
  end
  wire tgt_any = tgt_store != STORE_NONE;

  // The op's last row commits two cycles after its last byte.
  reg fc_finish_d1_r, fc_finish_r;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      fc_finish_d1_r <= 1'b0;
      fc_finish_r    <= 1'b0;
    end else begin
      fc_finish_d1_r <= !flush_command && hk_byte && hk_last && out_row_r == fc_rows - 12'd1;
      fc_finish_r    <= !flush_command && fc_finish_d1_r;
    end
  end

  always @(posedge clk) begin
    if (mac_start) begin
      drain_row_r <= 12'd0;
      out_row_r   <= 12'd0;
    end else begin
      if (drain_byte && out_last) drain_row_r <= drain_row_r + 12'd1;
      if (hk_byte && hk_last) out_row_r <= out_row_r + 12'd1;
    end
  end

  // ------------------------------------------ cross-op state, lane sums
  wire [31:0] ls_tb_rdata, attn_tb_rdata, zm_tb_rdata;
`ifdef NPU_TESTBENCH
  // The testbench backdoor (see the header). Store words: tb_sel 0..3 F bank,
  // 4 S1, 5 S2; tb_rdata holds the word two edges after tb_re. State: the
  // kinds of npu_peek_state (3 lane sums, 1 / 2 / 4 npu_attn_hook).
  reg                tb_we, tb_re;
  reg  [2:0]         tb_sel;
  reg  [8:0]         tb_word;
  reg  [8*LANES-1:0] tb_wdata;
  wire [8*LANES-1:0] tb_rdata;
  reg                tb_state_we;
  reg  [2:0]         tb_state_kind;
  reg  [11:0]        tb_state_i;
  reg  [2:0]         tb_state_j;
  reg  [31:0]        tb_state_value;
  wire [31:0]        tb_state_rdata = (tb_state_kind == 3'd3) ? ls_tb_rdata
                                    : (tb_state_kind == 3'd0) ? zm_tb_rdata
                                                              : attn_tb_rdata;
`else
  wire               tb_we = 1'b0;
  wire               tb_re = 1'b0;
  wire [2:0]         tb_sel = 3'd0;
  wire [8:0]         tb_word = 9'd0;
  wire [8*LANES-1:0] tb_wdata = {8*LANES{1'b0}};
  assign ls_tb_rdata = 32'd0;
  assign attn_tb_rdata = 32'd0;
  assign zm_tb_rdata = 32'd0;
`endif

  npu_lane_sum u_lane_sum (
    .clk        (clk),
    .rst_n      (rst_n),
    .reset_all_i(start_reset || residual_start),
    .we_i       (res_ls_we || eng_ls_we),
    .lane_i     (res_ls_lane | eng_ls_lane),
    .addend_i   (res_ls_addend | eng_ls_addend),
    .clear_i    (eng_ls_clear),
    .rd_lane_i  (eng_ls_rd_lane),
    .rd_sum_o   (ls_rd_sum)
`ifdef NPU_TESTBENCH
    ,
    .tb_we_i    (tb_state_we && tb_state_kind == 3'd3),
    .tb_lane_i  (tb_state_i[6:0]),
    .tb_value_i (tb_state_value),
    .tb_rdata_o (ls_tb_rdata)
`endif
  );

  // The zero map (sparse FC): the raw requantized FC byte, before the
  // residual ADD, like the attention sums below.
`ifdef NPU_TESTBENCH
  wire zm_tb_flag;
  assign zm_tb_rdata = {31'd0, zm_tb_flag};
`endif
  npu_zero_map u_zero_map (
    .clk        (clk),
    .rst_n      (rst_n),
    .clear_i    (start_reset),
    .busy_o     (zm_busy),
    .start_i    (fc_run_start),
    .map_i      (reg_r[REG_FLAGS][FLAG_ZERO_MAP]),
    .tap_valid_i(in_fc_op && out_valid),
    .tap_byte_i (out_byte),
    .tap_last_i (out_last),
    .tap_row_i  (drain_row_r),
    .out_zp_i   (reg_r[REG_OUT_ZP]),
    .beat_i     (zm_beat),
    .dead_o     (zm_dead)
`ifdef NPU_TESTBENCH
    ,
    .tb_we_i    (tb_state_we && tb_state_kind == 3'd0),
    .tb_index_i (tb_state_i[10:0]),
    .tb_value_i (tb_state_value != 32'd0),
    .tb_rdata_o (zm_tb_flag)
`endif
  );

  // Attention sums use the raw requantized FC byte, before residual ADD.
  npu_attn_hook u_attn_hook (
    .clk        (clk),
    .rst_n      (rst_n),
    .reset_all_i(start_reset),
    .fc_start_i (fc_run_start),
    .regs_i     (regs_flat),
    .tap_valid_i(in_fc_op && out_valid),
    .tap_byte_i (out_byte),
    .tap_lane_i (out_lane),
    .tap_row_i  (drain_row_r),
    .qk_req_i   (qk_attn_req),
    .qk_rsp_o   (qk_attn_rsp),
    .pv_req_i   (pv_attn_req),
    .pv_rsp_o   (pv_attn_rsp)
`ifdef NPU_TESTBENCH
    ,
    .tb_we_i    (tb_state_we && tb_state_kind != 3'd3 &&
                 tb_state_kind != 3'd0),
    .tb_kind_i  (tb_state_kind),
    .tb_i_i     (tb_state_i),
    .tb_j_i     (tb_state_j),
    .tb_value_i (tb_state_value),
    .tb_rdata_o (attn_tb_rdata)
`endif
  );

  // ------------------------------------------------- the write path: c0
  // The load of this cycle (see the header): one source at a time, by
  // state. A source that does not load keeps its bytes at 0.
  //
  // CPU STORE_WRITE: step k (0..3) loads byte k of rs1 into lane cmd_lane of
  // wr[k] (F) or wr[0] (S1, S2) and commits F bank k word index[10:2] or
  // S word 4g + k (S2: that lane only); the last write is in step 5.
  wire       cmd_is_f  = cmd_store_r == STORE_F;
  wire       cpu_load  = (state_r == ST_WRITE) && cmd_lane_ok_r &&
                         step_r <= 3'd3;
  wire [8:0] f_word    = cmd_index_r[10:2];
  wire [8:0] s_word_rd = {cmd_index_r[8:2], step_r[1:0]};
  wire [7:0] cpu_byte  = cmd_data_r[8*step_r[1:0] +: 8];

  // The engines' word registers for a destination (lane-byte and word
  // ports alike): F column col -> wr[col % 4]; S1 or S2 -> wr[0].
  function [3:0] eng_banks;
    input       to_f;
    input [1:0] f_bank;
    input       to_s;
    begin
      eng_banks = (to_f ? (4'd1 << f_bank) : 4'd0) | {3'd0, to_s};
    end
  endfunction

  reg [1:0]  ld_valid;     // Lanes 2p, 2p + 1 of pair ld_pair load.
  reg [5:0]  ld_pair;
  reg [15:0] ld_data;      // Lane 2p in bits 7..0, 2p + 1 in 15..8.
  reg        ld_word;      // A word load (all lanes, data next cycle).
  reg [3:0]  ld_banks;     // Word registers that load.
  reg        cm_valid;     // Commit: write the stores in c2.
  reg        cm_to_f;
  reg [1:0]  cm_f_bank;
  reg [8:0]  cm_f_word;
  reg        cm_to_s1;
  reg        cm_to_s2;
  reg [8:0]  cm_s_word;
  reg        cm_s2_lanes;  // S2 writes only the lanes loaded in c1.

  always @(*) begin
    ld_valid    = 2'b00;
    ld_pair     = 6'd0;
    ld_data     = 16'd0;
    ld_word     = 1'b0;
    ld_banks    = 4'd0;
    cm_valid    = 1'b0;
    cm_to_f     = 1'b0;
    cm_f_bank   = 2'd0;
    cm_f_word   = 9'd0;
    cm_to_s1    = 1'b0;
    cm_to_s2    = 1'b0;
    cm_s_word   = 9'd0;
    cm_s2_lanes = 1'b0;
    if (in_fc) begin
      // The FC drain, after the inline hook: one byte a cycle.
      ld_valid    = (hk_byte && tgt_any) ? (hk_lane[0] ? 2'b10 : 2'b01)
                                         : 2'b00;
      ld_pair     = hk_lane[6:1];
      ld_data     = {2{hk_out_byte}};
      ld_banks    = (tgt_store == STORE_F) ? (4'd1 << tgt_bank) : 4'd1;
      cm_valid    = hk_byte && hk_last && tgt_any;
      cm_to_f     = tgt_store == STORE_F;
      cm_f_bank   = tgt_bank;
      cm_f_word   = tgt_word;
      cm_to_s1    = tgt_store == STORE_S1;
      cm_to_s2    = tgt_store == STORE_S2;
      cm_s_word   = tgt_word;
    end else if (state_r == ST_WRITE) begin
      ld_valid    = cpu_load ? (cmd_lane_r[0] ? 2'b10 : 2'b01) : 2'b00;
      ld_pair     = cmd_lane_r[6:1];
      ld_data     = {2{cpu_byte}};
      ld_banks    = cmd_is_f ? (4'd1 << step_r[1:0]) : 4'd1;
      cm_valid    = cpu_load;
      cm_to_f     = cmd_is_f;
      cm_f_bank   = step_r[1:0];
      cm_f_word   = f_word;
      cm_to_s1    = cmd_store_r == STORE_S1;
      cm_to_s2    = cmd_store_r == STORE_S2;
      cm_s_word   = s_word_rd;
      cm_s2_lanes = 1'b1;
    end else if (eng_ww_valid) begin
      ld_data = {2{context_byte}};
      ld_word     = 1'b1;
      ld_banks    = eng_banks(eng_ww_to_f, eng_ww_f_col[1:0],
                              eng_ww_to_s1 || eng_ww_to_s2);
      cm_valid    = 1'b1;
      cm_to_f     = eng_ww_to_f;
      cm_f_bank   = eng_ww_f_col[1:0];
      cm_f_word   = eng_ww_f_col[10:2];
      cm_to_s1    = eng_ww_to_s1;
      cm_to_s2    = eng_ww_to_s2;
      cm_s_word   = eng_ww_s_word;
    end else begin
      // The engines' lane-byte port (all 0 while no engine runs).
      ld_valid    = eng_lb_valid;
      ld_pair     = eng_lb_pair;
      ld_data     = eng_lb_data;
      ld_banks    = eng_banks(eng_lb_to_f, eng_lb_f_col[1:0],
                              eng_lb_to_s1 || eng_lb_to_s2);
      cm_valid    = (eng_lb_valid != 2'b00) &&
                    (eng_lb_last || eng_lb_s2_lane);
      cm_to_f     = eng_lb_to_f;
      cm_f_bank   = eng_lb_f_col[1:0];
      cm_f_word   = eng_lb_f_col[10:2];
      cm_to_s1    = eng_lb_to_s1;
      cm_to_s2    = eng_lb_to_s2;
      cm_s_word   = eng_lb_s_word;
      cm_s2_lanes = eng_lb_s2_lane;
    end
  end

  // ----------------------------------- the write path: c1, word registers
  // A load reaches the word registers through one stage of group
  // registers: one copy per group of WR_GROUP lanes of the load bits, the
  // lane hits and the two bytes. One byte used to drive 4 x 125 register
  // lanes spread over the chip; early builds found such 0-level fanout nets to
  // be the NPU's worst paths. Now each source bit drives 16 group copies,
  // and each copy 4 x 8 lanes.
  localparam WR_GROUP = 8;
  localparam WR_GROUPS = (LANES + WR_GROUP - 1) / WR_GROUP;

  reg [8*LANES-1:0] wr_r [0:3];
  reg [LANES-1:0]   s2_hit_r;   // c2: the lanes wr[0] loaded in c1.
  genvar g, b, l;
  generate
    for (g = 0; g < WR_GROUPS; g = g + 1) begin : g_wr_group
      localparam L0 = g * WR_GROUP;
      localparam LN = (L0 + WR_GROUP > LANES) ? LANES - L0 : WR_GROUP;
      // dont_touch: synthesis must not merge the copies back into one.
      (* dont_touch = "true" *) reg [3:0]          grp_load_r;
      (* dont_touch = "true" *) reg [WR_GROUP-1:0] grp_hit_r;
      (* dont_touch = "true" *) reg [15:0]         grp_bytes_r;
      wire in_group = ld_word ||
                      (ld_valid != 2'b00 && ld_pair[5:2] == g);
      // grp_load_r is a write enable: 0 after reset, so no garbage lands in
      // the word registers. Lanes 125..127 hit no register.
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          grp_load_r <= 4'd0;
        end else begin
          grp_load_r <= in_group && !flush_command ? ld_banks : 4'd0;
        end
      end
      always @(posedge clk) begin
        grp_hit_r   <= ld_word ? {WR_GROUP{1'b1}}
                               : {6'd0, ld_valid} << {ld_pair[1:0], 1'b0};
        grp_bytes_r <= ld_data;
      end
      for (l = 0; l < LN; l = l + 1) begin : g_lane
        // Lane L0 + l: the bank-independent input (see the header).
        wire [7:0] d = eng_ww_data[8*(L0+l) +: 8] |
                       grp_bytes_r[8*(l%2) +: 8];
        for (b = 0; b < 4; b = b + 1) begin : g_bank
          always @(posedge clk) begin
            if (grp_load_r[b] && grp_hit_r[l]) begin
              wr_r[b][8*(L0+l) +: 8] <= d;
            end
          end
        end
        always @(posedge clk) begin
          s2_hit_r[L0+l] <= grp_load_r[0] && grp_hit_r[l];
        end
      end
    end
  endgenerate

  // The commit travels with the load: c1, then c2 (the store write).
  reg       cm1_valid_r, cm2_valid_r;
  reg       cm1_to_f_r, cm2_to_f_r;
  reg [1:0] cm1_f_bank_r, cm2_f_bank_r;
  reg [8:0] cm1_f_word_r;
  reg       cm1_to_s1_r, cm2_to_s1_r;
  reg       cm1_to_s2_r, cm2_to_s2_r;
  reg [8:0] cm1_s_word_r;
  // The c2 write word has one copy per store (each F bank, S1, S2). One F
  // copy for four banks (56 RAMs) and one S copy for S1 and S2 were
  // near-critical write-address nets at 75 MHz. dont_touch: synthesis must
  // not merge the copies back into one.
  (* dont_touch = "true" *) reg [8:0] cm2_s1_word_r, cm2_s2_word_r;
  reg       cm1_s2_lanes_r, cm2_s2_lanes_r;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      cm1_valid_r <= 1'b0;
      cm2_valid_r <= 1'b0;
    end else begin
      cm1_valid_r <= !flush_command && cm_valid;
      cm2_valid_r <= !flush_command && cm1_valid_r;
    end
  end

  always @(posedge clk) begin
    cm1_to_f_r     <= cm_to_f;
    cm1_f_bank_r   <= cm_f_bank;
    cm1_f_word_r   <= cm_f_word;
    cm1_to_s1_r    <= cm_to_s1;
    cm1_to_s2_r    <= cm_to_s2;
    cm1_s_word_r   <= cm_s_word;
    cm1_s2_lanes_r <= cm_s2_lanes;
    cm2_to_f_r     <= cm1_to_f_r;
    cm2_f_bank_r   <= cm1_f_bank_r;
    cm2_to_s1_r    <= cm1_to_s1_r;
    cm2_to_s2_r    <= cm1_to_s2_r;
    cm2_s1_word_r  <= cm1_s_word_r;
    cm2_s2_word_r  <= cm1_s_word_r;
    cm2_s2_lanes_r <= cm1_s2_lanes_r;
  end

  wire commit_f  = cm2_valid_r && cm2_to_f_r;
  wire commit_s1 = cm2_valid_r && cm2_to_s1_r;
  wire commit_s2 = cm2_valid_r && cm2_to_s2_r;

  // ------------------------------------------------------- store ports
  // Reads: STORE_READ issues an address in each step <= last_issue; an FC
  // reads F word Src / 4 + j for every weight beat, a BMM the word of each
  // of its beats and S2 (W) for its data beats; a running engine its own
  // F, S1 and S2 words; the inline hook S1.
  wire [2:0] last_issue = cmd_is_f ? 3'd0 : 3'd3;
  wire       issuing    = step_r <= last_issue;
  wire read_f  = (state_r == ST_READ) && issuing && cmd_is_f;
  wire read_s1 = (state_r == ST_READ) && issuing &&
                 (cmd_store_r == STORE_S1);
  wire read_s2 = (state_r == ST_READ) && issuing &&
                 (cmd_store_r == STORE_S2);

  wire [8:0] f_raddr = in_fc ? issue_word : in_eng ? eng_f_raddr : f_word;
  wire [8:0] s1_raddr = in_eng ? eng_s1_raddr
                      : in_fc_any ? res_s1_raddr : s_word_rd;
  wire [8:0] s2_raddr = bmm_s2_re ? bmm_s2_raddr
                      : in_eng ? eng_s2_raddr : s_word_rd;

  genvar bank;
  generate
    for (bank = 0; bank < 4; bank = bank + 1) begin : g_f
      (* dont_touch = "true" *) reg [8:0] cm2_f_word_r;  // This bank's copy.
      always @(posedge clk) cm2_f_word_r <= cm1_f_word_r;
      npu_word_store #(.LANES(LANES)) u_f (
        .clk    (clk),
        .we_i   ((commit_f && cm2_f_bank_r == bank) ||
                 (tb_we && tb_sel == bank)),
        .waddr_i(tb_we ? tb_word : cm2_f_word_r),
        .wdata_i(tb_we ? tb_wdata : wr_r[bank]),
        .re_i   (read_f || send_weight || bmm_issue || eng_f_re || tb_re),
        .raddr_i(tb_re ? tb_word : f_raddr),
        .rdata_o(f_rdata[bank])
      );
    end
  endgenerate

  npu_word_store #(.LANES(LANES)) u_s1 (
    .clk    (clk),
    .we_i   (commit_s1 || (tb_we && tb_sel == 3'd4)),
    .waddr_i(tb_we ? tb_word : cm2_s1_word_r),
    .wdata_i(tb_we ? tb_wdata : wr_r[0]),
    .re_i   (read_s1 || eng_s1_re || res_s1_re || tb_re),
    .raddr_i(tb_re ? tb_word : s1_raddr),
    .rdata_o(s1_rdata)
  );

  // S2 keeps a write enable per lane: a commit writes every lane, or only
  // the lanes loaded in c1 (the CPU, and the engines' lb_s2_lane_o).
  wire [LANES-1:0] s2_lane_we =
      (tb_we && tb_sel == 3'd5) ? {LANES{1'b1}}
      : !commit_s2 ? {LANES{1'b0}}
      : cm2_s2_lanes_r ? s2_hit_r : {LANES{1'b1}};

  npu_lane_store #(.LANES(LANES)) u_s2 (
    .clk      (clk),
    .lane_we_i(s2_lane_we),
    .waddr_i  (tb_we ? tb_word : cm2_s2_word_r),
    .wdata_i  (tb_we ? tb_wdata : wr_r[0]),
    .re_i     (read_s2 || bmm_s2_re || eng_s2_re || tb_re),
    .raddr_i  (tb_re ? tb_word : s2_raddr),
    .rdata_o  (s2_rdata)
  );

`ifdef NPU_TESTBENCH
  assign tb_rdata = (tb_sel < 3'd4) ? f_rdata[tb_sel[1:0]]
                  : (tb_sel == 3'd4) ? s1_rdata : s2_rdata;
`endif

  // CPU STORE_READ needs its lane on the BRAM return cycle. MAP, LN and
  // QK take the registered result from the same pair selector two edges later.
  wire [15:0] s2_pair_now;
  npu_s2_pairs u_s2_pairs (
    .clk(clk), .word_i(s2_rdata),
    .pair_i(state_r == ST_READ ? cmd_lane_r[6:1] : eng_s2_pair),
    .pair_now_o(s2_pair_now), .pair_data_o(s2_pair_data), .quad_data_o(pv_weights)
  );

  // Lane multiplexers: one byte of the selected lane out of each store.
  // Lanes 125..127 select the zero padding, so they read 0.
  wire [7:0] f_lane_byte [0:3];
  genvar mux;
  generate
    for (mux = 0; mux < 4; mux = mux + 1) begin : g_f_mux
      wire [1023:0] padded = {{(1024-8*LANES){1'b0}}, f_rdata[mux]};
      assign f_lane_byte[mux] = padded[{cmd_lane_r, 3'b000} +: 8];
    end
  endgenerate
  wire [1023:0] s1_padded = {{(1024-8*LANES){1'b0}}, s1_rdata};
  wire [6:0] s1_lane = in_fc ? res_s1_lane : cmd_lane_r;
  assign s1_lane_byte = s1_padded[{s1_lane, 3'b000} +: 8];
  wire [7:0] s_lane_byte = (cmd_store_r == STORE_S1)
                         ? s1_lane_byte
                         : (cmd_lane_r[0] ? s2_pair_now[15:8] : s2_pair_now[7:0]);

  // ---------------------------------------------------------------- FSM
  // Read timing: an address issued in step k is in rdata in step k + 2.
  // F: issue in step 0, collect all 4 bytes in step 2.
  // S: issue in steps 0..3, collect byte k in step k + 2, last in step 5.
  // Write timing: load byte k in step k (c0), the store write of byte k in
  // step k + 2 (c2); done after the last write, step 5.
  wire       collect      = step_r >= 3'd2;
  wire [1:0] collect_byte = step_r[1:0] - 2'd2;
  wire       read_last    = step_r == (cmd_is_f ? 3'd2 : 3'd5);
  wire       write_last   = step_r == 3'd5;
  wire       start_fc     = funct3_i == F3_RUN &&
                            (funct7_i == OP_FC || (ENABLE_BMM && funct7_i == OP_BMM));

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_r          <= ST_IDLE;
      NPU_done         <= 1'b0;
      status_timeout_r <= 1'b0;
    end else begin
      NPU_done <= 1'b0;
      case (state_r)
        ST_IDLE: begin
          if (NPU_start) begin
            if (funct3_i == F3_STORE_WRITE && start_store_valid) begin
              state_r <= ST_WRITE;
            end else if (funct3_i == F3_STORE_READ && start_store_valid) begin
              state_r <= ST_READ;
            end else if (funct3_i == F3_RUN && funct7_i == OP_HANG) begin
              state_r <= ST_HANG;
            end else if (start_fc) begin
              state_r <= ST_FC_WAIT;
            end else if (eng_start && !eng_done) begin
              state_r <= ST_ENG;
            end else begin
              // Single-cycle instructions, and engines done at once.
              NPU_done <= 1'b1;
            end
            if (funct3_i == F3_RESET) status_timeout_r <= 1'b0;
          end
        end
        ST_WRITE: begin
          if (write_last) begin
            state_r  <= ST_IDLE;
            NPU_done <= 1'b1;
          end
        end
        ST_READ: begin
          if (read_last) begin
            state_r  <= ST_IDLE;
            NPU_done <= 1'b1;
          end
        end
        ST_FC_WAIT: begin
          if (fc_ready) begin
            if (mac_empty) begin
              // No rows or no columns: nothing to compute.
              state_r  <= ST_IDLE;
              NPU_done <= 1'b1;
            end else begin
              state_r <= ST_FC;
            end
          end
        end
        ST_FC: begin
          if (fc_finish_r) begin
            state_r  <= ST_IDLE;
            NPU_done <= 1'b1;
          end
        end
        ST_ENG: begin
          if (eng_done) begin
            state_r  <= ST_IDLE;
            NPU_done <= 1'b1;
          end
        end
        default: ;  // ST_HANG: only the timeout leaves it.
      endcase
      // The timeout overrides whatever the state was doing.
      if (state_r != ST_IDLE && timed_out) begin
        state_r          <= ST_IDLE;
        NPU_done         <= 1'b1;
        status_timeout_r <= 1'b1;
      end
    end
  end

  // ---------------------------------------------------------- datapath
  // rd, the latched command and the step and timeout counters. No reset:
  // every one of them is loaded when an instruction starts.
  always @(posedge clk) begin
    if (idle_start) begin
      step_r        <= 3'd0;
      busy_cycles_r <= {TIMEOUT_BITS{1'b0}};
      cmd_store_r   <= start_store;
      cmd_index_r   <= rs2_i[11:0];
      cmd_data_r    <= rs1_i;
      cmd_lane_r    <= start_lane;
      cmd_lane_ok_r <= start_lane < LANES;
      op_bmm_r      <= ENABLE_BMM && funct7_i == OP_BMM;
      case (funct3_i)
        F3_STUB:       NPU_out <= rs1_i + rs2_i + funct7_i;
        // Store 0 reads the status word; stores 4..15 read 0.
        F3_STORE_READ: NPU_out <= (start_store == STORE_NONE)
                                ? {31'd0, status_timeout_r} : 32'd0;
        default:       NPU_out <= 32'd0;
      endcase
    end else if (state_r != ST_IDLE) begin
      step_r        <= step_r + 3'd1;
      busy_cycles_r <= busy_cycles_r + 1'b1;
      if (state_r == ST_READ && collect) begin
        if (cmd_is_f) begin
          NPU_out <= {f_lane_byte[3], f_lane_byte[2], f_lane_byte[1],
                      f_lane_byte[0]};
        end else begin
          NPU_out[8*collect_byte +: 8] <= s_lane_byte;
        end
      end
      // kFcResult: lane 0 of rows 0..3 into bytes 0..3 of rd.
      if (drain_byte && fc_result && out_lane == 0 && drain_row_r < 4) begin
        NPU_out[8*drain_row_r[1:0] +: 8] <= out_byte;
      end
      if (timed_out) NPU_out <= 32'd0;
    end
  end

  // The NPU registers: SETREG writes two, RESET clears all. Indices past
  // the last register are ignored.
  integer i;
  always @(posedge clk) begin
    if (idle_start) begin
      if (funct3_i == F3_RESET) begin
        for (i = 0; i < REG_COUNT; i = i + 1) reg_r[i] <= 32'd0;
      end else if (funct3_i == F3_SET_REG) begin
        for (i = 0; i < REG_COUNT; i = i + 1) begin
          if (funct7_i == i) reg_r[i] <= rs1_i;
          if (funct7_i + 32'd1 == i) reg_r[i] <= rs2_i;
        end
      end
    end
  end

  // Token ids: two per IDS. The pairs live in a small LUT RAM; the valid
  // bits make RESET clear all of them in one cycle.
  always @(posedge clk) begin
    if (idle_start && funct3_i == F3_IDS && rs2_i < ID_PAIRS) begin
      id_pair_r[rs2_i[5:0]] <= rs1_i;
    end
  end

  always @(posedge clk) begin
    if (idle_start) begin
      if (funct3_i == F3_RESET) begin
        id_valid_r <= {ID_PAIRS{1'b0}};
      end else if (funct3_i == F3_IDS && rs2_i < ID_PAIRS) begin
        id_valid_r[rs2_i[5:0]] <= 1'b1;
      end
    end
  end

  // The engines' id read port: id[id_token_o] one cycle later (0 for a
  // cleared id and for tokens 126, 127).
  wire [5:0] id_pair = eng_id_token[6:1];
  always @(posedge clk) begin
    if (id_pair < ID_PAIRS && id_valid_r[id_pair]) begin
      id_rd_r <= eng_id_token[0] ? id_pair_r[id_pair][31:16]
                                 : id_pair_r[id_pair][15:0];
    end else begin
      id_rd_r <= 16'd0;
    end
  end

endmodule
