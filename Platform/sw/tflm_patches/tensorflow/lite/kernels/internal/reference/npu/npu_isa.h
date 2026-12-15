// The instruction interface between the CPU and the NPU.
//
// This header is the single list of instruction kinds, opcodes, registers,
// flags and parameter-block layouts. The TFLM kernels include it from here;
// the host test model includes this same file, and
// the RTL (hw/srcs/NPU.v) repeats the numbers it decodes. NPU.v and its
// modules describe each instruction. Keep them in step.
//
// Every NPU instruction is one CUSTOM-0 R-type instruction:
//   .insn r 0x0B, funct3, funct7, rd, rs1, rs2
// The CPU stalls until the NPU raises NPU_done for exactly one cycle.
//
// C++11 and plain C compatible: no classes, only constants.
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_NPU_NPU_ISA_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_NPU_NPU_ISA_H_

#include <stdint.h>

// Sizes fixed by the architecture.
#define NPU_LANES 125       // MAC lanes; one token (or one query) each.
#define NPU_BANKS 4         // Banks of F; one beat byte each.
#define NPU_WORDS 512       // Words per bank of F, and words of S1, S2.
#define NPU_F_COLUMNS 2048  // NPU_BANKS * NPU_WORDS columns of F.
#define NPU_HEADS 8
#define NPU_HEAD_DIM 64
#define NPU_HIDDEN 512
#define NPU_ACC_BITS 26        // Accumulator width of a lane.
#define NPU_MAX_RESULT_ROWS 4  // Rows an FC can return through rd.

// funct3: the instruction kind.
enum NpuFunct3 {
  kNpuStub = 0,    // Template stub: rd = rs1 + rs2 + funct7. Kept for l -> a.
  kNpuSetReg = 1,  // reg[funct7] = rs1, reg[funct7 + 1] = rs2. rd = 0.
  kNpuRun = 2,     // Runs opcode funct7 with the registers. rd = op result.
  kNpuIds = 3,     // Token ids: rs1 = id[2p] | id[2p + 1] << 16, rs2 = p.
  kNpuReset = 4,   // Soft reset: registers and per-inference state to 0.
  kNpuStoreWrite = 5,  // 4 bytes of rs1 into a store; rs2 = NPU_STORE_ADDR.
  kNpuStoreRead = 6,   // rd = 4 bytes of a store; rs2 = NPU_STORE_ADDR.
                       // Store kStoreNone reads the status word instead.
  // funct3 7 is undefined: done on the next cycle, rd = 0.
};

// funct7 of kNpuRun: the operation.
enum NpuOpcode {
  kOpFc = 1,              // Fully connected layer, lane = token.
  kOpGather = 2,          // Embedding gather + ADD(position), into S2.
  kOpLayerNorm = 3,       // LayerNorm passes 2 and 3, S2 -> F and S1.
  kOpCopy = 4,            // S2 -> F, word by word.
  kOpQkSoftmax = 5,       // Q.K^T, threshold levels, softmax codes into F.
  kOpPv = 6,              // P.V with zero-point corrections, into F.
  kOpContextUniform = 7,  // Uniform-layer context from the V column sums.
  kOpMap = 8,             // 256-entry int8 table, S2 -> F (TANH).
  kOpBmm = 9,             // Legacy BATCH_MATMUL: X in F (lane =
                          // row of X), W in S2 (lane = row of W), int8
                          // out with both zero points; ENABLE_BMM=1 only.
  kOpHang = 127,          // Test only: never finishes, so the NPU timeout
                          // ends it (sets NPU_STATUS_TIMEOUT, rd = 0).
};

// Registers, written with kNpuSetReg. 32 bits each; "signed" registers hold
// a two's complement value.
enum NpuRegister {
  kRegLanes = 0,       // Active lanes 1..125. Others are "don't care".
  kRegDebugNode = 1,   // TFLM node number of the op (host test model only).
  kRegSrc = 2,         // Source location (NPU_LOC below).
  kRegDst = 3,         // Destination location.
  kRegK = 4,           // FC input length in columns (multiple of 4).
  kRegRows = 5,        // FC rows (outputs per token).
  kRegWeightAddr = 6,  // DDR byte address, 4-byte aligned.
  kRegBiasAddr = 7,    // DDR byte address of int32 bias[rows].
  kRegMult = 8,        // Requant multiplier (MBQM), > 0.
  kRegShift = 9,       // Requant shift (signed; < 0 is a right shift).
  kRegOutZp = 10,      // Output zero point (signed).
  kRegActMin = 11,     // Lower clamp (signed); the upper clamp is 127.
  kRegFlags = 12,      // kFc* flags.
  kRegParamAddr = 13,  // DDR byte address of the op's parameter block.
  kRegInOff = 14,      // FC input offset (-input zero point) for kFcLiveSumW;
                       // kOpBmm: X's offset, signed 16 bits.
  kRegSplit = 15,      // FC rows < split go to S2, the others to F.
  kRegZp2 = 16,        // Second zero point: zv for kOpPv, kOpContextUniform;
                       // the W zero point for kOpBmm.
  kRegAux = 17,        // kOpGather: position base address.
                       // kOpContextUniform: softmax weight W(125).
                       // kOpBmm: S2 word of W's column 0 (NPU_LOC).
  kRegCount = 18
};

// Store locations for kRegSrc and kRegDst: store in bits 31..28, first
// column (F) or word (S1, S2) in bits 11..0.
enum NpuStore {
  kStoreNone = 0,
  kStoreF = 1,
  kStoreS1 = 2,
  kStoreS2 = 3,
};
#define NPU_LOC(store, base) ((uint32_t)(store) << 28 | (uint32_t)(base))
#define NPU_LOC_STORE(loc) ((uint32_t)(loc) >> 28)
#define NPU_LOC_BASE(loc) ((uint32_t)(loc) & 0xFFFu)

// rs2 of kNpuStoreWrite and kNpuStoreRead: a location (store in bits
// 31..28, index in bits 11..0) plus the lane in bits 22..16. The 4 bytes
// are the 4 entries that follow each other in the lane's row of the tensor:
//   F:      columns 4w .. 4w + 3, w = index bits 10..2 (one word, 4 banks);
//   S1, S2: words 4g .. 4g + 3,   g = index bits 8..2.
// Byte i of rs1 / rd is entry i. All other index bits are ignored. Lanes
// 125..127 write nothing and read 0; stores 4..15 too.
#define NPU_STORE_ADDR(store, lane, index) \
  (NPU_LOC(store, index) | ((uint32_t)(lane) & 0x7Fu) << 16)
#define NPU_ADDR_LANE(addr) (((uint32_t)(addr) >> 16) & 0x7Fu)

// The status word: kNpuStoreRead of store kStoreNone. Bits are sticky until
// kNpuReset (or the hardware reset).
#define NPU_STATUS_TIMEOUT 1u  // An instruction was ended by the timeout.

// kRegFlags bits of kOpFc.
enum NpuFcFlag {
  kFcResidual = 1 << 0,  // out' = ADD(out, S1[row]) with the ADD block at
                         // kRegParamAddr; per-lane sums of out' for MEAN.
  kFcColSum = 1 << 1,    // colsum[row] = sum over lanes of out (raw codes).
  kFcQSum = 1 << 2,      // qsum[lane][row / 64] = sum of out (raw codes).
  kFcZeroMap = 1 << 3,   // zero[row] = every active lane's out == kRegOutZp.
  kFcLiveSumW = 1 << 4,  // bias += kRegInOff * (sum of the weights streamed).
  kFcSparse = 1 << 5,    // Skip beats whose 4 input columns are all zero[].
  kFcResult = 1 << 6,    // Lane 0 of row r goes to byte r of rd. No store.
};

// Parameter blocks in DDR. Offsets and sizes in 32-bit words; all
// little-endian int32 unless noted. An "ADD block" is shared by ADD, SUB and
// SQUARED_DIFFERENCE: two 256-entry tables of the single-input MBQM stage,
// then the output stage.
#define NPU_ADD_T1 0       // int32[256]: stage of input 1, index x + 128.
#define NPU_ADD_T2 256     // int32[256]: stage of input 2.
#define NPU_ADD_MULT 512   // Output multiplier.
#define NPU_ADD_SHIFT 513  // Output shift.
#define NPU_ADD_ZP 514     // Output zero point.
#define NPU_ADD_WORDS 515

// A MUL block: out = MBQM((a + off1) * (b + off2)) + zp.
#define NPU_MUL_OFF1 0
#define NPU_MUL_OFF2 1
#define NPU_MUL_MULT 2
#define NPU_MUL_SHIFT 3
#define NPU_MUL_ZP 4
#define NPU_MUL_WORDS 5

// A MEAN staircase: out = lowest + #(thresholds <= sum).
#define NPU_STAIR_LOWEST 0
#define NPU_STAIR_COUNT 1       // 0..255 thresholds in use.
#define NPU_STAIR_THRESHOLDS 2  // int32[255], ascending, unused = INT32_MAX.
#define NPU_STAIR_WORDS 257

// The LayerNorm block (kOpLayerNorm), one per LayerNorm.
#define NPU_LN_MEAN 0                                      // stair: mean
#define NPU_LN_SQDIFF (NPU_LN_MEAN + NPU_STAIR_WORDS)      // ADD block
#define NPU_LN_VARIANCE (NPU_LN_SQDIFF + NPU_ADD_WORDS)    // stair: variance
#define NPU_LN_RSQRT (NPU_LN_VARIANCE + NPU_STAIR_WORDS)   // int8[256]
#define NPU_LN_GAIN (NPU_LN_RSQRT + 64)                    // MUL(r, gamma)
#define NPU_LN_SCALED_X (NPU_LN_GAIN + NPU_MUL_WORDS)      // MUL(x, g)
#define NPU_LN_SCALED_M (NPU_LN_SCALED_X + NPU_MUL_WORDS)  // MUL(m, g)
#define NPU_LN_SHIFT (NPU_LN_SCALED_M + NPU_MUL_WORDS)     // SUB(beta, sm)
#define NPU_LN_OUT (NPU_LN_SHIFT + NPU_ADD_WORDS)          // ADD(sx, shift)
#define NPU_LN_GAMMA (NPU_LN_OUT + NPU_ADD_WORDS)          // int8[512]
#define NPU_LN_BETA (NPU_LN_GAMMA + 128)                   // int8[512]
#define NPU_LN_WORDS (NPU_LN_BETA + 128)

// The Q.K^T block (kOpQkSoftmax), one per attention.
#define NPU_QK_ZQ 0          // Zero point of Q (lhs).
#define NPU_QK_ZK 1          // Zero point of K (rhs).
#define NPU_QK_LEVELS 2      // Number of thresholds in use (0..3).
#define NPU_QK_THRESHOLDS 3  // int32[3]: level = #(thresholds <= acc).
#define NPU_QK_WEIGHT 6      // int32[126]: softmax weight W(n), n = 0..125.
#define NPU_QK_WORDS 132

// kOpMap: the table is int8[256] (64 words), index x + 128.
#define NPU_MAP_WORDS 64

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_NPU_NPU_ISA_H_
