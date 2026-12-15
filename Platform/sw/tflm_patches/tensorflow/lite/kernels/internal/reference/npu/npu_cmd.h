// Sending NPU instructions from the TFLM kernels.
//
// NpuInsn<funct3, funct7>(rs1, rs2) is one CUSTOM-0 instruction
// (.insn r 0x0B, funct3, funct7, rd, rs1, rs2) on the board. On any other
// target it calls npu_host_exec(), which the x86 kernel harness
// (a host test build) forwards to the C functional model. This header
// does not use sw/app/cfu.h, so the kernels do not depend on sw/app.
//
// The helpers below are the data path between the CPU and the NPU:
// SetRegs / Run start an operation, StoreWrite / StoreRead move 4 bytes of
// one lane (npu_isa.h, NPU_STORE_ADDR), DdrAddress / CleanDataCache hand
// DDR data to the NPU. C++11, header only, no allocation.
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_NPU_NPU_CMD_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_NPU_NPU_CMD_H_

#include <stdint.h>

#include "tensorflow/lite/kernels/internal/reference/npu/npu_isa.h"

#if !defined(__riscv)
extern "C" uint32_t npu_host_exec(uint32_t funct3, uint32_t funct7,
                                  uint32_t rs1, uint32_t rs2);
extern "C" uint32_t npu_host_ddr_address(const void* pointer);
#endif

namespace tflite {
namespace npu {

// funct3 and funct7 are fields of the instruction word, so they must be
// compile-time constants ("i" operands of .insn).
template <uint32_t kFunct3, uint32_t kFunct7>
inline uint32_t NpuInsn(uint32_t rs1, uint32_t rs2) {
  static_assert(kFunct3 < 8 && kFunct7 < 128, "CUSTOM-0 field out of range");
#if defined(__riscv)
  uint32_t rd;
  __asm__ volatile(".insn r 0x0B, %3, %4, %0, %1, %2"
                   : "=r"(rd)
                   : "r"(rs1), "r"(rs2), "i"(kFunct3), "i"(kFunct7)
                   : "memory");
  return rd;
#else
  return npu_host_exec(kFunct3, kFunct7, rs1, rs2);
#endif
}

// Soft reset: NPU registers, token ids and status to 0. The stores keep
// their contents.
inline void Reset() { NpuInsn<kNpuReset, 0>(0, 0); }

// reg[kReg] = first, reg[kReg + 1] = second.
template <uint32_t kReg>
inline void SetRegs(uint32_t first, uint32_t second) {
  // A write starting at Aux sets only the last register.
  static_assert(kReg < kRegCount, "no such NPU register");
  NpuInsn<kNpuSetReg, kReg>(first, second);
}

// Runs operation kOp with the registers; returns rd (kFcResult bytes).
template <uint32_t kOp>
inline uint32_t Run() {
  return NpuInsn<kNpuRun, kOp>(0, 0);
}

// The address the NPU's AXI read port uses for `pointer`. On the board the
// CPU and the NPU see the same physical DDR addresses. On the host a
// pointer has 64 bits, so the kernel harness maps host memory into a 32-bit
// space and the C model maps it back.
inline uint32_t DdrAddress(const void* pointer) {
#if defined(__riscv)
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pointer));
#else
  return npu_host_ddr_address(pointer);
#endif
}

// Makes everything the CPU wrote visible to the NPU. The D-cache is
// write-back and the NPU reads DDR directly, so data written in Prepare
// (folded biases, later tables) may still sit in dirty lines. In this CPU
// fence.i cleans the whole D-cache (dcache_pro.v, clean-all walk).
// Called at the end of Prepare, after which the CPU never
// writes those areas again. Nothing to do on the host.
inline void CleanDataCache() {
#if defined(__riscv)
  __asm__ volatile("fence.i" ::: "memory");
#endif
}

// 4 bytes of rs1 into lane `lane` of a store: F columns index..index+3 or
// S1/S2 words index..index+3 (index a multiple of 4).
inline void StoreWrite(uint32_t store, uint32_t lane, uint32_t index,
                       uint32_t data) {
  NpuInsn<kNpuStoreWrite, 0>(data, NPU_STORE_ADDR(store, lane, index));
}

inline uint32_t StoreRead(uint32_t store, uint32_t lane, uint32_t index) {
  return NpuInsn<kNpuStoreRead, 0>(0, NPU_STORE_ADDR(store, lane, index));
}

// NPU_STATUS_* bits since the last Reset().
inline uint32_t Status() {
  return NpuInsn<kNpuStoreRead, 0>(0, NPU_STORE_ADDR(kStoreNone, 0, 0));
}

// A check that the CPU-NPU wiring works inside a real kernel:
// writes 4 bytes of the kernel's output to a store and reads them back.
// `slot` (the node index) spreads the round trips over all three stores,
// all lanes and many words. Returns false when the NPU gave back something
// else (a broken store or a broken bus).
inline bool StoreRoundTrip(int32_t slot, const int8_t* output) {
  const uint32_t n = static_cast<uint32_t>(slot);
  const uint32_t store = kStoreF + n % 3;
  const uint32_t lane = n % NPU_LANES;
  const uint32_t index =
      (4 * n) % (store == kStoreF ? NPU_F_COLUMNS : NPU_WORDS);
  // The output bytes mixed with the slot, so neighbouring round trips never
  // write the same value.
  uint32_t data = 0;
  for (int i = 0; i < 4; ++i) {
    data |= static_cast<uint32_t>(static_cast<uint8_t>(output[i])) << (8 * i);
  }
  data ^= n * 0x9E3779B1u;
  StoreWrite(store, lane, index, data);
  return StoreRead(store, lane, index) == data;
}

}  // namespace npu
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_NPU_NPU_CMD_H_
