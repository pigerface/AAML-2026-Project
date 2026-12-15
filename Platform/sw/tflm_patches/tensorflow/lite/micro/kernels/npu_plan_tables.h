// Builds the non-FC portion of the DDR image from the prepared TFLM nodes.
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_NPU_PLAN_TABLES_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_NPU_PLAN_TABLES_H_

#include <stdint.h>

namespace tflite {
struct Model;
struct NodeAndRegistration;
namespace npu {
constexpr int kPlanNodes = 358;
bool BuildPlanTables(const Model& model, const NodeAndRegistration* nodes,
                     const int32_t** tables);
}  // namespace npu
}  // namespace tflite
#endif  // TENSORFLOW_LITE_MICRO_KERNELS_NPU_PLAN_TABLES_H_
