// Static DDR plan shared by Prepare and the FC/BMM reference entry points.
// BeginPlan selects the whole-model fast path. FinishPlan publishes the
// completed tables before the first Invoke. A new interpreter rebuilds them.
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_NPU_PLAN_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_NPU_PLAN_H_

#include <stdint.h>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/reference/npu/npu_isa.h"

namespace tflite {
struct Model;
struct SubgraphAllocations;
namespace npu {
struct NpuFcPlan;

void BeginPlan(const Model& model, const SubgraphAllocations* graphs);
void FinishPlan(const Model& model, const SubgraphAllocations* graphs);
// The Prepare of every kernel that can use the plan (PlanKernel, FC, BMM and
// the final DEQUANTIZE) runs `prepare` through this. The graph's
// first node calls BeginPlan before its own Prepare and its last node calls
// FinishPlan after its own, so the stock MicroGraph::PrepareSubgraphs loop
// brackets the plan without a micro_graph.cc patch. A node
// of another interpreter, or of a pass that FinishPlan closed, also begins a
// new plan. The plan is built only for the embedded model g_model, and only
// when the beginning node's constant inputs point into it.
TfLiteStatus PreparePlanNode(TfLiteContext* context, TfLiteNode* node,
                             TfLiteStatus (*prepare)(TfLiteContext* context,
                                                     TfLiteNode* node));
// Q and context reuse one range. Both must be disjoint from probabilities.
constexpr int kAttentionColumn = NPU_HIDDEN;
extern const int kProbabilityColumn;
const TfLiteNode& PlanNode(int index);
// Returns -1 when this interpreter has no active plan.
int PlanNodeIndex(TfLiteContext* context, const TfLiteNode* node);

// Each block begins on a 16-byte boundary.
int32_t* PlanAllocWords(int count);
void RecordFcPlan(int node, const NpuFcPlan& plan);

// These look up prepared FC parameters or the DDR block for a fused
// operation by graph node (MEAN for LayerNorm, score BMM for QK, ADD, TANH).
// After PlanNodeIndex confirms ownership, Eval may use the prepared schedule.
int UniformWeight(int node);  // Negative when full attention is required.
int PlanLanes(int node, int dense_lanes);
const NpuFcPlan* PlanFc(int node);
const int32_t* PlanTable(int node);
// The neuron order that Prepare applies to the FFN whose input or output FC
// is `node` (npu_ffn_order.h), or null: another node, no plan, the switch
// off or an order table that is not a permutation. One answer per plan for
// both FCs of a layer, so they always move together.
const uint16_t* FfnNeuronOrder(int node);
// Sparse FFN: the FFN output FC `ffn_out` reads only the weight beats of
// live input columns (kFcSparse with kFcLiveSumW), and the FFN input FC
// before it writes the zero map. False keeps the dense FFN.
bool SparseFfnOut(int ffn_out);
}  // namespace npu
}  // namespace tflite

extern "C" uint32_t npu_plan_fingerprint(void);

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_NPU_PLAN_H_
