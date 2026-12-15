// Graph-wide Prepare lifecycle and static DDR storage for the accelerated BERT
// schedule.
#include "tensorflow/lite/micro/kernels/npu_plan.h"

#include <string.h>

#include "tensorflow/lite/kernels/internal/reference/npu/npu_cmd.h"
#include "tensorflow/lite/micro/kernels/npu_eval.h"
#include "tensorflow/lite/micro/kernels/npu_fc.h"
#include "tensorflow/lite/micro/kernels/npu_ffn_order.h"
#include "tensorflow/lite/micro/kernels/npu_plan_tables.h"
#include "tensorflow/lite/micro/kernels/npu_switches.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_graph.h"
#include "tensorflow/lite/schema/schema_generated.h"
#if defined(NPU_PLAN_CRC)
#include <stdio.h>
#endif

#if !defined(__riscv)
extern "C" void npu_host_trace_memory(const void* model, const void* plan,
                                      unsigned plan_bytes,
                                      const void* ffn_copies,
                                      unsigned ffn_copy_bytes);
extern "C" void npu_host_plan_ready(const int32_t* words, int count);
#endif

// The model the firmware embeds: Platform/sw/Makefile generates it into
// model_data.c (declared in the generated model_data.h) and tflm_runner.cc
// builds the interpreter from tflite::GetModel(g_model). Only an interpreter
// that runs this model gets the plan. Declared here rather than included,
// because the Makefile generates model_data.h with no ordering against the
// TFLM objects.
extern "C" const uint8_t g_model[];

// Harness negative control: change only the expected softmax zero point.
#ifndef NPU_EXPECTED_PROBABILITY_ZP
#define NPU_EXPECTED_PROBABILITY_ZP (-128)
#endif

namespace tflite {
namespace npu {
// The harness links a second plan with a one-column overlap.
#ifdef NPU_TEST_PROBABILITY_COLUMN
const int kProbabilityColumn = NPU_TEST_PROBABILITY_COLUMN;
#else
const int kProbabilityColumn = 2 * NPU_HIDDEN;
#endif
namespace {

bool AttentionFits() {
  constexpr int kProbabilityWidth = NPU_HEADS * ((NPU_LANES + 3) & ~3);
  return kProbabilityColumn >= 0 &&
         kProbabilityColumn <= NPU_F_COLUMNS - kProbabilityWidth &&
         (kProbabilityColumn + kProbabilityWidth <= kAttentionColumn ||
          kAttentionColumn + NPU_HIDDEN <= kProbabilityColumn);
}

constexpr int kPlanWords =
    88008;  // Includes 16-byte alignment after each block.
alignas(64) int32_t g_words[kPlanWords];
int g_used;
bool g_enabled;
uint32_t g_fingerprint;
const SubgraphAllocations* g_owner;
bool g_building;  // BeginPlan ran and FinishPlan has not.
const int32_t* g_tables[kPlanNodes];
const NpuFcPlan* g_fc[kPlanNodes];

bool g_cls_only;
// BeginPlan: kFfnOrder is on and the order table is a permutation.
bool g_ffn_order;

// The graph fingerprint checks the wiring and shapes. Verify that this
// slice actually consumes only token zero before shortening its producer.
bool SelectsFirstToken(const Model& model) {
  const auto& graph = *model.subgraphs()->Get(0);
  const auto& slice = *graph.operators()->Get(kPooler - 1);
  const auto* options = slice.builtin_options_as_StridedSliceOptions();
  if (!options || options->begin_mask() != 5 || options->end_mask() != 5 ||
      options->shrink_axis_mask() != 2 || options->ellipsis_mask() ||
      options->new_axis_mask())
    return false;
  const int32_t indices[][3] = {{0, 0, 0}, {0, 1, NPU_HIDDEN}, {1, 1, 1}};
  for (int i = 0; i < 3; ++i) {
    const auto* tensor = graph.tensors()->Get(slice.inputs()->Get(i + 1));
    const auto* data = model.buffers()->Get(tensor->buffer())->data();
    if (tensor->type() != TensorType_INT32 || !data ||
        data->size() != sizeof(indices[i]) ||
        memcmp(data->Data(), indices[i], sizeof(indices[i])) != 0)
      return false;
  }
  return true;
}

// Hash serialized scalar values with their lengths. RV32 and the host both
// use little endian. Large trained constants are operands: Prepare reads
// them in place or folds their current contents; they are not assumptions.
class Fingerprint {
 public:
  void Bytes(const uint8_t* data, unsigned size) {
    for (unsigned i = 0; i < size; ++i) {
      value_ = (value_ ^ data[i]) * 16777619u;
    }
  }
  void Word(uint32_t word) {
    Bytes(reinterpret_cast<const uint8_t*>(&word), sizeof(word));
  }
  template <typename T>
  void Vector(const flatbuffers::Vector<T>* v) {
    Word(v ? v->size() : 0);
    if (v) Bytes(v->Data(), v->size() * sizeof(T));
  }
  uint32_t value() const { return value_; }

 private:
  uint32_t value_ = 2166136261u;
};

// These option tables contain scalar fields, except Reshape.new_shape,
// whose vector contents are included explicitly. Include the vtable so a
// field moving between slots cannot silently change the meaning.
void HashOptions(const Operator& op, Fingerprint* hash) {
  hash->Word(op.builtin_options_type());
  const auto* table =
      static_cast<const flatbuffers::Table*>(op.builtin_options());
  if (!table) return;
  const uint8_t* layout = table->GetVTable();
  using flatbuffers::ReadScalar;
  using flatbuffers::voffset_t;
  hash->Bytes(layout, ReadScalar<voffset_t>(layout));
  const unsigned size = ReadScalar<voffset_t>(layout + sizeof(voffset_t));
  const unsigned header = sizeof(flatbuffers::soffset_t);
  hash->Bytes(static_cast<const uint8_t*>(op.builtin_options()) + header,
              size - header);
  if (const auto* reshape = op.builtin_options_as_ReshapeOptions()) {
    hash->Vector(reshape->new_shape());
  }
}

uint32_t ModelFingerprint(const Model& model,
                          const NodeAndRegistration* nodes) {
  if (model.subgraphs()->size() != 1) return 0;
  const SubGraph& graph = *model.subgraphs()->Get(0);
  if (graph.operators()->size() != kPlanNodes) return 0;
  Fingerprint hash;
  hash.Vector(graph.inputs());
  hash.Vector(graph.outputs());
  for (unsigned i = 0; i < graph.operators()->size(); ++i) {
    const Operator& op = *graph.operators()->Get(i);
    hash.Word(nodes[i].registration->builtin_code);
    hash.Word(model.operator_codes()->Get(op.opcode_index())->version());
    hash.Vector(op.inputs());
    hash.Vector(op.outputs());
    HashOptions(op, &hash);
  }
  for (const Tensor* tensor : *graph.tensors()) {
    hash.Word(tensor->type());
    hash.Word(tensor->is_variable());
    hash.Vector(tensor->shape());
    const auto* q = tensor->quantization();
    if (q) {
      hash.Vector(q->scale());
      hash.Vector(q->zero_point());
      hash.Word(q->quantized_dimension());
    }
    const auto* bytes = model.buffers()->Get(tensor->buffer())->data();
    unsigned size = bytes ? bytes->size() : 0;
    hash.Word(size);
    // Mask scalars, epsilon, attention constants, reduction axes, reshape
    // shapes, permutations and slice arguments all fit in 16 bytes.
    if (size && size <= 16) hash.Bytes(bytes->Data(), size);
  }
  return hash.value();
}

// True when the interpreter preparing `node` (in subgraph 0) runs `model`.
// TFLM points the eval tensor of a constant straight at its bytes in the
// flatbuffer, so every constant input of `node` must be the matching buffer
// of `model`, and there must be at least one. The tensor indices come from
// the interpreter; the bound keeps them inside `model` too.
bool RunsModel(TfLiteContext* context, const TfLiteNode* node,
               const Model& model) {
  const auto& tensors = *model.subgraphs()->Get(0)->tensors();
  bool matched = false;
  for (int i = 0; i < node->inputs->size; ++i) {
    const int tensor = node->inputs->data[i];
    if (tensor < 0 || tensor >= static_cast<int>(tensors.size())) continue;
    const auto* bytes =
        model.buffers()->Get(tensors.Get(tensor)->buffer())->data();
    if (bytes == nullptr || bytes->size() == 0) continue;
    if (GetMicroContext(context)->GetEvalTensor(tensor)->data.data !=
        bytes->data()) {
      return false;
    }
    matched = true;
  }
  return matched;
}

// Another model: `graphs` owns no plan, the same fallback as a fingerprint
// miss.
void DropPlan(const SubgraphAllocations* graphs) {
  g_owner = graphs;
  g_building = true;
  g_enabled = false;
  g_ffn_order = false;
  g_fingerprint = 0;
}

#if defined(NPU_PLAN_CRC)
uint32_t PlanCrc() {
  uint32_t crc = 0xffffffffu;
  const auto* bytes = reinterpret_cast<const uint8_t*>(g_words);
  for (int i = 0; i < g_used * 4; ++i) {
    crc ^= bytes[i];
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0u);
    }
  }
  return ~crc;
}
#endif
}  // namespace

void BeginPlan(const Model& model, const SubgraphAllocations* graphs) {
  g_owner = graphs;
  g_building = true;
  g_cls_only = false;
  g_used = 0;
  memset(g_tables, 0, sizeof(g_tables));
  memset(g_fc, 0, sizeof(g_fc));
  g_fingerprint = ModelFingerprint(model, graphs[0].node_and_registrations);
  g_enabled = g_fingerprint == 0xeebc9d82u && AttentionFits();
  if (g_enabled) {
#if !defined(__riscv)
    npu_host_trace_memory(flatbuffers::GetBufferStartFromRootPointer(&model),
                          g_words, sizeof(g_words), FfnCopies(),
                          kFfnLayers * sizeof(FfnCopy));
#endif
    const SubGraph& graph = *model.subgraphs()->Get(0);
    const int prob = graph.operators()->Get(27)->outputs()->Get(0);
    g_enabled = graph.tensors()->Get(prob)->quantization()->zero_point()->Get(
                    0) == NPU_EXPECTED_PROBABILITY_ZP;
  }
  g_ffn_order = g_enabled && kFfnOrder && FfnOrderIsPermutation();
}

void FinishPlan(const Model& model, const SubgraphAllocations* graphs) {
  g_building = false;
  if (!g_enabled || g_owner != graphs) return;
  g_enabled =
      BuildPlanTables(model, graphs[0].node_and_registrations, g_tables);
  if (!g_enabled) return;
  g_cls_only = kLastLayerClsOnly && !CpuAttention() && SelectsFirstToken(model);
  CleanDataCache();
  Reset();
#if defined(NPU_PLAN_CRC)
  printf("NPU plan CRC32 %08lx (%d words)\n",
         static_cast<unsigned long>(PlanCrc()), g_used);
#endif
#if !defined(__riscv)
  npu_host_plan_ready(g_words, g_used);
#endif
}

TfLiteStatus PreparePlanNode(TfLiteContext* context, TfLiteNode* node,
                             TfLiteStatus (*prepare)(TfLiteContext* context,
                                                     TfLiteNode* node)) {
  MicroGraph& graph = GetMicroContext(context)->graph();
  const SubgraphAllocations* graphs = graph.GetAllocations();
  // KernelRunner's mock graph has no allocations; it never had a plan.
  if (graphs == nullptr) {
    return prepare != nullptr ? prepare(context, node) : kTfLiteOk;
  }
  const Model& model = *GetModel(g_model);
  const int subgraph = graph.GetCurrentSubgraphIndex();
  const int index =
      static_cast<int>(reinterpret_cast<const NodeAndRegistration*>(node) -
                       graphs[subgraph].node_and_registrations);
  if ((subgraph == 0 && index == 0) || graphs != g_owner || !g_building) {
    if (subgraph == 0 && RunsModel(context, node, model)) {
      BeginPlan(model, graphs);
    } else {
      DropPlan(graphs);
    }
  }
  if (prepare != nullptr) TF_LITE_ENSURE_OK(context, prepare(context, node));
  // An enabled plan proved that this interpreter runs g_model, so these
  // are its counts; otherwise FinishPlan only closes the pass.
  const auto& subgraphs = *model.subgraphs();
  if (subgraph + 1 == static_cast<int>(subgraphs.size()) &&
      index + 1 ==
          static_cast<int>(subgraphs.Get(subgraph)->operators()->size())) {
    FinishPlan(model, graphs);
  }
  return kTfLiteOk;
}

const TfLiteNode& PlanNode(int index) {
  return g_owner[0].node_and_registrations[index].node;
}

int PlanNodeIndex(TfLiteContext* context, const TfLiteNode* node) {
  if (!g_enabled ||
      GetMicroContext(context)->graph().GetAllocations() != g_owner) {
    return -1;
  }
  // Only a single-subgraph model can pass ModelFingerprint.
  const auto* nodes = g_owner[0].node_and_registrations;
  return static_cast<int>(reinterpret_cast<const NodeAndRegistration*>(node) -
                          nodes);
}

int32_t* PlanAllocWords(int count) {
  if (count <= 0 || count > kPlanWords - g_used) return nullptr;
  int32_t* block = g_words + g_used;
  const int padded = (count + 3) & ~3;
  memset(block, 0, padded * sizeof(*block));
  g_used += padded;
  return block;
}

void RecordFcPlan(int node, const NpuFcPlan& plan) {
  if (!g_enabled) return;
  g_enabled = plan.on_npu;
  g_fc[node] = &plan;
}

int UniformWeight(int node) {
  if (!kSkipDeadAttention || CpuAttention() || node < kFirstLayer ||
      node >= kPooler - 1)
    return -1;
  // Prepare exhaustively composed all 256 score codes with the proven
  // constant mask. Zero thresholds means every key has the same rank.
  const auto* table = PlanTable(node - LayerOffsetOf(node) + kScore);
  return table && table[NPU_QK_LEVELS] == 0 ? table[NPU_QK_WEIGHT + NPU_LANES]
                                            : -1;
}

int PlanLanes(int node, int dense_lanes) {
  const int last_layer = kPooler - 1 - kLayerNodes;
  return g_cls_only && node >= last_layer + kAttentionOut && node < kPooler - 1
             ? 1
             : dense_lanes;
}

const NpuFcPlan* PlanFc(int node) {
  return g_enabled && node >= 0 && node < kPlanNodes ? g_fc[node] : nullptr;
}

const uint16_t* FfnNeuronOrder(int node) {
  constexpr int kLastFfnNode = kFirstLayer + kFfnLayers * kLayerNodes;
  if (!g_enabled || !g_ffn_order || node < kFirstLayer ||
      node >= kLastFfnNode) {
    return nullptr;
  }
  const int offset = LayerOffsetOf(node);
  if (offset != kFfnIn && offset != kFfnOut) return nullptr;
  return kFfnNeuronOrder[(node - kFirstLayer) / kLayerNodes];
}

const int32_t* PlanTable(int node) {
  return g_enabled && node >= 0 && node < kPlanNodes ? g_tables[node] : nullptr;
}

// The sparse FFN output is exact when
//  - a dead column is the FFN output FC's input zero point: the zero map
//    compares the FFN input FC's output with its OutZp, so that zero point
//    must be minus the FFN output FC's InOff;
//  - InOff fits the NPU's 9-bit live-sum operand;
//  - the map covers every token the FFN output FC reads (its Lanes are at
//    most the FFN input FC's).
// The sum over any subset of the beats fits the 26-bit accumulator for
// every FC on the NPU (NpuFcPrepare).
// The legacy kOpBmm build (CpuAttention) keeps a dense FFN.
bool SparseFfnOut(int ffn_out) {
  if (!kSparseFfnOut || CpuAttention()) return false;
  const NpuFcPlan* in = PlanFc(ffn_out - 1);
  const NpuFcPlan* out = PlanFc(ffn_out);
  if (in == nullptr || out == nullptr) return false;
  return out->in_off == -in->out_zp && out->in_off >= -256 &&
         out->in_off <= 255 &&
         PlanLanes(ffn_out, out->tokens) <= PlanLanes(ffn_out - 1, in->tokens);
}
}  // namespace npu
}  // namespace tflite

extern "C" uint32_t npu_plan_fingerprint() {
  return tflite::npu::g_fingerprint;
}
