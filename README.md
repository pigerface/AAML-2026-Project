# Final Project: BERT-Medium Accelerator

## Additional Comment

From `Platform`, run `make prog && make run` and press `t` in the menu.
The accelerator uses the supplied BERT-Medium model at **80 MHz** with
all four firmware optimizations enabled. The model and the test fixtures
are unchanged. The timed interval covers `Invoke()` for one input.
Sparse weight reads depend on the input, so cycle counts vary across cases.

`Platform/sw/project.mk` selects the model, profile and tensor arena size.
`Platform/sw/app/platform_config.h` sets `PLATFORM_CLOCK_HZ`.
We use a custom memory layout: `Platform/sw/runtime/linker.ld` clears the
small-data sections at boot. See [Memory layout](#memory-layout).

## Firmware switches

The TA permits skipping operations when the result is identical for every
input (2026-12-03). The defaults in
`Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/npu_switches.h`
enable four independent optimizations.

- `kSkipDeadAttention` skips K, Q and both attention contractions only when
  Prepare proves that all 256 score codes yield the same softmax input.
  For those layers the NPU sums V per column and applies the uniform softmax
  weight before requantization. Other layers run full attention.
- `kLastLayerClsOnly` computes only token zero after the last attention
  contraction when the graph's constant slice selects it. Attention itself
  still includes all 125 keys.
- `kSparseFfnOut` skips groups of four FFN output weights when all four
  input columns equal the activation zero point for every active token.
  Each skipped group would contribute zero. The NPU can merge nearby
  reads and discard a skipped group inside a burst. It starts with the
  raw bias and applies the input offset only to weights used in the sum.
- `kFfnOrder` renumbers the 2,048 FFN neurons of each encoder layer in
  Prepare so that neurons that are often zero together share a group of
  four, which `kSparseFfnOut` can then skip more often. The TA permits
  rearranging weights in Prepare (2026-12-02). Outputs are identical for
  every input; see "Work done in Prepare".

To disable a switch, define `NPU_DISABLE_SKIP_DEAD_ATTENTION`,
`NPU_DISABLE_LAST_LAYER_CLS_ONLY`, `NPU_DISABLE_SPARSE_FFN_OUT` or
`NPU_DISABLE_FFN_ORDER` at the top of that header and rebuild the firmware.
Defining all four selects the dense schedule on the same bitstream.

## Inference

The stock TFLM interpreter visits all 358 nodes in graph order. On the
accelerated path, the first node sends 125 token IDs to the NPU using 63
custom instructions. The NPU executes individual and fused commands. Nodes
whose work was fused, folded into constants or proven unnecessary return
without repeating that work.

Embedding, LayerNorm, the encoder, pooler and classifier keep their
intermediate activations in the NPU's F, S1 and S2 stores. The classifier
returns two int8 logits in the instruction result.

| Required file | Role |
| --- | --- |
| `Platform/hw/srcs/NPU.v` | Decodes the CPU instructions and connects the 125-lane MAC array, activation stores, fused engines and read-only AXI master. Its submodules are in the same directory. |
| `kernels/internal/reference/fully_connected.h` | `NpuFullyConnected` issues the FC commands for 38 projections by default (50 with attention skipping disabled), including the pooler and classifier. The patched `micro/kernels/fully_connected.cc` calls it from `Eval`. |
| `kernels/internal/reference/batch_matmul.h` | `NpuAttentionBatchMatMul` issues the fused QK-softmax or PV command for full attention, or uniform context for a proven constant-score layer. The patched `micro/kernels/batch_matmul.cc` calls it from `BatchMatMulEval`. |

The kernel paths above are relative to
`Platform/sw/tflm_patches/tensorflow/lite/`. Our changes to
`micro/micro_mutable_op_resolver.h` register `Prepare` and `Eval` wrappers
for 14 operator types, including `RESHAPE` and `GATHER`. For `DEQUANTIZE`,
only `Prepare` is wrapped. Its original CPU kernel computes the final floats.
FC and batch matmul use their own kernel entry points.

During `Prepare`, the first node (`RESHAPE`) starts the plan for the embedded
model `g_model`. The last node (`DEQUANTIZE`) completes it through
`PreparePlanNode` in `micro/kernels/npu_plan.cc`. During inference,
`micro/kernels/npu_eval.cc` dispatches the wrapped operations. An interpreter
without a matching active plan executes the reference kernels.

## Work done in Prepare

The runner calls `AllocateTensors()` once per `t` command, before the timed
loop. During allocation the kernels prepare one plan for all test cases.

- Confirm that the interpreter uses `g_model` by checking the first node's
  constant inputs. Check the graph fingerprint, shapes and quantization
  parameters. If a check fails, use reference kernels for the entire model.
- Fold FC input offsets into int32 biases and build the ADD, LayerNorm,
  QK-softmax and TANH lookup tables in the static plan array.
- Verify the mask calculation described below. For each attention layer,
  test all 256 int8 score codes. Use uniform attention only if every code
  gives the same softmax input.
- Enable the final-layer shortcut only when the constant `STRIDED_SLICE`
  selects token 0.
- Check that every FC's raw dot product fits in a signed 26-bit accumulator
  and that weights and any raw bias are 4-byte aligned. If any FC fails
  these shared checks, the entire model uses reference kernels.
- Renumber the FFN neurons of each encoder layer (`kFfnOrder`,
  `micro/kernels/npu_ffn_order.cc`). For layer `l`, new neuron `i` is model
  neuron `kFfnNeuronOrder[l][i]`. Prepare copies the FFN input FC's weight
  rows and bias entries and the FFN output FC's weight columns in that
  order, then folds the FFN input bias from the copy. Both FCs of the
  layer read the copies; nothing else in the model moves.

### FFN neuron order

The FFN input FC (512 → 2,048, fused RELU) feeds the FFN output FC
(2,048 → 512) directly, and no other node reads the 2,048 neurons. Moving
neuron `n` to position `i` in both FCs keeps every term
`w_out[r][n] · relu(w_in[n] · x + b_in[n])` intact. The sum over the neurons
is exact integer addition, so its order does not matter, and every partial
sum fits the accumulator (checked above). Both FCs requantize with one
scale per tensor. The FFN output bias and its per-row weight sum do not
change. The logits are therefore bit-identical for every input. The order
is used only when the model fingerprint matches and the table is a
permutation of 0–2,047; otherwise both FCs read the model's own weights.

The table in `micro/kernels/npu_ffn_order_table.cc` was generated offline
from statistics on 300 self-generated random inputs (uniformly random token
IDs, random sentence-like sequences and mixes of extreme embedding rows,
seed 20261215), never from the five public test cases. For each layer we recorded which neurons are zero for every
token, then greedily formed groups of four neurons that are zero together
on the most inputs, most often zero groups first. On 300 other random
inputs (seed 20261216) the cycle model estimates that the FFN output FCs
need a median of 594K fewer cycles per inference. An order computed from
the weights alone saved about 98K.

During inference, the firmware checks each FFN output projection separately.
Sparse reads require `kSparseFfnOut` and a zero map covering all active
tokens. The input offset must fit in a signed 9-bit field and equal the
negative of the preceding FC's output zero point. If a sparse condition
fails, the NPU reads the full weight rows for that projection.

### Why the NPU receives only token IDs

The runner still supplies both inputs to TFLM. In this model the mask
passes through a quantized subtraction and multiplication before it
reaches any attention score. In `micro/kernels/npu_plan_tables.cc`,
`BuildPlanTables` evaluates those two operations (nodes 3 and 4) for
every possible int8 code from −128 through 127. Each yields **127**.
`WriteQk` therefore folds that same value into the score calculation.
No mask bytes need to cross the CPU–NPU interface, even for an all-zero
mask. If any code fails the check, the reference kernels run instead.
The separate uniform-attention check still runs per layer.

## Memory layout

The supplied flatbuffer is unchanged. The NPU reads its embedding tables, FC
weights and the FFN output FCs' raw biases directly from `g_model` in DDR
(42,311,176 bytes). With `kFfnOrder`, the FFN weights come from the
reordered copies below instead. The memory map, the DDR region and the
8,000,000-byte tensor arena are retained. This is a custom memory layout in
one respect: `Platform/sw/runtime/linker.ld` adds two lines that place the
small-data sections `.sbss` and `.scommon` at the end of `.bss`.

The template's linker script left those sections outside `__bss_start` ..
`__bss_end`, so the startup code never cleared them. They hold variables
that C requires to start at zero, among them newlib's `__malloc_top_pad`.
Without the fix that variable kept whatever an earlier program had left in
DDR. After the larger `.bss` below moved it to a new address, a stale value
made `malloc` fail and `printf("%.6f")` print broken digits, although every
result still passed. With the fix the startup code clears these 60 bytes
too. No other symbol moves: the firmware image differs only in the
`__bss_end` address that the startup code loads.

| Static plan array in `micro/kernels/npu_plan.cc` | RV32 size | Contents |
| --- | ---: | --- |
| `g_words[88008]` | 352,032 bytes | Folded int32 FC biases and the ADD, LayerNorm, QK-softmax and TANH tables. The array is 64-byte aligned and each block starts on a 16-byte boundary. |
| `g_tables[358]` | 1,432 bytes | One 32-bit table pointer per graph node. |
| `g_fc[358]` | 1,432 bytes | One 32-bit pointer per node to FC parameters in the interpreter arena. |

| Reordered FFN weights in `micro/kernels/npu_ffn_order.cc` | RV32 size | Contents |
| --- | ---: | --- |
| `g_ffn_copies[8]` | 16,842,752 bytes | Per encoder layer: the FFN input weights (2,048 × 512 bytes) and int32 bias (8 KiB) and the FFN output weights (512 × 2,048 bytes), in the new neuron order. 4 KB aligned. |
| `kFfnNeuronOrder[8][2048]` | 32,768 bytes | The neuron order, read-only. |

`g_ffn_copies` is a zero-initialized static array in `.bss`. The linker
script's `.bss` lies after `.data`, so `objcopy -O binary` does not include
it in `main.bin` and the upload size grows only by the table and code. The
startup code clears `.bss` at boot. Prepare rewrites the copies on every
`t` command before the cache fence below. The end of `.bss` moves from
48.7 MiB to 64.8 MiB into the 256 MiB DDR. The 64 MiB heap still follows it
and the 64 MiB stack stays at the top.

The three plan arrays occupy 354,896 bytes before linker padding. The plan also
keeps a 4-byte graph owner pointer, a 4-byte used-word count, a 4-byte
fingerprint and four boolean flags for plan eligibility, CLS selection, the
FFN order and the open Prepare pass. The probability base is a 4-byte read-only constant.
`Prepare` publishes the DDR blocks with a cache fence. The NPU reads them
over AXI during inference. Its 2,048-column F store and two 512-word slow stores
each hold one byte per lane per column or word. Activation writes stay on chip.

## CPU timing

The 80 MHz configuration uses these CPU timing changes under the TA's
2026-12-03 allowance for CPU microarchitecture changes. In `Backend_top.v`,
`Exec.v`, `MEM.v`, `PipelineCtrl.v` and `Register.v`, the CPU registers D-cache
acceptance and frontend redirects, uses a rising-edge register file with
write-through, and computes the MEM fast-path decision one stage earlier. In
`dcache_pro.v`, `way_32Bx512.v` and `tag_block18b.v`, the D-cache hit lookup
reads its tags and valid bits with the request index directly without going
through the state-dependent index multiplexer.

`data_block32B.v` selects the D-cache write data before the hit compare.
Byte enables still decide what is written. The branch compare no longer drives
the return-address-stack clear or the ID register enable. `RAS.v` undoes a
wrong-path update one cycle later, and `PipelineCtrl.v`/`Backend_top.v` clear
ID on the cycle after a redirect while reading it as invalid. In CPU
regression tests, the compared instruction traces, DDR contents and UART
output matched the template CPU.

Each registered frontend redirect costs one extra cycle. The overall cost
depends on the workload. In an earlier software-only run of public case 0
with a stub NPU, a 70 MHz CPU prototype used 0.543% more cycles than the
65 MHz template CPU. The firmware layouts also differed. This comparison
does not measure the overhead of the 80 MHz accelerated design.

`dcache_pro.v` selects the load data with the way match
registered when the data BRAM read was issued (`data_o_sel`, the template's
commented-out register), so the tag compare is off the load-data path. This
adds no cycles. In the NPU, `npu_mac_array_v2.v` keeps one copy of the
low-field bias per MAC group, so no single register fans out across the chip.
`CSR.v` retains the template's `mcycle` counter.
