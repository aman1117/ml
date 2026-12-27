#pragma once
/// @file
/// Memory and compute calculator for training a GPT: where the bytes and the FLOPs go, and how each
/// parallelism strategy divides them. Every function is one formula of the README.
///
/// What this teaches (README sections 1, 4, 5, 9-13):
///   1. Parameter counts of four real shapes, GPT-3 Small (125M), GPT-3 XL (1.3B), LLaMA-2-7B and
///      LLaMA-2-70B, from the layer sizes.
///   2. "16 bytes per parameter": Adam in mixed precision keeps bf16 weights (2) and gradients (2),
///      an fp32 master copy (4), and Adam's m (4) and v (4).
///   3. Activation memory per layer (Korthikanti et al. 2022, eq. 1-2):
///          s·b·h·(34 + 5·a·s/h) bytes            16-bit activations, nothing recomputed
///      and what checkpointing and tensor + sequence parallelism do to it.
///   4. ZeRO-1/2/3 model states per GPU, and TP x PP x DP layouts.
///   5. FLOPs = 6·N·D (+ the attention term), training time, MFU, and the bytes that each strategy
///      has to send per step.

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/fmt.hpp"

namespace distributed {

using namespace lab;

constexpr double GB = 1e9;  // decimal, as in GPU data sheets: an "80 GB" H100 has 80e9 bytes

/// The shape of a GPT. GPT-3 rows: Brown et al. 2020, Table 2.1 (we use 16 heads of 128 for 1.3B; the
/// table's 24 heads x 128 are not 2048). LLaMA-2 rows: Touvron et al. 2023 (SwiGLU MLP, no biases,
/// RMSNorm, separate input and output embeddings, grouped-query attention in the 70B).
struct ModelShape {
    std::string name;
    i64 L, d, heads, kv_heads, ffn;  ///< layers, width, query heads, key/value heads, hidden units of the MLP
    bool swiglu;
    i64 V, seq;                      ///< vocabulary, context length
    bool tied;                       ///< one matrix for the input and the output embedding
    double published;                ///< the parameter count that the authors report
};
inline const std::vector<ModelShape> MODELS = {
    {"125M", 12, 768, 12, 12, 3072, false, 50257, 2048, true, 125e6},
    {"1.3B", 24, 2048, 16, 16, 8192, false, 50257, 2048, true, 1.3e9},
    {"7B", 32, 4096, 32, 32, 11008, true, 32000, 4096, false, 6.74e9},
    {"70B", 80, 8192, 64, 8, 28672, true, 32000, 4096, false, 68.98e9},
};
inline const ModelShape& model_shape(std::string_view name) {
    for (const ModelShape& m : MODELS)
        if (m.name == name) return m;
    throw std::invalid_argument("no model '" + std::string(name) + "'");
}

struct Gpu {
    double peak;    ///< FLOP/s of the tensor cores in bf16, without sparsity
    double memory;  ///< bytes
};
constexpr Gpu A100{312e12, 80 * GB}, H100{989e12, 80 * GB};

// ---------------------------------------------------------------- parameters

/// The exact parameter count. GPT style: biases, LayerNorm (gain and shift), learned positions.
/// LLaMA style: no biases, RMSNorm (gain only); rotary positions have no parameters.
inline i64 n_params(const ModelShape& m) {
    const i64 d = m.d, kv = m.kv_heads * (d / m.heads);     // kv: columns of W_k and of W_v
    const i64 attention = d * d + 2 * d * kv + d * d;       // W_q, W_k and W_v, W_o
    const i64 mlp = (m.swiglu ? 3 : 2) * d * m.ffn;         // SwiGLU has a third matrix, the gate
    const i64 embeddings = m.V * d * (m.tied ? 1 : 2);
    if (m.swiglu) return m.L * (attention + mlp + 2 * d) + embeddings + d;                    // + gains of the RMSNorms
    const i64 biases = (d + 2 * kv + d) + (m.ffn + d);
    return m.L * (attention + mlp + biases + 4 * d) + embeddings + 2 * d + m.seq * d;         // + LayerNorms, positions
}

/// What AdamW in mixed precision keeps for N parameters, in bytes.
struct ModelStates {
    double weights_bf16, grads_bf16, master_fp32, adam_m, adam_v;
    double total() const { return weights_bf16 + grads_bf16 + master_fp32 + adam_m + adam_v; }
};
inline ModelStates model_state_bytes(double N) { return {2 * N, 2 * N, 4 * N, 4 * N, 4 * N}; }

// ---------------------------------------------------------------- activations (Korthikanti et al. 2022, section 4)

enum class Recompute { None, Selective, Full };

/// Bytes that ONE layer stores for its backward pass, with 16-bit activations.
///
///     nothing recomputed      s·b·h·(34 + 5·a·s/h)     (all of it / t with tensor + sequence parallelism)
///     selective               s·b·h·34                 attention scores and softmax are recomputed
///     full                    s·b·h·2                  only the layer's input is kept
///
/// 34·s·b·h = attention 11 (QKV input 2; Q, K, V 6; dropout mask 1; W_o input 2) + MLP 19 (input 2; the
/// 4h-wide GELU input and output 16; mask 1) + the inputs of two LayerNorms 4.
/// 5·a·s²·b = the a x s x s attention matrix: softmax output 2, dropout mask 1, dropout output 2.
/// Derived for GPT's 4h-wide GELU MLP; for SwiGLU models it is an approximation. FlashAttention removes
/// the second term too.
inline double activation_bytes_per_layer(const ModelShape& m, double b = 1, double s = 0, double tp = 1, bool sequence_parallel = true,
                                         Recompute r = Recompute::None) {
    if (s == 0) s = static_cast<double>(m.seq);
    const double h = static_cast<double>(m.d), a = static_cast<double>(m.heads);
    if (r == Recompute::Full) return 2 * s * b * h / (sequence_parallel ? tp : 1);
    const double linear = 34 * s * b * h, attention = r == Recompute::None ? 5 * a * s * s * b : 0;
    if (tp == 1 || sequence_parallel) return (linear + attention) / tp;
    // Tensor parallelism alone splits what is inside attention and MLP; 10·s·b·h of LayerNorm and
    // dropout outputs stay whole on every GPU.
    return 24 * s * b * h / tp + 10 * s * b * h + attention / tp;
}
/// All layers, plus the fp32 scores of the output layer (4·s·b·V).
inline double activation_bytes(const ModelShape& m, double b = 1, double s = 0, double tp = 1, Recompute r = Recompute::None) {
    if (s == 0) s = static_cast<double>(m.seq);
    return static_cast<double>(m.L) * activation_bytes_per_layer(m, b, s, tp, true, r) + 4 * s * b * static_cast<double>(m.V) / tp;
}

// ---------------------------------------------------------------- sharding

/// Model states per GPU for N parameters on n data-parallel GPUs (Rajbhandari et al. 2020, Figure 1).
///
///     stage 0 (plain DP)     2N + 2N + 12N
///     ZeRO-1 (optimizer)     2N + 2N + 12N/n
///     ZeRO-2 (+ gradients)   2N + (2N + 12N)/n
///     ZeRO-3 (+ parameters)  (2N + 2N + 12N)/n           = FSDP
struct ZeroBytes {
    double weights, grads, optimizer;
    double total() const { return weights + grads + optimizer; }
};
inline ZeroBytes zero_bytes_per_gpu(double N, double n, int stage) {
    return {2 * N / (stage >= 3 ? n : 1), 2 * N / (stage >= 2 ? n : 1), 12 * N / (stage >= 1 ? n : 1)};
}

/// Memory per GPU of a TP x PP x DP layout. TP and PP split the model states t·p ways, then ZeRO
/// spreads them over the DP group. With 1F1B, the first pipeline stage holds the activations of p
/// micro-batches of L/p layers: as much as L layers of one micro-batch.
struct LayoutBytes {
    double states, activations;
    double total() const { return states + activations; }
};
inline LayoutBytes layout_bytes_per_gpu(const ModelShape& m, i64 tp, i64 pp, i64 dp, i64 micro_batch = 1, int zero = 1,
                                        Recompute r = Recompute::Selective) {
    const double N = static_cast<double>(n_params(m)) / static_cast<double>(tp * pp);
    return {zero_bytes_per_gpu(N, static_cast<double>(dp), zero).total(),
            activation_bytes(m, static_cast<double>(micro_batch), 0, static_cast<double>(tp), r)};
}

// ---------------------------------------------------------------- compute and communication

/// 6·N per token: forward 2N (a multiplication and an addition per weight), backward 4N (two
/// products of the same size: one for the weights, one for the inputs). The attention scores add
/// 12·L·s·d per token (PaLM, Chowdhery et al. 2022, appendix B).
inline double train_flops(const ModelShape& m, double tokens, bool with_attention = true) {
    const double attention = 12 * static_cast<double>(m.L * m.seq * m.d);
    return (6 * static_cast<double>(n_params(m)) + (with_attention ? attention : 0)) * tokens;
}
inline double training_days(const ModelShape& m, double tokens, double n_gpus, const Gpu& gpu = H100, double mfu = 0.4) {
    return train_flops(m, tokens) / (n_gpus * gpu.peak * mfu) / 86400;
}
/// Model FLOPs utilization: the FLOPs per second that the MODEL needs, over the hardware's peak.
/// Recomputed work does not count (with it, one speaks of hardware FLOPs utilization, HFU).
inline double mfu(const ModelShape& m, double tokens_per_second, double n_gpus, const Gpu& gpu = H100, bool with_attention = true) {
    return tokens_per_second * train_flops(m, 1, with_attention) / (n_gpus * gpu.peak);
}
/// Bytes that each GPU sends per optimizer step (bf16 = 2 bytes, ring algorithms).
///     DP, ZeRO-1/2: one all-reduce (or reduce-scatter + all-gather) of 2N bytes      2(n-1)/n · 2N
///     ZeRO-3:       gather the parameters forward AND backward, reduce-scatter       3(n-1)/n · 2N
inline double comm_bytes_per_gpu(double N, double n, int zero_stage) { return (zero_stage == 3 ? 3 : 2) * (n - 1) / n * 2 * N; }

}  // namespace distributed
