#pragma once
/// @file
/// Weight quantization from scratch: store the GPT's weights in 8 or 4 bits instead of 32, and
/// measure what it costs in quality.
///
/// Why: decoding is memory-bound (batching.cpp, section 5), so the time per token is roughly (bytes
/// of weights + KV cache) / memory bandwidth. Fewer bytes per weight = faster tokens, a smaller
/// GPU, or room for a bigger batch.
///
/// The schemes (W is our Linear's (n_in, n_out) matrix; an output channel is a column):
///     int8 absmax PER TENSOR    s = max|W| / 127           q = round(W / s), in [-127, 127]
///     int8 absmax PER CHANNEL   s_j = max_i |W_ij| / 127   one scale per output column
///     int4 GROUP-WISE           every `group` consecutive inputs of a column share
///                               s = max|W_g| / 7, q in [-7, 7], two 4-bit values per byte
///     dequantize:               Ŵ = q · s, and |W - Ŵ| <= s / 2 element by element (rounding)
///
/// QLinear takes the place of a transformer::Linear. It keeps only q and the scales, and turns them
/// back into real numbers inside forward(). It exists to measure QUALITY; the kernels that also make
/// small weights FAST are in kernels.hpp.
///
/// Also here: a model with one outlier column that computes exactly the same function (it ruins
/// per-tensor scales), and KV-cache quantization.

#include <bit>

#include "serving/common.hpp"

namespace serving {

using i8 = std::int8_t;
using u16 = std::uint16_t;

// ---------------------------------------------------------------- 16-bit floats

/// fp16: 1 sign bit, 5 exponent bits, 10 fraction bits. Rounds to the nearest, ties to even.
inline u16 to_fp16(float x) {
    const u32 bits = std::bit_cast<u32>(x), sign = bits >> 16 & 0x8000;
    const float a = std::fabs(x);
    if (std::isnan(x)) return static_cast<u16>(sign | 0x7e00);
    if (a >= 65520.0f) return static_cast<u16>(sign | 0x7c00);  // too large: infinity
    if (a < 0x1p-14f)
        return static_cast<u16>(sign | static_cast<u32>(std::nearbyint(a * 0x1p24f)));  // tiny: a multiple of 2^-24
    u32 m = (bits & 0x7fffffff) - (112u << 23);  // the exponent is stored with an offset of 15 instead of 127
    m += 0xfff + (m >> 13 & 1);                  // of the 23 fraction bits 10 stay: round before cutting 13
    return static_cast<u16>(sign | m >> 13);
}
inline float from_fp16(u16 h) {
    const u32 sign = (h & 0x8000u) << 16, exponent = h >> 10 & 31, fraction = h & 1023;
    if (exponent == 0) return (sign ? -1.0f : 1.0f) * static_cast<float>(fraction) * 0x1p-24f;
    if (exponent == 31) return std::bit_cast<float>(sign | 0x7f800000 | fraction << 13);
    return std::bit_cast<float>(sign | (exponent + 112) << 23 | fraction << 13);
}

// ---------------------------------------------------------------- quantizers

/// Small integers and the scales that turn them back into weights: W(i, j) ≈ q(i, j) · scale(i, j).
struct Quantized {
    Array<i8> q;     ///< (n_in, n_out)
    Array<float> s;  ///< (number of groups, n_out), or (1, 1) for one scale for the whole matrix
    i64 group;       ///< how many consecutive inputs share a scale
    float scale(i64 i, i64 j) const { return s(i / group, s.dim(1) == 1 ? 0 : j); }
};

/// The scale that maps the largest value onto the largest integer.
template <class R>
float absmax_scale(R largest, i64 qmax) {
    const float s = static_cast<float>(largest / static_cast<R>(qmax));
    return s == 0 ? 1.0f : s;  // all zeros: any scale works
}
template <class R>
void round_to_grid(const Array<R>& W, i64 qmax, Quantized& out) {
    out.q = Array<i8>(W.shape());
    for (i64 i = 0; i < W.dim(0); ++i)
        for (i64 j = 0; j < W.dim(1); ++j)
            out.q(i, j) = static_cast<i8>(std::clamp<R>(std::nearbyint(W(i, j) / static_cast<R>(out.scale(i, j))),
                                                        static_cast<R>(-qmax), static_cast<R>(qmax)));
}

/// One scale for the whole matrix.
template <class R>
Quantized quant_int8_tensor(const Array<R>& W) {
    Quantized out{{}, Array<float>({1, 1}, absmax_scale(max(abs(W)), 127)), W.dim(0)};
    round_to_grid(W, 127, out);
    return out;
}
/// One scale per `group` consecutive inputs of each output column.
template <class R>
Quantized quant_groups(const Array<R>& W, i64 group, i64 qmax) {
    const i64 n_in = W.dim(0), n_out = W.dim(1);
    if (n_in % group != 0) throw std::invalid_argument(f("{} inputs cannot be split into groups of {}", n_in, group));
    const Array<R> largest = max(abs(W).reshape({n_in / group, group, n_out}), 1);
    Quantized out{{}, largest.map([&](R x) { return absmax_scale(x, qmax); }), group};
    round_to_grid(W, qmax, out);
    return out;
}
/// One scale per output column.
template <class R>
Quantized quant_int8_channel(const Array<R>& W) {
    return quant_groups(W, W.dim(0), 127);
}
template <class R>
Quantized quant_int4_group(const Array<R>& W, i64 group) {
    return quant_groups(W, group, 7);
}

/// Two signed 4-bit values per byte, along the first axis: (q[2i] & 0xF) | (q[2i+1] << 4).
/// Negative numbers are stored in two's complement: -1 is 1111, -8 is 1000 in binary.
inline Array<u8> pack_int4(const Array<i8>& q) {
    const i64 m = q.dim(1);
    Array<u8> p({q.dim(0) / 2, m});
    for (i64 i = 0; i < p.dim(0); ++i)
        for (i64 j = 0; j < m; ++j) p(i, j) = static_cast<u8>((q(2 * i, j) & 0xF) | (q(2 * i + 1, j) & 0xF) << 4);
    return p;
}
inline Array<i8> unpack_int4(const Array<u8>& p) {
    const auto extend = [](int nibble) { return static_cast<i8>((nibble ^ 8) - 8); };  // 0..7 stay, 8..15 become -8..-1
    Array<i8> q({2 * p.dim(0), p.dim(1)});
    for (i64 i = 0; i < p.dim(0); ++i)
        for (i64 j = 0; j < p.dim(1); ++j) q(2 * i, j) = extend(p(i, j) & 0xF), q(2 * i + 1, j) = extend(p(i, j) >> 4);
    return q;
}

// ---------------------------------------------------------------- the layer

enum class Scheme { Fp32, Fp16, Int8Tensor, Int8Channel, Int4 };

/// y = x Ŵ + b, with Ŵ stored as fp16, int8 or packed int4 plus scales. Not trainable.
template <class R>
class QLinear : public Linear<R> {
  public:
    /// `group` matters for int4 only; 0 = one group per column.
    QLinear(const Linear<R>& l, Scheme scheme, i64 group = 32)
        : Linear<R>(l), scheme_(scheme), n_in_(l.W.dim(0)), n_out_(l.W.dim(1)) {
        switch (scheme) {
            case Scheme::Fp16:
                half_ = l.W.map([](R w) { return to_fp16(static_cast<float>(w)); });
                break;
            case Scheme::Int8Tensor:
                weights_ = quant_int8_tensor(l.W);
                break;
            case Scheme::Int8Channel:
                weights_ = quant_int8_channel(l.W);
                break;
            case Scheme::Int4:
                weights_ = quant_int4_group(l.W, group ? std::min(group, n_in_) : n_in_);
                packed_ = pack_int4(weights_.q);  // half a byte per weight
                weights_.q = {};
                break;
            case Scheme::Fp32:
                throw std::invalid_argument("fp32 needs no QLinear");
        }
        this->W = {};  // the original weights are gone: only the small ones are kept
    }

    Array<R> forward(const Array<R>& x) override {
        Array<R> y;
        if (scheme_ == Scheme::Fp16) {
            y = matmul(x, dequantize());
        } else if (scheme_ == Scheme::Int4) {  // one group at a time: y = Σ_g (x_g q_g) ⊙ s_g
            const Array<R> q = unpack_int4(packed_).template as<R>(), s = weights_.s.template as<R>();
            for (i64 g = 0; g < s.dim(0); ++g) {
                const i64 lo = g * weights_.group, hi = lo + weights_.group;
                const Array<R> part = matmul(x.slice(lo, hi, -1), q.slice(lo, hi)) * s.row(g);
                y = g == 0 ? part : y + part;
            }
        } else {  // the scale is the same for all inputs of the sum, so it can be applied afterwards
            y = matmul(x, weights_.q.template as<R>()) * weights_.s.row(0).template as<R>();
        }
        return this->b.empty() ? y : y + this->b;
    }
    /// Ŵ: the weights that forward() works with.
    Array<R> dequantize() const {
        if (scheme_ == Scheme::Fp16) return half_.map([](u16 h) { return static_cast<R>(from_fp16(h)); });
        const Array<i8> q = scheme_ == Scheme::Int4 ? unpack_int4(packed_) : weights_.q;
        Array<R> W({n_in_, n_out_});
        for (i64 i = 0; i < n_in_; ++i)
            for (i64 j = 0; j < n_out_; ++j) W(i, j) = static_cast<R>(q(i, j)) * static_cast<R>(weights_.scale(i, j));
        return W;
    }
    /// Memory for the weights and scales, without the bias.
    i64 weight_bytes() const { return packed_.size() + weights_.q.size() + 2 * half_.size() + 4 * weights_.s.size(); }
    float largest_scale() const { return max(weights_.s); }
    transformer::Params<R> params() override { return {}; }
    std::unique_ptr<Linear<R>> clone() const override { return std::make_unique<QLinear>(*this); }

  private:
    Scheme scheme_;
    i64 n_in_, n_out_;
    Quantized weights_{{}, {}, 1};  // int8 values, and the scales
    Array<u8> packed_;              // int4 values
    Array<u16> half_;               // fp16 values
};

/// Every Linear of a model: all weights but embeddings and LayerNorms.
template <class R>
std::vector<std::pair<std::string, Slot<R>*>> linears(GPT<R>& model) {
    std::vector<std::pair<std::string, Slot<R>*>> out;
    for (std::size_t i = 0; i < model.blocks.size(); ++i) {
        Block<R>& b = model.blocks[i];
        out.push_back({f("h.{}.attn.c_attn", i), &b.attn.c_attn});
        out.push_back({f("h.{}.attn.c_proj", i), &b.attn.c_proj});
        out.push_back({f("h.{}.mlp.c_fc", i), &b.mlp.c_fc});
        out.push_back({f("h.{}.mlp.c_proj", i), &b.mlp.c_proj});
    }
    if (model.lm_head) out.push_back({"lm_head", &model.lm_head});
    return out;
}
/// A copy of the model with every Linear replaced by a QLinear.
template <class R>
GPT<R> quantize_model(const GPT<R>& model, Scheme scheme, i64 group = 32) {
    GPT<R> m = model;
    if (scheme != Scheme::Fp32)
        for (auto& [name, slot] : linears(m)) slot->put(std::make_unique<QLinear<R>>(**slot, scheme, group));
    return m;
}
/// The weights that a Linear works with, quantized or not.
template <class R>
Array<R> effective_weights(const Linear<R>& l) {
    const auto* q = dynamic_cast<const QLinear<R>*>(&l);
    return q ? q->dequantize() : l.W;
}
/// Bytes to store the model: Linears at their (quantized) size, everything else as fp32.
template <class R>
i64 model_bytes(GPT<R>& model) {
    i64 bytes = 0;
    for (const auto& p : model.params()) bytes += 4 * p.value->size();
    for (const auto& [name, slot] : linears(model))
        if (const auto* q = dynamic_cast<const QLinear<R>*>(&**slot)) bytes += q->weight_bytes() + 4 * q->b.size();
    return bytes;
}

// ---------------------------------------------------------------- measurements

struct Agreement {
    double top1;  ///< how often both models find the same next token most likely
    double kl;    ///< mean KL(p_ref || p_other): 0 if they always give the same probabilities
};
/// Compare the next-token distributions of two models at every position of a text.
template <class R>
Agreement compare_models(GPT<R>& ref, GPT<R>& other, const std::vector<i64>& data) {
    const ArrI x = transformer::all_windows(data, ref.config.block_size).x;
    const ArrD p = softmax(ref.forward(x).template as<double>()), q = softmax(other.forward(x).template as<double>());
    const ArrI best_p = argmax(p, -1), best_q = argmax(q, -1);
    double kl = 0;
    for (i64 i = 0; i < p.size(); ++i) kl += p[i] * (std::log(p[i] + 1e-12) - std::log(q[i] + 1e-12));
    return {mean(equal(best_p, best_q)), kl / static_cast<double>(best_p.size())};
}

struct Variant {
    std::string label;
    Scheme scheme;
    i64 group = 0;
};
inline const std::vector<Variant> VARIANTS = {{"fp32", Scheme::Fp32},
                                              {"fp16", Scheme::Fp16},
                                              {"int8 per-tensor", Scheme::Int8Tensor},
                                              {"int8 per-channel", Scheme::Int8Channel},
                                              {"int4 per-channel", Scheme::Int4},
                                              {"int4 group 64", Scheme::Int4, 64},
                                              {"int4 group 32", Scheme::Int4, 32}};

struct VariantResult {
    std::string label;
    i64 bytes;
    double max_error, mean_error;                  ///< of the weights
    double held_loss, train_loss;                  ///< nats per character
    double agreement, kl;                          ///< against fp32, on the held-out text
    double zero_fraction = 0, relative_error = 0;  ///< outlier test: what happened to the normal columns
    double held_bits() const { return held_loss / std::log(2.0); }
};
inline VariantResult evaluate_variant(GPT<float>& ref, const Variant& v, const std::vector<i64>& held,
                                      const std::vector<i64>& train) {
    GPT<float> small = quantize_model(ref, v.scheme, v.group);
    double worst = 0, sum = 0, n = 0;
    const auto before = linears(ref), after = linears(small);
    for (std::size_t k = 0; k < before.size(); ++k) {
        const Array<float>&W = (*before[k].second)->W, Wq = effective_weights(**after[k].second);
        for (i64 i = 0; i < W.size(); ++i) {
            const double e = std::fabs(static_cast<double>(W[i]) - static_cast<double>(Wq[i]));
            worst = std::max(worst, e), sum += e, ++n;
        }
    }
    const Agreement a = compare_models(ref, small, held);
    return {v.label, model_bytes(small), worst, sum / n, evaluate(small, held), evaluate(small, train), a.top1, a.kl};
}

constexpr i64 OUTLIER_CHANNEL = 5;
constexpr float OUTLIER_FACTOR = 50;
/// Scale ONE output column of W_v (inside c_attn) of layer 0 by 50 and divide the matching input row
/// of W_o (c_proj) by 50. Attention is linear in v, so the model computes EXACTLY the same function,
/// but c_attn now has an outlier column, like the outlier features of real LLMs.
inline GPT<float> make_outlier_model(const GPT<float>& model) {
    GPT<float> m = model;
    CausalSelfAttention<float>& a = m.blocks[0].attn;
    const i64 column = 2 * m.config.d_model + OUTLIER_CHANNEL;  // [W_q W_k W_v]: v is the last third
    for (i64 i = 0; i < a.c_attn->W.dim(0); ++i) a.c_attn->W(i, column) *= OUTLIER_FACTOR;
    a.c_attn->b[column] *= OUTLIER_FACTOR;
    for (i64 j = 0; j < a.c_proj->W.dim(1); ++j) a.c_proj->W(OUTLIER_CHANNEL, j) /= OUTLIER_FACTOR;
    return m;
}
/// Quantize the outlier model and see what happens to the normal columns of the outlier matrix.
inline VariantResult evaluate_outlier(GPT<float>& outlier, const Variant& v, const std::vector<i64>& held,
                                      const std::vector<i64>& train) {
    VariantResult r = evaluate_variant(outlier, v, held, train);
    const Array<float>& W = outlier.blocks[0].attn.c_attn->W;
    const Array<float> Wq = effective_weights(*quantize_model(outlier, v.scheme, v.group).blocks[0].attn.c_attn);
    double zeros = 0, error = 0, size = 0, n = 0;
    for (i64 i = 0; i < W.dim(0); ++i)
        for (i64 j = 0; j < W.dim(1); ++j) {
            if (j == 2 * outlier.config.d_model + OUTLIER_CHANNEL) continue;
            zeros += Wq(i, j) == 0, error += std::fabs(Wq(i, j) - W(i, j)), size += std::fabs(W(i, j)), ++n;
        }
    r.zero_fraction = zeros / n, r.relative_error = error / size;
    return r;
}

// ---------------------------------------------------------------- KV-cache quantization

/// Every vector along the last axis (one head of one token) goes through `bits`-bit integers and
/// back, with a scale of its own.
inline Array<float> through_integers(Array<float> z, int bits) {
    const i64 hs = z.dim(-1);
    const float qmax = static_cast<float>((1 << (bits - 1)) - 1);
    for (i64 at = 0; at < z.size(); at += hs) {
        float largest = 0;
        for (i64 i = 0; i < hs; ++i) largest = std::max(largest, std::fabs(z[at + i]));
        const float s = absmax_scale(largest, static_cast<i64>(qmax));
        for (i64 i = 0; i < hs; ++i) z[at + i] = std::clamp(std::nearbyint(z[at + i] / s), -qmax, qmax) * s;
    }
    return z;
}
/// Loss per character when every K and V is stored in the cache with `bits` bits (32 = unchanged).
inline double kv_quant_loss(GPT<float>& model, const std::vector<i64>& data, int bits) {
    const transformer::Batch w = transformer::all_windows(data, model.config.block_size);
    const i64 T = w.x.dim(1), V = model.config.vocab_size;
    Array<float> x = model.wte.forward(w.x) + model.wpe.forward(arange(T));
    for (Block<float>& blk : model.blocks) {
        CausalSelfAttention<float>& a = blk.attn;
        a.project(blk.ln_1.forward(x));
        const Array<float> k = bits < 32 ? through_integers(a.k, bits) : a.k,
                           v = bits < 32 ? through_integers(a.v, bits) : a.v;
        Array<float> scores =
            matmul(a.q, k.swapaxes(-1, -2)) / static_cast<float>(std::sqrt(static_cast<double>(a.hs)));
        for (i64 i = 0; i < scores.size(); ++i)
            if (i % T > i / T % T) scores[i] = -std::numeric_limits<float>::infinity();
        x += a.c_proj->forward(a.merge_heads(matmul(softmax(scores), v)));
        x += blk.mlp.forward(blk.ln_2.forward(x));
    }
    const ArrD p = softmax(model.unembed(model.ln_f.forward(x)).as<double>());
    double loss = 0;
    for (i64 i = 0; i < w.y.size(); ++i) loss -= std::log(p[i * V + w.y[i]] + 1e-12);
    return loss / static_cast<double>(w.y.size());
}
/// The values, plus one 4-byte scale per layer, head, and K or V vector.
inline i64 kv_bytes_per_token(const Config& c, int bits) {
    const i64 values = 2 * c.n_layer * c.d_model * bits / 8;
    return bits == 32 ? values : values + 2 * c.n_layer * c.n_head * 4;
}
struct KVResult {
    int bits;
    double held_loss;
    i64 bytes_per_token;
};

// ---------------------------------------------------------------- all of it

/// Median seconds of one decode step at batch 1.
inline double time_decode(GPT<float>& model, int n = 200) {
    KVCache<float> cache = prefill(model, {1, 2, 3}).cache;
    std::vector<double> times;
    for (int i = 0; i < n; ++i) {
        if (cache.length() == model.config.block_size) cache = prefill(model, {1, 2, 3}).cache;
        const double t0 = now();
        decode_step(model, i % 40, cache);
        times.push_back(now() - t0);
    }
    return median(times);
}

struct QuantizationResults {
    std::vector<VariantResult> variants, outlier;
    double scale_growth;  ///< how much larger the outlier made the one scale of the whole matrix
    std::vector<KVResult> kv;
};
inline QuantizationResults measure_quantization(GPT<float>& model, const Vocab& vocab) {
    const std::vector<i64> held = heldout_ids(vocab), train = train_ids(vocab);
    QuantizationResults out;
    for (const Variant& v : VARIANTS) out.variants.push_back(evaluate_variant(model, v, held, train));
    GPT<float> with_outlier = make_outlier_model(model);
    for (const Variant& v : VARIANTS)
        if (v.scheme != Scheme::Fp16 && (v.scheme != Scheme::Int4 || v.group == 32))
            out.outlier.push_back(evaluate_outlier(with_outlier, v, held, train));
    const auto largest = [](const GPT<float>& m) { return max(abs(m.blocks[0].attn.c_attn->W)); };
    out.scale_growth = largest(with_outlier) / largest(model);
    for (const int bits : {32, 8, 4})
        out.kv.push_back({bits, kv_quant_loss(model, held, bits), kv_bytes_per_token(model.config, bits)});
    return out;
}

}  // namespace serving
