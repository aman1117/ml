#pragma once
/// @file
/// Fast kernels for decoding a model that does not fit in the CPU's caches, and what limits them.
///
/// A decode step multiplies a few rows x (one new token per request) by EVERY weight of the model.
/// Two things take time: reading the weights from memory, and the arithmetic. The step cannot be
/// faster than either of them (the "roofline" model):
///
///     time >= max(bytes read / memory bandwidth, FLOPs / peak FLOP/s)
///
/// What real inference libraries do about it, in plain C++:
///   1. STREAMING product: the weights are stored one row per OUTPUT, so that an output is the dot
///      product of x with numbers that are neighbours in memory. All cores read the weights once,
///      in order, however many requests are in the batch.
///   2. FEWER BYTES per weight: bf16 (the upper half of a float, widened inside a register) and
///      int8 (weights AND activations are 8-bit integers, the sums are 32-bit integers, and one
///      float multiplication per output restores the scale).
///   3. FUSED loops: "x * x, then + 1, then tanh, ..." written as one loop reads and writes memory
///      once instead of once per operation. This is what compilers like torch.compile do.
///   4. A DECODER whose KV cache is allocated once and read in place.

#include "serving/quantize.hpp"

namespace serving {

// ---------------------------------------------------------------- number formats

/// The upper 16 bits of a float: the same exponent range, but only 7 fraction bits.
struct Bf16 {
    u16 bits;
};
inline float widen(Bf16 x) { return std::bit_cast<float>(u32{x.bits} << 16); }
/// Round to the nearest, ties to even.
inline Bf16 to_bf16(float x) {
    const u32 bits = std::bit_cast<u32>(x);
    return {static_cast<u16>((bits + 0x7fff + (bits >> 16 & 1)) >> 16)};
}

/// The dot products of ROWS rows of x (one every n numbers) with the same row w of weights. With one
/// running sum per row every addition would wait for the previous one; LANES sums side by side keep
/// several vector registers busy. Four rows at a time also share each load of w.
template <int ROWS, class W>
std::array<float, ROWS> dot_products(const float* x, const W* w, i64 n) {
    constexpr int LANES = ROWS == 1 ? 32 : 16;
    float sums[ROWS][LANES] = {};
    i64 i = 0;
    for (; i + LANES <= n; i += LANES)
        for (int r = 0; r < ROWS; ++r)
            for (int k = 0; k < LANES; ++k) sums[r][k] += x[r * n + i + k] * widen(w[i + k]);
    std::array<float, ROWS> out{};
    for (int r = 0; r < ROWS; ++r) {
        for (int half = LANES / 2; half > 0; half /= 2)  // 32 sums -> 16 -> 8 -> ... -> 1
            for (int k = 0; k < half; ++k) sums[r][k] += sums[r][k + half];
        out[r] = sums[r][0];
        for (i64 j = i; j < n; ++j) out[r] += x[r * n + j] * widen(w[j]);
    }
    return out;
}
/// x · w for 8-bit integers. One product is at most 127 · 127 = 16,129: too much for 8 bits, and three
/// of them are too much for 16 bits, but 32 bits hold the sum of 133,000 products. (Integer sums may
/// be reordered, so here the compiler finds the lanes by itself.)
inline i32 dot_product(const i8* x, const i8* w, i64 n) {
    i32 sum = 0;
    for (i64 i = 0; i < n; ++i) sum += i32{x[i]} * i32{w[i]};
    return sum;
}

// ---------------------------------------------------------------- 1 + 2. the streaming product

/// out(r, j, x_r · w_j) for every row x_r of x (rows, n_in) and every row w_j of w (n_out, n_in).
/// Each w_j is read from memory once and stays in the cache while it meets all rows of x.
template <class X, class W, class Out>
void stream(const X* x, i64 rows, const W* w, i64 n_out, i64 n_in, Out out) {
    parallel_for(n_out, std::max<i64>(1, 250000 / (n_in * rows)), [&](i64 lo, i64 hi) {
        for (i64 j = lo; j < hi; ++j) {
            const W* row = w + j * n_in;
            i64 r = 0;
            if constexpr (std::is_same_v<X, float>) {
                for (; r + 4 <= rows; r += 4) {
                    const std::array<float, 4> four = dot_products<4>(x + r * n_in, row, n_in);
                    for (int k = 0; k < 4; ++k) out(r + k, j, four[k]);
                }
                for (; r < rows; ++r) out(r, j, dot_products<1>(x + r * n_in, row, n_in)[0]);
            } else {
                for (; r < rows; ++r) out(r, j, dot_product(x + r * n_in, row, n_in));
            }
        }
    });
}

/// y = x W + b with the weights stored by output, as Number = float, Bf16 or i8.
template <class Number>
class StreamLinear : public Linear<float> {
  public:
    explicit StreamLinear(const Linear<float>& l) : Linear<float>(l), n_in_(l.W.dim(0)), n_out_(l.W.dim(1)) {
        const Array<float> by_output = l.W.t();
        if constexpr (std::is_same_v<Number, i8>) {
            const Quantized q = quant_int8_channel(l.W);
            w_ = q.q.t().vec();
            scale_ = q.s.vec();
        } else if constexpr (std::is_same_v<Number, Bf16>) {
            for (const float v : by_output) w_.push_back(to_bf16(v));
        } else {
            w_ = by_output.vec();
        }
        this->W = {};
    }
    Array<float> forward(const Array<float>& x) override {
        const i64 rows = x.size() / n_in_;
        Shape shape = x.shape();
        shape.back() = n_out_;
        Array<float> y(shape);
        const auto bias = [&](i64 j) { return b.empty() ? 0.0f : b[j]; };
        if constexpr (std::is_same_v<Number, i8>) {
            // Activations are quantized on the fly. Every token gets a scale of its own, so an
            // answer does not depend on who else is in the batch.
            std::vector<i8> q(static_cast<std::size_t>(x.size()));
            std::vector<float> s(static_cast<std::size_t>(rows));
            for (i64 r = 0; r < rows; ++r) {
                const float* in = x.data() + r * n_in_;
                float largest = 0;
                for (i64 i = 0; i < n_in_; ++i) largest = std::max(largest, std::fabs(in[i]));
                s[r] = absmax_scale(largest, 127);
                for (i64 i = 0; i < n_in_; ++i) q[r * n_in_ + i] = static_cast<i8>(std::nearbyint(in[i] / s[r]));
            }
            stream(q.data(), rows, w_.data(), n_out_, n_in_, [&](i64 r, i64 j, i32 sum) {
                y[r * n_out_ + j] = static_cast<float>(sum) * s[r] * scale_[j] + bias(j);
            });
        } else {
            stream(x.data(), rows, w_.data(), n_out_, n_in_,
                   [&](i64 r, i64 j, float sum) { y[r * n_out_ + j] = sum + bias(j); });
        }
        return y;
    }
    transformer::Params<float> params() override { return {}; }
    std::unique_ptr<Linear<float>> clone() const override { return std::make_unique<StreamLinear>(*this); }

  private:
    i64 n_in_, n_out_;
    std::vector<Number> w_;     // (n_out, n_in)
    std::vector<float> scale_;  // int8 only: one per output
};

/// A copy of the model that decodes with streaming kernels.
template <class Number>
GPT<float> with_kernels(const GPT<float>& model) {
    GPT<float> m = model;
    for (auto& [name, slot] : linears(m)) slot->put(std::make_unique<StreamLinear<Number>>(**slot));
    return m;
}

// ---------------------------------------------------------------- 3. fused loops

/// GELU as one loop. transformer::GELU says the same with nine operations on whole arrays, and each
/// of them reads its inputs from memory and writes a new array.
inline Array<float> fused_gelu(Array<float> x) {
    constexpr float C = static_cast<float>(transformer::GELU<float>::C);
    for (float& v : x) v = 0.5f * v * (1 + fast::tanh(C * (v + 0.044715f * v * v * v)));
    return x;
}
/// LayerNorm as two short loops per token: one for the mean and the variance, one for the result.
inline Array<float> fused_layer_norm(const transformer::LayerNorm<float>& ln, Array<float> x) {
    const i64 C = ln.gamma.size();
    const float *gamma = ln.gamma.data(), *beta = ln.beta.data();
    for (float* row = x.data(); row != x.data() + x.size(); row += C) {
        const float mu = pairwise_sum(row, C) / static_cast<float>(C);
        for (i64 i = 0; i < C; ++i) row[i] -= mu;
        const float rstd =
            1 / std::sqrt(dot_products<1>(row, row, C)[0] / static_cast<float>(C) + static_cast<float>(ln.eps));
        for (i64 i = 0; i < C; ++i) row[i] = gamma[i] * row[i] * rstd + beta[i];
    }
    return x;
}

// ---------------------------------------------------------------- 4. the decoder

/// K and V of B sequences of the same length, in memory that is allocated once: one array
/// (B, nh, T, hs) per layer. Adding a token writes in place; nothing is ever copied.
template <class R>
struct BatchCache {
    std::vector<Array<R>> k, v;
    i64 length = 0;
    BatchCache(const GPT<R>& model, i64 B) {
        for (const Block<R>& blk : model.blocks) {
            k.emplace_back(Shape{B, blk.attn.n_head, model.config.block_size, blk.attn.hs});
            v.push_back(k.back());
        }
    }
};

/// One forward pass over prompts of equal length, idx (B, T). Fills the cache and returns the logits
/// (B, V) of the last position.
template <class R>
Array<R> batch_prefill(GPT<R>& model, const ArrI& idx, BatchCache<R>& cache) {
    const Array<R> logits = model.forward(idx).slice(-1, idx.dim(1), 1).reshape({idx.dim(0), model.config.vocab_size});
    for (std::size_t l = 0; l < model.blocks.size(); ++l) {
        cache.k[l].set_slice(0, model.blocks[l].attn.k, 2);
        cache.v[l].set_slice(0, model.blocks[l].attn.v, 2);
    }
    cache.length = idx.dim(1);
    return logits;
}

/// One new token per sequence; returns the next logits (B, V). `fused` replaces the element-wise
/// operations by the loops above.
template <class R>
Array<R> batch_decode(GPT<R>& model, const std::vector<i64>& tokens, BatchCache<R>& cache, bool fused = false) {
    const i64 B = static_cast<i64>(tokens.size()), t = cache.length;
    if (t >= model.config.block_size) throw std::out_of_range("the KV cache is full");
    const auto norm = [&](transformer::LayerNorm<R>& ln, const Array<R>& x) {
        if constexpr (std::is_same_v<R, float>)
            if (fused) return fused_layer_norm(ln, x);
        return ln.forward(x);
    };
    Array<R> x = model.wte.weight.take(tokens) + model.wpe.weight.row(t);  // (B, C)
    for (std::size_t l = 0; l < model.blocks.size(); ++l) {
        Block<R>& blk = model.blocks[l];
        CausalSelfAttention<R>& a = blk.attn;
        const i64 nh = a.n_head, hs = a.hs, C = nh * hs;
        const Array<R> qkv = a.c_attn->forward(norm(blk.ln_1, x));  // (B, 3C)
        std::vector<i64> at;
        for (i64 j = 0; j <= t; ++j) at.push_back(j * hs);
        Array<R> y({B, C});
        parallel_for(B, std::max<i64>(1, 250000 / (C * (t + 1))), [&](i64 lo, i64 hi) {
            std::vector<R> scratch;
            for (i64 b = lo; b < hi; ++b)
                for (i64 h = 0; h < nh; ++h) {
                    R *K = &cache.k[l](b, h, 0, 0), *V = &cache.v[l](b, h, 0, 0);
                    std::copy_n(&qkv(b, C + h * hs), hs, K + t * hs);  // the newest token joins the cache
                    std::copy_n(&qkv(b, 2 * C + h * hs), hs, V + t * hs);
                    attend_in_place(&qkv(b, h * hs), K, V, at, hs, a.scale, &y(b, h * hs), scratch);
                }
        });
        x += a.c_proj->forward(y);
        Array<R> hidden = blk.mlp.c_fc->forward(norm(blk.ln_2, x));
        if constexpr (std::is_same_v<R, float>)
            hidden = fused ? fused_gelu(std::move(hidden)) : blk.mlp.gelu.forward(hidden);
        else hidden = blk.mlp.gelu.forward(hidden);
        x += blk.mlp.c_proj->forward(hidden);
    }
    ++cache.length;
    return model.unembed(norm(model.ln_f, x));
}

/// Greedy generation with the batch decoder, for one prompt. The same window rule as generate_ids().
template <class R>
std::vector<i64> generate_greedy(GPT<R>& model, std::vector<i64> ids, i64 n) {
    const i64 T = model.config.block_size, start = static_cast<i64>(ids.size());
    const auto last = [&](i64 k) {
        const i64 m = std::min<i64>(k, static_cast<i64>(ids.size()));
        return ArrI({1, m}, std::vector<i64>(ids.end() - m, ids.end()));
    };
    BatchCache<R> cache(model, 1);
    Array<R> logits = batch_prefill(model, last(T), cache);
    for (i64 i = 0; i < n; ++i) {
        ids.push_back(argmax(logits));
        logits =
            cache.length == T ? batch_prefill(model, last(T / 2), cache) : batch_decode(model, {ids.back()}, cache);
    }
    return {ids.begin() + start, ids.end()};
}

// ---------------------------------------------------------------- measurements

/// A model whose weights do not fit in the CPU's caches (53 million parameters, 211 MB as float).
/// The weights are random: the time of a step does not depend on their values.
inline GPT<float> big_model(i64 d_model = 1024, i64 n_layer = 4) {
    return GPT<float>({.vocab_size = 1024, .n_layer = n_layer, .n_head = 8, .d_model = d_model, .block_size = 256});
}

/// Seconds per decode step for B sequences with `context` cached tokens each (the best of `steps`).
inline double decode_time(GPT<float>& model, i64 B = 1, i64 context = 64, int steps = 60, bool fused = false) {
    BatchCache<float> one(model, 1), cache(model, B);
    batch_prefill(
        model, ArrI({1, context}, TorchRng(0).randint(0, model.config.vocab_size, static_cast<std::size_t>(context))),
        one);
    for (std::size_t l = 0; l < cache.k.size(); ++l)  // every sequence starts with the same prompt
        for (i64 b = 0; b < B; ++b) cache.k[l].set_row(b, one.k[l].row(0)), cache.v[l].set_row(b, one.v[l].row(0));
    const std::vector<i64> tokens(static_cast<std::size_t>(B), 0);
    return best_time(
        [&] {
            cache.length = context;  // the same length for every step
            batch_decode(model, tokens, cache, fused);
        },
        steps);
}

struct ThroughputCurve {
    struct Row {
        i64 batch;
        double step_s;
        double tokens_per_s() const { return static_cast<double>(batch) / step_s; }
    };
    std::vector<Row> rows;
    i64 n_params;
};
/// Decode throughput against batch size: memory-bound at first, compute-bound later.
inline ThroughputCurve throughput_curve(const GPT<float>& big,
                                        const std::vector<i64>& batches = {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
    GPT<float> model = with_kernels<float>(big);
    ThroughputCurve out{{}, transformer::param_count_formula(big.config)};
    for (const i64 B : batches) out.rows.push_back({B, decode_time(model, B, 64, B <= 16 ? 60 : B <= 64 ? 20 : 8)});
    return out;
}

/// Bytes per second that all cores together can read from memory (256 MB, far more than the caches).
inline double read_bandwidth() {
    const std::vector<float> data(std::size_t{1} << 26, 1.0f);
    constexpr i64 piece = 4096;
    const i64 pieces = static_cast<i64>(data.size()) / piece;
    std::vector<float> sums(static_cast<std::size_t>(pieces));  // kept, or the compiler would remove the loop
    const double t = best_time([&] {
        parallel_for(pieces, 64, [&](i64 lo, i64 hi) {
            for (i64 p = lo; p < hi; ++p)
                sums[p] = dot_products<1>(data.data() + p * piece, data.data() + p * piece, piece)[0];
        });
    });
    return static_cast<double>(data.size() * sizeof(float)) / t;
}

struct RooflinePoint {
    i64 rows;          ///< tokens that share one read of the weights
    double flops;      ///< work of one product
    double intensity;  ///< FLOPs per byte moved
    double streaming;  ///< FLOP/s of the streaming product, 0 if not measured
    double general;    ///< FLOP/s of matmul() from common/nd.cpp
};
struct Roofline {
    i64 d;
    double bandwidth, peak;  ///< bytes/s, FLOP/s
    std::vector<RooflinePoint> points;
};
/// y = x W with a (d, d) float matrix that does not fit in the caches, for b rows of x.
///
/// FLOPs = 2 b d². Bytes = 4 (d² + 2 b d): read W, read x, write y. So the arithmetic intensity is
/// about b/2 FLOPs per byte: one row (a decode step at batch 1) does 0.5 FLOPs per byte that it
/// reads, and 2,048 rows (a long prefill) about 500. (With 2-byte weights the intensity is b.)
inline Roofline measure_roofline(i64 d = 4096, const std::vector<i64>& batches = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
                                                                                  1024, 2048}) {
    Generator rng(0);
    const Array<float> W = randn<float>(rng, {d, d});
    Roofline out{d, read_bandwidth(), 0, {}};
    for (const i64 b : batches) {
        const Array<float> x = randn<float>(rng, {b, d});
        Array<float> y({b, d});
        const double bd = static_cast<double>(b * d), dd = static_cast<double>(d * d);
        RooflinePoint p{b, 2 * static_cast<double>(b) * dd, 2 * static_cast<double>(b) * dd / (4 * (dd + 2 * bd)), 0,
                        0};
        const int repeats = b <= 64 ? 30 : 5;  // short runs are easily disturbed by other programs
        if (b <= 64)
            p.streaming =
                p.flops /
                best_time(
                    [&] { stream(x.data(), b, W.data(), d, d, [&](i64 r, i64 j, float sum) { y[r * d + j] = sum; }); },
                    repeats);
        p.general = p.flops / best_time([&] { matmul(x, W); }, repeats);
        out.peak = std::max({out.peak, p.streaming, p.general});
        out.points.push_back(p);
    }
    return out;
}

}  // namespace serving
