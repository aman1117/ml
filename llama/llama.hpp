#pragma once
/// @file
/// A LLaMA-style Transformer (decoder only) from scratch, with a HAND-WRITTEN backward pass for every
/// layer. It is the direct upgrade of the mini-GPT in ../transformer/transformer.hpp and trains on the
/// same text (../rnn/input.txt) with the same settings, so the losses compare directly.
///
/// What changed from GPT-2 (README section 1):
///     GPT-2                                   LLaMA (this file)
///     x = wte[idx] + wpe[0..T-1]              x = tok_embeddings[idx]       (no position table)
///     LayerNorm (γ, β, subtract the mean)     RMSNorm (γ only, no mean)
///     q, k, v = x W_qkv + b                   q = x wq, k = x wk, v = x wv  (no biases; n_kv_head
///                                             ≤ n_head key/value heads: grouped-query attention)
///     learned absolute positions              RoPE: rotate q and k by position·θ_i
///     MLP: GELU(x W_1 + b_1) W_2 + b_2        SwiGLU: (silu(x w1) ⊙ x w3) w2,  hidden ≈ 8/3·d
///
/// Forward pass (one row per token; x has shape (B, T, C)):
///     x = tok_embeddings[idx]
///     repeat n_layer times (pre-norm block):
///         x = x + Attention(RMSNorm(x))       q, k rotated by RoPE; causal mask; GQA
///         x = x + FeedForward(RMSNorm(x))     SwiGLU
///     logits = RMSNorm(x) W_out               (B, T, V)
///     L = mean over all (b, t) of  -log softmax(logits[b, t])[target[b, t]]
///
/// The parts that did NOT change (Linear, Embedding, softmax, cross-entropy, AdamW, warmup + cosine
/// schedule, gradient clipping, data loading) come unchanged from ../transformer/transformer.hpp, so
/// this file contains only what is new. Parameter names follow Meta's LLaMA code (tok_embeddings,
/// attention.wq/wk/wv/wo, feed_forward.w1/w2/w3, attention_norm, ffn_norm, norm, output), so you can
/// map them onto a real checkpoint. gradient_check.cpp verifies every backward().
///
/// The template parameter R is the type of a "real number": float to train, double to check.

#include "transformer/transformer.hpp"

namespace llama {

using namespace lab;
using transformer::AdamW;
using transformer::Batch;
using transformer::Corpus;
using transformer::Embedding;
using transformer::History;
using transformer::Layer;
using transformer::Linear;
using transformer::load_text;
using transformer::Param;
using transformer::Params;
using transformer::sample_next;
using transformer::TrainOptions;

/// The parameters of a part, with the name of the part in front: "W" of "wq" becomes "wq.W".
template <class R> void add_params(Params<R>& all, const std::string& part, const Params<R>& params) {
    for (const Param<R>& p : params) all.push_back({part + "." + p.name, p.value, p.grad});
}

// ---------------------------------------------------------------- RMSNorm

/// y = γ ⊙ x / rms(x),   rms(x) = √(mean(x²) + ε)   over the C features of each token.
///
/// LayerNorm without the mean subtraction and without β (Zhang & Sennrich, 2019).
template <class R> class RMSNorm : public Layer<R> {
  public:
    explicit RMSNorm(i64 C, double eps = 1e-5) : weight({C}, R{1}), eps(eps) {}
    Array<R> forward(const Array<R>& x) {
        rstd = R{1} / sqrt(mean(x * x, -1, true) + static_cast<R>(eps));  // (..., 1)
        xhat = x * rstd;
        return weight * xhat;
    }
    Array<R> backward(const Array<R>& dy) {
        dweight = sum((dy * xhat).reshape({-1, weight.size()}), 0);
        const Array<R> dxhat = dy * weight;
        // xhat_i = x_i·r with r = (mean(x²) + ε)^(-1/2), so ∂r/∂x_j = -r³ x_j / C and
        //   dx_j = r·dxhat_j - r³ x_j/C · Σ_i dxhat_i x_i = r·(dxhat_j - xhat_j·mean(dxhat ⊙ xhat)).
        // LayerNorm's backward had one more term (- mean(dxhat)) because it also subtracts the mean.
        return rstd * (dxhat - xhat * mean(dxhat * xhat, -1, true));
    }
    Params<R> params() override { return {{"weight", &weight, &dweight}}; }

    Array<R> weight, dweight;  ///< γ, one gain per feature
    Array<R> rstd, xhat;
    double eps;
};

// ---------------------------------------------------------------- RoPE: rotary position embedding

/// θ_i = base^(-2i/hs) for the hs/2 pairs of dimensions (2i, 2i+1), in radians per position. Pair 0
/// turns 1 radian per position; the last pair needs about 2π·base positions for one turn.
inline std::vector<double> rope_freqs(i64 hs, double base = 10000.0) {
    std::vector<double> theta;
    for (i64 i = 0; i < hs; i += 2) theta.push_back(std::pow(base, -static_cast<double>(i) / static_cast<double>(hs)));
    return theta;
}

/// cos and sin of position·θ_i, each (T, hs/2): one row per position.
template <class R> struct Angles {
    Array<R> cos, sin;
};
/// The angles for the T positions first, first + 1, ... Computed in double: with positions in the
/// thousands, float would lose the digits that decide the angle.
template <class R> Angles<R> rope_angles(i64 first, i64 T, i64 hs, double base = 10000.0) {
    const std::vector<double> theta = rope_freqs(hs, base);
    Angles<R> a{Array<R>({T, hs / 2}), Array<R>({T, hs / 2})};
    for (i64 t = 0; t < T; ++t)
        for (i64 i = 0; i < hs / 2; ++i) {
            const double angle = static_cast<double>(first + t) * theta[i];
            a.cos(t, i) = static_cast<R>(std::cos(angle)), a.sin(t, i) = static_cast<R>(std::sin(angle));
        }
    return a;
}

/// Rotate every pair (x[2i], x[2i+1]) of the last axis by the angle of its position. x: (..., T, hs).
///
/// In complex numbers, z_i = x[2i] + j·x[2i+1] becomes z_i · e^{j·m·θ_i}. direction = -1 rotates
/// backwards (the inverse).
template <class R> Array<R> rope_rotate(const Array<R>& x, const Angles<R>& angles, int direction = 1) {
    const i64 T = x.dim(-2), hs = x.dim(-1);
    Array<R> out(x.shape());
    for (i64 row = 0; row < x.size() / hs; ++row) {
        const R *in = x.data() + row * hs, *cos = angles.cos.data() + row % T * (hs / 2), *sin = angles.sin.data() + row % T * (hs / 2);
        R* o = out.data() + row * hs;
        for (i64 i = 0; i < hs / 2; ++i) {
            const R s = static_cast<R>(direction) * sin[i];
            o[2 * i] = in[2 * i] * cos[i] - in[2 * i + 1] * s;
            o[2 * i + 1] = in[2 * i] * s + in[2 * i + 1] * cos[i];
        }
    }
    return out;
}

/// No parameters. Forward rotates by +m·θ_i, backward by -m·θ_i: a rotation is orthogonal
/// (R⁻¹ = Rᵀ), and the gradient of y = R x is dx = Rᵀ dy.
template <class R> class RoPE : public Layer<R> {
  public:
    explicit RoPE(i64 hs, double base = 10000.0) : hs(hs), base(base) {
        if (hs % 2 != 0) throw std::invalid_argument("RoPE needs an even head size (it rotates pairs of dimensions)");
    }
    Array<R> forward(const Array<R>& x) {  // the tokens are at positions 0..T-1
        angles = rope_angles<R>(0, x.dim(-2), hs, base);
        return rope_rotate(x, angles);
    }
    Array<R> backward(const Array<R>& dy) const { return rope_rotate(dy, angles, -1); }

    i64 hs;
    double base;
    Angles<R> angles;
};

// ---------------------------------------------------------------- grouped-query attention

/// Causal self-attention with RoPE and without biases. There are n_head query heads but only
/// n_kv_head key/value heads: each group of g = n_head / n_kv_head consecutive query heads shares one
/// K/V head (query head h reads K/V head h / g, rounded down).
/// n_kv_head = n_head is ordinary multi-head attention (MHA), n_kv_head = 1 is multi-query (MQA).
///
/// Shapes: x (B, T, C) -> q (B, nh, T, hs) and k, v (B, nkv, T, hs).
///         q is viewed as (B, nkv, g, T, hs) and k, v as (B, nkv, 1, T, hs), so one broadcast matmul
///         gives the scores (B, nkv, g, T, T) without repeating K or V.
template <class R> class Attention : public Layer<R> {
  public:
    Attention(i64 C, i64 n_head, i64 n_kv_head, Generator& rng, double proj_sd = 0.02, double rope_base = 10000.0)
        : n_head(n_head), n_kv_head(n_kv_head), hs(C / n_head), groups(n_head / n_kv_head), scale(1 / std::sqrt(static_cast<double>(hs))),
          wq(C, n_head * hs, rng, 0.02, false), wk(C, n_kv_head * hs, rng, 0.02, false), wv(C, n_kv_head * hs, rng, 0.02, false),
          wo(n_head * hs, C, rng, proj_sd, false), rope_q(hs, rope_base), rope_k(hs, rope_base) {
        if (C % n_head != 0) throw std::invalid_argument("d_model must be divisible by n_head");
        if (n_head % n_kv_head != 0) throw std::invalid_argument("n_kv_head must divide n_head");
    }

    Array<R> split_heads(const Array<R>& z, i64 n) const {  // (B, T, n·hs) -> (B, n, T, hs)
        return z.reshape({z.dim(0), z.dim(1), n, hs}).permute({0, 2, 1, 3});
    }
    Array<R> merge_heads(const Array<R>& z) const {  // (B, n, T, hs) -> (B, T, n·hs)
        return z.permute({0, 2, 1, 3}).reshape({z.dim(0), z.dim(2), z.dim(1) * hs});
    }
    /// (B, nkv, T, hs) -> (B, nkv, 1, T, hs): one K/V head for the g query heads of its group.
    Array<R> for_group(const Array<R>& kv) const { return kv.reshape({kv.dim(0), n_kv_head, 1, kv.dim(2), hs}); }

    /// window > 0: token i only sees tokens i-window+1 .. i (sliding-window attention, as in Mistral;
    /// generate.hpp uses it to check its rolling cache). 0 = all earlier tokens.
    Array<R> forward(const Array<R>& x, i64 window = 0) {
        const i64 B = x.dim(0), T = x.dim(1);
        qg = rope_q.forward(split_heads(wq.forward(x), n_head)).reshape({B, n_kv_head, groups, T, hs});
        k = rope_k.forward(split_heads(wk.forward(x), n_kv_head));
        v = split_heads(wv.forward(x), n_kv_head);  // V is not rotated: positions decide who looks at whom
        Array<R> scores = matmul(qg, for_group(k).swapaxes(-1, -2)) * static_cast<R>(scale);  // (B, nkv, g, T, T)
        constexpr R never = -std::numeric_limits<R>::infinity();  // softmax gives it weight exactly 0
        for (i64 row = 0; row < scores.size() / T; ++row) {
            const i64 i = row % T;  // the position of this query
            R* s = scores.data() + row * T;
            std::fill(s + i + 1, s + T, never);                                   // the future
            if (window > 0 && i >= window) std::fill(s, s + i - window + 1, never);  // the past that slid out
        }
        att = softmax(scores);
        return wo.forward(merge_heads(matmul(att, for_group(v)).reshape({B, n_head, T, hs})));
    }

    Array<R> backward(const Array<R>& dout) {
        const i64 B = qg.dim(0), T = qg.dim(3);
        const Array<R> dy = split_heads(wo.backward(dout), n_head).reshape(qg.shape());  // (B, nkv, g, T, hs)
        const Array<R> datt = matmul(dy, for_group(v).swapaxes(-1, -2));                 // y = A v -> dA = dy vᵀ
        // One K/V head was used by all g query heads of its group, so its gradient is the SUM over
        // that group (axis 2). This is the only new thing in GQA's backward.
        const Array<R> dv = sum(matmul(att.swapaxes(-1, -2), dy), 2);  // (B, nkv, T, hs)
        const Array<R> dscores = att * (datt - sum(datt * att, -1, true)) * static_cast<R>(scale);
        const Array<R> dq = matmul(dscores, for_group(k)).reshape({B, n_head, T, hs});
        const Array<R> dk = sum(matmul(dscores.swapaxes(-1, -2), qg), 2);
        // Un-rotate dq and dk (turn by -m·θ), then the three Linear layers as usual.
        return wq.backward(merge_heads(rope_q.backward(dq))) + wk.backward(merge_heads(rope_k.backward(dk))) + wv.backward(merge_heads(dv));
    }
    Params<R> params() override {
        Params<R> all;
        add_params(all, "wq", wq.params()), add_params(all, "wk", wk.params()), add_params(all, "wv", wv.params()), add_params(all, "wo", wo.params());
        return all;
    }

    i64 n_head, n_kv_head, hs, groups;
    double scale;
    Linear<R> wq, wk, wv, wo;
    RoPE<R> rope_q, rope_k;
    Array<R> qg, k, v, att;
};

// ---------------------------------------------------------------- SwiGLU feed-forward

/// LLaMA's rule for the hidden size: 2/3 of 4d (so 3 matrices cost what GPT's 2 did), optionally
/// scaled (Llama 2 70B and Llama 3 use 1.3), rounded UP to a multiple of `multiple_of`.
///     d = 64                                         -> 170    -> 176
///     d = 4096, multiple_of = 256                    -> 10,922 -> 11,008   (LLaMA-7B)
///     d = 8192, multiple_of = 4096, multiplier = 1.3 -> 28,398 -> 28,672   (Llama 2 70B)
inline i64 ffn_hidden_size(i64 d, i64 multiple_of = 16, double multiplier = 1.0) {
    const i64 hidden = static_cast<i64>(multiplier * static_cast<double>(2 * 4 * d / 3));
    return multiple_of * ((hidden + multiple_of - 1) / multiple_of);
}

/// SwiGLU (Shazeer, 2020): y = (silu(x w1) ⊙ (x w3)) w2,  silu(a) = a·σ(a).
///
/// w1, w3: (C, H)   w2: (H, C). The "gate" x w1 decides, per hidden unit, how much of the "value"
/// x w3 gets through.
template <class R> class FeedForward : public Layer<R> {
  public:
    FeedForward(i64 C, i64 hidden, Generator& rng, double proj_sd = 0.02)
        : w1(C, hidden, rng, 0.02, false), w3(C, hidden, rng, 0.02, false), w2(hidden, C, rng, proj_sd, false) {}
    Array<R> forward(const Array<R>& x) {
        a = w1.forward(x), b = w3.forward(x);
        s = sigmoid(a);
        silu = a * s;
        return w2.forward(silu * b);
    }
    Array<R> backward(const Array<R>& dy) {
        const Array<R> dh = w2.backward(dy);
        const Array<R> db = dh * silu;
        // silu'(a) = σ(a) + a·σ(a)(1 - σ(a)) = σ(a)(1 + a(1 - σ(a)))
        const Array<R> da = dh * b * s * (R{1} + a * (R{1} - s));
        return w1.backward(da) + w3.backward(db);  // x feeds two matrices: its gradients add up
    }
    Params<R> params() override {
        Params<R> all;
        add_params(all, "w1", w1.params()), add_params(all, "w2", w2.params()), add_params(all, "w3", w3.params());
        return all;
    }

    Linear<R> w1, w3, w2;
    Array<R> a, b, s, silu;
};

// ---------------------------------------------------------------- block and model

struct Config {
    i64 vocab_size = 0, n_layer = 2, n_head = 4, n_kv_head = 2, d_model = 64;
    i64 block_size = 32;        ///< the context length T used in training
    i64 ffn_hidden = 0;         ///< 0 = ffn_hidden_size(d_model)
    double rope_base = 10000.0;
    bool tie_weights = false;   ///< use tok_embeddings as the output layer, too
    double norm_eps = 1e-5;
    bool operator==(const Config&) const = default;
};

/// Pre-norm block:  x = x + Attention(RMSNorm(x));  x = x + FeedForward(RMSNorm(x)).
template <class R> class Block : public Layer<R> {
  public:
    Block(const Config& c, Generator& rng, double proj_sd)
        : attention_norm(c.d_model, c.norm_eps), attention(c.d_model, c.n_head, c.n_kv_head, rng, proj_sd, c.rope_base),
          ffn_norm(c.d_model, c.norm_eps), feed_forward(c.d_model, c.ffn_hidden, rng, proj_sd) {}
    Array<R> forward(const Array<R>& in, i64 window = 0) {
        const Array<R> x = in + attention.forward(attention_norm.forward(in), window);
        return x + feed_forward.forward(ffn_norm.forward(x));
    }
    Array<R> backward(const Array<R>& dout) {
        const Array<R> dx = dout + ffn_norm.backward(feed_forward.backward(dout));
        return dx + attention_norm.backward(attention.backward(dx));
    }
    Params<R> params() override {
        Params<R> all;
        add_params(all, "attention_norm", attention_norm.params()), add_params(all, "attention", attention.params());
        add_params(all, "ffn_norm", ffn_norm.params()), add_params(all, "feed_forward", feed_forward.params());
        return all;
    }

    RMSNorm<R> attention_norm;
    Attention<R> attention;
    RMSNorm<R> ffn_norm;
    FeedForward<R> feed_forward;
};

template <class R> class LLaMA {
  public:
    explicit LLaMA(const Config& config, u64 seed = 0) : LLaMA(config, Generator(seed)) {}

    /// Every parameter under a unique name: the path to it in the code, e.g. "layers.0.attention.wq.W".
    Params<R> params() {
        Params<R> all;
        add_params(all, "tok_embeddings", tok_embeddings.params());
        for (std::size_t i = 0; i < layers.size(); ++i) add_params(all, f("layers.{}", i), layers[i].params());
        add_params(all, "norm", norm.params());
        if (output) add_params(all, "output", output->params());
        return all;
    }
    i64 n_params() {
        i64 n = 0;
        for (const Param<R>& p : params()) n += p.value->size();
        return n;
    }

    // -- forward / backward
    /// idx: (B, T) ids. Returns the logits (B, T, V). Unlike the GPT there is no hard limit
    /// T <= block_size (there is no position table), but the model only learned offsets below
    /// block_size; `window` caps them.
    Array<R> forward(const ArrI& idx, i64 window = 0) {
        Array<R> x = tok_embeddings.forward(idx);
        for (Block<R>& blk : layers) x = blk.forward(x, window);
        x_final = norm.forward(x);
        return unembed(x_final);
    }
    /// Scores for every token of the vocabulary: x W_out, or x tok_embeddingsᵀ if the weights are tied.
    Array<R> unembed(const Array<R>& x) {
        if (output) return output->forward(x);
        // Computed as (tok_embeddings xᵀ)ᵀ: a few rows of x are cheaper to transpose than a table with
        // one row for every token of a real vocabulary.
        Shape shape = x.shape();
        shape.back() = config.vocab_size;
        return matmul(tok_embeddings.weight, x.reshape({-1, config.d_model}).t()).t().reshape(shape);
    }
    /// The mean loss per token. Remembers its gradient for backward().
    double loss(const ArrI& idx, const ArrI& targets) {
        transformer::Loss<R> l = transformer::cross_entropy(forward(idx), targets);
        dlogits = std::move(l.dlogits);
        return l.value;
    }
    /// Send `dlogits` back through the model and fill the gradient of every parameter.
    void backward() {
        Array<R> dx, d_tied;
        if (output) {
            dx = output->backward(dlogits);
        } else {
            dx = matmul(dlogits, tok_embeddings.weight);
            d_tied = matmul(dlogits.reshape({-1, config.vocab_size}).t(), x_final.reshape({-1, config.d_model}));
        }
        dx = norm.backward(dx);
        for (auto blk = layers.rbegin(); blk != layers.rend(); ++blk) dx = blk->backward(dx);
        tok_embeddings.backward(dx);                     // the only input: no position table to update
        if (!output) tok_embeddings.dweight += d_tied;  // used twice -> the gradients add up
    }
    /// The attention weights of every layer in the last forward pass, each (B, nh, T, T).
    std::vector<Array<R>> attention_maps() const {
        std::vector<Array<R>> maps;
        for (const Block<R>& blk : layers) {
            const Array<R>& a = blk.attention.att;
            maps.push_back(a.reshape({a.dim(0), config.n_head, a.dim(-2), a.dim(-1)}));
        }
        return maps;
    }

    // -- generation (the simple version: recompute the last block_size tokens for each new one;
    //    generate.hpp has the fast one with a sliding KV cache)
    std::vector<i64> generate(std::vector<i64> ids, i64 n, double temperature, i64 top_k, Generator& rng) {
        for (i64 step = 0; step < n; ++step) {
            const i64 T = std::min<i64>(static_cast<i64>(ids.size()), config.block_size);
            const ArrI context({1, T}, std::vector<i64>(ids.end() - T, ids.end()));
            ids.push_back(sample_next(forward(context).row(0).row(T - 1), temperature, top_k, rng));
        }
        return ids;
    }

    Config config;
    Embedding<R> tok_embeddings;  ///< (V, C). No position table!
    std::vector<Block<R>> layers;
    RMSNorm<R> norm;
    std::optional<Linear<R>> output;  ///< (C, V), empty if the weights are tied
    Array<R> x_final, dlogits;

  private:
    // The same init as our GPT: std 0.02, and the matrices that write into the residual stream (wo, w2)
    // are scaled by 1/√(2 n_layer).
    LLaMA(const Config& c, Generator rng) : config(c), tok_embeddings(c.vocab_size, c.d_model, rng), norm(c.d_model, c.norm_eps) {
        if (config.ffn_hidden == 0) config.ffn_hidden = ffn_hidden_size(c.d_model);
        for (i64 i = 0; i < c.n_layer; ++i) layers.emplace_back(config, rng, 0.02 / std::sqrt(2.0 * static_cast<double>(c.n_layer)));
        if (!c.tie_weights) output.emplace(c.d_model, c.vocab_size, rng, 0.02, false);
    }
};

/// Exact parameter count of this architecture (README section 11).
inline i64 param_count_formula(const Config& c) {
    const i64 V = c.vocab_size, d = c.d_model, H = c.ffn_hidden, hs = d / c.n_head;
    const i64 attention = d * d + 2 * d * c.n_kv_head * hs + d * d;  // wq, wk and wv, wo
    const i64 ffn = 3 * d * H;                                       // w1 and w3: (d, H), w2: (H, d)
    const i64 per_layer = attention + ffn + 2 * d;                   // + the gains of two RMSNorms
    return c.n_layer * per_layer + V * d + d + (c.tie_weights ? 0 : V * d);
}

// ---------------------------------------------------------------- training and evaluation

/// Mean loss per character over the whole text, in windows that don't overlap.
template <class R> double evaluate(LLaMA<R>& model, const std::vector<i64>& data) {
    const Batch b = transformer::all_windows(data, model.config.block_size);
    return transformer::cross_entropy(model.forward(b.x), b.y).value;
}

/// Train a new LLaMA. The loop, the batches, the optimizer and the schedule are those of
/// ../transformer/, so the two models see identical data in identical order. `vocab` (optional) is
/// only used to print samples along the way.
template <class R = float>
std::pair<LLaMA<R>, History> train(const std::vector<i64>& data, const Config& config, const TrainOptions& o = {}, const Vocab* vocab = nullptr) {
    Generator rng(o.seed);
    LLaMA<R> model(config, o.seed);
    const Params<R> params = model.params();
    AdamW<R> opt(params, o.weight_decay);
    History h;
    const double t0 = now();
    for (i64 step = 0; step < o.steps; ++step) {
        const Batch b = transformer::get_batch(data, o.batch_size, config.block_size, rng);
        const double loss = model.loss(b.x, b.y);
        model.backward();
        const double norm = transformer::clip_grad_norm(params, o.clip), lr = transformer::lr_at(step, o.lr, o.warmup, o.steps);
        opt.step(lr);
        h.loss.push_back(loss), h.lr.push_back(lr), h.grad_norm.push_back(norm), h.time.push_back(now() - t0);
        if (!o.verbose || (step % o.print_every != 0 && step != o.steps - 1)) continue;
        const i64 recent = std::min<i64>(o.print_every, step + 1);
        const double avg = std::accumulate(h.loss.end() - recent, h.loss.end(), 0.0) / static_cast<double>(recent);
        print("step {:5d} | loss/char {:.3f} (avg {:.3f}) | ppl {:6.2f} | lr {:.2e} | {:5.1f} s", step, loss, avg, std::exp(avg), lr, now() - t0);
        if (vocab && step % (o.print_every * 5) == 0) {
            Generator sampler(static_cast<u64>(step));
            const std::vector<i64> s = model.generate({0}, 80, 0.8, 0, sampler);
            print("   sample: {}", repr(vocab->decode({s.begin() + 1, s.end()})));
        }
    }
    return {std::move(model), std::move(h)};
}

// ---------------------------------------------------------------- saved models

inline Json to_json(const Config& c) {
    return Json::object({{"vocab_size", c.vocab_size}, {"n_layer", c.n_layer}, {"n_head", c.n_head}, {"n_kv_head", c.n_kv_head},
                         {"d_model", c.d_model}, {"block_size", c.block_size}, {"ffn_hidden", c.ffn_hidden}, {"rope_base", c.rope_base},
                         {"tie_weights", c.tie_weights}, {"norm_eps", c.norm_eps}});
}
inline Config config_from(const Json& j) {
    Config c;
    c.vocab_size = j["vocab_size"].integer(), c.n_layer = j["n_layer"].integer(), c.n_head = j["n_head"].integer();
    c.n_kv_head = j["n_kv_head"].integer(), c.d_model = j["d_model"].integer(), c.block_size = j["block_size"].integer();
    c.ffn_hidden = j["ffn_hidden"].integer(), c.rope_base = j["rope_base"].number();
    c.tie_weights = j["tie_weights"].boolean(), c.norm_eps = j["norm_eps"].number();
    return c;
}

/// Weights + vocabulary + config (+ the training curve, for make_figures.cpp).
template <class R> void save_model(const std::string& path, LLaMA<R>& model, const Vocab& vocab, const History* h = nullptr) {
    Archive a;
    a.put_text("chars", Json(vocab.chars).dump());
    a.put_text("config", to_json(model.config).dump());
    for (const Param<R>& p : model.params()) a.put(p.name, *p.value);
    if (h) a.put("history.loss", h->loss), a.put("history.lr", h->lr), a.put("history.grad_norm", h->grad_norm), a.put("history.time", h->time);
    a.save(path);
}
template <class R> struct Saved {
    LLaMA<R> model;
    Vocab vocab;
    std::optional<History> history;
};
template <class R = float> Saved<R> load_model(const std::string& path) {
    const Archive a = Archive::load(path);
    Saved<R> s{LLaMA<R>(config_from(Json::parse(a.text("config")))), {}, {}};
    for (const Param<R>& p : s.model.params()) *p.value = a.get<R>(p.name);
    std::vector<std::string> chars;
    for (const Json& c : Json::parse(a.text("chars")).items()) chars.push_back(c.str());
    s.vocab = Vocab(chars);
    if (a.contains("history.loss"))
        s.history = History{a.get<double>("history.loss").vec(), a.get<double>("history.lr").vec(), a.get<double>("history.grad_norm").vec(), a.get<double>("history.time").vec()};
    return s;
}

/// The model trained with the default settings: loaded from llama/model.bin if it is there, otherwise
/// trained now (a few seconds, the same seed, so the same weights) and saved. R = double gives a copy
/// with the same weights, for checks where round-off must not hide a bug.
template <class R> Saved<R> trained_model() {
    const std::string path = repo_path("llama/model.bin");
    const Corpus corpus = load_text();
    TrainOptions o;
    Config want;
    want.vocab_size = corpus.vocab.size(), want.ffn_hidden = ffn_hidden_size(want.d_model);
    if (file_exists(path)) {
        Saved<R> s = load_model<R>(path);
        if (s.model.config == want && s.history && static_cast<i64>(s.history->loss.size()) == o.steps) return s;
    }
    print("(no llama/model.bin with the default settings yet: training one, a few seconds)");
    o.verbose = false;
    auto [model, history] = train(corpus.data, want, o);
    save_model(path, model, corpus.vocab, &history);
    return load_model<R>(path);
}

}  // namespace llama
