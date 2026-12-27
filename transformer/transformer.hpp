#pragma once
/// @file
/// A GPT-style Transformer (decoder only) from scratch, with a HAND-WRITTEN backward pass for every
/// layer. It is trained as a character-level language model on the same text as ../rnn/ so the
/// numbers compare directly.
///
/// Forward pass (one row per token; x has shape (B, T, C), see README sections 3-6):
///     x = wte[idx] + wpe[0..T-1]                    token + position embeddings
///     repeat n_layer times (one "block", pre-LayerNorm):
///         x = x + Attn(LN_1(x))                     tokens look at earlier tokens
///         x = x + MLP(LN_2(x))                      each token "thinks" on its own
///     logits = LN_f(x) W_head                       (B, T, V)
///     L = mean over all (b, t) of  -log softmax(logits[b, t])[target[b, t]]
///
///     Attn(x): q, k, v = x W_q, x W_k, x W_v        split into n_head heads of size hs
///              A = softmax(q kᵀ / √hs + causal mask)   y = A v   out = concat(heads) W_o
///     MLP(x):  GELU(x W_1 + b_1) W_2 + b_2          C → 4C → C
///     LN(x):   γ ⊙ (x - mean) / √(var + ε) + β      over the C features of each token
///
/// Every layer is a small class with forward(), which remembers what it needs, and backward(),
/// which turns d(loss)/d(output) into d(loss)/d(input) and stores the gradients of its own
/// parameters. GPT chains them. gradient_check.cpp verifies every backward().
///
/// The template parameter R is the type of a "real number": float to train, double to check.

#include <cmath>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include "common/archive.hpp"
#include "common/check.hpp"
#include "common/json.hpp"
#include "common/nd.hpp"
#include "common/text.hpp"
#include "common/vocab.hpp"

namespace transformer {

using namespace lab;

// ---------------------------------------------------------------- layers

/// One trainable array and its gradient.
template <class R> struct Param {
    std::string name;
    Array<R>* value;
    Array<R>* grad;
};
template <class R> using Params = std::vector<Param<R>>;

template <class R> class Layer {
  public:
    virtual ~Layer() = default;
    virtual Params<R> params() { return {}; }  ///< the layer's own arrays, e.g. "W" and "b"
};

/// Numbers from a bell curve with mean 0 and standard deviation sd.
template <class R> Array<R> init_normal(Generator& rng, Shape s, double sd) {
    Array<R> a(std::move(s));
    for (R& x : a) x = static_cast<R>(rng.standard_normal() * sd);
    return a;
}

/// y = x W + b.   x: (..., n_in)   W: (n_in, n_out)   b: (n_out)
///
/// The functions are virtual so that another layer can stand in for a Linear inside a finished
/// model: LoRA (../finetuning/) and small integer weights (../serving/) do that.
template <class R> class Linear : public Layer<R> {
  public:
    Linear(i64 n_in, i64 n_out, Generator& rng, double sd = 0.02, bool bias = true) : W(init_normal<R>(rng, {n_in, n_out}, sd)) {
        if (bias) b = Array<R>({n_out});
    }
    virtual Array<R> forward(const Array<R>& in) {
        x = in;
        Array<R> y = matmul(x, W);
        if (!b.empty()) y += b;
        return y;
    }
    virtual Array<R> backward(const Array<R>& dy) {
        const Array<R> x2 = x.reshape({-1, W.dim(0)});  // all tokens of all sequences as rows
        const Array<R> dy2 = dy.reshape({-1, W.dim(1)});
        dW = matmul(x2.t(), dy2);  // (n_in, N) (N, n_out)
        if (!b.empty()) db = sum(dy2, 0);
        return matmul(dy, W.t());
    }
    Params<R> params() override {
        Params<R> p = {{"W", &W, &dW}};
        if (!b.empty()) p.push_back({"b", &b, &db});
        return p;
    }
    virtual std::unique_ptr<Linear> clone() const { return std::make_unique<Linear>(*this); }

    Array<R> W, b, dW, db;
    Array<R> x;  ///< the last input
};

/// The place of a Linear inside a model: holds one, or a layer derived from it. Copying a slot
/// copies the layer. An empty slot is false.
template <class R> class Slot {
  public:
    Slot() = default;
    Slot(Linear<R> l) : layer_(std::make_unique<Linear<R>>(std::move(l))) {}  // NOLINT: meant to convert
    Slot(const Slot& o) : layer_(o.layer_ ? o.layer_->clone() : nullptr) {}
    Slot(Slot&&) noexcept = default;
    Slot& operator=(Slot o) noexcept {
        layer_ = std::move(o.layer_);
        return *this;
    }
    ~Slot() = default;
    Linear<R>* operator->() const { return layer_.get(); }
    Linear<R>& operator*() const { return *layer_; }
    explicit operator bool() const { return layer_ != nullptr; }
    void put(std::unique_ptr<Linear<R>> l) { layer_ = std::move(l); }

  private:
    std::unique_ptr<Linear<R>> layer_;
};

/// A lookup table: row i of the (n, C) weight is the vector for id i.
template <class R> class Embedding : public Layer<R> {
  public:
    Embedding(i64 n, i64 C, Generator& rng, double sd = 0.02) : weight(init_normal<R>(rng, {n, C}, sd)) {}
    Array<R> forward(const ArrI& ids) {
        idx = ids;
        Shape s = idx.shape();
        s.push_back(weight.dim(1));
        return weight.take(idx.vec()).reshape(s);
    }
    /// The same as a matmul with one-hot rows: each row's gradient is the sum of the gradients of
    /// every place where that id was used.
    void backward(const Array<R>& dy) {
        const i64 C = weight.dim(1);
        dweight = Array<R>(weight.shape());
        for (i64 i = 0; i < idx.size(); ++i)
            for (i64 c = 0; c < C; ++c) dweight(idx[i], c) += dy[i * C + c];
    }
    Params<R> params() override { return {{"weight", &weight, &dweight}}; }

    Array<R> weight, dweight;
    ArrI idx;
};

/// Normalize each token's C features to mean 0 and variance 1, then scale and shift.
template <class R> class LayerNorm : public Layer<R> {
  public:
    explicit LayerNorm(i64 C, double eps = 1e-5) : gamma({C}, R{1}), beta({C}), eps(eps) {}
    Array<R> forward(const Array<R>& x) {
        const Array<R> mu = mean(x, -1, true), var = lab::var(x, -1, true);  // (B, T, 1)
        rstd = R{1} / sqrt(var + static_cast<R>(eps));
        xhat = (x - mu) * rstd;
        return gamma * xhat + beta;
    }
    Array<R> backward(const Array<R>& dy) {
        const i64 C = gamma.size();
        dgamma = sum((dy * xhat).reshape({-1, C}), 0);
        dbeta = sum(dy.reshape({-1, C}), 0);
        const Array<R> dxhat = dy * gamma;
        // xhat depends on x directly AND through the mean and the variance, which gives the two
        // subtracted terms (README section 7).
        return rstd * (dxhat - mean(dxhat, -1, true) - xhat * mean(dxhat * xhat, -1, true));
    }
    Params<R> params() override { return {{"gamma", &gamma, &dgamma}, {"beta", &beta, &dbeta}}; }

    Array<R> gamma, beta, dgamma, dbeta;
    Array<R> rstd, xhat;
    double eps;
};

/// GELU, tanh approximation (as in GPT-2):  y = 0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))
template <class R> class GELU {
  public:
    static constexpr double C = 0.79788456080286535588;  // √(2/π)
    Array<R> forward(const Array<R>& in) {
        x = in;
        t = tanh(static_cast<R>(C) * (x + static_cast<R>(0.044715) * x * x * x));
        return R{0.5} * x * (R{1} + t);
    }
    Array<R> backward(const Array<R>& dy) const {
        const Array<R> du_dx = static_cast<R>(C) * (R{1} + static_cast<R>(3 * 0.044715) * x * x);
        return dy * (R{0.5} * (R{1} + t) + R{0.5} * x * (R{1} - t * t) * du_dx);
    }
    Array<R> x, t;
};

/// Multi-head causal self-attention. q, k and v come from the SAME sequence x (one big matmul with
/// W_qkv = [W_q W_k W_v]).
///     x (B, T, C) -> q, k, v (B, nh, T, hs) with hs = C / nh
///     scores, A (B, nh, T, T) -> y (B, nh, T, hs) -> concat (B, T, C) -> W_o
template <class R> class CausalSelfAttention {
  public:
    CausalSelfAttention(i64 C, i64 n_head, Generator& rng, double proj_sd = 0.02)
        : n_head(n_head), hs(C / n_head), scale(1 / std::sqrt(static_cast<double>(C / n_head))),
          c_attn(Linear<R>(C, 3 * C, rng)), c_proj(Linear<R>(C, C, rng, proj_sd)) {
        if (C % n_head != 0) throw std::invalid_argument("d_model must be divisible by n_head");
    }

    Array<R> split_heads(const Array<R>& z) const {  // (B, T, C) -> (B, nh, T, hs)
        return z.reshape({z.dim(0), z.dim(1), n_head, hs}).permute({0, 2, 1, 3});
    }
    Array<R> merge_heads(const Array<R>& z) const {  // (B, nh, T, hs) -> (B, T, C)
        return z.permute({0, 2, 1, 3}).reshape({z.dim(0), z.dim(2), n_head * hs});
    }
    /// q, k, v of every token of x, split into heads.
    void project(const Array<R>& x) {
        const i64 C = n_head * hs;
        const Array<R> qkv = c_attn->forward(x);
        q = split_heads(qkv.slice(0, C, -1));
        k = split_heads(qkv.slice(C, 2 * C, -1));
        v = split_heads(qkv.slice(2 * C, 3 * C, -1));
    }

    Array<R> forward(const Array<R>& x) {
        project(x);
        Array<R> scores = matmul(q, k.swapaxes(-1, -2)) * static_cast<R>(scale);  // (B, nh, T, T)
        const i64 T = x.dim(1);
        for (i64 i = 0; i < scores.size(); ++i)  // token t may see 0..t only
            if (i % T > i / T % T) scores[i] = -std::numeric_limits<R>::infinity();
        att = softmax(scores);  // exp(-inf) = 0: future tokens get weight exactly 0
        return c_proj->forward(merge_heads(matmul(att, v)));  // a weighted mix of the value vectors
    }

    Array<R> backward(const Array<R>& dout) {
        const Array<R> dy = split_heads(c_proj->backward(dout));  // (B, nh, T, hs)
        const Array<R> datt = matmul(dy, v.swapaxes(-1, -2));     // y = A v  ->  dA = dy vᵀ
        const Array<R> dv = matmul(att.swapaxes(-1, -2), dy);     //              dv = Aᵀ dy
        // softmax backward, row by row: dS = A ⊙ (dA - Σ_j dA_j A_j).
        // Masked entries have A = 0, so they get zero gradient automatically.
        const Array<R> dscores = att * (datt - sum(datt * att, -1, true)) * static_cast<R>(scale);
        const Array<R> dq = matmul(dscores, k);  // scores = q kᵀ  ->  dq = dS k,  dk = dSᵀ q
        const Array<R> dk = matmul(dscores.swapaxes(-1, -2), q);
        return c_attn->backward(concat<R>({merge_heads(dq), merge_heads(dk), merge_heads(dv)}, -1));
    }

    i64 n_head, hs;
    double scale;
    Slot<R> c_attn;  ///< W_qkv: (C, 3C)
    Slot<R> c_proj;  ///< W_o: (C, C)
    Array<R> q, k, v, att;
};

/// Position-wise feed-forward: Linear(C -> 4C) -> GELU -> Linear(4C -> C).
template <class R> class MLP {
  public:
    MLP(i64 C, Generator& rng, double proj_sd = 0.02) : c_fc(Linear<R>(C, 4 * C, rng)), c_proj(Linear<R>(4 * C, C, rng, proj_sd)) {}
    Array<R> forward(const Array<R>& x) { return c_proj->forward(gelu.forward(c_fc->forward(x))); }
    Array<R> backward(const Array<R>& dy) { return c_fc->backward(gelu.backward(c_proj->backward(dy))); }

    Slot<R> c_fc;
    GELU<R> gelu;
    Slot<R> c_proj;
};

/// One Transformer block, pre-LayerNorm (GPT-2 style):
///     x = x + Attn(LN_1(x))
///     x = x + MLP(LN_2(x))
template <class R> class Block {
  public:
    Block(i64 C, i64 n_head, Generator& rng, double proj_sd) : ln_1(C), attn(C, n_head, rng, proj_sd), ln_2(C), mlp(C, rng, proj_sd) {}
    Array<R> forward(const Array<R>& in) {
        const Array<R> x = in + attn.forward(ln_1.forward(in));
        return x + mlp.forward(ln_2.forward(x));
    }
    Array<R> backward(const Array<R>& dout) {
        // The residual "+" copies the gradient: one copy skips the sublayer untouched (the
        // gradient highway), the other goes through it.
        const Array<R> dx = dout + ln_2.backward(mlp.backward(dout));
        return dx + ln_1.backward(attn.backward(dx));
    }
    /// Its layers by name, in the order in which they are applied.
    std::vector<std::pair<std::string, Layer<R>*>> layers() {
        return {{"ln_1", &ln_1}, {"attn.c_attn", &*attn.c_attn}, {"attn.c_proj", &*attn.c_proj},
                {"ln_2", &ln_2}, {"mlp.c_fc", &*mlp.c_fc},       {"mlp.c_proj", &*mlp.c_proj}};
    }

    LayerNorm<R> ln_1;
    CausalSelfAttention<R> attn;
    LayerNorm<R> ln_2;
    MLP<R> mlp;
};

template <class R> struct Loss {
    double value;
    Array<R> dlogits;  ///< its gradient with respect to the logits
};
/// Mean cross-entropy over all positions. logits: (..., V), targets: one id per position.
template <class R> Loss<R> cross_entropy(const Array<R>& logits, const ArrI& targets) {
    const i64 V = logits.dim(-1), N = targets.size();
    Array<R> p = softmax(logits);
    Array<R> logp({N});
    for (i64 i = 0; i < N; ++i) {
        logp[i] = std::log(p[i * V + targets[i]]);
        p[i * V + targets[i]] -= R{1};  // p - onehot(target)
    }
    return {-mean(logp), p / static_cast<R>(N)};
}

// ---------------------------------------------------------------- the model

struct Config {
    i64 vocab_size = 0, n_layer = 2, n_head = 4, d_model = 64, block_size = 32;
    bool tie_weights = false;
    bool operator==(const Config&) const = default;
};

/// Pick the next id from the logits of the last position. top_k = 0 keeps every token.
template <class R> i64 sample_next(const Array<R>& logits, double temperature, i64 top_k, Generator& rng) {
    ArrD z = logits.template as<double>() / std::max(temperature, 1e-8);
    if (top_k > 0 && top_k < z.size()) {
        std::vector<double> sorted = z.vec();
        std::nth_element(sorted.begin(), sorted.end() - top_k, sorted.end());
        const double kth = *(sorted.end() - top_k);
        for (double& x : z)
            if (x < kth) x = -std::numeric_limits<double>::infinity();  // keep only the k most likely
    }
    return rng.choice(softmax(z).vec());
}

template <class R> class GPT {
  public:
    explicit GPT(const Config& config, u64 seed = 0) : GPT(config, Generator(seed)) {}

    // -- bookkeeping: every layer and every parameter has a unique name such as "h.0.attn.c_attn"
    std::vector<std::pair<std::string, Layer<R>*>> layers() {
        std::vector<std::pair<std::string, Layer<R>*>> out = {{"wte", &wte}, {"wpe", &wpe}};
        for (std::size_t i = 0; i < blocks.size(); ++i)
            for (auto& [name, layer] : blocks[i].layers()) out.push_back({f("h.{}.{}", i, name), layer});
        out.push_back({"ln_f", &ln_f});
        if (lm_head) out.push_back({"lm_head", &*lm_head});
        return out;
    }
    Params<R> params() {
        Params<R> out;
        for (auto& [name, layer] : layers())
            for (Param<R>& p : layer->params()) out.push_back({name + "." + p.name, p.value, p.grad});
        return out;
    }
    i64 n_params() {
        i64 n = 0;
        for (const Param<R>& p : params()) n += p.value->size();
        return n;
    }

    // -- forward / backward
    /// idx: (B, T) ids. Returns the logits (B, T, V).
    Array<R> forward(const ArrI& idx) {
        const i64 T = idx.dim(1);
        if (T > config.block_size) throw std::invalid_argument("sequence longer than block_size");
        Array<R> x = wte.forward(idx) + wpe.forward(arange(T));  // (B, T, C) + (T, C)
        for (Block<R>& blk : blocks) x = blk.forward(x);
        x_final = ln_f.forward(x);
        return unembed(x_final);
    }
    /// Scores for every token of the vocabulary: x W_head, or x wteᵀ if the weights are tied.
    Array<R> unembed(const Array<R>& x) { return lm_head ? lm_head->forward(x) : matmul(x, wte.weight.t()); }
    /// The mean loss per token. Remembers its gradient for backward().
    double loss(const ArrI& idx, const ArrI& targets) {
        Loss<R> l = cross_entropy(forward(idx), targets);
        dlogits = std::move(l.dlogits);
        return l.value;
    }
    /// Send `dlogits` back through the model and fill the gradient of every parameter.
    void backward() {
        const i64 C = config.d_model;
        Array<R> dx, d_tied;
        if (lm_head) {
            dx = lm_head->backward(dlogits);
        } else {
            dx = matmul(dlogits, wte.weight);
            d_tied = matmul(dlogits.reshape({-1, config.vocab_size}).t(), x_final.reshape({-1, C}));
        }
        dx = ln_f.backward(dx);
        for (auto blk = blocks.rbegin(); blk != blocks.rend(); ++blk) dx = blk->backward(dx);
        wte.backward(dx);          // x = token + position: both receive the same gradient
        wpe.backward(sum(dx, 0));  // the positions are shared by every sequence of the batch
        if (!lm_head) wte.dweight += d_tied;  // used twice -> the gradients add up
    }

    // -- generation (the simple version: recompute everything for each new token; generate.hpp has
    //    the fast one with a KV cache)
    std::vector<i64> generate(std::vector<i64> ids, i64 n, double temperature, i64 top_k, Generator& rng) {
        for (i64 step = 0; step < n; ++step) {
            const i64 T = std::min<i64>(static_cast<i64>(ids.size()), config.block_size);  // crop
            const ArrI ctx({1, T}, std::vector<i64>(ids.end() - T, ids.end()));
            ids.push_back(sample_next(forward(ctx).row(0).row(T - 1), temperature, top_k, rng));
        }
        return ids;
    }

    Config config;
    Embedding<R> wte;  ///< token embedding (V, C)
    Embedding<R> wpe;  ///< position embedding (block_size, C)
    std::vector<Block<R>> blocks;
    LayerNorm<R> ln_f;
    Slot<R> lm_head;   ///< empty if the weights are tied: then wte is used a second time
    Array<R> x_final, dlogits;

  private:
    // GPT-2 init: std 0.02, and the projections that write into the residual stream are scaled by
    // 1/√(2 n_layer), so that the stream doesn't grow with depth.
    GPT(const Config& c, Generator rng) : config(c), wte(c.vocab_size, c.d_model, rng), wpe(c.block_size, c.d_model, rng), ln_f(c.d_model) {
        for (i64 i = 0; i < c.n_layer; ++i) blocks.emplace_back(c.d_model, c.n_head, rng, 0.02 / std::sqrt(2.0 * static_cast<double>(c.n_layer)));
        if (!c.tie_weights) lm_head = Linear<R>(c.d_model, c.vocab_size, rng, 0.02, false);
    }
};

/// Exact parameter count of this architecture (README section 6).
inline i64 param_count_formula(const Config& c) {
    const i64 V = c.vocab_size, T = c.block_size, d = c.d_model, L = c.n_layer;
    const i64 per_layer = 12 * d * d + 13 * d;  // attn 4d²+4d, MLP 8d²+5d, two LNs 4d
    return L * per_layer + (V + T) * d + 2 * d + (c.tie_weights ? 0 : V * d);
}

// ---------------------------------------------------------------- optimizer and schedule

/// Adam with decoupled weight decay (Loshchilov & Hutter). Only matrices decay, not biases or
/// LayerNorm gains, as in GPT-2 and nanoGPT. The model must stay where it is in memory.
template <class R> class AdamW {
  public:
    explicit AdamW(Params<R> params, double weight_decay = 0.1, double b1 = 0.9, double b2 = 0.95, double eps = 1e-8)
        : params_(std::move(params)), wd_(weight_decay), b1_(b1), b2_(b2), eps_(eps) {
        for (const Param<R>& p : params_) m_.push_back(zeros_like(*p.value)), v_.push_back(zeros_like(*p.value));
    }
    void step(double lr) {
        ++t_;
        const R b1 = static_cast<R>(b1_), b2 = static_cast<R>(b2_), a1 = static_cast<R>(1 - b1_), a2 = static_cast<R>(1 - b2_);
        const R c1 = static_cast<R>(1 - std::pow(b1_, t_)), c2 = static_cast<R>(1 - std::pow(b2_, t_));  // bias correction
        const R rate = static_cast<R>(lr), eps = static_cast<R>(eps_), decay = static_cast<R>(lr * wd_);
        for (std::size_t k = 0; k < params_.size(); ++k) {
            const bool matrix = params_[k].value->ndim() >= 2;
            R *w = params_[k].value->data(), *m = m_[k].data(), *v = v_[k].data();
            const R* g = params_[k].grad->data();
            for (i64 i = 0, n = m_[k].size(); i < n; ++i) {
                m[i] = b1 * m[i] + a1 * g[i];
                v[i] = b2 * v[i] + a2 * g[i] * g[i];
                if (matrix) w[i] -= decay * w[i];  // decoupled: not mixed into the Adam averages
                w[i] -= rate * (m[i] / c1) / (std::sqrt(v[i] / c2) + eps);
            }
        }
    }

  private:
    Params<R> params_;
    std::vector<Array<R>> m_, v_;
    double wd_, b1_, b2_, eps_;
    int t_ = 0;
};

/// Linear warmup, then cosine decay to min_ratio · max_lr.
inline double lr_at(i64 step, double max_lr, i64 warmup, i64 total, double min_ratio = 0.1) {
    if (step < warmup) return max_lr * static_cast<double>(step + 1) / static_cast<double>(warmup);
    const double progress = std::min(1.0, static_cast<double>(step - warmup) / static_cast<double>(std::max<i64>(1, total - warmup)));
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + std::cos(std::numbers::pi * progress)));
}

/// Scale all gradients together so that their global L2 norm is at most max_norm. Returns the norm
/// before clipping.
template <class R> double clip_grad_norm(const Params<R>& params, double max_norm) {
    double total = 0;
    for (const Param<R>& p : params) total += sum(*p.grad * *p.grad);
    const double norm = std::sqrt(total);
    if (norm > max_norm)
        for (const Param<R>& p : params) *p.grad *= static_cast<R>(max_norm / (norm + 1e-6));
    return norm;
}

// ---------------------------------------------------------------- data, training, evaluation

inline std::string default_text() { return repo_path("rnn/input.txt"); }
struct Corpus {
    std::string text;
    Vocab vocab;            ///< its characters
    std::vector<i64> data;  ///< the text as character ids
};
inline Corpus load_text(const std::string& path = default_text()) {
    const std::string text = read_file(path);
    const Vocab vocab(text);
    return {text, vocab, vocab.encode(text)};
}

struct Batch {
    ArrI x, y;  ///< (B, T): the inputs, and for each position the token that follows
};
/// The windows of length T that start at the given places. Target = the input shifted left by one.
inline Batch windows(const std::vector<i64>& data, const std::vector<i64>& starts, i64 T) {
    const i64 B = static_cast<i64>(starts.size());
    Batch b{ArrI({B, T}), ArrI({B, T})};
    for (i64 i = 0; i < B; ++i)
        for (i64 t = 0; t < T; ++t) b.x(i, t) = data[starts[i] + t], b.y(i, t) = data[starts[i] + t + 1];
    return b;
}
inline Batch get_batch(const std::vector<i64>& data, i64 batch_size, i64 T, Generator& rng) {
    std::vector<i64> starts(static_cast<std::size_t>(batch_size));
    for (i64& s : starts) s = rng.integers(0, static_cast<i64>(data.size()) - T - 1);
    return windows(data, starts, T);
}
/// The whole text in windows that don't overlap.
inline Batch all_windows(const std::vector<i64>& data, i64 T) {
    std::vector<i64> starts;
    for (i64 s = 0; s < static_cast<i64>(data.size()) - T - 1; s += T) starts.push_back(s);
    return windows(data, starts, T);
}
/// Mean loss per character over the whole text.
template <class R> double evaluate(GPT<R>& model, const std::vector<i64>& data, i64 T = 0) {
    const Batch b = all_windows(data, T ? T : model.config.block_size);
    return cross_entropy(model.forward(b.x), b.y).value;
}

struct History {
    std::vector<double> loss, lr, grad_norm, time;  ///< one entry per step
};
struct TrainOptions {
    i64 batch_size = 16, steps = 2000;
    double lr = 3e-3;
    i64 warmup = 100;
    double weight_decay = 0.1, clip = 1.0;
    u64 seed = 0;
    i64 print_every = 200;
    bool verbose = true;
};
/// Train a new GPT. `vocab` (optional) is only used to print samples along the way.
template <class R = float>
std::pair<GPT<R>, History> train(const std::vector<i64>& data, const Config& config, const TrainOptions& o = {}, const Vocab* vocab = nullptr) {
    Generator rng(o.seed);
    GPT<R> model(config, o.seed);
    const Params<R> params = model.params();
    AdamW<R> opt(params, o.weight_decay);
    History h;
    const double t0 = now();
    for (i64 step = 0; step < o.steps; ++step) {
        const Batch b = get_batch(data, o.batch_size, config.block_size, rng);
        const double loss = model.loss(b.x, b.y);
        model.backward();
        const double norm = clip_grad_norm(params, o.clip), lr = lr_at(step, o.lr, o.warmup, o.steps);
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
    return Json::object({{"vocab_size", c.vocab_size}, {"n_layer", c.n_layer}, {"n_head", c.n_head}, {"d_model", c.d_model},
                         {"block_size", c.block_size}, {"tie_weights", c.tie_weights}});
}
inline Config config_from(const Json& j) {
    return {j["vocab_size"].integer(), j["n_layer"].integer(), j["n_head"].integer(), j["d_model"].integer(), j["block_size"].integer(), j["tie_weights"].boolean()};
}

/// Weights + vocabulary + config (+ the training curve, for make_figures.cpp).
template <class R> void save_model(const std::string& path, GPT<R>& model, const Vocab& vocab, const History* h = nullptr) {
    Archive a;
    a.put_text("chars", Json(vocab.chars).dump());
    a.put_text("config", to_json(model.config).dump());
    for (const Param<R>& p : model.params()) a.put(p.name, *p.value);
    if (h) a.put("history.loss", h->loss), a.put("history.lr", h->lr), a.put("history.grad_norm", h->grad_norm), a.put("history.time", h->time);
    a.save(path);
}
template <class R> struct Saved {
    GPT<R> model;
    Vocab vocab;
    std::optional<History> history;
};
template <class R = float> Saved<R> load_model(const std::string& path) {
    const Archive a = Archive::load(path);
    Saved<R> s{GPT<R>(config_from(Json::parse(a.text("config")))), {}, {}};
    for (const Param<R>& p : s.model.params()) *p.value = a.get<R>(p.name);
    std::vector<std::string> chars;
    for (const Json& c : Json::parse(a.text("chars")).items()) chars.push_back(c.str());
    s.vocab = Vocab(chars);
    if (a.contains("history.loss"))
        s.history = History{a.get<double>("history.loss").vec(), a.get<double>("history.lr").vec(), a.get<double>("history.grad_norm").vec(), a.get<double>("history.time").vec()};
    return s;
}
/// The same weights in double precision: rounding noise can't hide anything when you look closely.
inline GPT<double> to_double(GPT<float>& model) {
    GPT<double> out(model.config);
    const Params<float> from = model.params();
    const Params<double> to = out.params();
    for (std::size_t i = 0; i < from.size(); ++i) *to[i].value = from[i].value->as<double>();
    return out;
}

}  // namespace transformer
