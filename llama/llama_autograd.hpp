#pragma once
/// @file
/// The same mini-LLaMA on the autograd engine (../autograd/): no backward pass by hand. It is written the
/// way real code does it: RoPE as a complex multiplication (as in Meta's reference code), grouped-query
/// attention that hands each K/V head to its whole group of query heads, SwiGLU, no biases.
///
/// One configurable class. By default it is a LLaMA of any size: fill in the numbers of a published
/// configuration and load its weights. With the switches of Config it turns back into GPT-2, one part at
/// a time, which is how llama_autograd.cpp measures what each part is worth.

#include <complex>
#include <deque>

#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "llama/llama.hpp"

namespace llama_autograd {

using namespace lab;

/// The numbers of the hand-written model, plus switches that put back what GPT-2 had (README section 1).
/// GPT-2 = the first three off, bias on, n_kv_head = n_head. block_size is the longest input (with RoPE
/// a larger one costs nothing but a table of angles).
struct Config : llama::Config {
    bool rms_norm = true;  ///< false: LayerNorm
    bool rope = true;      ///< false: a learned position table, added to the input
    bool swiglu = true;    ///< false: GELU between two matrices, hidden size 4·d
    bool bias = false;     ///< a bias in every matrix product except the last
};

// ---------------------------------------------------------------- RoPE with complex numbers

/// e^{j·m·θ_i} for the positions m < T: (T, hs/2) complex numbers. Multiplying by one of them turns a
/// pair by the angle m·θ_i. (Meta calls the table freqs_cis, from cis φ = cos φ + j·sin φ.)
template <class R> using FreqsCis = std::shared_ptr<const Array<std::complex<R>>>;
template <class R> FreqsCis<R> precompute_freqs_cis(i64 hs, i64 T, double base = 10000.0) {
    const std::vector<double> theta = llama::rope_freqs(hs, base);
    Array<std::complex<R>> table({T, hs / 2});
    for (i64 m = 0; m < T; ++m)
        for (i64 i = 0; i < hs / 2; ++i) table(m, i) = std::complex<R>(std::polar(1.0, static_cast<double>(m) * theta[i]));
    return std::make_shared<const Array<std::complex<R>>>(std::move(table));
}

/// x: (B, n, T, hs). Read each pair (x[2i], x[2i+1]) as the complex number x[2i] + j·x[2i+1] and multiply
/// it by e^{j·m·θ_i}. Backward: multiply the gradient by the conjugate e^{-j·m·θ_i}, the same turn in
/// the other direction.
template <class R> Tensor<R> apply_rotary_emb(const Tensor<R>& x, const FreqsCis<R>& freqs_cis) {
    if (x.dim(-2) > freqs_cis->dim(0) || x.dim(-1) != 2 * freqs_cis->dim(1)) shape_error("apply_rotary_emb", x.shape(), freqs_cis->shape());
    const auto turn = [freqs_cis](const Array<R>& in, bool back) {
        const i64 T = in.dim(-2), pairs = in.dim(-1) / 2;
        Array<R> out(in.shape());
        for (i64 row = 0; row < in.size() / (2 * pairs); ++row) {
            const std::complex<R>* e = freqs_cis->data() + row % T * pairs;  // the row of this position
            const R* pair = in.data() + row * 2 * pairs;
            R* o = out.data() + row * 2 * pairs;
            for (i64 i = 0; i < pairs; ++i) {
                const std::complex<R> z = std::complex<R>(pair[2 * i], pair[2 * i + 1]) * (back ? std::conj(e[i]) : e[i]);
                o[2 * i] = z.real(), o[2 * i + 1] = z.imag();
            }
        }
        return out;
    };
    const auto n = x.node();
    return Tensor<R>(turn(x.value(), false), "rope", {x}, [n, turn](const Array<R>& g) { n->add_grad(turn(g, true)); });
}

// ---------------------------------------------------------------- layers

/// RMSNorm, or GPT-2's LayerNorm, which also subtracts the mean and adds a bias β.
template <class R> class Norm : public Module<R> {
  public:
    explicit Norm(const Config& c) : eps_(c.norm_eps) {
        weight = this->add_param("weight", Array<R>({c.d_model}, R{1}));
        if (!c.rms_norm) bias = this->add_param("bias", Array<R>({c.d_model}));
    }
    Tensor<R> operator()(const Tensor<R>& x) const { return bias.defined() ? layer_norm(x, weight, bias, eps_) : rms_norm(x, weight, eps_); }
    Tensor<R> weight, bias;

  private:
    double eps_;
};

template <class R> class Attention : public Module<R> {
  public:
    Attention(const Config& c, double dropout)
        : wq(c.d_model, c.d_model, c.bias), wk(c.d_model, c.d_model / c.n_head * c.n_kv_head, c.bias), wv(c.d_model, c.d_model / c.n_head * c.n_kv_head, c.bias),
          wo(c.d_model, c.d_model, c.bias), n_head_(c.n_head), n_kv_head_(c.n_kv_head), dropout_(dropout), resid_drop_(dropout) {
        if (c.d_model % c.n_head != 0 || c.n_head % c.n_kv_head != 0) throw std::invalid_argument("n_head must divide d_model, and n_kv_head must divide n_head");
        this->add_child("wq", &wq), this->add_child("wk", &wk), this->add_child("wv", &wv), this->add_child("wo", &wo), this->add_child("resid_drop", &resid_drop_);
        for (i64 h = 0; h < n_head_; ++h) kv_of_.push_back(h / (n_head_ / n_kv_head_));
    }
    /// freqs_cis is empty in a model with learned positions.
    Tensor<R> operator()(const Tensor<R>& x, const FreqsCis<R>& freqs_cis) const {
        const i64 B = x.dim(0), T = x.dim(1), C = x.dim(2);
        const auto heads = [&](const Tensor<R>& z, i64 n) { return z.reshape({B, T, n, C / n_head_}).swapaxes(1, 2); };  // (B, n, T, hs)
        Tensor<R> q = heads(wq(x), n_head_), k = heads(wk(x), n_kv_head_), v = heads(wv(x), n_kv_head_);
        if (freqs_cis) q = apply_rotary_emb(q, freqs_cis), k = apply_rotary_emb(k, freqs_cis);
        if (n_kv_head_ < n_head_) k = k.take(kv_of_, 1), v = v.take(kv_of_, 1);  // query head h reads K/V head h / g; backward adds up the group
        const Tensor<R> y = attention(q, k, v, {.causal = true, .dropout = this->training ? dropout_ : 0.0, .rng = &torch_rng()});
        return resid_drop_(wo(y.swapaxes(1, 2).reshape({B, T, C})));
    }
    Linear<R> wq, wk, wv, wo;

  private:
    i64 n_head_, n_kv_head_;
    double dropout_;
    Dropout<R> resid_drop_;
    std::vector<i64> kv_of_;  // the K/V head of every query head: 0 0 1 1 for 4 query and 2 K/V heads
};

/// SwiGLU: (silu(x w1) ⊙ x w3) w2, or GPT-2's GELU(x w1) w2.
template <class R> class FeedForward : public Module<R> {
  public:
    FeedForward(i64 d, i64 hidden, bool swiglu = true, bool bias = false, double dropout = 0.0) : w1(d, hidden, bias), w2(hidden, d, bias), drop_(dropout) {
        this->add_child("w1", &w1), this->add_child("w2", &w2), this->add_child("drop", &drop_);
        if (swiglu) this->add_child("w3", &w3.emplace(d, hidden, bias));
    }
    Tensor<R> operator()(const Tensor<R>& x) const { return drop_(w2(w3 ? silu(w1(x)) * (*w3)(x) : gelu(w1(x)))); }
    Linear<R> w1, w2;
    std::optional<Linear<R>> w3;  ///< the "value" matrix, only in SwiGLU

  private:
    Dropout<R> drop_;
};

template <class R> class Block : public Module<R> {
  public:
    Block(const Config& c, double dropout) : attention_norm(c), attention(c, dropout), ffn_norm(c), feed_forward(c.d_model, c.ffn_hidden, c.swiglu, c.bias, dropout) {
        this->add_child("attention_norm", &attention_norm), this->add_child("attention", &attention);
        this->add_child("ffn_norm", &ffn_norm), this->add_child("feed_forward", &feed_forward);
    }
    Tensor<R> operator()(Tensor<R> x, const FreqsCis<R>& freqs_cis) const {
        x = x + attention(attention_norm(x), freqs_cis);
        return x + feed_forward(ffn_norm(x));
    }
    Norm<R> attention_norm;
    Attention<R> attention;
    Norm<R> ffn_norm;
    FeedForward<R> feed_forward;
};

/// Parameters have the names and the order of the hand-written model ("layers.0.attention.wq.W"), except
/// that the token table is called tok_embeddings.W here.
template <class R> class LLaMA : public Module<R> {
  public:
    explicit LLaMA(const Config& c, double dropout = 0.0) : config(c), tok_embeddings(c.vocab_size, c.d_model), drop(dropout) {
        if (config.ffn_hidden == 0) config.ffn_hidden = c.swiglu ? llama::ffn_hidden_size(c.d_model) : 4 * c.d_model;
        this->add_child("tok_embeddings", &tok_embeddings), this->add_child("drop", &drop);
        if (c.rope) freqs_cis = precompute_freqs_cis<R>(c.d_model / c.n_head, c.block_size, c.rope_base);
        else this->add_child("wpe", &wpe.emplace(c.block_size, c.d_model));
        for (i64 i = 0; i < c.n_layer; ++i) this->add_child(f("layers.{}", i), &layers.emplace_back(config, dropout));
        this->add_child("norm", &norm.emplace(config));
        if (!c.tie_weights) this->add_child("output", &output.emplace(c.d_model, c.vocab_size, false));
        init();
    }
    /// idx (B, T) -> logits (B, T, V)
    Tensor<R> operator()(const ArrI& idx) const {
        if (idx.dim(1) > config.block_size) throw std::invalid_argument("sequence longer than block_size");
        Tensor<R> x = tok_embeddings(idx);
        if (wpe) x = x + (*wpe)(arange(idx.dim(1)));
        x = drop(x);
        for (const Block<R>& blk : layers) x = blk(x, freqs_cis);
        x = (*norm)(x);
        return output ? (*output)(x) : matmul(x, tok_embeddings.W.t());  // tied: one matrix, used twice
    }
    Tensor<R> loss(const ArrI& idx, const ArrI& targets) const { return cross_entropy((*this)(idx), targets); }

    /// Continue one sequence by n tokens (the simple way, without a KV cache).
    std::vector<i64> generate(std::vector<i64> ids, i64 n, double temperature = 1.0, i64 top_k = 0) const {
        const NoGrad no_grad;
        for (i64 step = 0; step < n; ++step) {
            const i64 T = std::min<i64>(static_cast<i64>(ids.size()), config.block_size);
            Array<R> z = (*this)(ArrI({1, T}, std::vector<i64>(ids.end() - T, ids.end()))).value().row(0).row(T - 1) / static_cast<R>(temperature);
            if (top_k > 0 && top_k < z.size()) {
                std::vector<R> sorted = z.vec();
                std::nth_element(sorted.begin(), sorted.end() - top_k, sorted.end());
                for (R& x : z)
                    if (x < *(sorted.end() - top_k)) x = -std::numeric_limits<R>::infinity();
            }
            ids.push_back(torch_rng().multinomial(std::span<const R>(softmax(z).vec())));
        }
        return ids;
    }

    Config config;
    Embedding<R> tok_embeddings;
    std::optional<Embedding<R>> wpe;  ///< the learned positions of GPT-2, empty with RoPE
    Dropout<R> drop;
    std::deque<Block<R>> layers;  // a deque never moves its elements
    std::optional<Norm<R>> norm;
    std::optional<Linear<R>> output;  ///< empty if the weights are tied
    FreqsCis<R> freqs_cis;

  private:
    /// The same init as in the hand-written models: std 0.02, and 0.02/√(2 n_layer) for the matrices that
    /// write into the residual stream (wo, w2).
    void init() {
        for (auto& [name, p] : this->named_parameters()) {
            Array<R>& w = p.node()->value;
            if (p.ndim() < 2) {
                if (name.ends_with(".b")) w.fill(R{0});
                continue;
            }
            const double sd = name.ends_with("wo.W") || name.ends_with("w2.W") ? 0.02 / std::sqrt(2.0 * static_cast<double>(config.n_layer)) : 0.02;
            const bool table = name.starts_with("tok_embeddings") || name.starts_with("wpe");
            w = table ? init_normal<R>(w.shape(), sd) : init_normal<R>({w.dim(1), w.dim(0)}, sd).t();
        }
    }
};

/// Give the autograd model the weights of a hand-written one of the same size.
template <class R> void copy_weights(llama::LLaMA<R>& from, LLaMA<R>& to) {
    const auto a = from.params();
    auto b = to.named_parameters();
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].value->shape() != b.at(i).second.shape()) shape_error(a[i].name + " -> " + b[i].first, a[i].value->shape(), b[i].second.shape());
        b[i].second.node()->value = *a[i].value;
    }
}

}  // namespace llama_autograd
