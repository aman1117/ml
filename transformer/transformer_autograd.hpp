#pragma once
/// @file
/// The same mini-GPT written with the autograd engine (../autograd/): no backward pass by hand.
/// This is how it looks in a real codebase (compare nanoGPT, which uses PyTorch).

#include <deque>

#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "transformer/transformer.hpp"

namespace transformer_autograd {

using namespace lab;
using transformer::Batch;
using transformer::Config;

template <class R> class CausalSelfAttention : public Module<R> {
  public:
    CausalSelfAttention(i64 d_model, i64 n_head, double dropout) : c_attn(d_model, 3 * d_model), c_proj(d_model, d_model), n_head_(n_head), dropout_(dropout), resid_drop_(dropout) {
        this->add_child("c_attn", &c_attn), this->add_child("c_proj", &c_proj), this->add_child("resid_drop", &resid_drop_);
    }
    Tensor<R> operator()(const Tensor<R>& x) const {
        const i64 B = x.dim(0), T = x.dim(1), C = x.dim(2), hs = C / n_head_;
        // One matmul for W_q, W_k and W_v, then (B, T, C) -> (B, nh, T, hs) for each: every head
        // attends on its own.
        const Tensor<R> qkv = c_attn(x);
        const auto part = [&](i64 i) { return qkv.slice(i * C, (i + 1) * C, 2).reshape({B, T, n_head_, hs}).swapaxes(1, 2); };
        // softmax(q kᵀ/√hs + causal mask) v in one operation
        const Tensor<R> y = attention(part(0), part(1), part(2), {.causal = true, .dropout = this->training ? dropout_ : 0.0, .rng = &torch_rng()});
        return resid_drop_(c_proj(y.swapaxes(1, 2).reshape({B, T, C})));  // the heads side by side
    }
    Linear<R> c_attn, c_proj;

  private:
    i64 n_head_;
    double dropout_;
    Dropout<R> resid_drop_;
};

template <class R> class MLP : public Module<R> {
  public:
    MLP(i64 d_model, double dropout) : c_fc(d_model, 4 * d_model), c_proj(4 * d_model, d_model), drop_(dropout) {
        this->add_child("c_fc", &c_fc), this->add_child("c_proj", &c_proj), this->add_child("drop", &drop_);
    }
    Tensor<R> operator()(const Tensor<R>& x) const { return drop_(c_proj(gelu(c_fc(x)))); }
    Linear<R> c_fc, c_proj;

  private:
    Dropout<R> drop_;
};

template <class R> class Block : public Module<R> {
  public:
    Block(i64 d_model, i64 n_head, double dropout) : ln_1(d_model), attn(d_model, n_head, dropout), ln_2(d_model), mlp(d_model, dropout) {
        this->add_child("ln_1", &ln_1), this->add_child("attn", &attn), this->add_child("ln_2", &ln_2), this->add_child("mlp", &mlp);
    }
    Tensor<R> operator()(Tensor<R> x) const {
        x = x + attn(ln_1(x));  // pre-LayerNorm residual blocks
        return x + mlp(ln_2(x));
    }
    LayerNorm<R> ln_1;
    CausalSelfAttention<R> attn;
    LayerNorm<R> ln_2;
    MLP<R> mlp;
};

/// Parameter names match those of the hand-written model, except wte.W and wpe.W.
template <class R> class GPT : public Module<R> {
  public:
    explicit GPT(const Config& c, double dropout = 0.0) : config(c), wte(c.vocab_size, c.d_model), wpe(c.block_size, c.d_model), drop(dropout) {
        for (i64 i = 0; i < c.n_layer; ++i) blocks.emplace_back(c.d_model, c.n_head, dropout);
        ln_f = std::make_unique<LayerNorm<R>>(c.d_model);
        lm_head = std::make_unique<Linear<R>>(c.d_model, c.vocab_size, false);
        this->add_child("wte", &wte), this->add_child("wpe", &wpe), this->add_child("drop", &drop);
        for (std::size_t i = 0; i < blocks.size(); ++i) this->add_child(f("h.{}", i), &blocks[i]);
        this->add_child("ln_f", ln_f.get());
        if (!c.tie_weights) this->add_child("lm_head", lm_head.get());
        init();
    }
    /// idx (B, T) -> logits (B, T, V)
    Tensor<R> operator()(const ArrI& idx) const {
        Tensor<R> x = drop(wte(idx) + wpe(arange(idx.dim(1))));
        for (const Block<R>& blk : blocks) x = blk(x);
        x = (*ln_f)(x);
        return config.tie_weights ? matmul(x, wte.W.t()) : (*lm_head)(x);  // tied: one matrix, used twice
    }
    Tensor<R> loss(const ArrI& idx, const ArrI& targets) const { return cross_entropy((*this)(idx), targets); }

    /// Continue one sequence by n tokens (the simple way, without a KV cache).
    std::vector<i64> generate(std::vector<i64> ids, i64 n, double temperature = 1.0, i64 top_k = 0) const {
        const NoGrad no_grad;
        for (i64 step = 0; step < n; ++step) {
            const i64 T = std::min<i64>(static_cast<i64>(ids.size()), config.block_size);
            Array<R> z = (*this)(ArrI({1, T}, std::vector<i64>(ids.end() - T, ids.end()))).value().row(0).row(T - 1) / static_cast<R>(temperature);
            if (top_k > 0) {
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
    Embedding<R> wte, wpe;
    Dropout<R> drop;
    std::deque<Block<R>> blocks;  // a deque never moves its elements
    std::unique_ptr<LayerNorm<R>> ln_f;
    std::unique_ptr<Linear<R>> lm_head;

  private:
    /// GPT-2 init, the same as in the hand-written model.
    void init() {
        for (auto& [name, p] : this->named_parameters()) {
            Array<R>& w = p.node()->value;
            if (p.ndim() < 2) {
                if (name.ends_with(".b")) w.fill(R{0});
                continue;
            }
            const double sd = name.ends_with("c_proj.W") ? 0.02 / std::sqrt(2.0 * static_cast<double>(config.n_layer)) : 0.02;
            const bool embedding = name.starts_with("wte") || name.starts_with("wpe");
            w = embedding ? init_normal<R>(w.shape(), sd) : init_normal<R>({w.dim(1), w.dim(0)}, sd).t();
        }
    }
};

/// Give the autograd model the weights of a hand-written one.
template <class R> void copy_weights(transformer::GPT<R>& from, GPT<R>& to) {
    const auto a = from.params();
    auto b = to.named_parameters();
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].value->shape() != b.at(i).second.shape()) shape_error(a[i].name + " -> " + b[i].first, a[i].value->shape(), b[i].second.shape());
        b[i].second.node()->value = *a[i].value;
    }
}

// ---------------------------------------------------------------- training helpers

/// Random windows, drawn from a generator of their own so that different models see the same data.
inline Batch random_batch(const std::vector<i64>& data, i64 B, i64 T, TorchRng& g) {
    return transformer::windows(data, g.randint(0, static_cast<i64>(data.size()) - T - 1, static_cast<std::size_t>(B)), T);
}
/// Mean loss per token over all windows of the data that don't overlap, without dropout.
template <class Model> double eval_loss(Model& model, const std::vector<i64>& data, i64 T) {
    const NoGrad no_grad;
    model.eval();
    const Batch b = transformer::all_windows(data, T);
    const double loss = model.loss(b.x, b.y).item();
    model.train();
    return loss;
}
/// AdamW with weight decay on matrices only (not on biases or LayerNorm gains).
template <class R> AdamW<R> make_optimizer(const Module<R>& model, double lr, double weight_decay) {
    ParamGroup<R> decay{{}, weight_decay}, no_decay{{}, 0.0};
    for (const Tensor<R>& p : model.parameters()) (p.ndim() >= 2 ? decay : no_decay).params.push_back(p);
    return AdamW<R>({decay, no_decay}, lr, 0.9, 0.95);
}

}  // namespace transformer_autograd
