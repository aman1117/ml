#pragma once
/// @file
/// LoRA, the masked SFT loss and the DPO loss on the autograd engine (../autograd/): the maths of
/// lora.hpp without a backward pass by hand.
///
/// A LoRA layer computes y = x W0 + b + (α/r)·(x A) B, which is the same as
///
///     y = x W + b    with    W = W0 + (α/r) · A B        W0 and b frozen, A and B trained
///
/// So for the engine an adapter is only a new formula for the weight of a layer. `LoRA` puts this sum
/// in the place of the tensor W that a Linear layer reads and leaves the code of the model alone: it
/// works for the GPT of ../transformer/, for the LLaMA of ../llama/ and for every other model that is
/// made of Linear layers.
///
/// The chain rule through A B gives dA = s · dW Bᵀ and dB = s · Aᵀ dW with dW = xᵀ dy: the same
/// numbers as the hand-written dA = s · xᵀ (dy Bᵀ) and dB = s · (x A)ᵀ dy, only multiplied in another
/// order. The price of the short form: dW is as large as W0. lora.hpp never computes it.

#include <memory>
#include <string>
#include <vector>

#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "finetuning/lora.hpp"
#include "transformer/transformer_autograd.hpp"

namespace finetuning_autograd {

using namespace lab;
using finetuning::ALL_TARGETS;
using finetuning::Slice;

/// The adapters of one model. The model is frozen: only the A and B in here train. The model must outlive
/// this object; merge() or detach() before you drop the adapters.
template <class R> class LoRA {
  public:
    struct Adapter {
        Slice columns;   ///< the output columns of the layer that this pair changes
        Tensor<R> A, B;  ///< (n_in, r) and (r, number of columns)
    };
    struct Layer {
        std::string name;
        Linear<R>* linear;
        Tensor<R> W0;  ///< the frozen weight; it stays a parameter of the model
        std::vector<Adapter> adapters;
    };

    LoRA(const Module<R>& model, i64 r, double alpha, u64 seed = 0) : r(r), alpha(alpha), scale(static_cast<R>(alpha / static_cast<double>(r))), rng_(seed) {
        for (Tensor<R>& p : model.parameters()) p.set_needs_grad(false);
    }
    LoRA(const LoRA&) = delete;
    LoRA& operator=(const LoRA&) = delete;

    /// Adapt one Linear layer of the model: all its output columns, or some slices of them.
    void add(const std::string& name, Linear<R>& linear, std::vector<Slice> slices = {}) {
        const i64 n_in = linear.W.dim(0);
        if (slices.empty()) slices = {{"", 0, linear.W.dim(1)}};
        Layer layer{name, &linear, linear.W, {}};
        for (const Slice& s : slices) {
            // A ~ N(0, 1/n_in), so that B gets a gradient at step 0; B = 0, so that ΔW = 0 at the start.
            const ArrF A = init_normal<float>({n_in, r}, 1, rng_) / static_cast<float>(std::sqrt(static_cast<double>(n_in)));
            layer.adapters.push_back({s, parameter(A.template as<R>()), parameter(Array<R>({r, s.end - s.begin}))});
        }
        layers.push_back(std::move(layer));
    }

    /// Let every adapted layer read W0 + ΔW. The sum belongs to the graph of ONE forward pass, and A and B
    /// change with every step, so call this before every forward pass.
    void attach() {
        for (Layer& l : layers) l.linear->W = l.W0 + scaled_product(l);
    }
    /// Let every layer read W0 again: the pretrained model.
    void detach() {
        for (Layer& l : layers) l.linear->W = l.W0;
    }
    /// W0 <- W0 + ΔW, and forget the adapters: an ordinary model with zero extra cost.
    void merge() {
        const NoGrad no_grad;
        for (Layer& l : layers) l.W0.node()->value += scaled_product(l).value();
        detach();
        layers.clear();
    }

    /// (name, tensor) of every A and B, e.g. "h.0.attn.c_attn.A_q": what an adapter file contains.
    std::vector<std::pair<std::string, Tensor<R>>> named_parameters() const {
        std::vector<std::pair<std::string, Tensor<R>>> out;
        for (const Layer& l : layers)
            for (const Adapter& a : l.adapters) {
                out.push_back({l.name + ".A" + a.columns.suffix, a.A});
                out.push_back({l.name + ".B" + a.columns.suffix, a.B});
            }
        return out;
    }

    i64 r;
    double alpha;
    R scale;
    std::vector<Layer> layers;

  private:
    /// ΔW = (α/r) · A B, block of columns by block of columns; columns without an adapter are 0.
    Tensor<R> scaled_product(const Layer& l) const {
        const i64 n_in = l.W0.dim(0), n_out = l.W0.dim(1);
        std::vector<Tensor<R>> blocks;
        i64 at = 0;
        const auto skip_to = [&](i64 column) {
            if (column > at) blocks.push_back(Tensor<R>(Array<R>({n_in, column - at})));
        };
        for (const Adapter& a : l.adapters) {
            skip_to(a.columns.begin);
            blocks.push_back(matmul(a.A, a.B));
            at = a.columns.end;
        }
        skip_to(n_out);
        return (blocks.size() == 1 ? blocks[0] : concat(blocks, 1)) * scale;
    }
    TorchRng rng_;
};

/// A model that is being fine-tuned: as a whole, or only through the adapters of `lora`. It is called
/// like the model itself.
template <class Model, class R = float> struct FineTuned {
    std::unique_ptr<Model> model;
    std::unique_ptr<LoRA<R>> lora = nullptr;  ///< empty = every weight trains

    Tensor<R> operator()(const ArrI& idx) const {
        if (lora) lora->attach();
        return (*model)(idx);
    }
    std::vector<Tensor<R>> trainable() const {
        if (!lora) return model->trainable();
        std::vector<Tensor<R>> out;
        for (const auto& [name, p] : lora->named_parameters()) out.push_back(p);
        return out;
    }
    i64 n_trainable() const {
        i64 n = 0;
        for (const Tensor<R>& p : trainable()) n += p.size();
        return n;
    }
    void merge() {
        if (lora) lora->merge();
        lora.reset();
    }
};

/// The same choice of layers as finetuning::apply_lora, for the GPT of transformer_autograd.hpp.
template <class R>
void apply_lora(FineTuned<transformer_autograd::GPT<R>, R>& m, i64 r, double alpha, const std::vector<std::string>& targets = ALL_TARGETS, u64 seed = 0) {
    m.lora = std::make_unique<LoRA<R>>(*m.model, r, alpha, seed);
    const i64 C = m.model->config.d_model;
    const auto wanted = [&](const std::string& t) { return std::find(targets.begin(), targets.end(), t) != targets.end(); };
    for (std::size_t i = 0; i < m.model->blocks.size(); ++i) {
        auto& blk = m.model->blocks[i];
        const std::string name = f("h.{}.", i);
        std::vector<Slice> qkv;
        for (i64 k = 0; k < 3; ++k)
            if (wanted(ALL_TARGETS[k])) qkv.push_back({"_" + ALL_TARGETS[k], k * C, (k + 1) * C});
        if (!qkv.empty()) m.lora->add(name + "attn.c_attn", blk.attn.c_attn, qkv);
        if (wanted("o")) m.lora->add(name + "attn.c_proj", blk.attn.c_proj);
        if (wanted("fc")) m.lora->add(name + "mlp.c_fc", blk.mlp.c_fc);
        if (wanted("proj")) m.lora->add(name + "mlp.c_proj", blk.mlp.c_proj);
    }
}

// ---------------------------------------------------------------- losses

/// log p_t[y_t] for every position: (B, T).
template <class R> Tensor<R> token_logprobs(const Tensor<R>& logits, const ArrI& y) { return gather_last(log_softmax(logits), y); }

/// Mean cross-entropy over the positions with mask 1.
template <class R> Tensor<R> masked_ce(const Tensor<R>& logits, const ArrI& y, const ArrD& mask) {
    return sum(token_logprobs(logits, y) * mask.template as<R>()) / static_cast<R>(-std::max(sum(mask), 1.0));
}
/// log π(y|x) = Σ_t mask_t log p_t[y_t] of every sequence: (B).
template <class R> Tensor<R> sequence_logprob(const Tensor<R>& logits, const ArrI& y, const ArrD& mask) {
    return sum(token_logprobs(logits, y) * mask.template as<R>(), 1);
}

template <class R> struct DpoLoss {
    Tensor<R> loss;  ///< mean of -log σ(z)
    Tensor<R> z;     ///< the margin of every pair
};
template <class R> DpoLoss<R> dpo_loss(const Tensor<R>& pi_w, const Tensor<R>& pi_l, const Array<R>& ref_w, const Array<R>& ref_l, double beta) {
    const Tensor<R> z = ((pi_w - ref_w) - (pi_l - ref_l)) * static_cast<R>(beta);
    return {-mean(log_sigmoid(z)), z};
}

}  // namespace finetuning_autograd
