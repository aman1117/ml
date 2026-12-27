#pragma once
/// @file
/// LoRA, the masked SFT loss and the DPO loss from scratch, with HAND-WRITTEN backward passes,
/// applied to the mini-GPT of ../transformer/.
///
/// LoRA (Hu et al. 2021). Keep the pretrained weight W0 FROZEN and learn a low-rank correction next
/// to it:
///
///     y = x W0 + b + (α / r) · (x A) B          x: (N, n_in)   W0: (n_in, n_out)
///                                               A: (n_in, r)   B: (r, n_out),  r << n_in
///     ΔW = (α / r) · A B                        rank(ΔW) <= r
///
///     init: A ~ N(0, 1/n_in) (random), B = 0  ->  ΔW = 0: the adapted model starts EXACTLY equal
///           to the base model, and still gets a gradient (dB != 0).
///     backward (dy = dL/dy, s = α / r, h = x A):
///           dB = s · hᵀ dy          dA = s · xᵀ (dy Bᵀ)          dx = dy W0ᵀ + s · (dy Bᵀ) Aᵀ
///           no dW0 at all: nothing to store for the frozen weight, no optimizer state.
///     merge:  W0 <- W0 + s · A B  (zero extra inference cost);  unmerge: W0 <- W0 - s · A B
///
/// The GPT fuses W_q, W_k, W_v into one (C, 3C) matrix `c_attn`. LoRALinear therefore supports
/// column SLICES: one (A, B) pair per slice, e.g. q and v only (the original LoRA paper's choice)
/// adapt columns [0, C) and [2C, 3C) of c_attn.
///
/// Masked SFT loss (supervised fine-tuning on chats). Cross-entropy only where the target is an
/// assistant token (mask m_t = 1):
///     L = Σ_t m_t · (-log p_t[y_t]) / Σ_t m_t           dlogits_t = m_t (p_t - onehot(y_t)) / Σ m
///
/// DPO (Rafailov et al. 2023). For a prompt x with a chosen answer y_w and a rejected one y_l, with
/// log π(y|x) = Σ_{t in answer} log p_t[y_t] (sequence log-prob):
///     z = β · [(log π(y_w) - log π_ref(y_w)) - (log π(y_l) - log π_ref(y_l))]
///     L = -log σ(z)                 dL/dlog π(y_w) = -β σ(-z),   dL/dlog π(y_l) = +β σ(-z)
///     d log π(y) / dlogits_t = m_t (onehot(y_t) - p_t)
///
///     optional: + nll · (masked CE of the chosen answers), so the chosen answers stay likely while
///     the margin grows (README section 10)
///
/// gradient_check.cpp verifies every backward pass; lora.cpp runs the whole pipeline.

#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "common/dict.hpp"
#include "finetuning/domain_data.hpp"
#include "transformer/transformer.hpp"

namespace finetuning {

using transformer::AdamW;
using transformer::Block;
using transformer::clip_grad_norm;
using transformer::Config;
using transformer::GPT;
using transformer::Linear;
using transformer::Loss;
using transformer::lr_at;
using transformer::Param;
using transformer::Params;
using transformer::Slot;

// ---------------------------------------------------------------- LoRA

/// The output columns [begin, end) that one (A, B) pair adapts. The pair is named "A" + suffix and
/// "B" + suffix, for example "A_q" for the q part of a fused q/k/v matrix.
struct Slice {
    std::string suffix;
    i64 begin, end;
};

/// target += part, for the columns of `target` that start at `begin`.
template <class R> void add_columns(Array<R>& target, const Array<R>& part, i64 begin) {
    const i64 width = target.dim(-1), n = part.dim(-1);
    for (i64 row = 0; row < part.size() / n; ++row)
        for (i64 j = 0; j < n; ++j) target[row * width + begin + j] += part[row * n + j];
}

/// A Linear layer whose W and b are frozen (they are the inherited W and b), with trainable A and B
/// next to them, one pair per slice of the output columns.
template <class R> class LoRALinear : public Linear<R> {
  public:
    struct Adapter {
        Slice columns;
        Array<R> A, B;    ///< (n_in, r) and (r, end - begin): the only trained numbers
        Array<R> dA, dB;  ///< their gradients
        Array<R> h;       ///< x A of the last forward pass
    };

    /// Wrap a pretrained layer. Default: one adapter over all output columns.
    LoRALinear(const Linear<R>& base, i64 r, double alpha, Generator& rng, std::vector<Slice> slices = {})
        : Linear<R>(base), r(r), alpha(alpha), scale(alpha / static_cast<double>(r)) {
        const i64 n_in = this->W.dim(0);
        if (slices.empty()) slices = {{"", 0, this->W.dim(1)}};
        for (const Slice& s : slices) {
            // A is random, so that dB is not zero at step 0; B = 0, so that the model starts unchanged.
            Array<R> A({n_in, r});
            for (R& x : A) x = static_cast<R>(rng.standard_normal() / std::sqrt(static_cast<double>(n_in)));
            adapters.push_back({s, std::move(A), Array<R>({r, s.end - s.begin}), {}, {}, {}});
        }
    }

    Array<R> forward(const Array<R>& in) override {
        Array<R> y = Linear<R>::forward(in);  // x W0 + b (W0 already contains s·A B if merged)
        if (merged || !enabled) return y;
        for (Adapter& a : adapters) {
            a.h = matmul(in, a.A);  // (..., r): everything the adapter adds has to pass through r numbers
            add_columns(y, matmul(a.h, a.B) * static_cast<R>(scale), a.columns.begin);
        }
        return y;
    }

    Array<R> backward(const Array<R>& dy) override {
        if (merged) throw std::logic_error("unmerge the adapter before training");
        Array<R> dx = matmul(dy, this->W.t());  // the frozen W0 only passes the gradient on to x: no dW0
        if (!enabled) return dx;
        const Array<R> x2 = this->x.reshape({-1, this->W.dim(0)});  // all tokens of all sequences as rows
        const R s = static_cast<R>(scale);
        for (Adapter& a : adapters) {
            const Array<R> dys = dy.slice(a.columns.begin, a.columns.end, -1).reshape({x2.dim(0), -1});
            a.dB = matmul(a.h.reshape({-1, r}).t(), dys) * s;  // (r, N) (N, out)
            const Array<R> dh = matmul(dys, a.B.t()) * s;      // (N, r)
            a.dA = matmul(x2.t(), dh);                         // (in, N) (N, r)
            dx += matmul(dh, a.A.t()).reshape(dx.shape());
        }
        return dx;
    }

    /// ΔW = s · A B: the whole (n_in, n_out) update that the adapters add to W0.
    Array<R> delta_W() const {
        Array<R> dW(this->W.shape());
        for (const Adapter& a : adapters) add_columns(dW, matmul(a.A, a.B) * static_cast<R>(scale), a.columns.begin);
        return dW;
    }
    void merge() {
        if (!merged) this->W += delta_W();
        merged = true;
    }
    void unmerge() {
        if (merged) this->W -= delta_W();
        merged = false;
    }

    /// Only A and B: the frozen W and b are not listed, so no optimizer ever sees them.
    Params<R> params() override {
        Params<R> p;
        for (Adapter& a : adapters) {
            p.push_back({"A" + a.columns.suffix, &a.A, &a.dA});
            p.push_back({"B" + a.columns.suffix, &a.B, &a.dB});
        }
        return p;
    }
    std::unique_ptr<Linear<R>> clone() const override { return std::make_unique<LoRALinear>(*this); }

    i64 r;
    double alpha, scale;
    std::vector<Adapter> adapters;
    bool merged = false, enabled = true;
};

/// A (n_in, r) + B (r, n_out), against the full n_in · n_out.
constexpr i64 lora_param_count(i64 n_in, i64 n_out, i64 r) { return r * (n_in + n_out); }

/// Attention q, k, v (slices of c_attn) and o (its output matrix), MLP in (fc) and out (proj).
inline const std::vector<std::string> ALL_TARGETS = {"q", "k", "v", "o", "fc", "proj"};
/// The value of --targets: "q,v" -> {"q", "v"}. Ends the program on a name that is not in `known`.
inline std::vector<std::string> parse_targets(const std::string& text, const std::vector<std::string>& known = ALL_TARGETS) {
    const std::vector<std::string> targets = split(text, ",");
    for (const std::string& t : targets)
        if (std::find(known.begin(), known.end(), t) == known.end()) {
            eprint("--targets: {} is not one of {}", repr(t), join(known, ","));
            std::exit(2);
        }
    return targets;
}

/// Replace the chosen Linears of every block by LoRALinear layers (in place).
template <class R> void apply_lora(GPT<R>& model, i64 r, double alpha, const std::vector<std::string>& targets = ALL_TARGETS, u64 seed = 0) {
    Generator rng(seed);
    const i64 C = model.config.d_model;
    const auto wanted = [&](const std::string& t) { return std::find(targets.begin(), targets.end(), t) != targets.end(); };
    const auto wrap = [&](Slot<R>& slot, std::vector<Slice> slices = {}) {
        slot.put(std::make_unique<LoRALinear<R>>(*slot, r, alpha, rng, std::move(slices)));
    };
    for (Block<R>& blk : model.blocks) {
        std::vector<Slice> qkv;
        for (i64 i = 0; i < 3; ++i)
            if (wanted(ALL_TARGETS[i])) qkv.push_back({"_" + ALL_TARGETS[i], i * C, (i + 1) * C});
        if (!qkv.empty()) wrap(blk.attn.c_attn, qkv);
        if (wanted("o")) wrap(blk.attn.c_proj);
        if (wanted("fc")) wrap(blk.mlp.c_fc);
        if (wanted("proj")) wrap(blk.mlp.c_proj);
    }
}

/// (name, layer) of every adapted layer, e.g. "h.0.attn.c_proj".
template <class R> std::vector<std::pair<std::string, LoRALinear<R>*>> lora_layers(GPT<R>& model) {
    std::vector<std::pair<std::string, LoRALinear<R>*>> out;
    for (auto& [name, layer] : model.layers())
        if (auto* l = dynamic_cast<LoRALinear<R>*>(layer)) out.push_back({name, l});
    return out;
}
/// Only the adapters' A and B: the ONLY thing the optimizer sees.
template <class R> Params<R> lora_params(GPT<R>& model) {
    Params<R> out;
    for (auto& [name, layer] : lora_layers(model))
        for (Param<R>& p : layer->params()) out.push_back({name + "." + p.name, p.value, p.grad});
    return out;
}
template <class R> i64 n_params(const Params<R>& params) {
    i64 n = 0;
    for (const Param<R>& p : params) n += p.value->size();
    return n;
}
template <class R> void set_lora_enabled(GPT<R>& model, bool on) {
    for (auto& [name, layer] : lora_layers(model)) layer->enabled = on;
}
/// Fold every adapter into its W0 and put a plain Linear back.
template <class R> void merge_and_unload(GPT<R>& model) {
    for (Block<R>& blk : model.blocks)
        for (Slot<R>* slot : {&blk.attn.c_attn, &blk.attn.c_proj, &blk.mlp.c_fc, &blk.mlp.c_proj})
            if (auto* l = dynamic_cast<LoRALinear<R>*>(&**slot)) {
                l->merge();
                slot->put(std::make_unique<Linear<R>>(static_cast<const Linear<R>&>(*l)));
            }
}

// ---------------------------------------------------------------- losses

/// Mean cross-entropy over the positions with mask 1 only, and its gradient.
/// logits: (..., V), targets and mask: one per position.
template <class R> Loss<R> masked_cross_entropy(const Array<R>& logits, const ArrI& targets, const ArrD& mask) {
    const i64 V = logits.dim(-1), N = targets.size();
    const Array<R> m = mask.template as<R>();
    const R n = std::max(sum(m), R{1});
    Array<R> dz = softmax(logits), logp({N});
    for (i64 i = 0; i < N; ++i) {
        if (m[i] > 0) logp[i] = m[i] * std::log(dz[i * V + targets[i]]);  // skipping the others avoids 0 · log 0
        dz[i * V + targets[i]] -= R{1};  // p - onehot(target)
        const R weight = m[i] / n;       // masked positions get exactly zero gradient
        for (i64 v = 0; v < V; ++v) dz[i * V + v] *= weight;
    }
    return {static_cast<double>(-sum(logp) / n), std::move(dz)};
}

template <class R> struct SequenceLogprob {
    ArrD logp;       ///< log π(y|x) of every sequence, (B)
    Array<R> probs;  ///< the softmax of the logits, (B, T, V)
};
/// log π(y|x) = Σ_t mask_t log p_t[y_t] per sequence.
template <class R> SequenceLogprob<R> sequence_logprob(const Array<R>& logits, const ArrI& targets, const ArrD& mask) {
    const i64 B = logits.dim(0), T = logits.dim(1);
    SequenceLogprob<R> out{ArrD({B}), softmax(logits)};
    ArrD terms({T});
    for (i64 b = 0; b < B; ++b) {
        for (i64 t = 0; t < T; ++t) terms[t] = mask(b, t) > 0 ? static_cast<double>(std::log(out.probs(b, t, targets(b, t)))) * mask(b, t) : 0.0;
        out.logp[b] = sum(terms);
    }
    return out;
}
/// dL/dlogits from dL/dlog π (B): d log p_t[y_t] / d z_t = onehot(y_t) - p_t.
template <class R> Array<R> sequence_logprob_backward(const ArrD& dlogp, const Array<R>& probs, const ArrI& targets, const ArrD& mask) {
    const i64 V = probs.dim(2);
    Array<R> d = -probs;
    for (i64 i = 0; i < targets.size(); ++i) {
        d[i * V + targets[i]] += R{1};
        const double weight = mask[i] * dlogp[i / targets.dim(1)];
        for (i64 v = 0; v < V; ++v) d[i * V + v] = static_cast<R>(static_cast<double>(d[i * V + v]) * weight);
    }
    return d;
}

/// log σ(z), without computing σ(z) when it would round to 0.
inline double log_sigmoid(double z) { return -(std::max(-z, 0.0) + std::log1p(std::exp(-std::fabs(z)))); }

struct DpoLoss {
    double value;
    ArrD d_chosen, d_rejected;  ///< dL/dlog π(y_w) and dL/dlog π(y_l)
    double reward_chosen, reward_rejected, margin, accuracy;
};
/// Mean DPO loss over pairs and its gradient with respect to the policy's log-probs.
///
/// The implicit reward of an answer is β·(log π - log π_ref): how much MORE likely the policy makes
/// it than the reference does.
inline DpoLoss dpo_loss(const ArrD& pi_w, const ArrD& pi_l, const ArrD& ref_w, const ArrD& ref_l, double beta) {
    const ArrD r_w = (pi_w - ref_w) * beta, r_l = (pi_l - ref_l) * beta, z = r_w - r_l;
    const double n = static_cast<double>(z.size());
    const ArrD dz = z.map([&](double x) { return -std::exp(log_sigmoid(-x)) / n; });  // d(-log σ(z))/dz = -σ(-z)
    return {-mean(z.map(log_sigmoid)), dz * beta, dz * -beta, mean(r_w), mean(r_l), mean(z), mean(z > 0.0)};
}

// ---------------------------------------------------------------- data -> arrays, generation, evaluation

/// One rendered chat: its token ids and, per token, whether the loss counts it.
struct Encoded {
    std::vector<i64> ids;
    std::vector<int> mask;
};
inline Encoded encode_chat(const std::vector<Message>& messages, const Vocab& vocab) {
    MaskedText m = render_with_mask(messages);
    return {vocab.encode(m.text), std::move(m.mask)};
}
inline std::vector<Encoded> encode_chats(const std::vector<Chat>& rows, const Vocab& vocab) {
    std::vector<Encoded> out;
    for (const Chat& c : rows) out.push_back(encode_chat(c.messages, vocab));
    return out;
}
struct EncodedPair {
    Encoded chosen, rejected;
};
inline std::vector<EncodedPair> encode_pairs(const std::vector<Preference>& prefs, const Vocab& vocab) {
    const auto with = [&](const Preference& p, const std::string& answer) {
        std::vector<Message> messages = p.prompt;
        messages.push_back({"assistant", answer});
        return encode_chat(messages, vocab);
    };
    std::vector<EncodedPair> out;
    for (const Preference& p : prefs) out.push_back({with(p, p.chosen), with(p, p.rejected)});
    return out;
}

struct PaddedBatch {
    ArrI x, y;  ///< (B, T): the inputs, and for each position the token that follows
    ArrD mask;  ///< (B, T): 1 where the target counts
};
/// Right-pad to the longest: x = ids[:-1], y = ids[1:], mask on the targets. Pads have mask 0, so
/// they are never trained.
inline PaddedBatch pad_batch(const std::vector<const Encoded*>& seqs, i64 pad_id = 0) {
    i64 L = 0;
    for (const Encoded* s : seqs) L = std::max(L, static_cast<i64>(s->ids.size()));
    const i64 B = static_cast<i64>(seqs.size());
    PaddedBatch b{ArrI({B, L - 1}, pad_id), ArrI({B, L - 1}, pad_id), ArrD({B, L - 1})};
    for (i64 i = 0; i < B; ++i) {
        const Encoded& s = *seqs[i];
        for (i64 t = 0; t + 1 < static_cast<i64>(s.ids.size()); ++t) {
            b.x(i, t) = s.ids[t];
            b.y(i, t) = s.ids[t + 1];
            b.mask(i, t) = s.mask[t + 1];
        }
    }
    return b;
}
/// The pairs with these indices as one batch: all chosen answers first, then all rejected ones.
inline PaddedBatch pair_batch(const std::vector<EncodedPair>& pairs, const std::vector<i64>& ix) {
    std::vector<const Encoded*> seqs;
    for (const i64 i : ix) seqs.push_back(&pairs[i].chosen);
    for (const i64 i : ix) seqs.push_back(&pairs[i].rejected);
    return pad_batch(seqs);
}

/// Batched greedy decoding of many prompts of different lengths, until `end_id` or `max_new`
/// tokens. logits_fn(ids (N, T)) -> (N, T, V).
///
/// Right-padded buffer: because attention is causal, the garbage after a row's current length never
/// influences the logits we read at its last position.
template <class F> std::vector<std::vector<i64>> greedy_generate(F&& logits_fn, const std::vector<std::vector<i64>>& prompts, i64 end_id, i64 max_new = 40, i64 block_size = 128) {
    const i64 N = static_cast<i64>(prompts.size());
    std::vector<i64> length(prompts.size());
    i64 longest = 0;
    for (i64 i = 0; i < N; ++i) length[i] = static_cast<i64>(prompts[i].size()), longest = std::max(longest, length[i]);
    if (longest > block_size) throw std::invalid_argument("greedy_generate: a prompt is longer than block_size");
    const i64 width = std::min(block_size, longest + max_new);
    ArrI buffer({N, width}, end_id);
    for (i64 i = 0; i < N; ++i) std::copy(prompts[i].begin(), prompts[i].end(), buffer.data() + i * width);
    std::vector<std::vector<i64>> out(prompts.size());
    std::vector<bool> done(prompts.size());
    for (i64 step = 0; step < max_new; ++step) {
        std::vector<i64> active;
        i64 T = 0;
        for (i64 i = 0; i < N; ++i)
            if (!done[i] && length[i] < width) active.push_back(i), T = std::max(T, length[i]);
        if (active.empty()) break;
        const auto logits = logits_fn(buffer.take(active).slice(0, T, 1));
        const i64 V = logits.dim(-1);
        for (std::size_t k = 0; k < active.size(); ++k) {
            const i64 i = active[k];
            const auto* z = logits.data() + (static_cast<i64>(k) * T + length[i] - 1) * V;
            const i64 next = std::max_element(z, z + V) - z;
            out[i].push_back(next);
            buffer(i, length[i]++) = next;
            done[i] = next == end_id;
        }
    }
    return out;
}

struct Answer {
    std::string text;
    bool stopped;  ///< the model ended its answer with the end token
};
/// Generated ids -> the answers, without the end token.
inline std::vector<Answer> answers_from(const std::vector<std::vector<i64>>& generated, i64 end_id, const Vocab& vocab) {
    std::vector<Answer> out;
    for (const std::vector<i64>& ids : generated) {
        const auto end = std::find(ids.begin(), ids.end(), end_id);
        out.push_back({vocab.decode({ids.begin(), end}), end != ids.end()});
    }
    return out;
}

struct Score {
    i64 n = 0;
    double exact = 0, format = 0;  ///< fractions of n
};
using Scores = Dict<std::string, Score>;
/// Exact match and format adherence per split. Format = stopped with <|end|> and the answer has the
/// right SHAPE for the question (any valid value; for the refusal splits, the refusal).
inline Scores score(const std::vector<Chat>& rows, const std::vector<Answer>& answers) {
    Scores by;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const Chat& c = rows[i];
        const Answer& a = answers[i];
        Score& s = by[c.split];
        ++s.n;
        s.exact += a.stopped && a.text == c.answer();
        s.format += a.stopped && format_ok(c, a.text);
    }
    for (auto& [split, s] : by) s.exact /= static_cast<double>(s.n), s.format /= static_cast<double>(s.n);
    return by;
}

struct ChatEvaluation {
    Scores scores;
    std::vector<Answer> answers;  ///< one per row
};
/// Ask every question and compare the greedy answers with the right ones.
template <class F> ChatEvaluation evaluate_chat(F&& logits_fn, const std::vector<Chat>& rows, const Vocab& vocab, i64 block_size = 128) {
    std::vector<std::vector<i64>> prompts;
    for (const Chat& c : rows) prompts.push_back(vocab.encode(render({c.messages[0]}, true)));
    const i64 end_id = vocab.id(END);
    std::vector<Answer> answers = answers_from(greedy_generate(logits_fn, prompts, end_id, 40, block_size), end_id, vocab);
    return {score(rows, answers), std::move(answers)};
}

// ---------------------------------------------------------------- the pipeline: pretrain -> LoRA SFT -> merge -> LoRA DPO

inline const Config BASE_CONFIG{.vocab_size = 0, .n_layer = 2, .n_head = 4, .d_model = 64, .block_size = 128};
inline std::string base_path() { return repo_path("finetuning/base.bin"); }
inline std::string lora_path() { return repo_path("finetuning/lora.bin"); }

/// The pretrained base mini-GPT (V = story characters + 3 reserved chat tokens). Loaded from
/// finetuning/base.bin, or pretrained here on the story and saved.
inline GPT<float> get_base(const Vocab& vocab, const std::vector<i64>& story, bool verbose = true, i64 steps = 1500) {
    Config c = BASE_CONFIG;
    c.vocab_size = vocab.size();
    if (file_exists(base_path())) {
        auto saved = transformer::load_model<float>(base_path());
        if (saved.vocab == vocab && saved.model.config == c) return std::move(saved.model);
    }
    if (verbose) print("pretraining the base model on ../rnn/input.txt ({} steps)...", steps);
    GPT<float> model = transformer::train<float>(story, c, {.batch_size = 8, .steps = steps, .verbose = false}).first;
    transformer::save_model(base_path(), model, vocab);
    return model;
}

struct TrainOptions {
    i64 steps = 0;
    double lr = 0;
    i64 batch_size = 16;
    u64 seed = 0;
    i64 log_every = 0;           ///< 0 = never
    double beta = 0.5, nll = 0;  ///< DPO only; nll = weight of the masked CE of the chosen answers
    bool logs(i64 step) const { return log_every > 0 && (step % log_every == 0 || step == steps - 1); }
};
/// One update of the adapters: gradients of `model.dlogits` -> clip -> AdamW without weight decay.
template <class R> void lora_step(GPT<R>& model, const Params<R>& params, AdamW<R>& opt, i64 step, const TrainOptions& o) {
    model.backward();
    clip_grad_norm(params, 1.0);
    opt.step(lr_at(step, o.lr, o.steps / 10, o.steps));
}

/// SFT: only A and B train, on the assistant tokens only. Returns the loss of every step.
template <class R> std::vector<double> train_sft(GPT<R>& model, const std::vector<Encoded>& data, const TrainOptions& o) {
    const Params<R> params = lora_params(model);
    AdamW<R> opt(params, 0.0);
    Generator rng(o.seed);
    std::vector<double> losses;
    for (i64 step = 0; step < o.steps; ++step) {
        std::vector<const Encoded*> batch;
        for (i64 i = 0; i < o.batch_size; ++i) batch.push_back(&data[rng.integers(static_cast<i64>(data.size()))]);
        const PaddedBatch b = pad_batch(batch);
        Loss<R> loss = masked_cross_entropy(model.forward(b.x), b.y, b.mask);
        model.dlogits = std::move(loss.dlogits);
        lora_step(model, params, opt, step, o);
        losses.push_back(loss.value);
        if (o.logs(step)) print("  SFT step {:4d} | masked loss {:.3f}", step, loss.value);
    }
    return losses;
}

/// log π_ref(chosen) and log π_ref(rejected) of every pair, (n_pairs, 2). The reference never
/// changes, so this is computed ONCE.
template <class R> ArrD ref_logprobs(GPT<R>& model, const std::vector<EncodedPair>& pairs) {
    ArrD out({static_cast<i64>(pairs.size()), 2});
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const PaddedBatch b = pair_batch(pairs, {static_cast<i64>(i)});
        out.set_row(static_cast<i64>(i), sequence_logprob(model.forward(b.x), b.y, b.mask).logp);
    }
    return out;
}

/// DPO: move the policy's adapters so that chosen answers gain on rejected ones, measured against
/// the frozen reference log-probs `ref`. Returns the statistics of every step.
template <class R> std::vector<DpoLoss> train_dpo(GPT<R>& model, const std::vector<EncodedPair>& pairs, const ArrD& ref, const TrainOptions& o) {
    const Params<R> params = lora_params(model);
    AdamW<R> opt(params, 0.0);
    Generator rng(o.seed);
    std::vector<DpoLoss> history;
    const i64 n = o.batch_size;
    for (i64 step = 0; step < o.steps; ++step) {
        const std::vector<i64> ix = rng.integers(0, static_cast<i64>(pairs.size()), static_cast<std::size_t>(n));
        const PaddedBatch b = pair_batch(pairs, ix);
        const SequenceLogprob<R> lp = sequence_logprob(model.forward(b.x), b.y, b.mask);
        const ArrD refs = ref.take(ix);
        DpoLoss loss = dpo_loss(lp.logp.slice(0, n), lp.logp.slice(n, 2 * n), refs.col(0), refs.col(1), o.beta);
        model.dlogits = sequence_logprob_backward(concat<double>({loss.d_chosen, loss.d_rejected}), lp.probs, b.y, b.mask);
        if (o.nll != 0) {  // + nll · (masked CE of the chosen answers): keeps them likely
            const Array<R> log_probs = log(lp.probs.slice(0, n));  // the logits, up to a constant per position
            const Loss<R> ce = masked_cross_entropy(log_probs, b.y.slice(0, n), b.mask.slice(0, n));
            model.dlogits.set_slice(0, model.dlogits.slice(0, n) + ce.dlogits * static_cast<R>(o.nll));
        }
        lora_step(model, params, opt, step, o);
        if (o.logs(step)) print("  DPO step {:4d} | loss {:.3f} | margin {:+.2f} | pref. accuracy {:.2f}", step, loss.value, loss.margin, loss.accuracy);
        history.push_back(std::move(loss));
    }
    return history;
}

struct PipelineOptions {
    i64 rank = 8;
    double alpha = 16.0;
    std::vector<std::string> targets = ALL_TARGETS;
    i64 sft_steps = 600;
    double sft_lr = 3e-3;
    i64 dpo_steps = 150;
    double dpo_lr = 1e-3, beta = 0.5, nll = 1.0;
};
/// What the adapters in lora.bin were trained with (needed to put them back into a model).
struct AdapterConfig {
    i64 r;
    double alpha;
    std::vector<std::string> targets;
    double beta;
};
struct Pipeline {
    Vocab vocab;
    std::vector<i64> story;    ///< the pretraining text as ids
    GPT<float> base, sft, dpo;
    AdapterConfig config;
    Archive adapters;          ///< "sft.<name>" and "dpo.<name>": A and B of both stages
};

inline void put_params(Archive& a, const std::string& prefix, const Params<float>& params) {
    for (const Param<float>& p : params) a.put(prefix + p.name, *p.value);
}
inline void get_params(const Archive& a, const std::string& prefix, const Params<float>& params) {
    for (const Param<float>& p : params) *p.value = a.get<float>(prefix + p.name);
}
inline AdapterConfig adapter_config(const Archive& a) {
    const Json j = Json::parse(a.text("config"));
    AdapterConfig c{j["r"].integer(), j["alpha"].number(), {}, j["beta"].number()};
    for (const Json& t : j["targets"].items()) c.targets.push_back(t.str());
    return c;
}

/// base -> LoRA SFT -> merge -> LoRA DPO. Saves both adapters to finetuning/lora.bin.
inline Pipeline run_pipeline(const PipelineOptions& o = {}, bool log = true) {
    const std::string text = load_story();
    const Vocab vocab = build_vocab(text);
    const std::vector<i64> story = vocab.encode(text);
    const Dataset data = load_data();
    double t0 = now();
    GPT<float> model = get_base(vocab, story, log);
    const i64 n_base = model.n_params();
    if (log) print("base model: {:,} params, V = {} ({} story chars + 3 reserved), story loss {:.3f} ({:.1f} s)", n_base, vocab.size(), vocab.size() - 3, transformer::evaluate(model, story), now() - t0);

    apply_lora(model, o.rank, o.alpha, o.targets);
    const Params<float> sft_params = lora_params(model);
    const i64 n_lora = n_params(sft_params);
    if (log) print("\nLoRA r={} alpha={:g} on {}: {:,} trainable params = {:.1%} of {:,}", o.rank, o.alpha, join(o.targets, ","), n_lora, static_cast<double>(n_lora) / static_cast<double>(n_base), n_base);
    t0 = now();
    train_sft(model, encode_chats(data.train, vocab), {.steps = o.sft_steps, .lr = o.sft_lr, .log_every = log ? o.sft_steps / 3 : 0});
    Archive adapters;
    const Json config = Json::object({{"r", o.rank}, {"alpha", o.alpha}, {"targets", Json(o.targets)}, {"beta", o.beta}});
    adapters.put_text("config", config.dump());
    put_params(adapters, "sft.", sft_params);
    if (log) print("  ({:.1f} s)", now() - t0);

    const ArrI probe({1, 64}, vocab.encode(utf8_prefix(text, 64)));
    const ArrF before = model.forward(probe);
    merge_and_unload(model);
    if (log) print("merged the adapters into W0: max |logit diff| = {:.1e} (float32), params back to {:,}", max_abs_diff(model.forward(probe), before), model.n_params());
    const GPT<float> sft = model;

    apply_lora(model, o.rank, o.alpha, o.targets, 1);
    const std::vector<EncodedPair> pairs = encode_pairs(data.prefs, vocab);
    set_lora_enabled(model, false);  // adapters off = the SFT model = the reference
    const ArrD ref = ref_logprobs(model, pairs);
    set_lora_enabled(model, true);
    if (log)
        print("\nDPO (+ {:g} x NLL on the chosen answers) with a fresh LoRA, beta={}, on {} pairs.\n"
              "Reference = the SFT model = the policy with its adapters switched off: no second copy of the model needed.",
              o.nll, o.beta, pairs.size());
    t0 = now();
    train_dpo(model, pairs, ref, {.steps = o.dpo_steps, .lr = o.dpo_lr, .log_every = log ? o.dpo_steps / 3 : 0, .beta = o.beta, .nll = o.nll});
    if (log) print("  ({:.1f} s)", now() - t0);
    put_params(adapters, "dpo.", lora_params(model));
    adapters.save(lora_path());
    if (log) print("\nsaved the SFT and DPO adapters ({:,} numbers each, vs {:,} for a full copy of the model) to {}", n_lora, n_base, shown_path(lora_path()));
    return {vocab, story, get_base(vocab, story, false), sft, model, adapter_config(adapters), adapters};
}

/// The three models rebuilt from base.bin + lora.bin, or trained now with the defaults.
inline Pipeline load_pipeline() {
    if (!file_exists(lora_path()) || !file_exists(base_path())) return run_pipeline({}, false);
    const Archive a = Archive::load(lora_path());
    const AdapterConfig c = adapter_config(a);
    const std::string text = load_story();
    const Vocab vocab = build_vocab(text);
    const std::vector<i64> story = vocab.encode(text);
    const GPT<float> base = get_base(vocab, story, false);
    GPT<float> model = base;
    apply_lora(model, c.r, c.alpha, c.targets, 0);
    get_params(a, "sft.", lora_params(model));
    merge_and_unload(model);
    const GPT<float> sft = model;  // the merged SFT weights (= the DPO reference)
    apply_lora(model, c.r, c.alpha, c.targets, 1);
    get_params(a, "dpo.", lora_params(model));
    return {vocab, story, base, sft, model, c, a};
}

inline const std::vector<std::string> SPLITS = {"train", "paraphrase", "unseen_fact", "out_of_scope", "unknown_place"};

inline void print_table_header() {
    std::string names = f("\n{:16s}", ""), columns = f("{:16s}", "");
    for (const std::string& s : SPLITS) names += f("{:>17s}", s), columns += f("{:>10s}{:>7s}", "exact", "format");
    print("{}{:>8s}\n{}{:>8s}", names, "story", columns, "loss");
}
inline void print_table_row(const std::string& name, GPT<float>& model, const std::vector<Chat>& rows, const Pipeline& p) {
    const Scores s = evaluate_chat([&](const ArrI& ids) { return model.forward(ids); }, rows, p.vocab).scores;
    std::string line = f("{:16s}", name);
    for (const std::string& k : SPLITS) line += f("{:9.1f}%{:6.1f}%", 100 * s.at(k).exact, 100 * s.at(k).format);
    print("{}{:8.3f}", line, transformer::evaluate(model, p.story));
}

}  // namespace finetuning
