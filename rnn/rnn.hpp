#pragma once
/// @file
/// Vanilla RNN from scratch, trained as a character-level language model.
///
/// Equations (column vectors, see README section 2):
///     h_t = tanh(W_xh x_t + W_hh h_{t-1} + b_h)
///     y_t = W_hy h_t + b_y
///     p_t = softmax(y_t)
///     L   = sum_t -log p_t[target_t]
///
/// This header is the model; rnn.cpp trains it, gradient_check.cpp proves the backward pass.

#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "common/archive.hpp"
#include "common/json.hpp"
#include "common/nd.hpp"
#include "common/text.hpp"
#include "common/vocab.hpp"

namespace rnn {

using namespace lab;

/// The five arrays of the model. Gradients and optimizer memory have the same shape, so they use
/// the same struct.
struct Weights {
    ArrD W_xh;  ///< (H, V) input to hidden
    ArrD W_hh;  ///< (H, H) hidden to hidden: the memory
    ArrD W_hy;  ///< (V, H) hidden to scores
    ArrD b_h;   ///< (H)
    ArrD b_y;   ///< (V)
    Weights(i64 V, i64 H) : W_xh({H, V}), W_hh({H, H}), W_hy({V, H}), b_h({H}), b_y({V}) {}

    static constexpr std::array<const char*, 5> names = {"W_xh", "W_hh", "W_hy", "b_h", "b_y"};
    std::array<ArrD*, 5> all() { return {&W_xh, &W_hh, &W_hy, &b_h, &b_y}; }
    std::array<const ArrD*, 5> all() const { return {&W_xh, &W_hh, &W_hy, &b_h, &b_y}; }
};

/// M += a bᵀ: every number of the column a times every number of the row bᵀ.
inline void add_outer(ArrD& M, const ArrD& a, const ArrD& b) {
    const i64 n = a.size(), m = b.size();
    for (i64 i = 0; i < n; ++i)
        for (i64 j = 0; j < m; ++j) M[i * m + j] += a[i] * b[j];
}

class RNN {
  public:
    RNN(i64 vocab_size, i64 hidden_size, u64 seed = 0) : V(vocab_size), H(hidden_size), rng(seed), w(V, H) {
        // Small numbers keep tanh out of its flat regions and the spectral radius of W_hh below 1.
        w.W_xh = randn(rng, {H, V}) * 0.01;
        w.W_hh = randn(rng, {H, H}) * 0.01;
        w.W_hy = randn(rng, {V, H}) * 0.01;
    }

    /// One step: read character ix with memory h, return the new memory. x_t is one-hot (a 1 at
    /// place ix, 0 elsewhere), so W_xh x_t is simply column ix of W_xh.
    ArrD step(i64 ix, const ArrD& h) const { return tanh(w.W_xh.col(ix) + matmul(w.W_hh, h) + w.b_h); }
    /// The scores (logits) for the next character.
    ArrD scores(const ArrD& h) const { return matmul(w.W_hy, h) + w.b_y; }

    /// Everything backward() needs from forward().
    struct Cache {
        std::vector<i64> inputs, targets;
        std::vector<ArrD> h;  ///< h[0] is the memory at the start, h[t + 1] the memory after step t
        std::vector<ArrD> p;  ///< p[t]: the predicted probabilities at step t
    };
    struct Run {
        double loss;
        ArrD h;  ///< the last memory
        Cache cache;
    };
    /// Read a chunk of T characters. inputs and targets are character ids; h is the memory carried
    /// over from the previous chunk.
    Run forward(const std::vector<i64>& inputs, const std::vector<i64>& targets, const ArrD& h) const {
        Run r{0, h, {inputs, targets, {h}, {}}};
        for (std::size_t t = 0; t < inputs.size(); ++t) {
            r.h = step(inputs[t], r.h);
            r.cache.h.push_back(r.h);
            r.cache.p.push_back(softmax(scores(r.h)));
            r.loss -= std::log(r.cache.p[t][targets[t]]);
        }
        return r;
    }

    /// Backpropagation through time: the gradients of all weights.
    Weights backward(const Cache& c) const {
        Weights g(V, H);
        ArrD dh_next({H});  // the gradient that flows in from step t + 1
        for (std::size_t t = c.targets.size(); t-- > 0;) {
            ArrD dy = c.p[t];
            dy[c.targets[t]] -= 1.0;  // d(cross-entropy)/d(scores) = p - onehot
            const ArrD &h = c.h[t + 1], &h_before = c.h[t];
            add_outer(g.W_hy, dy, h);
            g.b_y += dy;

            const ArrD dh = matmul(dy, w.W_hy) + dh_next;  // W_hyᵀ dy: from the output now, + from the future
            const ArrD da = (1.0 - h * h) * dh;            // back through tanh

            g.b_h += da;
            for (i64 i = 0; i < H; ++i) g.W_xh(i, c.inputs[t]) += da[i];  // da xᵀ with a one-hot x
            add_outer(g.W_hh, da, h_before);
            dh_next = matmul(da, w.W_hh);  // W_hhᵀ da: send the gradient to step t - 1
        }
        return g;
    }

    /// Write n characters, feeding each prediction back as the next input.
    std::vector<i64> sample(ArrD h, i64 ix, i64 n, double temperature = 1.0) {
        std::vector<i64> out;
        for (i64 k = 0; k < n; ++k) {
            h = step(ix, h);
            ix = rng.choice(softmax(scores(h) / temperature).vec());
            out.push_back(ix);
        }
        return out;
    }

    i64 V, H;
    Generator rng;  ///< for the initial weights, then for sampling
    Weights w;
};

struct TrainOptions {
    i64 hidden = 100, seq_len = 25, iters = 10000;
    double lr = 0.1, clip = 5.0;
    i64 sample_every = 1000;
    u64 seed = 0;
    bool verbose = true;  ///< print samples on the way
    /// Called for every chunk: the iteration, the model before it learns from the chunk, and the
    /// loss (summed over the characters of the chunk).
    std::function<void(i64 it, const RNN& model, double loss)> watch = {};
};
/// Read the text again and again in chunks. Returns the model and its vocabulary.
inline std::pair<RNN, Vocab> train(const std::string& text, const TrainOptions& o = {}) {
    const Vocab vocab(text);
    const i64 V = vocab.size();
    const std::vector<i64> data = vocab.encode(text);
    if (o.verbose) print("data: {} chars, vocab size: {}", data.size(), V);

    RNN model(V, o.hidden, o.seed);
    Weights mem(V, o.hidden);  // Adagrad: for every weight, the sum of its squared gradients
    double smooth_loss = std::log(static_cast<double>(V)) * static_cast<double>(o.seq_len);  // uniform guessing
    i64 p = 0;
    ArrD h({o.hidden});

    for (i64 it = 0; it <= o.iters; ++it) {
        if (p + o.seq_len + 1 > static_cast<i64>(data.size())) {  // end of the text: start again
            p = 0;
            h = ArrD({o.hidden});
        }
        const std::vector<i64> inputs(data.begin() + p, data.begin() + p + o.seq_len);
        const std::vector<i64> targets(data.begin() + p + 1, data.begin() + p + o.seq_len + 1);  // the next characters

        if (o.verbose && it % o.sample_every == 0) {
            print("\n----- iter {}, loss {:.3f} -----", it, smooth_loss);
            print("{}", vocab.decode(model.sample(h, inputs[0], 200)));
        }

        // The memory h is carried forward, but gradients stop at the border of the chunk: this is
        // truncated BPTT.
        RNN::Run run = model.forward(inputs, targets, h);
        if (o.watch) o.watch(it, model, run.loss);
        Weights g = model.backward(run.cache);
        h = std::move(run.h);

        for (int k = 0; k < 5; ++k) {
            ArrD &w = *model.w.all()[k], &m = *mem.all()[k], &gk = *g.all()[k];
            for (i64 i = 0; i < w.size(); ++i) {
                const double d = std::clamp(gk[i], -o.clip, o.clip);  // tame exploding gradients
                m[i] += d * d;
                w[i] -= o.lr * d / std::sqrt(m[i] + 1e-8);
            }
        }
        smooth_loss = 0.999 * smooth_loss + 0.001 * run.loss;
        p += o.seq_len;
    }
    return {std::move(model), vocab};
}

/// Save the weights and the vocabulary (needed to turn characters into ids and back).
inline void save_model(const std::string& path, const RNN& model, const Vocab& vocab) {
    Archive a;
    a.put_text("chars", Json(vocab.chars).dump());
    for (int k = 0; k < 5; ++k) a.put(Weights::names[k], *model.w.all()[k]);
    a.save(path);
}
inline std::pair<RNN, Vocab> load_model(const std::string& path) {
    const Archive a = Archive::load(path);
    std::vector<std::string> chars;
    for (const Json& c : Json::parse(a.text("chars")).items()) chars.push_back(c.str());
    RNN model(static_cast<i64>(chars.size()), a.get<double>("W_hh").dim(0));
    for (int k = 0; k < 5; ++k) *model.w.all()[k] = a.get<double>(Weights::names[k]);
    return {std::move(model), Vocab(chars)};
}

}  // namespace rnn
