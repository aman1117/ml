#pragma once
/// @file
/// LSTM (and GRU) from scratch, trained as a character-level language model on the SAME text as
/// ../rnn/rnn.hpp, so the losses are comparable.
///
/// LSTM equations (column vectors, gate order i, f, g, o; README section 3):
///     a_t = W_xh x_t + W_hh h_{t-1} + b_h        4H numbers: all four gates at once
///     i_t = sigmoid(a_t[0:H])       input gate   ("how much to write")
///     f_t = sigmoid(a_t[H:2H])      forget gate  ("how much old memory to keep")
///     g_t = tanh(a_t[2H:3H])        candidate    ("what to write")
///     o_t = sigmoid(a_t[3H:4H])     output gate  ("how much memory to show")
///     c_t = f_t * c_{t-1} + i_t * g_t            the ADDITIVE cell update
///     h_t = o_t * tanh(c_t)
///     y_t = W_hy h_t + b_y,   p_t = softmax(y_t),   L = sum_t -log p_t[target_t]
///
/// GRU equations (gate order r, z, n; README section 7):
///     r_t = sigmoid(W_xr x_t + b_xr + W_hr h_{t-1} + b_hr)        reset gate
///     z_t = sigmoid(W_xz x_t + b_xz + W_hz h_{t-1} + b_hz)        update gate
///     n_t = tanh(W_xn x_t + b_xn + r_t * (W_hn h_{t-1} + b_hn))   candidate
///     h_t = (1 - z_t) * n_t + z_t * h_{t-1}
///
/// A `*` between two vectors multiplies them number by number. The training recipe is that of the
/// vanilla RNN: truncated BPTT over 25-character chunks (the state (h, c) is carried across chunks,
/// gradients are not), element-wise gradient clipping, Adagrad.
///
/// This header is the model; lstm.cpp trains it, gradient_check.cpp proves the backward passes.

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "common/archive.hpp"
#include "common/json.hpp"
#include "common/nd.hpp"
#include "common/text.hpp"
#include "common/vocab.hpp"

namespace lstm {

using namespace lab;

/// M += a bᵀ: every number of the column a times every number of the row bᵀ.
inline void add_outer(ArrD& M, const ArrD& a, const ArrD& b) {
    const i64 n = a.size(), m = b.size();
    for (i64 i = 0; i < n; ++i)
        for (i64 j = 0; j < m; ++j) M[i * m + j] += a[i] * b[j];
}
/// M += a xᵀ for a one-hot x with its 1 at place ix: only column ix changes.
inline void add_to_column(ArrD& M, i64 ix, const ArrD& a) {
    for (i64 i = 0; i < a.size(); ++i) M(i, ix) += a[i];
}

/// What forward() remembers for backward().
template <class Cell>
struct Cache {
    std::vector<i64> inputs, targets;          ///< character ids
    std::vector<typename Cell::State> states;  ///< states[0]: the memory at the start, states[t + 1]: after step t
    std::vector<typename Cell::Gates> gates;   ///< gates[t]: the gates of step t
    std::vector<ArrD> p;                       ///< p[t]: the predicted probabilities at step t
};

// ---------------------------------------------------------------- LSTM

class LSTM {
  public:
    static constexpr const char* name = "lstm";

    /// Same names as in rnn.hpp: W_xh, W_hh and b_h are just 4 times taller, one block of H rows per
    /// gate, stacked in the order i, f, g, o. Gradients and optimizer memory use the same struct.
    struct Weights {
        ArrD W_xh;  ///< (4H, V) input to gates
        ArrD W_hh;  ///< (4H, H) memory to gates
        ArrD b_h;   ///< (4H)
        ArrD W_hy;  ///< (V, H) hidden to scores
        ArrD b_y;   ///< (V)
        Weights(i64 V, i64 H) : W_xh({4 * H, V}), W_hh({4 * H, H}), b_h({4 * H}), W_hy({V, H}), b_y({V}) {}

        static constexpr std::array names = {"W_xh", "W_hh", "b_h", "W_hy", "b_y"};
        std::array<ArrD*, 5> all() { return {&W_xh, &W_hh, &b_h, &W_hy, &b_y}; }
        std::array<const ArrD*, 5> all() const { return {&W_xh, &W_hh, &b_h, &W_hy, &b_y}; }
    };
    /// The memory is TWO vectors of H numbers.
    struct State {
        ArrD h;  ///< hidden state: what the cell shows, in (-1, 1)
        ArrD c;  ///< cell state: the long-term store, not squashed
        std::array<ArrD*, 2> all() { return {&h, &c}; }
    };
    struct Gates {
        ArrD i, f, g, o, tanh_c;
    };
    struct Step {
        State state;
        Gates gates;
    };

    LSTM(i64 vocab_size, i64 hidden_size, u64 seed = 0) : V(vocab_size), H(hidden_size), rng(seed), w(V, H) {
        w.W_xh = randn(rng, {4 * H, V}) * 0.01;
        w.W_hh = randn(rng, {4 * H, H}) * 0.01;
        w.W_hy = randn(rng, {V, H}) * 0.01;
        // Forget-gate bias = 1: f starts at sigmoid(1) = 0.73 instead of 0.5, so the cell remembers
        // by default until it learns what to forget.
        w.b_h.set_slice(H, ones({H}));
    }

    /// The memory before the first character: zeros.
    State start() const { return {ArrD({H}), ArrD({H})}; }

    /// One step: read character ix with the memory (h, c). x_t is one-hot (a 1 at place ix, 0
    /// elsewhere), so W_xh x_t is simply column ix of W_xh.
    Step step(i64 ix, const State& before) const {
        const ArrD a = w.W_xh.col(ix) + matmul(w.W_hh, before.h) + w.b_h;  // (4H): all gates in one product
        const ArrD i = sigmoid(a.slice(0, H));
        const ArrD f = sigmoid(a.slice(H, 2 * H));
        const ArrD g = tanh(a.slice(2 * H, 3 * H));
        const ArrD o = sigmoid(a.slice(3 * H, 4 * H));
        const ArrD c = f * before.c + i * g;  // keep part of the old memory, add new content
        const ArrD tanh_c = tanh(c);
        return {{o * tanh_c, c}, {i, f, g, o, tanh_c}};
    }
    /// The scores (logits) for the next character.
    ArrD scores(const State& s) const { return matmul(w.W_hy, s.h) + w.b_y; }

    struct Grads {
        Weights w;
        State state;  ///< dL/dh and dL/dc of the memory at the start of the chunk
    };
    /// Backpropagation through time. TWO gradients flow back from step t + 1: one through h, one
    /// through c.
    Grads backward(const Cache<LSTM>& cache) const {
        Weights grad(V, H);
        ArrD dh_next({H}), dc_next({H});
        for (std::size_t t = cache.targets.size(); t-- > 0;) {
            const auto& [i, f, g, o, tanh_c] = cache.gates[t];
            const State &now = cache.states[t + 1], &before = cache.states[t];

            ArrD dy = cache.p[t];
            dy[cache.targets[t]] -= 1.0;  // d(cross-entropy)/d(scores) = p - onehot
            add_outer(grad.W_hy, dy, now.h);
            grad.b_y += dy;

            const ArrD dh = matmul(dy, w.W_hy) + dh_next;  // W_hyᵀ dy: from the output now, + from the future
            const ArrD d_o = dh * tanh_c;                  // h = o * tanh(c). ("do" is a C++ keyword)
            const ArrD dc = dh * o * (1.0 - tanh_c * tanh_c) + dc_next;  // through tanh(c), plus c's own future
            const ArrD di = dc * g;                                      // c = f * c_before + i * g
            const ArrD dg = dc * i;
            const ArrD df = dc * before.c;
            dc_next = dc * f;  // the "constant error carousel"

            // Back through the gate functions: sigmoid' = s (1 - s), tanh' = 1 - tanh^2.
            const ArrD da = concat<double>({di * i * (1.0 - i),     //
                                            df * f * (1.0 - f),     //
                                            dg * (1.0 - g * g),     //
                                            d_o * o * (1.0 - o)});  // (4H)
            add_to_column(grad.W_xh, cache.inputs[t], da);
            add_outer(grad.W_hh, da, before.h);
            grad.b_h += da;
            dh_next = matmul(da, w.W_hh);  // W_hhᵀ da: send the gradient to h of step t - 1
        }
        return {std::move(grad), {std::move(dh_next), std::move(dc_next)}};
    }

    i64 V, H;
    Generator rng;  ///< for the initial weights, then for sampling
    Weights w;
};

// ---------------------------------------------------------------- GRU

class GRU {
  public:
    static constexpr const char* name = "gru";

    /// Blocks stacked in the order r, z, n. The GRU needs TWO biases because b_hn sits inside the
    /// reset gate: r * (W_hn h + b_hn).
    struct Weights {
        ArrD W_xh;  ///< (3H, V) input to gates
        ArrD W_hh;  ///< (3H, H) memory to gates
        ArrD b_xh;  ///< (3H)
        ArrD b_hh;  ///< (3H)
        ArrD W_hy;  ///< (V, H) hidden to scores
        ArrD b_y;   ///< (V)
        Weights(i64 V, i64 H)
            : W_xh({3 * H, V}), W_hh({3 * H, H}), b_xh({3 * H}), b_hh({3 * H}), W_hy({V, H}), b_y({V}) {}

        static constexpr std::array names = {"W_xh", "W_hh", "b_xh", "b_hh", "W_hy", "b_y"};
        std::array<ArrD*, 6> all() { return {&W_xh, &W_hh, &b_xh, &b_hh, &W_hy, &b_y}; }
        std::array<const ArrD*, 6> all() const { return {&W_xh, &W_hh, &b_xh, &b_hh, &W_hy, &b_y}; }
    };
    /// The memory is one vector: h is both the store and what the cell shows.
    struct State {
        ArrD h;
        std::array<ArrD*, 1> all() { return {&h}; }
    };
    struct Gates {
        ArrD r, z, n;
        ArrD from_h;  ///< W_hn h + b_hn: the memory's vote for the candidate, before the reset gate
    };
    struct Step {
        State state;
        Gates gates;
    };

    GRU(i64 vocab_size, i64 hidden_size, u64 seed = 0) : V(vocab_size), H(hidden_size), rng(seed), w(V, H) {
        w.W_xh = randn(rng, {3 * H, V}) * 0.01;
        w.W_hh = randn(rng, {3 * H, H}) * 0.01;
        w.W_hy = randn(rng, {V, H}) * 0.01;
    }

    State start() const { return {ArrD({H})}; }

    Step step(i64 ix, const State& before) const {
        const ArrD ax = w.W_xh.col(ix) + w.b_xh;            // (3H): the input's vote for r, z, n
        const ArrD ah = matmul(w.W_hh, before.h) + w.b_hh;  // (3H): the memory's vote for r, z, n
        const ArrD r = sigmoid(ax.slice(0, H) + ah.slice(0, H));
        const ArrD z = sigmoid(ax.slice(H, 2 * H) + ah.slice(H, 2 * H));
        const ArrD from_h = ah.slice(2 * H, 3 * H);
        const ArrD n = tanh(ax.slice(2 * H, 3 * H) + r * from_h);
        return {{(1.0 - z) * n + z * before.h}, {r, z, n, from_h}};  // blend: new content and old memory
    }
    ArrD scores(const State& s) const { return matmul(w.W_hy, s.h) + w.b_y; }

    struct Grads {
        Weights w;
        State state;  ///< dL/dh of the memory at the start of the chunk
    };
    Grads backward(const Cache<GRU>& cache) const {
        Weights grad(V, H);
        ArrD dh_next({H});
        for (std::size_t t = cache.targets.size(); t-- > 0;) {
            const auto& [r, z, n, from_h] = cache.gates[t];
            const State &now = cache.states[t + 1], &before = cache.states[t];

            ArrD dy = cache.p[t];
            dy[cache.targets[t]] -= 1.0;
            add_outer(grad.W_hy, dy, now.h);
            grad.b_y += dy;

            const ArrD dh = matmul(dy, w.W_hy) + dh_next;
            const ArrD dn = dh * (1.0 - z);  // h = (1 - z) * n + z * h_before
            const ArrD dz = dh * (before.h - n);
            const ArrD dh_direct = dh * z;                  // the GRU's carousel: scaled by z, not by W_hh
            const ArrD dan = dn * (1.0 - n * n);            // back through tanh
            const ArrD dar = dan * from_h * r * (1.0 - r);  // n = tanh(... + r * from_h), then through sigmoid
            const ArrD daz = dz * z * (1.0 - z);

            const ArrD dax = concat<double>({dar, daz, dan});      // (3H): gradient of the input's vote
            const ArrD dah = concat<double>({dar, daz, dan * r});  // (3H): the memory's vote for n was scaled by r
            add_to_column(grad.W_xh, cache.inputs[t], dax);
            grad.b_xh += dax;
            add_outer(grad.W_hh, dah, before.h);
            grad.b_hh += dah;
            dh_next = dh_direct + matmul(dah, w.W_hh);
        }
        return {std::move(grad), {std::move(dh_next)}};
    }

    i64 V, H;
    Generator rng;
    Weights w;
};

// ---------------------------------------------------------------- the same for both cells

template <class Cell>
struct Run {
    double loss;                 ///< summed over the chunk
    typename Cell::State state;  ///< the last memory
    Cache<Cell> cache;
};
/// Read a chunk of T characters. inputs and targets are character ids; `state` is the memory carried
/// over from the previous chunk.
template <class Cell>
Run<Cell> forward(const Cell& model, const std::vector<i64>& inputs, const std::vector<i64>& targets,
                  const typename Cell::State& state) {
    Run<Cell> r{0, state, {inputs, targets, {state}, {}, {}}};
    for (std::size_t t = 0; t < inputs.size(); ++t) {
        auto [next, gates] = model.step(inputs[t], r.state);
        r.cache.p.push_back(softmax(model.scores(next)));
        r.cache.states.push_back(next);
        r.cache.gates.push_back(std::move(gates));
        r.state = std::move(next);
        r.loss -= std::log(r.cache.p[t][targets[t]]);
    }
    return r;
}

/// Write n characters, feeding each prediction back as the next input.
template <class Cell>
std::vector<i64> sample(Cell& model, typename Cell::State state, i64 ix, i64 n, double temperature = 1.0) {
    std::vector<i64> out;
    for (i64 k = 0; k < n; ++k) {
        state = model.step(ix, state).state;
        ix = model.rng.choice(softmax(model.scores(state) / temperature).vec());
        out.push_back(ix);
    }
    return out;
}

template <class Cell>
i64 n_params(const Cell& model) {
    i64 n = 0;
    for (const ArrD* p : model.w.all()) n += p->size();
    return n;
}

struct TrainOptions {
    i64 hidden = 100, seq_len = 25;
    double lr = 0.1;
    i64 iters = 10000;
    double clip = 5.0;
    i64 sample_every = 1000;  ///< 0 = never
    u64 seed = 0;
    bool verbose = true;
};
/// A text that identifies a training run: make_figures reuses a saved model only if it matches.
inline std::string run_config(const std::string& cell, const TrainOptions& o, const std::string& text) {
    return f("{} H={} seq_len={} lr={} iters={} text_chars={}", cell, o.hidden, o.seq_len, o.lr, o.iters,
             utf8_len(text));
}

template <class Cell>
struct Trained {
    Cell model;
    Vocab vocab;
    std::vector<double> losses;  ///< loss per character of every chunk
    std::string config;
};
/// Read the text again and again in chunks: the same loop as rnn::train.
template <class Cell>
Trained<Cell> train(const std::string& text, const TrainOptions& o = {}) {
    const Vocab vocab(text);
    const i64 V = vocab.size();
    const std::vector<i64> data = vocab.encode(text);
    Trained<Cell> out{Cell(V, o.hidden, o.seed), vocab, {}, run_config(Cell::name, o, text)};
    Cell& model = out.model;
    if (o.verbose)
        print("data: {} chars, vocab size: {}, cell: {}, params: {:,}", data.size(), V, upper(Cell::name),
              n_params(model));

    typename Cell::Weights mem(V, o.hidden);  // Adagrad: for every weight, the sum of its squared gradients
    double smooth_loss = std::log(static_cast<double>(V)) * static_cast<double>(o.seq_len);  // uniform guessing
    i64 p = 0;
    typename Cell::State state = model.start();

    for (i64 it = 0; it <= o.iters; ++it) {
        if (p + o.seq_len + 1 > static_cast<i64>(data.size())) {  // end of the text: start again
            p = 0;
            state = model.start();
        }
        const std::vector<i64> inputs(data.begin() + p, data.begin() + p + o.seq_len);
        const std::vector<i64> targets(data.begin() + p + 1, data.begin() + p + o.seq_len + 1);  // the next characters

        if (o.verbose && o.sample_every > 0 && it % o.sample_every == 0) {
            print("\n----- iter {}, loss {:.3f} -----", it, smooth_loss);
            print("{}", vocab.decode(sample(model, state, inputs[0], 200)));
        }

        // The state (h, c) is carried forward, but gradients stop at the border of the chunk:
        // truncated BPTT, exactly like the vanilla RNN.
        Run<Cell> run = forward(model, inputs, targets, state);
        typename Cell::Grads grads = model.backward(run.cache);
        state = std::move(run.state);

        const auto w = model.w.all(), m = mem.all(), g = grads.w.all();
        for (std::size_t k = 0; k < w.size(); ++k)
            for (i64 i = 0; i < w[k]->size(); ++i) {
                const double d = std::clamp((*g[k])[i], -o.clip, o.clip);  // still useful: LSTMs can explode too
                (*m[k])[i] += d * d;
                (*w[k])[i] -= o.lr * d / std::sqrt((*m[k])[i] + 1e-8);
            }
        smooth_loss = 0.999 * smooth_loss + 0.001 * run.loss;
        out.losses.push_back(run.loss / static_cast<double>(o.seq_len));
        p += o.seq_len;
    }
    return out;
}

/// Save the weights, the cell type, the vocabulary and the loss history.
template <class Cell>
void save_model(const std::string& path, const Trained<Cell>& t) {
    Archive a;
    a.put_text("cell", Cell::name);
    a.put_text("chars", Json(t.vocab.chars).dump());
    a.put_text("config", t.config);
    a.put("losses", t.losses);
    const auto w = t.model.w.all();
    for (std::size_t k = 0; k < w.size(); ++k) a.put(Cell::Weights::names[k], *w[k]);
    a.save(path);
}
template <class Cell>
Trained<Cell> load_model(const std::string& path) {
    const Archive a = Archive::load(path);
    if (a.text("cell") != Cell::name)
        throw std::runtime_error(shown_path(path) + " holds a model of type " + a.text("cell"));
    std::vector<std::string> chars;
    for (const Json& c : Json::parse(a.text("chars")).items()) chars.push_back(c.str());
    Cell model(static_cast<i64>(chars.size()), a.get<double>("W_hh").dim(1));
    const auto w = model.w.all();
    for (std::size_t k = 0; k < w.size(); ++k) *w[k] = a.get<double>(Cell::Weights::names[k]);
    return {std::move(model), Vocab(chars), a.get<double>("losses").vec(), a.text("config")};
}
/// Which cell a saved model has: "lstm" or "gru".
inline std::string saved_cell(const std::string& path) { return Archive::load(path).text("cell"); }
/// Where lstm.cpp saves the model of a cell.
inline std::string default_path(const std::string& cell) {
    return repo_path(cell == "lstm" ? "lstm/model.bin" : "lstm/model_gru.bin");
}

}  // namespace lstm
