#pragma once
/// @file
/// Attention from scratch: forward AND hand-written backward.
///
/// 1. Scaled dot-product attention (Vaswani et al. 2017, the Transformer's attention):
///
///        S   = Q Kᵀ / √d_k              scores      (n, m)   how well each query matches each key
///        S   = -1e9 where a key         masked      (n, m)   e.g. padding: never look at <pad>
///              is forbidden
///        A   = softmax(S, over keys)    weights     (n, m)   each row sums to 1
///        Out = A V                      output      (n, d_v) weighted sum of the values
///
///    Backward (given dOut, the gradient of the loss with respect to Out):
///
///        dV = Aᵀ dOut
///        dA = dOut Vᵀ
///        dS = A ⊙ (dA − the sum of dA ⊙ A over each row)       softmax Jacobian, row by row
///        dQ = dS K / √d_k
///        dK = dSᵀ Q / √d_k
///
///    Everything also works with leading batch dimensions: Q (B, n, d), K (B, m, d), ...
///
/// 2. Additive attention (Bahdanau et al. 2014, the original seq2seq attention):
///
///        score(q, k) = vᵀ tanh(q W_q + k W_k)
///
///    Same softmax and weighted sum afterwards; only the scoring function differs.
///
/// 3. A tiny model where attention is the WHOLE point: key-value retrieval.
///    The input is a set of (key, value) pairs plus a query key, e.g.
///
///        pairs: c→7  k→2  a→5  f→9      query: a     answer: 5
///
///    Model (d = 16, 1,098 parameters, trained with hand-written backprop and Adam):
///
///        q    = E_key[query] W_q          (B, 1, d)   what am I looking for?
///        k_i  = E_key[key_i] W_k          (B, P, d)   what does pair i contain?
///        v_i  = E_val[value_i]            (B, P, d)   what does pair i give me if picked?
///        ctx  = attention(q, k, v, mask)  (B, 1, d)   soft dictionary lookup
///        p    = softmax(ctx W_o + b_o)    (B, 10)     which value digit?
///
///    Without attention the model would have to average the pairs and could only guess the most
///    common value. With attention it learns to put almost all weight on the matching key and copy
///    that pair's value.
///
/// attention.cpp trains the model of part 3, gradient_check.cpp proves every backward pass.

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "common/archive.hpp"
#include "common/nd.hpp"
#include "common/text.hpp"

namespace attention {

using namespace lab;

inline constexpr double NEG = -1e9;  ///< "minus infinity" for masked scores: exp(NEG - max) is exactly 0

/// Gradient through a row-wise softmax: dS = A ⊙ (dA − Σ_j dA_j A_j).
inline ArrD softmax_backward(const ArrD& dA, const ArrD& A) { return A * (dA - sum(dA * A, -1, true)); }

/// Swap the last two axes: the transpose of a matrix, or of every matrix in a batch.
inline ArrD transpose(const ArrD& x) { return x.swapaxes(-1, -2); }

/// (B, n, d) -> (B · n, d): the vectors of all examples as the rows of one matrix.
inline ArrD as_rows(const ArrD& x) { return x.reshape({-1, x.dim(-1)}); }

// ---------------------------------------------------------------- scaled dot-product

/// The result of one attention call, and what its backward pass needs.
struct Attended {
    ArrD out;      ///< (..., n, d_v) for each query, the weighted sum of the values
    ArrD A;        ///< (..., n, m)   the weights: each row sums to 1
    ArrD Q, K, V;  ///< the inputs
};
/// Q (..., n, d)   K (..., m, d)   V (..., m, d_v)
/// mask: broadcastable to (..., n, m); 1 = may attend, 0 = blocked. An empty mask blocks nothing.
inline Attended scaled_dot_product_attention(const ArrD& Q, const ArrD& K, const ArrD& V, const Mask& mask = {}) {
    const double root = std::sqrt(static_cast<double>(Q.dim(-1)));
    ArrD S = matmul(Q, transpose(K)) / root;  // (..., n, m)
    if (!mask.empty()) S = where(mask, S, NEG);
    const ArrD A = softmax(S);  // (..., n, m), rows sum to 1
    return {matmul(A, V), A, Q, K, V};
}

struct QKVGrads {
    ArrD dQ, dK, dV;
};
inline QKVGrads scaled_dot_product_attention_backward(const ArrD& dOut, const Attended& c) {
    const double root = std::sqrt(static_cast<double>(c.Q.dim(-1)));
    const ArrD dV = matmul(transpose(c.A), dOut);       // (..., m, d_v)
    const ArrD dA = matmul(dOut, transpose(c.V));       // (..., n, m)
    const ArrD dS = softmax_backward(dA, c.A);          // masked entries have A = 0, so dS = 0 there
    const ArrD dQ = matmul(dS, c.K) / root;             // (..., n, d)
    const ArrD dK = matmul(transpose(dS), c.Q) / root;  // (..., m, d)
    return {dQ, dK, dV};
}

// ---------------------------------------------------------------- additive (Bahdanau)

/// The trainable arrays of additive attention. Their gradients have the same shapes.
struct AdditiveWeights {
    ArrD W_q;  ///< (d_q, d_a)
    ArrD W_k;  ///< (d_k, d_a)
    ArrD v;    ///< (d_a)
};
struct AdditiveAttended {
    ArrD out, A;   ///< as in Attended
    ArrD q, K, V;  ///< the inputs
    ArrD H;        ///< (B, n, m, d_a) the tanh layer, for every query-key pair
};
/// Bahdanau attention: score(q_i, k_j) = vᵀ tanh(q_i W_q + k_j W_k).
/// q (B, n, d_q)   K (B, m, d_k)   V (B, m, d_v)
inline AdditiveAttended additive_attention(const ArrD& q, const ArrD& K, const ArrD& V, const AdditiveWeights& w,
                                           const Mask& mask = {}) {
    const i64 B = q.dim(0), n = q.dim(1), m = K.dim(1), d_a = w.v.size();
    const ArrD Qp = matmul(q, w.W_q).reshape({B, n, 1, d_a});
    const ArrD Kp = matmul(K, w.W_k).reshape({B, 1, m, d_a});
    const ArrD H = tanh(Qp + Kp);  // broadcasting makes every query meet every key
    ArrD S = matmul(H, w.v);       // (B, n, m)
    if (!mask.empty()) S = where(mask, S, NEG);
    const ArrD A = softmax(S);
    return {matmul(A, V), A, q, K, V, H};
}

struct AdditiveGrads {
    ArrD dq, dK, dV;
    AdditiveWeights dw;
};
inline AdditiveGrads additive_attention_backward(const ArrD& dOut, const AdditiveAttended& c, const AdditiveWeights& w) {
    const i64 B = c.H.dim(0), n = c.H.dim(1), m = c.H.dim(2);
    const ArrD dV = matmul(transpose(c.A), dOut);
    const ArrD dS = softmax_backward(matmul(dOut, transpose(c.V)), c.A);  // (B, n, m)
    const ArrD dv = matmul(dS.flatten(), as_rows(c.H));                   // v is used by every pair: add them all up
    const ArrD dZ = dS.reshape({B, n, m, 1}) * w.v * (1.0 - c.H * c.H);   // through vᵀ(.) and tanh: (B, n, m, d_a)
    const ArrD dQp = sum(dZ, 2);                                          // each query appears in m pairs: (B, n, d_a)
    const ArrD dKp = sum(dZ, 1);                                          // each key appears in n pairs:   (B, m, d_a)
    const ArrD dW_q = matmul(as_rows(c.q).t(), as_rows(dQp));
    const ArrD dW_k = matmul(as_rows(c.K).t(), as_rows(dKp));
    return {matmul(dQp, w.W_q.t()), matmul(dKp, w.W_k.t()), dV, {dW_q, dW_k, dv}};
}

// ---------------------------------------------------------------- key-value retrieval task

inline const std::string KEYS = "abcdefghijklmnop";  ///< 16 possible key symbols
inline const std::string VALUES = "0123456789";      ///< 10 possible value symbols
inline constexpr i64 N_KEYS = 16, N_VALUES = 10;

/// B examples of up to P pairs. Short sets are padded.
struct KVBatch {
    ArrI keys, vals;  ///< (B, P) symbol ids
    Mask mask;        ///< (B, P) 1 = a real pair
    ArrI query;       ///< (B) the key we ask for
    ArrI target;      ///< (B) which pair has that key
    ArrI answer;      ///< (B) that pair's value
    i64 size() const { return query.size(); }
};
inline KVBatch make_kv_batch(i64 B, Generator& rng, i64 min_pairs = 2, i64 max_pairs = 8) {
    if (min_pairs < 1 || max_pairs < min_pairs || max_pairs > N_KEYS)
        throw std::invalid_argument(f("cannot make sets of {} to {} pairs from {} different keys", min_pairs, max_pairs, N_KEYS));
    KVBatch out{ArrI({B, max_pairs}), ArrI({B, max_pairs}), Mask({B, max_pairs}), ArrI({B}), ArrI({B}), ArrI({B})};
    for (i64 b = 0; b < B; ++b) {
        const i64 n = rng.integers(min_pairs, max_pairs + 1);
        const std::vector<i64> keys = rng.choice(N_KEYS, n, false);  // distinct keys in one example
        const std::vector<i64> vals = rng.integers(0, N_VALUES, static_cast<std::size_t>(n));
        for (i64 j = 0; j < n; ++j) out.keys(b, j) = keys[j], out.vals(b, j) = vals[j], out.mask(b, j) = 1;
        const i64 match = rng.integers(n);
        out.target[b] = match, out.query[b] = keys[match], out.answer[b] = vals[match];
    }
    return out;
}

/// "c→7  k→2  a→5   query: a"
inline std::string describe(const KVBatch& batch, i64 b) {
    std::vector<std::string> pairs;
    for (i64 j = 0; j < batch.keys.dim(1); ++j)
        if (batch.mask(b, j)) pairs.push_back(f("{}→{}", KEYS[batch.keys(b, j)], VALUES[batch.vals(b, j)]));
    return f("{}   query: {}", join(pairs, "  "), KEYS[batch.query[b]]);
}

// ---------------------------------------------------------------- key-value retrieval model

/// The trainable arrays. Gradients and optimizer memory have the same shapes, so they use the same
/// struct. A new one is filled with zeros.
struct KVWeights {
    ArrD E_key;  ///< (16, d) a vector per key symbol, used for the query and for the keys
    ArrD W_q;    ///< (d, d)
    ArrD W_k;    ///< (d, d)
    ArrD E_val;  ///< (10, d) a vector per value symbol
    ArrD W_o;    ///< (d, 10)
    ArrD b_o;    ///< (10)
    explicit KVWeights(i64 d)
        : E_key({N_KEYS, d}), W_q({d, d}), W_k({d, d}), E_val({N_VALUES, d}), W_o({d, N_VALUES}), b_o({N_VALUES}) {}

    static constexpr std::array<const char*, 6> names = {"E_key", "W_q", "W_k", "E_val", "W_o", "b_o"};
    std::array<ArrD*, 6> all() { return {&E_key, &W_q, &W_k, &E_val, &W_o, &b_o}; }
    std::array<const ArrD*, 6> all() const { return {&E_key, &W_q, &W_k, &E_val, &W_o, &b_o}; }
};

/// embed → attention(query, pairs) → linear → softmax. See the top of this file.
class KVModel {
  public:
    explicit KVModel(i64 dim = 16, u64 seed = 0) : w(dim) {
        Generator rng(seed);
        const double root = std::sqrt(static_cast<double>(dim));
        w.E_key = randn(rng, w.E_key.shape()) * 0.5;
        w.W_q = randn(rng, w.W_q.shape()) / root;
        w.W_k = randn(rng, w.W_k.shape()) / root;
        w.E_val = randn(rng, w.E_val.shape()) * 0.5;
        w.W_o = randn(rng, w.W_o.shape()) / root;
    }
    i64 n_params() const {
        i64 n = 0;
        for (const ArrD* p : w.all()) n += p->size();
        return n;
    }

    struct Pass {
        ArrD logits;    ///< (B, 10)
        ArrD A;         ///< (B, P) attention weights over the pairs
        ArrD eq, ek;    ///< (B, 1, d) and (B, P, d): the embedded query and keys
        Attended look;  ///< the attention call
    };
    Pass forward(const KVBatch& batch) const {
        const i64 B = batch.size(), P = batch.keys.dim(1), d = w.W_q.dim(0);
        const ArrD eq = w.E_key.take(batch.query.vec()).reshape({B, 1, d});
        const ArrD ek = w.E_key.take(batch.keys.vec()).reshape({B, P, d});  // same table: a key is a key
        const ArrD q = matmul(eq, w.W_q);
        const ArrD k = matmul(ek, w.W_k);
        const ArrD v = w.E_val.take(batch.vals.vec()).reshape({B, P, d});
        const Attended look = scaled_dot_product_attention(q, k, v, batch.mask.reshape({B, 1, P}));
        const ArrD logits = matmul(look.out.reshape({B, d}), w.W_o) + w.b_o;
        return {logits, look.A.reshape({B, P}), eq, ek, look};
    }

    /// Mean cross-entropy of the answers.
    static double loss_of(const ArrD& p, const ArrI& answer) { return -mean(log(pick(p, answer) + 1e-12)); }
    double loss(const KVBatch& batch) const { return loss_of(softmax(forward(batch).logits), batch.answer); }

    struct Step {
        double loss;
        KVWeights grads;
    };
    Step loss_and_grads(const KVBatch& batch) const {
        const i64 B = batch.size(), d = w.W_q.dim(0);
        const Pass c = forward(batch);
        const ArrD p = softmax(c.logits);
        KVWeights g(d);

        ArrD dlogits = p;
        for (i64 b = 0; b < B; ++b) dlogits(b, batch.answer[b]) -= 1.0;  // softmax + cross-entropy: p - onehot
        dlogits /= static_cast<double>(B);
        g.W_o = matmul(c.look.out.reshape({B, d}).t(), dlogits);
        g.b_o = sum(dlogits, 0);
        const ArrD dctx = matmul(dlogits, w.W_o.t()).reshape({B, 1, d});

        const auto [dq, dk, dv] = scaled_dot_product_attention_backward(dctx, c.look);
        g.W_q = matmul(as_rows(c.eq).t(), as_rows(dq));
        g.W_k = matmul(as_rows(c.ek).t(), as_rows(dk));
        add_to_rows(g.E_key, batch.query, matmul(dq, w.W_q.t()));
        add_to_rows(g.E_key, batch.keys, matmul(dk, w.W_k.t()));
        add_to_rows(g.E_val, batch.vals, dv);
        return {loss_of(p, batch.answer), g};
    }

    KVWeights w;

  private:
    /// Backward of a table lookup: each vector's gradient is ADDED to the row it was read from,
    /// because the same row can be read several times.
    static void add_to_rows(ArrD& table, const ArrI& ids, const ArrD& grads) {
        const i64 d = table.dim(1);
        for (i64 i = 0; i < ids.size(); ++i)
            for (i64 k = 0; k < d; ++k) table(ids[i], k) += grads[i * d + k];
    }
};

/// Adam: every weight moves by about lr per step, whatever the size of its gradient (../mlp/, section 7).
class Adam {
  public:
    Adam(const KVWeights& w, double lr, double b1 = 0.9, double b2 = 0.999, double eps = 1e-8)
        : m_(w.W_q.dim(0)), v_(w.W_q.dim(0)), lr_(lr), b1_(b1), b2_(b2), eps_(eps) {}
    void step(KVWeights& w, const KVWeights& grads) {
        ++t_;
        const double c1 = 1 - std::pow(b1_, t_), c2 = 1 - std::pow(b2_, t_);  // both averages start at 0: correct for it
        for (std::size_t k = 0; k < w.all().size(); ++k) {
            ArrD &p = *w.all()[k], &m = *m_.all()[k], &v = *v_.all()[k];
            const ArrD& g = *grads.all()[k];
            for (i64 i = 0; i < p.size(); ++i) {
                m[i] = b1_ * m[i] + (1 - b1_) * g[i];
                v[i] = b2_ * v[i] + (1 - b2_) * g[i] * g[i];
                p[i] -= lr_ * (m[i] / c1) / (std::sqrt(v[i] / c2) + eps_);
            }
        }
    }

  private:
    KVWeights m_, v_;
    double lr_, b1_, b2_, eps_;
    int t_ = 0;
};

// ---------------------------------------------------------------- training

struct Score {
    double accuracy;
    double weight;  ///< average attention weight on the matching pair
};
inline Score evaluate(const KVModel& model, i64 n = 2000, i64 max_pairs = 8, u64 seed = 123) {
    Generator rng(seed);
    const KVBatch batch = make_kv_batch(n, rng, 2, max_pairs);
    const KVModel::Pass r = model.forward(batch);
    return {mean(equal(argmax(r.logits, 1), batch.answer)), mean(pick(r.A, batch.target))};
}

struct TrainOptions {
    i64 dim = 16, steps = 600, batch = 64;
    double lr = 0.003;
    i64 max_pairs = 8;
    u64 seed = 0;
    i64 print_every = 50;
    bool no_attention = false;  ///< ablation, see train()
    bool verbose = true;
};
struct Progress {
    i64 step;
    double loss;
    Score score;  ///< on 500 new examples
};
struct Trained {
    KVModel model;
    std::vector<Progress> history;  ///< one entry every 50 steps
};
inline Trained train(const TrainOptions& o = {}) {
    Generator rng(o.seed);
    Trained out{KVModel(o.dim, o.seed), {}};
    KVModel& model = out.model;
    // With q = 0 every score is 0, so the weights are uniform over the real pairs: the model can
    // only AVERAGE the values, it can't look anything up.
    if (o.no_attention) model.w.W_q.fill(0);
    Adam optimizer(model.w, o.lr);
    for (i64 step = 0; step <= o.steps; ++step) {
        KVModel::Step s = model.loss_and_grads(make_kv_batch(o.batch, rng, 2, o.max_pairs));
        if (o.no_attention) s.grads.W_q.fill(0);
        optimizer.step(model.w, s.grads);
        if (step % 50 != 0) continue;
        const Score score = evaluate(model, 500, o.max_pairs);
        out.history.push_back({step, s.loss, score});
        if (o.verbose && step % o.print_every == 0)
            print("step {:5d} | loss {:.3f} | test acc {:6.1%} | avg attention on the matching key {:.2f}",
                  step, s.loss, score.accuracy, score.weight);
    }
    return out;
}

inline void save_model(const std::string& path, const KVModel& model) {
    Archive a;
    for (std::size_t k = 0; k < KVWeights::names.size(); ++k) a.put(KVWeights::names[k], *model.w.all()[k]);
    a.save(path);
}
inline KVModel load_model(const std::string& path) {
    const Archive a = Archive::load(path);
    KVModel model(a.get<double>("W_q").dim(0));
    for (std::size_t k = 0; k < KVWeights::names.size(); ++k) *model.w.all()[k] = a.get<double>(KVWeights::names[k]);
    return model;
}

// ---------------------------------------------------------------- attention weights as text

/// A weight between 0 and 1 as a bar: 0.25 -> "██······" (width 8).
inline std::string weight_bar(double w, i64 width = 30) {
    const i64 n = round_even(w * static_cast<double>(width));
    return repeat("█", n) + repeat("·", width - n);
}
/// A weight as one character, for heatmaps: ' ' for 0, then darker for every fifth: · ░ ▒ ▓ █.
inline const std::vector<std::string> SHADES = {" ", "·", "░", "▒", "▓", "█"};
inline std::string shade(double w) {
    const int last = static_cast<int>(SHADES.size()) - 1;
    return SHADES[std::min(last, static_cast<int>(std::ceil(w * last - 1e-9)))];
}

/// Some new examples, and where the model looks to answer them.
inline void show_examples(const KVModel& model, i64 n = 3, i64 max_pairs = 8, u64 seed = 7) {
    Generator rng(seed);
    const KVBatch batch = make_kv_batch(n, rng, std::min<i64>(4, max_pairs), max_pairs);
    const KVModel::Pass r = model.forward(batch);
    for (i64 b = 0; b < n; ++b) {
        const ArrD p = softmax(r.logits.row(b));
        print("\n  {}", describe(batch, b));
        print("  answer {}, model says {}  (p = {:.2f})", VALUES[batch.answer[b]], VALUES[argmax(p)], max(p));
        for (i64 j = 0; j < max_pairs; ++j) {
            if (!batch.mask(b, j)) continue;
            print("    {}→{}  {} {:.3f}{}", KEYS[batch.keys(b, j)], VALUES[batch.vals(b, j)], weight_bar(r.A(b, j)), r.A(b, j),
                  j == batch.target[b] ? "  ← matching key" : "");
        }
    }
}

}  // namespace attention
