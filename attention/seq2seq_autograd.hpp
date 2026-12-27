#pragma once
/// @file
/// Seq2seq (GRU encoder-decoder) WITH and WITHOUT attention, on the autograd engine (../autograd/).
///
/// The model (README sections 1 and 3):
///     encoder:   h_1..h_S  = BiGRU(embed(x_1..x_S))           (B, S, 2H)  one vector PER input char
///     summary:   c         = [h_fwd_last ; h_bwd_last]          (B, 2H)     the whole input in ONE vector
///     decoder:   s_0 = tanh(W_b c),  s_t = GRU(embed(y_{t-1}), s_{t-1})     (B, D)
///     context:   none:      c_t = c                             the same fixed vector at every step
///                attention: c_t = Σ_j α_tj h_j,  α_t = softmax_j(score(s_t, h_j))   (masked at <pad>)
///                  dot:      score = (s_t W_q) · (h_j W_k) / √d_a           (Luong "general", scaled)
///                  additive: score = vᵀ tanh(s_t W_q + h_j W_k)             (Bahdanau)
///     output:    p(y_t) = softmax(W_o tanh(W_c [s_t ; c_t]))
///
/// The only difference between "none" and attention is c_t: fixed vs. recomputed for every output
/// character. Training uses teacher forcing (the decoder reads the TRUE previous char), so all T
/// decoder inputs are known in advance: one call computes the whole output, and the attention of
/// all steps runs in parallel. Inference is greedy: feed back the most likely char.
///
/// seq2seq_autograd.cpp trains it on dates, bottleneck.cpp on reversed digit strings.

#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <set>

#include "attention/gru.hpp"
#include "attention/tasks.hpp"
#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "common/archive.hpp"
#include "common/check.hpp"
#include "common/json.hpp"

namespace attention_autograd {

using namespace lab;
using attention::Batch;
using attention::Example;

// ---------------------------------------------------------------- the model

class Seq2Seq : public Module<float> {
  public:
    /// attention: "dot", "additive" or "none".
    Seq2Seq(i64 vocab_size, const std::string& attention, i64 emb = 32, i64 hidden = 64, i64 attn_dim = 64)
        : embed(vocab_size, emb, attention::PAD), forwards(emb, hidden), backwards(emb, hidden), bridge(2 * hidden, 2 * hidden),
          decoder(emb, 2 * hidden), W_q(2 * hidden, attn_dim, false), W_k(2 * hidden, attn_dim, false), v(attn_dim, 1, false),
          combine(4 * hidden, 2 * hidden), out(2 * hidden, vocab_size), attention_(attention) {
        if (attention != "dot" && attention != "additive" && attention != "none") throw std::invalid_argument("unknown attention " + attention);
        // The no-attention model keeps (but never uses) W_q, W_k, v, so both models have exactly
        // the same parameters and the comparison is only about c_t.
        add_child("embed", &embed), add_child("forwards", &forwards), add_child("backwards", &backwards), add_child("bridge", &bridge);
        add_child("decoder", &decoder), add_child("W_q", &W_q), add_child("W_k", &W_k), add_child("v", &v);
        add_child("combine", &combine), add_child("out", &out);
    }

    struct Encoded {
        Tensor<float> h;  ///< (B, S, 2H) one vector per input char
        Tensor<float> c;  ///< (B, 2H) the summary: last forward state ; last backward state
        Mask pad;         ///< (B, 1, S) 1 = <pad>
    };
    Encoded encode(const ArrI& src, const std::vector<i64>& src_len) const {
        const Tensor<float> x = embed(src);
        const auto fwd = forwards(x, {}, src_len), bwd = backwards(x, {}, src_len, true);  // bwd starts at the real last char
        return {concat<float>({fwd.all, bwd.all}, 2), concat<float>({fwd.last, bwd.last}, 1),
                equal(src, attention::PAD).reshape({src.dim(0), 1, src.dim(1)})};
    }
    Tensor<float> first_state(const Encoded& in) const { return tanh(bridge(in.c)); }

    struct Context {
        Tensor<float> c_t;    ///< (B, T, 2H)
        Tensor<float> alpha;  ///< (B, T, S) attention weights, each row sums to 1
    };
    /// s (B, T, D): decoder states = queries. in.h (B, S, 2H): keys AND values.
    Context attend(const Tensor<float>& s, const Encoded& in) const {
        const Tensor<float> q = W_q(s), k = W_k(in.h);  // (B, T, A), (B, S, A)
        const i64 B = q.dim(0), T = q.dim(1), S = k.dim(1), A = q.dim(2);
        Tensor<float> scores;  // (B, T, S)
        if (attention_ == "dot") {
            scores = matmul(q, k.t()) / std::sqrt(static_cast<float>(A));
        } else {  // additive: v · tanh(q + k) for every (output step, input char) pair
            scores = v(tanh(q.reshape({B, T, 1, A}) + k.reshape({B, 1, S, A}))).reshape({B, T, S});
        }
        scores = masked_fill(scores, in.pad, -std::numeric_limits<float>::infinity());  // never attend to <pad>
        const Tensor<float> alpha = softmax(scores);
        return {matmul(alpha, in.h), alpha};  // the weighted sum of the VALUES h_j
    }

    struct Decoded {
        Tensor<float> logits;  ///< (B, T, V)
        Tensor<float> s;       ///< (B, D) the state after the last step
        ArrF alpha;            ///< (B, T, S); empty without attention
    };
    /// Run the decoder over y_prev (B, T) from state s.
    Decoded decode(const ArrI& y_prev, const Tensor<float>& s, const Encoded& in) const {
        const auto states = decoder(embed(y_prev), s);  // (B, T, D)
        Context ctx;
        if (attention_ == "none") {  // the bottleneck: the same c at every step
            const std::vector<Tensor<float>> copies(static_cast<std::size_t>(y_prev.dim(1)), in.c);
            ctx.c_t = stack(copies, 1);
        } else {
            ctx = attend(states.all, in);
        }
        const Tensor<float> logits = out(tanh(combine(concat<float>({states.all, ctx.c_t}, 2))));
        return {logits, states.last, ctx.alpha.defined() ? ctx.alpha.value() : ArrF()};
    }

    /// Teacher forcing: all decoder inputs are known. Returns the logits (B, T, V).
    Tensor<float> operator()(const Batch& b) const {
        const Encoded in = encode(b.src, b.src_len);
        return decode(b.dec_in, first_state(in), in).logits;
    }

    struct Written {
        ArrI ids;    ///< (B, T)
        ArrF alpha;  ///< (B, T, S); empty without attention
    };
    /// Generate one char at a time, feeding back the most likely one, until every row has an <eos>.
    Written greedy(const ArrI& src, const std::vector<i64>& src_len, i64 max_len) const {
        const NoGrad no_grad;
        const Encoded in = encode(src, src_len);
        Tensor<float> s = first_state(in);
        ArrI y({src.dim(0), 1}, attention::SOS);
        Mask done(y.shape());
        std::vector<ArrI> ids;
        std::vector<ArrF> alphas;
        while (static_cast<i64>(ids.size()) < max_len && !all(done)) {
            const Decoded step = decode(y, s, in);
            s = step.s;
            y = argmax(step.logits.value(), -1);  // (B, 1)
            ids.push_back(y);
            if (!step.alpha.empty()) alphas.push_back(step.alpha);
            for (i64 b = 0; b < y.size(); ++b) done[b] |= y[b] == attention::EOS;
        }
        return {concat(ids, 1), concat(alphas, 1)};
    }

    Embedding<float> embed;                ///< shared by both sides
    PackedGRU<float> forwards, backwards;  ///< the encoder: H numbers per direction
    Linear<float> bridge;                  ///< from the summary to the first decoder state
    PackedGRU<float> decoder;              ///< its state has D = 2H numbers
    Linear<float> W_q;                     ///< query = what the decoder needs now
    Linear<float> W_k;                     ///< key = what each input char offers
    Linear<float> v;                       ///< only used by additive attention
    Linear<float> combine, out;

  private:
    std::string attention_;
};

// ---------------------------------------------------------------- multi-head attention

/// Several attentions side by side: project Q, K and V, cut the vectors into n_head parts, let each
/// part attend on its own, put the results next to each other and project them once more. With one
/// head and identity projections this is scaled dot-product attention.
template <class T> class MultiheadAttention : public Module<T> {
  public:
    MultiheadAttention(i64 d, i64 n_head, bool bias = true)
        : W_q(d, d, bias), W_k(d, d, bias), W_v(d, d, bias), W_o(d, d, bias), n_head_(n_head) {
        if (d % n_head != 0) throw std::invalid_argument("d must be divisible by n_head");
        this->add_child("W_q", &W_q), this->add_child("W_k", &W_k), this->add_child("W_v", &W_v), this->add_child("W_o", &W_o);
    }
    struct Output {
        Tensor<T> out;     ///< (B, n, d)
        Array<T> weights;  ///< (B, n, m) the average over the heads
    };
    /// Q (B, n, d), K and V (B, m, d). key_padding_mask (B, m), if given: 1 = IGNORE this key. That
    /// is the opposite of the masks of attention(), on purpose: PyTorch's layer has the same trap.
    Output operator()(const Tensor<T>& Q, const Tensor<T>& K, const Tensor<T>& V, const Mask& key_padding_mask = {}) const {
        const i64 B = Q.dim(0), n = Q.dim(1), d = Q.dim(2), m = K.dim(1);
        const auto split = [&](const Tensor<T>& x) {  // (B, n, d) -> (B, heads, n, d / heads)
            return x.reshape({B, x.dim(1), n_head_, d / n_head_}).swapaxes(1, 2);
        };
        const Mask look = key_padding_mask.empty() ? Mask({B, 1, 1, m}, 1) : equal(key_padding_mask, 0).reshape({B, 1, 1, m});
        Array<T> A;  // (B, heads, n, m)
        const Tensor<T> y = lab::attention(split(W_q(Q)), split(W_k(K)), split(W_v(V)), {.mask = &look}, &A);
        return {W_o(y.swapaxes(1, 2).reshape({B, n, d})), mean(A, 1)};
    }
    Linear<T> W_q, W_k, W_v, W_o;

  private:
    i64 n_head_;
};

// ---------------------------------------------------------------- training

using Sampler = std::function<std::vector<Example>(i64 n, Generator& rng)>;
struct Task {
    Vocab vocab;
    Sampler sample;  ///< n random training examples
    i64 max_len;     ///< longest output, <eos> included
};
inline const Task& task(std::string_view name) {
    static const Task dates{attention::DATE_VOCAB, [](i64 n, Generator& rng) { return attention::sample_dates(n, rng); }, 11};
    static const Task reverse{attention::DIGIT_VOCAB, [](i64 n, Generator& rng) { return attention::sample_reverse(n, rng); }, 41};
    if (name != "dates" && name != "reverse") throw std::invalid_argument("unknown task " + std::string(name));
    return name == "dates" ? dates : reverse;
}

/// Everything needed to train a model, or to build it again before loading its weights.
struct Config {
    std::string task = "dates", attention = "dot";
    i64 steps = 800, batch = 64;
    double lr = 3e-3;
    i64 emb = 32, hidden = 64;
    u64 seed = 0;
};
/// A model sits behind a pointer because its parts are found by address: it must not move.
using ModelPtr = std::unique_ptr<Seq2Seq>;
inline ModelPtr make_model(const Config& c) {
    return std::make_unique<Seq2Seq>(task(c.task).vocab.size(), c.attention, c.emb, c.hidden);
}

struct Evaluation {
    double accuracy;                   ///< share of the outputs that equal the target exactly
    std::vector<std::string> outputs;  ///< what the model wrote
};
inline Evaluation exact_match(const Seq2Seq& model, const std::vector<Example>& examples, const Task& t, std::size_t batch = 500) {
    Evaluation r{0, {}};
    for (std::size_t i = 0; i < examples.size(); i += batch) {
        const Batch b = make_batch(std::span(examples).subspan(i, std::min(batch, examples.size() - i)), t.vocab);
        const ArrI ids = model.greedy(b.src, b.src_len, t.max_len).ids;
        for (i64 k = 0; k < ids.dim(0); ++k) r.outputs.push_back(attention::read_ids(t.vocab, ids.row(k).vec()));
    }
    for (std::size_t i = 0; i < examples.size(); ++i) r.accuracy += r.outputs[i] == examples[i].target;
    r.accuracy /= static_cast<double>(examples.size());
    return r;
}

struct TrainOptions {
    std::vector<Example> test = {};  ///< measure exact match on these; none: don't measure
    i64 eval_every = 100;
    bool verbose = true;
    Sampler sample = {};  ///< other training data than the task's own (exercise 5)
};
struct Record {
    double loss;                     ///< of this step's batch
    std::optional<double> accuracy;  ///< exact match on the test examples, if this step measured it
};
struct Trained {
    ModelPtr model;
    std::vector<Record> history;  ///< history[i] belongs to step i + 1
};
/// Train on fresh random examples every step.
inline Trained train(const Config& c, const TrainOptions& o = {}) {
    set_num_threads(std::min(4, num_threads()));  // small models: more threads only add overhead
    const Task& t = task(c.task);
    const Sampler& sample = o.sample ? o.sample : t.sample;
    manual_seed(c.seed);
    Generator rng(c.seed);
    Trained r{make_model(c), {}};
    const Seq2Seq& model = *r.model;
    Adam<float> optimizer(model.parameters(), c.lr);
    const double t0 = now();
    for (i64 step = 1; step <= c.steps; ++step) {
        // Cosine learning-rate decay: big steps early, tiny careful steps at the end.
        const double done = static_cast<double>(step - 1) / static_cast<double>(c.steps);
        optimizer.set_lr(c.lr * 0.5 * (1 + std::cos(std::numbers::pi * done)));

        const Batch b = make_batch(sample(c.batch, rng), t.vocab);
        const Tensor<float> loss = cross_entropy(model(b), b.dec_out, attention::PAD);  // no loss on padding positions
        optimizer.zero_grad();
        loss.backward();
        model.embed.clear_padding_grad();  // the vector of <pad> stays 0
        clip_grad_norm(model.parameters(), 1.0);
        optimizer.step();
        r.history.push_back({loss.item(), {}});

        if (o.test.empty() || (step % o.eval_every != 0 && step != c.steps)) continue;
        const double accuracy = exact_match(model, o.test, t).accuracy;
        r.history.back().accuracy = accuracy;
        if (o.verbose)
            print("step {:5d} | loss {:.3f} | test exact match {:6.1%} | {:5.1f} s", step, loss.item(), accuracy, now() - t0);
    }
    return r;
}

// ---------------------------------------------------------------- saved models, the date model

inline void save_model(const std::string& path, const Seq2Seq& model, const Config& c) {
    Archive a;
    a.put_text("config", Json::object({{"task", c.task}, {"attention", c.attention}, {"emb", c.emb}, {"hidden", c.hidden}}).dump());
    model.save(a);
    a.save(path);
}
inline ModelPtr load_model(const std::string& path) {
    const Archive a = Archive::load(path);
    const Json j = Json::parse(a.text("config"));
    ModelPtr model = make_model({.task = j["task"].str(), .attention = j["attention"].str(),
                                 .emb = j["emb"].integer(), .hidden = j["hidden"].integer()});
    model->load(a);
    return model;
}

inline std::string date_model_path() { return repo_path("attention/date_model.bin"); }

/// The saved date model, or (if there is none yet) a freshly trained and saved one.
inline ModelPtr load_or_train_date_model() {
    const std::string path = date_model_path();
    if (file_exists(path)) return load_model(path);
    print("No {} yet, so training one first (same settings as seq2seq_autograd.cpp)...", shown_path(path));
    ModelPtr model = train({}, {.verbose = false}).model;
    save_model(path, *model, {});
    print("saved {}\n", shown_path(path));
    return model;
}

struct Translation {
    std::string text;
    ArrF alpha;  ///< (characters written + 1 for <eos>, S) attention weights
};
/// Translate one date with an attention model.
inline Translation translate_date(const Seq2Seq& model, const std::string& text) {
    const Task& t = task("dates");
    const Example only[] = {{text, ""}};
    const Batch b = make_batch(only, t.vocab);
    const Seq2Seq::Written w = model.greedy(b.src, b.src_len, t.max_len);
    const std::string out = attention::read_ids(t.vocab, w.ids.vec());
    return {out, w.alpha.row(0).slice(0, static_cast<i64>(out.size()) + 1)};
}

/// n DIFFERENT test examples, all on days that never appear in training.
inline std::vector<Example> date_test_set(std::size_t n = 1000, u64 seed = 1) {
    Generator rng(seed);
    std::vector<Example> out;
    std::set<std::string> seen;
    for (Example& e : attention::sample_dates(static_cast<i64>(2 * n), rng, attention::Split::test))
        if (out.size() < n && seen.insert(e.input).second) out.push_back(std::move(e));
    return out;
}

}  // namespace attention_autograd
