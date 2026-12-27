#pragma once
/// @file
/// Why Transformers? Two experiments that make the key insight tangible.
///
/// 1. MEMORY: an RNN squeezes the whole past into ONE fixed-size vector, so the more it has to
///    remember, the more it forgets. Attention keeps every past token and LOOKS UP what it needs
///    (query · key = "is this the one?").
///
///    Task: associative recall, a tiny "phone book". There are 16 names (keys) and 8 numbers
///    (values). Each sequence first lists N entries (N = 1..16, random), one token per entry
///    ("name k has number v"), then asks for the number of random listed names, one name per token,
///    until the sequence is 48 tokens long:
///
///        [k3=5] [k11=0] [k7=2] ... [k9=6] | k7? k3? k7? k9? ...
///         └────── N entries ──────┘         targets: 2   5   2   6
///
///    Chance = 1/8 = 12.5%. We train a mini-GPT, a GRU and a vanilla RNN with the same budget (same
///    batches, steps, optimizer; ~120k parameters each) and measure the accuracy against the number
///    of entries N and against the distance between the question and the entry it asks about.
///
/// 2. SPEED: an RNN must process the T tokens one after another (T sequential steps). A Transformer
///    processes all T tokens of a layer at once with big matrix multiplies (n_layer sequential
///    steps), but attention builds a T × T score matrix, so its cost grows like T². We time forward
///    passes over T.
///
/// why_transformers.cpp runs both and prints them; make_figures.cpp draws the saved results.

#include <functional>

#include "common/archive.hpp"
#include "common/check.hpp"
#include "common/parallel.hpp"
#include "transformer/transformer_autograd.hpp"

namespace transformer_autograd::why {

// ---------------------------------------------------------------- experiment 1: memory

constexpr i64 N_KEYS = 16, N_VALS = 8, SEQ_LEN = 48, N_MAX = 16;
constexpr i64 VOCAB = N_KEYS * N_VALS + N_KEYS;  ///< one token per entry (key, value) + one per question (key)
constexpr i64 NO_TARGET = -100;                  ///< cross_entropy() skips these positions
constexpr i64 BIN = 8;                           ///< distances are grouped: 1-8, 9-16, ...

/// "k3=5" for an entry, "k3?" for a question.
inline std::string token_name(i64 t) {
    return t < N_KEYS * N_VALS ? f("k{}={}", t / N_VALS, t % N_VALS) : f("k{}?", t - N_KEYS * N_VALS);
}

/// B phone books with their questions; the arrays are (B, SEQ_LEN).
struct Recall {
    ArrI x;                 ///< tokens
    ArrI y;                 ///< the number asked for, or NO_TARGET at the entries
    ArrI entry;             ///< the position of the entry that a question asks about
    std::vector<i64> size;  ///< the number of entries N of each sequence
};
/// n_entries = 0 draws a random N for every sequence.
inline Recall make_batch(i64 B, TorchRng& g, i64 n_entries = 0) {
    const auto n = static_cast<std::size_t>(B);
    Recall r{ArrI({B, SEQ_LEN}), ArrI({B, SEQ_LEN}), ArrI({B, SEQ_LEN}),
             n_entries ? std::vector<i64>(n, n_entries) : g.randint(1, N_MAX + 1, n)};
    ArrF shuffle({B, N_KEYS}), pick({B, SEQ_LEN});
    g.fill_uniform(shuffle.vec());
    const std::vector<i64> vals = g.randint(0, N_VALS, n * N_KEYS);
    g.fill_uniform(pick.vec());
    for (i64 b = 0; b < B; ++b) {
        const std::vector<i64> keys = argsort(shuffle.row(b));  // sorting random numbers = a random order of the names
        for (i64 t = 0; t < SEQ_LEN; ++t) {
            const bool listing = t < r.size[b];
            const i64 e = listing ? t : static_cast<i64>(pick(b, t) * static_cast<float>(r.size[b]));
            r.entry(b, t) = e;
            r.x(b, t) = listing ? keys[e] * N_VALS + vals[b * N_KEYS + e] : N_KEYS * N_VALS + keys[e];
            r.y(b, t) = listing ? NO_TARGET : vals[b * N_KEYS + e];
        }
    }
    return r;
}

/// Embedding -> GRU or RNN -> Linear, like ../rnn/rnn_autograd.cpp.
template <class Cell> class RecurrentNet : public Module<float> {
  public:
    explicit RecurrentNet(i64 hidden) : embed_(VOCAB, hidden), cell_(hidden, hidden), head_(hidden, N_VALS) {
        add_child("embed", &embed_), add_child("cell", &cell_), add_child("head", &head_);
    }
    Tensor<float> operator()(const ArrI& x) const { return head_(cell_(embed_(x)).all); }

  private:
    Embedding<float> embed_;
    Cell cell_;
    Linear<float> head_;
};

/// The scores of the 8 possible numbers, (B, SEQ_LEN, 8). The GPT scores its whole vocabulary: we
/// let its first 8 outputs stand for the numbers.
template <class Cell> Tensor<float> answer_scores(const RecurrentNet<Cell>& model, const ArrI& x) { return model(x); }
inline Tensor<float> answer_scores(const GPT<float>& model, const ArrI& x) { return model(x).slice(0, N_VALS, -1); }

/// Returns the loss of the last step.
template <class Model> double train(Model& model, i64 steps, i64 batch_size = 32, double lr = 3e-3) {
    TorchRng g(0);  // the same batches for every model
    AdamW<float> opt(model.parameters(), lr, 0.0);
    double last = 0;
    for (i64 step = 0; step < steps; ++step) {
        const Recall b = make_batch(batch_size, g);
        const Tensor<float> loss = cross_entropy(answer_scores(model, b.x), b.y, NO_TARGET);
        opt.zero_grad();
        loss.backward();
        clip_grad_norm(model.parameters(), 1.0);
        opt.step();
        last = loss.item();
    }
    return last;
}

struct Accuracy {
    double all = 0;
    std::vector<double> by_size;      ///< for N = 1, 2, ... N_MAX entries
    std::vector<double> by_distance;  ///< for a distance of 1-8, 9-16, ... tokens
};
template <class Model> Accuracy evaluate(Model& model, i64 sequences = 2000) {
    const NoGrad no_grad;
    model.eval();
    TorchRng g(123);
    const Recall b = make_batch(sequences, g);
    const ArrI guess = argmax(answer_scores(model, b.x).value(), -1);
    struct Count {
        double right = 0, asked = 0;
        void add(bool ok) { right += ok, ++asked; }
        double rate() const { return right / asked; }
    };
    Count all;
    std::vector<Count> by_size(N_MAX), by_distance(SEQ_LEN / BIN);
    for (i64 s = 0; s < sequences; ++s)
        for (i64 t = b.size[s]; t < SEQ_LEN; ++t) {
            const bool ok = guess(s, t) == b.y(s, t);
            all.add(ok), by_size[b.size[s] - 1].add(ok), by_distance[(t - b.entry(s, t) - 1) / BIN].add(ok);
        }
    Accuracy a{all.rate(), {}, {}};
    for (const Count& c : by_size) a.by_size.push_back(c.rate());
    for (const Count& c : by_distance) a.by_distance.push_back(c.rate());
    return a;
}

/// What the attention heads do with one example of 8 entries.
struct Lookup {
    static constexpr i64 ENTRIES = 8;
    ArrF weights;    ///< (layers, heads, SEQ_LEN, SEQ_LEN)
    ArrI tokens;     ///< (SEQ_LEN)
    ArrD on_target;  ///< (layers, heads): the weight that a question puts on the entry it asks about, on average
    /// (layer, head) with the highest on_target.
    std::pair<i64, i64> best() const {
        return {argmax(on_target) / on_target.dim(1), argmax(on_target) % on_target.dim(1)};
    }
};
inline Lookup look_inside(const GPT<float>& model) {
    const NoGrad no_grad;
    TorchRng g(7);
    const Recall b = make_batch(1, g, Lookup::ENTRIES);
    const i64 C = model.config.d_model, nh = model.config.n_head;
    // Walk through the blocks as GPT does, and ask attention() for its weights on the way.
    std::vector<ArrF> layers;
    Tensor<float> x = model.wte(b.x) + model.wpe(arange(SEQ_LEN));
    for (const Block<float>& blk : model.blocks) {
        const Tensor<float> qkv = blk.attn.c_attn(blk.ln_1(x));
        const auto part = [&](i64 i) {
            return qkv.slice(i * C, (i + 1) * C, 2).reshape({1, SEQ_LEN, nh, C / nh}).swapaxes(1, 2);
        };
        ArrF weights;
        attention(part(0), part(1), part(2), {.causal = true}, &weights);
        layers.push_back(weights.row(0));
        x = blk(x);
    }
    Lookup r{stack(layers), b.x.row(0), ArrD({static_cast<i64>(layers.size()), nh})};
    for (std::size_t l = 0; l < layers.size(); ++l)
        for (i64 h = 0; h < nh; ++h)
            for (i64 t = Lookup::ENTRIES; t < SEQ_LEN; ++t)
                r.on_target(l, h) += layers[l](h, t, b.entry(0, t)) / static_cast<double>(SEQ_LEN - Lookup::ENTRIES);
    return r;
}

struct ModelResult {
    std::string name;
    i64 params = 0;
    double loss = 0;  ///< of the last training step
    Accuracy accuracy;
    double seconds = 0;
};

// ---------------------------------------------------------------- experiment 2: speed

struct Timing {
    i64 T = 0;                       ///< sequence length
    double one_by_one = 0, at_once = 0;  ///< seconds for the SAME matmul work, done in two ways
    double gru = 0, gpt = 0;         ///< seconds for a forward pass
    double attention_share = 0;      ///< the part of the GPT's arithmetic that grows like T²
};
/// Seconds for the fastest of a few runs, after one to warm up.
template <class F> double fastest(const F& run, int runs = 3) {
    run();
    double best = std::numeric_limits<double>::infinity();
    for (int k = 0; k < runs; ++k) {
        const double t0 = now();
        run();
        best = std::min(best, now() - t0);
    }
    return best;
}
inline std::vector<Timing> time_forward_passes(const std::vector<i64>& lengths = {64, 128, 256, 512, 1024, 2048},
                                               i64 d = 128, i64 B = 8) {
    const NoGrad no_grad;
    const GRU<float> gru(d, d);
    const GPT<float> gpt({.vocab_size = 64, .n_layer = 2, .n_head = 4, .d_model = d, .block_size = lengths.back()});
    const ArrF W = init_normal<float>({d, 4 * d});
    std::vector<Timing> out;
    for (const i64 T : lengths) {
        const ArrF x = init_normal<float>({B, T, d});
        const ArrI ids({B, T}, torch_rng().randint(0, 64, static_cast<std::size_t>(B * T)));
        Timing r{.T = T};
        // Multiply every token's d numbers by a (d, 4d) matrix. An RNN is forced to do it one token
        // at a time; a Transformer can do all T tokens in one matmul.
        r.one_by_one = fastest([&] {
            for (i64 t = 0; t < T; ++t) matmul(x.slice(t, t + 1, 1).reshape({B, d}), W);
        });
        r.at_once = fastest([&] { matmul(x, W); });
        r.gru = fastest([&] { gru(Tensor<float>(x)); });
        r.gpt = fastest([&] { gpt(ids); });
        // Multiply-adds per layer: the projections and the MLP need 12·d² per token; the scores q·k
        // and the weighted sum of v need 2·T·d per token (for the full T × T matrix).
        const double linear = 12.0 * static_cast<double>(d * d * T), scores = 2.0 * static_cast<double>(T * T * d);
        r.attention_share = scores / (linear + scores);
        out.push_back(r);
    }
    return out;
}

// ---------------------------------------------------------------- both, and the results as a file

struct Results {
    std::vector<ModelResult> models;  ///< Transformer, GRU, RNN
    Lookup lookup;
    std::vector<Timing> speed;
};
/// Run both experiments.
inline Results run(i64 steps = 1500) {
    set_num_threads(std::min(4, num_threads()));
    manual_seed(0);
    GPT<float> gpt({.vocab_size = VOCAB, .n_layer = 2, .n_head = 4, .d_model = 64, .block_size = SEQ_LEN});
    manual_seed(0);
    RecurrentNet<GRU<float>> gru(128);
    manual_seed(0);
    RecurrentNet<RNN<float>> rnn(208);  // a plain RNN has fewer weights per unit: ~the same number in total

    Results r;
    r.models.resize(3);
    const auto measure = [&](std::size_t i, const std::string& name, auto& model) {
        const double t0 = now();
        r.models[i] = {name, model.n_params(), train(model, steps), evaluate(model), 0};
        r.models[i].seconds = now() - t0;
    };
    // The three trainings have nothing to do with each other: give each its own core.
    const std::vector<std::function<void()>> jobs = {[&] { measure(0, "Transformer", gpt); },
                                                     [&] { measure(1, "GRU", gru); }, [&] { measure(2, "RNN", rnn); }};
    parallel_for(3, 1, [&](i64 lo, i64 hi) {
        for (i64 i = lo; i < hi; ++i) jobs[i]();
    });
    r.lookup = look_inside(gpt);
    r.speed = time_forward_passes();
    return r;
}

inline std::string default_path() { return repo_path("transformer/why_transformers.bin"); }

inline void save(const std::string& path, const Results& r) {
    Archive a;
    for (const ModelResult& m : r.models) {
        a.put(m.name + ".summary", ArrD::of({static_cast<double>(m.params), m.loss, m.accuracy.all, m.seconds}));
        a.put(m.name + ".by_size", m.accuracy.by_size), a.put(m.name + ".by_distance", m.accuracy.by_distance);
    }
    a.put("lookup.weights", r.lookup.weights), a.put("lookup.tokens", r.lookup.tokens),
        a.put("lookup.on_target", r.lookup.on_target);
    std::vector<ArrD> rows;
    for (const Timing& t : r.speed)
        rows.push_back(ArrD::of({static_cast<double>(t.T), t.one_by_one, t.at_once, t.gru, t.gpt, t.attention_share}));
    a.put("speed", stack(rows));
    a.save(path);
}
inline Results load(const std::string& path) {
    const Archive a = Archive::load(path);
    Results r;
    for (const char* name : {"Transformer", "GRU", "RNN"}) {
        const ArrD s = a.get<double>(std::string(name) + ".summary");
        r.models.push_back({name,
                            static_cast<i64>(s[0]),
                            s[1],
                            {s[2], a.get<double>(std::string(name) + ".by_size").vec(),
                             a.get<double>(std::string(name) + ".by_distance").vec()},
                            s[3]});
    }
    r.lookup = {a.get<float>("lookup.weights"), a.get<i64>("lookup.tokens"), a.get<double>("lookup.on_target")};
    const ArrD speed = a.get<double>("speed");
    for (i64 i = 0; i < speed.dim(0); ++i)
        r.speed.push_back(
            {static_cast<i64>(speed(i, 0)), speed(i, 1), speed(i, 2), speed(i, 3), speed(i, 4), speed(i, 5)});
    return r;
}

}  // namespace transformer_autograd::why
