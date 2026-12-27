#pragma once
/// @file
/// THE key insight of this folder: an LSTM/GRU can remember something for a long time; a vanilla RNN
/// cannot. Plus a surprise about initialization.
///
/// Task ("remember the first token"):
///     input : A  x q t q w e ... r  ?         first token = one of 4 signals (A B C D),
///             ^  └─ D random distractors ─┘   then D random distractor tokens, then "?"
///     target: A                               at "?" the model must output the FIRST token.
///
/// Chance accuracy is 1/4 = 25%. The only way to beat it is to carry the first token across D steps,
/// so the learning signal must also travel D steps back:
///     vanilla RNN :  dL/dh_k = product of D Jacobians diag(tanh') W_hhᵀ       -> vanishes
///     LSTM        :  dL/dc_k gets a direct term dL/dc_T ⊙ f_T ⊙ ... ⊙ f_{k+1}  -> survives if f ≈ 1
///     GRU         :  dL/dh_k gets a direct term dL/dh_T ⊙ z_T ⊙ ... ⊙ z_{k+1}  -> survives if z ≈ 1
///
/// Four models are trained for every delay D:
///     RNN               vanilla tanh RNN
///     LSTM (b_f=1)      LSTM with the standard forget-gate bias of 1 (f starts at about 0.73)
///     LSTM (chrono)     LSTM with "chrono" init (Tallec & Ollivier 2018): b_f = log(u) with u random
///                       between 1 and T = D + 1, and b_i = -b_f. So f = sigmoid(b_f) = u / (u + 1)
///                       starts between 0.5 and almost 1: a unit remembers for about u + 1 steps.
///     GRU (chrono)      GRU with the same idea for its keep gate: b_z = log(u)
/// Then we measure how much gradient reaches each earlier step (‖dL/dh_k‖ for the RNN and the GRU,
/// ‖dL/dc_k‖ for the LSTM), relative to the last step.
///
/// long_memory.cpp runs it; make_figures.cpp draws the saved results.

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "common/archive.hpp"
#include "common/parallel.hpp"
#include "common/text.hpp"

namespace lstm_autograd {

using namespace lab;

inline constexpr i64 SIGNALS = 4, DISTRACTORS = 8;
inline constexpr i64 VOCAB = SIGNALS + DISTRACTORS + 1;  // + the query token "?"
inline constexpr i64 QUERY = VOCAB - 1;

enum class Kind { Rnn, Lstm, LstmChrono, GruChrono };
inline constexpr std::array KINDS = {Kind::Rnn, Kind::Lstm, Kind::LstmChrono, Kind::GruChrono};
inline const std::vector<std::string> NAMES = {"RNN", "LSTM (b_f=1)", "LSTM (chrono)", "GRU (chrono)"};
inline bool is_lstm(Kind k) { return k == Kind::Lstm || k == Kind::LstmChrono; }

struct Batch {
    ArrI x;  ///< (B, D + 2): signal, D distractors, "?"
    ArrI y;  ///< (B): the signals
};
inline Batch make_batch(i64 B, i64 D, TorchRng& g) {
    const std::vector<i64> signal = g.randint(0, SIGNALS, static_cast<std::size_t>(B));
    const std::vector<i64> noise = g.randint(SIGNALS, SIGNALS + DISTRACTORS, static_cast<std::size_t>(B * D));
    ArrI x({B, D + 2}, QUERY);
    for (i64 b = 0; b < B; ++b) {
        x(b, 0) = signal[b];
        for (i64 d = 0; d < D; ++d) x(b, d + 1) = noise[b * D + d];
    }
    return {x, ArrI::from(signal)};
}

/// Embedding -> one recurrent layer -> Linear on the LAST hidden state.
class Recall : public Module<float> {
  public:
    Recall(Kind kind, i64 D, i64 hidden = 32, i64 dim = 16)
        : kind(kind), embed(VOCAB, dim), rnn(make_layer(kind, dim, hidden)), head(hidden, SIGNALS) {
        add_child("embed", &embed), add_child("rnn", rnn.get()), add_child("head", &head);
        // The two biases bx + bh are added, so we put the whole bias into bx.
        const auto set_bias = [&](i64 gate, const ArrF& b) {
            rnn->bx.value().set_slice(gate * hidden, b);
            rnn->bh.value().set_slice(gate * hidden, zeros<float>({hidden}));
        };
        const auto chrono = [&] {
            ArrF u({hidden});
            torch_rng().fill_uniform(std::span<float>(u.vec()), 1, static_cast<float>(D + 1));
            return log(u);
        };
        if (kind == Kind::Lstm) {
            set_bias(1, ones<float>({hidden}));  // gate order i, f, g, o
        } else if (kind == Kind::LstmChrono) {
            const ArrF b = chrono();
            set_bias(1, b);   // forget: keep for about e^b steps
            set_bias(0, -b);  // input: write little
        } else if (kind == Kind::GruChrono) {
            set_bias(1, chrono());  // gate order r, z, n; h = (1 - z) n + z h: z ≈ 1 keeps the old h
        }
    }
    /// x (B, D + 2) -> scores (B, 4) from the last step.
    Tensor<float> operator()(const ArrI& x) const {
        Tensor<float> h = nothing(x.dim(0)), c = nothing(x.dim(0));
        for (i64 t = 0; t < x.dim(1); ++t) std::tie(h, c) = rnn->cell(embed(x.col(t)), h, c);
        return head(h);
    }
    /// The memory before the first step: a row of zeros per sequence.
    Tensor<float> nothing(i64 B) const { return Tensor<float>(ArrF({B, rnn->hidden()})); }

    Kind kind;
    Embedding<float> embed;
    std::unique_ptr<Recurrent<float>> rnn;
    Linear<float> head;

  private:
    static std::unique_ptr<Recurrent<float>> make_layer(Kind kind, i64 in, i64 hidden) {
        if (kind == Kind::Rnn) return std::make_unique<RNN<float>>(in, hidden);
        if (kind == Kind::GruChrono) return std::make_unique<GRU<float>>(in, hidden);
        return std::make_unique<LSTM<float>>(in, hidden);
    }
};
/// A fresh model whose initial weights depend only on the seed.
inline std::unique_ptr<Recall> make_model(Kind kind, i64 D, u64 seed) {
    manual_seed(seed);
    return std::make_unique<Recall>(kind, D);
}

/// Train on fresh random batches and stop early once the task is solved (50 batches in a row without
/// a mistake). Returns the number of steps used.
inline i64 train(Recall& model, i64 D, u64 seed, i64 max_steps, i64 batch = 64, double lr = 1e-2) {
    TorchRng g(seed);
    Adam<float> opt(model.parameters(), lr);
    i64 perfect = 0;
    for (i64 step = 1; step <= max_steps; ++step) {
        const Batch b = make_batch(batch, D, g);
        const Tensor<float> scores = model(b.x), loss = cross_entropy(scores, b.y);
        opt.zero_grad();
        loss.backward();
        clip_grad_norm(model.parameters(), 1.0);
        opt.step();
        perfect = argmax(scores.value(), 1) == b.y ? perfect + 1 : 0;
        if (perfect == 50) return step;
    }
    return max_steps;
}

/// Share of n new sequences answered correctly; the same test set for every model.
inline double accuracy(const Recall& model, i64 D, i64 n = 2000) {
    const NoGrad no_grad;
    TorchRng g(12345);
    const Batch b = make_batch(n, D, g);
    return mean(equal(argmax(model(b.x).value(), 1), b.y));
}

/// x itself, but backward() also writes dL/dx into `grad`.
inline Tensor<float> watch(const Tensor<float>& x, ArrF& grad) {
    const auto n = x.node();
    return Tensor<float>(x.value(), "watch", {x}, [n, &grad](const ArrF& g) {
        grad = g;
        n->add_grad(g);
    });
}

/// ‖dL/dstate_k‖ / ‖dL/dstate_last‖ for every step k, where L is the loss at the final "?" and the
/// state is h for the RNN and the GRU, c for the LSTM. The result is indexed by the distance back
/// from the last step. The recurrence is written out here, so that we can watch every state.
///
/// In an LSTM the gradient has two ways back from c_t to c_{t-1}: along the belt (times f), and through
/// h_{t-1} and the gates. belt_only cuts the second one.
inline std::vector<double> gradient_flow(Recall& model, i64 D, bool belt_only = false, i64 n = 256) {
    TorchRng g(777);
    const Batch b = make_batch(n, D, g);
    const Recurrent<float>& r = *model.rnn;
    const i64 H = r.hidden(), steps = D + 2;
    const auto block = [&](const Tensor<float>& a, i64 k) { return a.slice(k * H, (k + 1) * H, 1); };
    Tensor<float> h = model.nothing(n), c = model.nothing(n);
    std::vector<ArrF> grads(static_cast<std::size_t>(steps));
    for (i64 t = 0; t < steps; ++t) {
        const Tensor<float> from_x = linear(model.embed(b.x.col(t)), r.Wx, r.bx);
        const Tensor<float> from_h = linear(belt_only ? h.detach() : h, r.Wh, r.bh);
        if (model.kind == Kind::Rnn) {
            h = watch(tanh(from_x + from_h), grads[t]);
        } else if (is_lstm(model.kind)) {
            const Tensor<float> a = from_x + from_h;  // gates i, f, g, o
            c = watch(sigmoid(block(a, 1)) * c + sigmoid(block(a, 0)) * tanh(block(a, 2)), grads[t]);
            h = sigmoid(block(a, 3)) * tanh(c);
        } else {
            const Tensor<float> reset = sigmoid(block(from_x, 0) + block(from_h, 0));
            const Tensor<float> z = sigmoid(block(from_x, 1) + block(from_h, 1));
            const Tensor<float> candidate = tanh(block(from_x, 2) + reset * block(from_h, 2));
            h = watch((1.0f - z) * candidate + z * h, grads[t]);
        }
    }
    cross_entropy(model.head(h), b.y).backward();
    model.zero_grad();

    std::vector<double> flow;
    for (i64 t = steps - 1; t >= 0; --t)
        flow.push_back(mean(norm(grads[t].as<double>(), 1)));  // average over the sequences
    const double last = flow[0];
    for (double& v : flow) v /= last;
    return flow;
}

// ---------------------------------------------------------------- the experiment

struct Options {
    std::vector<i64> delays = {5, 10, 20, 40, 80}, seeds = {0, 1, 2};
    i64 steps = 800;  ///< at most, per run
    i64 longest() const { return *std::max_element(delays.begin(), delays.end()); }
    friend bool operator==(const Options&, const Options&) = default;
};
struct Results {
    Options options;
    ArrD accuracy, steps;  ///< (model, delay, seed)
    /// Gradient flow of every model at the longest delay, before and after training (first seed).
    std::vector<std::vector<double>> init, trained;
    std::vector<double> belt;  ///< LSTM (b_f=1) before training, along the belt only

    void save(const std::string& path) const {
        Archive a;
        a.put("delays", options.delays), a.put("seeds", options.seeds);
        a.put("max_steps", static_cast<double>(options.steps));
        a.put("accuracy", accuracy), a.put("steps", steps), a.put("belt", belt);
        for (std::size_t k = 0; k < KINDS.size(); ++k)
            a.put(f("init_{}", k), init[k]), a.put(f("trained_{}", k), trained[k]);
        a.save(path);
    }
    static Results load(const std::string& path) {
        const Archive a = Archive::load(path);
        Results r;
        r.options = {a.get<i64>("delays").vec(), a.get<i64>("seeds").vec(), static_cast<i64>(a.number("max_steps"))};
        r.accuracy = a.get<double>("accuracy"), r.steps = a.get<double>("steps"), r.belt = a.get<double>("belt").vec();
        for (std::size_t k = 0; k < KINDS.size(); ++k) {
            r.init.push_back(a.get<double>(f("init_{}", k)).vec());
            r.trained.push_back(a.get<double>(f("trained_{}", k)).vec());
        }
        return r;
    }
};

/// Call job(0), ..., job(n - 1) on 4 threads; each thread takes the next job when it is free.
inline void on_4_threads(i64 n, const std::function<void(i64)>& job) {
    const int before = num_threads();
    set_num_threads(4);
    std::atomic<i64> next{0};
    parallel_for(4, 1, [&](i64, i64) {
        for (i64 k; (k = next++) < n;) job(k);
    });
    set_num_threads(before);
}

/// Train every model for every delay and seed, and print the accuracy table of the README. Returns the
/// first seed's models for the longest delay.
inline std::vector<std::unique_ptr<Recall>> train_all(Results& r) {
    const Options& o = r.options;
    const i64 M = static_cast<i64>(KINDS.size()), S = static_cast<i64>(o.seeds.size());
    r.accuracy = r.steps = ArrD({M, static_cast<i64>(o.delays.size()), S});
    std::vector<std::unique_ptr<Recall>> longest(KINDS.size());

    std::string header = f("{:>8}", "delay D");
    for (const std::string& n : NAMES) header += f(" | {:>13}", n);
    print("test accuracy (2000 fresh sequences){}", S == 1 ? "" : f(", one number per seed {}", o.seeds));
    print("{}\n{}", header, repeat("-", static_cast<long long>(header.size())));
    for (i64 j = 0; j < r.steps.dim(1); ++j) {
        const i64 D = o.delays[j];
        std::vector<std::unique_ptr<Recall>> models;  // built one by one: they share one random generator
        for (const Kind kind : KINDS)
            for (const i64 seed : o.seeds) models.push_back(make_model(kind, D, static_cast<u64>(seed)));
        on_4_threads(M * S, [&](i64 k) {
            const i64 s = k % S;
            const i64 used = train(*models[k], D, static_cast<u64>(o.seeds[s]), o.steps);
            r.steps(k / S, j, s) = static_cast<double>(used);
            r.accuracy(k / S, j, s) = accuracy(*models[k], D);
        });
        std::string row = f("{:>8}", D);
        for (i64 i = 0; i < M; ++i) {
            std::vector<std::string> cell;
            for (i64 s = 0; s < S; ++s) cell.push_back(f("{:4.0%}", r.accuracy(i, j, s)));
            row += f(" | {:>13}", join(cell, " "));
            if (D == o.longest()) longest[i] = std::move(models[i * S]);
        }
        print("{}", row);
        std::fflush(stdout);
    }

    print("\ntraining steps used (seed {}; {} = never solved):", o.seeds[0], o.steps);
    for (i64 i = 0; i < M; ++i) {
        std::vector<std::string> used;
        for (i64 j = 0; j < r.steps.dim(1); ++j) used.push_back(f("D={}: {:>4.0f}", o.delays[j], r.steps(i, j, 0)));
        print("  {:<14} {}", NAMES[i], join(used, "  "));
    }
    return longest;
}

/// Measure how much gradient reaches the early steps at the longest delay, before and after training.
inline void measure_flow(Results& r, const std::vector<std::unique_ptr<Recall>>& trained) {
    const i64 D = r.options.longest();
    print("\nHow much gradient reaches d steps back (delay D={}), relative to the last step:", D);
    print("  RNN: ‖dL/dh_k‖,  LSTM: ‖dL/dc_k‖,  GRU: ‖dL/dh_k‖");
    std::vector<i64> ds;
    std::string head = repeat(" ", 28);
    for (const i64 d : {1, 5, 10, 20, 40, 80})
        if (d <= D + 1) ds.push_back(d), head += f("d={:<8}", d);
    print("{}", rstrip(head));
    const auto show = [&](const std::string& label, const std::vector<double>& flow) {
        std::string line = f("  {:<26}", label);
        for (const i64 d : ds) line += f("{:<10.1e}", flow[d]);
        print("{}", rstrip(line));
    };
    for (std::size_t k = 0; k < KINDS.size(); ++k) {
        const auto fresh = make_model(KINDS[k], D, static_cast<u64>(r.options.seeds[0]));
        r.init.push_back(gradient_flow(*fresh, D));
        show(NAMES[k] + ", init", r.init.back());
        if (KINDS[k] == Kind::Lstm) {
            r.belt = gradient_flow(*fresh, D, true);
            show("  the same, along c only", r.belt);
        }
        r.trained.push_back(gradient_flow(*trained[k], D));
        show(NAMES[k] + ", trained", r.trained.back());
    }
}

/// The whole experiment.
inline Results run(const Options& o) {
    print("Task: first token is one of {} signals, then D random distractors (from {} symbols), then '?'.", SIGNALS,
          DISTRACTORS);
    print(
        "Answer the first token. Chance = {:.0%}. Each model: H=32, Adam, batch 64, up to {} steps "
        "(stops early when solved).\n",
        1.0 / SIGNALS, o.steps);
    Results r;
    r.options = o;
    measure_flow(r, train_all(r));
    return r;
}

}  // namespace lstm_autograd
