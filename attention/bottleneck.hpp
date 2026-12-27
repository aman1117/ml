#pragma once
/// @file
/// THE key experiment of this folder: the encoder-decoder bottleneck.
///
/// Task: reverse a digit string, e.g. "48213" -> "31284", with lengths 5..40. Two models, identical
/// in every way (same parameters, same data, same seed, same number of steps) except for ONE line,
/// the context c_t the decoder sees:
///
///     none       c_t = c  (the encoder's final state: the whole input squeezed into
///                          ONE fixed-size vector, the same for every output step)
///     attention  c_t = Σ_j α_tj h_j  (a fresh weighted mix of ALL encoder states,
///                          recomputed for every output step; scaled dot-product scores, or
///                          Bahdanau additive scores with --attention additive)
///
/// We then measure exact-match accuracy (every digit right) and per-digit accuracy for each input
/// length. Expected: without attention, accuracy collapses as inputs get longer (a fixed vector
/// can't hold 40 digits after a short training run); with attention it stays high, because output
/// step t simply LOOKS AT input position S-1-t.
///
/// bottleneck.cpp runs it and prints the result; make_figures.cpp draws it.

#include "attention/seq2seq_autograd.hpp"

namespace attention_autograd {

inline const std::vector<i64> LENGTHS = {5, 10, 15, 20, 25, 30, 35, 40};

/// What we measure for one model.
struct Outcome {
    std::vector<double> exact, per_digit;           ///< accuracy for each of LENGTHS
    std::vector<double> loss;                       ///< of every training step
    std::vector<double> eval_steps, eval_accuracy;  ///< exact match during training, on mixed lengths
    double seconds = 0;                             ///< training time
};
struct Experiment {
    Outcome none, attn;              ///< without and with attention
    ModelPtr none_model, attn_model;
};

/// Share of output positions that are right (a position the model did not write counts as wrong).
inline double per_digit_accuracy(const std::vector<std::string>& outputs, const std::vector<Example>& examples) {
    double right = 0, total = 0;
    for (std::size_t i = 0; i < examples.size(); ++i) {
        const std::string &out = outputs[i], &want = examples[i].target;
        for (std::size_t k = 0; k < std::min(out.size(), want.size()); ++k) right += out[k] == want[k];
        total += static_cast<double>(want.size());
    }
    return right / total;
}

inline Config bottleneck_config(const std::string& attention, i64 steps = 800, i64 hidden = 64) {
    return {.task = "reverse", .attention = attention, .steps = steps, .hidden = hidden};
}

/// Train one model and test it on n_eval new strings of every length.
inline Outcome measure(const Config& c, ModelPtr& model, i64 n_eval, bool verbose) {
    const double t0 = now();
    Generator monitor(5);  // mixed lengths, for the curves
    Trained trained = train(c, {.test = attention::sample_reverse(300, monitor), .verbose = verbose});
    Outcome r;
    r.seconds = now() - t0;
    model = std::move(trained.model);
    for (const i64 length : LENGTHS) {
        Generator rng(static_cast<u64>(100 + length));
        const std::vector<Example> test = attention::sample_reverse(n_eval, rng, length, length);
        const Evaluation e = exact_match(*model, test, task(c.task));
        r.exact.push_back(e.accuracy), r.per_digit.push_back(per_digit_accuracy(e.outputs, test));
    }
    for (std::size_t i = 0; i < trained.history.size(); ++i) {
        const Record& h = trained.history[i];
        r.loss.push_back(h.loss);
        if (h.accuracy) r.eval_steps.push_back(static_cast<double>(i + 1)), r.eval_accuracy.push_back(*h.accuracy);
    }
    if (verbose) print("    trained + evaluated in {:.0f} s\n", now() - t0);
    return r;
}
inline Experiment run_bottleneck(i64 steps = 800, i64 hidden = 64, const std::string& attention = "dot", i64 n_eval = 200,
                                 bool verbose = true) {
    Experiment x;
    if (verbose) print("--- training WITHOUT attention (fixed vector c), {} steps ---", steps);
    x.none = measure(bottleneck_config("none", steps, hidden), x.none_model, n_eval, verbose);
    if (verbose) print("--- training WITH {} attention (c_t = Σ α_tj h_j), {} steps ---", attention, steps);
    x.attn = measure(bottleneck_config(attention, steps, hidden), x.attn_model, n_eval, verbose);
    return x;
}

// ---------------------------------------------------------------- saving the numbers and both models

inline std::string bottleneck_path() { return repo_path("attention/bottleneck.bin"); }

inline void save_bottleneck(const Experiment& x) {
    Archive a;
    for (const auto& [name, r] : {std::pair("none.", &x.none), std::pair("attn.", &x.attn)}) {
        const std::string prefix = name;
        a.put(prefix + "exact", r->exact), a.put(prefix + "per_digit", r->per_digit), a.put(prefix + "loss", r->loss);
        a.put(prefix + "eval_steps", r->eval_steps), a.put(prefix + "eval_accuracy", r->eval_accuracy);
        a.put(prefix + "seconds", r->seconds);
    }
    x.none_model->save(a, "none_model."), x.attn_model->save(a, "attn_model.");
    a.save(bottleneck_path());
}
/// Reads what save_bottleneck() wrote: always the default settings with dot attention.
inline Experiment load_bottleneck() {
    const Archive a = Archive::load(bottleneck_path());
    const auto outcome = [&a](const std::string& prefix) {
        const auto numbers = [&](const std::string& name) { return a.get<double>(prefix + name).vec(); };
        return Outcome{numbers("exact"),      numbers("per_digit"),     numbers("loss"),
                       numbers("eval_steps"), numbers("eval_accuracy"), a.number(prefix + "seconds")};
    };
    Experiment x{outcome("none."), outcome("attn."), make_model(bottleneck_config("none")), make_model(bottleneck_config("dot"))};
    x.none_model->load(a, "none_model."), x.attn_model->load(a, "attn_model.");
    return x;
}

}  // namespace attention_autograd
