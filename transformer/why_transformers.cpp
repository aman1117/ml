/// Why Transformers? A Transformer, a GRU and an RNN learn the same "phone book" task, and the same
/// matrix work is timed token by token and all at once. The experiments are in why_transformers.hpp.
///
///     ./run transformer/why_transformers                (~45 s)
///     ./run transformer/why_transformers --steps 3000   (more training for the RNNs)
///
/// The results are saved to transformer/why_transformers.bin (make_figures.cpp draws them).
#include "transformer/why_transformers.hpp"

#include "common/args.hpp"

using namespace lab;
namespace why = transformer_autograd::why;

namespace {

void print_memory_tables(const why::Results& r) {
    print("\n  Accuracy vs number of entries N it had to remember:");
    std::string head = f("{:>11s}", "N");
    for (i64 n = 1; n <= why::N_MAX; n += 3) head += f("{:>6d}", n);
    print("  {}", head);
    for (const why::ModelResult& m : r.models) {
        std::string row = f("{:>11s}", m.name);
        for (i64 n = 1; n <= why::N_MAX; n += 3) row += f("{:6.0%}", m.accuracy.by_size[n - 1]);
        print("  {}", row);
    }
    print("\n  Accuracy vs distance (query position - position of the entry it asks about):");
    head = f("{:>11s}", "distance");
    for (i64 lo = 1; lo <= why::SEQ_LEN; lo += why::BIN) head += f("{:>7s}", f("{}-{}", lo, lo + why::BIN - 1));
    print("  {}", head);
    for (const why::ModelResult& m : r.models) {
        std::string row = f("{:>11s}", m.name);
        for (const double a : m.accuracy.by_distance) row += f("{:7.0%}", a);
        print("  {}", row);
    }
    const auto [layer, h] = r.lookup.best();
    print(
        "\n  Inside the Transformer: layer {} head {} puts {:.0%} of a query's attention on exactly the entry it asks "
        "about",
        layer, h, r.lookup.on_target(layer, h));
    print("  (averaged over the queries of one example): attention IS a lookup by content.");
    print("  The recurrent nets have no such option: everything must fit in one hidden vector,");
    print("  so their accuracy falls as N grows, wherever the entry sits in the sequence.");
}

void print_speed(const std::vector<why::Timing>& speed) {
    print("\nEXPERIMENT 2: time vs sequence length T (batch 8, d = 128, this CPU)");
    print("  (a) the SAME matmul work: token by token (RNN-style) vs all tokens at once");
    print("  (b) real forward passes: a GRU layer (T sequential steps) vs a 2-layer GPT (2 steps)\n");
    print("  {:>6s} | {:>14s} {:>12s} {:>9s} | {:>10s} {:>8s} {:>13s} {:>16s}", "T", "(a) one by one", "all at once",
          "speed-up", "(b) GRU", "GPT", "GPT µs/token", "attention FLOPs");
    for (const why::Timing& t : speed)
        print("  {:6d} | {:12.2f}ms {:10.2f}ms {:8.1f}x | {:8.1f}ms {:6.1f}ms {:13.2f} {:15.0%}", t.T,
              t.one_by_one * 1e3, t.at_once * 1e3, t.one_by_one / t.at_once, t.gru * 1e3, t.gpt * 1e3,
              t.gpt / static_cast<double>(8 * t.T) * 1e6, t.attention_share);
    print("  (a) Identical arithmetic, but one big matmul keeps every core busy: that is the");
    print("      parallelism a Transformer gets during training and prefill. An RNN can't use");
    print("      it over time, because step t needs h_{t-1}.");
    print("  (b) Honest caveat: on a CPU this small GRU is still faster than the GPT, which does");
    print("      4 (short T) to 15 (T = 2048) times more arithmetic per token (MLP + attention).");
    print("      The GPT's cost per token grows with T because attention is T × T: at T = 6·d = 768");
    print("      attention equals the rest.");
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Two experiments: remembering a phone book, and parallel against sequential work.");
    const i64 steps = args.integer("--steps", 1500, "training steps per model");
    const std::string path = args.str("--save", why::default_path(), "where the results go");
    args.done();

    print("EXPERIMENT 1: associative recall (a tiny phone book)");
    TorchRng g(3);
    const why::Recall example = why::make_batch(1, g, 5);
    std::string tokens, targets;
    for (i64 t = 0; t < 12; ++t) {
        tokens += why::token_name(example.x[t]) + " ";
        targets += (example.y[t] == why::NO_TARGET ? "·" : std::to_string(example.y[t])) + " ";
    }
    print("  example: {}...\n  targets: {}...", tokens, targets);
    print("  {} names, {} numbers, sequences of {} tokens, chance = {:.1%}. Each model: {} steps of 32 sequences.",
          why::N_KEYS, why::N_VALS, why::SEQ_LEN, 1.0 / why::N_VALS, steps);
    print("  Training all three at the same time, one core each (~35 s) ...\n");
    std::fflush(stdout);
    const why::Results r = why::run(steps);
    for (const why::ModelResult& m : r.models)
        print("  {:11s} {:7,} params | final train loss {:.3f} | test accuracy {:6.1%} | {:4.1f} s", m.name, m.params,
              m.loss, m.accuracy.all, m.seconds);
    print_memory_tables(r);
    print_speed(r.speed);
    why::save(path, r);
    print("\nSaved results to {} (used by make_figures.cpp).", shown_path(path));
}
