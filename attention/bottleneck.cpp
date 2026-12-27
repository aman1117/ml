/// Run the bottleneck experiment (bottleneck.hpp): the same seq2seq model without and with attention
/// on reversing digit strings, accuracy against input length.
///
///     ./run attention/bottleneck
///     ./run attention/bottleneck --steps 3000              (train both longer)
///     ./run attention/bottleneck --hidden 128              (a bigger bottleneck vector)
///     ./run attention/bottleneck --attention additive      (Bahdanau scores instead)
#include "attention/bottleneck.hpp"

#include "common/args.hpp"

using namespace attention_autograd;

namespace {

void print_table(const Experiment& x) {
    print("Accuracy vs input length (200 new strings per length)\n");
    print("          |   exact match (all digits right)  |   per-digit accuracy");
    print(" length   |  no attention     with attention  |  no attention   with attention");
    print("----------+-----------------------------------+--------------------------------");
    for (std::size_t i = 0; i < LENGTHS.size(); ++i)
        print("   {:3d}    |    {:6.1%}           {:6.1%}       |    {:6.1%}          {:6.1%}", LENGTHS[i], x.none.exact[i], x.attn.exact[i],
              x.none.per_digit[i], x.attn.per_digit[i]);
}

/// What both models write for one string, with every wrong digit marked.
void show_example(const Experiment& x, i64 length = 30, u64 seed = 3) {
    Generator rng(seed);
    const std::vector<Example> one = attention::sample_reverse(1, rng, length, length);
    const std::string& want = one[0].target;
    print("\nOne length-{} example:", length);
    print("  input           {}", one[0].input);
    print("  target          {}", want);
    for (const auto& [model, label] : {std::pair(x.none_model.get(), "no attention"), std::pair(x.attn_model.get(), "with attention")}) {
        const std::string out = exact_match(*model, one, task("reverse")).outputs[0];
        std::string marks;
        for (std::size_t i = 0; i < want.size(); ++i) marks += i < out.size() && out[i] == want[i] ? ' ' : '^';
        print("  {:<15} {}", label, out);
        print("  {:<15} {}   ({} wrong)", "", marks, count_of(marks, "^"));
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Train the same seq2seq model without and with attention, and compare them on longer and longer inputs.");
    const Config defaults = bottleneck_config("dot");
    const i64 steps = args.integer("--steps", defaults.steps);
    const i64 hidden = args.integer("--hidden", defaults.hidden, "encoder size per direction; the bottleneck vector c has 2x this");
    const std::string attention = args.choice("--attention", defaults.attention, {"dot", "additive"});
    args.done();

    const double t0 = now();
    print("Reverse digit strings of length 5..40. Same model, same data, same {} steps; the bottleneck vector c has {} numbers.\n",
          steps, 2 * hidden);
    const Experiment x = run_bottleneck(steps, hidden, attention);
    print_table(x);
    show_example(x);
    print("\nBoth models have exactly {:,} parameters. Training time: {:.0f} s without vs {:.0f} s with attention.",
          x.none_model->n_params(), x.none.seconds, x.attn.seconds);
    print("Without attention, every digit must survive inside ONE vector; longer input = more to");
    print("cram in = more forgotten. With attention, the decoder re-reads the input at every step.");
    if (steps == defaults.steps && hidden == defaults.hidden && attention == defaults.attention) {
        save_bottleneck(x);
        print("\nSaved the numbers and both models to {} (used by make_figures.cpp).", shown_path(bottleneck_path()));
    }
    print("total time {:.0f} s", now() - t0);
}
