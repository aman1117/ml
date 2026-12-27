/// Watch a trained LSTM read text ONE character at a time, in your terminal.
///
/// For every character you see:
///   - the one-hot input x_t,
///   - the memory coming in: the hidden state h_{t-1} AND the cell state c_{t-1},
///   - the four gates, each a vector of H numbers:
///         f (forget: how much old memory to KEEP)   i (input: how much to WRITE)
///         g (candidate: WHAT to write)              o (output: how much to SHOW)
///     as small bars, with their mean and a one-line interpretation,
///   - the new cell c_t = f⊙c_{t-1} + i⊙g split into its "kept" and "written" parts,
///   - the new hidden state h_t = o⊙tanh(c_t),
///   - the model's top-5 guesses for the NEXT character.
///
/// Uses lstm/model.bin if it exists (train it with ./run lstm/lstm), otherwise trains a quick model
/// first (a few seconds).
///
///     ./run lstm/lstm_step_visual                  (press Enter to go to the next step)
///     ./run lstm/lstm_step_visual --prompt "said the keep"
#include "common/args.hpp"
#include "common/term.hpp"
#include "lstm/lstm.hpp"

using namespace lstm;

namespace {

constexpr i64 SHOW = 8;  // how many of the H numbers to print

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 76) + "\n");
}

/// Make spaces and newlines visible.
std::string visible(const std::string& c) { return c == " " ? "␣" : c == "\n" ? "\\n" : c; }

/// The first numbers of a vector, e.g. [ +0.12  -0.98 ...]
std::string numbers(const ArrD& v) {
    std::vector<std::string> s;
    for (i64 k = 0; k < std::min(SHOW, v.size()); ++k) s.push_back(f("{:+6.2f}", v[k]));
    return "[" + join(s, " ") + (v.size() > SHOW ? " ...]" : "]");
}

/// All numbers as small bars from lo (▁) to hi (█), 50 per row.
std::vector<std::string> bars(const ArrD& v, double lo = -1, double hi = 1) {
    std::vector<std::string> rows;
    for (i64 k = 0; k < v.size(); k += 50) rows.push_back(sparkline(v.slice(k, k + 50).vec(), lo, hi));
    return rows;
}
using Color = std::string (*)(std::string_view);
void print_bars(int indent, Color color, const ArrD& v, double lo = -1, double hi = 1) {
    for (const std::string& row : bars(v, lo, hi)) print("{}{}", repeat(" ", indent), color(row));
}

/// "h_3", or "h_{-1}" for the memory before the first step.
std::string at_time(const std::string& symbol, i64 t) { return t < 0 ? symbol + "_{-1}" : f("{}_{}", symbol, t); }

/// One sentence about a gate vector, in plain words.
std::string describe(char gate, const ArrD& v) {
    const double m = mean(v);
    const i64 high = count_true(v > 0.9), low = count_true(v < 0.1);
    if (gate == 'f') {
        const std::string words = m > 0.9    ? "keeping almost all of the old memory"
                                  : m > 0.65 ? "keeping most of the old memory"
                                  : m > 0.35 ? "keeping about half, erasing about half"
                                             : "erasing most of the old memory";
        return f("forget gate ≈ {:.2f}: {} ({} units keep > 90%, {} erase > 90%)", m, words, high, low);
    }
    if (gate == 'i') {
        const std::string words = m > 0.65   ? "writing a lot of new content"
                                  : m > 0.35 ? "writing a moderate amount"
                                             : "writing very little";
        return f("input gate ≈ {:.2f}: {} ({} units wide open, {} shut)", m, words, high, low);
    }
    if (gate == 'o') {
        const std::string words = m > 0.65   ? "showing most of the memory to the output"
                                  : m > 0.35 ? "showing part of the memory"
                                             : "hiding most of the memory";
        return f("output gate ≈ {:.2f}: {} ({} units open, {} shut)", m, words, high, low);
    }
    return f("candidate g in (-1, 1), mean |g| ≈ {:.2f}: the new content on offer ({} units near ±1)", mean(abs(v)),
             count_true(abs(v) > 0.9));
}

Trained<LSTM> get_model() {
    const std::string path = default_path("lstm");
    if (file_exists(path)) {
        print(dim(f("(loaded the trained LSTM from {})\n", shown_path(path))));
        return load_model<LSTM>(path);
    }
    print("No trained LSTM at lstm/model.bin yet, so training a quick one first (3000 iterations, a few seconds).");
    print("For a better model run: ./run lstm/lstm\n");
    return train<LSTM>(read_file(repo_path("rnn/input.txt")), {.iters = 3000, .verbose = false});
}

void show_setup(const LSTM& model, const std::string& prompt) {
    const auto shape = [](const ArrD& a) { return shape_str(a.shape()); };
    print("STEP 0: the setup. Same five parameters as the vanilla RNN, but W_xh, W_hh and b_h");
    print("are FOUR times taller: one (H, ·) block per gate, stacked in the order i, f, g, o.\n");
    print("   W_xh {:>10}   input  → 4 gates  ({})", shape(model.w.W_xh), cyan("what I just read"));
    print("   W_hh {:>10}   h      → 4 gates  ({})", shape(model.w.W_hh), yellow("what I remember"));
    print("   b_h  {:>10}   bias of the 4 gates (forget part started at 1)", shape(model.w.b_h));
    print("   W_hy {:>10}   h      → output   ({})", shape(model.w.W_hy), green("what I predict next"));
    print("\n   V = {} different characters, H = {} memory units.", model.V, model.H);
    print("   The memory is now TWO vectors: the cell state c (the long-term store, a");
    print("   \"conveyor belt\" that is only scaled and added to) and the hidden state h");
    print("   (what the cell chooses to show: h = o ⊙ tanh(c)).");
    print("\n   We will read {} one character at a time, starting from h = c = 0.", cyan(repr(prompt)));
    print("{}",
          dim(f("   (Only the first {} of the {} numbers are printed; the bars show all {}.\n"
                "    Gates: ▁ = 0 (closed) … █ = 1 (open). h, g: ▁ = -1, ▄▅ ≈ 0, █ = +1. c: ▁ = -5 … █ = +5, clipped.)",
                SHOW, model.H, model.H)));
}

/// Everything that happens when the model reads one character.
void show_step(const LSTM& model, const Vocab& vocab, i64 t, const std::vector<std::string>& prompt,
               const LSTM::State& before, const LSTM::Step& now) {
    const auto& [i, f_gate, g, o, tanh_c] = now.gates;
    const i64 ix = vocab.id(prompt[t]), length = static_cast<i64>(prompt.size());
    const std::string h_before = at_time("h", t - 1), c_before = at_time("c", t - 1),
                      so_far = join({prompt.begin(), prompt.begin() + t + 1}, "");

    print("STEP {}/{}: read {}   (time step t = {}, text so far: {})\n", t + 1, length, cyan(repr(prompt[t])), t,
          cyan(repr(so_far)));
    print("  1) Input x_{}: one-hot, a 1 at position {}. So W_xh · x_{} just picks column {} of W_xh.\n", t,
          cyan(std::to_string(ix)), t, ix);

    print("  2) Memory coming in:   {} {}", h_before, yellow(numbers(before.h)));
    print_bars(27, yellow, before.h);
    print("{}{} {}", repeat(" ", 23), c_before, yellow(numbers(before.c)));
    print_bars(27, yellow, before.c, -5, 5);
    if (t == 0) print(dim("     (all zeros: nothing has been read yet)"));
    print();

    print("  3) The four gates: a = W_xh·x_{} + W_hh·{} + b_h, split into 4 blocks of H:\n", t, h_before);
    for (const auto& [symbol, v] :
         {std::pair{'f', &f_gate}, std::pair{'i', &i}, std::pair{'g', &g}, std::pair{'o', &o}}) {
        print("     {} = {} {}", magenta(std::string(1, symbol)), symbol == 'g' ? "tanh   " : "sigmoid",
              magenta(numbers(*v)));
        print_bars(17, magenta, *v, symbol == 'g' ? -1 : 0, 1);
        print("{}{}", repeat(" ", 17), describe(symbol, *v));
    }
    print();

    const ArrD kept = f_gate * before.c, written = i * g;
    const double size_kept = norm(kept), size_written = norm(written);
    print("  4) New cell state c_{} = f ⊙ {}  +  i ⊙ g   (ADD, don't overwrite):\n", t, c_before);
    print("     {:<16} = {}   size {:5.2f}", "kept    f ⊙ c", yellow(numbers(kept)), size_kept);
    print("     {:<16} = {}   size {:5.2f}", "written i ⊙ g", cyan(numbers(written)), size_written);
    print("     {:<16}   {}", "", repeat("─", static_cast<long long>(numbers(kept).size())));
    print("     {:<16} = {}   size {:5.2f}", f("c_{}", t), green(numbers(now.state.c)), norm(now.state.c));
    print_bars(24, green, now.state.c, -5, 5);
    const double share = size_kept / (size_kept + size_written + 1e-12);
    print(dim(f("     ({:.0%} of the new memory's size is old memory carried over, {:.0%} is newly written.", share,
                1 - share)));
    print(
        dim(f("      The largest |c| is {:.2f}: c is NOT squashed into (-1, 1) like h is.)\n", max(abs(now.state.c)))));

    print("  5) New hidden state h_{} = o ⊙ tanh(c_{}): what the cell shows the world.", t, t);
    print("     {}", green(numbers(now.state.h)));
    print_bars(5, green, now.state.h);
    print();

    print("  6) Prediction: p = softmax(W_hy · h_{} + b_y). Top 5 guesses for the NEXT character:\n", t);
    const ArrD p = softmax(model.scores(now.state));
    std::vector<i64> top = argsort(-p);
    top.resize(5);
    const std::string next = t + 1 < length ? prompt[t + 1] : "";
    bool found = false;
    for (const i64 k : top) {
        const std::string line =
            f("     {:>5}  {}  {:6.1%}", "'" + visible(vocab[k]) + "'", bar(p[k], 1, 30, "█", "·"), p[k]);
        const bool actual = vocab[k] == next;
        found |= actual;
        print("{}", actual ? green(line) + "   ← the actual next char in your text" : line);
    }
    if (next.empty()) {
        print("\n     End of your text: generate.cpp would now SAMPLE one of these, feed");
        print("     it back in as the next input, and repeat. That's text generation.");
    } else if (!found) {
        print("\n     The actual next char {} got only {:.1%} (not in the top 5).", repr(visible(next)),
              p[vocab.id(next)]);
    }
}

void show_recap(std::size_t length) {
    print("RECAP\n");
    print("  * We read {} characters with the SAME weights at every step (inference, not training).", length);
    print("  * Each step the four gates were computed from (x_t, h_{t-1}) in ONE matrix multiply, then split:");
    print("      f = erase (how much old c to keep), i = write (how much of g to add),");
    print("      g = the candidate content,          o = read (how much of c to expose as h).");
    print("  * The cell update c_t = f⊙c_{t-1} + i⊙g is a weighted ADD. Backprop through it");
    print("    multiplies the gradient by f only (no W_hh, no tanh'), so when f ≈ 1 the");
    print("    learning signal travels far back. That is the whole trick (README section 4).");
    print("  * h_t = o⊙tanh(c_t) is a filtered view of the memory; c itself is not squashed.");
    print(
        "\nNext: ./run lstm/long_memory shows an RNN failing and an LSTM succeeding at remembering\n"
        "something 80 steps back. README sections 3-6 have the pictures (./run lstm/make_figures).");
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Watch a trained LSTM read text one character at a time.");
    std::string text = args.str("--prompt", "", "text to read (default \"keep\")");
    const std::vector<std::string> words = args.positional("text", "same as --prompt");
    args.done();
    if (text.empty()) text = words.empty() ? "keep" : join(words, " ");

    const Trained<LSTM> trained = get_model();
    std::vector<std::string> unknown;
    const std::string known = trained.vocab.decode(trained.vocab.encode(text, &unknown));
    if (!unknown.empty()) print("(skipping characters never seen in training: {})\n", unknown);
    if (known.empty()) {
        print("The prompt has no characters the model knows.");
        return 1;
    }
    show_setup(trained.model, known);
    next_step();

    const std::vector<std::string> prompt = utf8_chars(known);
    LSTM::State memory = trained.model.start();
    for (i64 t = 0; t < static_cast<i64>(prompt.size()); ++t) {
        const LSTM::Step now = trained.model.step(trained.vocab.id(prompt[t]), memory);
        show_step(trained.model, trained.vocab, t, prompt, memory, now);
        memory = now.state;
        next_step();
    }
    show_recap(prompt.size());
}
