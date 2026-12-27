/// Watch a trained RNN read text ONE character at a time, in your terminal.
///
/// For every character you see:
///   - the one-hot input x_t,
///   - the memory coming in, h_{t-1},
///   - the two contributions W_xh · x_t ("what I just read") and W_hh · h_{t-1} ("what I remember"),
///   - the new memory h_t = tanh(...),
///   - the model's top-5 guesses for the NEXT character.
///
/// Uses rnn/model.bin if it exists (train it with ./run rnn/rnn), otherwise it trains a quick model
/// first.
///
///     ./run rnn/rnn_step_visual                      (press Enter to go to the next step)
///     ./run rnn/rnn_step_visual --prompt "The light"
#include "common/args.hpp"
#include "common/term.hpp"
#include "rnn/rnn.hpp"

using namespace rnn;

// Colours: cyan = the input character, yellow = the memory, green = results and predictions.

const i64 SHOW = 8;  // how many of the H memory numbers to print

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 72) + "\n");
}
/// Make spaces and newlines visible.
std::string visible(const std::string& c) { return c == " " ? "␣" : c == "\n" ? "\\n" : c; }
/// The name of the memory after step t.
std::string h_name(i64 t) { return t < 0 ? "h_{-1}" : f("h_{}", t); }

/// The first numbers of a vector: [ +0.12  -0.98 ...]
std::string numbers(const ArrD& v) {
    std::string s;
    for (i64 i = 0; i < std::min(SHOW, v.size()); ++i) s += (i ? " " : "") + f("{:+6.2f}", v[i]);
    return "[" + s + (v.size() > SHOW ? " ...]" : "]");
}
/// All numbers as tiny bars, 50 per line: ▁ = -1, ▄▅ ≈ 0, █ = +1.
std::vector<std::string> bars(const ArrD& v) {
    const std::string all = sparkline(v.vec(), -1, 1);
    std::vector<std::string> rows;
    for (i64 i = 0; i < v.size(); i += 50)
        rows.push_back(utf8_sub(all, static_cast<std::size_t>(i), static_cast<std::size_t>(i + 50)));
    return rows;
}

std::pair<RNN, Vocab> get_model() {
    const std::string path = repo_path("rnn/model.bin");
    if (file_exists(path)) {
        print(dim(f("(loaded the trained model from {})\n", shown_path(path))));
        return load_model(path);
    }
    print("No rnn/model.bin yet, so training a quick model first (5000 iterations, a few seconds).");
    print("For a better model run: ./run rnn/rnn\n");
    return train(read_file(repo_path("rnn/input.txt")), {.iters = 5000, .verbose = false});
}

void show_setup(const RNN& model, const std::string& text) {
    const i64 V = model.V, H = model.H;
    const auto shape = [](const ArrD& w) { return shape_str(w.shape()); };
    print("STEP 0: the setup. The RNN has just THREE weight matrices (plus two biases):\n");
    print("   W_xh {:>10}   input  → memory   ({})", shape(model.w.W_xh), cyan("what I just read"));
    print("   W_hh {:>10}   memory → memory   ({})", shape(model.w.W_hh), yellow("what I remember"));
    print("   W_hy {:>10}   memory → output   ({})", shape(model.w.W_hy), green("what I predict next"));
    print("\n   V = {} different characters, H = {} numbers of memory.", V, H);
    print("\n   We will read {} one character at a time.", cyan(repr(text)));
    print("   The memory h starts as {} zeros: the model hasn't read anything yet.", H);
    print(dim(f("   (Only the first {} of the {} memory numbers are printed; the bars show all {}: ▁ = -1, ▄▅ ≈ 0, "
                "█ = +1.)", SHOW, H, H)));
}

/// Read character ix at time step t: print how the old memory h becomes the new one, and return it.
ArrD show_step(const RNN& model, const std::string& c, i64 ix, i64 t, const ArrD& h) {
    print("  1) Input x_{}: a one-hot vector of length {}. All zeros except a 1 at", t, model.V);
    print("     position {}, because {} is character #{} in the vocabulary.\n", cyan(repr(ix)), cyan(repr(c)), ix);

    print("  2) Memory coming in, {}:", h_name(t - 1));
    print("     {}", yellow(numbers(h)));
    for (const std::string& row : bars(h)) print("     {}", yellow(row));
    if (t == 0) print(dim("     (all zeros: nothing has been read yet)"));
    print();

    const ArrD from_x = model.w.W_xh.col(ix), from_h = matmul(model.w.W_hh, h), sum = from_x + from_h + model.w.b_h;
    print("  3) Mix what I just read with what I remember (first numbers shown):\n");
    print("     {:<14} = {}   ← just column {} of W_xh", f("W_xh · x_{}", t), cyan(numbers(from_x)), ix);
    print("     {:<14} = {}   ← the memory's vote", "W_hh · " + h_name(t - 1), yellow(numbers(from_h)));
    print("     {:<14} = {}", "+ b_h", numbers(model.w.b_h));
    print("     {:<14}   {}", "", repeat("─", static_cast<i64>(numbers(sum).size())));
    print("     {:<14} = {}\n", "sum", numbers(sum));

    const ArrD h_new = tanh(sum);
    print("  4) New memory h_{} = tanh(sum): squashed into (-1, 1).", t);
    print("     {}", green(numbers(h_new)));
    for (const std::string& row : bars(h_new)) print("     {}", green(row));
    print(dim(f("     (changed by {:.2f} in total; {:.0%} of the {} numbers are near ±1)\n", norm(h_new - h),
                mean(abs(h_new) > 0.9), model.H)));
    return h_new;
}

/// Print the 5 most likely next characters, given the memory after step t. `next` is the character
/// that really follows (-1: the text ends here); returns its probability.
double show_guesses(const RNN& model, const Vocab& vocab, i64 t, const ArrD& h, i64 next) {
    print("  5) Prediction: p = softmax(W_hy · h_{} + b_y). Top 5 guesses for the NEXT character:\n", t);
    const ArrD p = softmax(model.scores(h));
    std::vector<i64> top = argsort(p);
    std::reverse(top.begin(), top.end());
    top.resize(5);
    for (const i64 i : top) {
        const std::string line = f("     {:>5}  {}  {:6.1%}", "'" + visible(vocab[i]) + "'", bar(p[i], 1, 30, "█", "·"), p[i]);
        print("{}", i == next ? green(line) + "   ← the actual next char in your text" : line);
    }
    if (next < 0) return 1;
    if (std::find(top.begin(), top.end(), next) == top.end())
        print("\n     The actual next char {} got only {:.1%} (not in the top 5).", repr(visible(vocab[next])), p[next]);
    return p[next];
}

void recap(std::size_t n, i64 H) {
    print("RECAP\n");
    print("  * We read {} characters and used the SAME three matrices (W_xh, W_hh, W_hy) at every step.", n);
    print("    Nothing about the weights changed; this is inference, not training.");
    print("  * The only thing that changed was the memory h ({} numbers). It carried what", H);
    print("    the model had read so far from one step to the next.");
    print("  * W_xh · x_t just picks one column of W_xh (that's what a one-hot input does).");
    print("  * Each step: new memory = tanh(what I just read + what I remember + bias),");
    print("    then predict the next character from the new memory.");
    print("\nNext: look at the pictures in README sections 2-5 (./run rnn/make_figures redraws them).");
}

int main(int argc, char** argv) {
    Args args(argc, argv, "Watch the trained RNN read a text one character at a time.");
    std::string prompt = args.str("--prompt", "", "text to read (default \"keep\")");
    if (prompt.empty()) prompt = join(args.positional("text", "same as --prompt"), " ");
    if (prompt.empty()) prompt = "keep";
    args.done();

    const auto [model, vocab] = get_model();
    std::vector<std::string> unknown;
    const std::vector<i64> ids = vocab.encode(prompt, &unknown);
    if (!unknown.empty()) print("(skipping characters never seen in training: {})\n", unknown);
    if (ids.empty()) {
        print("The prompt has no characters the model knows.");
        return 1;
    }
    show_setup(model, vocab.decode(ids));
    next_step();

    ArrD h({model.H});
    bool explained = false;
    for (std::size_t k = 0; k < ids.size(); ++k) {
        const i64 t = static_cast<i64>(k), next = k + 1 < ids.size() ? ids[k + 1] : -1;
        const std::string so_far = vocab.decode({ids.begin(), ids.begin() + t + 1});
        print("STEP {}/{}: read {}   (time step t = {}, text so far: {})\n", k + 1, ids.size(), cyan(repr(vocab[ids[k]])), t,
              cyan(repr(so_far)));
        h = show_step(model, vocab[ids[k]], ids[k], t, h);
        const double p_next = show_guesses(model, vocab, t, h, next);
        if (next < 0) {
            print("\n     End of your text: generate.cpp would now SAMPLE one of these, feed");
            print("     it back in as the next input, and repeat. That's text generation.");
        } else if (p_next < 0.1 && !explained) {
            explained = true;
            print(dim("\n     Why so unsure? In training the memory was almost never empty (it is only"));
            print(dim("     reset at the start of the story), so starting from h = 0 in the middle"));
            print(dim("     of a word confuses it. Give it some context and it does much better:"));
            print(dim("     ./run rnn/rnn_step_visual --prompt \"said the keep\""));
        }
        next_step();
    }
    recap(ids.size(), model.H);
}
