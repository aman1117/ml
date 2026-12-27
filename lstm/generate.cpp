/// Give the trained LSTM (or GRU) some starting text (a prompt) and let it continue.
///
/// This is a character-level language model: it does NOT answer questions. It only predicts "what
/// character comes next" in the style of its training text (../rnn/input.txt), so the best prompts
/// look like the beginning of a sentence from it, e.g. "The keeper" or "Good morning".
///
/// How it works (same as ../rnn/generate.cpp, but the memory is (h, c) for an LSTM):
///   1. Feed the prompt one character at a time to build up the state (the model "reads" your text).
///   2. Then repeatedly: predict the next-character probabilities, sample one character, and feed it
///      back in as the next input.
///
/// Run (after training with ./run lstm/lstm):
///     ./run lstm/generate                        (interactive: type prompts)
///     ./run lstm/generate --prompt "The girl"    (one-shot)
///     ./run lstm/generate --cell gru --prompt "The sea" --temperature 0.5 --length 500
#include <iostream>
#include <random>

#include "common/args.hpp"
#include "lstm/lstm.hpp"

using namespace lstm;

namespace {

struct Options {
    std::string prompt;
    i64 length;
    double temperature;
    i64 seed;  ///< negative: a new one each time
};

/// Print the prompt and `length` characters that continue it.
template <class Cell>
void answer(Trained<Cell>& t, const std::string& prompt, const Options& o) {
    std::vector<std::string> unknown;
    const std::vector<i64> ids = t.vocab.encode(prompt, &unknown);
    if (!unknown.empty()) print("(skipping characters never seen in training: {})", unknown);
    if (ids.empty()) {
        print("(the prompt has no characters the model knows)");
        return;
    }
    // Read all but the last prompt character to build up memory. sample() then takes the last one as
    // its first input and starts predicting.
    typename Cell::State state = t.model.start();
    for (std::size_t k = 0; k + 1 < ids.size(); ++k) state = t.model.step(ids[k], state).state;
    print("{}{}", prompt, t.vocab.decode(sample(t.model, state, ids.back(), o.length, o.temperature)));
}

template <class Cell>
void chat(const std::string& path, const Options& o) {
    Trained<Cell> t = load_model<Cell>(path);
    t.model.rng = Generator(o.seed >= 0 ? static_cast<u64>(o.seed) : std::random_device{}());
    print("(loaded {} with H = {} from {})", std::is_same_v<Cell, LSTM> ? "an LSTM" : "a GRU", t.model.H,
          shown_path(path));
    if (!o.prompt.empty()) {
        answer(t, o.prompt, o);
        return;
    }
    print("Type the start of some text and press Enter. Empty line or Ctrl+C to quit.\n");
    for (std::string line; std::cout << "prompt> " << std::flush && std::getline(std::cin, line) && !line.empty();) {
        answer(t, line, o);
        print();
    }
    print();
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Continue a prompt with the trained LSTM or GRU.");
    const std::string cell = args.choice("--cell", "lstm", {"lstm", "gru"}, "which saved model to load");
    const std::string path = args.str("--model", default_path(cell), "path of a saved model (overrides --cell)");
    Options o;
    o.prompt = args.str("--prompt", "", "starting text; leave it out for interactive mode");
    o.length = args.integer("--length", 300, "characters to generate");
    o.temperature = args.real("--temperature", 0.8, "<1 = safer/repetitive, >1 = more random");
    o.seed = args.integer("--seed", -1, "for reproducible output (default: a new one each time)");
    args.done();

    if (!file_exists(path)) {
        print("No model at {}. Train first: ./run lstm/lstm{}", shown_path(path), cell == "lstm" ? "" : " --cell gru");
        return 1;
    }
    if (saved_cell(path) == LSTM::name) chat<LSTM>(path, o);
    else chat<GRU>(path, o);
}
