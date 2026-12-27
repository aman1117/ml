/// Give the trained RNN some starting text (a prompt) and let it continue.
///
/// This is a character-level language model: it does NOT answer questions. It only predicts "what
/// character comes next" in the style of its training text, so the best prompts look like the
/// beginning of a sentence from it, e.g. "The keeper" or "Good morning".
///
/// How it works:
///   1. Feed the prompt one character at a time to build up the hidden state h (the model "reads"
///      your text).
///   2. Then repeatedly: predict the probabilities of the next character, sample one character, and
///      feed it back in as the next input.
///
/// Run (after training with ./run rnn/rnn):
///     ./run rnn/generate                         (interactive: type prompts)
///     ./run rnn/generate --prompt "The girl"     (one-shot)
///     ./run rnn/generate --prompt "The sea" --temperature 0.5 --length 500
#include <iostream>
#include <random>

#include "common/args.hpp"
#include "rnn/rnn.hpp"

using namespace rnn;

/// Print the prompt and `length` more characters.
void answer(RNN& model, const Vocab& vocab, const std::string& prompt, i64 length, double temperature) {
    std::vector<std::string> unknown;
    const std::vector<i64> ids = vocab.encode(prompt, &unknown);
    if (!unknown.empty()) print("(skipping characters never seen in training: {})", unknown);
    if (ids.empty()) {
        print("(the prompt has no characters the model knows)");
        return;
    }
    // Read all but the last character of the prompt to build up the memory. sample() then takes the
    // last one as its first input and starts predicting.
    ArrD h({model.H});
    for (std::size_t i = 0; i + 1 < ids.size(); ++i) h = model.step(ids[i], h);
    print("{}{}", prompt, vocab.decode(model.sample(h, ids.back(), length, temperature)));
}

int main(int argc, char** argv) {
    Args args(argc, argv, "Continue a prompt with the trained character-level RNN.");
    const std::string path = args.str("--model", repo_path("rnn/model.bin"));
    const bool interactive = !args.given("--prompt");
    const std::string prompt = args.str("--prompt", "", "starting text; leave it out for interactive mode");
    const i64 length = args.integer("--length", 300, "characters to generate");
    const double temperature = args.real("--temperature", 0.8, "<1 = safer/repetitive, >1 = more random");
    const i64 seed = args.integer("--seed", -1, "for reproducible output (default: a new one each time)");
    args.done();

    if (!file_exists(path)) {
        print("No model at {}. Train first: ./run rnn/rnn", shown_path(path));
        return 1;
    }
    auto [model, vocab] = load_model(path);
    model.rng = Generator(seed >= 0 ? static_cast<u64>(seed) : std::random_device{}());

    if (!interactive) {
        answer(model, vocab, prompt, length, temperature);
        return 0;
    }
    print("Type the start of some text and press Enter. Empty line or Ctrl+C to quit.\n");
    for (std::string line; std::cout << "prompt> " << std::flush && std::getline(std::cin, line);) {
        if (line.empty()) return 0;
        answer(model, vocab, line, length, temperature);
        print();
    }
    print();
}
