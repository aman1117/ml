/// Give the trained mini-GPT some starting text (a prompt) and let it continue, using the KV cache
/// of generate.hpp.
///
/// This is a character-level language model: it does NOT answer questions. It only predicts "what
/// character comes next" in the style of its training text, so the best prompts look like the start
/// of a sentence from it, e.g. "The keeper" or "Good morning".
///
/// Run (after training with ./run transformer/transformer):
///     ./run transformer/generate                         (interactive: type prompts)
///     ./run transformer/generate --prompt "The keeper"   (one-shot)
///     ./run transformer/generate --prompt "The sea" --temperature 0.5 --top-k 5
///     ./run transformer/generate --benchmark             (time cache vs no cache)
#include "transformer/generate.hpp"

#include <iostream>
#include <random>

#include "common/args.hpp"

using namespace transformer;

namespace {

/// Seconds per generated token.
double time_generation(GPT<float>& model, i64 n, int repeats, bool use_cache) {
    Generator rng(0);
    const double t0 = now();
    for (int r = 0; r < repeats; ++r) generate_ids(model, {0}, n, rng, {.use_cache = use_cache});
    return (now() - t0) / static_cast<double>(repeats * n);
}
void compare(GPT<float>& model, i64 n, int repeats) {
    const double no = time_generation(model, n, repeats, false), yes = time_generation(model, n, repeats, true);
    print("  without KV cache: {:.2f} ms/token   with: {:.2f} ms/token   ({:.1f}x faster)", no * 1e3, yes * 1e3, no / yes);
}
void benchmark(GPT<float>& model) {
    const i64 T = model.config.block_size;
    print("Our trained model (block_size {}), generating {} tokens:", T, T - 1);
    compare(model, T - 1, 5);
    // The speed-up depends on the context length, not on the trained weights, so use random weights
    // for a longer context.
    Config big = model.config;
    big.n_layer = 2, big.n_head = 4, big.d_model = 128, big.block_size = 256;
    GPT<float> long_model(big);
    print("Random-weight model with a longer context (block_size 256, d_model 128), generating 255 tokens:");
    compare(long_model, 255, 1);
    print("Without the cache, token t re-processes all t earlier tokens, so the cost per token\n"
          "grows with t. With it, only the newest token goes through the layers.");
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Continue a prompt with the trained mini-GPT.");
    const std::string path = args.str("--model", repo_path("transformer/model.bin"));
    const std::string prompt = args.str("--prompt", "", "starting text; leave it out for interactive mode");
    const i64 length = args.integer("--length", 300, "characters to generate");
    SampleOptions o;
    o.temperature = args.real("--temperature", o.temperature, "<1 = safer/repetitive, >1 = more random");
    o.top_k = args.integer("--top-k", 0, "only sample from the k most likely characters (0 = all)");
    const i64 seed = args.integer("--seed", -1, "for reproducible output (default: a new one each time)");
    o.use_cache = !args.flag("--no-cache", "recompute everything for each token");
    const bool bench = args.flag("--benchmark", "time cache vs no cache and exit");
    args.done();

    if (!file_exists(path)) {
        print("No model at {}. Train first: ./run transformer/transformer", shown_path(path));
        return 1;
    }
    auto [model, vocab, history] = load_model<float>(path);

    // Always prove the cache is exact before using it (in double, so round-off can't hide a bug).
    GPT<double> precise = load_model<double>(path).model;
    const CacheCheck c = check_cache(precise, vocab.encode("The keeper opened the door and sa"));
    print("KV cache check: {} tokens decoded one at a time with the cache vs one full forward pass: max |logit diff| = {:.1e} ✔", c.T, c.max_diff);
    if (c.max_diff > 1e-9) throw std::logic_error("the KV cache changes the result");
    print("KV cache size at {} tokens: 2 (K,V) × {} layers × {} tokens × {} dims × 4 bytes = {:,} bytes (float)\n", c.T, model.config.n_layer, c.T,
          model.config.d_model, c.cache_bytes / 2);
    if (bench) {
        benchmark(model);
        return 0;
    }

    Generator rng(seed >= 0 ? static_cast<u64>(seed) : std::random_device{}());
    const auto answer = [&, &model = model, &vocab = vocab](const std::string& text) {
        std::vector<std::string> unknown;
        const std::vector<i64> ids = vocab.encode(text, &unknown);
        if (!unknown.empty()) print("(skipping characters never seen in training: {})", unknown);
        if (ids.empty()) print("(the prompt has no characters the model knows)");
        else print("{}{}", text, vocab.decode(generate_ids(model, ids, length, rng, o)));
    };
    if (!prompt.empty()) {
        answer(prompt);
        return 0;
    }
    print("Type the start of some text and press Enter. Empty line or Ctrl+C to quit.\n");
    for (std::string line; std::cout << "prompt> " << std::flush && std::getline(std::cin, line) && !line.empty();) {
        answer(line);
        print();
    }
    print();
}
