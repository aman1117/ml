/// Give the trained mini-LLaMA a prompt and let it continue, using the sliding KV cache of generate.hpp.
///
/// Every start proves that the cache is exact: inside the window it equals a full forward pass, beyond the
/// window it equals sliding-window attention. Then it prints the KV-cache memory for our model (MHA, GQA
/// and MQA) and for real models, from their published configurations, and the arithmetic per token.
/// --benchmark measures four ways of handling a text that is longer than the training window (sliding
/// cache, full recompute, the GPT's re-prefill, unlimited context) and the time per token.
///
/// Run (trains llama/model.bin first if needed, a few seconds):
///     ./run llama/generate                          # interactive: type prompts
///     ./run llama/generate --prompt "The keeper"    # one-shot
///     ./run llama/generate --prompt "The sea" --temperature 0.5 --top-k 5
///     ./run llama/generate --benchmark              # time cache vs no cache
#include "llama/generate.hpp"

#include <iostream>
#include <random>

#include "common/args.hpp"
#include "common/stats.hpp"

using namespace llama;

namespace {

constexpr double KiB = 1024, GiB = 1024.0 * 1024 * 1024;

void print_memory(const Config& ours) {
    const i64 hs = ours.d_model / ours.n_head, T = ours.block_size;
    print("KV cache of OUR model (float, {}-token window, {} layers, head size {}):", T, ours.n_layer, hs);
    for (const i64 kv : {ours.n_head, ours.n_head / 2, i64{1}}) {
        Config c = ours;
        c.n_kv_head = kv;
        const i64 bytes = kv_bytes_per_token(c, 4);
        print("  {} n_kv_head={}: 2 × {} × {} × {} × 4 B = {:5,d} B/token, {:4.0f} KiB for the full window{}", kv == ours.n_head ? "MHA" : kv == 1 ? "MQA" : "GQA", kv,
              c.n_layer, kv, hs, bytes, static_cast<double>(bytes * T) / KiB, kv == ours.n_kv_head ? "   <- this model" : "");
    }

    print("\nKV cache of real models, fp16 (2 bytes), batch 1:  bytes/token = 2 (K,V) × n_layer × n_kv_head × head_size × 2");
    print("  {:22s}{:>8s}{:>4s}{:>6s}{:>4s}{:>5s}{:>11s}{:>10s}{:>10s}", "model", "params", "L", "heads", "kv", "hs", "KiB/token", "4k ctx", "32k ctx");
    for (const auto& [name, c, window] : REAL_MODELS) {
        const double bytes = static_cast<double>(kv_bytes_per_token(c)), longest = window ? std::min(32768.0, static_cast<double>(window)) : 32768.0;
        print("  {:22s}{:7.2f}B{:4d}{:6d}{:4d}{:5d}{:11.0f}{:8.2f} G{:8.2f} G{}", name, static_cast<double>(param_count_formula(c)) / 1e9, c.n_layer, c.n_head, c.n_kv_head,
              c.d_model / c.n_head, bytes / KiB, bytes * 4096 / GiB, bytes * longest / GiB, window ? f("  (rolling {}-token window)", window) : "");
    }
    print("  Multiply by the batch size: 32 users × 4k tokens of LLaMA-2-7B = 64 GiB of cache,\n"
          "  more than the 13.5 GB of fp16 weights. That is why GQA (8 KV heads) is everywhere.\n");
}

void print_flops(const Config& ours) {
    print("Forward FLOPs per generated token (2 per multiply-add), attending over T tokens:");
    print("  {:22s}{:>7s}{:>12s}{:>12s}{:>11s}{:>9s}", "model", "T", "weights", "attention", "total", "≈ 2N");
    const auto row = [](const std::string& name, const Config& c, i64 T, double unit, const std::string& letter) {
        const Flops x = flops_per_token(c, T);
        print("  {:22s}{:7d}{:9.2f} {}{:10.2f} {}{:9.2f} {}{:7.2f} {}   ({}FLOP)", name, T, x.weights / unit, letter, x.attention / unit, letter, (x.weights + x.attention) / unit, letter,
              2 * static_cast<double>(param_count_formula(c)) / unit, letter, letter);
    };
    row("ours", ours, ours.block_size, 1e6, "M");
    for (int i = 0; i < 2; ++i)
        for (const i64 T : {4096, 32768}) row(REAL_MODELS[i].name, REAL_MODELS[i].config, T, 1e9, "G");
    print("  Attention's share grows with T: the weights cost the same for every token.\n");
}

/// Seconds per generated token.
double time_generation(LLaMA<float>& model, i64 n, int repeats, bool use_cache) {
    Generator rng(0);
    const double t0 = now();
    for (int r = 0; r < repeats; ++r) generate_ids(model, {0}, n, rng, {.use_cache = use_cache});
    return (now() - t0) / static_cast<double>(repeats * n);
}
void compare(LLaMA<float>& model, i64 n, int repeats) {
    const double no = time_generation(model, n, repeats, false), yes = time_generation(model, n, repeats, true);
    print("  without KV cache: {:.2f} ms/token   with: {:.3f} ms/token   ({:.1f}x faster)", no * 1e3, yes * 1e3, no / yes);
}
void benchmark(LLaMA<float>& model) {
    const i64 T = model.config.block_size;
    print("Our trained model (window {}), generating {} tokens (4 windows' worth):", T, 4 * T);
    compare(model, 4 * T, 3);
    Config c;
    c.vocab_size = model.config.vocab_size, c.d_model = 128, c.block_size = 256;
    LLaMA<float> big(c);
    print("Random-weight model with a longer window (256, d_model 128), generating 511 tokens:");
    compare(big, 511, 1);
    // The cost per token stays flat, also after the window is full.
    KVCache<float> cache = prefill(big, {0}).cache;
    std::vector<double> ms;
    for (i64 i = 0; i < 511; ++i) {
        const double t0 = now();
        decode_step(big, i % c.vocab_size, cache);
        ms.push_back((now() - t0) * 1e3);
    }
    print("  per-token decode time, tokens 100-255: {:.3f} ms, tokens 300-511 (window full, sliding): {:.3f} ms",
          median(std::vector<double>(ms.begin() + 100, ms.begin() + 255)), median(std::vector<double>(ms.begin() + 300, ms.end())));
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Continue a prompt with the trained mini-LLaMA and its sliding KV cache.");
    const std::string prompt = args.str("--prompt", "", "starting text; leave it out for interactive mode");
    const i64 length = args.integer("--length", 300, "characters to generate");
    SampleOptions o;
    o.temperature = args.real("--temperature", o.temperature);
    o.top_k = args.integer("--top-k", 0, "sample from the k most likely characters only (0 = all)");
    const i64 seed = args.integer("--seed", -1, "for reproducible output (default: a new one each time)");
    o.use_cache = !args.flag("--no-cache", "recompute the last block_size tokens for every new token");
    const bool bench = args.flag("--benchmark", "compare the context strategies and the times, then exit");
    args.done();
    set_num_threads(std::min(4, num_threads()));

    auto [precise, vocab, history] = trained_model<double>();  // in double, so that round-off can't hide a bug
    const Config c = precise.config;
    const i64 W = c.block_size;
    const std::vector<i64> data = load_text().data;

    std::vector<i64> ids = vocab.encode("The keeper opened the door and sa");
    ids.resize(static_cast<std::size_t>(W));
    const double inside = check_sliding(precise, ids, W).max_diff;
    print("Check 1 (inside the window): {} tokens decoded one at a time with the cache vs one full forward pass: max |logit diff| = {:.1e} ✔", ids.size(), inside);
    const std::vector<i64> long_ids(data.begin(), data.begin() + 200);
    const auto [beyond, cache] = check_sliding(precise, long_ids, W);
    if (inside > 1e-9 || beyond > 1e-9) throw std::logic_error("the KV cache changes the result");
    print("Check 2 (beyond the window): {} tokens through a {}-slot rolling cache, never re-prefilled, vs one forward\n"
          "  pass with a sliding-window mask (token i sees i-{}..i): max |logit diff| = {:.1e} ✔", long_ids.size(), W, W - 1, beyond);
    print("  cache K, V shape (n_layer, n_kv_head, window, head_size) = {}; the newest token (position {}) sits in slot {}\n", shape_str(cache.k.shape()), cache.pos - 1,
          (cache.pos - 1) % W);
    print_memory(c);
    print_flops(c);

    LLaMA<float> model = trained_model<float>().model;
    if (bench) {
        print("Loss per char on the {} targets at position >= {} of the whole text, by context strategy (double):", static_cast<i64>(data.size()) - W, W);
        for (const auto& [name, loss] : context_strategies(precise, data, W)) print("  {:42s} {:.3f}", name, loss);
        print();
        benchmark(model);
        return 0;
    }

    Generator rng(seed >= 0 ? static_cast<u64>(seed) : std::random_device{}());
    const auto answer = [&, &vocab = vocab](const std::string& text) {
        std::vector<std::string> unknown;
        const std::vector<i64> start = vocab.encode(text, &unknown);
        if (!unknown.empty()) print("(skipping characters never seen in training: {})", unknown);
        if (start.empty()) print("(the prompt has no characters the model knows)");
        else print("{}{}", text, vocab.decode(generate_ids(model, start, length, rng, o)));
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
