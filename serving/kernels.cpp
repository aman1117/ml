/// The serving tricks at the level of the CPU (kernels.hpp), measured on a model that is too big for
/// the caches: 53 million random weights, 211 MB as float.
///
///   1. A decoder whose KV cache is allocated once, checked against a full recompute (double, every
///      position) and token for token against ../transformer/generate.hpp.
///   2. bf16 weights, and an int8 product with integer activations and 32-bit sums: the error on
///      held-out text next to the weight-only int8 of quantize.hpp.
///   3. The speed of one decode step in each format: fewer bytes per weight are only faster with a
///      kernel that never writes them back to memory as floats.
///   4. Element-wise operations one after the other against one fused loop.
///   5. Decode throughput against batch size: the step time barely moves while the batch is small
///      (memory-bound: the weights are read once per step whatever the batch is), then it grows with
///      the batch (compute-bound).
///
///     ./run serving/kernels                                       (~10 s)
///     ./run serving/kernels --d-model 512 --max-batch 64          (a smaller model)
#include "serving/kernels.hpp"

#include "common/args.hpp"

using namespace serving;

namespace {

/// Prefill of one token plus decode steps must give the same logits as one full forward pass.
double check_cache(GPT<double>& model) {
    const i64 B = 3, T = model.config.block_size;
    const ArrI idx({B, T}, TorchRng(0).randint(0, model.config.vocab_size, static_cast<std::size_t>(B * T)));
    const ArrD full = model.forward(idx);  // (B, T, V): every position at once
    BatchCache<double> cache(model, B);
    double worst = max_abs_diff(batch_prefill(model, idx.slice(0, 1, 1), cache), full.slice(0, 1, 1).reshape({B, -1}));
    for (i64 t = 1; t < T; ++t)
        worst = std::max(worst, max_abs_diff(batch_decode(model, idx.col(t).vec(), cache),
                                             full.slice(t, t + 1, 1).reshape({B, -1})));
    return worst;
}

void decode_loop(const Vocab& vocab) {
    GPT<double> model = get_model<double>(false).model;
    const i64 T = model.config.block_size;
    print("\n== 1. A decoder with a KV cache that is allocated once ==");
    const double diff = check_cache(model);
    print("  prefill(1 token) + {} decode steps vs one full forward, 3 sequences, double: max |logit diff| = {:.1e}",
          T - 1, diff);
    if (diff > 1e-10) throw std::logic_error("the KV cache changes the result");
    for (const std::string prompt : {"The keeper", "One winter night"}) {
        const std::vector<i64> ids = vocab.encode(prompt);
        Generator rng(0);
        const bool same = generate_greedy(model, ids, 120) == generate_ids(model, ids, 120, rng, {.temperature = 0});
        print("  greedy, 120 tokens (window slides included) from {}: the same as generate.hpp: {}", repr(prompt),
              same);
    }
}

void quality(GPT<float>& model, const Vocab& vocab) {
    print("\n== 2. bf16 and int8 on the trained model: what they cost in quality ==");
    const std::vector<i64> held = heldout_ids(vocab);
    print("  {:42s} {:>13s} {:>13s} {:>11s}", "variant", "held-out loss", "top-1 = fp32", "KL vs fp32");
    const auto row = [&](const std::string& name, GPT<float> variant) {
        const Agreement a = compare_models(model, variant, held);
        print("  {:42s} {:13.4f} {:13.1%} {:11.5f}", name, evaluate(variant, held), a.top1, a.kl);
    };
    row("float", with_kernels<float>(model));
    row("bf16 weights", with_kernels<Bf16>(model));
    row("int8 weights and activations", with_kernels<i8>(model));
    row("int8 weights only, one scale per channel", quantize_model(model, Scheme::Int8Channel));
    row("int8 weights only, one scale per tensor", quantize_model(model, Scheme::Int8Tensor));
    print(
        "  The integer kernel also rounds the ACTIVATIONS (x is int8 too), so its error is larger than\n"
        "  that of weight-only int8.");
}

void speed(GPT<float>& big) {
    const i64 n = big.n_params();
    print("\n== 3. Speed: one decode step, batch 1, 64 cached tokens, random {:.0f}M-param GPT (d = {}, {} layers) ==",
          static_cast<double>(n) / 1e6, big.config.d_model, big.config.n_layer);
    print("  {:44s} {:>10s} {:>14s} {:>10s}", "", "weights", "time", "speed-up");
    double plain = 0;
    const auto row = [&](const std::string& name, double bytes_per_weight, GPT<float>& model) {
        const double t = decode_time(model);
        if (plain == 0) plain = t;
        print("  {:44s} {:7.0f} MB {:7.2f} ms/token {:8.2f}x", name, static_cast<double>(n) * bytes_per_weight / 1e6,
              t * 1e3, plain / t);
    };
    row("float, general matmul", 4, big);
    {
        GPT<float> m = with_kernels<float>(big);
        row("float, streaming kernel", 4, m);
    }
    {
        GPT<float> m = with_kernels<Bf16>(big);
        row("bf16, streaming kernel", 2, m);
    }
    {
        GPT<float> m = with_kernels<i8>(big);
        row("int8, streaming kernel with 32-bit sums", 1, m);
    }
    {
        GPT<float> m = quantize_model(big, Scheme::Int8Channel);
        row("int8, back to float in memory, then matmul", 1, m);
    }
    print(
        "  The general matmul copies the weights into blocks first or runs on one core. The streaming\n"
        "  kernel reads them once, in order, with all cores: then most of the time is reading, and int8\n"
        "  has fewer bytes to read. But small numbers must be widened before they can be multiplied:\n"
        "  int8 is not 4x faster, and for bf16 the widening can cost what the shorter read saves.\n"
        "  Writing the int8 weights back to memory as floats moves MORE bytes, not fewer.");
}

void fusion(const GPT<float>& big) {
    print("\n== 4. Element-wise operations: one after the other, or one fused loop ==");
    Generator rng(0);
    const auto compare = [](const std::string& what, i64 n, double separate, double fused, double diff) {
        print("  {:10s} {:>11,d} numbers: separate {:9.1f} µs, fused {:9.1f} µs ({:.1f}x), max |diff| {:.1e}", what, n,
              separate * 1e6, fused * 1e6, separate / fused, diff);
    };
    // The CPU clock ticks once per microsecond: too coarse for the short loops.
    const auto timed = [](i64 n, const auto& fn) {
        return n < 100000 ? best_time(fn, 200) : best_time(fn, 5, cpu_time);
    };
    for (const i64 n : {4096, 1 << 20, 1 << 24}) {
        const Array<float> x = randn<float>(rng, {n});
        transformer::GELU<float> gelu;
        Array<float> a, b;
        const double separate = timed(n, [&] { a = gelu.forward(x); }), fused = timed(n, [&] { b = fused_gelu(x); });
        compare("GELU", n, separate, fused, max_abs_diff(a, b));
    }
    for (const i64 rows : {4, 1024, 16384}) {
        const Array<float> x = randn<float>(rng, {rows, 1024});
        transformer::LayerNorm<float> norm(1024);
        Array<float> a, b;
        const double separate = timed(rows * 1024, [&] { a = norm.forward(x); }),
                     fused = timed(rows * 1024, [&] { b = fused_layer_norm(norm, x); });
        compare("LayerNorm", rows * 1024, separate, fused, max_abs_diff(a, b));
    }
    GPT<float> m = with_kernels<float>(big);
    const double separate = decode_time(m), fused = decode_time(m, 1, 64, 60, true);
    print("  the whole decode step: separate {:.2f} ms, fused {:.2f} ms ({:.2f}x)", separate * 1e3, fused * 1e3,
          separate / fused);
}

void throughput(const GPT<float>& big, i64 max_batch) {
    std::vector<i64> batches;
    for (i64 b = 1; b <= max_batch; b *= 2) batches.push_back(b);
    const ThroughputCurve c = throughput_curve(big, batches);
    const double mb = 4 * static_cast<double>(c.n_params) / 1e6;
    print("\n== 5. Batched decode throughput vs batch size (the same {:.0f}M-param model, float, streaming kernel) ==",
          static_cast<double>(c.n_params) / 1e6);
    for (const auto& r : c.rows)
        print("  batch {:4d}: {:7.2f} ms/step -> {:9,.0f} tokens/s", r.batch, r.step_s * 1e3, r.tokens_per_s());
    print(
        "  batch 1 -> {}: {}x the tokens per step for {:.1f}x the time. At small batch every step re-reads {:.0f} MB\n"
        "  of weights for very little arithmetic (memory-bound); at large batch the arithmetic dominates "
        "(compute-bound).",
        c.rows.back().batch, c.rows.back().batch, c.rows.back().step_s / c.rows[0].step_s, mb);
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Kernels for decoding: streaming products, bf16, int8, fused loops, batch throughput.");
    const i64 d_model = args.integer("--d-model", 1024, "width of the big random model");
    const i64 n_layer = args.integer("--n-layer", 4);
    const i64 max_batch = args.integer("--max-batch", 256, "largest batch of section 5");
    args.done();
    auto [model, vocab, version] = get_model();
    decode_loop(vocab);
    quality(model, vocab);
    GPT<float> big = big_model(d_model, n_layer);
    speed(big);
    fusion(big);
    throughput(big, max_batch);
}
