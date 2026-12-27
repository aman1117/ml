/// Number formats and mixed-precision training (precision.hpp): the formats bit by bit, why the
/// weights need an fp32 master copy, the mini-GPT trained with seven recipes
///     fp32 | fp16, no scaling | fp16 + static scaling | fp16 + dynamic scaling
///     | bf16 (fp32 master) | bf16 weights, no master | bf16, no master + stochastic rounding
/// and where its real gradients live.
///
///     ./run distributed/precision
///     ./run distributed/precision --steps 2000
///     ./run distributed/precision --accum 1 --modes fp32,fp16
#include "distributed/precision.hpp"

#include <numbers>

#include "common/args.hpp"
#include "common/stats.hpp"

using namespace distributed;

namespace {

void show_formats() {
    print("1. The formats: value = (-1)^s · 1.m · 2^(e - bias)\n");
    print("  {:9s} {:>4s} {:>9s} {:>10s} {:>11s} {:>11s} {:>13s} {:>6s}",
          "format", "bits", "s|exp|man", "max", "min normal", "min subnorm", "eps (1→next)", "digits");
    for (const Format& x : FORMATS)
        print("  {:9s} {:4d} {:>9s} {:10.3g} {:11.3g} {:11.3g} {:13.3g} {:6.1f}", x.name, x.bits(), f("1|{}|{}", x.e_bits, x.m_bits),
              x.max(), x.min_normal(), x.min_subnormal(), x.eps(), x.digits());
    print("\n  Exponent bits buy RANGE (bf16 = fp32's 8), mantissa bits buy PRECISION (fp16's 10 > bf16's 7).");
    print("  fp8_e4m3 has no inf (max 448); fp8_e5m2 keeps IEEE inf/NaN.\n");
    for (const double v : {std::numbers::pi, -1e-4, 70000.0}) {
        print("  x = {}", v);
        for (const Format& x : FORMATS) {
            const Bits b = encode_bits(v, x);
            const double r = round_to_format(v, x);
            print("    {:9s} {} {:>8s} {:<23s} -> {:<14.8g} rel. error {:.1e}", x.name, b.sign, b.exponent, b.mantissa, r, std::fabs(r - v) / std::fabs(v));
        }
        print();
    }
}

void show_tiny_updates() {
    print("2. Why the weights need an fp32 MASTER copy\n");
    for (const char* name : {"fp32", "fp16", "bf16"}) {
        const Format& x = format(name);
        print("  {}: 1 + 1e-4 = {}", name, round_to_format(round_to_format(1.0, x) + 1e-4, x));
    }
    constexpr i64 n = 1000;  // 1000 independent weights, to show the average and the spread
    ArrF exact({n}, 1), nearest({n}, 1), stochastic({n}, 1);
    Generator rng(0);
    for (int step = 0; step < 10000; ++step) {
        for (float& w : exact) w += 1e-4f;
        for (float& w : nearest) w = to_bf16(w + 1e-4f);
        for (float& w : stochastic) w = to_bf16_stochastic(w + 1e-4f, rng);
    }
    print("\n  Add 1e-4 to a weight of 1.0, 10,000 times (the exact answer is 2.0):");
    print("    fp32 accumulator               : {:.4f}", mean(exact));
    print("    bf16, round to nearest         : {:.4f}   every update is below half a bf16 step (2^-8 = {:.4f}): all lost", mean(nearest), 0x1p-8);
    print("    bf16, stochastic rounding      : {:.4f} ± {:.3f} (mean ± std over {} weights): right on average\n", mean(stochastic), stddev(stochastic), n);
}

void show_gradient_census(const Census& c) {
    print("5. Where the gradients live: real gradients of the fp32-trained mini-GPT\n");
    print("  fp16: smallest subnormal 2^-24 = {:.1e}, smallest normal 2^-14 = {:.1e}, largest 65504. bf16/fp32 go down to ~1e-38.\n", 0x1p-24, 0x1p-14);
    print("  {:18s} {:10s} {:^47s}", "", "", "flushed to 0 in fp16");
    print("  {:18s} {:>10s} {:>14s} {:>15s} {:>15s}", "gradient", "median |g|", "512-tok batch", "0.5M-tok batch", "0.5M + S=2^16");
    const auto row = [](const std::string& label, const ArrF& g) {
        std::vector<double> size;
        for (const float v : g)
            if (v != 0) size.push_back(std::fabs(v));
        print("  {:18s} {:10.1e} {:14.1%} {:15.1%} {:15.1%}", label, median(size),
              fp16_fate(g).zero, fp16_fate(g, 1.0 / ACCUM).zero, fp16_fate(g, 0x1p16 / ACCUM).zero);
    };
    row("dL/dlogits", c.dlogits), row("activation grads", c.activations), row("parameter grads", c.params);
    print("\n  dlogits = (softmax - onehot) / (tokens in the batch): once the model is confident, the");
    print("  wrong-class probabilities are tiny, and divided by the batch size they fall below 2^-25,");
    print("  half of fp16's smallest number. Scaling by S shifts the whole histogram right (log2 S = 16");
    print("  bins). Too big an S overflows instead (inf): that is what the dynamic scaler detects,");
    print("  skipping the step and halving S.\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> all;
    for (const Recipe& r : RECIPES) all.push_back(r.key);
    Args args(argc, argv, "Number formats, and the mini-GPT trained in low precision.");
    const i64 steps = args.integer("--steps", 1000);
    const std::string modes = args.str("--modes", join(all, ","), "recipes, separated by commas");
    const i64 accum = args.integer("--accum", ACCUM, "emulated gradient accumulation (1 = a plain batch of 512 tokens)");
    args.done();
    std::vector<Recipe> wanted;
    for (const std::string& key : split(modes, ",")) wanted.push_back(recipe(key));

    show_formats();
    show_tiny_updates();

    const transformer::Corpus corpus = transformer::load_text();
    print("3-4. Training the mini-GPT ({} steps of B=16, T=32) under each recipe.", steps);
    print("     Each step is one micro-batch of a {}-way gradient accumulation ({:,} tokens per step),", accum, accum * 512);
    print("     so the fp16 backward sees gradients {}x smaller than with a 512-token batch.\n", accum);
    const PrecisionResults results = run_recipes(wanted, corpus, steps, accum);
    for (const auto& [r, h, whole, seconds] : results.runs) {
        const auto last = [](const std::vector<double>& v) {  // the mean over the last 100 steps
            return average(std::vector<double>(v.end() - std::min<std::ptrdiff_t>(100, std::ssize(v)), v.end()));
        };
        std::string extra;
        if (r.compute == "fp16")
            extra = f("| skipped {:2.0f} steps, final S = 2^{:<2.0f} | = 0 in fp16: dlogits {:3.0%}, param grads {:3.0%}",
                      total(h.skipped), std::log2(h.scale.back()), last(h.logit_zeros), last(h.param_zeros));
        print("  {:22s} loss (last 100 steps) {:.3f} | whole text {:.3f} | {:4.1f} s {}", r.label, last(h.loss), whole, seconds, extra);
    }

    std::vector<double> count(static_cast<std::size_t>(corpus.vocab.size()));
    for (const i64 c : corpus.data) ++count[c];
    double unigram = 0;  // -Σ p ln p: the best loss if all you know is how often each character occurs
    for (const double c : count) unigram -= c / static_cast<double>(corpus.data.size()) * std::log(c / static_cast<double>(corpus.data.size()));
    print("\n  fp16 without scaling: the gradients reaching the lower layers underflow to 0, the body stops");
    print("  learning and the model falls back to character frequencies (unigram entropy of the text:");
    print("  {:.3f}). A static or dynamic loss scale gets fp32's result back. bf16 needs no scaling.", unigram);
    print("  But bf16 WEIGHTS without an fp32 master copy learn less: updates below half a bf16 step");
    print("  are rounded away (stochastic rounding recovers it).\n");

    if (results.census.params.empty()) return 0;  // fp32 was not among the recipes
    show_gradient_census(results.census);
    results.save();
    print("  saved the curves to {} (make_figures.cpp uses them)", shown_path(PrecisionResults::default_path()));
}
