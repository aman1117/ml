#pragma once
/// @file
/// Number formats and mixed-precision training, from scratch.
///
/// What this teaches (README sections 2-3):
///   1. The bit layouts of fp32, fp16, bf16 and the two FP8 formats (e4m3, e5m2):
///          value = (-1)^sign · 1.mantissa · 2^(exponent - bias)
///      The exponent bits decide the RANGE, the mantissa bits the PRECISION.
///   2. One function that rounds a number to any of these formats (to nearest, ties to even, with
///      subnormals), and the classic tricks on the raw bits of a float that do the same, faster, for
///      fp16 and bf16.
///   3. Why fp16 needs LOSS SCALING: real gradients of the mini-GPT of ../transformer/ lie below
///      half of fp16's smallest number (2^-25 ≈ 3e-8) and round to zero. Multiplying the loss by S
///      moves them back into range. Static scaling, and dynamic scaling (on overflow, skip the step
///      and halve S).
///   4. Why bf16 does NOT need it (it has fp32's 8 exponent bits), and why every recipe keeps an
///      fp32 MASTER copy of the weights: in bf16, 1 + 1e-4 == 1, so small updates vanish.
///      Stochastic rounding is the alternative.
///   5. The mini-GPT trained with every tensor that crosses a layer boundary rounded to the chosen
///      format. That is how a 16-bit kernel stores its output; inside, a tensor core adds up in fp32.

#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/archive.hpp"
#include "transformer/transformer.hpp"

namespace distributed {

using namespace lab;

// ---------------------------------------------------------------- 1. the formats

struct Format {
    std::string name;
    int e_bits, m_bits, bias;
    /// IEEE formats reserve the largest exponent for inf and NaN. e4m3 uses it for numbers too and
    /// gives up only its last code, S.1111.111, for NaN: no inf, and the largest number is 448.
    bool ieee;

    int bits() const { return 1 + e_bits + m_bits; }
    double max() const {
        const int top = (1 << e_bits) - (ieee ? 2 : 1);  // the largest exponent field of a number
        return (2 - std::ldexp(1.0, ieee ? -m_bits : 1 - m_bits)) * std::ldexp(1.0, top - bias);
    }
    double min_normal() const { return std::ldexp(1.0, 1 - bias); }
    double min_subnormal() const { return std::ldexp(1.0, 1 - bias - m_bits); }
    double eps() const { return std::ldexp(1.0, -m_bits); }           ///< from 1 to the next number
    double digits() const { return (m_bits + 1) * std::log10(2.0); }  ///< about as many decimal digits
};

inline const std::vector<Format> FORMATS = {
    {"fp32", 8, 23, 127, true}, {"fp16", 5, 10, 15, true},    {"bf16", 8, 7, 127, true},
    {"fp8_e4m3", 4, 3, 7, false}, {"fp8_e5m2", 5, 2, 15, true},
};
inline const Format& format(std::string_view name) {
    for (const Format& fmt : FORMATS)
        if (fmt.name == name) return fmt;
    throw std::invalid_argument("no number format '" + std::string(name) + "'");
}

/// The number nearest to x that the format can store (ties go to the even neighbour), including
/// subnormals. Too big becomes inf, or the largest number (448) in e4m3, as FP8 casts do in practice.
inline double round_to_format(double x, const Format& fmt) {
    if (std::isnan(x)) return x;
    double a = std::fabs(x);
    if (std::isfinite(a)) {
        int e = 0;
        std::frexp(a, &e);                              // a = m · 2^e with m in [0.5, 1): the first bit is 2^(e-1)
        const int first = std::max(e - 1, 1 - fmt.bias);  // below the smallest normal number the gaps stay equal
        const double gap = std::ldexp(1.0, first - fmt.m_bits);  // between neighbouring numbers of this size
        a = std::nearbyint(a / gap) * gap;                       // nearbyint sends halves to the even neighbour
    }
    if (a > fmt.max()) a = fmt.ieee ? std::numeric_limits<double>::infinity() : fmt.max();
    return std::copysign(a, x);
}
template <class T> ArrD round_to_format(const Array<T>& x, const Format& fmt) {
    return x.map([&fmt](T v) { return round_to_format(static_cast<double>(v), fmt); });
}

/// The bits of a number, as text.
struct Bits {
    std::string sign, exponent, mantissa;
    std::string all() const { return sign + exponent + mantissa; }
};
/// Round x to the format and write down its bits.
inline Bits encode_bits(double x, const Format& fmt) {
    const double q = round_to_format(x, fmt), a = std::fabs(q);
    i64 exponent = 0, mantissa = 0;
    if (!std::isfinite(q)) {
        exponent = (1 << fmt.e_bits) - 1;
        if (std::isnan(q)) mantissa = (1 << fmt.m_bits) - 1;
    } else if (a >= fmt.min_normal()) {
        const int e = std::ilogb(a);  // 2^e <= a < 2^(e+1)
        exponent = e + fmt.bias;
        mantissa = std::llround((std::ldexp(a, -e) - 1) * (1 << fmt.m_bits));  // without the leading 1
    } else {
        mantissa = std::llround(a / fmt.min_subnormal());  // exponent field 0: there is no leading 1
    }
    return {std::signbit(q) ? "1" : "0", f("{:0{}b}", exponent, fmt.e_bits), f("{:0{}b}", mantissa, fmt.m_bits)};
}

// ---------------------------------------------------------------- 2. fast rounding on the bits of a float

/// fp16 keeps 10 of a float's 23 mantissa bits. Round to nearest even: add 0xFFF, plus 1 if the last
/// bit we keep is 1, then clear the 13 bits we drop. Below 2^-14 (subnormal) the gap is always 2^-24.
inline float to_fp16(float x) {
    const u32 u = std::bit_cast<u32>(x);
    float r = std::bit_cast<float>((u + 0x0FFF + (u >> 13 & 1)) & 0xFFFFE000);
    if (std::fabs(x) < 0x1p-14f) r = std::nearbyint(x * 0x1p24f) * 0x1p-24f;
    if (std::fabs(r) > 65504.0f) r = std::copysign(std::numeric_limits<float>::infinity(), x);
    return std::isnan(x) ? x : r;
}

/// bf16 is the top 16 bits of a float. Round to nearest even: add 0x7FFF, plus 1 if the last bit we
/// keep is 1 (so an exact half goes to the even neighbour), then clear the low 16 bits. A carry
/// runs into the exponent by itself, and the largest numbers become inf.
inline float to_bf16(float x) {
    const u32 u = std::bit_cast<u32>(x);
    const float r = std::bit_cast<float>((u + 0x7FFF + (u >> 16 & 1)) & 0xFFFF0000);
    return std::isnan(x) ? x : r;
}

/// Stochastic rounding: add random bits below the ones we keep, then cut. It rounds up with
/// probability (distance to the lower neighbour) / gap, so the average result is exactly x and tiny
/// updates survive on average.
inline float to_bf16_stochastic(float x, Generator& rng) {
    const u32 noise = rng.next_u32() >> 16;
    return std::isfinite(x) ? std::bit_cast<float>((std::bit_cast<u32>(x) + noise) & 0xFFFF0000) : x;
}

/// A cast to 16 bits and back, for a whole array.
using Cast = ArrF (*)(ArrF);
inline Cast cast_to(std::string_view name) {
    if (name == "fp16") return [](ArrF x) { return x.map([](float v) { return to_fp16(v); }); };
    if (name == "bf16") return [](ArrF x) { return x.map([](float v) { return to_bf16(v); }); };
    return [](ArrF x) { return x; };  // fp32: nothing to do
}

// ---------------------------------------------------------------- 3. the GPT of ../transformer/ in low precision

/// The border of a layer: what crosses it is stored in the chosen format.
struct Border {
    Cast cast;
    std::vector<float>* seen = nullptr;  ///< if given, collects every gradient that arrives at a layer

    ArrF arriving(const ArrF& dy) const {
        ArrF g = cast(dy);
        if (seen) seen->insert(seen->end(), g.begin(), g.end());
        return g;
    }
    template <class L> void store_grads(L& layer) const {
        for (auto& p : layer.params()) *p.grad = cast(std::move(*p.grad));
    }
};

/// Takes the place of a Linear in a finished model and rounds what goes in and out.
class RoundedLinear : public transformer::Linear<float> {
  public:
    RoundedLinear(const transformer::Linear<float>& l, std::shared_ptr<const Border> border) : Linear(l), border_(std::move(border)) {}
    ArrF forward(const ArrF& in) override { return border_->cast(Linear::forward(border_->cast(in))); }
    ArrF backward(const ArrF& dy) override {
        ArrF dx = Linear::backward(border_->arriving(dy));
        border_->store_grads(*this);
        return border_->cast(std::move(dx));
    }
    std::unique_ptr<Linear> clone() const override { return std::make_unique<RoundedLinear>(*this); }

  private:
    std::shared_ptr<const Border> border_;
};

/// The GPT of ../transformer/ with every tensor that crosses a layer boundary rounded: activations
/// on the way forward, gradients on the way back, and the gradients of the weights. Inside a layer
/// the arithmetic stays fp32, like the sums inside a tensor core. Softmax and loss stay fp32 too.
class RoundedGPT {
  public:
    RoundedGPT(transformer::GPT<float> model, Cast cast, std::vector<float>* seen = nullptr)
        : gpt(std::move(model)), border_(std::make_shared<const Border>(Border{cast, seen})) {
        const auto replace = [&](transformer::Slot<float>& l) { l.put(std::make_unique<RoundedLinear>(*l, border_)); };
        for (auto& b : gpt.blocks) replace(b.attn.c_attn), replace(b.attn.c_proj), replace(b.mlp.c_fc), replace(b.mlp.c_proj);
        replace(gpt.lm_head);
    }

    double loss(const ArrI& idx, const ArrI& targets) {
        const Cast q = border_->cast;
        ArrF x = q(gpt.wte.forward(idx)) + q(gpt.wpe.forward(arange(idx.dim(1))));
        for (auto& b : gpt.blocks) {  // the Linear layers inside attn and mlp round for themselves
            x = q(std::move(x));
            x += b.attn.forward(q(b.ln_1.forward(x)));
            x += b.mlp.forward(q(b.ln_2.forward(q(x))));
            x = q(std::move(x));
        }
        auto l = transformer::cross_entropy(gpt.lm_head->forward(q(gpt.ln_f.forward(x))), targets);
        gpt.dlogits = std::move(l.dlogits);
        return l.value;
    }
    void backward() {
        const Cast q = border_->cast;
        ArrF dx = through(gpt.ln_f, gpt.lm_head->backward(gpt.dlogits));
        for (std::size_t i = gpt.blocks.size(); i-- > 0;) {
            auto& b = gpt.blocks[i];
            dx = q(std::move(dx));
            const ArrF dh = b.mlp.gelu.backward(border_->arriving(b.mlp.c_proj->backward(dx)));
            dx += through(b.ln_2, b.mlp.c_fc->backward(dh));
            dx += through(b.ln_1, b.attn.backward(dx));
            dx = q(std::move(dx));
        }
        gpt.wte.backward(border_->arriving(dx));
        gpt.wpe.backward(border_->arriving(sum(dx, 0)));
        border_->store_grads(gpt.wte), border_->store_grads(gpt.wpe);
    }

    transformer::GPT<float> gpt;

  private:
    ArrF through(transformer::LayerNorm<float>& ln, const ArrF& dy) const {
        ArrF dx = ln.backward(border_->arriving(dy));
        border_->store_grads(ln);
        return border_->cast(std::move(dx));
    }
    std::shared_ptr<const Border> border_;
};

/// Finds the loss scale while training. Start high. If any gradient is inf or NaN, SKIP the step and
/// halve the scale; after `growth_interval` clean steps, double it. The scale hovers just below
/// overflow. (PyTorch's GradScaler does the same and starts at 2^16; we start at 2^32, much too
/// high, so that you can watch it back off in the first steps.)
struct DynamicLossScaler {
    double scale = 0x1p32;
    i64 growth_interval = 200;
    double factor = 2;
    i64 good_steps = 0, skipped = 0;

    void update(bool found_inf) {
        if (found_inf) {
            scale /= factor;
            good_steps = 0;
            ++skipped;
        } else if (++good_steps % growth_interval == 0) {
            scale *= factor;
        }
    }
};

// ---------------------------------------------------------------- 4. seven recipes

struct Recipe {
    enum Scaling { NoScale, StaticScale, DynamicScale };
    enum Weights { Fp32Master, Bf16Nearest, Bf16Stochastic };  ///< what the optimizer updates, and how it rounds
    std::string key, label, compute;                           ///< compute: the format of activations and gradients
    Scaling scaling = NoScale;
    Weights weights = Fp32Master;
};
inline const std::vector<Recipe> RECIPES = {
    {"fp32", "fp32", "fp32"},
    {"fp16", "fp16, no scaling", "fp16"},
    {"fp16-static", "fp16 + static scale", "fp16", Recipe::StaticScale},
    {"fp16-dynamic", "fp16 + dynamic scale", "fp16", Recipe::DynamicScale},
    {"bf16", "bf16 (fp32 master)", "bf16"},
    {"bf16-nomaster", "bf16, no master", "bf16", Recipe::NoScale, Recipe::Bf16Nearest},
    {"bf16-nomaster-sr", "bf16, no master + SR", "bf16", Recipe::NoScale, Recipe::Bf16Stochastic},
};
inline const Recipe& recipe(std::string_view key) {
    for (const Recipe& r : RECIPES)
        if (r.key == key) return r;
    throw std::invalid_argument("no recipe '" + std::string(key) + "'");
}

constexpr double STATIC_SCALE = 0x1p10;
/// Real runs average the loss over far more tokens than our 512 per step: with gradient
/// accumulation, each micro-batch's loss is divided by the number of micro-batches k before its fp16
/// backward pass, and an fp32 buffer adds the gradients up. We emulate one micro-batch of a k = 1024
/// accumulation, that is, a batch of 524,288 tokens (0.5M, as GPT-3 Small): divide by 1024 before
/// the backward pass, multiply by 1024 in fp32 after it. In fp32 and bf16 this changes nothing; in
/// fp16 it decides which gradients survive. (--accum 1 = a plain batch of 512 tokens.)
constexpr i64 ACCUM = 1024;

/// One entry per training step.
struct PrecisionHistory {
    std::vector<double> loss, scale, skipped;
    std::vector<double> logit_zeros, param_zeros;  ///< fraction of gradients that are exactly 0
};
struct TrainedRecipe {
    transformer::GPT<float> model;  ///< with the master weights, computing in plain fp32
    PrecisionHistory history;
};

template <class T> double fraction_zero(const Array<T>& a) { return static_cast<double>(std::count(a.begin(), a.end(), T{0})) / static_cast<double>(a.size()); }

/// Train the default mini-GPT with one recipe. Batches, initial weights and schedule are the same
/// for all of them; only the rounding differs.
inline TrainedRecipe train_recipe(const Recipe& r, const transformer::Corpus& corpus, i64 steps = 1000, i64 accum = ACCUM, u64 seed = 0) {
    constexpr i64 B = 16, T = 32, warmup = 100;
    constexpr double lr = 3e-3;
    const Cast q = cast_to(r.compute);
    transformer::GPT<float> start({.vocab_size = corpus.vocab.size(), .block_size = T}, seed);
    RoundedGPT model(start, q);
    const transformer::Params<float> compute = model.gpt.params();  // the arrays that the layers compute with
    // The master copy: what the optimizer updates. Its gradients are the unscaled ones.
    const transformer::Params<float> master = start.params();
    if (r.weights != Recipe::Fp32Master)
        for (const auto& p : master) *p.value = q(*p.value);  // the weights themselves live in bf16
    transformer::AdamW<float> opt(master);
    DynamicLossScaler scaler;
    Generator rng(seed), rounding(seed + 1);
    PrecisionHistory h;
    for (i64 step = 0; step < steps; ++step) {
        for (std::size_t k = 0; k < master.size(); ++k) *compute[k].value = q(*master[k].value);  // the compute copy
        const transformer::Batch b = transformer::get_batch(corpus.data, B, T, rng);
        h.loss.push_back(model.loss(b.x, b.y));
        const double S = r.scaling == Recipe::StaticScale ? STATIC_SCALE : r.scaling == Recipe::DynamicScale ? scaler.scale : 1;
        // Loss · S / accum: both factors multiply every gradient of the backward pass.
        model.gpt.dlogits *= static_cast<float>(S / static_cast<double>(accum));
        h.logit_zeros.push_back(fraction_zero(q(model.gpt.dlogits)));
        model.backward();
        bool overflow = false;
        double zeros = 0;
        for (std::size_t k = 0; k < master.size(); ++k) {
            ArrF& g = *master[k].grad;
            g = *compute[k].grad * static_cast<float>(static_cast<double>(accum) / S);  // unscale in fp32
            overflow |= !std::all_of(g.begin(), g.end(), [](float v) { return std::isfinite(v); });
            zeros += fraction_zero(g) * static_cast<double>(g.size());
        }
        h.param_zeros.push_back(zeros / static_cast<double>(start.n_params()));
        h.scale.push_back(S), h.skipped.push_back(overflow);
        if (r.scaling == Recipe::DynamicScale) scaler.update(overflow);
        if (overflow) continue;  // never let inf or NaN into the weights or into Adam's averages
        transformer::clip_grad_norm(master, 1.0);
        opt.step(transformer::lr_at(step, lr, warmup, steps));
        for (const auto& p : master)
            if (r.weights == Recipe::Bf16Nearest) *p.value = q(std::move(*p.value));
            else if (r.weights == Recipe::Bf16Stochastic) for (float& w : *p.value) w = to_bf16_stochastic(w, rounding);
    }
    return {std::move(start), std::move(h)};
}

// ---------------------------------------------------------------- 5. where the gradients live

/// Real fp32 gradients of a model.
struct Census {
    ArrF dlogits;      ///< with respect to the logits
    ArrF activations;  ///< every gradient that arrives at a layer in the backward pass
    ArrF params;       ///< with respect to the weights
};
inline Census gradient_census(const transformer::GPT<float>& model, const std::vector<i64>& data, u64 seed = 1) {
    std::vector<float> seen, params;
    RoundedGPT m(model, cast_to("fp32"), &seen);
    Generator rng(seed);
    const transformer::Batch b = transformer::get_batch(data, 16, model.config.block_size, rng);
    m.loss(b.x, b.y);
    m.backward();
    for (const auto& p : m.gpt.params()) params.insert(params.end(), p.grad->begin(), p.grad->end());
    return {m.gpt.dlogits.flatten(), ArrF::from(seen), ArrF::from(params)};
}

/// What fp16 does to the values of `g` that are not 0, after multiplying them by `scale`.
struct Fp16Fate {
    double zero = 0;       ///< below half of the smallest subnormal: rounds to 0
    double subnormal = 0;  ///< survives with fewer than 10 bits
    double overflow = 0;   ///< becomes inf
};
inline Fp16Fate fp16_fate(const ArrF& g, double scale = 1) {
    Fp16Fate r;
    double n = 0;
    for (const float v : g) {
        if (v == 0) continue;
        const double a = std::fabs(static_cast<double>(v)) * scale;
        ++n, r.zero += a < 0x1p-25, r.subnormal += a >= 0x1p-25 && a < 0x1p-14, r.overflow += a > 65504;
    }
    r.zero /= n, r.subnormal /= n, r.overflow /= n;
    return r;
}

// ---------------------------------------------------------------- all recipes, and saved results

struct RecipeResult {
    Recipe recipe;
    PrecisionHistory history;
    double whole_text = 0;  ///< loss of the final model over the whole text
    double seconds = 0;
};
struct PrecisionResults {
    i64 accum = ACCUM;
    std::vector<RecipeResult> runs;
    Census census;  ///< of the model trained in fp32; empty if fp32 was not among the recipes

    void save(const std::string& path = default_path()) const {
        Archive a;
        std::vector<std::string> keys;
        for (const auto& [recipe, h, whole, seconds] : runs) {
            keys.push_back(recipe.key);
            a.put("loss." + recipe.key, h.loss), a.put("scale." + recipe.key, h.scale), a.put("skipped." + recipe.key, h.skipped);
            a.put("whole." + recipe.key, whole);
        }
        a.put_text("recipes", Json(keys).dump());
        a.put("accum", static_cast<double>(accum));
        a.put("census.dlogits", census.dlogits), a.put("census.activations", census.activations), a.put("census.params", census.params);
        a.save(path);
    }
    static PrecisionResults load(const std::string& path = default_path()) {
        const Archive a = Archive::load(path);
        PrecisionResults r;
        r.accum = static_cast<i64>(a.number("accum"));
        for (const Json& j : Json::parse(a.text("recipes")).items()) {
            const std::string key = j.str();
            PrecisionHistory h;
            h.loss = a.get<double>("loss." + key).vec(), h.scale = a.get<double>("scale." + key).vec(), h.skipped = a.get<double>("skipped." + key).vec();
            r.runs.push_back({recipe(key), std::move(h), a.number("whole." + key)});
        }
        r.census = {a.get<float>("census.dlogits"), a.get<float>("census.activations"), a.get<float>("census.params")};
        return r;
    }
    static std::string default_path() { return repo_path("distributed/out/precision.bin"); }
};

/// Train every recipe. They do not depend on each other, so up to four run at the same time.
inline PrecisionResults run_recipes(const std::vector<Recipe>& recipes, const transformer::Corpus& corpus, i64 steps = 1000, i64 accum = ACCUM) {
    PrecisionResults r;
    r.accum = accum;
    r.runs.resize(recipes.size());
    set_num_threads(std::min(4, num_threads()));
    parallel_for(std::ssize(recipes), 1, [&](i64 lo, i64 hi) {
        for (i64 i = lo; i < hi; ++i) {
            const double t0 = now();
            TrainedRecipe t = train_recipe(recipes[i], corpus, steps, accum);
            const double whole = transformer::evaluate(t.model, corpus.data);
            r.runs[i] = {recipes[i], std::move(t.history), whole, now() - t0};
            if (recipes[i].key == "fp32") r.census = gradient_census(t.model, corpus.data);
        }
    });
    return r;
}

}  // namespace distributed
