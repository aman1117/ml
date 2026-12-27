/// Gradient check for everything trainable in lora.hpp: compare each hand-written backward pass with
/// central finite differences in double,
///
///     dL/dw ≈ (L(w + eps) - L(w - eps)) / (2 eps)
///
/// Part 1  LoRALinear on its own (L = Σ y ⊙ G for a fixed random G, so dL/dy = G): gradients of x,
///         A, B for a plain Linear and for q/v slices of a fused (C, 3C) qkv matrix; the B = 0 init
///         (output unchanged, dA = 0, dB != 0); merge == unmerged forward; unmerge restores W0; the
///         parameter count.
/// Part 2  The losses: masked cross-entropy (and that masked positions get exactly zero gradient),
///         the sequence log-prob, and the DPO loss w.r.t. the logits of the chosen and rejected
///         sequences.
/// Part 3  LoRA inside a full tiny GPT (from ../transformer/): every A and B through the masked SFT
///         loss and through the DPO loss; only A and B are trainable, and an optimizer step leaves
///         every base weight bit-for-bit unchanged.
///
/// Try breaking a line (e.g. drop `* s` in the dB line of LoRALinear::backward, or flip the sign of
/// `dz * -beta` in dpo_loss) and re-run: the check must FAIL.
///
///     ./run finetuning/gradient_check
#include "common/linalg.hpp"
#include "finetuning/lora.hpp"

using namespace finetuning;

namespace {

template <class F> ArrD numerical_grad(F&& loss, ArrD& w, double eps = 1e-5) {
    ArrD grad(w.shape());
    for (i64 i = 0; i < w.size(); ++i) {
        const double old = w[i];
        w[i] = old + eps;
        const double up = loss();
        w[i] = old - eps;
        const double down = loss();
        w[i] = old;
        grad[i] = (up - down) / (2 * eps);
    }
    return grad;
}
/// |a - b| / (|a| + |b|) over the whole array (see ../transformer/gradient_check.cpp).
double rel_error(const ArrD& a, const ArrD& b) { return norm(a - b) / std::max(1e-20, norm(a) + norm(b)); }

bool report(const std::string& name, const std::string& shape, double error, double tolerance = 1e-6) {
    const bool ok = error < tolerance;
    print("  {:38s} shape={:10s} relative error = {:.2e}  {}", name, shape, error, ok ? "OK" : "FAIL");
    return ok;
}
bool fact(const std::string& name, const std::string& value, bool ok, const std::string& note = "") {
    print("  {:38s} {:38s} {}  {}", name, value, ok ? "OK" : "FAIL", note);
    return ok;
}

ArrD randn_like(Generator& rng, const ArrD& a) { return randn(rng, a.shape()); }

// ---------------------------------------------------------------- part 1

bool check_layer(const std::string& name, LoRALinear<double>& layer, ArrD x, Generator& rng) {
    const ArrD G = randn_like(rng, layer.forward(x));  // L = Σ y ⊙ G
    const auto loss = [&] { return sum(layer.forward(x) * G); };
    layer.forward(x);
    const ArrD dx = layer.backward(G);
    std::vector<ArrD> grads;
    for (const Param<double>& p : layer.params()) grads.push_back(*p.grad);
    bool ok = report(name + "  x", shape_str(x.shape()), rel_error(dx, numerical_grad(loss, x)));
    for (std::size_t k = 0; const Param<double>& p : layer.params())
        ok &= report(name + "  " + p.name, shape_str(p.value->shape()), rel_error(grads[k++], numerical_grad(loss, *p.value)));
    return ok;
}

bool part1(Generator& rng) {
    print("Part 1: LoRALinear on its own (N=2x5 tokens, n_in=6, n_out=7, r=3, alpha=6)\n");
    bool ok = true;
    Linear<double> base(6, 7, rng, 0.5);
    base.b = randn(rng, {7});
    LoRALinear<double> lora(base, 3, 6.0, rng);
    const ArrD x = randn(rng, {2, 5, 6});

    // The init: B = 0, so the wrapped layer is EXACTLY the base layer, and dA = s·xᵀ(dy Bᵀ) = 0 while
    // dB = s·(xA)ᵀ dy != 0: B moves first, then A follows.
    const double diff = max_abs_diff(lora.forward(x), matmul(x, base.W) + base.b);
    ok &= fact("init: output == base output", f("max |diff| = {:.0e}", diff), diff == 0, "(B = 0)");
    lora.backward(randn(rng, {2, 5, 7}));
    const double dA0 = max(abs(lora.adapters[0].dA)), dB0 = max(abs(lora.adapters[0].dB));
    ok &= fact("init: dA = 0, dB != 0", f("max|dA| = {:.0e}, max|dB| = {:.2f}", dA0, dB0), dA0 == 0 && dB0 > 0);

    lora.adapters[0].B = randn_like(rng, lora.adapters[0].B) * 0.5;
    ok &= check_layer("LoRA (all 7 columns)", lora, x, rng);

    // q and v slices of a fused qkv projection (C = 4 -> 3C = 12 columns), k untouched.
    const i64 C = 4;
    LoRALinear<double> sliced(Linear<double>(C, 3 * C, rng, 0.5), 2, 4.0, rng, {{"_q", 0, C}, {"_v", 2 * C, 3 * C}});
    for (auto& a : sliced.adapters) a.B = randn_like(rng, a.B) * 0.5;
    const ArrD x4 = randn(rng, {2, 5, C});
    ok &= check_layer("LoRA q,v slices of qkv", sliced, x4, rng);
    const double dWk = max(abs(sliced.delta_W().slice(C, 2 * C, 1)));
    ok &= fact("slices: ΔW[:, k columns] == 0", f("max |ΔW_k| = {:.0e}", dWk), dWk == 0);

    // merge: same function with zero extra cost; unmerge gives W0 back
    const ArrD W0 = lora.W, y = lora.forward(x);
    lora.merge();
    const double d_merge = max_abs_diff(lora.forward(x), y);
    ok &= fact("merge: x(W0 + sAB) == xW0 + s(xA)B", f("max |diff| = {:.1e}", d_merge), d_merge < 1e-12);
    lora.unmerge();
    const double d_unmerge = max_abs_diff(lora.W, W0);
    ok &= fact("unmerge restores W0", f("max |diff| = {:.1e}", d_unmerge), d_unmerge < 1e-12);
    const i64 rank = matrix_rank(lora.delta_W());
    ok &= fact("rank(ΔW) <= r", f("rank = {} (r = 3, ΔW is 6x7)", rank), rank <= 3);
    const i64 n = n_params(lora.params());
    ok &= fact("params = r·(n_in + n_out)", f("{} = 3·(6 + 7), vs 6·7 = 42 for W0", n), n == lora_param_count(6, 7, 3));
    return ok;
}

// ---------------------------------------------------------------- part 2

bool part2(Generator& rng) {
    print("\nPart 2: the losses (B=3 sequences, T=6, V=5)\n");
    bool ok = true;
    const i64 B = 3, T = 6, V = 5;
    ArrD logits = randn(rng, {B, T, V}) * 2;
    const ArrI y = randint(rng, 0, V, {B, T});
    ArrD m({B, T});
    for (i64 b = 0; b < B; ++b)
        for (i64 t = 3; t < T; ++t) m(b, t) = 1;  // e.g. 3 prompt tokens, then 3 assistant tokens
    m(2, 5) = 0;                                  // a padded position

    const auto sft = [&] { return masked_cross_entropy(logits, y, m).value; };
    const ArrD d_sft = masked_cross_entropy(logits, y, m).dlogits;
    ok &= report("masked cross-entropy", shape_str(logits.shape()), rel_error(d_sft, numerical_grad(sft, logits)));
    double masked = 0;
    for (i64 i = 0; i < d_sft.size(); ++i)
        if (m[i / V] == 0) masked = std::max(masked, std::fabs(d_sft[i]));
    ok &= fact("masked positions: zero gradient", f("max |dlogits| = {:.0e}", masked), masked == 0);
    const double before = sft();
    for (i64 i = 0; i < logits.size(); ++i)
        if (m[i / V] == 0) logits[i] += rng.standard_normal() * 10;  // change the prompt logits
    ok &= fact("masked positions: loss unchanged", f("|Δloss| = {:.0e}", std::fabs(sft() - before)), sft() == before, "(prompt logits x10 noise)");

    const ArrD c = randn(rng, {B});  // L = Σ_b c_b log π(y_b): checks the per-sequence backward
    const auto weighted = [&] { return dot(c, sequence_logprob(logits, y, m).logp); };
    const ArrD d_seq = sequence_logprob_backward(c, sequence_logprob(logits, y, m).probs, y, m);
    ok &= report("sequence log-prob Σ_t m_t log p_t[y_t]", shape_str(logits.shape()), rel_error(d_seq, numerical_grad(weighted, logits)));

    // DPO: rows 0..B-1 of `both` are the chosen sequences, rows B..2B-1 the rejected ones.
    ArrD both = randn(rng, {2 * B, T, V}) * 2;
    const ArrI yy = randint(rng, 0, V, {2 * B, T});
    const ArrD mm = m.take({0, 1, 2, 2, 1, 0});
    const ArrD ref = randn(rng, {2, B}) * 3 - 8.0;
    const double beta = 0.5;
    const auto dpo = [&](const ArrD& logp) { return dpo_loss(logp.slice(0, B), logp.slice(B, 2 * B), ref.row(0), ref.row(1), beta); };
    const SequenceLogprob<double> lp = sequence_logprob(both, yy, mm);
    const DpoLoss loss = dpo(lp.logp);
    const ArrD d_dpo = sequence_logprob_backward(concat<double>({loss.d_chosen, loss.d_rejected}), lp.probs, yy, mm);
    ok &= report("DPO loss -> logits (chosen+rejected)", shape_str(both.shape()),
                 rel_error(d_dpo, numerical_grad([&] { return dpo(sequence_logprob(both, yy, mm).logp).value; }, both)));
    const ArrD chosen = lp.logp.slice(0, B), rejected = lp.logp.slice(B, 2 * B);
    const double start = dpo_loss(chosen, rejected, chosen, rejected, beta).value;
    ok &= fact("DPO at policy == reference", f("loss = {:.6f} = log 2", start), std::fabs(start - std::log(2.0)) < 1e-12);
    return ok;
}

// ---------------------------------------------------------------- part 3

GPT<double> tiny_gpt(Generator& rng) {
    GPT<double> model({.vocab_size = 7, .n_layer = 2, .n_head = 2, .d_model = 8, .block_size = 6});
    for (const Param<double>& p : model.params()) *p.value = randn_like(rng, *p.value) * 0.3 + (p.name.ends_with("gamma") ? 1.0 : 0.0);
    apply_lora(model, 2, 4.0);
    for (const Param<double>& p : lora_params(model)) *p.value = randn_like(rng, *p.value) * 0.3;  // non-zero B, so dA is non-trivial
    return model;
}

/// Every array of the model that LoRA must not change: the frozen W0 and b, and all other layers.
std::vector<ArrD*> frozen_arrays(GPT<double>& model) {
    std::vector<ArrD*> out;
    for (auto& [name, layer] : model.layers()) {
        if (auto* l = dynamic_cast<LoRALinear<double>*>(layer)) out.push_back(&l->W), out.push_back(&l->b);
        else for (const Param<double>& p : layer->params()) out.push_back(p.value);
    }
    return out;
}

bool part3(Generator& rng) {
    GPT<double> model = tiny_gpt(rng);
    const Params<double> lora = lora_params(model);
    i64 n_frozen = 0;
    for (const ArrD* a : frozen_arrays(model)) n_frozen += a->size();
    print("\nPart 3: LoRA (r=2, q,k,v,o,fc,proj) inside a tiny GPT (V=7, L=2, d=8, T=5): {} trainable of {} numbers\n", n_params(lora), n_params(lora) + n_frozen);
    bool ok = true;
    const i64 B = 2, T = 5;
    const ArrI idx = randint(rng, 0, 7, {B, T}), y = randint(rng, 0, 7, {B, T});
    ArrD m({B, T});
    for (i64 b = 0; b < B; ++b)
        for (i64 t = 2; t < T; ++t) m(b, t) = 1;

    const auto sft = [&] { return masked_cross_entropy(model.forward(idx), y, m); };
    model.dlogits = sft().dlogits;
    model.backward();
    std::vector<ArrD> grads;
    for (const Param<double>& p : lora) grads.push_back(*p.grad);
    double worst = 0;
    for (std::size_t k = 0; k < lora.size(); ++k) {
        const double error = rel_error(grads[k], numerical_grad([&] { return sft().value; }, *lora[k].value));
        worst = std::max(worst, error);
        if (lora[k].name.starts_with("h.0.")) ok &= report("SFT  " + lora[k].name, shape_str(lora[k].value->shape()), error);
    }
    ok &= report(f("SFT  all {} A/B tensors, both layers", lora.size()), "(worst)", worst);

    // chosen = the two sequences, rejected = the same sequences backwards
    const ArrD ref = randn(rng, {2, B}) - 6.0;
    const auto with_reversed = [&](const ArrI& a) {
        ArrI back = a;
        for (i64 b = 0; b < B; ++b)
            for (i64 t = 0; t < T; ++t) back(b, t) = a(b, T - 1 - t);
        return concat<i64>({a, back});
    };
    const ArrI pairs = with_reversed(idx), targets = with_reversed(y);
    const ArrD mask = concat<double>({m, m});
    const auto dpo = [&](const ArrD& logp) { return dpo_loss(logp.slice(0, B), logp.slice(B, 2 * B), ref.row(0), ref.row(1), 0.5); };
    const SequenceLogprob<double> lp = sequence_logprob(model.forward(pairs), targets, mask);
    const DpoLoss loss = dpo(lp.logp);
    model.dlogits = sequence_logprob_backward(concat<double>({loss.d_chosen, loss.d_rejected}), lp.probs, targets, mask);
    model.backward();
    worst = 0;
    for (const Param<double>& p : lora) {
        const ArrD grad = *p.grad;
        worst = std::max(worst, rel_error(grad, numerical_grad([&] { return dpo(sequence_logprob(model.forward(pairs), targets, mask).logp).value; }, *p.value)));
    }
    ok &= report(f("DPO  all {} A/B tensors, both layers", lora.size()), "(worst)", worst);

    // Frozen base: the optimizer only ever sees A and B.
    std::vector<ArrD> frozen, before;
    for (const ArrD* a : frozen_arrays(model)) frozen.push_back(*a);
    for (const Param<double>& p : lora) before.push_back(*p.value);
    AdamW<double>(lora, 0.0).step(1e-2);
    bool moved = true, unchanged = true;
    for (std::size_t k = 0; k < lora.size(); ++k) moved &= !(before[k] == *lora[k].value);
    for (std::size_t k = 0; const ArrD* a : frozen_arrays(model)) unchanged &= frozen[k++] == *a;
    ok &= fact("one AdamW step on A, B only", f("{} A/B moved, {} base tensors bit-identical", lora.size(), frozen.size()), moved && unchanged);
    return ok;
}

}  // namespace

int main() {
    Generator rng(0);
    bool ok = part1(rng);
    ok &= part2(rng);
    ok &= part3(rng);
    print("\nGradient check {}", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
