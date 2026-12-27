/// Gradient check: compare every hand-written backward() of transformer.hpp with numerical gradients
/// from central finite differences, in double precision:
///
///     dL/dw ≈ (L(w + eps) - L(w - eps)) / (2 eps)
///
/// Part 1 checks each layer ON ITS OWN (its input AND its parameters) with a trick: the loss is
/// L = Σ layer(x) ⊙ G for a fixed random G, so dL/d(output) = G.
///     Linear, Embedding, LayerNorm, GELU, causal multi-head attention (with the mask), softmax +
///     cross-entropy, and one whole Transformer block.
/// Part 2 checks EVERY parameter of a tiny full GPT through the real loss, with separate and with
/// tied input/output embeddings.
///
/// If backward() is correct the relative error is tiny (< 1e-6). Try to break a line in a
/// backward(), for example drop a term in LayerNorm::backward, and run it again.
///
///     ./run transformer/gradient_check
#include "transformer/transformer.hpp"

using namespace transformer;

namespace {

constexpr double EPS = 1e-5, TOL = 1e-6;

/// dL/da: nudge every number of `a` up and down, and see how much the loss changes.
template <class F> ArrD numerical_grad(F loss, ArrD& a) {
    ArrD grad(a.shape());
    for (i64 i = 0; i < a.size(); ++i) {
        const double old = a[i];
        a[i] = old + EPS;
        const double up = loss();
        a[i] = old - EPS;
        const double down = loss();
        a[i] = old;
        grad[i] = (up - down) / (2 * EPS);
    }
    return grad;
}

/// Compare two gradients by the relative error of the whole array: ‖a - b‖ / (‖a‖ + ‖b‖).
///
/// Why not number by number? Finite differences can't resolve gradients below ~1e-10 (rounding
/// error divided by eps), and some gradients are rightly ~0 or exactly 0 (the key bias, see below).
/// A ratio per number would be noise there. A real bug moves this error above 1e-3.
bool report(const std::string& name, const ArrD& by_hand, const ArrD& numerical) {
    const double err = norm(by_hand - numerical) / std::max(1e-20, norm(by_hand) + norm(numerical));
    print("  {:28s} shape={:14s} relative error = {:.2e}  {}", name, shape_str(numerical.shape()), err,
          err < TOL ? "OK" : "FAIL");
    return err < TOL;
}

/// Random weights, larger than the usual initial ones, so that no gradient is ~0 by accident.
void randomize(const Params<double>& params, Generator& rng, double scale = 0.5) {
    for (const Param<double>& p : params) {
        const bool gain = p.name.ends_with("gamma");  // LayerNorm's γ stays around 1
        *p.value = randn(rng, p.value->shape()) * (gain ? 0.3 : scale) + (gain ? 1.0 : 0.0);
    }
}

/// The parameters of several named layers, as "attn.c_proj.W".
Params<double> params_of(const std::vector<std::pair<std::string, Layer<double>*>>& layers) {
    Params<double> out;
    for (const auto& [name, layer] : layers)
        for (const Param<double>& p : layer->params()) out.push_back({name + "." + p.name, p.value, p.grad});
    return out;
}

/// L = Σ layer(x) ⊙ G. Checks dL/dx (unless x is token ids) and dL/d(parameter).
template <class L, class X>
bool check_layer(const std::string& name, L& layer, const Params<double>& params, X x, Generator& rng) {
    const ArrD G = randn(rng, layer.forward(x).shape());
    const auto loss = [&] { return sum(layer.forward(x) * G); };
    bool ok = true;
    if constexpr (std::is_same_v<X, ArrI>) {
        layer.backward(G);
    } else {
        const ArrD dx = layer.backward(G);
        ok &= report(name + "  input x", dx, numerical_grad(loss, x));
    }
    for (const Param<double>& p : params) ok &= report(name + "  " + p.name, *p.grad, numerical_grad(loss, *p.value));
    return ok;
}

bool part1_layers() {
    print("Part 1: each layer on its own (B=2, T=5, C=8, 2 heads)\n");
    Generator rng(0);
    const i64 B = 2, T = 5, C = 8, V = 7;
    bool ok = true;

    Linear<double> linear(C, 6, rng);
    randomize(linear.params(), rng);
    ok &= check_layer("Linear", linear, linear.params(), randn(rng, {B, T, C}), rng);

    Embedding<double> embedding(V, C, rng);
    randomize(embedding.params(), rng);
    ok &= check_layer("Embedding", embedding, embedding.params(), randint(rng, 0, V, {B, T}), rng);

    LayerNorm<double> ln(C);
    randomize(ln.params(), rng);
    ok &= check_layer("LayerNorm", ln, ln.params(), randn(rng, {B, T, C}) * 2.0 + 0.5, rng);

    GELU<double> gelu;
    ok &= check_layer("GELU", gelu, {}, randn(rng, {B, T, C}) * 2.0, rng);

    CausalSelfAttention<double> attn(C, 2, rng);
    const Params<double> attn_params = params_of({{"c_attn", &*attn.c_attn}, {"c_proj", &*attn.c_proj}});
    randomize(attn_params, rng);
    const ArrD x = randn(rng, {B, T, C});
    ok &= check_layer("Attention", attn, attn_params, x, rng);
    // The check reveals that the KEY bias b_k gets exactly zero gradient. It adds q·b_k to every
    // score in a row, and softmax ignores a constant shift.
    print("  {:28s} max |dL/db_k| = {:.1e}  (softmax ignores q·b_k, which is the same for every key in a row)",
          "Attention  key bias b_k", max(abs(attn.c_attn->db.slice(C, 2 * C))));
    // The causal mask must stop ALL influence of the future on the past: the output at position 0
    // may only depend on the input at position 0.
    attn.forward(x);
    ArrD first({B, T, C});
    first.set_slice(0, ones({B, 1, C}), 1);
    const double leak = max(abs(attn.backward(first).slice(1, T, 1)));
    print("  {:28s} d(out[0])/d(x[1:]) = {:.1e}  {}  (the future can't influence the past)", "Attention  causal mask",
          leak, leak == 0 ? "OK" : "FAIL");
    ok &= leak == 0;

    ArrD logits = randn(rng, {B, T, V}) * 2.0;
    const ArrI targets = randint(rng, 0, V, {B, T});
    const ArrD dlogits = cross_entropy(logits, targets).dlogits;
    ok &= report("softmax + cross-entropy", dlogits,
                 numerical_grad([&] { return cross_entropy(logits, targets).value; }, logits));

    Block<double> block(C, 2, rng, 0.5);
    for (Layer<double>* l : std::vector<Layer<double>*>{&block.ln_1, &block.ln_2, &*block.attn.c_attn,
                                                        &*block.attn.c_proj, &*block.mlp.c_fc, &*block.mlp.c_proj})
        randomize(l->params(), rng);
    ok &= check_layer("Block", block, params_of(block.layers()), randn(rng, {B, T, C}), rng);
    return ok;
}

bool part2_full_model(bool tie) {
    const Config c{.vocab_size = 7, .n_layer = 2, .n_head = 2, .d_model = 8, .block_size = 6, .tie_weights = tie};
    const i64 B = 2, T = 5;
    Generator rng(0);
    GPT<double> model(c);
    randomize(model.params(), rng, 0.3);
    const ArrI idx = randint(rng, 0, c.vocab_size, {B, T}), targets = randint(rng, 0, c.vocab_size, {B, T});

    print(
        "\nPart 2: every parameter of a tiny GPT through the real loss (V={}, L={}, heads={}, d={}, T={}, {} "
        "embeddings, {} params)\n",
        c.vocab_size, c.n_layer, c.n_head, c.d_model, T, tie ? "TIED" : "separate", model.n_params());
    const auto loss = [&] { return model.loss(idx, targets); };
    loss();
    model.backward();
    bool ok = true;
    for (const Param<double>& p : model.params()) ok &= report(p.name, *p.grad, numerical_grad(loss, *p.value));
    return ok;
}

}  // namespace

int main() {
    bool ok = part1_layers();
    ok &= part2_full_model(false);
    ok &= part2_full_model(true);
    print("\nGradient check {}", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
