/// Gradient check: compare every hand-written backward() of llama.hpp with numerical gradients from
/// central finite differences (in double):
///
///     dL/dw ≈ (L(w + eps) - L(w - eps)) / (2 eps)
///
/// Part 1 checks each NEW layer on its own (input AND parameters), using the trick L = Σ layer(x) ⊙ G
/// for a fixed random G, so that dL/d(output) = G: RMSNorm, RoPE, grouped-query attention with
/// n_kv_head = n_head (MHA), 2 (GQA) and 1 (MQA), the SwiGLU feed-forward, and one whole LLaMA block.
/// Part 2 checks EVERY parameter of a tiny full LLaMA through the real loss (GQA with a separate output
/// matrix, MQA with tied embeddings).
/// Part 3 checks RoPE's two defining properties:
///     - it is a rotation (lengths don't change), and
///     - the score q_m · k_n depends only on the offset m - n (relative position).
///
/// Relative errors should be tiny (< 1e-6). Try breaking a line (for example, take one head instead of
/// the sum over the group in Attention::backward, or drop the -1 in RoPE::backward) and run it again.
///
///     ./run llama/gradient_check
#include "llama/llama.hpp"

using namespace llama;

namespace {

int checks = 0;
double worst = 0;  // the largest relative error of a gradient

/// One line per check.
bool report(const std::string& name, const Shape& shape, double error, double tolerance = 1e-6) {
    ++checks;
    print("  {:34s} shape={:14s} relative error = {:.2e}  {}", name, shape_str(shape), error, error < tolerance ? "OK" : "FAIL");
    return error < tolerance;
}

template <class F> ArrD numerical_grad(const F& loss, ArrD& w, double eps = 1e-5) {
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
/// ‖a - n‖ / (‖a‖ + ‖n‖) over the whole array (../transformer/gradient_check.cpp says why not element
/// by element), for our gradient a and the numerical one n.
template <class F> bool check_grad(const std::string& name, const ArrD& ours, const F& loss, ArrD& w) {
    const ArrD numerical = numerical_grad(loss, w);
    const double error = norm(ours - numerical) / std::max(1e-20, norm(ours) + norm(numerical));
    worst = std::max(worst, error);
    return report(name, w.shape(), error);
}

/// Bigger random weights than the usual start values, so that no gradient is almost 0 by accident.
void randomize(const Params<double>& params, Generator& rng, double scale) {
    for (const Param<double>& p : params) {
        const ArrD z = randn(rng, p.value->shape());
        *p.value = p.value->ndim() == 1 ? 1.0 + z * 0.3 : z * scale;  // gains stay near 1
    }
}

/// dL/dx and dL/d(every parameter) for L = Σ layer(x) ⊙ G.
template <class L> bool check_layer(const std::string& name, L& layer, ArrD x, Generator& rng) {
    const ArrD G = randn(rng, layer.forward(x).shape());
    const ArrD dx = layer.backward(G);
    const auto loss = [&] { return sum(layer.forward(x) * G); };
    bool ok = check_grad(name + "  input x", dx, loss, x);
    for (const Param<double>& p : layer.params()) ok &= check_grad(name + "  " + p.name, *p.grad, loss, *p.value);
    return ok;
}

bool part1_layers() {
    const i64 B = 2, T = 5, C = 16, nh = 4;
    print("Part 1: each layer on its own (B={}, T={}, C={}, {} query heads of size {})\n", B, T, C, nh, C / nh);
    Generator rng(0);
    bool ok = true;

    RMSNorm<double> norm(C);
    randomize(norm.params(), rng, 0.5);
    ok &= check_layer("RMSNorm", norm, randn(rng, {B, T, C}) * 2.0 + 0.5, rng);

    RoPE<double> rope(C / nh);
    ok &= check_layer("RoPE", rope, randn(rng, {B, nh, T, C / nh}), rng);

    for (const i64 nkv : {nh, i64{2}, i64{1}}) {
        const std::string kind = nkv == nh ? "MHA" : nkv == 1 ? "MQA" : "GQA";
        Attention<double> attn(C, nh, nkv, rng);
        randomize(attn.params(), rng, 0.5);
        const ArrD x = randn(rng, {B, T, C});
        ok &= check_layer(f("Attn {} n_kv={}", kind, nkv), attn, x, rng);
        // The causal mask: the output at position 0 may only depend on the input at position 0.
        attn.forward(x);
        ArrD G({B, T, C});
        G.set_slice(0, ArrD({B, 1, C}, 1.0), 1);
        const double leak = max(abs(attn.backward(G).slice(1, T, 1)));
        print("  {:34s} d(out[0])/d(x[1:]) = {:.1e}  {}  (the future can't influence the past)", "Attn " + kind + " causal mask", leak, leak == 0 ? "OK" : "FAIL");
        ok &= leak == 0;
        ++checks;
    }

    FeedForward<double> ffn(C, 24, rng);
    randomize(ffn.params(), rng, 0.5);
    ok &= check_layer("SwiGLU", ffn, randn(rng, {B, T, C}), rng);

    Config c;
    c.d_model = C, c.n_head = nh, c.n_kv_head = 2, c.ffn_hidden = 24;
    Block<double> block(c, rng, 0.5);
    randomize(block.params(), rng, 0.5);
    ok &= check_layer("Block (GQA)", block, randn(rng, {B, T, C}), rng);
    return ok;
}

bool part2_full_model(i64 n_kv_head, bool tie) {
    Generator rng(0);
    Config c;
    c.vocab_size = 7, c.n_kv_head = n_kv_head, c.d_model = 16, c.block_size = 5, c.ffn_hidden = 16, c.tie_weights = tie;
    LLaMA<double> model(c);
    randomize(model.params(), rng, 0.3);
    const ArrI idx = randint(rng, 0, c.vocab_size, {2, c.block_size}), targets = randint(rng, 0, c.vocab_size, {2, c.block_size});
    print("\nPart 2: every parameter of a tiny LLaMA through the real loss (V={}, L={}, heads={}, kv heads={}, d={}, T={}, {} embeddings, {} params)\n",
          c.vocab_size, c.n_layer, c.n_head, c.n_kv_head, c.d_model, c.block_size, tie ? "TIED" : "separate", model.n_params());
    const auto loss = [&] { return model.loss(idx, targets); };
    loss();
    model.backward();
    bool ok = true;
    for (const Param<double>& p : model.params()) ok &= check_grad(p.name, *p.grad, loss, *p.value);
    return ok;
}

bool part3_rope_properties() {
    const i64 hs = 16;
    print("\nPart 3: RoPE properties (head size {}, base 10000)\n", hs);
    Generator rng(0);
    const ArrD q = randn(rng, {1, hs}), k = randn(rng, {1, hs});
    const auto at = [&](const ArrD& v, i64 m) { return rope_rotate(v, rope_angles<double>(m, 1, hs)); };  // v placed at position m

    double stretch = 0;
    for (const i64 m : {1, 7, 1000}) stretch = std::max(stretch, std::abs(norm(at(q, m)) / norm(q) - 1));
    bool ok = report("rotation keeps the norm", {hs}, stretch, 1e-12);
    // The same offset m - n at very different absolute positions must give the same score.
    double change = 0;
    for (const i64 offset : {0, 1, 5, 31}) {
        const double base = dot(at(q, offset), at(k, 0));
        for (const i64 n : {3, 100, 4321}) change = std::max(change, std::abs(dot(at(q, n + offset), at(k, n)) - base) / std::abs(base));
    }
    ok &= report("q_m·k_n depends only on m - n", {hs}, change, 1e-9);
    // ...and it does change with the offset (otherwise the check above would say nothing).
    std::vector<double> scores;
    for (i64 m = 0; m < 8; ++m) scores.push_back(dot(at(q, m), at(k, 0)));
    const auto [lo, hi] = std::minmax_element(scores.begin(), scores.end());
    const double range = *hi - *lo;
    print("  {:34s} range over m-n = 0..7: {:.2f}  {}", "score varies with the offset", range, range > 0.1 ? "OK" : "FAIL");
    ++checks;
    return ok && range > 0.1;
}

}  // namespace

int main() {
    bool ok = part1_layers();
    ok &= part2_full_model(2, false);
    ok &= part2_full_model(1, true);
    ok &= part3_rope_properties();
    print("\n{} checks, largest relative error of a gradient: {:.1e}", checks, worst);
    print("Gradient check {}", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
