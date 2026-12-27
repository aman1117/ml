/// Gradient check: compare the hand-written attention backward passes of attention.hpp against
/// numerical gradients from central differences:
///
///     dL/dw ≈ (L(w + eps) - L(w - eps)) / (2 * eps)
///
/// Checked:
///   1. scaled dot-product attention: dQ, dK, dV (batched), without a mask, with a padding mask and
///      with a causal mask,
///   2. additive (Bahdanau) attention: dq, dK, dV, dW_q, dW_k, dv (with a mask),
///   3. every parameter of the key-value retrieval model (end to end, through the embedding
///      lookups, the attention and the softmax + cross-entropy).
///
/// For 1 and 2 the "loss" is L = Σ Out ⊙ R with a fixed random R, so dOut = R. Everything is
/// double. Try breaking a line of a backward function and run it again.
///
///     ./run attention/gradient_check
#include "attention/attention.hpp"

using namespace attention;

namespace {

constexpr double TOL = 1e-6;

template <class F> ArrD numerical_grad(F loss, ArrD& param, double eps = 1e-5) {
    ArrD grad(param.shape());
    for (i64 i = 0; i < param.size(); ++i) {
        const double old = param[i];
        param[i] = old + eps;
        const double up = loss();
        param[i] = old - eps;
        const double down = loss();
        param[i] = old;
        grad[i] = (up - down) / (2 * eps);
    }
    return grad;
}

double rel_error(const ArrD& a, const ArrD& b) { return max(abs(a - b) / maximum(abs(a) + abs(b), 1e-12)); }

/// One array to check: nudge `param` and compare the change of the loss with `grad`.
struct Case {
    std::string name;
    ArrD* param;
    const ArrD* grad;
};
template <class F> bool check(const std::string& label, F loss, const std::vector<Case>& cases) {
    bool ok = true;
    for (const auto& [name, param, grad] : cases) {
        const double err = rel_error(*grad, numerical_grad(loss, *param));
        ok &= err < TOL;
        print("  {:<22} {:<6} shape={:12} max relative error = {:.2e}  {}", label, name, shape_str(param->shape()), err,
              err < TOL ? "OK" : "FAIL");
    }
    return ok;
}

/// A mask must do its job: blocked keys get weight exactly 0, and every row still sums to 1.
bool mask_works(const std::string& label, const ArrD& A, const Mask& mask) {
    const Mask allowed = broadcast_to(mask, A.shape());
    const ArrD totals = sum(A, -1);
    bool ok = allclose(totals, ones(totals.shape()), 1e-12);
    for (i64 i = 0; i < A.size(); ++i) ok &= allowed[i] || A[i] == 0;
    if (!ok) print("  {:<22} FAIL: a blocked key got attention, or a row does not sum to 1", label);
    return ok;
}

bool check_scaled_dot_product(const std::string& label, const Mask& mask, Generator& rng, i64 n = 3) {
    const i64 B = 2, m = 5, d = 4, d_v = 3;
    ArrD Q = randn(rng, {B, n, d}), K = randn(rng, {B, m, d}), V = randn(rng, {B, m, d_v});
    const ArrD R = randn(rng, {B, n, d_v});  // L = Σ Out ⊙ R, so dOut = R

    const Attended r = scaled_dot_product_attention(Q, K, V, mask);
    const QKVGrads g = scaled_dot_product_attention_backward(R, r);
    const auto loss = [&] { return sum(scaled_dot_product_attention(Q, K, V, mask).out * R); };
    const bool ok = check(label, loss, {{"dQ", &Q, &g.dQ}, {"dK", &K, &g.dK}, {"dV", &V, &g.dV}});
    return (mask.empty() || mask_works(label, r.A, mask)) && ok;
}

bool check_additive(Generator& rng) {
    const i64 B = 2, n = 3, m = 4, d_q = 5, d_k = 4, d_a = 6, d_v = 3;
    ArrD q = randn(rng, {B, n, d_q}), K = randn(rng, {B, m, d_k}), V = randn(rng, {B, m, d_v});
    AdditiveWeights w;
    w.W_q = randn(rng, {d_q, d_a}) * 0.5;
    w.W_k = randn(rng, {d_k, d_a}) * 0.5;
    w.v = randn(rng, {d_a});
    const Mask mask({B, 1, m}, {1, 1, 1, 1,    // example 0: 4 real keys
                                1, 1, 0, 0});  // example 1: 2 real keys and 2 pads
    const ArrD R = randn(rng, {B, n, d_v});

    const AdditiveAttended r = additive_attention(q, K, V, w, mask);
    const AdditiveGrads g = additive_attention_backward(R, r, w);
    const auto loss = [&] { return sum(additive_attention(q, K, V, w, mask).out * R); };
    const bool ok = check("additive + mask", loss, {{"dq", &q, &g.dq}, {"dK", &K, &g.dK}, {"dV", &V, &g.dV},
                                                    {"dW_q", &w.W_q, &g.dw.W_q}, {"dW_k", &w.W_k, &g.dw.W_k}, {"dv", &w.v, &g.dw.v}});
    return mask_works("additive + mask", r.A, mask) && ok;
}

bool check_kv_model(Generator& rng) {
    KVModel model(6);
    for (ArrD* p : model.w.all()) *p = randn(rng, p->shape()) * 0.7;  // bigger, non-zero weights so every path carries gradient
    const KVBatch batch = make_kv_batch(6, rng, 2, 5);

    const KVWeights g = model.loss_and_grads(batch).grads;
    const auto loss = [&] { return model.loss(batch); };
    std::vector<Case> cases;
    for (std::size_t k = 0; k < KVWeights::names.size(); ++k) cases.push_back({KVWeights::names[k], model.w.all()[k], g.all()[k]});
    return check("KV retrieval model", loss, cases);
}

}  // namespace

int main() {
    Generator rng(0);
    const Mask padding({2, 1, 5}, {1, 1, 1, 0, 0,    // (B, 1, m): each example has its own length
                                   1, 1, 1, 1, 0});
    const Mask causal = tril(Mask({5, 5}, 1));  // (n, m): query i sees keys 0..i

    print("Scaled dot-product attention  softmax(Q Kᵀ / √d) V");
    bool ok = check_scaled_dot_product("no mask", {}, rng);
    ok &= check_scaled_dot_product("padding mask", padding, rng);
    ok &= check_scaled_dot_product("causal mask (self)", causal, rng, 5);
    print("\nAdditive (Bahdanau) attention  vᵀ tanh(q W_q + k W_k)");
    ok &= check_additive(rng);
    print("\nKey-value retrieval model (embeddings → attention → linear → cross-entropy)");
    ok &= check_kv_model(rng);

    print("\nGradient check {}", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
