/// Gradient check for the tool router: compare every hand-written backward() in router.hpp with numerical
/// gradients from central finite differences (double precision):
///
///     dL/dw ≈ (L(w + eps) - L(w - eps)) / (2 * eps)
///
/// Part 1 checks each layer ON ITS OWN (input AND parameters) with the trick L = Σ (layer(x) ⊙ G) for a
/// fixed random G, so dL/d(output) = G: Linear, ReLU, softmax + cross-entropy.
/// Part 2 checks EVERY parameter of a small Router through the real loss, on real hashed bag-of-words
/// features of real requests from router_train.jsonl.
///
/// If backward() is correct the relative error is tiny (< 1e-6). Try breaking a line in a backward() (e.g. drop
/// the `-= T{1}` in cross_entropy, or return `dy` from ReLU::backward) and re-run: the check fails.
///
///     ./run agents/gradient_check
#include "agents/router.hpp"

using namespace agents;

const double EPS = 1e-5, TOLERANCE = 1e-6;

template <class F>
ArrD numerical_grad(F loss, ArrD& w) {
    ArrD grad(w.shape());
    for (i64 i = 0; i < w.size(); ++i) {
        const double old = w[i];
        w[i] = old + EPS;
        const double up = loss();
        w[i] = old - EPS;
        const double down = loss();
        w[i] = old;
        grad[i] = (up - down) / (2 * EPS);
    }
    return grad;
}

/// ‖a − b‖ / (‖a‖ + ‖b‖) over the whole array (robust to entries that are exactly 0).
double rel_error(const ArrD& a, const ArrD& b) { return norm(a - b) / std::max(1e-20, norm(a) + norm(b)); }

bool report(const std::string& name, const ArrD& analytic, const ArrD& numerical) {
    const double err = rel_error(analytic, numerical);
    print("  {:34s} shape={:12s} relative error = {:.2e}  {}", name, shape_str(analytic.shape()), err,
          err < TOLERANCE ? "OK" : "FAIL");
    return err < TOLERANCE;
}

/// The layer's input first, then its parameters {name, value, gradient}.
template <class Layer>
bool check_layer(const std::string& name, Layer& layer, ArrD x, Generator& rng,
                 const std::vector<Router<double>::Param>& params) {
    const ArrD G = randn(rng, layer.forward(x).shape());
    const auto loss = [&] { return sum(layer(x) * G); };
    const ArrD dx = layer.backward(G);
    bool ok = report(name + "  input x", dx, numerical_grad(loss, x));
    for (const auto& p : params) ok &= report(name + "  " + p.name, *p.grad, numerical_grad(loss, *p.value));
    return ok;
}

bool part1() {
    print("Part 1: each layer on its own (N=5)\n");
    Generator rng(0);
    Linear<double> linear(7, 4, rng);
    linear.b = randn(rng, {4});
    const ArrD x = randn(rng, {5, 7});
    bool ok = check_layer("Linear", linear, x, rng, {{"W", &linear.W, &linear.dW}, {"b", &linear.b, &linear.db}});

    // Keep inputs away from 0, where ReLU has a kink and finite differences straddle it.
    ReLU<double> relu;
    ok &= check_layer("ReLU", relu, randn(rng, {5, 6}).map([](double v) { return std::fabs(v) < 0.1 ? 0.3 : v; }), rng,
                      {});

    ArrD logits = randn(rng, {5, N_LABELS}) * 2.0;
    const ArrI y = randint(rng, 0, N_LABELS, {5});
    const auto loss = [&] { return cross_entropy(logits, y).value; };
    return report("softmax + cross-entropy", cross_entropy(logits, y).dlogits, numerical_grad(loss, logits)) && ok;
}

bool part2() {
    const Examples all = load_examples("router_train.jsonl");
    const std::vector<std::string> texts(all.texts.begin(), all.texts.begin() + 6);
    const ArrI y = all.y.slice(0, 6);
    const i64 D = 64, H = 8;
    Router<double> model(D, H);
    Generator rng(0);
    for (const auto& p : model.params()) *p.value = randn(rng, p.value->shape()) * 0.5;
    const ArrD X = featurize<double>(texts, D);
    print(
        "\nPart 2: every parameter of a small Router through the real loss (D={} hash buckets, H={}, {} real "
        "requests)\n",
        D, H, texts.size());

    model.loss(X, y);
    model.backward();
    const auto loss = [&] { return cross_entropy(model.logits(X), y).value; };
    bool ok = true;
    for (const auto& p : model.params()) ok &= report(p.name, *p.grad, numerical_grad(loss, *p.value));
    print("  ({:.0%} of (example, hidden unit) pairs are inactive: ReLU passes no gradient through them)",
          mean(model.fc1(X) <= 0.0));
    return ok;
}

int main() {
    const bool one = part1(), two = part2();
    print("\nGradient check {}", one && two ? "PASSED" : "FAILED");
    return one && two ? 0 : 1;
}
