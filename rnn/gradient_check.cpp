/// Gradient check: compare the gradients of RNN::backward (rnn.hpp) with numerical gradients from
/// central finite differences:
///
///     dL/dw  ~  (L(w + eps) - L(w - eps)) / (2 eps)
///
/// If backward() is correct, the relative error is tiny (< 1e-6). Try breaking a line in backward()
/// and re-run to see the check fail.
///
///     ./run rnn/gradient_check
#include "rnn/rnn.hpp"

using namespace rnn;

bool grad_check(i64 V = 6, i64 H = 8, i64 T = 7, double eps = 1e-5, double tol = 1e-6, u64 seed = 0) {
    Generator rng(seed);
    RNN model(V, H, seed);
    // Larger weights than at the start of training, so that the gradients are not ~0.
    for (ArrD* w : model.w.all()) *w = randn(rng, w->shape()) * 0.5;

    const std::vector<i64> inputs = rng.integers(0, V, static_cast<std::size_t>(T));
    const std::vector<i64> targets = rng.integers(0, V, static_cast<std::size_t>(T));
    const ArrD h0 = randn(rng, {H}) * 0.1;

    const auto loss = [&] { return model.forward(inputs, targets, h0).loss; };
    const Weights grads = model.backward(model.forward(inputs, targets, h0).cache);

    bool ok = true;
    for (int k = 0; k < 5; ++k) {
        ArrD& w = *model.w.all()[k];
        const ArrD& exact = *grads.all()[k];
        double worst = 0;
        for (i64 i = 0; i < w.size(); ++i) {
            const double old = w[i];
            w[i] = old + eps;
            const double up = loss();
            w[i] = old - eps;
            const double down = loss();
            w[i] = old;
            const double numeric = (up - down) / (2 * eps);
            const double size = std::abs(exact[i]) + std::abs(numeric);
            worst = std::max(worst, std::abs(exact[i] - numeric) / std::max(size, 1e-12));
        }
        ok &= worst < tol;
        print("{:5} shape={:8} max relative error = {:.2e}  {}", Weights::names[k], shape_str(w.shape()), worst,
              worst < tol ? "OK" : "FAIL");
    }
    print("\nGradient check {}", ok ? "PASSED" : "FAILED");
    return ok;
}

int main() { return grad_check() ? 0 : 1; }
