/// Gradient check: compare the hand-written BPTT gradients of lstm::LSTM and lstm::GRU with
/// numerical gradients from central finite differences:
///
///     dL/dw  ~  (L(w + eps) - L(w - eps)) / (2 eps)
///
/// Checks every parameter of both cells AND the initial state (h0, c0), whose gradient is what would
/// flow into the previous chunk without truncation. If backward() is correct, every relative error
/// is tiny (< 1e-6). Try breaking a line in LSTM::backward() (e.g. drop "+ dc_next") and re-run.
///
///     ./run lstm/gradient_check
#include "lstm/lstm.hpp"

using namespace lstm;

namespace {

template <class F>
ArrD numerical_grad(F loss, ArrD& param, double eps = 1e-5) {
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

/// Relative error of the whole array: ‖a - b‖ / (‖a‖ + ‖b‖).
///
/// Not element by element: finite differences carry about 1e-10 of absolute round-off, so a tiny
/// gradient entry like 1e-4 would get a meaningless ratio of 1e-6. A real bug moves this number
/// above 1e-3. Same choice as in ../transformer/gradient_check.cpp.
double rel_error(const ArrD& a, const ArrD& b) { return norm(a - b) / std::max(1e-20, norm(a) + norm(b)); }

template <class Cell>
bool grad_check(double tol = 1e-6, u64 seed = 0) {
    const i64 V = 6, H = 5;
    const std::size_t T = 8;
    Generator rng(seed);
    Cell model(V, H, seed);
    // Larger weights than the training init, so every gate is far from 0.5 and every gradient path
    // is exercised.
    for (ArrD* p : model.w.all()) *p = randn(rng, p->shape()) * 0.5;
    const std::vector<i64> inputs = rng.integers(0, V, T), targets = rng.integers(0, V, T);
    typename Cell::State state = model.start();
    for (ArrD* s : state.all()) *s = randn(rng, {H}) * 0.5;

    const auto loss = [&] { return forward(model, inputs, targets, state).loss; };
    typename Cell::Grads grads = model.backward(forward(model, inputs, targets, state).cache);

    bool ok = true;
    const auto compare = [&](const char* name, ArrD& param, const ArrD& grad) {
        const double err = rel_error(grad, numerical_grad(loss, param));
        ok &= err < tol;
        print("  {:5} shape={:8} relative error = {:.2e}  {}", name, shape_str(param.shape()), err,
              err < tol ? "OK" : "FAIL");
    };
    print("{} (V={}, H={}, T={} steps)", upper(Cell::name), V, H, T);
    const auto w = model.w.all(), dw = grads.w.all();
    for (std::size_t k = 0; k < w.size(); ++k) compare(Cell::Weights::names[k], *w[k], *dw[k]);
    const auto s = state.all(), ds = grads.state.all();
    for (std::size_t k = 0; k < s.size(); ++k) compare(k == 0 ? "h0" : "c0", *s[k], *ds[k]);
    print();
    return ok;
}

}  // namespace

int main() {
    const bool lstm_ok = grad_check<LSTM>(), gru_ok = grad_check<GRU>();
    print("Gradient check {}", lstm_ok && gru_ok ? "PASSED" : "FAILED");
    return lstm_ok && gru_ok ? 0 : 1;
}
