/// Gradient check: compare the backprop gradients of mlp.hpp against numerical gradients from
/// central finite differences:
///
///     dL/dw  ~  (L(w + eps) - L(w - eps)) / (2 eps)
///
/// Checks every activation function, with L2 regularization switched on. Try breaking a line in
/// MLP::backward() and re-run to see the check fail.
///
///     ./run mlp/gradient_check
#include "mlp/mlp.hpp"

using namespace mlp;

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

bool grad_check(const std::string& act, double tol = 1e-6, u64 seed = 0) {
    Generator rng(seed);
    MLP model({4, 6, 5, 3}, act, seed);
    for (ArrD& b : model.b) b = randn(rng, b.shape()) * 0.1;  // non-zero, so every gradient path is exercised
    const ArrD X = randn(rng, {8, 4});
    const ArrI y = randint(rng, 0, 3, {8});
    const double reg = 0.1;

    const Grads g = model.loss_and_grads(X, y, reg).second;
    const auto loss = [&] { return model.loss(X, y, reg); };
    bool ok = true;
    const auto compare = [&](const std::string& name, ArrD& param, const ArrD& grad) {
        const double err = rel_error(grad, numerical_grad(loss, param));
        ok &= err < tol;
        print("  {:7} {}  shape={:7} max relative error = {:.2e}  {}", act, name, shape_str(param.shape()), err, err < tol ? "OK" : "FAIL");
    };
    for (int i = 0; i < model.n_layers(); ++i) {
        compare("W" + std::to_string(i), model.W[i], g.dW[i]);
        compare("b" + std::to_string(i), model.b[i], g.db[i]);
    }
    return ok;
}

int main() {
    // ReLU has a kink at 0. If a unit sits right at it, the numerical gradient can disagree; with
    // random inputs this practically never happens.
    bool ok = true;
    for (const char* act : {"relu", "tanh", "sigmoid"}) ok &= grad_check(act);
    print("\nGradient check {}", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
