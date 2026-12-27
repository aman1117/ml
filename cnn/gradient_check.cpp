/// Gradient check: compare the hand-written backward() of every CNN layer against numerical gradients
/// from central finite differences:
///
///     dL/dw  ≈  (L(w + eps) - L(w - eps)) / (2 eps)
///
/// Checks, in double precision:
///   - Conv2D with padding 1 and stride 2 (W, b and the input gradient dX)
///   - Conv2D with no padding, stride 1
///   - MaxPool2D (dX: the gradient must go to the argmax only)
///   - GlobalAvgPool and Dense (dX, W, b)
///   - the whole network, flatten head and gap head (every parameter AND dX)
///   - BatchNorm2d of cnn_autograd.hpp, in training mode and in evaluation mode
///
/// For a single layer we use the loss L = Σ out ⊙ R with a fixed random R, so the upstream gradient
/// dout is exactly R. Try breaking a line in Conv2D::backward() or col2im() and re-run to see the check
/// fail.
///
///     ./run cnn/gradient_check
#include "cnn/cnn.hpp"
#include "cnn/cnn_autograd.hpp"

using namespace cnn;

namespace {

/// Central differences. eps = 1e-4 (not 1e-5) keeps the round-off of L(w + eps) - L(w - eps), about
/// 1e-16·L/eps, near 1e-12. Inputs are random, so a 1e-4 step practically never crosses a ReLU kink or
/// changes a max-pool winner.
template <class F> ArrD numerical_grad(F loss, ArrD& x, double eps = 1e-4) {
    ArrD grad(x.shape());
    for (i64 i = 0; i < x.size(); ++i) {
        const double old = x[i];
        x[i] = old + eps;
        const double up = loss();
        x[i] = old - eps;
        const double down = loss();
        x[i] = old;
        grad[i] = (up - down) / (2 * eps);
    }
    return grad;
}

/// The largest error relative to the gradient. Gradients below 1e-4 are measured against 1e-4: global
/// average pooling makes some input gradients as small as 1e-6, and the round-off does not shrink with
/// them.
bool report(const std::string& name, const ArrD& analytic, const ArrD& numeric) {
    const double err = max(abs(analytic - numeric) / maximum(abs(analytic) + abs(numeric), 1e-4));
    const bool ok = err < 1e-6;
    print("  {:22s} shape={:15s} max relative error = {:.2e}  {}", name, shape_str(analytic.shape()), err, ok ? "OK" : "FAIL");
    return ok;
}

/// L = Σ layer(x) ⊙ R  →  dL/dout = R. Checks dX and every parameter of the layer.
bool check_layer(const std::string& title, Layer& layer, ArrD x, Generator& rng) {
    print("{}", title);
    const ArrD R = randn(rng, layer.forward(x).shape());
    const ArrD dx = layer.backward(R);
    const auto loss = [&] { return sum(layer.forward(x) * R); };
    bool ok = report("dX", dx, numerical_grad(loss, x));
    for (const Param& p : layer.params()) ok &= report(p.name, *p.grad, numerical_grad(loss, *p.value));
    return ok;
}

bool check_network(const std::string& head, Generator& rng) {
    print("Full network (head = {}), softmax cross-entropy loss", head);
    CNN model({.n_classes = 4, .size = 8, .c1 = 3, .c2 = 4, .head = head}, 1);
    for (const Param& p : model.params())  // non-zero biases, so that every path is exercised
        if (p.value->ndim() == 1) *p.value += randn(rng, p.value->shape()) * 0.1;
    ArrD x = randn(rng, {3, 1, 8, 8});
    const ArrI y = randint(rng, 0, 4, {3});
    const auto loss = [&] { return softmax_cross_entropy(model.forward(x), y).value; };

    const ArrD dx = model.backward(softmax_cross_entropy(model.forward(x), y).dlogits);
    bool ok = true;
    for (const Param& p : model.params()) ok &= report(p.name, *p.grad, numerical_grad(loss, *p.value));
    return report("dX (the input image)", dx, numerical_grad(loss, x)) && ok;
}

/// BatchNorm is an operation of the autograd engine: backward() calls the pullback under test.
bool check_batch_norm(Generator& rng) {
    cnn_autograd::BatchNorm2d<double> bn(2);
    const Tensor<double> z = parameter(randn(rng, {3, 2, 4, 4}) * 3.0 + 2.0);

    print("BatchNorm2d, 2 channels: what comes out");
    const auto stats = cnn_autograd::channel_stats(bn(z).value());  // γ = 1 and β = 0 at the start
    const double off = std::max(max(abs(stats.mean)), max(abs(stats.var - 1.0)));
    const bool normal = off < 1e-5;  // not exactly 1, because of ε in √(var + ε)
    print("  mean 0 and variance 1 in every channel   max difference = {:.2e}  {}", off, normal ? "OK" : "FAIL");

    bool ok = normal;
    for (const bool training : {true, false}) {
        print("BatchNorm2d, {}", training ? "training mode (mean and variance of the batch)" : "evaluation mode (running averages)");
        bn.train(training);
        const std::vector<std::pair<std::string, Tensor<double>>> inputs = {{"dX", z}, {"gamma", bn.gamma}, {"beta", bn.beta}};
        for (Tensor<double> t : {bn.gamma, bn.beta}) t.value() = randn(rng, t.shape());
        for (auto [name, t] : inputs) t.zero_grad();
        const ArrD R = randn(rng, z.shape());
        const auto loss = [&] { return sum(bn(z) * R); };
        loss().backward();
        for (auto [name, t] : inputs) ok &= report(name, t.grad(), numerical_grad([&] { return loss().item(); }, t.value()));
    }
    return ok;
}

}  // namespace

int main() {
    Generator rng(0);
    bool ok = true;
    // Random real-valued inputs: max-pool ties and ReLU kinks at exactly 0 then have probability ~0, so
    // finite differences are valid everywhere.
    {
        Conv2D conv(2, 3, {.k = 3, .stride = 2, .pad = 1}, rng);
        ok &= check_layer("Conv2D 3x3, C_in=2 → C_out=3, pad=1, stride=2", conv, randn(rng, {2, 2, 7, 7}), rng);
    }
    {
        Conv2D conv(2, 3, {.k = 3}, rng);
        conv.b = randn(rng, {3});
        ok &= check_layer("Conv2D 3x3, C_in=2 → C_out=3, pad=0, stride=1", conv, randn(rng, {2, 2, 6, 6}), rng);
    }
    MaxPool2D pool(2);
    ok &= check_layer("MaxPool2D 2x2", pool, randn(rng, {2, 3, 6, 6}), rng);
    GlobalAvgPool average;
    ok &= check_layer("GlobalAvgPool", average, randn(rng, {2, 3, 4, 4}), rng);
    Dense dense(5, 4, rng);
    dense.b = randn(rng, {4});
    ok &= check_layer("Dense 5 → 4", dense, randn(rng, {3, 5}), rng);
    ok &= check_network("flatten", rng);
    ok &= check_network("gap", rng);
    ok &= check_batch_norm(rng);

    print("\nGradient check {}", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
