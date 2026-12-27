/// Backpropagation by hand, with plain numbers: no matrices, no loops.
///
/// A tiny network with 2 inputs, 1 hidden neuron and 1 output:
///
///     z1   = w1*x1 + w2*x2 + b1        (weighted sum)
///     h    = tanh(z1)                  (activation)
///     yhat = w3*h + b2                 (output)
///     L    = 0.5 * (yhat - y)^2        (loss: how wrong we are)
///
/// We compute every derivative with the chain rule, check it numerically, and take one
/// gradient-descent step to show the loss going down.
///
///     ./run mlp/backprop_by_hand
#include <cmath>

#include "common/dict.hpp"
#include "common/fmt.hpp"

using namespace lab;
using Params = Dict<std::string, double>;

const double x1 = 1.0, x2 = -2.0, y = 0.5;  // one training example and its target

struct Pass {
    double z1, h, yhat, L;
};

Pass forward(const Params& p, bool verbose = false) {
    const double w1 = p.at("w1"), w2 = p.at("w2"), b1 = p.at("b1"), w3 = p.at("w3"), b2 = p.at("b2");
    const double z1 = w1 * x1 + w2 * x2 + b1;
    const double h = std::tanh(z1);
    const double yhat = w3 * h + b2;
    const double L = 0.5 * (yhat - y) * (yhat - y);
    if (verbose) {
        print("FORWARD PASS (compute the prediction and the loss)");
        print("  z1   = w1*x1 + w2*x2 + b1 = {}*{} + {}*{} + {} = {:.4f}", w1, x1, w2, x2, b1, z1);
        print("  h    = tanh(z1)           = {:.4f}", h);
        print("  yhat = w3*h + b2          = {}*{:.4f} + {} = {:.4f}", w3, h, b2, yhat);
        print("  L    = 0.5*(yhat - y)^2   = 0.5*({:.4f} - {})^2 = {:.4f}\n", yhat, y, L);
    }
    return {z1, h, yhat, L};
}

int main() {
    Params p = {{"w1", 0.3}, {"w2", -0.1}, {"b1", 0.0}, {"w3", 0.8}, {"b2", 0.1}};
    const auto [z1, h, yhat, L] = forward(p, true);

    print("BACKWARD PASS (chain rule, from the loss back to each weight)");
    const double dL_dyhat = yhat - y;
    print("  dL/dyhat = yhat - y                 = {:.4f}", dL_dyhat);
    const double dL_dw3 = dL_dyhat * h, dL_db2 = dL_dyhat * 1.0;
    print("  dL/dw3   = dL/dyhat * h             = {:.4f}", dL_dw3);
    print("  dL/db2   = dL/dyhat * 1             = {:.4f}", dL_db2);
    const double dL_dh = dL_dyhat * p.at("w3");
    print("  dL/dh    = dL/dyhat * w3            = {:.4f}", dL_dh);
    const double dL_dz1 = dL_dh * (1 - h * h);
    print("  dL/dz1   = dL/dh * (1 - h^2)        = {:.4f}   (tanh' = 1 - tanh^2)", dL_dz1);
    const double dL_dw1 = dL_dz1 * x1, dL_dw2 = dL_dz1 * x2, dL_db1 = dL_dz1 * 1.0;
    print("  dL/dw1   = dL/dz1 * x1              = {:.4f}", dL_dw1);
    print("  dL/dw2   = dL/dz1 * x2              = {:.4f}", dL_dw2);
    print("  dL/db1   = dL/dz1 * 1               = {:.4f}\n", dL_db1);
    const Params grads = {{"w1", dL_dw1}, {"w2", dL_dw2}, {"b1", dL_db1}, {"w3", dL_dw3}, {"b2", dL_db2}};

    print("CHECK: nudge each weight a tiny bit and see how much L changes");
    const double eps = 1e-6;
    for (const auto& [k, value] : p) {
        Params plus = p, minus = p;
        plus[k] += eps;
        minus[k] -= eps;
        const double numeric = (forward(plus).L - forward(minus).L) / (2 * eps);
        print("  {}: chain rule {: .6f}   numerical {: .6f}", k, grads.at(k), numeric);
    }

    const double lr = 0.5;
    print("\nGRADIENT DESCENT STEP (lr = {}): w = w - lr * dL/dw", lr);
    for (auto& [k, value] : p) {
        const double updated = value - lr * grads.at(k);
        print("  {}: {: .4f} -> {: .4f}", k, value, updated);
        value = updated;
    }
    const Pass after = forward(p);
    print("\nprediction {:.4f} -> {:.4f} (target {})", yhat, after.yhat, y);
    print("loss       {:.4f} -> {:.4f}   the loss went down, so the network learned a bit.", L, after.L);
}
