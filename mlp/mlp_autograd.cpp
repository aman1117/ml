/// The same MLP on the autograd engine (../autograd/): write only the forward pass, get the
/// gradients for free.
///
/// 1. Copies the weights of the hand-written model (mlp.hpp) and checks that autograd computes
///    exactly the same gradients as our backward(). (Autograd is just automated backprop: the
///    chain rule done for you.)
/// 2. Trains the same network on the spirals with the engine's SGD optimizer.
///
///     ./run mlp/mlp_autograd
#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "mlp/mlp.hpp"

using namespace mlp;

void check_against_hand_written() {
    Generator rng(0);
    const MLP hand({2, 16, 16, 3}, "relu");
    const ArrD X = randn(rng, {10, 2});
    const ArrI y = randint(rng, 0, 3, {10});
    const Grads g = hand.loss_and_grads(X, y).second;

    std::vector<Tensor<double>> W, b;
    Tensor<double> a(X);
    for (int i = 0; i < hand.n_layers(); ++i) {
        W.push_back(parameter(hand.W[i]));
        b.push_back(parameter(hand.b[i]));
        a = linear(a, W[i], b[i]);
        if (i < hand.n_layers() - 1) a = relu(a);
    }
    cross_entropy(a, y).backward();  // autograd runs backprop

    for (int i = 0; i < hand.n_layers(); ++i)
        if (!allclose(W[i].grad(), g.dW[i]) || !allclose(b[i].grad(), g.db[i])) {
            print("layer {}: autograd and the hand-written gradients differ", i);
            std::exit(1);
        }
    print("autograd gradients == our hand-written backprop ✔\n");
}

int main() {
    check_against_hand_written();

    manual_seed(0);
    const auto [tr, val] = train_val_split(make_spiral());
    const ArrF Xtr = tr.X.as<float>(), Xval = val.X.as<float>();

    Linear<float> hidden(2, 64), output(64, 3);  // output: logits; cross_entropy applies the softmax
    const auto model = [&](const ArrF& X) { return output(relu(hidden(Tensor<float>(X)))); };
    // weight_decay = L2 regularization, the same as --reg in mlp.cpp
    SGD<float> opt({hidden.W, hidden.b, output.W, output.b}, 0.5, 0.0, 1e-3);

    for (int epoch = 1; epoch <= 300; ++epoch) {
        const std::vector<i64> perm = torch_rng().randperm(Xtr.dim(0));
        for (std::size_t start = 0; start < perm.size(); start += 32) {
            const std::vector<i64> idx(perm.begin() + static_cast<i64>(start), perm.begin() + static_cast<i64>(std::min(perm.size(), start + 32)));
            Tensor<float> loss = cross_entropy(model(Xtr.take(idx)), tr.y.take(idx));
            opt.zero_grad();   // gradients add up by default, so clear them
            loss.backward();   // backprop
            opt.step();        // gradient descent step
        }
        if (epoch == 1 || epoch % 50 == 0) {
            const NoGrad off;  // no graph needed for evaluation
            const double tr_acc = mean(equal(argmax(model(Xtr).value(), 1), tr.y));
            const Tensor<float> logits = model(Xval);
            print("epoch {:4d} | train acc {:.1%} | val loss {:.3f} acc {:.1%}", epoch, tr_acc, cross_entropy(logits, val.y).item(), mean(equal(argmax(logits.value(), 1), val.y)));
        }
    }
}
