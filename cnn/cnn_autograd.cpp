/// The same CNN on the autograd engine (../autograd/).
///
/// 1. Copies the hand-written model's weights into an autograd program and checks that it gives the SAME
///    logits, the SAME parameter gradients and the SAME input gradient dX as our own backward() (both
///    heads: flatten and gap). Also checks that the engine's conv2d equals our im2col convolution for
///    stride 2 and padding 1.
/// 2. Trains the network the idiomatic way (batches, model, optimizer) on the same images, by default
///    with BatchNorm after every conv.
///
///     ./run cnn/cnn_autograd
///     ./run cnn/cnn_autograd --no-bn
///     ./run cnn/cnn_autograd --optim adam --lr 1e-3
#include "cnn/cnn_autograd.hpp"

#include "common/args.hpp"
#include "common/parallel.hpp"

using namespace cnn_autograd;
using cnn::CNN;

namespace {

void expect(bool same, const std::string& what) {
    if (!same) throw std::logic_error("autograd and the hand-written code differ: " + what);
}

void check_conv2d() {
    Generator rng(1);
    const ArrD x = randn(rng, {2, 3, 9, 9});
    cnn::Conv2D ours(3, 5, {.k = 3, .stride = 2, .pad = 1}, rng);
    ours.b = randn(rng, {5});
    const ArrD y = conv2d(Tensor<double>(x), Tensor<double>(ours.W), Tensor<double>(ours.b), 2, 1).value();
    expect(allclose(ours.forward(x), y), "conv2d");
    print("autograd conv2d == our im2col conv (C_in 3 → C_out 5, k 3, stride 2, pad 1): {} → {} ✔", shape_str(x.shape()), shape_str(y.shape()));
    print("  (both are CROSS-correlation: the kernel is NOT flipped, unlike math convolution)\n");
}

void check_against_hand_written(const std::string& head) {
    Generator rng(0);
    CNN by_hand({.head = head});
    for (const cnn::Param& p : by_hand.params())  // non-zero biases, so that every path is tested
        if (p.value->ndim() == 1) *p.value += randn(rng, p.value->shape()) * 0.1;
    const cnn::Images d = cnn::make_shapes(16, {.seed = 5});  // real shape images

    const ArrD logits = by_hand.forward(d.X);
    const cnn::Loss loss = cnn::softmax_cross_entropy(logits, d.y);
    const ArrD dx = by_hand.backward(loss.dlogits);

    const Twin automatic(by_hand);
    const Tensor<double> x = parameter(d.X), t_logits = automatic(x), t_loss = cross_entropy(t_logits, d.y);
    t_loss.backward();  // the engine finds the way back through linear, pool, relu and conv by itself

    expect(allclose(t_logits.value(), logits), "logits");
    expect(std::abs(t_loss.item() - loss.value) < 1e-8, "loss");
    const std::vector<cnn::Param> params = by_hand.params();
    for (const cnn::Param& p : params) expect(allclose(automatic.weights.at(p.name).grad(), *p.grad), "gradient of " + p.name);
    expect(allclose(x.grad(), dx), "dX");
    print("head={:7s}: logits, loss, all {} parameter gradients and dX match autograd ✔  (max logit diff {:.1e})", head, params.size(),
          max_abs_diff(t_logits.value(), logits));
}

// The numbers of the training run: double, not float. With BatchNorm and this learning rate small
// differences grow fast: in float, two correct programs that agree to 7 digits in the first steps differ
// by 2% after 45 steps, so another compiler or CPU would print other numbers than the README. In double
// the differences stay far behind the printed digits.
using Real = double;

cnn::Score evaluate(ShapeCNN<Real>& model, const cnn::Images& d) {
    const NoGrad no_grad;
    model.eval();  // BN uses its running averages, not the statistics of this batch
    const Tensor<Real> logits = model(Tensor<Real>(d.X));
    return {cross_entropy(logits, d.y).item(), mean(equal(argmax(logits.value(), 1), d.y))};
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Train the CNN with automatic gradients, with or without BatchNorm.");
    const bool no_bn = args.flag("--no-bn", "train without BatchNorm");
    const std::string optim = args.choice("--optim", "sgd", {"sgd", "adam"});
    const double lr = args.real("--lr", 0.02);
    const i64 epochs = args.integer("--epochs", 15), batch_size = args.integer("--batch-size", 32);
    args.done();
    set_num_threads(1);  // the arrays are tiny: starting threads would cost more than it saves

    check_conv2d();
    for (const char* head : {"flatten", "gap"}) check_against_hand_written(head);
    print();

    manual_seed(0);
    const auto [train, val] = cnn::default_data();
    ShapeCNN<Real> model(!no_bn);
    std::unique_ptr<Optimizer<Real>> opt;
    if (optim == "sgd") opt = std::make_unique<SGD<Real>>(model.parameters(), lr, 0.9);
    else opt = std::make_unique<Adam<Real>>(model.parameters(), lr);
    print("ShapeCNN, BatchNorm {}, {} lr {}, {:,} parameters", no_bn ? "off" : "on", optim, lr, model.n_params());
    print("{}\n", model.describe());

    const double t0 = now();
    for (i64 epoch = 1; epoch <= epochs; ++epoch) {
        model.train();  // BN uses the statistics of each batch and updates its running averages
        double total = 0, correct = 0;
        for (const std::vector<i64>& rows : shuffled_batches(train.size(), batch_size)) {
            const cnn::Images batch = cnn::pick_rows(train, rows);
            const Tensor<Real> logits = model(Tensor<Real>(batch.X)), loss = cross_entropy(logits, batch.y);
            opt->zero_grad();
            loss.backward();
            opt->step();
            total += loss.item() * static_cast<double>(batch.size());
            correct += static_cast<double>(count_true(equal(argmax(logits.value(), 1), batch.y)));
        }
        const double n = static_cast<double>(train.size());
        const cnn::Score v = evaluate(model, val);
        print("epoch {:3d} | train loss {:.3f} acc {:6.1%} | val loss {:.3f} acc {:6.1%}", epoch, total / n, correct / n, v.loss, v.accuracy);
    }
    print("training took {:.1f} s", now() - t0);
}
