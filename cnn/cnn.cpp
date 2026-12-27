/// Train the from-scratch CNN (cnn.hpp) on images of shapes and look at what it says about new ones.
///
/// First a self-test: the fast convolution (im2col + one matrix multiply) must give the same numbers
/// as the slow, obvious loops, forward and backward.
///
///     ./run cnn/cnn
///     ./run cnn/cnn --epochs 20 --c1 16 --c2 32
///     ./run cnn/cnn --head gap          (global average pooling instead of flatten)
#include "cnn/cnn.hpp"

#include "common/args.hpp"
#include "common/parallel.hpp"

using namespace cnn;

namespace {

void expect(bool ok, const std::string& what) {
    if (!ok) throw std::logic_error("self-test: " + what);
}

/// The fast im2col code must agree with the loops that follow the formulas word by word.
void self_test() {
    Generator rng(42);
    const ArrD x = randn(rng, {2, 3, 7, 7});
    Conv2D strided(3, 4, {.k = 3, .stride = 2, .pad = 1}, rng);
    strided.b = randn(rng, {4});
    const ArrD out = strided.forward(x);
    expect(allclose(out, conv2d_naive(x, strided.W, strided.b, 2, 1)), "im2col forward != naive loops");
    print("self-test: im2col conv == naive loop conv (stride 2, pad 1, out {}) ✔", shape_str(out.shape()));

    Conv2D conv(3, 4, {.k = 3, .pad = 1}, rng);
    const ArrD dout = randn(rng, conv.forward(x).shape());
    const ArrD dx = conv.backward(dout);
    const ConvGrads slow = conv2d_backward_naive(x, conv.W, dout, 1);
    expect(allclose(conv.dW, slow.dW) && allclose(conv.db, slow.db) && allclose(dx, slow.dx), "im2col backward != naive loops");
    print("self-test: im2col backward == 'dW = correlate(x, dout)', 'dX = correlate(dout, flipped W)' ✔\n");
}

/// Send one image through the network and print the shape, the parameters and the work of each layer.
void print_layers(CNN& model, const Images& data) {
    ArrD x = data.X.slice(0, 1);
    const auto shape = [&] { return shape_str(x.row(0).shape()); };
    print("\nlayer      output shape      params   multiply-adds per image");
    print("{:8s}  {:16s}  {:6d}", "input", shape(), 0);
    i64 total = 0;
    for (auto& [name, layer] : model.layers) {
        x = layer->forward(x);
        i64 params = 0, terms = 0;  // terms: how many products are summed for one output number
        for (const Param& p : layer->params()) {
            params += p.value->size();
            if (p.name == "W") terms = p.value->ndim() == 4 ? p.value->size() / p.value->dim(0) : p.value->dim(0);  // C_in·k·k, or D_in
        }
        const i64 work = x.size() * terms;
        total += work;
        print("{:8s}  {:16s}  {:6d}{}", name, shape(), params, work ? f("   {:9,d}", work) : "");
    }
    print("total parameters: {:,}   total multiply-adds: {:,}", model.n_params(), total);
    const auto C = static_cast<double>(CLASSES.size());
    print("random guessing loss = ln({}) = {:.3f}\n", CLASSES.size(), std::log(C));
}

/// The first images of a set, as text.
std::vector<TextImage> pictures(const Images& d, i64 n) {
    std::vector<TextImage> out;
    for (i64 i = 0; i < std::min(n, d.size()); ++i) out.push_back(ascii_image(d.X.row(i).row(0)));
    return out;
}
std::vector<std::string> labels(const Images& d, i64 n) {
    std::vector<std::string> out;
    for (i64 i = 0; i < std::min(n, d.size()); ++i) out.push_back(CLASSES[d.y[i]]);
    return out;
}

void show_predictions(CNN& model, const Images& d, i64 n = 6) {
    const ArrD probs = model.predict_proba(d.X.slice(0, n));
    std::vector<std::string> captions;
    for (i64 i = 0; i < probs.dim(0); ++i) {
        const i64 guess = argmax(probs.row(i));
        captions.push_back(f("{} {} {:.0%}", guess == d.y[i] ? "✔" : "✘", CLASSES[guess], probs(i, guess)));
    }
    side_by_side(pictures(d, n), captions);
    print("   caption = model's guess and its probability;  true labels: {}", join(labels(d, n), ", "));
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Train a Convolutional Neural Network on images of shapes, with every backward pass written by hand.");
    TrainOptions o;
    o.epochs = static_cast<int>(args.integer("--epochs", o.epochs));
    o.lr = args.real("--lr", o.lr);
    o.momentum = args.real("--momentum", o.momentum, "0 = plain SGD");
    o.batch_size = args.integer("--batch-size", o.batch_size);
    Config c;
    c.c1 = args.integer("--c1", c.c1, "channels of conv1");
    c.c2 = args.integer("--c2", c.c2, "channels of conv2");
    c.head = args.choice("--head", c.head, {"flatten", "gap"}, "flatten + dense, or global average pooling + dense");
    const i64 n_train = args.integer("--n-train", 3000), n_val = args.integer("--n-val", 600);
    const std::string save = args.str("--save", repo_path("cnn/model.bin"), "where the trained model goes");
    args.done();
    set_num_threads(1);  // the matrices are small: more threads would only wait for each other

    self_test();
    const Split data = default_data(n_train, n_val);
    print("data: {} training and {} validation images of shape {} (C, H, W), {} classes: {}", data.train.size(), data.val.size(),
          shape_str(data.train.X.row(0).shape()), CLASSES.size(), join(CLASSES, ", "));
    print("a few training images (the shape can be anywhere):");
    side_by_side(pictures(data.train, 6), labels(data.train, 6));

    CNN model(c);
    print_layers(model, data.train);

    const double t0 = now();
    train(model, data.train, data.val, o);
    print("training took {:.1f} s\n", now() - t0);

    print("some validation images and what the model says:");
    show_predictions(model, data.val);
    save_model(save, model);
    print("\nSaved model to {}. Try: ./run cnn/predict", shown_path(save));
}
