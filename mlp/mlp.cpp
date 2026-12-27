/// Train the from-scratch MLP (mlp.hpp) on the spirals and draw what it learned.
///
///     ./run mlp/mlp
///     ./run mlp/mlp --hidden 64 64 --activation tanh --epochs 500
///     ./run mlp/mlp --hidden              (no hidden layer: a linear model)
#include "mlp/mlp.hpp"

#include "common/args.hpp"

using namespace mlp;

int main(int argc, char** argv) {
    Args args(argc, argv, "Train a Multi-Layer Perceptron on 3 interleaved spirals.");
    const std::vector<i64> hidden = args.integers("--hidden", {64}, "hidden layer sizes, e.g. --hidden 64 64 (none = linear model)");
    const std::string act = args.choice("--activation", "relu", {"relu", "tanh", "sigmoid"});
    TrainOptions o;
    o.lr = args.real("--lr", 0.5, "learning rate");
    o.epochs = static_cast<int>(args.integer("--epochs", 300));
    o.batch_size = static_cast<int>(args.integer("--batch-size", 32));
    o.reg = args.real("--reg", 1e-3, "L2 regularization strength");
    const double noise = args.real("--noise", 0.2, "how messy the spirals are");
    const std::string save = args.str("--save", repo_path("mlp/model.bin"), "where the trained model goes");
    args.done();

    const Data d = make_spiral(100, 3, noise);
    const auto [tr, val] = train_val_split(d);
    std::vector<i64> sizes = {2};
    sizes.insert(sizes.end(), hidden.begin(), hidden.end());
    sizes.push_back(3);
    MLP model(sizes, act);
    print("layers {}, activation {}, {:,} parameters", sizes, act, model.n_params());
    print("{} training points, {} validation points\n", tr.y.size(), val.y.size());

    train(model, tr, val, o);

    print();
    ascii_plot(model, d);
    save_model(save, model);
    print("\nSaved model to {}. Try: ./run mlp/predict", shown_path(save));
}
