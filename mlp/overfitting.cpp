/// Overfitting, made visible.
///
/// Overfitting = the model memorizes the training data (including its noise) instead of learning
/// the general pattern, so it does worse on new data.
///
/// Setup: messy spirals (noise 0.6), only 60 training points, and a big network (2 hidden layers of
/// 256 units, ~67k parameters: about 1000x more parameters than training points).
///
/// Part 1: watch train loss keep falling while validation loss turns around.
/// Part 2: L2 regularization (weight decay) reduces overfitting.
/// Part 3: more data is the best cure.
///
///     ./run mlp/overfitting
#include "mlp/mlp.hpp"

using namespace mlp;

const int N_TRAIN = 60, EPOCHS = 2000;

const Epoch& best_epoch(const std::vector<Epoch>& h) {
    return *std::min_element(h.begin(), h.end(), [](const Epoch& a, const Epoch& b) { return a.val_loss < b.val_loss; });
}
std::string summary(const std::vector<Epoch>& h) {
    const Epoch &best = best_epoch(h), &last = h.back();
    return f("train loss {:.2f} acc {:4.0%} | val loss {:.2f} acc {:4.0%} | best val loss {:.2f} at epoch {}", last.train_loss, last.train_acc, last.val_loss, last.val_acc,
             best.val_loss, best.epoch);
}

int main() {
    const Data d = make_spiral(200, 3, 0.6, 1);
    const std::vector<i64> perm = Generator(0).permutation(d.y.size());
    const Data val = pick_rows(d, {perm.end() - 300, perm.end()});  // 300 held-out points, never trained on
    const auto run = [&](int n_train, double reg) {
        MLP model({2, 256, 256, 3}, "relu");
        return train(model, pick_rows(d, {perm.begin(), perm.begin() + n_train}), val, {.lr = 0.1, .epochs = EPOCHS, .batch_size = 60, .reg = reg, .verbose = false});
    };

    print("PART 1: big network, {} training points, no regularization\n", N_TRAIN);
    const std::vector<Epoch> h = run(N_TRAIN, 0.0);
    const Epoch& best = best_epoch(h);
    print(" epoch | train loss | val loss | train acc | val acc");
    const std::set<int> shown = {1, 50, 100, best.epoch, 500, 1000, 1500, 2000};
    for (const Epoch& r : h)
        if (shown.count(r.epoch))
            print(" {:5d} |   {:.3f}    |  {:.3f}   |   {:4.0%}    |  {:4.0%}{}", r.epoch, r.train_loss, r.val_loss, r.train_acc, r.val_acc,
                  r.epoch == best.epoch ? "  <- best val loss: stop here (early stopping)" : "");
    print("\n -> Train loss heads to ~0 (memorized), but val loss rises after the best epoch.");
    print("    The model grows over-confident on points it hasn't seen.\n");

    print("PART 2: same setup, different L2 regularization strengths\n");
    for (const double reg : {0.0, 1e-3, 3e-3, 1e-2}) print("  reg={:<6} {}", repr(reg), summary(run(N_TRAIN, reg)));
    print("\n -> More regularization keeps the weights small: worse fit on the training set,");
    print("    much better val loss. Too much would underfit.\n");

    print("PART 3: no regularization, but more training data\n");
    for (const int n : {60, 150, 300}) print("  {:3d} points  {}", n, summary(run(n, 0.0)));
    print("\n -> With more data there is less noise to memorize, so the gap between train and val shrinks.");
}
