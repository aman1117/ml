/// CNN vs MLP on shapes that move around: the most important result of this folder.
/// The experiments, and why each model behaves as it does, are explained in cnn_vs_mlp.hpp.
///
///     ./run cnn/cnn_vs_mlp
///     ./run cnn/cnn_vs_mlp --epochs 30
#include "cnn/cnn_vs_mlp.hpp"

#include "common/args.hpp"

using namespace cnn;

namespace {

void part1(int epochs, i64 hidden) {
    const Split d = default_data();
    const Part1 r = run_part1(d, epochs, hidden);
    print("PART 1: shapes anywhere in the image. {} training images, {} epochs each, SGD + momentum 0.9, lr 0.05\n", d.train.size(), epochs);
    print("  {:34s} {:>8s} {:>10s} {:>9s} {:>7s}", "model", "params", "train acc", "val acc", "time");
    const auto row = [](const std::string& name, const Part1::Row& m) {
        print("  {:34s} {:8,d} {:10.1%} {:9.1%} {:6.1f}s", name, m.params, m.train, m.val, m.seconds);
    };
    row(f("MLP {} → {} → {}", SIZE * SIZE, hidden, CLASSES.size()), r.mlp);
    row("CNN conv8 → conv16 → dense", r.cnn);
    const double size = static_cast<double>(r.mlp.params) / static_cast<double>(r.cnn.params), mistakes = (1 - r.mlp.val) / std::max(1 - r.cnn.val, 1e-9);
    print("\n  The CNN has {:.0f}x FEWER parameters and makes {:.0f}x fewer val mistakes.", size, mistakes);
    if (std::min(r.mlp.train, r.cnn.train) > 0.9995) print("  Both fit the training set perfectly; the MLP just generalizes worse: it must learn");
    else print("  The MLP generalizes worse, because it must learn");
    print("  'vertical bar at column 3' and 'vertical bar at column 9' as unrelated things.\n");
}

void part2(int epochs, i64 hidden) {
    const Halves d = half_data();
    print("PART 2: train ONLY on shapes in the LEFT half ({} images, {} epochs), test on the RIGHT half.\n", d.train.size(), epochs);
    side_by_side({ascii_image(d.train.X.row(0).row(0)), ascii_image(d.right.X.row(0).row(0))},
                 {"train (left): " + CLASSES[d.train.y[0]], "test (right): " + CLASSES[d.right.y[0]]});
    print();

    const Part2 r = run_part2(d, epochs, hidden);
    print("  {:26s} {:>8s} {:>12s} {:>15s}", "model", "params", "left (seen)", "right (unseen)");
    for (const Part2::Row& m : r.rows) print("  {:26s} {:8,d} {:12.1%} {:15.1%}", m.model, m.params, m.left, m.right);
    print("  (chance = 1/{} = {:.1%})\n", CLASSES.size(), 1.0 / static_cast<double>(CLASSES.size()));
    print("  Why the MLP fails: during training, right-half pixels held only noise and dust,");
    print("  so their first-layer weights barely moved: on average {:.2f} vs {:.2f} for left-half pixels.", r.moved_right, r.moved_left);
    print("  Why CNN (flatten) fails: conv + pool still DETECT the shape on the right (the");
    print("  feature map just shifts right: translation EQUIVARIANCE), but the dense layer");
    print("  has separate weights for every position and only ever saw activity on the left.");
    print("  Why CNN (gap) works: global average pooling averages each feature map over ALL");
    print("  positions, so 'a diagonal somewhere' looks the same wherever it is (INVARIANCE).");
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Compare a CNN with an MLP: shapes anywhere, then shapes at positions never seen in training.");
    const int epochs = static_cast<int>(args.integer("--epochs", 15));
    const i64 hidden = args.integer("--hidden", 128, "MLP hidden layer size");
    args.done();
    set_num_threads(3);  // part 2 trains three models at the same time
    const double t0 = now();
    part1(epochs, hidden);
    print("{}\n", repeat("=", 78));
    part2(epochs, hidden);
    print("\n(total {:.1f} s)", now() - t0);
}
