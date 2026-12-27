#pragma once
/// @file
/// The key insight of CNNs, as an experiment: CNN vs MLP on shapes that move around.
///
/// Part 1  Shapes anywhere. Same data, same optimizer (SGD + momentum), same epochs.
///         The MLP (../mlp/mlp.hpp, used as it is) sees 256 unrelated pixels and must learn every
///         shape at every position separately. The CNN learns one small detector per pattern and
///         slides it everywhere (weight sharing).
///
/// Part 2  Train ONLY on shapes in the LEFT half of the image, test on shapes in the RIGHT half
///         (positions never seen in training).
///           MLP:                fails. Right-half pixels never carried a shape in training, so
///                               their weights never learned anything.
///           CNN (flatten head): ALSO fails! The conv layers detect the shape on the right just fine
///                               (convolution is translation-EQUIVARIANT), but the dense layer after
///                               flatten has separate weights per position.
///           CNN (gap head):     works. Global average pooling throws away "where" and keeps
///                               "what", so the output is translation-INVARIANT.
///
/// This header runs the experiments; cnn_vs_mlp.cpp prints them and make_figures.cpp draws them.

#include "cnn/cnn.hpp"
#include "common/parallel.hpp"
#include "mlp/mlp.hpp"

namespace cnn {

constexpr i64 SIZE = 16, HALF = 8;  ///< the images are 16 pixels wide; each half has 8 columns

/// The images as the MLP sees them: rows of 256 numbers. It has no idea that pixel 17 sits right
/// below pixel 1.
inline mlp::Data as_rows(const Images& d) { return {d.X.reshape({d.size(), -1}), d.y}; }

/// The optimizer and schedule of cnn::train(), for the MLP class of ../mlp/.
inline void train_mlp(mlp::MLP& model, const Images& images, int epochs = 15, double lr = 0.05, double momentum = 0.9, i64 batch_size = 32,
                      u64 seed = 0) {
    const mlp::Data d = as_rows(images);
    Generator rng(seed);
    std::vector<ArrD> vW, vb;
    for (int i = 0; i < model.n_layers(); ++i) vW.push_back(zeros_like(model.W[i])), vb.push_back(zeros_like(model.b[i]));
    for (int epoch = 0; epoch < epochs; ++epoch) {
        const std::vector<i64> perm = rng.permutation(images.size());
        for (i64 start = 0; start < images.size(); start += batch_size) {
            const mlp::Data batch = mlp::pick_rows(d, {perm.begin() + start, perm.begin() + std::min(images.size(), start + batch_size)});
            const mlp::Grads g = model.loss_and_grads(batch.X, batch.y).second;
            for (int i = 0; i < model.n_layers(); ++i) {
                vW[i] = vW[i] * momentum - g.dW[i] * lr;
                vb[i] = vb[i] * momentum - g.db[i] * lr;
                model.W[i] += vW[i];
                model.b[i] += vb[i];
            }
        }
    }
}

// ---------------------------------------------------------------- part 1: shapes anywhere

struct Part1 {
    struct Row {
        i64 params;
        double train, val;  ///< accuracy
        double seconds;
    };
    Row mlp, cnn;
};
inline Part1 run_part1(const Split& d, int epochs, i64 hidden) {
    Part1 r;
    double t0 = now();
    mlp::MLP dense({SIZE * SIZE, hidden, static_cast<i64>(CLASSES.size())});
    train_mlp(dense, d.train, epochs);
    r.mlp = {dense.n_params(), mlp::accuracy(dense, as_rows(d.train)), mlp::accuracy(dense, as_rows(d.val)), now() - t0};
    t0 = now();
    CNN conv;
    train(conv, d.train, d.val, {.epochs = epochs, .verbose = false});
    r.cnn = {conv.n_params(), conv.evaluate(d.train).accuracy, conv.evaluate(d.val).accuracy, now() - t0};
    return r;
}

// ---------------------------------------------------------------- part 2: train left, test right

struct Halves {
    Images train;  ///< shapes in the left half
    Images left;   ///< new images, same half as in training
    Images right;  ///< positions never seen in training
};
inline Halves half_data() {
    return {make_shapes(3000, {.seed = 0, .cols = {{0, HALF}}}), make_shapes(600, {.seed = 1, .cols = {{0, HALF}}}),
            make_shapes(600, {.seed = 2, .cols = {{HALF, SIZE}}})};
}

struct Part2 {
    struct Row {
        std::string model;
        i64 params;
        double left, right;  ///< accuracy
    };
    std::vector<Row> rows;  ///< MLP, CNN (flatten), CNN (gap)
    /// How far the first-layer weights of the MLP moved during training: the sum of the absolute changes
    /// of the weights of one pixel, averaged over the pixels of each half.
    double moved_left, moved_right;
    CNN flat, gap;
};
inline Part2 run_part2(const Halves& d, int epochs, i64 hidden) {
    mlp::MLP dense({SIZE * SIZE, hidden, static_cast<i64>(CLASSES.size())});
    const ArrD start = dense.W[0];
    CNN flat({.head = "flatten"}), gap({.head = "gap"});
    parallel_for(3, 1, [&](i64 from, i64 to) {  // the three models do not depend on each other
        for (i64 k = from; k < to; ++k)
            if (k == 0) train_mlp(dense, d.train, epochs);
            else train(k == 1 ? flat : gap, d.train, d.left, {.epochs = epochs, .verbose = false});
    });
    const ArrD moved = sum(abs(dense.W[0] - start), 1).reshape({SIZE, SIZE});  // one number per pixel
    return {{{"MLP", dense.n_params(), mlp::accuracy(dense, as_rows(d.left)), mlp::accuracy(dense, as_rows(d.right))},
             {"CNN (flatten)", flat.n_params(), flat.evaluate(d.left).accuracy, flat.evaluate(d.right).accuracy},
             {"CNN (gap)", gap.n_params(), gap.evaluate(d.left).accuracy, gap.evaluate(d.right).accuracy}},
            mean(moved.slice(0, HALF, 1)), mean(moved.slice(HALF, SIZE, 1)), std::move(flat), std::move(gap)};
}

}  // namespace cnn
