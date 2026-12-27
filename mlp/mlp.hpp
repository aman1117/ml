#pragma once
/// @file
/// Multi-Layer Perceptron (MLP) from scratch: forward pass, hand-written backward pass, SGD.
///
/// Task: classify 2D points from 3 interleaved spirals. A straight line can't separate them, so
/// the network must learn a curved (non-linear) boundary.
///
/// Convention: one example per ROW. X has shape (N, D): N examples, D features.
///     Z = A_prev W + b        W: (fan_in, fan_out), b: (fan_out)
///     A = activation(Z)
/// (The RNN folder uses column vectors instead; both are just transposes.)
///
/// This header is the model; mlp.cpp trains it, gradient_check.cpp proves the backward pass.

#include <string>
#include <vector>

#include "common/archive.hpp"
#include "common/nd.hpp"
#include "common/text.hpp"

namespace mlp {

using namespace lab;

// ---------------------------------------------------------------- data

struct Data {
    ArrD X;  ///< (N, 2)
    ArrI y;  ///< (N) class of each point
};

/// Points on n_classes spiral arms in roughly [-1, 1]^2.
inline Data make_spiral(i64 n_per_class = 100, int n_classes = 3, double noise = 0.2, u64 seed = 0) {
    Generator rng(seed);
    const i64 N = n_per_class * n_classes;
    Data d{ArrD({N, 2}), ArrI({N})};
    for (int c = 0; c < n_classes; ++c) {
        const ArrD r = linspace(0.05, 1.0, n_per_class);         // radius grows along the arm
        ArrD t = linspace(c * 4, (c + 1) * 4, n_per_class);      // angle
        t += randn(rng, {n_per_class}) * noise;
        for (i64 i = 0; i < n_per_class; ++i) {
            const i64 row = c * n_per_class + i;
            d.X(row, 0) = r[i] * std::sin(t[i]);
            d.X(row, 1) = r[i] * std::cos(t[i]);
            d.y[row] = c;
        }
    }
    return d;
}

inline Data pick_rows(const Data& d, const std::vector<i64>& rows) { return {d.X.take(rows), d.y.take(rows)}; }

struct Split {
    Data train, val;
};
inline Split train_val_split(const Data& d, double val_frac = 0.2, u64 seed = 0) {
    Generator rng(seed);
    const std::vector<i64> perm = rng.permutation(d.X.dim(0));
    const auto cut = perm.begin() + static_cast<i64>(static_cast<double>(perm.size()) * val_frac);
    return {pick_rows(d, {cut, perm.end()}), pick_rows(d, {perm.begin(), cut})};
}

// ---------------------------------------------------------------- building blocks

/// An activation and its derivative. The derivative gets both z (input) and a (output), because
/// some derivatives are easiest to write using the output.
struct Activation {
    std::string name;
    double (*value)(double z);
    double (*slope)(double z, double a);
    double gain;  ///< for the initial weights: 2 for ReLU (it zeroes half its inputs), else 1
};
inline const std::vector<Activation>& activations() {
    static const std::vector<Activation> all = {
        {"relu", [](double z) { return z > 0 ? z : 0.0; }, [](double z, double) { return z > 0 ? 1.0 : 0.0; }, 2.0},
        {"tanh", [](double z) { return std::tanh(z); }, [](double, double a) { return 1.0 - a * a; }, 1.0},
        {"sigmoid", [](double z) { return 1.0 / (1.0 + std::exp(-z)); }, [](double, double a) { return a * (1.0 - a); }, 1.0},
        {"linear", [](double z) { return z; }, [](double, double) { return 1.0; }, 1.0}};
    return all;
}
inline const Activation& activation(const std::string& name) {
    for (const Activation& a : activations())
        if (a.name == name) return a;
    throw std::invalid_argument("unknown activation " + name);
}

struct Loss {
    double value;
    ArrD dlogits;  ///< dL/d(logits), same shape as the logits
};
/// Mean cross-entropy of softmax(logits) and its gradient with respect to the logits.
inline Loss softmax_cross_entropy(const ArrD& logits, const ArrI& y) {
    const i64 N = y.size();
    ArrD d = softmax(logits);
    const double loss = -mean(log(pick(d, y) + 1e-12));
    for (i64 i = 0; i < N; ++i) d(i, y[i]) -= 1.0;  // p - onehot(y)
    return {loss, d / static_cast<double>(N)};      // the loss is a mean over the batch
}

// ---------------------------------------------------------------- the model

struct Grads {
    std::vector<ArrD> dW, db;
};

class MLP {
  public:
    /// sizes = {input_dim, hidden1, ..., hiddenK, n_classes}
    explicit MLP(std::vector<i64> sizes, const std::string& act = "relu", u64 seed = 0) : sizes(std::move(sizes)), act(activation(act)) {
        Generator rng(seed);
        for (std::size_t i = 0; i + 1 < this->sizes.size(); ++i) {
            const i64 fan_in = this->sizes[i], fan_out = this->sizes[i + 1];
            // He init for ReLU, Xavier-style init for tanh/sigmoid: keeps the activations' spread
            // roughly constant from layer to layer.
            W.push_back(randn(rng, {fan_in, fan_out}) * std::sqrt(this->act.gain / static_cast<double>(fan_in)));
            b.push_back(ArrD({fan_out}));
        }
    }
    int n_layers() const { return static_cast<int>(W.size()); }
    i64 n_params() const {
        i64 n = 0;
        for (int i = 0; i < n_layers(); ++i) n += W[i].size() + b[i].size();
        return n;
    }

    /// What the backward pass needs from the forward pass of one layer.
    struct Cache {
        ArrD A_prev, Z, A;
    };

    /// Logits (N, C). If `cache` is given, store what backward() needs.
    ArrD forward(const ArrD& X, std::vector<Cache>* cache = nullptr) const {
        ArrD A = X;
        for (int i = 0; i < n_layers(); ++i) {
            const ArrD Z = matmul(A, W[i]) + b[i];
            // No activation on the last layer: it outputs raw scores (logits).
            ArrD out = i == n_layers() - 1 ? Z : Z.map(act.value);
            if (cache) cache->push_back({A, Z, out});
            A = std::move(out);
        }
        return A;
    }

    /// Backpropagation: apply the chain rule layer by layer, last to first.
    Grads backward(const ArrD& dlogits, const std::vector<Cache>& cache, double reg = 0.0) const {
        Grads g{std::vector<ArrD>(W.size()), std::vector<ArrD>(W.size())};
        ArrD dA = dlogits;  // gradient of the loss with respect to this layer's output
        for (int i = n_layers() - 1; i >= 0; --i) {
            const auto& [A_prev, Z, A] = cache[i];
            ArrD dZ = dA;
            if (i != n_layers() - 1)  // through the activation
                for (i64 k = 0; k < dZ.size(); ++k) dZ[k] *= act.slope(Z[k], A[k]);
            g.dW[i] = matmul(A_prev.t(), dZ) + W[i] * reg;  // Z = A_prev W + b
            g.db[i] = sum(dZ, 0);
            dA = matmul(dZ, W[i].t());  // pass the gradient to the previous layer
        }
        return g;
    }

    double penalty(double reg) const {
        double s = 0;
        for (const ArrD& w : W) s += sum(w * w);
        return 0.5 * reg * s;
    }
    double loss(const ArrD& X, const ArrI& y, double reg = 0.0) const {
        return softmax_cross_entropy(forward(X), y).value + penalty(reg);
    }
    std::pair<double, Grads> loss_and_grads(const ArrD& X, const ArrI& y, double reg = 0.0) const {
        std::vector<Cache> cache;
        const ArrD logits = forward(X, &cache);
        const Loss l = softmax_cross_entropy(logits, y);
        return {l.value + penalty(reg), backward(l.dlogits, cache, reg)};
    }
    /// Gradient descent: move every parameter a small step downhill.
    void sgd_step(const Grads& g, double lr) {
        for (int i = 0; i < n_layers(); ++i) {
            W[i] -= g.dW[i] * lr;
            b[i] -= g.db[i] * lr;
        }
    }
    ArrD predict_proba(const ArrD& X) const { return softmax(forward(X)); }
    ArrI predict(const ArrD& X) const { return argmax(forward(X), 1); }

    std::vector<i64> sizes;
    Activation act;
    std::vector<ArrD> W, b;
};

struct Score {
    double loss, accuracy;
};
/// Data loss (no regularization) and accuracy, from one forward pass.
inline Score evaluate(const MLP& m, const Data& d) {
    const ArrD logits = m.forward(d.X);
    return {softmax_cross_entropy(logits, d.y).value, mean(equal(argmax(logits, 1), d.y))};
}
inline double accuracy(const MLP& m, const Data& d) { return evaluate(m, d).accuracy; }

struct Epoch {
    int epoch;
    double train_loss, val_loss, train_acc, val_acc;
};
struct TrainOptions {
    double lr = 0.5;
    int epochs = 300, batch_size = 32;
    double reg = 1e-3;
    int print_every = 50;
    u64 seed = 0;
    bool verbose = true;
};
/// Mini-batch stochastic gradient descent. Returns one record per epoch.
inline std::vector<Epoch> train(MLP& model, const Data& tr, const Data& val, const TrainOptions& o = {}) {
    Generator rng(o.seed);
    std::vector<Epoch> history;
    const i64 N = tr.X.dim(0);
    for (int epoch = 1; epoch <= o.epochs; ++epoch) {
        const std::vector<i64> perm = rng.permutation(N);  // shuffle every epoch
        for (i64 start = 0; start < N; start += o.batch_size) {
            const Data batch = pick_rows(tr, {perm.begin() + start, perm.begin() + std::min<i64>(N, start + o.batch_size)});
            model.sgd_step(model.loss_and_grads(batch.X, batch.y, o.reg).second, o.lr);
        }
        const Score a = evaluate(model, tr), b = evaluate(model, val);
        const Epoch h{epoch, a.loss, b.loss, a.accuracy, b.accuracy};
        history.push_back(h);
        if (o.verbose && (epoch == 1 || epoch % o.print_every == 0))
            print("epoch {:4d} | train loss {:.3f} acc {:.1%} | val loss {:.3f} acc {:.1%}", epoch, h.train_loss, h.train_acc, h.val_loss, h.val_acc);
    }
    return history;
}

// ---------------------------------------------------------------- picture and saved model

/// Text picture: background = predicted class, digits = the actual data points.
inline void ascii_plot(const MLP& model, const Data& d, int width = 64, int height = 28) {
    const std::string regions = ".:-";  // background character for predicted class 0, 1, 2
    const ArrD xs = linspace(-1.1, 1.1, width), ys = linspace(1.1, -1.1, height);  // top row = largest y
    ArrD grid({width * height, 2});
    for (int r = 0; r < height; ++r)
        for (int c = 0; c < width; ++c) grid(r * width + c, 0) = xs[c], grid(r * width + c, 1) = ys[r];
    const ArrI pred = model.predict(grid);
    std::vector<std::string> canvas(static_cast<std::size_t>(height));
    for (int r = 0; r < height; ++r)
        for (int c = 0; c < width; ++c) canvas[r] += regions[pred[r * width + c] % 3];
    for (i64 i = 0; i < d.y.size(); ++i) {
        const i64 col = round_even((d.X(i, 0) + 1.1) / 2.2 * (width - 1)), row = round_even((1.1 - d.X(i, 1)) / 2.2 * (height - 1));
        if (row >= 0 && row < height && col >= 0 && col < width) canvas[row][col] = static_cast<char>('0' + d.y[i]);
    }
    print("{}", join(canvas, "\n"));
    print("background '.' ':' '-' = what the model predicts for class 0 / 1 / 2; digits = real data points");
}

inline void save_model(const std::string& path, const MLP& m) {
    Archive a;
    a.put("sizes", m.sizes);
    a.put_text("activation", m.act.name);
    for (int i = 0; i < m.n_layers(); ++i) a.put("W" + std::to_string(i), m.W[i]), a.put("b" + std::to_string(i), m.b[i]);
    a.save(path);
}
inline MLP load_model(const std::string& path) {
    const Archive a = Archive::load(path);
    MLP m(a.get<i64>("sizes").vec(), a.text("activation"));
    for (int i = 0; i < m.n_layers(); ++i) m.W[i] = a.get<double>("W" + std::to_string(i)), m.b[i] = a.get<double>("b" + std::to_string(i));
    return m;
}

}  // namespace mlp
