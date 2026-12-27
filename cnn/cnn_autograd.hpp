#pragma once
/// @file
/// The CNN written with the autograd engine (../autograd/): only the forward pass, no backward pass.
///
/// The engine has convolution, pooling, ReLU and linear layers. What it does not have is BatchNorm, so
/// this file adds it as a new operation, with its own hand-written backward step:
///
///     BN(z) = γ · (z - mean) / √(var + ε) + β     (mean and var of each channel, over N, H and W)
///
/// BatchNorm keeps every channel's activations at a steady scale while the earlier layers change,
/// which allows larger learning rates and makes deep CNNs (ResNet) trainable. In training mode it uses
/// the statistics of the batch; in evaluation mode it uses running averages collected during training.
/// Forgetting eval() is a classic bug.
///
/// cnn_autograd.cpp trains ShapeCNN; gradient_check.cpp proves the backward step of BatchNorm.

#include <optional>

#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "cnn/cnn.hpp"

namespace cnn_autograd {

using namespace lab;

// ---------------------------------------------------------------- BatchNorm

/// Visit every number of an (N, C, H, W) array: fn(its channel, its place in memory).
template <class F> void visit(const Shape& s, F fn) {
    const i64 maps = s[0] * s[1], area = s[2] * s[3];
    for (i64 m = 0; m < maps; ++m)
        for (i64 i = m * area; i < (m + 1) * area; ++i) fn(m % s[1], i);
}

/// One mean and one variance per channel.
template <class T> struct ChannelStats {
    Array<T> mean, var;
};
/// Over all images and all positions of z.
template <class T> ChannelStats<T> channel_stats(const Array<T>& z) {
    const i64 C = z.dim(1);
    const T count = static_cast<T>(z.size() / C);
    ChannelStats<T> s{Array<T>({C}), Array<T>({C})};
    visit(z.shape(), [&](i64 c, i64 i) { s.mean[c] += z[i]; });
    s.mean /= count;
    visit(z.shape(), [&](i64 c, i64 i) { s.var[c] += (z[i] - s.mean[c]) * (z[i] - s.mean[c]); });
    s.var /= count;
    return s;
}

/// γ · ẑ + β with ẑ = (z - mean) / √(var + ε).
///
/// `of_this_batch` says where the statistics come from. If they were computed from z itself (training),
/// then changing one z also moves the mean and the variance, and with them every output of its channel.
/// That gives the two subtracted terms (g = dL/d(output), averages over the channel):
///     dL/dz = γ / √(var + ε) · (g - average(g) - ẑ · average(g · ẑ))
/// If the statistics are fixed numbers (evaluation), only the first term is left.
template <class T>
Tensor<T> batch_norm2d(const Tensor<T>& z, const Tensor<T>& gamma, const Tensor<T>& beta, const ChannelStats<T>& stats, bool of_this_batch,
                       double eps = 1e-5) {
    const Array<T> scale = (stats.var + static_cast<T>(eps)).map([](T v) { return T{1} / std::sqrt(v); });
    auto zhat = std::make_shared<Array<T>>(z.shape());  // the backward step needs it again
    Array<T> y(z.shape());
    visit(z.shape(), [&](i64 c, i64 i) {
        (*zhat)[i] = (z.value()[i] - stats.mean[c]) * scale[c];
        y[i] = gamma.value()[c] * (*zhat)[i] + beta.value()[c];
    });
    const auto zn = z.node(), gn = gamma.node(), bn = beta.node();
    return Tensor<T>(std::move(y), "batch_norm2d", {z, gamma, beta}, [=](const Array<T>& g) {
        Array<T> dgamma(gn->value.shape()), dbeta(bn->value.shape()), dz(g.shape());
        visit(g.shape(), [&](i64 c, i64 i) {
            dgamma[c] += g[i] * (*zhat)[i];
            dbeta[c] += g[i];
        });
        // These two sums, divided by the number of terms, are the two averages of the formula.
        const T share = of_this_batch ? T{1} / static_cast<T>(g.size() / g.dim(1)) : T{0};
        visit(g.shape(), [&](i64 c, i64 i) {
            dz[i] = gn->value[c] * scale[c] * (g[i] - share * dbeta[c] - (*zhat)[i] * share * dgamma[c]);
        });
        gn->add_grad(std::move(dgamma));
        bn->add_grad(std::move(dbeta));
        zn->add_grad(std::move(dz));
    });
}

template <class T> class BatchNorm2d : public Module<T> {
  public:
    explicit BatchNorm2d(i64 channels, double eps = 1e-5, double momentum = 0.1)
        : eps(eps), momentum(momentum), running{Array<T>({channels}), Array<T>({channels}, T{1})} {
        gamma = this->add_param("gamma", Array<T>({channels}, T{1}));  // at the start BN only normalizes
        beta = this->add_param("beta", Array<T>({channels}));
    }
    /// In training mode a forward pass also moves the running averages a little towards this batch.
    Tensor<T> operator()(const Tensor<T>& z) {
        if (!this->training) return batch_norm2d(z, gamma, beta, running, false, eps);
        const ChannelStats<T> batch = channel_stats(z.value());
        const double count = static_cast<double>(z.size() / z.dim(1));
        const T keep = static_cast<T>(1 - momentum), add = static_cast<T>(momentum);
        running.mean = running.mean * keep + batch.mean * add;
        // A sample's variance is a little too small on average; the factor count / (count - 1) corrects that.
        running.var = running.var * keep + batch.var * (add * static_cast<T>(count / (count - 1)));
        return batch_norm2d(z, gamma, beta, batch, true, eps);
    }

    double eps, momentum;
    Tensor<T> gamma, beta;    ///< learned: the scale and the centre that the next layer wants
    ChannelStats<T> running;  ///< used in evaluation mode
};

// ---------------------------------------------------------------- models

/// Initial weights: uniform on ±1/√fan_in, the engine's default. They are drawn in single precision
/// whatever T is, so that a ShapeCNN<float> and a ShapeCNN<double> start from the same numbers.
template <class T> Array<T> initial_weights(Shape s, i64 fan_in) {
    return init_uniform<float>(std::move(s), 1 / std::sqrt(static_cast<double>(fan_in))).template as<T>();
}

/// conv 3x3 → [BatchNorm] → ReLU → max pool 2x2.
template <class T> class Block : public Module<T> {
  public:
    Block(i64 in, i64 out, bool batch_norm) {
        W = this->add_param("W", initial_weights<T>({out, in, 3, 3}, in * 3 * 3));
        if (batch_norm) {  // no bias in the conv: BN subtracts the mean, so a bias would do nothing
            bn.emplace(out);
            this->add_child("bn", &*bn);
        } else {
            b = this->add_param("b", initial_weights<T>({out}, in * 3 * 3));
        }
    }
    Tensor<T> operator()(const Tensor<T>& x) {
        const Tensor<T> z = conv2d(x, W, b, 1, 1);  // an empty b means: no bias
        return max_pool2d(relu(bn ? (*bn)(z) : z), 2);
    }
    std::string describe() const {
        std::string s = f("  conv 3x3, {} → {}, pad 1, {}\n", W.dim(1), W.dim(0), bn ? "no bias" : "with bias");
        if (bn) s += f("  BatchNorm, {} channels, eps {}, momentum {}\n", W.dim(0), bn->eps, bn->momentum);
        return s + "  ReLU\n  max pool 2x2\n";
    }

    Tensor<T> W, b;
    std::optional<BatchNorm2d<T>> bn;
};

/// Two blocks, then flatten → linear: the same shape as cnn::CNN.
template <class T> class ShapeCNN : public Module<T> {
  public:
    explicit ShapeCNN(bool batch_norm = true, const cnn::Config& c = {})
        : block1(1, c.c1, batch_norm), block2(c.c1, c.c2, batch_norm) {
        const i64 features = c.c2 * (c.size / 4) * (c.size / 4);
        this->add_child("block1", &block1), this->add_child("block2", &block2);
        W = this->add_param("W", initial_weights<T>({c.n_classes, features}, features).t());
        b = this->add_param("b", initial_weights<T>({c.n_classes}, features));
    }
    /// x: (N, 1, H, W) → logits (N, n_classes)
    Tensor<T> operator()(const Tensor<T>& x) { return linear(block2(block1(x)).reshape({x.dim(0), -1}), W, b); }
    std::string describe() const {
        return "ShapeCNN(\n" + block1.describe() + block2.describe() + f("  flatten\n  linear, {} → {}\n)", W.dim(0), W.dim(1));
    }

    Block<T> block1, block2;
    Tensor<T> W, b;  ///< the linear layer
};

/// The hand-written CNN of cnn.hpp as an autograd program: the same numbers in the weights, the same
/// forward pass, and nothing else.
class Twin {
  public:
    explicit Twin(cnn::CNN& model) : gap_(model.config.head == "gap") {
        for (const cnn::Param& p : model.params()) weights[p.name] = parameter(*p.value);
    }
    Tensor<double> operator()(const Tensor<double>& x) const {
        const auto block = [&](const Tensor<double>& in, const std::string& conv) {
            return max_pool2d(relu(conv2d(in, weights.at(conv + ".W"), weights.at(conv + ".b"), 1, 1)), 2);
        };
        const Tensor<double> a = block(block(x, "conv1"), "conv2");  // (N, c2, 4, 4)
        const Tensor<double> features = gap_ ? mean(a.reshape({a.dim(0), a.dim(1), -1}), 2) : a.reshape({a.dim(0), -1});
        return linear(features, weights.at("fc.W"), weights.at("fc.b"));
    }

    Dict<std::string, Tensor<double>> weights;

  private:
    bool gap_;
};

// ---------------------------------------------------------------- batches

/// All rows 0..n-1 in random order, cut into batches. Each epoch is shuffled by a generator of its own,
/// seeded from torch_rng(). (PyTorch's DataLoader draws one more number first, a seed for its worker
/// processes. We do the same, so that our batches are its batches.)
inline std::vector<std::vector<i64>> shuffled_batches(i64 n, i64 batch_size) {
    torch_rng().next_u64();
    TorchRng epoch(torch_rng().next_u64());
    const std::vector<i64> order = epoch.randperm(n);
    std::vector<std::vector<i64>> out;
    for (i64 i = 0; i < n; i += batch_size) out.emplace_back(order.begin() + i, order.begin() + std::min(n, i + batch_size));
    return out;
}

}  // namespace cnn_autograd
