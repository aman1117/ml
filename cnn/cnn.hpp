#pragma once
/// @file
/// Convolutional Neural Network (CNN) from scratch, with a hand-written backward pass for every
/// layer.
///
/// Task: classify small 16x16 grayscale images of SHAPES: horizontal bar, vertical bar, the two
/// diagonals "\" and "/", plus, square outline. Each shape has a random size, thickness, brightness
/// and, most importantly, a RANDOM POSITION. A CNN handles "same pattern, different place"
/// naturally, because it slides the same small filters over every position (weight sharing).
///
/// Layout: NCHW. A batch of images has shape (N, C, H, W):
///     N = images in the batch, C = channels (1 for grayscale), H, W = height, width.
/// A conv weight has shape (C_out, C_in, k_H, k_W): one (C_in, k_H, k_W) filter per output channel.
///
/// Layers (README sections 2-6):
///     conv:   out[n, f, i, j] = Σ_c Σ_u Σ_v  x_pad[n, c, i·s + u, j·s + v] · W[f, c, u, v]  + b[f]
///             out size = (n + 2p - k) / s + 1   (rounded down)
///     relu:   max(0, z)
///     pool:   max over each non-overlapping k x k window
///     dense:  Z = A W + b   (same as ../mlp/)
///     loss:   softmax + cross-entropy
///
/// Backward (README section 9):
///     conv:   dW = correlate(x_pad, dout),  db = Σ dout,
///             dX = full convolution of dout with W: slide the FLIPPED W over dout   (stride 1)
///     pool:   the gradient goes only to the input that was the max (the argmax)
///
/// Default network (2,790 parameters):
///     (N,1,16,16) → conv 3x3, 1→8, pad 1 → ReLU → maxpool 2 → (N,8,8,8)
///                 → conv 3x3, 8→16, pad 1 → ReLU → maxpool 2 → (N,16,4,4)
///                 → flatten (N,256) → dense → (N,6) logits
///
/// This header is the model; cnn.cpp trains it, gradient_check.cpp proves the backward pass.

#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/archive.hpp"
#include "common/check.hpp"
#include "common/dict.hpp"
#include "common/nd.hpp"
#include "common/text.hpp"

namespace cnn {

using namespace lab;

// ---------------------------------------------------------------- data: shapes at random positions

inline const std::vector<std::string> CLASSES = {"horizontal", "vertical", "diag \\", "diag /", "plus", "square"};
/// The same classes as labels.
constexpr i64 HORIZONTAL = 0, VERTICAL = 1, DIAG_DOWN = 2, DIAG_UP = 3, PLUS = 4, SQUARE = 5;

/// Draw shape `cls` inside the s x s box whose top-left corner is (r, c).
/// t = line thickness (1 or 2), v = brightness. What lies outside the image is cut off.
inline void draw_shape(ArrD& img, i64 cls, i64 r, i64 c, i64 s, i64 t = 1, double v = 1.0) {
    const auto dot = [&](i64 i, i64 j) {  // a pixel, counted from the corner of the box
        if (r + i >= 0 && r + i < img.dim(0) && c + j >= 0 && c + j < img.dim(1)) img(r + i, c + j) = v;
    };
    const i64 mid = (s - 1) / 2, last = s - 1;
    for (i64 o = 0; o < t; ++o)  // the second line lies next to the first
        for (i64 i = 0; i < s; ++i) {
            if (cls == HORIZONTAL || cls == PLUS) dot(mid + o, i);
            if (cls == VERTICAL || cls == PLUS) dot(i, mid + o);
            if (cls == DIAG_DOWN) dot(i, std::min(i + o, last));             // top-left to bottom-right
            if (cls == DIAG_UP) dot(i, std::max<i64>(last - i - o, 0));      // top-right to bottom-left
            if (cls == SQUARE && i >= o && i <= last - o)                    // the second line is an inner ring
                dot(o, i), dot(last - o, i), dot(i, o), dot(i, last - o);
        }
}

struct Images {
    ArrD X;  ///< (N, 1, H, W), values in [0, 1]
    ArrI y;  ///< (N) class of each image
    i64 size() const { return y.size(); }
};
inline Images pick_rows(const Images& d, const std::vector<i64>& rows) { return {d.X.take(rows), d.y.take(rows)}; }

struct ShapeOptions {
    u64 seed = 0;
    i64 size = 16;  ///< height and width of the image
    /// {lo, hi}: the shape's whole box must lie in the columns lo..hi-1 (default: anywhere). Used by
    /// cnn_vs_mlp.hpp: train on the left, test on the right.
    std::optional<std::pair<i64, i64>> cols = {};
    double noise = 0.1;             ///< standard deviation of the noise added to every pixel
    i64 specks = 3;                 ///< at most this many random bright "dust" pixels
    std::vector<i64> classes = {};  ///< the class of every image (default: equally many of each, shuffled)
};
/// n images: one shape each, with a random size (5-7 px), thickness (1-2 px), brightness (0.6-1.0)
/// and position, plus dust and Gaussian noise, clipped to [0, 1].
inline Images make_shapes(i64 n, const ShapeOptions& o = {}) {
    Generator rng(o.seed);
    Images d{ArrD({n, 1, o.size, o.size}), ArrI::from(o.classes)};
    if (o.classes.empty()) {  // 0..n-1 in random order, modulo 6: equally many images of each class
        d.y = ArrI::from(rng.permutation(n));
        for (i64& y : d.y) y %= static_cast<i64>(CLASSES.size());
    }
    if (d.y.size() != n) throw std::invalid_argument("make_shapes needs one class per image");
    const auto [lo, hi] = o.cols.value_or(std::pair<i64, i64>(0, o.size));
    for (i64 k = 0; k < n; ++k) {
        const i64 s = rng.integers(5, 8);
        const i64 t = rng.random() < 0.7 ? 1 : 2;
        const double v = rng.uniform(0.6, 1.0);
        const i64 r = rng.integers(0, o.size - s + 1);
        const i64 c = rng.integers(lo, hi - s + 1);
        ArrD img({o.size, o.size});
        draw_shape(img, d.y[k], r, c, s, t, v);
        const auto dust = static_cast<std::size_t>(rng.integers(0, o.specks + 1));
        const std::vector<double> bright = rng.uniform(0.3, 0.9, dust);
        const std::vector<i64> rows = rng.integers(0, o.size, dust), cols = rng.integers(0, o.size, dust);
        for (std::size_t i = 0; i < dust; ++i) img(rows[i], cols[i]) = bright[i];
        d.X.set_row(k, img);
    }
    for (double& x : d.X) x = std::clamp(x + rng.normal(0.0, o.noise), 0.0, 1.0);
    return d;
}

struct Split {
    Images train, val;
};
/// The training and validation images used by every program in this folder.
inline Split default_data(i64 n_train = 3000, i64 n_val = 600) {
    return {make_shapes(n_train, {.seed = 0}), make_shapes(n_val, {.seed = 1})};
}

// ---------------------------------------------------------------- images in the terminal

using TextImage = std::vector<std::string>;  ///< one string per row

/// A 2-D image as text, from dark ' ' to bright '@'. Each pixel is 2 characters wide, so the picture
/// keeps its proportions.
inline TextImage ascii_image(const ArrD& img, double vmin = 0.0, double vmax = 1.0) {
    const std::string shades = " .:-=+*#%@";
    const int n = static_cast<int>(shades.size());
    TextImage lines(static_cast<std::size_t>(img.dim(0)));
    for (i64 i = 0; i < img.dim(0); ++i)
        for (i64 j = 0; j < img.dim(1); ++j) {
            const double z = (img(i, j) - vmin) / std::max(vmax - vmin, 1e-12);  // 0 = darkest, 1 = brightest
            lines[i] += std::string(2, shades[static_cast<std::size_t>(std::clamp(static_cast<int>(z * n), 0, n - 1))]);
        }
    return lines;
}

/// Print images next to each other, each in a box, at most `per_row` per line.
inline void side_by_side(const std::vector<TextImage>& images, const std::vector<std::string>& captions = {}, std::size_t per_row = 3) {
    const std::string gap(3, ' ');
    for (std::size_t from = 0; from < images.size(); from += per_row) {
        const std::size_t to = std::min(images.size(), from + per_row);
        std::vector<std::string> names, top, bottom;
        std::size_t height = 0;
        for (std::size_t k = from; k < to; ++k) {
            const std::size_t w = images[k][0].size();  // all rows are equally wide
            if (!captions.empty()) names.push_back(" " + ljust(utf8_prefix(captions[k], w), w) + " ");
            top.push_back("┌" + repeat("─", static_cast<i64>(w)) + "┐");
            bottom.push_back("└" + repeat("─", static_cast<i64>(w)) + "┘");
            height = std::max(height, images[k].size());
        }
        if (!names.empty()) print("{}", join(names, gap));
        print("{}", join(top, gap));
        for (std::size_t i = 0; i < height; ++i) {
            std::vector<std::string> line;
            for (std::size_t k = from; k < to; ++k)
                line.push_back("│" + ljust(i < images[k].size() ? images[k][i] : "", images[k][0].size()) + "│");
            print("{}", join(line, gap));
        }
        print("{}", join(bottom, gap));
    }
}

// ---------------------------------------------------------------- convolution: the slow, obvious version

/// The output-size formula: (n + 2p - k) / s + 1, rounded down.
inline i64 out_size(i64 n, i64 k, i64 s = 1, i64 p = 0) { return floordiv(n + 2 * p - k, s) + 1; }

/// Put p zeros around every image: (N, C, H, W) → (N, C, H + 2p, W + 2p).
inline ArrD pad_hw(const ArrD& x, i64 p) {
    if (p == 0) return x;
    const i64 maps = x.dim(0) * x.dim(1), H = x.dim(2), W = x.dim(3), wide = W + 2 * p;
    ArrD out({x.dim(0), x.dim(1), H + 2 * p, wide});
    for (i64 m = 0; m < maps; ++m)
        for (i64 i = 0; i < H; ++i)
            std::copy_n(x.data() + (m * H + i) * W, W, out.data() + (m * (H + 2 * p) + p + i) * wide + p);
    return out;
}
/// Undo pad_hw: cut p rows and columns off every side.
inline ArrD unpad_hw(const ArrD& x, i64 p) {
    return p == 0 ? x : x.slice(p, x.dim(2) - p, 2).slice(p, x.dim(3) - p, 3);
}

/// Reference convolution with explicit loops: exactly the formula, slow.
/// x: (N, C_in, H, W)   W: (C_out, C_in, k_H, k_W)   b: (C_out)   →   (N, C_out, H_out, W_out)
inline ArrD conv2d_naive(const ArrD& x, const ArrD& W, const ArrD& b, i64 stride = 1, i64 pad = 0) {
    const i64 N = x.dim(0), C = x.dim(1), F = W.dim(0), kh = W.dim(2), kw = W.dim(3);
    const i64 Ho = out_size(x.dim(2), kh, stride, pad), Wo = out_size(x.dim(3), kw, stride, pad);
    const ArrD xp = pad_hw(x, pad);
    ArrD out({N, F, Ho, Wo});
    for (i64 n = 0; n < N; ++n)
        for (i64 f = 0; f < F; ++f)
            for (i64 i = 0; i < Ho; ++i)
                for (i64 j = 0; j < Wo; ++j) {
                    double sum = 0;  // the dot product of filter f with the patch at (i, j)
                    for (i64 c = 0; c < C; ++c)
                        for (i64 u = 0; u < kh; ++u)
                            for (i64 v = 0; v < kw; ++v) sum += xp(n, c, i * stride + u, j * stride + v) * W(f, c, u, v);
                    out(n, f, i, j) = sum + b[f];
                }
    return out;
}

struct ConvGrads {
    ArrD dW, db, dx;
};
/// The backward formulas of the README written literally (stride 1 only):
///     dW[f, c] = correlate(x_pad[:, c], dout[:, f])           dout plays the role of the kernel
///     dX       = correlate(dout with k-1 zeros around it, W rotated by 180°), then unpad.
///                Sliding a flipped kernel IS convolution in the sense of mathematics, so this is the
///                "full" convolution of dout with W itself.
///     db       = Σ dout over the batch and all positions
/// The self-test in cnn.cpp uses it to show that the fast backward pass computes the same thing.
inline ConvGrads conv2d_backward_naive(const ArrD& x, const ArrD& W, const ArrD& dout, i64 pad = 0) {
    const i64 N = x.dim(0), C = x.dim(1), F = W.dim(0), k = W.dim(2), Ho = dout.dim(2), Wo = dout.dim(3);
    const ArrD xp = pad_hw(x, pad), wide = pad_hw(dout, k - 1);  // k-1: the kernel may hang off every edge
    ArrD dW(W.shape()), db({F}), dxp(xp.shape());
    for (i64 n = 0; n < N; ++n)
        for (i64 f = 0; f < F; ++f) {
            for (i64 i = 0; i < Ho; ++i)
                for (i64 j = 0; j < Wo; ++j) db[f] += dout(n, f, i, j);
            for (i64 c = 0; c < C; ++c)
                for (i64 u = 0; u < k; ++u)
                    for (i64 v = 0; v < k; ++v) {
                        // Output (i, j) used the input pixel (i + u, j + v) with the weight W[f, c, u, v].
                        for (i64 i = 0; i < Ho; ++i)
                            for (i64 j = 0; j < Wo; ++j) dW(f, c, u, v) += dout(n, f, i, j) * xp(n, c, i + u, j + v);
                        const double flipped = W(f, c, k - 1 - u, k - 1 - v);
                        for (i64 p = 0; p < xp.dim(2); ++p)
                            for (i64 q = 0; q < xp.dim(3); ++q) dxp(n, c, p, q) += wide(n, f, p + u, q + v) * flipped;
                    }
        }
    return {std::move(dW), std::move(db), unpad_hw(dxp, pad)};
}

// ---------------------------------------------------------------- im2col: the fast version

/// Cut every k x k patch (over all input channels) out of x and lay it out as a ROW:
/// (N, C, H, W)  →  (N·H_out·W_out, C·k·k). Now convolution is ONE matrix multiply.
inline ArrD im2col(const ArrD& x, i64 k, i64 stride = 1, i64 pad = 0) {
    const ArrD xp = pad_hw(x, pad);
    const i64 N = xp.dim(0), C = xp.dim(1), H = xp.dim(2), W = xp.dim(3);
    const i64 Ho = out_size(H, k, stride), Wo = out_size(W, k, stride);
    ArrD cols({N * Ho * Wo, C * k * k});
    double* cell = cols.data();
    for (i64 n = 0; n < N; ++n)
        for (i64 i = 0; i < Ho; ++i)
            for (i64 j = 0; j < Wo; ++j)  // one patch: the next C·k·k cells of cols
                for (i64 c = 0; c < C; ++c)
                    for (i64 u = 0; u < k; ++u) {
                        const double* pixels = xp.data() + ((n * C + c) * H + i * stride + u) * W + j * stride;
                        for (i64 v = 0; v < k; ++v) *cell++ = pixels[v];
                    }
    return cols;
}

/// The backward of im2col: add every patch-row's gradient back to the pixels it came from. Pixels
/// shared by overlapping patches collect the SUM of their gradients.
inline ArrD col2im(const ArrD& dcols, const Shape& x_shape, i64 k, i64 stride = 1, i64 pad = 0) {
    const i64 N = x_shape[0], C = x_shape[1], H = x_shape[2] + 2 * pad, W = x_shape[3] + 2 * pad;
    const i64 Ho = out_size(H, k, stride), Wo = out_size(W, k, stride);
    ArrD dxp({N, C, H, W});
    const double* cell = dcols.data();
    for (i64 n = 0; n < N; ++n)  // the same walk as in im2col
        for (i64 i = 0; i < Ho; ++i)
            for (i64 j = 0; j < Wo; ++j)
                for (i64 c = 0; c < C; ++c)
                    for (i64 u = 0; u < k; ++u) {
                        double* pixels = dxp.data() + ((n * C + c) * H + i * stride + u) * W + j * stride;
                        for (i64 v = 0; v < k; ++v) pixels[v] += *cell++;
                    }
    return unpad_hw(dxp, pad);
}

// ---------------------------------------------------------------- layers

/// One trainable array and its gradient.
struct Param {
    std::string name;
    ArrD* value;
    ArrD* grad;
};

/// forward() remembers what backward() will need. backward() turns dL/d(output) into dL/d(input) and
/// stores the gradients of the layer's own parameters.
class Layer {
  public:
    virtual ~Layer() = default;
    virtual ArrD forward(const ArrD& x) = 0;
    virtual ArrD backward(const ArrD& dout) = 0;
    virtual std::vector<Param> params() { return {}; }
};

/// A k x k window that moves `stride` pixels at a time over an image with `pad` zeros around it.
struct Window {
    i64 k = 3, stride = 1, pad = 0;
};

class Conv2D : public Layer {
  public:
    /// He initialization: each output number is a sum over fan_in = C_in·k·k inputs.
    Conv2D(i64 c_in, i64 c_out, const Window& w, Generator& rng)
        : W(randn(rng, {c_out, c_in, w.k, w.k}) * std::sqrt(2.0 / static_cast<double>(c_in * w.k * w.k))), b({c_out}), w_(w) {}

    ArrD forward(const ArrD& x) override {
        const i64 N = x.dim(0), F = W.dim(0);
        const i64 Ho = out_size(x.dim(2), w_.k, w_.stride, w_.pad), Wo = out_size(x.dim(3), w_.k, w_.stride, w_.pad);
        x_shape_ = x.shape();
        cols_ = im2col(x, w_.k, w_.stride, w_.pad);                  // (N·Ho·Wo, C·k·k)
        const ArrD out = matmul(cols_, W.reshape({F, -1}).t()) + b;  // (N·Ho·Wo, F)
        return out.reshape({N, Ho, Wo, F}).permute({0, 3, 1, 2});    // back to NCHW
    }
    ArrD backward(const ArrD& dout) override {
        const i64 F = W.dim(0);
        const ArrD d = dout.permute({0, 2, 3, 1}).reshape({-1, F});  // (N·Ho·Wo, F): its rows match those of cols_
        dW = matmul(d.t(), cols_).reshape(W.shape());                // a sum over all positions: the weights are shared
        db = sum(d, 0);
        const ArrD dcols = matmul(d, W.reshape({F, -1}));            // (N·Ho·Wo, C·k·k)
        return col2im(dcols, x_shape_, w_.k, w_.stride, w_.pad);
    }
    std::vector<Param> params() override { return {{"W", &W, &dW}, {"b", &b, &db}}; }

    ArrD W;  ///< (C_out, C_in, k, k)
    ArrD b;  ///< (C_out)
    ArrD dW, db;

  private:
    Window w_;
    Shape x_shape_;
    ArrD cols_;
};

class ReLU : public Layer {
  public:
    ArrD forward(const ArrD& x) override {
        on_ = x.map([](double z) { return z > 0 ? 1.0 : 0.0; });
        return maximum(x, 0.0);
    }
    ArrD backward(const ArrD& dout) override { return dout * on_; }

  private:
    ArrD on_;  ///< 1 where the input was positive
};

/// Non-overlapping k x k max pooling (stride = k). H and W must be divisible by k.
class MaxPool2D : public Layer {
  public:
    explicit MaxPool2D(i64 k) : k_(k) {}

    ArrD forward(const ArrD& x) override {
        const i64 maps = x.dim(0) * x.dim(1), H = x.dim(2), W = x.dim(3);
        if (H % k_ || W % k_) throw std::invalid_argument("MaxPool2D needs H and W divisible by k");
        x_shape_ = x.shape();
        winner_.clear();
        ArrD out({x.dim(0), x.dim(1), H / k_, W / k_});
        for (i64 m = 0; m < maps; ++m)
            for (i64 i = 0; i < H; i += k_)
                for (i64 j = 0; j < W; j += k_) {
                    const i64 corner = (m * H + i) * W + j;
                    i64 best = corner;
                    for (i64 u = 0; u < k_; ++u)
                        for (i64 v = 0; v < k_; ++v)
                            if (x[corner + u * W + v] > x[best]) best = corner + u * W + v;  // the first one on ties
                    out[static_cast<i64>(winner_.size())] = x[best];
                    winner_.push_back(best);
                }
        return out;
    }
    ArrD backward(const ArrD& dout) override {
        ArrD dx(x_shape_);  // 0 everywhere ...
        for (i64 i = 0; i < dout.size(); ++i) dx[winner_[i]] = dout[i];  // ... except at the winners
        return dx;
    }

  private:
    i64 k_;
    Shape x_shape_;
    std::vector<i64> winner_;  ///< position in x of the largest number of each window
};

/// (N, C, H, W) → (N, C): one number per channel, its average over all positions. This makes the
/// network's output (almost) independent of WHERE a pattern is.
class GlobalAvgPool : public Layer {
  public:
    ArrD forward(const ArrD& x) override {
        x_shape_ = x.shape();
        return mean(x.reshape({x.dim(0), x.dim(1), -1}), 2);
    }
    ArrD backward(const ArrD& dout) override {
        const double positions = static_cast<double>(x_shape_[2] * x_shape_[3]);
        return broadcast_to(dout.reshape({x_shape_[0], x_shape_[1], 1, 1}) / positions, x_shape_);
    }

  private:
    Shape x_shape_;
};

/// (N, C, H, W) → (N, C·H·W)
class Flatten : public Layer {
  public:
    ArrD forward(const ArrD& x) override {
        x_shape_ = x.shape();
        return x.reshape({x.dim(0), -1});
    }
    ArrD backward(const ArrD& dout) override { return dout.reshape(x_shape_); }

  private:
    Shape x_shape_;
};

/// Z = X W + b with W: (D_in, D_out). Exactly the layer of ../mlp/.
class Dense : public Layer {
  public:
    Dense(i64 d_in, i64 d_out, Generator& rng, double gain = 1.0)
        : W(randn(rng, {d_in, d_out}) * std::sqrt(gain / static_cast<double>(d_in))), b({d_out}) {}

    ArrD forward(const ArrD& x) override {
        x_ = x;
        return matmul(x, W) + b;
    }
    ArrD backward(const ArrD& dout) override {
        dW = matmul(x_.t(), dout);
        db = sum(dout, 0);
        return matmul(dout, W.t());
    }
    std::vector<Param> params() override { return {{"W", &W, &dW}, {"b", &b, &db}}; }

    ArrD W, b, dW, db;

  private:
    ArrD x_;
};

struct Loss {
    double value;
    ArrD dlogits;  ///< dL/d(logits) = (p - onehot(y)) / N
};
/// Mean cross-entropy of softmax(logits), and its gradient.
inline Loss softmax_cross_entropy(const ArrD& logits, const ArrI& y) {
    ArrD d = softmax(logits);
    const double loss = -mean(log(pick(d, y) + 1e-12));
    for (i64 i = 0; i < y.size(); ++i) d(i, y[i]) -= 1.0;
    return {loss, d / static_cast<double>(y.size())};
}

// ---------------------------------------------------------------- the network

struct Config {
    i64 n_classes = static_cast<i64>(CLASSES.size());
    i64 size = 16;                 ///< height and width of the images
    i64 c1 = 8, c2 = 16;           ///< channels of conv1 and conv2
    std::string head = "flatten";  ///< "flatten" + dense, or "gap": global average pooling + dense
};

struct Score {
    double loss, accuracy;
};

class CNN {
  public:
    struct Named {
        std::string name;
        std::unique_ptr<Layer> layer;
    };
    using Activations = Dict<std::string, ArrD>;  ///< the output of every layer, by name

    explicit CNN(const Config& c = {}, u64 seed = 0) : config(c) {
        Generator rng(seed);
        add("conv1", Conv2D(1, c.c1, {.k = 3, .pad = 1}, rng));     // (N,1,16,16) → (N,c1,16,16)
        add("relu1", ReLU());
        add("pool1", MaxPool2D(2));                                 // → (N,c1,8,8)
        add("conv2", Conv2D(c.c1, c.c2, {.k = 3, .pad = 1}, rng));  // → (N,c2,8,8)
        add("relu2", ReLU());
        add("pool2", MaxPool2D(2));                                 // → (N,c2,4,4)
        const i64 side = c.size / 4;
        if (c.head == "flatten") {
            add("flatten", Flatten());                              // → (N, c2·4·4)
            add("fc", Dense(c.c2 * side * side, c.n_classes, rng));
        } else if (c.head == "gap") {
            add("gap", GlobalAvgPool());                            // → (N, c2)
            add("fc", Dense(c.c2, c.n_classes, rng));
        } else {
            throw std::invalid_argument("unknown head " + repr(c.head));
        }
    }

    /// x: (N, 1, H, W) → logits (N, n_classes). If `keep` is given, it receives every layer's output
    /// (for looking inside the network).
    ArrD forward(const ArrD& x, Activations* keep = nullptr) {
        ArrD a = x;
        for (auto& [name, layer] : layers) {
            a = layer->forward(a);
            if (keep) (*keep)[name] = a;
        }
        return a;
    }
    /// Backprop through every layer, last to first. Fills the gradients of all parameters and returns
    /// dL/dx, the gradient of the input image.
    ArrD backward(const ArrD& dlogits) {
        ArrD d = dlogits;
        for (auto it = layers.rbegin(); it != layers.rend(); ++it) d = it->layer->backward(d);
        return d;
    }
    double loss_and_grads(const ArrD& x, const ArrI& y) {
        const Loss l = softmax_cross_entropy(forward(x), y);
        backward(l.dlogits);
        return l.value;
    }

    /// Every trainable array with its full name, such as "conv1.W".
    std::vector<Param> params() {
        std::vector<Param> out;
        for (auto& [name, layer] : layers)
            for (const Param& p : layer->params()) out.push_back({name + "." + p.name, p.value, p.grad});
        return out;
    }
    i64 n_params() {
        i64 n = 0;
        for (const Param& p : params()) n += p.value->size();
        return n;
    }

    /// Class probabilities, 500 images at a time (to save memory).
    ArrD predict_proba(const ArrD& x) {
        std::vector<ArrD> parts;
        for (i64 i = 0; i < x.dim(0); i += 500) parts.push_back(softmax(forward(x.slice(i, i + 500))));
        return concat(parts);
    }
    Score evaluate(const Images& d) {
        const ArrD p = predict_proba(d.X);
        return {-mean(log(pick(p, d.y) + 1e-12)), mean(equal(argmax(p, 1), d.y))};
    }

    Config config;
    std::vector<Named> layers;

  private:
    template <class L> void add(const std::string& name, L layer) { layers.push_back({name, std::make_unique<L>(std::move(layer))}); }
};

// ---------------------------------------------------------------- training

/// v = μ v - lr g ;  w += v.
/// The velocity v is a running sum of past gradients: steps that agree build up speed, zig-zags cancel
/// out. SGD with momentum 0.9 is the classic optimizer for CNNs (AlexNet, VGG, ResNet). Adam would also
/// work; see cnn_autograd.cpp.
class SGDMomentum {
  public:
    explicit SGDMomentum(std::vector<Param> params, double lr = 0.05, double momentum = 0.9)
        : params_(std::move(params)), lr_(lr), mu_(momentum) {
        for (const Param& p : params_) v_.push_back(zeros_like(*p.value));
    }
    void step() {
        for (std::size_t k = 0; k < params_.size(); ++k) {
            ArrD &w = *params_[k].value, &v = v_[k];
            const ArrD& g = *params_[k].grad;
            for (i64 i = 0; i < w.size(); ++i) {
                v[i] = mu_ * v[i] - lr_ * g[i];
                w[i] += v[i];
            }
        }
    }

  private:
    std::vector<Param> params_;
    std::vector<ArrD> v_;
    double lr_, mu_;
};

struct TrainOptions {
    int epochs = 15;
    double lr = 0.05, momentum = 0.9;
    i64 batch_size = 32;
    u64 seed = 0;
    bool verbose = true;
};
struct Epoch {
    int epoch;
    double train_loss, train_acc, val_loss, val_acc;
};
/// Mini-batch SGD with momentum. Returns one record per epoch.
inline std::vector<Epoch> train(CNN& model, const Images& tr, const Images& val, const TrainOptions& o = {}) {
    Generator rng(o.seed);
    SGDMomentum opt(model.params(), o.lr, o.momentum);
    std::vector<Epoch> history;
    const i64 N = tr.size();
    for (int epoch = 1; epoch <= o.epochs; ++epoch) {
        const double t0 = now();
        const std::vector<i64> perm = rng.permutation(N);  // shuffle every epoch
        double loss = 0, correct = 0;
        for (i64 start = 0; start < N; start += o.batch_size) {
            const Images batch = pick_rows(tr, {perm.begin() + start, perm.begin() + std::min(N, start + o.batch_size)});
            const ArrD logits = model.forward(batch.X);
            const Loss l = softmax_cross_entropy(logits, batch.y);
            model.backward(l.dlogits);
            opt.step();
            loss += l.value * static_cast<double>(batch.size());
            correct += static_cast<double>(count_true(equal(argmax(logits, 1), batch.y)));
        }
        // The training numbers are averages over the epoch, while the weights were still moving.
        const Score v = model.evaluate(val);
        const Epoch h{epoch, loss / static_cast<double>(N), correct / static_cast<double>(N), v.loss, v.accuracy};
        history.push_back(h);
        if (o.verbose)
            print("epoch {:3d} | train loss {:.3f} acc {:6.1%} | val loss {:.3f} acc {:6.1%} | {:.1f} s", epoch, h.train_loss, h.train_acc,
                  h.val_loss, h.val_acc, now() - t0);
    }
    return history;
}

// ---------------------------------------------------------------- saved models

inline void save_model(const std::string& path, CNN& model) {
    const Config& c = model.config;
    Archive a;
    a.put("config", std::vector<i64>{c.n_classes, c.size, c.c1, c.c2});
    a.put_text("head", c.head);
    for (const Param& p : model.params()) a.put(p.name, *p.value);
    a.save(path);
}
inline CNN load_model(const std::string& path) {
    const Archive a = Archive::load(path);
    const ArrI c = a.get<i64>("config");
    CNN model({.n_classes = c[0], .size = c[1], .c1 = c[2], .c2 = c[3], .head = a.text("head")});
    for (const Param& p : model.params()) *p.value = a.get<double>(p.name);
    return model;
}

/// Load cnn/model.bin if it exists; otherwise quietly train the default model.
inline CNN get_model(bool verbose = true) {
    const std::string path = repo_path("cnn/model.bin");
    if (file_exists(path)) {
        if (verbose) print("(loaded the trained model from {})\n", shown_path(path));
        return load_model(path);
    }
    if (verbose) {
        print("No {} yet, so training the default model first (a few seconds).", shown_path(path));
        print("To save it for next time run: ./run cnn/cnn\n");
    }
    const Split d = default_data();
    CNN model;
    train(model, d.train, d.val, {.verbose = false});
    return model;
}

}  // namespace cnn
