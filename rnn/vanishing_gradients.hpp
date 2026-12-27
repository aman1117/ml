#pragma once
/// @file
/// Why do vanilla RNNs struggle with long-range dependencies?
///
/// How much does the memory at step t still depend on the memory at an earlier step k? The answer
/// is a product with one factor per step, the newest step on the left:
///
///     dh_t/dh_k = prod_{i=k+1..t} diag(1 - h_i^2) W_hh
///
/// RandomRNN is an untrained RNN whose W_hh can be given any spectral radius (the size of its
/// largest eigenvalue). It runs forward, and then measures how large that product is as the
/// distance t - k grows.
///
/// - radius < 1  -> it shrinks exponentially (vanishing)
/// - radius > 1  -> with a linear activation, it grows exponentially (exploding);
///                  with tanh, saturation (slope ~ 0) often pulls it back down.

#include <cmath>
#include <string>
#include <vector>

#include "common/linalg.hpp"
#include "common/nd.hpp"

namespace rnn {

using namespace lab;

/// The spectral norm: the most by which M can stretch a vector (its largest singular value).
/// Multiply a vector by MᵀM again and again, and it turns into the direction that M stretches most
/// (power iteration).
inline double spectral_norm(const ArrD& M) {
    ArrD v = ones({M.dim(1)});
    double stretch = 0;
    for (int i = 0; i < 10000; ++i) {
        const ArrD u = matmul(M, v / norm(v));
        const double before = stretch;
        stretch = norm(u);
        if (stretch - before <= 1e-13 * stretch) break;
        v = matmul(u, M);  // Mᵀ u
    }
    return stretch;
}

class RandomRNN {
  public:
    explicit RandomRNN(i64 hidden = 64, i64 steps = 60, u64 seed = 0) {
        Generator rng(seed);
        W_hh_ = randn(rng, {hidden, hidden});
        W_hh_ /= std::abs(eigvals(W_hh_)[0]);  // eigvals() puts the largest one first: radius 1 now
        W_xh_ = randn(rng, {hidden, hidden}) * 0.1;
        xs_ = randn(rng, {steps, hidden});
    }

    /// norms[d] = ||dh_T/dh_(T-d)||, where T is the last step: the most by which a small change of
    /// the memory, made d steps before the end, is still felt at the end. activation: "tanh", or
    /// "linear" to see the effect of W_hh alone.
    std::vector<double> jacobian_norms(double radius, const std::string& activation = "tanh") const {
        const bool squash = activation == "tanh";
        const i64 H = W_hh_.dim(0), steps = xs_.dim(0);
        const ArrD W_hh = W_hh_ * radius;

        ArrD h({H});
        std::vector<ArrD> slopes;  // the derivative of the activation at each step
        for (i64 t = 0; t < steps; ++t) {
            h = matmul(W_xh_, xs_.row(t)) + matmul(W_hh, h);
            if (squash) h = tanh(h);
            slopes.push_back(squash ? 1.0 - h * h : ones({H}));
        }

        ArrD J = eye(H);  // dh_T/dh_T. Every step back adds one more factor on the right.
        std::vector<double> norms = {1.0};
        for (i64 t = steps - 1; t > 0; --t) {
            J = matmul(J, slopes[t].reshape({H, 1}) * W_hh);  // diag(slope) W_hh: row i times slope i
            norms.push_back(spectral_norm(J));
        }
        return norms;
    }

  private:
    ArrD W_hh_, W_xh_, xs_;
};

}  // namespace rnn
