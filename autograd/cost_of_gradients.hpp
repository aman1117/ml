#pragma once
/// @file
/// What a gradient costs, in time and in memory, measured on real networks.
/// cost_of_gradients.cpp prints the results, make_figures.cpp draws them.
///
/// Include it in one .cpp file per program: it replaces the allocation functions of the whole
/// program, so that every byte is counted. Run the measurements on one thread (set_num_threads(1)):
/// the times then do not depend on what else the computer does, and the bytes are always the same.

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <new>
#include <optional>

#include "autograd/nn.hpp"

// ---------------------------------------------------------------- counting bytes

namespace autograd {
/// CPU seconds this program has used. Unlike a clock on the wall, it stops while other programs run.
inline double cpu_seconds() { return static_cast<double>(std::clock()) / CLOCKS_PER_SEC; }
}  // namespace autograd

namespace autograd::memory {

inline std::atomic<lab::i64> live{0}, peak{0};  // bytes in use now, and at the worst moment

/// The curve "bytes in use over time": one sample per large allocation or release.
struct Sample {
    double seconds;
    lab::i64 bytes;
};
inline std::array<Sample, 8192> samples;  // a fixed array, because recording must not allocate
inline std::atomic<std::size_t> n_samples{0};

inline void count(lab::i64 bytes) {
    const lab::i64 now = live += bytes;
    for (lab::i64 top = peak; now > top && !peak.compare_exchange_weak(top, now);) {
    }
    if (std::abs(bytes) > 100000 && n_samples < samples.size()) samples[n_samples++] = {cpu_seconds(), now};
}

}  // namespace autograd::memory

/// `new` for the whole program: 16 extra bytes in front of every block remember its size.
void* operator new(std::size_t n) {
    char* const block = static_cast<char*>(std::malloc(n + 16));
    if (!block) throw std::bad_alloc();
    std::memcpy(block, &n, sizeof n);
    autograd::memory::count(static_cast<lab::i64>(n));
    return block + 16;
}
/// The same for the places that want nullptr instead of an exception (std::stable_sort is one).
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try {
        return operator new(n);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}
void operator delete(void* p) noexcept {
    if (!p) return;
    char* const block = static_cast<char*>(p) - 16;
    std::size_t n = 0;
    std::memcpy(&n, block, sizeof n);
    autograd::memory::count(-static_cast<lab::i64>(n));
    std::free(block);
}
void operator delete(void* p, std::size_t) noexcept { operator delete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { operator delete(p); }

namespace autograd {

using namespace lab;

/// Seconds for one call of fn: the best of five batches, each long enough for the clock.
template <class F> double seconds_per_call(F fn) {
    double best = INFINITY;
    for (int batch = 0; batch < 5; ++batch) {
        const double start = cpu_seconds();
        int calls = 0;
        while (cpu_seconds() - start < 0.01) fn(), ++calls;
        best = std::min(best, (cpu_seconds() - start) / calls);
    }
    return best;
}

// ---------------------------------------------------------------- 1. time: three ways to get all derivatives

/// Forward mode: a value and its derivative in ONE chosen direction travel together. One run
/// answers one question: how does everything change when this one parameter is nudged?
struct Dual {
    ArrD v, d;
};
/// x W + b. The derivative of a product: change the first factor, then the second.
inline Dual linear(const Dual& x, const ArrD& W, const ArrD& dW, const ArrD& b, const ArrD& db) {
    return {matmul(x.v, W) + b, matmul(x.d, W) + matmul(x.v, dW) + db};
}
inline Dual tanh(const Dual& x) {
    const ArrD y = lab::tanh(x.v);
    return {y, x.d * (1.0 - y * y)};
}
/// How the mean cross-entropy changes: (softmax - one-hot) / N times the change of the scores.
inline double d_cross_entropy(const Dual& z, const ArrI& y) {
    return sum((softmax(z.v) - one_hot(y, z.v.dim(-1))) * z.d) / static_cast<double>(y.size());
}

/// The classifier of mlp/: 2 inputs, two hidden layers of the same width, 3 classes.
struct Classifier {
    explicit Classifier(i64 width) {
        manual_seed(0);
        const std::vector<i64> sizes = {2, width, width, 3};
        for (std::size_t i = 0; i + 1 < sizes.size(); ++i) {
            params.push_back(parameter(init_normal<double>({sizes[i], sizes[i + 1]}, 1 / std::sqrt(static_cast<double>(sizes[i])))));
            params.push_back(parameter(init_normal<double>({sizes[i + 1]}, 0.1)));
        }
        X = init_normal<double>({64, 2});
        y = ArrI::from(torch_rng().randint(0, 3, 64));
    }
    i64 n_params() const {
        i64 n = 0;
        for (const auto& p : params) n += p.size();
        return n;
    }
    Tensor<double> loss() const {
        Tensor<double> h(X);
        for (std::size_t k = 0; k < params.size(); k += 2) {
            h = lab::linear(h, params[k], params[k + 1]);
            if (k + 2 < params.size()) h = lab::tanh(h);
        }
        return cross_entropy(h, y);
    }
    /// The derivative for one parameter: one run that carries derivatives along.
    double forward_mode(std::size_t which, i64 entry) const {
        Dual h{X, zeros_like(X)};
        for (std::size_t k = 0; k < params.size(); k += 2) {
            ArrD dW = zeros_like(params[k].value()), db = zeros_like(params[k + 1].value());
            if (which == k) dW[entry] = 1;  // nudge this one, keep all the others still
            if (which == k + 1) db[entry] = 1;
            h = linear(h, params[k].value(), dW, params[k + 1].value(), db);
            if (k + 2 < params.size()) h = tanh(h);
        }
        return d_cross_entropy(h, y);
    }
    /// The derivative for one parameter: two runs, a little to the right and a little to the left.
    double nudging(std::size_t which, i64 entry) const {
        const NoGrad off;
        double& w = params[which].node()->value[entry];
        const double old = w, eps = 1e-5;
        w = old + eps;
        const double up = loss().item();
        w = old - eps;
        const double down = loss().item();
        w = old;
        return (up - down) / (2 * eps);
    }
    std::vector<Tensor<double>> params;  // W, b, W, b, W, b
    ArrD X;
    ArrI y;
};

/// Seconds to get the derivative for EVERY parameter. Forward mode and nudging: one run is measured
/// and multiplied by the number of runs.
struct ModeCost {
    i64 n_params;
    double one_forward_run, reverse, forward_mode, nudging;
    double difference;  ///< largest difference between reverse and forward mode, over about 30 parameters
};
inline ModeCost cost_of_modes(i64 width) {
    const Classifier net(width);
    const auto P = static_cast<double>(net.n_params());
    ModeCost c{net.n_params(), 0, 0, 0, 0, 0};
    c.one_forward_run = seconds_per_call([&] {
        const NoGrad off;
        net.loss();
    });
    c.reverse = seconds_per_call([&] {
        for (auto p : net.params) p.zero_grad();
        net.loss().backward();
    });
    c.forward_mode = P * seconds_per_call([&] { net.forward_mode(2, 0); });
    c.nudging = P * seconds_per_call([&] { net.nudging(2, 0); });
    const i64 every = std::max<i64>(1, c.n_params / 30);
    i64 at = 0;
    for (std::size_t k = 0; k < net.params.size(); ++k)
        for (i64 i = 0; i < net.params[k].size(); ++i)
            if (at++ % every == 0) c.difference = std::max(c.difference, std::fabs(net.forward_mode(k, i) - net.params[k].grad()[i]));
    return c;
}

// ---------------------------------------------------------------- 2. memory: the price of reverse mode

/// 16 layers x -> tanh(x W + b) of width 256 on 1024 examples, in float: one array of
/// activations is 1024 * 256 * 4 bytes = 1.05 MB.
struct DeepNet {
    static constexpr i64 LAYERS = 16, WIDTH = 256, EXAMPLES = 1024;
    DeepNet() {
        manual_seed(0);
        for (i64 i = 0; i < LAYERS; ++i) layers.emplace_back(WIDTH, WIDTH);
        X = init_normal<float>({EXAMPLES, WIDTH});
    }
    /// Layers lo, lo + 1, ... hi - 1.
    Tensor<float> run(Tensor<float> h, i64 lo, i64 hi) const {
        for (i64 i = lo; i < hi; ++i) h = lab::tanh(layers[static_cast<std::size_t>(i)](h));
        return h;
    }
    /// pieces = 0: remember everything; k: checkpoint in k pieces, remember only where they meet.
    Tensor<float> loss(i64 pieces) const {
        Tensor<float> h(X);
        if (pieces == 0) return mean(square(run(h, 0, LAYERS)));
        const i64 size = LAYERS / pieces;
        for (i64 lo = 0; lo < LAYERS; lo += size) h = checkpoint<float>([this, lo, size](const Tensor<float>& x) { return run(x, lo, lo + size); }, h);
        return mean(square(h));
    }
    std::deque<Linear<float>> layers;
    ArrF X;
};

struct StepCost {
    double kept, peak;  ///< MB after the forward pass, and at the worst moment of the step
    double seconds;
    std::vector<std::pair<double, double>> curve;  ///< (seconds, MB) during the step
};
/// One step: forward and, with a graph, backward. The parameters themselves are not counted.
inline StepCost measure_step(const DeepNet& net, i64 pieces, bool graph = true) {
    for (const auto& l : net.layers) l.W.node()->grad = l.b.node()->grad = ArrF();
    const i64 before = memory::live;
    const auto mb = [&](i64 bytes) { return static_cast<double>(bytes - before) / 1e6; };
    memory::peak = before;
    memory::n_samples = 0;
    StepCost c;
    const double start = cpu_seconds();
    {
        std::optional<NoGrad> off;
        if (!graph) off.emplace();
        const Tensor<float> loss = net.loss(pieces);
        c.kept = mb(memory::live);
        if (graph) loss.backward();
    }
    c.seconds = cpu_seconds() - start;
    c.peak = mb(memory::peak);
    const std::size_t n = memory::n_samples;
    for (std::size_t i = 0; i < n; ++i) c.curve.push_back({memory::samples[i].seconds - start, mb(memory::samples[i].bytes)});
    return c;
}
/// The fastest of several runs (the memory is the same in all of them).
inline StepCost step_cost(const DeepNet& net, i64 pieces, bool graph = true) {
    StepCost best = measure_step(net, pieces, graph);
    for (int i = 0; i < 6; ++i) {
        StepCost c = measure_step(net, pieces, graph);
        if (c.seconds < best.seconds) best = std::move(c);
    }
    return best;
}

}  // namespace autograd
