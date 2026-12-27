#pragma once
/// @file
/// Autograd: a tensor that remembers how it was computed, so that gradients come for free.
///
///     Tensor<double> w(ArrD::of({0.3, -0.1}), true);        // true: we want dL/dw
///     auto y = tanh(sum(w * x));                             // builds a graph while computing
///     auto loss = square(y - 0.5);
///     loss.backward();                                       // walks the graph backwards
///     w.grad();                                              // dL/dw
///
/// Every operation does three things: compute its value, remember its inputs, and store a small
/// function (its "pullback") that turns dL/d(output) into dL/d(each input). backward() visits
/// the operations from last to first and calls those functions: the chain rule, one step at a
/// time, exactly as in mlp/backprop_by_hand.cpp. Nothing else is needed to train a GPT.
///
/// The type parameter is the number format: Tensor<double> for gradient checks, Tensor<float>
/// for training.

#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <numbers>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/nd.hpp"

namespace lab {

/// Backward passes are only recorded while this is on; see NoGrad.
inline bool& grad_enabled() {
    thread_local bool on = true;
    return on;
}
/// While alive, operations do not build a graph (evaluation, sampling): faster, less memory.
class NoGrad {
  public:
    NoGrad() : before_(grad_enabled()) { grad_enabled() = false; }
    ~NoGrad() { grad_enabled() = before_; }
    NoGrad(const NoGrad&) = delete;
    NoGrad& operator=(const NoGrad&) = delete;

  private:
    bool before_;
};

/// The generator behind weight initialisation, dropout and torch-style sampling.
inline TorchRng& torch_rng() {
    static TorchRng g(0);
    return g;
}
inline void manual_seed(u64 seed) { torch_rng().manual_seed(seed); }

/// Where does the time of a training step go? While a Profiler is alive, the engine measures every
/// operation of this thread. Without one it only tests a pointer.
///
///     Profiler p;
///     ... one training step ...
///     for (const auto& r : p.table(10)) print("{:14} {:5} {:8.4f} {:8.4f}", r.op, r.calls, r.forward, r.backward);
///
/// Forward time = time since the previous tensor was created, so work between two operations counts
/// for the second one (call skip() to leave it out). Backward time = time inside the pullback. What
/// a checkpoint runs again counts under its own name. "leaf" = tensors made from plain numbers.
class Profiler {
  public:
    struct Row {
        std::string op;
        i64 calls = 0;                     ///< forward runs
        double forward = 0, backward = 0;  ///< seconds
    };
    Profiler() : before_(active()) {
        active() = this;
        skip();
    }
    ~Profiler() {
        active() = before_;
        if (before_) before_->skip();
    }
    Profiler(const Profiler&) = delete;
    Profiler& operator=(const Profiler&) = delete;

    /// The n operations that took the most time, forward and backward together, slowest first.
    std::vector<Row> table(std::size_t n = 10) const {
        std::vector<Row> rows = rows_;
        std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.forward + a.backward > b.forward + b.backward; });
        if (rows.size() > n) rows.resize(n);
        return rows;
    }
    /// Charge nobody for the time since the last event.
    void skip() { last_ = Clock::now(); }

    // The engine calls these.
    static Profiler*& active() {
        thread_local Profiler* p = nullptr;
        return p;
    }
    void ran_forward(const char* op) {
        const double s = lap();
        Row& r = row(op);
        r.forward += s;
        ++r.calls;
    }
    void ran_backward(const char* op) {
        const double s = lap();
        row(op).backward += s;
    }

  private:
    using Clock = std::chrono::steady_clock;
    double lap() {
        const auto now = Clock::now();
        return std::chrono::duration<double>(now - std::exchange(last_, now)).count();
    }
    Row& row(const char* op) {
        for (Row& r : rows_) if (r.op == op) return r;
        rows_.push_back({op, 0, 0, 0});
        return rows_.back();
    }
    std::vector<Row> rows_;
    Clock::time_point last_;
    Profiler* before_;
};

template <class T> class Tensor;

namespace detail {
/// Give a variable another value until the end of the block, also when an exception ends it.
template <class V> class Scoped {
  public:
    Scoped(V& variable, V value) : variable_(variable), before_(std::exchange(variable, std::move(value))) {}
    ~Scoped() { variable_ = std::move(before_); }
    Scoped(const Scoped&) = delete;
    Scoped& operator=(const Scoped&) = delete;

  private:
    V& variable_;
    V before_;
};
/// While checkpoint() runs its part without a graph, the values from outside that the part uses.
template <class T> std::vector<Tensor<T>>*& outside_values() {
    thread_local std::vector<Tensor<T>>* list = nullptr;
    return list;
}
}  // namespace detail

template <class T> struct Node {
    Array<T> value;
    Array<T> grad;                                      // dL/d(value); empty until backward() reaches it
    bool needs_grad = false;
    bool released = false;                              // backward() has used the pullback and dropped it
    std::vector<std::shared_ptr<Node>> parents;         // the inputs of the operation
    std::function<void(const Array<T>&)> pullback;      // dL/d(this) -> adds to the parents' grads
    std::function<void(Array<T>&)> on_grad;             // leaves only: see Tensor::on_grad
    const char* op = "leaf";
    u64 id = 0;                                         // creation order: inputs always have smaller ids

    /// A value used in several places receives several gradients: they add up. A gradient always
    /// has the shape of its value.
    void add_grad(Array<T> g) {
        if (!needs_grad) return;
        if (g.size() != value.size()) shape_error("gradient", value.shape(), g.shape());
        if (g.shape() != value.shape()) g = std::move(g).reshape(value.shape());
        if (grad.shape() == value.shape() && !grad.empty()) grad += g;
        else grad = std::move(g);
    }
    /// The same for a gradient that belongs to positions lo, lo + 1, ... of one axis, added in
    /// place: with a full-size array for every slice, a loop over T time steps would cost T^2.
    void add_grad_slice(i64 lo, const Array<T>& g, int axis) {
        if (!needs_grad) return;
        if (grad.shape() != value.shape()) grad = Array<T>(value.shape());
        i64 outer = 1, inner = 1;
        for (int d = 0; d < axis; ++d) outer *= value.dim(d);
        for (int d = axis + 1; d < value.ndim(); ++d) inner *= value.dim(d);
        const i64 n = value.dim(axis), m = g.dim(axis);
        for (i64 o = 0; o < outer; ++o) {
            T* to = grad.data() + (o * n + lo) * inner;
            const T* from = g.data() + o * m * inner;
            for (i64 i = 0; i < m * inner; ++i) to[i] += from[i];
        }
    }
    /// Release long chains one node at a time instead of recursively (a recurrent network over
    /// thousands of steps would otherwise overflow the call stack).
    ~Node() {
        std::vector<std::shared_ptr<Node>> todo = std::move(parents);
        pullback = nullptr;
        while (!todo.empty()) {
            std::shared_ptr<Node> n = std::move(todo.back());
            todo.pop_back();
            if (n.use_count() == 1) {
                n->pullback = nullptr;
                for (auto& p : n->parents) todo.push_back(std::move(p));
                n->parents.clear();
            }
        }
    }
};

template <class T> class Tensor {
  public:
    using NodePtr = std::shared_ptr<Node<T>>;
    Tensor() = default;
    explicit Tensor(Array<T> value, bool needs_grad = false) {
        create(std::move(value), "leaf");
        n_->needs_grad = needs_grad;
    }
    /// The result of an operation. The pullback is kept only if some input needs a gradient.
    Tensor(Array<T> value, const char* op, std::initializer_list<Tensor> inputs, std::function<void(const Array<T>&)> pullback)
        : Tensor(std::move(value), op, std::vector<Tensor>(inputs), std::move(pullback)) {}
    Tensor(Array<T> value, const char* op, const std::vector<Tensor>& inputs, std::function<void(const Array<T>&)> pullback) {
        create(std::move(value), op);
        if (!grad_enabled()) {
            if (auto* list = detail::outside_values<T>())
                for (const Tensor& t : inputs)
                    if (t.needs_grad() && std::none_of(list->begin(), list->end(), [&](const Tensor& o) { return o.n_ == t.n_; })) list->push_back(t);
            return;
        }
        for (const Tensor& t : inputs) n_->needs_grad |= t.needs_grad();
        if (!n_->needs_grad) return;
        for (const Tensor& t : inputs) n_->parents.push_back(t.n_);
        n_->pullback = std::move(pullback);
    }

    bool defined() const { return n_ != nullptr; }
    const Array<T>& value() const { return n_->value; }
    Array<T>& value() { return n_->value; }
    bool has_grad() const { return !n_->grad.empty(); }
    const Array<T>& grad() const { return n_->grad; }
    Array<T>& grad() { return n_->grad; }
    void zero_grad() { n_->grad = Array<T>(); }
    bool needs_grad() const { return n_ && n_->needs_grad; }
    void set_needs_grad(bool on) { n_->needs_grad = on; }
    const NodePtr& node() const { return n_; }

    const Shape& shape() const { return n_->value.shape(); }
    int ndim() const { return n_->value.ndim(); }
    i64 dim(int axis) const { return n_->value.dim(axis); }
    i64 size() const { return n_->value.size(); }
    /// The single number of a one-element tensor.
    T item() const {
        if (size() != 1) throw std::invalid_argument("item() on a tensor of shape " + shape_str(shape()));
        return n_->value[0];
    }
    /// The same numbers, cut off from the graph.
    Tensor detach() const { return Tensor(n_->value); }

    void backward() const {
        if (size() != 1) throw std::invalid_argument("backward() starts from a single number (the loss)");
        backward(Array<T>(shape(), T{1}));
    }
    /// Start from dL/d(this) = seed. Values older than the id `since` receive their gradient but
    /// are not walked through: checkpoint() leaves them to the backward pass that called it.
    void backward(const Array<T>& seed, u64 since = 0) const {
        if (!needs_grad()) throw std::logic_error("backward(): nothing in this graph needs a gradient");
        // Collect everything the loss depends on, and count how often each value is used. Ids grow
        // with time, so sorting by id puts every operation after its inputs; walking that order
        // backwards is all the scheduling we need.
        std::vector<NodePtr> order;
        std::unordered_map<Node<T>*, int> uses = {{n_.get(), 1}};  // the seed is one use of the loss
        std::vector<NodePtr> todo = {n_};
        while (!todo.empty()) {
            NodePtr n = std::move(todo.back());
            todo.pop_back();
            for (const NodePtr& p : n->parents)
                if (p->needs_grad && p->id >= since && uses[p.get()]++ == 0) todo.push_back(p);
            order.push_back(std::move(n));
        }
        std::sort(order.begin(), order.end(), [](const NodePtr& a, const NodePtr& b) { return a->id > b->id; });
        // One use of p has sent its gradient. After the last one, the gradient is complete.
        const auto arrived = [&uses](Node<T>& p) {
            const auto it = uses.find(&p);
            if (it != uses.end() && --it->second == 0 && p.on_grad && !p.grad.empty()) p.on_grad(p.grad);
        };
        Profiler* const profiler = Profiler::active();
        n_->add_grad(seed);
        arrived(*n_);
        for (NodePtr& n : order) {
            if (n->released && !n->grad.empty())  // silently stopping here would give wrong gradients
                throw std::logic_error(std::string("backward(): the graph behind this '") + n->op + "' was released by an earlier backward(). Run the forward pass again, "
                                       "add the losses before a single backward(), or detach() the shared value");
            if (!n->pullback) continue;  // only leaves (parameters, inputs) keep their gradient
            if (profiler) profiler->skip();
            if (!n->grad.empty()) n->pullback(n->grad);
            if (profiler) profiler->ran_backward(n->op);
            for (const NodePtr& p : n->parents) arrived(*p);
            n->grad = Array<T>();
            n->pullback = nullptr;
            n->parents.clear();
            n->released = true;
            n.reset();  // no later pullback needs this value: free it now, unless someone else holds it
        }
        if (profiler) profiler->skip();
    }
    /// Call fn once per backward(), as soon as the last operation that uses this leaf has added its
    /// gradient, while the rest of the backward pass still has to run. fn receives the leaf's whole
    /// gradient (with what earlier backward() calls left there) and may change it in place.
    /// Data-parallel training starts sending gradients from here. A leaf has one hook: a new one
    /// replaces it, on_grad(nullptr) removes it. A leaf that the loss does not use is not called.
    void on_grad(std::function<void(Array<T>&)> fn) const {
        if (n_->pullback || n_->released) throw std::logic_error("on_grad() is for leaves (parameters, inputs), not for the result of an operation");
        n_->on_grad = std::move(fn);
    }

    // Shape operations, as methods because they read naturally that way.
    Tensor reshape(Shape s) const {
        const auto a = n_;
        const Shape from = shape();
        return Tensor(n_->value.reshape(std::move(s)), "reshape", {*this}, [a, from](const Array<T>& g) { a->add_grad(g.reshape(from)); });
    }
    Tensor permute(const std::vector<int>& axes) const {
        std::vector<int> back(axes.size());
        for (std::size_t i = 0; i < axes.size(); ++i) back[axes[i]] = static_cast<int>(i);
        const auto a = n_;
        return Tensor(n_->value.permute(axes), "permute", {*this}, [a, back](const Array<T>& g) { a->add_grad(g.permute(back)); });
    }
    Tensor swapaxes(int x, int y) const {
        std::vector<int> ax(static_cast<std::size_t>(ndim()));
        std::iota(ax.begin(), ax.end(), 0);
        std::swap(ax[norm_axis(x, ndim())], ax[norm_axis(y, ndim())]);
        return permute(ax);
    }
    Tensor t() const { return swapaxes(-1, -2); }
    Tensor slice(i64 lo, i64 hi, int axis = 0) const {
        axis = norm_axis(axis, ndim());
        const i64 n = dim(axis);
        if (lo < 0) lo += n;
        if (hi < 0) hi += n;
        lo = std::clamp<i64>(lo, 0, n), hi = std::clamp<i64>(hi, lo, n);
        const auto a = n_;
        return Tensor(n_->value.slice(lo, hi, axis), "slice", {*this}, [a, lo, axis](const Array<T>& g) {
            a->add_grad_slice(lo, g, axis);
        });
    }
    /// Rows (or other slices) by position, repeats allowed. Negative positions count from the end.
    Tensor take(const std::vector<i64>& positions, int axis = 0) const {
        axis = norm_axis(axis, ndim());
        std::vector<i64> idx = positions;
        for (i64& i : idx) if (i < 0) i += dim(axis);
        const auto a = n_;
        return Tensor(n_->value.take(positions, axis), "take", {*this}, [a, idx, axis](const Array<T>& g) {
            Array<T> full(a->value.shape());
            i64 outer = 1, inner = 1;
            for (int d = 0; d < axis; ++d) outer *= full.dim(d);
            for (int d = axis + 1; d < full.ndim(); ++d) inner *= full.dim(d);
            const i64 n = full.dim(axis), m = static_cast<i64>(idx.size());
            for (i64 o = 0; o < outer; ++o)
                for (i64 k = 0; k < m; ++k)
                    for (i64 i = 0; i < inner; ++i) full[(o * n + idx[k]) * inner + i] += g[(o * m + k) * inner + i];
            a->add_grad(std::move(full));
        });
    }

  private:
    void create(Array<T> value, const char* op) {
        static std::atomic<u64> ids{0};
        n_ = std::make_shared<Node<T>>();
        n_->value = std::move(value);
        n_->op = op;
        n_->id = ++ids;
        if (Profiler* p = Profiler::active()) p->ran_forward(op);
    }
    NodePtr n_;
};

/// A trainable tensor.
template <class T> Tensor<T> parameter(Array<T> value) { return Tensor<T>(std::move(value), true); }

// ---------------------------------------------------------------- arithmetic (with broadcasting)

template <class T> Tensor<T> operator+(const Tensor<T>& a, const Tensor<T>& b) {
    const auto x = a.node(), y = b.node();
    return Tensor<T>(a.value() + b.value(), "+", {a, b}, [x, y](const Array<T>& g) {
        x->add_grad(sum_to(g, x->value.shape()));
        y->add_grad(sum_to(g, y->value.shape()));
    });
}
template <class T> Tensor<T> operator-(const Tensor<T>& a, const Tensor<T>& b) {
    const auto x = a.node(), y = b.node();
    return Tensor<T>(a.value() - b.value(), "-", {a, b}, [x, y](const Array<T>& g) {
        x->add_grad(sum_to(g, x->value.shape()));
        y->add_grad(sum_to(-g, y->value.shape()));
    });
}
template <class T> Tensor<T> operator*(const Tensor<T>& a, const Tensor<T>& b) {
    const auto x = a.node(), y = b.node();
    return Tensor<T>(a.value() * b.value(), "*", {a, b}, [x, y](const Array<T>& g) {
        if (x->needs_grad) x->add_grad(sum_to(g * y->value, x->value.shape()));
        if (y->needs_grad) y->add_grad(sum_to(g * x->value, y->value.shape()));
    });
}
template <class T> Tensor<T> operator/(const Tensor<T>& a, const Tensor<T>& b) {
    const auto x = a.node(), y = b.node();
    return Tensor<T>(a.value() / b.value(), "/", {a, b}, [x, y](const Array<T>& g) {
        const Array<T> gx = g / y->value;
        if (y->needs_grad) y->add_grad(sum_to(-(gx * x->value / y->value), y->value.shape()));
        x->add_grad(sum_to(gx, x->value.shape()));
    });
}

namespace detail {
/// f applied to every element, with derivative d(x, y) where y = f(x). Work is split over threads.
template <class T, class F, class D> Tensor<T> elementwise(const Tensor<T>& a, const char* name, F fn, D deriv) {
    Array<T> y(a.shape());
    const T* in = a.value().data();
    T* out = y.data();
    parallel_for(a.size(), 16384, [&](i64 lo, i64 hi) {
        for (i64 i = lo; i < hi; ++i) out[i] = fn(in[i]);
    });
    if (!grad_enabled() || !a.needs_grad()) return Tensor<T>(std::move(y), name, {a}, nullptr);
    const auto x = a.node();
    auto keep = std::make_shared<Array<T>>(y);
    return Tensor<T>(std::move(y), name, {a}, [x, keep, deriv](const Array<T>& g) {
        Array<T> dx(g.shape());
        const T *in = x->value.data(), *yv = keep->data(), *gv = g.data();
        T* o = dx.data();
        parallel_for(g.size(), 16384, [&](i64 lo, i64 hi) {
            for (i64 i = lo; i < hi; ++i) o[i] = gv[i] * deriv(in[i], yv[i]);
        });
        x->add_grad(std::move(dx));
    });
}

}  // namespace detail

// Constants: c + a, a * c and so on.
template <class T> Tensor<T> operator+(const Tensor<T>& a, std::type_identity_t<T> c) {
    return detail::elementwise(a, "+c", [c](T x) { return x + c; }, [](T, T) { return T{1}; });
}
template <class T> Tensor<T> operator+(std::type_identity_t<T> c, const Tensor<T>& a) { return a + c; }
template <class T> Tensor<T> operator-(const Tensor<T>& a, std::type_identity_t<T> c) { return a + (-c); }
template <class T> Tensor<T> operator-(std::type_identity_t<T> c, const Tensor<T>& a) {
    return detail::elementwise(a, "c-", [c](T x) { return c - x; }, [](T, T) { return T{-1}; });
}
template <class T> Tensor<T> operator*(const Tensor<T>& a, std::type_identity_t<T> c) {
    return detail::elementwise(a, "*c", [c](T x) { return x * c; }, [c](T, T) { return c; });
}
template <class T> Tensor<T> operator*(std::type_identity_t<T> c, const Tensor<T>& a) { return a * c; }
template <class T> Tensor<T> operator/(const Tensor<T>& a, std::type_identity_t<T> c) { return a * (T{1} / c); }
template <class T> Tensor<T> operator-(const Tensor<T>& a) { return a * T{-1}; }
// Arrays act as constants.
template <class T> Tensor<T> operator+(const Tensor<T>& a, const Array<T>& b) { return a + Tensor<T>(b); }
template <class T> Tensor<T> operator-(const Tensor<T>& a, const Array<T>& b) { return a - Tensor<T>(b); }
template <class T> Tensor<T> operator*(const Tensor<T>& a, const Array<T>& b) { return a * Tensor<T>(b); }

// ---------------------------------------------------------------- functions of one number

template <class T> Tensor<T> relu(const Tensor<T>& a) {
    return detail::elementwise(a, "relu", [](T x) { return x > 0 ? x : T{0}; }, [](T x, T) { return x > 0 ? T{1} : T{0}; });
}
template <class T> Tensor<T> tanh(const Tensor<T>& a) {
    return detail::elementwise(a, "tanh", [](T x) { return fast::tanh(x); }, [](T, T y) { return T{1} - y * y; });
}
template <class T> Tensor<T> sigmoid(const Tensor<T>& a) {
    return detail::elementwise(a, "sigmoid", [](T x) { return T{1} / (T{1} + fast::exp(-x)); }, [](T, T y) { return y * (T{1} - y); });
}
template <class T> Tensor<T> exp(const Tensor<T>& a) {
    return detail::elementwise(a, "exp", [](T x) { return fast::exp(x); }, [](T, T y) { return y; });
}
template <class T> Tensor<T> log(const Tensor<T>& a) {
    return detail::elementwise(a, "log", [](T x) { return std::log(x); }, [](T x, T) { return T{1} / x; });
}
template <class T> Tensor<T> sqrt(const Tensor<T>& a) {
    return detail::elementwise(a, "sqrt", [](T x) { return std::sqrt(x); }, [](T, T y) { return T{0.5} / y; });
}
template <class T> Tensor<T> square(const Tensor<T>& a) {
    return detail::elementwise(a, "square", [](T x) { return x * x; }, [](T x, T) { return 2 * x; });
}
template <class T> Tensor<T> abs(const Tensor<T>& a) {
    return detail::elementwise(a, "abs", [](T x) { return std::fabs(x); }, [](T x, T) { return x > 0 ? T{1} : x < 0 ? T{-1} : T{0}; });
}
template <class T> Tensor<T> pow(const Tensor<T>& a, T p) {
    return detail::elementwise(a, "pow", [p](T x) { return std::pow(x, p); }, [p](T x, T) { return p * std::pow(x, p - 1); });
}
/// The tanh form of GELU used by GPT-2: x * P(Z < x), approximately.
template <class T> Tensor<T> gelu(const Tensor<T>& a) {
    constexpr T k = static_cast<T>(0.7978845608028654), c = static_cast<T>(0.044715);  // k = sqrt(2 / pi)
    return detail::elementwise(
        a, "gelu", [](T x) { return T{0.5} * x * (T{1} + fast::tanh(k * (x + c * x * x * x))); },
        [](T x, T) {
            const T t = fast::tanh(k * (x + c * x * x * x));
            return T{0.5} * (T{1} + t) + T{0.5} * x * (T{1} - t * t) * k * (T{1} + 3 * c * x * x);
        });
}
/// The exact GELU: x * P(Z < x) for a standard normal Z.
template <class T> Tensor<T> gelu_exact(const Tensor<T>& a) {
    return detail::elementwise(
        a, "gelu", [](T x) { return static_cast<T>(0.5 * x * std::erfc(-x / std::numbers::sqrt2)); },
        [](T x, T) { return static_cast<T>(0.5 * std::erfc(-x / std::numbers::sqrt2) + x * std::exp(-0.5 * x * x) / std::sqrt(2 * std::numbers::pi)); });
}
/// SiLU (Swish): x * sigmoid(x).
template <class T> Tensor<T> silu(const Tensor<T>& a) {
    return detail::elementwise(a, "silu", [](T x) { return x / (T{1} + fast::exp(-x)); }, [](T x, T) {
        const T s = T{1} / (T{1} + fast::exp(-x));
        return s + x * s * (T{1} - s);
    });
}
/// log(sigmoid(x)), without computing sigmoid(x) when it would round to 0.
template <class T> Tensor<T> log_sigmoid(const Tensor<T>& a) {
    return detail::elementwise(a, "logsigmoid", [](T x) { return -(std::max(-x, T{0}) + std::log1p(std::exp(-std::fabs(x)))); },
                               [](T x, T) { return T{1} / (T{1} + fast::exp(x)); });
}

// ---------------------------------------------------------------- sums and products

template <class T> Tensor<T> sum(const Tensor<T>& a) {
    const auto x = a.node();
    return Tensor<T>(Array<T>(Shape{}, sum(a.value())), "sum", {a}, [x](const Array<T>& g) { x->add_grad(Array<T>(x->value.shape(), g[0])); });
}
template <class T> Tensor<T> mean(const Tensor<T>& a) { return sum(a) / static_cast<T>(a.size()); }
template <class T> Tensor<T> sum(const Tensor<T>& a, int axis, bool keepdims = false) {
    axis = norm_axis(axis, a.ndim());
    const auto x = a.node();
    return Tensor<T>(sum(a.value(), axis, keepdims), "sum", {a}, [x, axis](const Array<T>& g) {
        Shape s = x->value.shape();
        s[axis] = 1;
        x->add_grad(broadcast_to(g.reshape(s), x->value.shape()));
    });
}
template <class T> Tensor<T> mean(const Tensor<T>& a, int axis, bool keepdims = false) {
    return sum(a, axis, keepdims) / static_cast<T>(a.dim(axis));
}
/// Largest value along an axis; the gradient goes to the winner only.
template <class T> Tensor<T> max(const Tensor<T>& a, int axis) {
    axis = norm_axis(axis, a.ndim());
    const ArrI at = argmax(a.value(), axis);
    const auto x = a.node();
    return Tensor<T>(max(a.value(), axis), "max", {a}, [x, at, axis](const Array<T>& g) {
        Array<T> full(x->value.shape());
        i64 outer = 1, inner = 1;
        for (int d = 0; d < axis; ++d) outer *= full.dim(d);
        for (int d = axis + 1; d < full.ndim(); ++d) inner *= full.dim(d);
        for (i64 o = 0; o < outer; ++o)
            for (i64 i = 0; i < inner; ++i) full[(o * full.dim(axis) + at[o * inner + i]) * inner + i] = g[o * inner + i];
        x->add_grad(std::move(full));
    });
}

/// Matrix product; leading axes are batch axes and broadcast.
template <class T> Tensor<T> matmul(const Tensor<T>& a, const Tensor<T>& b) {
    if (a.ndim() < 2 || b.ndim() < 2) throw std::invalid_argument("matmul on tensors needs at least 2 axes");
    const auto x = a.node(), y = b.node();
    return Tensor<T>(matmul(a.value(), b.value()), "@", {a, b}, [x, y](const Array<T>& g) {
        const Array<T>&A = x->value, &B = y->value;
        if (x->needs_grad) x->add_grad(sum_to(matmul(g, B.swapaxes(-1, -2)), A.shape()));
        if (!y->needs_grad) return;
        if (B.ndim() == 2) {  // one matrix for the whole batch: flatten the batch into rows
            const Array<T> At = A.ndim() == 2 ? A.t() : A.reshape({-1, A.dim(-1)}).t();
            y->add_grad(matmul(At, g.ndim() == 2 ? g : g.reshape({-1, g.dim(-1)})));
        } else {
            y->add_grad(sum_to(matmul(A.swapaxes(-1, -2), g), B.shape()));
        }
    });
}

/// x W + b for x of shape (..., in), W (in, out), b (out): the fused form of the most common pair.
template <class T> Tensor<T> linear(const Tensor<T>& x, const Tensor<T>& W, const Tensor<T>& b = {}) {
    const i64 in = W.dim(0), out = W.dim(1), rows = x.size() / std::max<i64>(1, in);
    if (x.dim(-1) != in) shape_error("linear", x.shape(), W.shape());
    if (b.defined() && b.size() != out) shape_error("linear bias", W.shape(), b.shape());
    Shape s = x.shape();
    s.back() = out;
    Array<T> y(s);
    if (b.defined()) for (i64 r = 0; r < rows; ++r) std::copy_n(b.value().data(), out, y.data() + r * out);
    gemm(rows, out, in, x.value().data(), W.value().data(), y.data());
    std::vector<Tensor<T>> inputs = {x, W};
    if (b.defined()) inputs.push_back(b);
    const auto xn = x.node(), wn = W.node(), bn = b.defined() ? b.node() : nullptr;
    return Tensor<T>(std::move(y), "linear", inputs, [=](const Array<T>& g) {
        if (wn->needs_grad) {
            const Array<T> xt = xn->value.reshape({rows, in}).t();
            Array<T> dW({in, out});
            gemm(in, out, rows, xt.data(), g.data(), dW.data());
            wn->add_grad(std::move(dW));
        }
        if (bn && bn->needs_grad) bn->add_grad(sum(g.reshape({rows, out}), 0));
        if (xn->needs_grad) {
            const Array<T> wt = wn->value.t();
            Array<T> dx(xn->value.shape());
            gemm(rows, in, out, g.data(), wt.data(), dx.data());
            xn->add_grad(std::move(dx));
        }
    });
}

template <class T> Tensor<T> concat(const std::vector<Tensor<T>>& parts, int axis = 0) {
    std::vector<Array<T>> v;
    for (const auto& p : parts) v.push_back(p.value());
    axis = norm_axis(axis, parts.at(0).ndim());
    return Tensor<T>(concat(v, axis), "concat", parts, [parts, axis](const Array<T>& g) {
        i64 at = 0;
        for (const auto& p : parts) {
            const i64 n = p.dim(axis);
            if (p.needs_grad()) p.node()->add_grad(g.slice(at, at + n, axis));
            at += n;
        }
    });
}
template <class T> Tensor<T> stack(const std::vector<Tensor<T>>& parts, int axis = 0) {
    std::vector<Tensor<T>> r;
    const int nd = parts.at(0).ndim() + 1;
    axis = norm_axis(axis, nd);
    for (const auto& p : parts) {
        Shape s(static_cast<std::size_t>(nd), 1);  // the same shape with a 1 at `axis`
        for (int i = 0, j = 0; i < nd; ++i) if (i != axis) s[static_cast<std::size_t>(i)] = p.dim(j++);
        r.push_back(p.reshape(s));
    }
    return concat(r, axis);
}
/// Where mask is true, replace the value by a constant (and stop the gradient there).
template <class T> Tensor<T> masked_fill(const Tensor<T>& a, const Mask& mask, std::type_identity_t<T> c) {
    const Mask m = broadcast_to(mask, a.shape());
    if (m.shape() != a.shape()) shape_error("masked_fill", a.shape(), mask.shape());
    const auto x = a.node();
    return Tensor<T>(where(m, c, a.value()), "masked_fill", {a}, [x, m](const Array<T>& g) { x->add_grad(where(m, T{0}, g)); });
}
/// a[..., idx]: one entry per row along the last axis.
template <class T> Tensor<T> gather_last(const Tensor<T>& a, const ArrI& idx) {
    const i64 m = a.dim(-1);
    if (a.size() != idx.size() * m) shape_error("gather_last", a.shape(), idx.shape());
    Array<T> y(idx.shape());
    for (i64 i = 0; i < idx.size(); ++i) {
        if (idx[i] < 0 || idx[i] >= m) throw std::out_of_range("gather_last: position " + std::to_string(idx[i]) + " on an axis of size " + std::to_string(m));
        y[i] = a.value()[i * m + idx[i]];
    }
    const auto x = a.node();
    return Tensor<T>(std::move(y), "gather", {a}, [x, idx, m](const Array<T>& g) {
        Array<T> full(x->value.shape());
        for (i64 i = 0; i < idx.size(); ++i) full[i * m + idx[i]] = g[i];
        x->add_grad(std::move(full));
    });
}

// ---------------------------------------------------------------- softmax, losses

/// Softmax along the last axis.
template <class T> Tensor<T> softmax(const Tensor<T>& a) {
    auto y = std::make_shared<Array<T>>(softmax(a.value()));
    const auto x = a.node();
    return Tensor<T>(*y, "softmax", {a}, [x, y](const Array<T>& g) {
        // dL/dx_i = y_i (g_i - sum_j g_j y_j)
        Array<T> dx(g.shape());
        const i64 m = g.dim(-1);
        for (i64 r = 0; r < g.size() / m; ++r) {
            const T *yr = y->data() + r * m, *gr = g.data() + r * m;
            T dot = 0;
            for (i64 i = 0; i < m; ++i) dot += gr[i] * yr[i];
            for (i64 i = 0; i < m; ++i) dx[r * m + i] = yr[i] * (gr[i] - dot);
        }
        x->add_grad(std::move(dx));
    });
}
template <class T> Array<T> log_softmax(const Array<T>& x) {
    Array<T> y(x.shape());
    const i64 m = x.dim(-1);
    for (i64 r = 0; r < x.size() / m; ++r) {
        const T* in = x.data() + r * m;
        const T top = *std::max_element(in, in + m);
        T s = 0;
        for (i64 i = 0; i < m; ++i) s += std::exp(in[i] - top);
        const T l = std::log(s) + top;
        for (i64 i = 0; i < m; ++i) y[r * m + i] = in[i] - l;
    }
    return y;
}
template <class T> Tensor<T> log_softmax(const Tensor<T>& a) {
    auto y = std::make_shared<Array<T>>(log_softmax(a.value()));
    const auto x = a.node();
    return Tensor<T>(*y, "log_softmax", {a}, [x, y](const Array<T>& g) {
        Array<T> dx = g;
        const i64 m = g.dim(-1);
        for (i64 r = 0; r < g.size() / m; ++r) {
            T s = 0;
            for (i64 i = 0; i < m; ++i) s += g[r * m + i];
            for (i64 i = 0; i < m; ++i) dx[r * m + i] -= s * std::exp((*y)[r * m + i]);
        }
        x->add_grad(std::move(dx));
    });
}

/// Mean of -log softmax(logits)[target] over all rows. logits: (..., V); targets: the shape of the
/// leading axes. Rows whose target equals `ignore` do not count (padding).
template <class T> Tensor<T> cross_entropy(const Tensor<T>& logits, const ArrI& targets, i64 ignore = -100) {
    const i64 V = logits.dim(-1), n = targets.size();
    if (logits.size() != n * V) shape_error("cross_entropy", logits.shape(), targets.shape());
    auto p = std::make_shared<Array<T>>(logits.shape());
    std::vector<double> loss(static_cast<std::size_t>(n), 0);
    i64 used = 0;
    for (const i64 t : targets) {
        if (t == ignore) continue;
        if (t < 0 || t >= V) throw std::out_of_range("cross_entropy: target " + std::to_string(t) + " with " + std::to_string(V) + " classes");
        ++used;
    }
    parallel_for(n, 512, [&](i64 lo, i64 hi) {
        for (i64 r = lo; r < hi; ++r) {
            const T* x = logits.value().data() + r * V;
            T* q = p->data() + r * V;
            if (targets[r] == ignore) continue;
            T top = x[0];
            for (i64 i = 1; i < V; ++i) top = x[i] > top ? x[i] : top;
            T s = 0;
            for (i64 i = 0; i < V; ++i) q[i] = fast::exp(x[i] - top);
            for (i64 i = 0; i < V; ++i) s += q[i];
            for (i64 i = 0; i < V; ++i) q[i] /= s;
            loss[r] = std::log(static_cast<double>(s)) + static_cast<double>(top) - static_cast<double>(x[targets[r]]);
        }
    });
    double total = 0;
    for (const double l : loss) total += l;
    const auto x = logits.node();
    return Tensor<T>(Array<T>(Shape{}, static_cast<T>(total / static_cast<double>(used))), "cross_entropy", {logits}, [x, p, targets, V, n, used, ignore](const Array<T>& g) {
        Array<T> dx = *p;  // (softmax - one-hot) / number of rows
        const T k = g[0] / static_cast<T>(used);
        for (i64 r = 0; r < n; ++r)
            if (targets[r] != ignore) dx[r * V + targets[r]] -= T{1};
        dx *= k;
        x->add_grad(std::move(dx));
    });
}

// ---------------------------------------------------------------- layers with their own backward

/// Rows of a table by index: idx (...) -> (..., D). The gradient is added to the rows that were used.
template <class T> Tensor<T> embedding(const Tensor<T>& table, const ArrI& idx) {
    const i64 D = table.dim(1), V = table.dim(0);
    Shape s = idx.shape();
    s.push_back(D);
    Array<T> y(s);
    for (i64 i = 0; i < idx.size(); ++i) {
        if (idx[i] < 0 || idx[i] >= V) throw std::out_of_range("embedding: index " + std::to_string(idx[i]) + " with " + std::to_string(V) + " rows");
        std::copy_n(table.value().data() + idx[i] * D, D, y.data() + i * D);
    }
    const auto w = table.node();
    return Tensor<T>(std::move(y), "embedding", {table}, [w, idx, D](const Array<T>& g) {
        Array<T> full(w->value.shape());
        for (i64 i = 0; i < idx.size(); ++i) {
            T* row = full.data() + idx[i] * D;
            const T* gr = g.data() + i * D;
            for (i64 d = 0; d < D; ++d) row[d] += gr[d];
        }
        w->add_grad(std::move(full));
    });
}

/// gamma * (x - mean) / sqrt(var + eps) + beta over the last axis.
template <class T> Tensor<T> layer_norm(const Tensor<T>& x, const Tensor<T>& gamma, const Tensor<T>& beta, double eps = 1e-5) {
    const i64 D = x.dim(-1), rows = x.size() / D;
    if (gamma.size() != D) shape_error("layer_norm gamma", x.shape(), gamma.shape());
    if (beta.defined() && beta.size() != D) shape_error("layer_norm beta", x.shape(), beta.shape());
    auto z = std::make_shared<Array<T>>(x.shape());  // the normalised x
    auto inv = std::make_shared<std::vector<T>>(static_cast<std::size_t>(rows));
    Array<T> y(x.shape());
    const T *gm = gamma.value().data(), *bt = beta.defined() ? beta.value().data() : nullptr;
    parallel_for(rows, 512, [&](i64 lo, i64 hi) {
        for (i64 r = lo; r < hi; ++r) {
            const T* in = x.value().data() + r * D;
            T *zr = z->data() + r * D, *yr = y.data() + r * D;
            T m = 0, v = 0;
            for (i64 i = 0; i < D; ++i) m += in[i];
            m /= static_cast<T>(D);
            for (i64 i = 0; i < D; ++i) v += (in[i] - m) * (in[i] - m);
            const T k = T{1} / std::sqrt(v / static_cast<T>(D) + static_cast<T>(eps));
            (*inv)[r] = k;
            for (i64 i = 0; i < D; ++i) zr[i] = (in[i] - m) * k;
            for (i64 i = 0; i < D; ++i) yr[i] = zr[i] * gm[i] + (bt ? bt[i] : T{0});
        }
    });
    std::vector<Tensor<T>> inputs = {x, gamma};
    if (beta.defined()) inputs.push_back(beta);
    const auto xn = x.node(), gn = gamma.node(), bn = beta.defined() ? beta.node() : nullptr;
    return Tensor<T>(std::move(y), "layer_norm", inputs, [=](const Array<T>& g) {
        Array<T> dg({D}), db({D}), dx(g.shape());
        for (i64 r = 0; r < rows; ++r) {
            const T *gr = g.data() + r * D, *zr = z->data() + r * D;
            for (i64 i = 0; i < D; ++i) dg[i] += gr[i] * zr[i], db[i] += gr[i];
            T m = 0, dot = 0;  // through the division by the standard deviation, then the mean
            for (i64 i = 0; i < D; ++i) {
                const T h = gr[i] * gn->value[i];
                m += h, dot += h * zr[i];
            }
            m /= static_cast<T>(D), dot /= static_cast<T>(D);
            const T k = (*inv)[r];
            T* o = dx.data() + r * D;
            for (i64 i = 0; i < D; ++i) o[i] = (gr[i] * gn->value[i] - m - zr[i] * dot) * k;
        }
        gn->add_grad(std::move(dg));
        if (bn) bn->add_grad(std::move(db));
        xn->add_grad(std::move(dx));
    });
}

/// gamma * x / sqrt(mean(x^2) + eps) over the last axis: LayerNorm without centring.
template <class T> Tensor<T> rms_norm(const Tensor<T>& x, const Tensor<T>& gamma, double eps = 1e-5) {
    const i64 D = x.dim(-1), rows = x.size() / D;
    if (gamma.size() != D) shape_error("rms_norm gamma", x.shape(), gamma.shape());
    auto z = std::make_shared<Array<T>>(x.shape());
    auto inv = std::make_shared<std::vector<T>>(static_cast<std::size_t>(rows));
    Array<T> y(x.shape());
    for (i64 r = 0; r < rows; ++r) {
        const T* in = x.value().data() + r * D;
        T v = 0;
        for (i64 i = 0; i < D; ++i) v += in[i] * in[i];
        const T k = T{1} / std::sqrt(v / static_cast<T>(D) + static_cast<T>(eps));
        (*inv)[r] = k;
        for (i64 i = 0; i < D; ++i) (*z)[r * D + i] = in[i] * k, y[r * D + i] = in[i] * k * gamma.value()[i];
    }
    const auto xn = x.node(), gn = gamma.node();
    return Tensor<T>(std::move(y), "rms_norm", {x, gamma}, [=](const Array<T>& g) {
        Array<T> dg({D}), dx(g.shape());
        for (i64 r = 0; r < rows; ++r) {
            const T *gr = g.data() + r * D, *zr = z->data() + r * D;
            T dot = 0;
            for (i64 i = 0; i < D; ++i) dg[i] += gr[i] * zr[i], dot += gr[i] * gn->value[i] * zr[i];
            dot /= static_cast<T>(D);
            for (i64 i = 0; i < D; ++i) dx[r * D + i] = (gr[i] * gn->value[i] - zr[i] * dot) * (*inv)[r];
        }
        gn->add_grad(std::move(dg));
        xn->add_grad(std::move(dx));
    });
}

/// During training, zero each number with probability p and scale the rest by 1/(1-p), so the
/// expected value does not change.
template <class T> Tensor<T> dropout(const Tensor<T>& x, double p, bool training, TorchRng& rng) {
    if (!training || p <= 0) return x;
    Array<T> keep(x.shape());
    const T k = static_cast<T>(1 / (1 - p));
    for (T& v : keep) v = rng.bernoulli(1 - p) ? k : T{0};
    return x * keep;
}

/// What attention() may look at.
struct AttentionOptions {
    bool causal = false;              ///< query t sees keys 0..t only
    const Mask* mask = nullptr;       ///< (batch, queries, keys) or broadcastable: 1 = may look
    double dropout = 0;               ///< on the attention weights
    TorchRng* rng = nullptr;
};

/// Scaled dot-product attention: softmax(Q K^T / sqrt(d) + mask) V.
/// Q: (..., n, d), K: (..., m, d), V: (..., m, e); the leading axes (batch, heads) are independent.
template <class T>
Tensor<T> attention(const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v, const AttentionOptions& opt = {}, Array<T>* weights = nullptr) {
    const i64 n = q.dim(-2), m = k.dim(-2), d = q.dim(-1), e = v.dim(-1), B = q.size() / (n * d);
    if (k.dim(-1) != d || v.dim(-2) != m || k.size() != B * m * d || v.size() != B * m * e) shape_error("attention", q.shape(), k.shape());
    const T scale = static_cast<T>(1 / std::sqrt(static_cast<double>(d)));
    Shape as(q.shape().begin(), q.shape().end() - 1);
    as.push_back(m);
    auto A = std::make_shared<Array<T>>(as);
    Shape os = q.shape();
    os.back() = e;
    Array<T> y(os);
    std::shared_ptr<Array<T>> drop;
    if (opt.dropout > 0 && opt.rng) {
        drop = std::make_shared<Array<T>>(as);
        const T up = static_cast<T>(1 / (1 - opt.dropout));
        for (T& x : *drop) x = opt.rng->bernoulli(1 - opt.dropout) ? up : T{0};
    }
    Mask allowed;
    if (opt.mask) allowed = broadcast_to(*opt.mask, as);
    const i64 grain = std::max<i64>(1, 60000 / std::max<i64>(1, n * m * (d + e)));
    parallel_for(B, grain, [&](i64 lo, i64 hi) {
        std::vector<T> kt(static_cast<std::size_t>(d * m));
        for (i64 b = lo; b < hi; ++b) {
            const T* K = k.value().data() + b * m * d;
            for (i64 i = 0; i < m; ++i) for (i64 j = 0; j < d; ++j) kt[j * m + i] = K[i * d + j] * scale;
            T* S = A->data() + b * n * m;
            gemm(n, m, d, q.value().data() + b * n * d, kt.data(), S);
            for (i64 i = 0; i < n; ++i) {
                T* s = S + i * m;
                const i64 seen = opt.causal ? std::min(m, i + 1) : m;
                T top = -std::numeric_limits<T>::infinity();
                for (i64 j = 0; j < seen; ++j) {
                    if (opt.mask && !allowed[(b * n + i) * m + j]) s[j] = -std::numeric_limits<T>::infinity();
                    top = s[j] > top ? s[j] : top;
                }
                T z = 0;
                for (i64 j = 0; j < seen; ++j) s[j] = opt.mask && !allowed[(b * n + i) * m + j] ? T{0} : fast::exp(s[j] - top);
                for (i64 j = 0; j < seen; ++j) z += s[j];
                for (i64 j = 0; j < seen; ++j) s[j] /= z;
                for (i64 j = seen; j < m; ++j) s[j] = 0;
            }
            if (drop) {
                std::vector<T> dropped(S, S + n * m);
                for (i64 i = 0; i < n * m; ++i) dropped[i] *= (*drop)[b * n * m + i];
                gemm(n, e, m, dropped.data(), v.value().data() + b * m * e, y.data() + b * n * e);
            } else {
                gemm(n, e, m, S, v.value().data() + b * m * e, y.data() + b * n * e);
            }
        }
    });
    if (weights) *weights = *A;
    const auto qn = q.node(), kn = k.node(), vn = v.node();
    return Tensor<T>(std::move(y), "attention", {q, k, v}, [=](const Array<T>& g) {
        Array<T> dq(qn->value.shape()), dk(kn->value.shape()), dv(vn->value.shape());
        parallel_for(B, grain, [&](i64 lo, i64 hi) {
            std::vector<T> vt(static_cast<std::size_t>(e * m)), dA(static_cast<std::size_t>(n * m)), at(static_cast<std::size_t>(n * m)), dSt(static_cast<std::size_t>(n * m));
            for (i64 b = lo; b < hi; ++b) {
                const T *V = vn->value.data() + b * m * e, *W = A->data() + b * n * m, *G = g.data() + b * n * e;
                for (i64 i = 0; i < m; ++i) for (i64 j = 0; j < e; ++j) vt[j * m + i] = V[i * e + j];
                std::fill(dA.begin(), dA.end(), T{0});
                gemm(n, m, e, G, vt.data(), dA.data());  // dL/dA = G V^T
                for (i64 i = 0; i < n; ++i) for (i64 j = 0; j < m; ++j) at[j * n + i] = W[i * m + j] * (drop ? (*drop)[(b * n + i) * m + j] : T{1});
                gemm(m, e, n, at.data(), G, dv.data() + b * m * e);  // dL/dV = A^T G
                if (drop) for (i64 i = 0; i < n * m; ++i) dA[i] *= (*drop)[b * n * m + i];
                for (i64 i = 0; i < n; ++i) {  // back through the softmax, row by row
                    T dot = 0;
                    for (i64 j = 0; j < m; ++j) dot += dA[i * m + j] * W[i * m + j];
                    for (i64 j = 0; j < m; ++j) dA[i * m + j] = W[i * m + j] * (dA[i * m + j] - dot) * scale;
                }
                gemm(n, d, m, dA.data(), kn->value.data() + b * m * d, dq.data() + b * n * d);
                for (i64 i = 0; i < n; ++i) for (i64 j = 0; j < m; ++j) dSt[j * n + i] = dA[i * m + j];
                gemm(m, d, n, dSt.data(), qn->value.data() + b * n * d, dk.data() + b * m * d);
            }
        });
        qn->add_grad(std::move(dq)), kn->add_grad(std::move(dk)), vn->add_grad(std::move(dv));
    });
}

/// 2-D convolution. x: (N, C, H, W); w: (out, C, kh, kw); b: (out). Each output pixel is the dot
/// product of a filter with the patch under it.
template <class T> Tensor<T> conv2d(const Tensor<T>& x, const Tensor<T>& w, const Tensor<T>& b, i64 stride = 1, i64 padding = 0) {
    const i64 N = x.dim(0), C = x.dim(1), H = x.dim(2), W = x.dim(3), F = w.dim(0), kh = w.dim(2), kw = w.dim(3);
    if (w.dim(1) != C || kh > H + 2 * padding || kw > W + 2 * padding) shape_error("conv2d", x.shape(), w.shape());
    if (b.defined() && b.size() != F) shape_error("conv2d bias", w.shape(), b.shape());
    const i64 oh = (H + 2 * padding - kh) / stride + 1, ow = (W + 2 * padding - kw) / stride + 1, P = C * kh * kw, L = oh * ow;
    auto cols = std::make_shared<Array<T>>(Shape{N, P, L});  // im2col: every patch as a column
    Array<T> y({N, F, oh, ow});
    parallel_for(N, 4, [&](i64 lo, i64 hi) {
        for (i64 n = lo; n < hi; ++n) {
            T* c = cols->data() + n * P * L;
            for (i64 ch = 0, row = 0; ch < C; ++ch)
                for (i64 i = 0; i < kh; ++i)
                    for (i64 j = 0; j < kw; ++j, ++row)
                        for (i64 r = 0; r < oh; ++r)
                            for (i64 q = 0; q < ow; ++q) {
                                const i64 yy = r * stride + i - padding, xx = q * stride + j - padding;
                                c[row * L + r * ow + q] = yy >= 0 && yy < H && xx >= 0 && xx < W ? x.value()[((n * C + ch) * H + yy) * W + xx] : T{0};
                            }
            T* o = y.data() + n * F * L;
            if (b.defined()) for (i64 fi = 0; fi < F; ++fi) std::fill_n(o + fi * L, L, b.value()[fi]);
            gemm(F, L, P, w.value().data(), c, o);
        }
    });
    std::vector<Tensor<T>> inputs = {x, w};
    if (b.defined()) inputs.push_back(b);
    const auto xn = x.node(), wn = w.node(), bn = b.defined() ? b.node() : nullptr;
    return Tensor<T>(std::move(y), "conv2d", inputs, [=](const Array<T>& g) {
        Array<T> dw(wn->value.shape()), dx(xn->value.shape());
        const Array<T> wt = wn->value.reshape({F, P}).t();
        for (i64 n = 0; n < N; ++n) {
            const Array<T> ct = cols->row(n).t();  // (L, P)
            gemm(F, P, L, g.data() + n * F * L, ct.data(), dw.data());
        }
        if (bn) {
            Array<T> db({F});
            for (i64 n = 0; n < N; ++n) for (i64 fi = 0; fi < F; ++fi) db[fi] += pairwise_sum(g.data() + (n * F + fi) * L, L);
            bn->add_grad(std::move(db));
        }
        wn->add_grad(std::move(dw));
        if (!xn->needs_grad) return;
        parallel_for(N, 4, [&](i64 lo, i64 hi) {
            std::vector<T> dc(static_cast<std::size_t>(P * L));
            for (i64 n = lo; n < hi; ++n) {
                std::fill(dc.begin(), dc.end(), T{0});
                gemm(P, L, F, wt.data(), g.data() + n * F * L, dc.data());
                for (i64 ch = 0, row = 0; ch < C; ++ch)
                    for (i64 i = 0; i < kh; ++i)
                        for (i64 j = 0; j < kw; ++j, ++row)
                            for (i64 r = 0; r < oh; ++r)
                                for (i64 q = 0; q < ow; ++q) {
                                    const i64 yy = r * stride + i - padding, xx = q * stride + j - padding;
                                    if (yy >= 0 && yy < H && xx >= 0 && xx < W) dx[((n * C + ch) * H + yy) * W + xx] += dc[row * L + r * ow + q];
                                }
            }
        });
        xn->add_grad(std::move(dx));
    });
}

/// The largest value of each size x size window. The gradient goes to the winning pixel.
template <class T> Tensor<T> max_pool2d(const Tensor<T>& x, i64 size, i64 stride = 0) {
    if (stride == 0) stride = size;
    const i64 N = x.dim(0), C = x.dim(1), H = x.dim(2), W = x.dim(3), oh = (H - size) / stride + 1, ow = (W - size) / stride + 1;
    if (size > H || size > W) shape_error("max_pool2d", x.shape(), {size, size});
    Array<T> y({N, C, oh, ow});
    auto from = std::make_shared<std::vector<i64>>(static_cast<std::size_t>(y.size()));
    for (i64 p = 0; p < N * C; ++p)
        for (i64 r = 0; r < oh; ++r)
            for (i64 q = 0; q < ow; ++q) {
                i64 best = -1;
                for (i64 i = 0; i < size; ++i)
                    for (i64 j = 0; j < size; ++j) {
                        const i64 at = (p * H + r * stride + i) * W + q * stride + j;
                        if (best < 0 || x.value()[at] > x.value()[best]) best = at;
                    }
                const i64 o = (p * oh + r) * ow + q;
                (*from)[o] = best, y[o] = x.value()[best];
            }
    const auto xn = x.node();
    return Tensor<T>(std::move(y), "max_pool", {x}, [xn, from](const Array<T>& g) {
        Array<T> dx(xn->value.shape());
        for (i64 i = 0; i < g.size(); ++i) dx[(*from)[i]] += g[i];
        xn->add_grad(std::move(dx));
    });
}

/// Run part of a network without storing its intermediate values, and recompute them when the
/// backward pass needs them: less memory for more time (activation checkpointing).
/// The second run draws the same numbers from torch_rng(), so dropout drops the same units again.
/// `part` may use parameters and other tensors from outside: the first run writes down which ones,
/// so the graph knows them as inputs and waits for their gradients.
template <class T> Tensor<T> checkpoint(std::function<Tensor<T>(const Tensor<T>&)> part, const Tensor<T>& x) {
    const TorchRng rng = torch_rng();
    std::vector<Tensor<T>> inputs = {x};
    Array<T> y;
    {
        const NoGrad off;
        const detail::Scoped list(detail::outside_values<T>(), &inputs);
        y = part(x).value();
    }
    const auto xn = x.node();
    return Tensor<T>(std::move(y), "checkpoint", inputs, [xn, part, rng](const Array<T>& g) {
        const Tensor<T> again(xn->value, true);
        {
            const detail::Scoped recording(grad_enabled(), true);
            const detail::Scoped generator(torch_rng(), rng);
            part(again).backward(g, again.node()->id);  // stops at the values from outside
        }
        if (again.has_grad()) xn->add_grad(again.grad());
    });
}

/// Rescale all gradients so that their joint length is at most `limit`; returns the length before.
template <class T> double clip_grad_norm(const std::vector<Tensor<T>>& params, double limit) {
    double s = 0;
    for (const auto& p : params)
        if (p.has_grad()) {
            const double n = norm(p.grad());
            s += n * n;
        }
    const double total = std::sqrt(s), k = limit / (total + 1e-6);
    if (k < 1)
        for (const auto& p : params)
            if (p.has_grad()) p.node()->grad *= static_cast<T>(k);
    return total;
}

}  // namespace lab
