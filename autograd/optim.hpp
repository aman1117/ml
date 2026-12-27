#pragma once
/// @file
/// Optimizers: turn gradients into parameter updates. Each parameter belongs to a group with its
/// own weight decay; the learning rate can change every step (set_lr).

#include "autograd/tensor.hpp"

namespace lab {

template <class T> struct ParamGroup {
    std::vector<Tensor<T>> params;
    double weight_decay = 0;
};

template <class T> class Optimizer {
  public:
    Optimizer(std::vector<ParamGroup<T>> groups, double lr) : groups_(std::move(groups)), lr_(lr) {}
    virtual ~Optimizer() = default;
    void set_lr(double lr) { lr_ = lr; }
    double lr() const { return lr_; }
    void zero_grad() {
        for (auto& g : groups_) for (auto& p : g.params) p.node()->grad = Array<T>();
    }
    /// Update every parameter that has a gradient; the others stay as they are.
    void step() {
        std::size_t k = 0;
        for (auto& g : groups_)
            for (auto& p : g.params) {
                if (k >= state_.size()) state_.resize(k + 1);
                if (p.has_grad()) {
                    ++state_[k].t;
                    update(p.node()->value, p.node()->grad, state_[k], g.weight_decay);
                }
                ++k;
            }
        if (Profiler* p = Profiler::active()) p->skip();  // the update is not part of the next operation
    }
    const std::vector<ParamGroup<T>>& groups() const { return groups_; }

  protected:
    struct State {
        Array<T> m, v;  // running averages, created on first use
        i64 t = 0;      // updates of this parameter so far
    };
    virtual void update(Array<T>& w, const Array<T>& g, State& s, double wd) = 0;
    std::vector<ParamGroup<T>> groups_;
    std::vector<State> state_;
    double lr_;
};

/// w -= lr * g, optionally with momentum (v = mu v + g; w -= lr v) and L2 regularisation.
template <class T> class SGD : public Optimizer<T> {
  public:
    SGD(std::vector<Tensor<T>> params, double lr, double momentum = 0, double weight_decay = 0)
        : Optimizer<T>({{std::move(params), weight_decay}}, lr), mu_(momentum) {}

  protected:
    void update(Array<T>& w, const Array<T>& g, typename Optimizer<T>::State& s, double wd) override {
        const T lr = static_cast<T>(this->lr_), mu = static_cast<T>(mu_), l2 = static_cast<T>(wd);
        if (mu_ != 0) {
            const bool first = s.m.empty();
            if (first) s.m = Array<T>(w.shape());
            for (i64 i = 0; i < w.size(); ++i) {
                const T d = g[i] + l2 * w[i];
                s.m[i] = first ? d : mu * s.m[i] + d;
                w[i] -= lr * s.m[i];
            }
        } else {
            for (i64 i = 0; i < w.size(); ++i) w[i] -= lr * (g[i] + l2 * w[i]);
        }
    }

  private:
    double mu_;
};

/// Adam: a running mean of the gradient (m) divided by the root of a running mean of its square
/// (v), both corrected for starting at zero. With decoupled = true this is AdamW: weight decay
/// shrinks the weights directly instead of being mixed into the gradient.
template <class T> class Adam : public Optimizer<T> {
  public:
    Adam(std::vector<ParamGroup<T>> groups, double lr, double b1 = 0.9, double b2 = 0.999, double eps = 1e-8, bool decoupled = false)
        : Optimizer<T>(std::move(groups), lr), b1_(b1), b2_(b2), eps_(eps), decoupled_(decoupled) {}
    Adam(std::vector<Tensor<T>> params, double lr, double b1 = 0.9, double b2 = 0.999, double eps = 1e-8)
        : Adam(std::vector<ParamGroup<T>>{{std::move(params), 0}}, lr, b1, b2, eps) {}

  protected:
    void update(Array<T>& w, const Array<T>& g, typename Optimizer<T>::State& s, double wd) override {
        if (s.m.empty()) s.m = s.v = Array<T>(w.shape());
        const double c1 = 1 - std::pow(b1_, static_cast<double>(s.t)), c2 = 1 - std::pow(b2_, static_cast<double>(s.t));
        const T step = static_cast<T>(this->lr_ / c1), root = static_cast<T>(std::sqrt(c2)), eps = static_cast<T>(eps_);
        const T b1 = static_cast<T>(b1_), b2 = static_cast<T>(b2_), a1 = static_cast<T>(1 - b1_), a2 = static_cast<T>(1 - b2_);
        const T shrink = static_cast<T>(decoupled_ ? 1 - this->lr_ * wd : 1), l2 = static_cast<T>(decoupled_ ? 0 : wd);
        T *W = w.data(), *M = s.m.data(), *V = s.v.data();
        const T* G = g.data();
        for (i64 i = 0; i < w.size(); ++i) {
            W[i] *= shrink;
            const T d = G[i] + l2 * W[i];
            M[i] = b1 * M[i] + a1 * d;
            V[i] = b2 * V[i] + a2 * d * d;
            W[i] -= step * M[i] / (std::sqrt(V[i]) / root + eps);
        }
    }

  private:
    double b1_, b2_, eps_;
    bool decoupled_;
};

template <class T> class AdamW : public Adam<T> {
  public:
    AdamW(std::vector<ParamGroup<T>> groups, double lr, double b1 = 0.9, double b2 = 0.999, double eps = 1e-8)
        : Adam<T>(std::move(groups), lr, b1, b2, eps, true) {}
    AdamW(std::vector<Tensor<T>> params, double lr, double weight_decay = 0.01, double b1 = 0.9, double b2 = 0.999, double eps = 1e-8)
        : AdamW(std::vector<ParamGroup<T>>{{std::move(params), weight_decay}}, lr, b1, b2, eps) {}
};

}  // namespace lab
