#pragma once
/// @file
/// Layers built on autograd/tensor.hpp. A Module owns named parameters and child modules, so an
/// optimizer or a checkpoint can find every trainable number of a model by walking the tree.
///
/// Weights are stored as (inputs, outputs), so a layer is `x W + b` everywhere in this repo.
/// The default initial values are drawn in the same way (and, for the same seed, are the same
/// numbers) as those of the PyTorch layer with the same name.

#include <deque>
#include <memory>
#include <unordered_set>

#include "autograd/tensor.hpp"
#include "common/archive.hpp"

namespace lab {

template <class T> class Module {
  public:
    Module() = default;
    virtual ~Module() = default;
    Module(const Module&) = delete;  // children are found by address, so a module stays where it is
    Module& operator=(const Module&) = delete;

    /// (name, tensor) of every parameter: this module's own first, then its children in order.
    std::vector<std::pair<std::string, Tensor<T>>> named_parameters(const std::string& prefix = "") const {
        std::vector<std::pair<std::string, Tensor<T>>> out;
        for (const auto& [name, p] : params_) out.push_back({prefix + name, p});
        for (const auto& [name, m] : children_)
            for (auto& np : m->named_parameters(prefix + name + ".")) out.push_back(std::move(np));
        return out;
    }
    std::vector<Tensor<T>> parameters() const {
        std::vector<Tensor<T>> out;
        std::unordered_set<const void*> seen;  // a tied weight is one parameter
        for (const auto& [name, p] : named_parameters())
            if (seen.insert(p.node().get()).second) out.push_back(p);
        return out;
    }
    std::vector<Tensor<T>> trainable() const {
        std::vector<Tensor<T>> out;
        for (const auto& p : parameters()) if (p.needs_grad()) out.push_back(p);
        return out;
    }
    i64 n_params() const {
        i64 n = 0;
        for (const auto& p : parameters()) n += p.size();
        return n;
    }
    void zero_grad() { for (auto& p : parameters()) p.node()->grad = Array<T>(); }
    /// Dropout is active in training mode only.
    void train(bool on = true) {
        training = on;
        for (auto& [name, m] : children_) m->train(on);
    }
    void eval() { train(false); }
    void save(Archive& a, const std::string& prefix = "") const {
        for (const auto& [name, p] : named_parameters(prefix)) a.put(name, p.value());
    }
    void load(const Archive& a, const std::string& prefix = "") {
        for (auto& [name, p] : named_parameters(prefix)) {
            Array<T> v = a.get<T>(name);
            if (v.shape() != p.shape()) shape_error("load " + name, p.shape(), v.shape());
            p.node()->value = std::move(v);
        }
    }
    /// Copy every parameter value from a module with the same structure.
    void copy_from(const Module& o) {
        const auto a = named_parameters(), b = o.named_parameters();
        for (std::size_t i = 0; i < a.size(); ++i) a[i].second.node()->value = b.at(i).second.value();
    }

    bool training = true;

  protected:
    Tensor<T> add_param(const std::string& name, Array<T> v) {
        params_.push_back({name, parameter(std::move(v))});
        return params_.back().second;
    }
    void share_param(const std::string& name, const Tensor<T>& p) { params_.push_back({name, p}); }
    void add_child(const std::string& name, Module* m) { children_.push_back({name, m}); }

  private:
    std::vector<std::pair<std::string, Tensor<T>>> params_;
    std::vector<std::pair<std::string, Module*>> children_;
};

// ---------------------------------------------------------------- initial values

template <class T> Array<T> init_uniform(Shape s, double bound, TorchRng& g = torch_rng()) {
    Array<T> a(std::move(s));
    g.fill_uniform(std::span<T>(a.vec()), static_cast<T>(-bound), static_cast<T>(bound));
    return a;
}
template <class T> Array<T> init_normal(Shape s, double sd = 1, TorchRng& g = torch_rng()) {
    Array<T> a(std::move(s));
    g.fill_normal(std::span<T>(a.vec()), T{0}, static_cast<T>(sd));
    return a;
}

/// y = x W + b with W (in, out). Initial weights: uniform on +-1/sqrt(in).
template <class T> class Linear : public Module<T> {
  public:
    Linear(i64 in, i64 out, bool bias = true) {
        const double bound = 1 / std::sqrt(static_cast<double>(in));
        W = this->add_param("W", init_uniform<T>({out, in}, bound).t());
        if (bias) b = this->add_param("b", init_uniform<T>({out}, bound));
    }
    Tensor<T> operator()(const Tensor<T>& x) const { return linear(x, W, b); }
    Tensor<T> W, b;
};

/// A learned vector per token.
template <class T> class Embedding : public Module<T> {
  public:
    Embedding(i64 vocab, i64 dim, i64 padding = -1) : padding_(padding) {
        Array<T> w = init_normal<T>({vocab, dim});
        if (padding >= 0) for (i64 d = 0; d < dim; ++d) w(padding, d) = 0;
        W = this->add_param("W", std::move(w));
    }
    Tensor<T> operator()(const ArrI& idx) const { return embedding(W, idx); }
    /// Call after backward(): the padding row is never trained.
    void clear_padding_grad() const {
        if (padding_ >= 0 && W.has_grad()) for (i64 d = 0; d < W.dim(1); ++d) W.node()->grad(padding_, d) = 0;
    }
    Tensor<T> W;

  private:
    i64 padding_;
};

/// Sum or mean of the vectors of a bag of tokens; bag i is idx[offsets[i] .. offsets[i+1]).
template <class T> class EmbeddingBag : public Module<T> {
  public:
    EmbeddingBag(i64 vocab, i64 dim, bool mean) : mean_(mean) { W = this->add_param("W", init_normal<T>({vocab, dim})); }
    Tensor<T> operator()(const std::vector<i64>& idx, const std::vector<i64>& offsets, const std::vector<T>* weights = nullptr) const {
        const i64 D = W.dim(1), B = static_cast<i64>(offsets.size());
        auto scale = std::make_shared<std::vector<T>>(idx.size(), T{1});
        Array<T> y({B, D});
        for (i64 b = 0; b < B; ++b) {
            const i64 lo = offsets[b], hi = b + 1 < B ? offsets[b + 1] : static_cast<i64>(idx.size());
            for (i64 k = lo; k < hi; ++k) {
                if (idx[k] < 0 || idx[k] >= W.dim(0)) throw std::out_of_range("embedding_bag: index " + std::to_string(idx[k]) + " with " + std::to_string(W.dim(0)) + " rows");
                T s = weights ? (*weights)[k] : T{1};
                if (mean_) s /= static_cast<T>(hi - lo);
                (*scale)[k] = s;
                for (i64 d = 0; d < D; ++d) y(b, d) += s * W.value()(idx[k], d);
            }
        }
        const auto w = W.node();
        return Tensor<T>(std::move(y), "embedding_bag", {W}, [=](const Array<T>& g) {
            Array<T> full(w->value.shape());
            for (i64 b = 0; b < B; ++b) {
                const i64 lo = offsets[b], hi = b + 1 < B ? offsets[b + 1] : static_cast<i64>(idx.size());
                for (i64 k = lo; k < hi; ++k)
                    for (i64 d = 0; d < D; ++d) full(idx[k], d) += (*scale)[k] * g(b, d);
            }
            w->add_grad(std::move(full));
        });
    }
    Tensor<T> W;

  private:
    bool mean_;
};

template <class T> class LayerNorm : public Module<T> {
  public:
    explicit LayerNorm(i64 dim, double eps = 1e-5) : eps_(eps) {
        gamma = this->add_param("gamma", Array<T>({dim}, T{1}));
        beta = this->add_param("beta", Array<T>({dim}));
    }
    Tensor<T> operator()(const Tensor<T>& x) const { return layer_norm(x, gamma, beta, eps_); }
    Tensor<T> gamma, beta;

  private:
    double eps_;
};

template <class T> class RMSNorm : public Module<T> {
  public:
    explicit RMSNorm(i64 dim, double eps = 1e-5) : eps_(eps) { gamma = this->add_param("gamma", Array<T>({dim}, T{1})); }
    Tensor<T> operator()(const Tensor<T>& x) const { return rms_norm(x, gamma, eps_); }
    Tensor<T> gamma;

  private:
    double eps_;
};

template <class T> class Dropout : public Module<T> {
  public:
    explicit Dropout(double p) : p_(p) {}
    Tensor<T> operator()(const Tensor<T>& x) const { return dropout(x, p_, this->training, torch_rng()); }

  private:
    double p_;
};

template <class T> class Conv2d : public Module<T> {
  public:
    Conv2d(i64 in, i64 out, i64 size, i64 stride = 1, i64 padding = 0) : stride_(stride), padding_(padding) {
        const double bound = 1 / std::sqrt(static_cast<double>(in * size * size));
        W = this->add_param("W", init_uniform<T>({out, in, size, size}, bound));
        b = this->add_param("b", init_uniform<T>({out}, bound));
    }
    Tensor<T> operator()(const Tensor<T>& x) const { return conv2d(x, W, b, stride_, padding_); }
    Tensor<T> W, b;

  private:
    i64 stride_, padding_;
};

// ---------------------------------------------------------------- recurrent layers
//
// One layer, inputs (B, T, in), all time steps at once. Gates are computed together: the input and
// hidden matrices hold G blocks of H columns (G = 1 for RNN, 3 for GRU, 4 for LSTM).

template <class T> class Recurrent : public Module<T> {
  public:
    struct Output {
        Tensor<T> all;   ///< hidden state after every step, (B, T, H)
        Tensor<T> h, c;  ///< hidden (and, for the LSTM, cell) state after the last step, (B, H)
    };
    i64 hidden() const { return H_; }
    Tensor<T> Wx, Wh, bx, bh;

    /// Run over x (B, T, in). `lengths` (optional) marks how many steps of each row are real:
    /// after them the state stays as it is. `backwards` reads each row from its end to its start.
    Output operator()(const Tensor<T>& x, Tensor<T> h = {}, Tensor<T> c = {}, const std::vector<i64>* lengths = nullptr, bool backwards = false) const {
        const i64 B = x.dim(0), steps = x.dim(1), in = x.dim(2);
        if (!h.defined()) h = Tensor<T>(Array<T>({B, H_}));
        if (!c.defined() && G_ == 4) c = Tensor<T>(Array<T>({B, H_}));
        const Tensor<T> xw = linear(x, Wx, bx);  // the input part of every gate, for all steps at once
        (void)in;
        std::vector<Tensor<T>> hs(static_cast<std::size_t>(steps));
        for (i64 k = 0; k < steps; ++k) {
            const i64 t = backwards ? steps - 1 - k : k;
            auto [h2, c2] = step(xw.slice(t, t + 1, 1).reshape({B, G_ * H_}), h, c);
            if (lengths) {
                Array<T> on({B, 1});
                for (i64 b = 0; b < B; ++b) on[b] = t < (*lengths)[b];
                const Array<T> off = T{1} - on;
                hs[t] = h2 * on;  // padded steps output zeros
                h = h2 * on + h * off;
                if (G_ == 4) c = c2 * on + c * off;
            } else {
                h = hs[t] = h2;
                c = c2;
            }
        }
        return {stack(hs, 1), h, c};
    }
    /// One step from a single input (B, in): what sampling uses.
    std::pair<Tensor<T>, Tensor<T>> cell(const Tensor<T>& x, const Tensor<T>& h, const Tensor<T>& c = {}) const { return step(linear(x, Wx, bx), h, c); }

  protected:
    Recurrent(i64 in, i64 hidden, i64 gates) : H_(hidden), G_(gates) {
        const double bound = 1 / std::sqrt(static_cast<double>(hidden));
        Wx = this->add_param("Wx", init_uniform<T>({gates * hidden, in}, bound).t());
        Wh = this->add_param("Wh", init_uniform<T>({gates * hidden, hidden}, bound).t());
        bx = this->add_param("bx", init_uniform<T>({gates * hidden}, bound));
        bh = this->add_param("bh", init_uniform<T>({gates * hidden}, bound));
    }
    /// The recurrence: input part (B, G*H) and state in, new state out.
    virtual std::pair<Tensor<T>, Tensor<T>> step(const Tensor<T>& xw, const Tensor<T>& h, const Tensor<T>& c) const = 0;
    Tensor<T> gate(const Tensor<T>& all, i64 k) const { return all.slice(k * H_, (k + 1) * H_, 1); }
    i64 H_, G_;
};

/// h' = tanh(x Wx + bx + h Wh + bh)
template <class T> class RNN : public Recurrent<T> {
  public:
    RNN(i64 in, i64 hidden) : Recurrent<T>(in, hidden, 1) {}

  protected:
    std::pair<Tensor<T>, Tensor<T>> step(const Tensor<T>& xw, const Tensor<T>& h, const Tensor<T>&) const override {
        return {tanh(xw + linear(h, this->Wh, this->bh)), Tensor<T>()};
    }
};

/// Gates in the order input, forget, candidate, output.
template <class T> class LSTM : public Recurrent<T> {
  public:
    LSTM(i64 in, i64 hidden) : Recurrent<T>(in, hidden, 4) {}

  protected:
    std::pair<Tensor<T>, Tensor<T>> step(const Tensor<T>& xw, const Tensor<T>& h, const Tensor<T>& c) const override {
        const Tensor<T> a = xw + linear(h, this->Wh, this->bh);
        const Tensor<T> i = sigmoid(this->gate(a, 0)), f = sigmoid(this->gate(a, 1)), g = tanh(this->gate(a, 2)), o = sigmoid(this->gate(a, 3));
        const Tensor<T> c2 = f * c + i * g;
        return {o * tanh(c2), c2};
    }
};

/// Gates in the order reset, update, candidate. The reset gate is applied after the hidden matrix.
template <class T> class GRU : public Recurrent<T> {
  public:
    GRU(i64 in, i64 hidden) : Recurrent<T>(in, hidden, 3) {}

  protected:
    std::pair<Tensor<T>, Tensor<T>> step(const Tensor<T>& xw, const Tensor<T>& h, const Tensor<T>&) const override {
        const Tensor<T> hw = linear(h, this->Wh, this->bh);
        const Tensor<T> r = sigmoid(this->gate(xw, 0) + this->gate(hw, 0)), z = sigmoid(this->gate(xw, 1) + this->gate(hw, 1));
        const Tensor<T> n = tanh(this->gate(xw, 2) + r * this->gate(hw, 2));
        return {(T{1} - z) * n + z * h, Tensor<T>()};
    }
};

}  // namespace lab
