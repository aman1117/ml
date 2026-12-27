#pragma once
/// @file
/// A GRU over whole sequences as ONE operation of the autograd graph, with its backward pass
/// (backpropagation through time) written by hand. For each character x of a sequence, in reading
/// order, with the state h before it:
///
///     r  = sigmoid(x W_xr + b_xr + h W_hr + b_hr)       reset gate:  how much of h the candidate may use
///     z  = sigmoid(x W_xz + b_xz + h W_hz + b_hz)       update gate: how much of h survives
///     n  = tanh(x W_xn + b_xn + r ⊙ (h W_hn + b_hn))    candidate
///     h' = z ⊙ h + (1 - z) ⊙ n                          new state
///
/// lab::GRU (autograd/nn.hpp) computes the same numbers (gru_check.cpp proves it), but it builds
/// about 20 small graph nodes per character. This one is faster, because
///   - only real characters are computed, <pad> costs nothing ("packed" sequences),
///   - the batch is cut into shards of 16 rows, which run on different threads,
///   - backward() first collects the gradients of all steps, then needs one matrix product per
///     weight matrix instead of one per character.

#include <algorithm>
#include <memory>
#include <numeric>
#include <vector>

#include "autograd/nn.hpp"
#include "common/parallel.hpp"

namespace attention_autograd {

using namespace lab;

template <class T> class PackedGRU : public Module<T> {
  public:
    /// Names, order and initial values of the parameters are those of lab::GRU.
    PackedGRU(i64 in, i64 hidden) {
        const double bound = 1 / std::sqrt(static_cast<double>(hidden));
        Wx = this->add_param("Wx", init_uniform<T>({3 * hidden, in}, bound).t());
        Wh = this->add_param("Wh", init_uniform<T>({3 * hidden, hidden}, bound).t());
        bx = this->add_param("bx", init_uniform<T>({3 * hidden}, bound));
        bh = this->add_param("bh", init_uniform<T>({3 * hidden}, bound));
    }

    struct Output {
        Tensor<T> all;   ///< (B, S, H) the state after every character; 0 at <pad>
        Tensor<T> last;  ///< (B, H) the state after each row's last character
    };
    /// x: (B, S, E). h0: (B, H), the state at the start (default 0). lengths: how many characters of
    /// each row are real (default: all). backwards: read each row from its last real character to its
    /// first.
    Output operator()(const Tensor<T>& x, const Tensor<T>& h0 = {}, const std::vector<i64>& lengths = {}, bool backwards = false) const {
        const i64 B = x.dim(0), S = x.dim(1), H = Wh.dim(0);
        const std::vector<i64> len = lengths.empty() ? std::vector<i64>(static_cast<std::size_t>(B), S) : lengths;
        if (*std::min_element(len.begin(), len.end()) < 1) throw std::invalid_argument("PackedGRU: every row needs at least one character");
        std::vector<i64> rows(static_cast<std::size_t>(B));  // longest first
        std::iota(rows.begin(), rows.end(), 0);
        std::stable_sort(rows.begin(), rows.end(), [&](i64 a, i64 b) { return len[a] > len[b]; });
        const auto shards = std::make_shared<std::vector<Shard>>();
        for (i64 b = 0; b < B; b += 16) shards->push_back(Shard({rows.begin() + b, rows.begin() + std::min(B, b + 16)}, len, S, backwards));
        const i64 n_shards = static_cast<i64>(shards->size());

        Array<T> y({B, S, H});
        parallel_for(n_shards, 1, [&](i64 lo, i64 hi) {
            for (i64 i = lo; i < hi; ++i) (*shards)[i].forward(*this, x.value(), h0.defined() ? &h0.value() : nullptr, y);
        });
        std::vector<Tensor<T>> inputs = {x, Wx, Wh, bx, bh};
        if (h0.defined()) inputs.push_back(h0);
        const Tensor<T> all(std::move(y), "gru", inputs, [x, h0, shards, n_shards, Wx = Wx, Wh = Wh, bx = bx, bh = bh](const Array<T>& g) {
            std::vector<Grads> d(shards->size());
            Array<T> dx(x.shape()), dh0({x.dim(0), Wh.dim(0)});
            const Array<T> Wxt = Wx.value().t(), Wht = Wh.value().t();
            parallel_for(n_shards, 1, [&](i64 lo, i64 hi) {
                for (i64 i = lo; i < hi; ++i) d[i] = (*shards)[i].backward(g, Wxt, Wht, dx, dh0);
            });
            for (Grads& s : d) {  // all shards use the same weights: the gradients add up
                Wx.node()->add_grad(std::move(s.Wx)), Wh.node()->add_grad(std::move(s.Wh));
                bx.node()->add_grad(std::move(s.bx)), bh.node()->add_grad(std::move(s.bh));
            }
            x.node()->add_grad(std::move(dx));
            if (h0.defined()) h0.node()->add_grad(std::move(dh0));
        });
        std::vector<i64> ends;
        for (i64 b = 0; b < B; ++b) ends.push_back(b * S + (backwards ? 0 : len[b] - 1));
        return {all, all.reshape({B * S, H}).take(ends)};
    }

    Tensor<T> Wx, Wh, bx, bh;  ///< (E, 3H), (H, 3H), (3H), (3H): the columns for r, z and n side by side

  private:
    struct Grads {
        Array<T> Wx, Wh, bx, bh;
    };

    /// Up to 16 rows of the batch, longest first. Step k reads the k-th character of every row that
    /// has one, which are always the first rows. Values are stored packed: all rows of step 0, then
    /// those of step 1, and so on: N characters in total.
    class Shard {
      public:
        Shard(std::vector<i64> rows, const std::vector<i64>& len, i64 S, bool backwards) : rows_(std::move(rows)) {
            for (i64 k = 0; k < len[rows_[0]]; ++k) {
                start_.push_back(static_cast<i64>(place_.size()));
                for (const i64 b : rows_)
                    if (k < len[b]) place_.push_back(b * S + (backwards ? len[b] - 1 - k : k));
            }
            start_.push_back(static_cast<i64>(place_.size()));
        }

        /// Fills this shard's places in y (B, S, H).
        void forward(const PackedGRU& gru, const Array<T>& x, const Array<T>* h0, Array<T>& y) {
            const i64 E = gru.Wx.dim(0), H = gru.Wh.dim(0), N = static_cast<i64>(place_.size()), M = static_cast<i64>(rows_.size());
            x_ = Array<T>({N, E}), gates_ = Array<T>({N, 3 * H}), before_ = Array<T>({N, H}), recall_ = Array<T>({N, H});
            for (i64 p = 0; p < N; ++p) {
                std::copy_n(x.data() + place_[p] * E, E, x_.data() + p * E);
                std::copy_n(gru.bx.value().data(), 3 * H, gates_.data() + p * 3 * H);
            }
            gemm(N, 3 * H, E, x_.data(), gru.Wx.value().data(), gates_.data());  // the part from x, for all steps at once
            Array<T> h({M, H}), from_h({M, 3 * H});
            if (h0) for (i64 i = 0; i < M; ++i) std::copy_n(h0->data() + rows_[i] * H, H, h.data() + i * H);
            for (std::size_t k = 0; k + 1 < start_.size(); ++k) {
                const i64 m = start_[k + 1] - start_[k];
                for (i64 i = 0; i < m; ++i) std::copy_n(gru.bh.value().data(), 3 * H, from_h.data() + i * 3 * H);
                gemm(m, 3 * H, H, h.data(), gru.Wh.value().data(), from_h.data());  // the part from h
                for (i64 i = 0; i < m; ++i) {
                    const i64 p = start_[k] + i;
                    const T* c = from_h.data() + i * 3 * H;
                    T *r = gates_.data() + p * 3 * H, *z = r + H, *n = z + H, *s = h.data() + i * H;
                    std::copy_n(s, H, before_.data() + p * H);
                    std::copy_n(c + 2 * H, H, recall_.data() + p * H);
                    for (i64 j = 0; j < 2 * H; ++j) r[j] = T{1} / (T{1} + fast::exp(-(r[j] + c[j])));  // r and z
                    for (i64 j = 0; j < H; ++j) n[j] = fast::tanh(n[j] + r[j] * c[2 * H + j]);
                    for (i64 j = 0; j < H; ++j) s[j] = (s[j] - n[j]) * z[j] + n[j];
                    std::copy_n(s, H, y.data() + place_[p] * H);
                }
            }
        }

        /// g = dL/dy. Fills this shard's places in dx and dh0; returns its part of the weight gradients.
        Grads backward(const Array<T>& g, const Array<T>& Wxt, const Array<T>& Wht, Array<T>& dx, Array<T>& dh0) const {
            const i64 N = x_.dim(0), E = x_.dim(1), H = before_.dim(1), M = static_cast<i64>(rows_.size());
            Array<T> dh({M, H});                              // dL/d(state): from the later steps, then also from this one
            Array<T> from_x({N, 3 * H}), from_h({N, 3 * H});  // dL/d(the two parts of the gates)
            for (std::size_t k = start_.size() - 1; k-- > 0;) {
                const i64 m = start_[k + 1] - start_[k];
                for (i64 i = 0; i < m; ++i) {
                    const i64 p = start_[k] + i;
                    const T *r = gates_.data() + p * 3 * H, *z = r + H, *n = z + H, *s = before_.data() + p * H, *c = recall_.data() + p * H;
                    const T* out = g.data() + place_[p] * H;
                    T *d = dh.data() + i * H, *dr = from_x.data() + p * 3 * H, *dz = dr + H, *dn = dz + H, *b = from_h.data() + p * 3 * H;
                    for (i64 j = 0; j < H; ++j) d[j] += out[j];
                    for (i64 j = 0; j < H; ++j) dn[j] = d[j] * (T{1} - z[j]) * (T{1} - n[j] * n[j]);
                    for (i64 j = 0; j < H; ++j) dz[j] = d[j] * (s[j] - n[j]) * z[j] * (T{1} - z[j]);
                    for (i64 j = 0; j < H; ++j) dr[j] = dn[j] * c[j] * r[j] * (T{1} - r[j]);
                    std::copy_n(dr, 2 * H, b);
                    for (i64 j = 0; j < H; ++j) b[2 * H + j] = dn[j] * r[j];
                    for (i64 j = 0; j < H; ++j) d[j] *= z[j];  // to the state before: straight through ...
                }
                gemm(m, H, 3 * H, from_h.data() + start_[k] * 3 * H, Wht.data(), dh.data());  // ... and through the gates
            }
            for (i64 i = 0; i < M; ++i) std::copy_n(dh.data() + i * H, H, dh0.data() + rows_[i] * H);
            const Array<T> back = matmul(from_x, Wxt);
            for (i64 p = 0; p < N; ++p) std::copy_n(back.data() + p * E, E, dx.data() + place_[p] * E);
            return {matmul(x_.t(), from_x), matmul(before_.t(), from_h), sum(from_x, 0), sum(from_h, 0)};
        }

      private:
        std::vector<i64> rows_;    // rows of the batch
        std::vector<i64> start_;   // step k is stored at start_[k] .. start_[k + 1]
        std::vector<i64> place_;   // where a stored character comes from: b * S + position
        Array<T> x_, gates_;       // (N, E) the characters, (N, 3H) r, z and n
        Array<T> before_, recall_;  // (N, H) h before the step, and h W_hn + b_hn
    };
};

}  // namespace attention_autograd
