#pragma once
/// @file
/// N-dimensional arrays: the numerical core of every from-scratch model in this repo.
///
///     Array<double> X({3, 2}, {1, 2, 3, 4, 5, 6});   // 3 rows, 2 columns
///     auto Z = matmul(X, W) + b;                      // b is broadcast over the rows
///     double loss = mean(square(Z));
///
/// The data is one contiguous block in row-major order: the last index moves fastest. Arrays are
/// values: copying copies the numbers, slices are copies. Shapes are checked, and a mismatch
/// throws with both shapes in the message.
///
/// **Broadcasting** (for + - * / and comparisons): shapes are aligned at the right; a missing or
/// size-1 dimension is repeated to match the other side.

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common/fmt.hpp"
#include "common/parallel.hpp"
#include "common/random.hpp"
#include "common/worse.hpp"

namespace lab {

using Shape = std::vector<i64>;

inline i64 count(const Shape& s) {
    i64 n = 1;
    for (const i64 d : s) n *= d;
    return n;
}
std::string shape_str(const Shape& s);  ///< "(3, 2)"
[[noreturn]] void shape_error(const std::string& what, const Shape& a, const Shape& b);
Shape broadcast_shape(const Shape& a, const Shape& b);
int norm_axis(int axis, int ndim);  ///< -1 means the last axis

template <class T> class Array {
  public:
    using value_type = T;

    Array() : shape_{0} {}
    explicit Array(Shape shape, T fill = T{}) : shape_(std::move(shape)), v_(static_cast<std::size_t>(count(shape_)), fill) {}
    Array(Shape shape, std::vector<T> values) : shape_(std::move(shape)), v_(std::move(values)) {
        if (count(shape_) != static_cast<i64>(v_.size()))
            throw std::invalid_argument("Array: " + std::to_string(v_.size()) + " values for shape " + shape_str(shape_));
    }
    /// 1-D from a list, 2-D from a list of rows.
    static Array of(std::initializer_list<T> v) { return Array({static_cast<i64>(v.size())}, std::vector<T>(v)); }
    static Array of(std::initializer_list<std::initializer_list<T>> rows) {
        std::vector<T> v;
        for (const auto& r : rows) v.insert(v.end(), r.begin(), r.end());
        const i64 n = static_cast<i64>(rows.size()), width = n ? static_cast<i64>(v.size()) / n : 0;  // before v is moved away
        return Array({n, width}, std::move(v));
    }
    template <class U> static Array from(const std::vector<U>& v) {
        return Array({static_cast<i64>(v.size())}, std::vector<T>(v.begin(), v.end()));
    }

    const Shape& shape() const { return shape_; }
    int ndim() const { return static_cast<int>(shape_.size()); }
    i64 dim(int axis) const { return shape_[static_cast<std::size_t>(norm_axis(axis, ndim()))]; }
    i64 size() const { return static_cast<i64>(v_.size()); }
    bool empty() const { return v_.empty(); }
    T* data() { return v_.data(); }
    const T* data() const { return v_.data(); }
    std::vector<T>& vec() & { return v_; }
    const std::vector<T>& vec() const& { return v_; }
    std::vector<T> vec() && { return std::move(v_); }  ///< by value, so `for (T x : f(a).vec())` is safe
    auto begin() { return v_.begin(); }
    auto end() { return v_.end(); }
    auto begin() const { return v_.begin(); }
    auto end() const { return v_.end(); }

    /// Element by position: a(i, j). Negative positions count from the end.
    template <class... I> T& operator()(I... i) { return v_[offset(i...)]; }
    template <class... I> const T& operator()(I... i) const { return v_[offset(i...)]; }
    /// Element by flat position.
    T& operator[](i64 i) { return v_[static_cast<std::size_t>(i)]; }
    const T& operator[](i64 i) const { return v_[static_cast<std::size_t>(i)]; }

    /// Same numbers, new shape. One dimension may be -1 (worked out from the rest).
    Array reshape(Shape s) const& { return Array(resolve(std::move(s)), v_); }
    Array reshape(Shape s) && {
        Shape r = resolve(std::move(s));
        return Array(std::move(r), std::move(v_));
    }
    Array flatten() const { return Array({size()}, v_); }

    /// Reorder the axes: b(i, j, k) = a(k, i, j) is a.permute({1, 2, 0}).
    Array permute(const std::vector<int>& axes) const {
        const int n = ndim();
        Shape out_shape(static_cast<std::size_t>(n)), stride(static_cast<std::size_t>(n)), step(static_cast<std::size_t>(n));
        i64 s = 1;
        for (int d = n - 1; d >= 0; --d) stride[d] = s, s *= shape_[d];
        for (int d = 0; d < n; ++d) out_shape[d] = shape_[axes[d]], step[d] = stride[axes[d]];
        Array out(out_shape);
        if (size() == 0) return out;
        if (n == 0) return *this;
        const i64 inner = out_shape[n - 1], inner_step = step[n - 1], outer = size() / inner;
        parallel_for(outer, std::max<i64>(1, 65536 / std::max<i64>(1, inner)), [&](i64 lo, i64 hi) {
            for (i64 o = lo; o < hi; ++o) {
                i64 rest = o, src = 0;
                for (int d = n - 2; d >= 0; --d) src += rest % out_shape[d] * step[d], rest /= out_shape[d];
                T* dst = out.data() + o * inner;
                for (i64 k = 0; k < inner; ++k) dst[k] = v_[src + k * inner_step];
            }
        });
        return out;
    }
    Array swapaxes(int a, int b) const {
        std::vector<int> ax(static_cast<std::size_t>(ndim()));
        std::iota(ax.begin(), ax.end(), 0);
        std::swap(ax[norm_axis(a, ndim())], ax[norm_axis(b, ndim())]);
        return permute(ax);
    }
    /// The transpose: rows become columns (all axes reversed).
    Array t() const {
        std::vector<int> ax(static_cast<std::size_t>(ndim()));
        for (int d = 0; d < ndim(); ++d) ax[d] = ndim() - 1 - d;
        return permute(ax);
    }

    /// The i-th slice along the first axis: a row of a matrix, a matrix of a 3-D array.
    Array row(i64 i) const {
        const i64 n = size() / std::max<i64>(1, shape_[0]);
        if (i < 0) i += shape_[0];
        return Array(Shape(shape_.begin() + 1, shape_.end()), std::vector<T>(v_.begin() + i * n, v_.begin() + (i + 1) * n));
    }
    void set_row(i64 i, const Array& r) {
        const i64 n = size() / std::max<i64>(1, shape_[0]);
        if (r.size() != n) shape_error("set_row", shape_, r.shape());
        if (i < 0) i += shape_[0];
        std::copy(r.begin(), r.end(), v_.begin() + i * n);
    }
    Array col(i64 j) const { return take({j < 0 ? j + dim(1) : j}, 1).reshape({dim(0)}); }

    /// Positions [lo, hi) along an axis; negative positions count from the end.
    Array slice(i64 lo, i64 hi, int axis = 0) const {
        axis = norm_axis(axis, ndim());
        const i64 n = shape_[axis];
        if (lo < 0) lo += n;
        if (hi < 0) hi += n;
        lo = std::clamp<i64>(lo, 0, n), hi = std::clamp<i64>(hi, lo, n);
        Shape s = shape_;
        s[axis] = hi - lo;
        Array out(s);
        i64 outer = 1, inner = 1;
        for (int d = 0; d < axis; ++d) outer *= shape_[d];
        for (int d = axis + 1; d < ndim(); ++d) inner *= shape_[d];
        for (i64 o = 0; o < outer; ++o)
            std::copy_n(v_.begin() + (o * n + lo) * inner, (hi - lo) * inner, out.v_.begin() + o * (hi - lo) * inner);
        return out;
    }
    /// Write `src` over positions lo, lo+1, ... along an axis.
    void set_slice(i64 lo, const Array& src, int axis = 0) {
        axis = norm_axis(axis, ndim());
        const i64 n = shape_[axis], m = src.dim(axis);
        if (lo < 0) lo += n;
        i64 outer = 1, inner = 1;
        for (int d = 0; d < axis; ++d) outer *= shape_[d];
        for (int d = axis + 1; d < ndim(); ++d) inner *= shape_[d];
        if (lo + m > n || src.size() != outer * m * inner) shape_error("set_slice", shape_, src.shape());
        for (i64 o = 0; o < outer; ++o) std::copy_n(src.begin() + o * m * inner, m * inner, v_.begin() + (o * n + lo) * inner);
    }
    /// Pick positions along an axis, in the given order, repeats allowed.
    Array take(const std::vector<i64>& idx, int axis = 0) const {
        axis = norm_axis(axis, ndim());
        const i64 n = shape_[axis], m = static_cast<i64>(idx.size());
        Shape s = shape_;
        s[axis] = m;
        Array out(s);
        i64 outer = 1, inner = 1;
        for (int d = 0; d < axis; ++d) outer *= shape_[d];
        for (int d = axis + 1; d < ndim(); ++d) inner *= shape_[d];
        for (i64 o = 0; o < outer; ++o)
            for (i64 k = 0; k < m; ++k) {
                const i64 i = idx[k] < 0 ? idx[k] + n : idx[k];
                if (i < 0 || i >= n) throw std::out_of_range("take: position " + std::to_string(idx[k]) + " on an axis of size " + std::to_string(n));
                std::copy_n(v_.begin() + (o * n + i) * inner, inner, out.v_.begin() + (o * m + k) * inner);
            }
        return out;
    }

    template <class U> Array<U> as() const { return Array<U>(shape_, std::vector<U>(v_.begin(), v_.end())); }
    /// Apply a function to every element.
    template <class F> auto map(F fn) const {
        using R = std::decay_t<std::invoke_result_t<F, T>>;
        using S = std::conditional_t<std::is_same_v<R, bool>, u8, R>;
        Array<S> out(shape_);
        const T* in = v_.data();
        S* o = out.data();
        for (i64 i = 0, n = size(); i < n; ++i) o[i] = static_cast<S>(fn(in[i]));
        return out;
    }
    void fill(T x) { std::fill(v_.begin(), v_.end(), x); }

    Array& operator+=(const Array& b) { return in_place(b, [](T& x, T y) { x += y; }); }
    Array& operator-=(const Array& b) { return in_place(b, [](T& x, T y) { x -= y; }); }
    Array& operator*=(const Array& b) { return in_place(b, [](T& x, T y) { x *= y; }); }
    Array& operator/=(const Array& b) { return in_place(b, [](T& x, T y) { x /= y; }); }
    Array& operator+=(T s) { return each([s](T& x) { x += s; }); }
    Array& operator-=(T s) { return each([s](T& x) { x -= s; }); }
    Array& operator*=(T s) { return each([s](T& x) { x *= s; }); }
    Array& operator/=(T s) { return each([s](T& x) { x /= s; }); }
    Array operator-() const { return map([](T x) { return static_cast<T>(-x); }); }

    friend bool operator==(const Array& a, const Array& b) = default;

  private:
    template <class... I> std::size_t offset(I... i) const {
        assert(sizeof...(I) == shape_.size());
        i64 o = 0;
        std::size_t d = 0;
        ((o = o * shape_[d] + (static_cast<i64>(i) < 0 ? static_cast<i64>(i) + shape_[d] : static_cast<i64>(i)), ++d), ...);
        assert(o >= 0 && o < size());
        return static_cast<std::size_t>(o);
    }
    Shape resolve(Shape s) const {
        i64 known = 1;
        int hole = -1;
        for (int d = 0; d < static_cast<int>(s.size()); ++d) {
            if (s[d] == -1) hole = d;
            else known *= s[d];
        }
        if (hole >= 0) s[hole] = known ? size() / known : 0;
        if (count(s) != size()) shape_error("reshape", shape_, s);
        return s;
    }
    template <class F> Array& each(F fn) {
        for (T& x : v_) fn(x);
        return *this;
    }
    template <class F> Array& in_place(const Array& b, F fn);

    Shape shape_;
    std::vector<T> v_;
};

using ArrD = Array<double>;
using ArrF = Array<float>;
using ArrI = Array<i64>;
using Mask = Array<u8>;

template <class T> std::string repr(const Array<T>& a);  ///< nested brackets, numbers as in repr()

// ---------------------------------------------------------------- exp and tanh for whole arrays

/// exp and tanh written so that the compiler can work on 4 or 8 numbers at once. For float they use
/// a polynomial on a small range (error below 2 units in the last place); for double they are the
/// library functions.
namespace fast {
inline double exp(double x) { return std::exp(x); }
inline double tanh(double x) { return std::tanh(x); }
inline float exp(float x) {
    x = x < -87.0f ? -87.0f : x > 88.0f ? 88.0f : x;
    const float n = std::floor(x * 1.44269504088896341f + 0.5f);  // e^x = 2^n * e^r, |r| <= ln(2)/2
    const float r = x - n * 0.693359375f + n * 2.12194440e-4f, r2 = r * r;
    const float p = ((((1.9875691500e-4f * r + 1.3981999507e-3f) * r + 8.3334519073e-3f) * r + 4.1665795894e-2f) * r + 1.6666665459e-1f) * r + 5.0000001201e-1f;
    return (p * r2 + r + 1.0f) * std::bit_cast<float>((static_cast<i32>(n) + 127) << 23);
}
inline float tanh(float x) {
    const float a = std::fabs(x), z = x * x;
    const float small = ((((-5.70498872745e-3f * z + 2.06390887954e-2f) * z - 5.37397155531e-2f) * z + 1.33314422036e-1f) * z - 3.33332819422e-1f) * z * x + x;
    const float big = 1.0f - 2.0f / (exp(2.0f * a) + 1.0f);
    return a < 0.625f ? small : x < 0 ? -big : big;
}
}  // namespace fast

// ---------------------------------------------------------------- element-wise with broadcasting

namespace detail {
/// The smaller number, or NaN if one of them is NaN (the counterpart of worse()).
template <class T> T lower(T a, T b) {
    if constexpr (std::is_floating_point_v<T>)
        if (std::isnan(b)) return b;
    return b < a ? b : a;
}

/// Steps (in elements) of an operand along each output axis: 0 where it is repeated.
std::vector<i64> broadcast_steps(const Shape& s, const Shape& out);

template <class R, class A, class B, class F> void broadcast(const Array<A>& a, const Array<B>& b, Array<R>& out, F fn) {
    const i64 n = out.size();
    if (n == 0) return;
    if (a.shape() == b.shape()) {
        const A* x = a.data();
        const B* y = b.data();
        R* z = out.data();
        for (i64 i = 0; i < n; ++i) z[i] = static_cast<R>(fn(x[i], y[i]));
        return;
    }
    const Shape& s = out.shape();
    const int nd = out.ndim();
    if (nd == 0) {
        out[0] = static_cast<R>(fn(a[0], b[0]));
        return;
    }
    const auto sa = broadcast_steps(a.shape(), s), sb = broadcast_steps(b.shape(), s);
    const i64 inner = s[nd - 1], ia = sa[nd - 1], ib = sb[nd - 1];
    std::vector<i64> idx(static_cast<std::size_t>(nd), 0);
    const A* x = a.data();
    const B* y = b.data();
    R* z = out.data();
    for (i64 done = 0; done < n; done += inner, z += inner) {
        if (ia == 1 && ib == 1) for (i64 k = 0; k < inner; ++k) z[k] = static_cast<R>(fn(x[k], y[k]));
        else if (ia == 1 && ib == 0) for (i64 k = 0; k < inner; ++k) z[k] = static_cast<R>(fn(x[k], *y));
        else if (ia == 0 && ib == 1) for (i64 k = 0; k < inner; ++k) z[k] = static_cast<R>(fn(*x, y[k]));
        else for (i64 k = 0; k < inner; ++k) z[k] = static_cast<R>(fn(x[k * ia], y[k * ib]));
        for (int d = nd - 2; d >= 0; --d) {  // advance the outer indices like an odometer
            x += sa[d], y += sb[d];
            if (++idx[d] < s[d]) break;
            x -= sa[d] * s[d], y -= sb[d] * s[d];
            idx[d] = 0;
        }
    }
}

template <class R, class A, class B, class F> Array<R> binary(const Array<A>& a, const Array<B>& b, F fn) {
    Array<R> out(a.shape() == b.shape() ? a.shape() : broadcast_shape(a.shape(), b.shape()));
    broadcast(a, b, out, fn);
    return out;
}

}  // namespace detail

template <class T> template <class F> Array<T>& Array<T>::in_place(const Array& b, F fn) {
    if (shape_ == b.shape_) {
        for (i64 i = 0; i < size(); ++i) fn(v_[i], b.v_[i]);
        return *this;
    }
    if (broadcast_shape(shape_, b.shape_) != shape_) shape_error("in-place operation", shape_, b.shape_);
    detail::broadcast(*this, b, *this, [&](T x, T y) {
        fn(x, y);
        return x;
    });
    return *this;
}

#define LAB_ARITH(OP)                                                                                       \
    template <class T> Array<T> operator OP(const Array<T>& a, const Array<T>& b) {                         \
        return detail::binary<T>(a, b, [](T x, T y) { return x OP y; });                                    \
    }                                                                                                       \
    template <class T> Array<T> operator OP(const Array<T>& a, std::type_identity_t<T> s) {                 \
        return a.map([s](T x) { return static_cast<T>(x OP s); });                                          \
    }                                                                                                       \
    template <class T> Array<T> operator OP(std::type_identity_t<T> s, const Array<T>& a) {                 \
        return a.map([s](T x) { return static_cast<T>(s OP x); });                                          \
    }
LAB_ARITH(+)
LAB_ARITH(-)
LAB_ARITH(*)
LAB_ARITH(/)
#undef LAB_ARITH

#define LAB_COMPARE(OP)                                                                                     \
    template <class T> Mask operator OP(const Array<T>& a, const Array<T>& b) {                             \
        return detail::binary<u8>(a, b, [](T x, T y) { return x OP y; });                                   \
    }                                                                                                       \
    template <class T> Mask operator OP(const Array<T>& a, std::type_identity_t<T> s) {                     \
        return a.map([s](T x) { return x OP s; });                                                          \
    }
LAB_COMPARE(<)
LAB_COMPARE(<=)
LAB_COMPARE(>)
LAB_COMPARE(>=)
#undef LAB_COMPARE
/// Element-wise equality (operator== compares whole arrays).
template <class T> Mask equal(const Array<T>& a, const Array<T>& b) {
    return detail::binary<u8>(a, b, [](T x, T y) { return x == y; });
}
template <class T> Mask equal(const Array<T>& a, std::type_identity_t<T> s) { return a.map([s](T x) { return x == s; }); }

template <class T> Array<T> maximum(const Array<T>& a, const Array<T>& b) {
    return detail::binary<T>(a, b, [](T x, T y) { return worse(x, y); });
}
template <class T> Array<T> maximum(const Array<T>& a, std::type_identity_t<T> s) { return a.map([s](T x) { return std::max(x, s); }); }
template <class T> Array<T> minimum(const Array<T>& a, const Array<T>& b) {
    return detail::binary<T>(a, b, [](T x, T y) { return detail::lower(x, y); });
}
template <class T> Array<T> minimum(const Array<T>& a, std::type_identity_t<T> s) { return a.map([s](T x) { return std::min(x, s); }); }
template <class T> Array<T> clip(const Array<T>& a, std::type_identity_t<T> lo, std::type_identity_t<T> hi) {
    return a.map([=](T x) { return std::clamp(x, lo, hi); });
}
/// cond ? a : b, element by element.
template <class T> Array<T> where(const Mask& cond, const Array<T>& a, const Array<T>& b) {
    Array<T> out(broadcast_shape(cond.shape(), broadcast_shape(a.shape(), b.shape())));
    const Array<T> aa = detail::binary<T>(out, a, [](T, T y) { return y; }), bb = detail::binary<T>(out, b, [](T, T y) { return y; });
    const Mask cc = detail::binary<u8>(Mask(out.shape()), cond, [](u8, u8 y) { return y; });
    for (i64 i = 0; i < out.size(); ++i) out[i] = cc[i] ? aa[i] : bb[i];
    return out;
}
template <class T> Array<T> where(const Mask& c, const Array<T>& a, std::type_identity_t<T> b) { return where(c, a, Array<T>(Shape{}, b)); }
template <class T> Array<T> where(const Mask& c, std::type_identity_t<T> a, const Array<T>& b) { return where(c, Array<T>(Shape{}, a), b); }

#define LAB_UNARY(NAME, EXPR) \
    template <class T> Array<T> NAME(const Array<T>& a) { return a.map([](T x) { return static_cast<T>(EXPR); }); }
LAB_UNARY(exp, fast::exp(x))
LAB_UNARY(log, std::log(x))
LAB_UNARY(log1p, std::log1p(x))
LAB_UNARY(sqrt, std::sqrt(x))
LAB_UNARY(square, x * x)
LAB_UNARY(abs, std::abs(x))
LAB_UNARY(tanh, fast::tanh(x))
LAB_UNARY(sin, std::sin(x))
LAB_UNARY(cos, std::cos(x))
LAB_UNARY(sigmoid, 1 / (1 + fast::exp(-x)))
#undef LAB_UNARY
template <class T> Array<T> pow(const Array<T>& a, double p) { return a.map([p](T x) { return static_cast<T>(std::pow(x, p)); }); }

// ---------------------------------------------------------------- reductions

/// Sum with pairwise (cascade) summation: rounding error grows like log n instead of n.
template <class T> T pairwise_sum(const T* x, i64 n, i64 stride = 1) {
    if (n < 8) {
        T s = 0;
        for (i64 i = 0; i < n; ++i) s += x[i * stride];
        return s;
    }
    if (n <= 128) {
        T r[8];
        for (int k = 0; k < 8; ++k) r[k] = x[k * stride];
        i64 i = 8;
        for (; i < n - n % 8; i += 8)
            for (int k = 0; k < 8; ++k) r[k] += x[(i + k) * stride];
        T s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) s += x[i * stride];
        return s;
    }
    i64 half = n / 2;
    half -= half % 8;
    return pairwise_sum(x, half, stride) + pairwise_sum(x + half * stride, n - half, stride);
}

template <class T> T sum(const Array<T>& a) { return pairwise_sum(a.data(), a.size()); }
template <class T> double mean(const Array<T>& a) {
    return static_cast<double>(sum(a.template as<double>())) / static_cast<double>(a.size());
}
/// Largest and smallest number; NaN if there is a NaN.
template <class T> T max(const Array<T>& a) {
    T m = a[0];
    for (const T x : a) m = worse(m, x);
    return m;
}
template <class T> T min(const Array<T>& a) {
    T m = a[0];
    for (const T x : a) m = detail::lower(m, x);
    return m;
}
template <class T> i64 argmax(const Array<T>& a) { return std::max_element(a.begin(), a.end()) - a.begin(); }
template <class T> i64 argmin(const Array<T>& a) { return std::min_element(a.begin(), a.end()) - a.begin(); }
/// Average squared distance from the mean, over all elements.
template <class T> double var(const Array<T>& a) {
    const double m = mean(a);
    Array<double> d({a.size()});
    for (i64 i = 0; i < a.size(); ++i) d[i] = (a[i] - m) * (a[i] - m);
    return sum(d) / static_cast<double>(a.size());
}
template <class T> double stddev(const Array<T>& a) { return std::sqrt(var(a)); }
/// The same, divided by n - 1: for a sample that stands for something bigger.
template <class T> double sample_var(const Array<T>& a) { return var(a) * static_cast<double>(a.size()) / static_cast<double>(a.size() - 1); }
template <class T> double sample_stddev(const Array<T>& a) { return std::sqrt(sample_var(a)); }
/// Euclidean length of the whole array.
template <class T> double norm(const Array<T>& a) {
    double s = 0;
    for (const T x : a) s += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(s);
}
inline bool any(const Mask& m) { return std::any_of(m.begin(), m.end(), [](u8 x) { return x != 0; }); }
inline bool all(const Mask& m) { return std::all_of(m.begin(), m.end(), [](u8 x) { return x != 0; }); }
inline i64 count_true(const Mask& m) { return std::count_if(m.begin(), m.end(), [](u8 x) { return x != 0; }); }

namespace detail {
/// Reduce one axis with fn(pointer to first element, how many, stride) -> value.
template <class R, class T, class F> Array<R> reduce_axis(const Array<T>& a, int axis, bool keepdims, F fn) {
    axis = norm_axis(axis, a.ndim());
    Shape s = a.shape();
    const i64 n = s[axis];
    i64 outer = 1, inner = 1;
    for (int d = 0; d < axis; ++d) outer *= s[d];
    for (int d = axis + 1; d < a.ndim(); ++d) inner *= s[d];
    if (keepdims) s[axis] = 1;
    else s.erase(s.begin() + axis);
    Array<R> out(s);
    for (i64 o = 0; o < outer; ++o)
        for (i64 i = 0; i < inner; ++i) out[o * inner + i] = fn(a.data() + o * n * inner + i, n, inner);
    return out;
}
}  // namespace detail

template <class T> Array<T> sum(const Array<T>& a, int axis, bool keepdims = false) {
    axis = norm_axis(axis, a.ndim());
    if (axis == a.ndim() - 1)
        return detail::reduce_axis<T>(a, axis, keepdims, [](const T* p, i64 n, i64) { return pairwise_sum(p, n); });
    // An earlier axis: add whole blocks in memory order.
    Shape s = a.shape();
    const i64 n = s[axis];
    i64 outer = 1, inner = 1;
    for (int d = 0; d < axis; ++d) outer *= s[d];
    for (int d = axis + 1; d < a.ndim(); ++d) inner *= s[d];
    if (keepdims) s[axis] = 1;
    else s.erase(s.begin() + axis);
    Array<T> out(s);
    for (i64 o = 0; o < outer; ++o)
        for (i64 k = 0; k < n; ++k) {
            const T* src = a.data() + (o * n + k) * inner;
            T* dst = out.data() + o * inner;
            for (i64 i = 0; i < inner; ++i) dst[i] += src[i];
        }
    return out;
}
template <class T> Array<T> mean(const Array<T>& a, int axis, bool keepdims = false) {
    return sum(a, axis, keepdims) / static_cast<T>(a.dim(axis));
}
template <class T> Array<T> max(const Array<T>& a, int axis, bool keepdims = false) {
    return detail::reduce_axis<T>(a, axis, keepdims, [](const T* p, i64 n, i64 st) {
        T m = p[0];
        for (i64 i = 1; i < n; ++i) m = worse(m, p[i * st]);
        return m;
    });
}
template <class T> Array<T> min(const Array<T>& a, int axis, bool keepdims = false) { return -max(-a, axis, keepdims); }
template <class T> ArrI argmax(const Array<T>& a, int axis) {
    return detail::reduce_axis<i64>(a, axis, false, [](const T* p, i64 n, i64 st) {
        i64 best = 0;
        for (i64 i = 1; i < n; ++i)
            if (p[i * st] > p[best * st]) best = i;
        return best;
    });
}
template <class T> Array<T> var(const Array<T>& a, int axis, bool keepdims = false, int ddof = 0) {
    const Array<T> d = a - mean(a, axis, true);
    return sum(d * d, axis, keepdims) / static_cast<T>(a.dim(axis) - ddof);
}
template <class T> Array<T> stddev(const Array<T>& a, int axis, bool keepdims = false, int ddof = 0) { return sqrt(var(a, axis, keepdims, ddof)); }
/// Euclidean length of every slice along an axis.
template <class T> Array<T> norm(const Array<T>& a, int axis, bool keepdims = false) { return sqrt(sum(a * a, axis, keepdims)); }
/// Running total along an axis.
template <class T> Array<T> cumsum(const Array<T>& a, int axis = 0) {
    axis = norm_axis(axis, a.ndim());
    i64 inner = 1;
    for (int d = axis + 1; d < a.ndim(); ++d) inner *= a.dim(d);
    const i64 n = a.dim(axis);
    Array<T> out = a;
    for (i64 i = 0; i < a.size(); ++i)
        if (i / inner % n) out[i] += out[i - inner];
    return out;
}

/// Undo broadcasting: sum `g` down to `shape`. This is how gradients flow through a broadcast.
template <class T> Array<T> sum_to(Array<T> g, const Shape& shape) {
    while (g.ndim() > static_cast<int>(shape.size())) g = sum(g, 0);
    for (int d = 0; d < g.ndim(); ++d)
        if (shape[d] == 1 && g.dim(d) != 1) g = sum(g, d, true);
    return g;
}

// ---------------------------------------------------------------- products

/// Matrix product of (..., n, k) and (..., k, m). A 1-D left operand is a row, a 1-D right one a column.
template <class T> Array<T> matmul(const Array<T>& a, const Array<T>& b);
extern template Array<double> matmul(const Array<double>&, const Array<double>&);
extern template Array<float> matmul(const Array<float>&, const Array<float>&);
/// C += A B for plain row-major blocks: A is n x k, B is k x m, C is n x m.
template <class T> void gemm(i64 n, i64 m, i64 k, const T* A, const T* B, T* C);
extern template void gemm(i64, i64, i64, const double*, const double*, double*);
extern template void gemm(i64, i64, i64, const float*, const float*, float*);

template <class T> T dot(const Array<T>& a, const Array<T>& b) {
    if (a.size() != b.size()) shape_error("dot", a.shape(), b.shape());
    T s = 0;
    for (i64 i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}
template <class T> Array<T> outer(const Array<T>& a, const Array<T>& b) {
    return a.reshape({a.size(), 1}) * b.reshape({1, b.size()});
}

// ---------------------------------------------------------------- building arrays

template <class T = double> Array<T> zeros(Shape s) { return Array<T>(std::move(s)); }
template <class T = double> Array<T> ones(Shape s) { return Array<T>(std::move(s), T{1}); }
template <class T = double> Array<T> full(Shape s, std::type_identity_t<T> x) { return Array<T>(std::move(s), x); }
template <class T> Array<T> zeros_like(const Array<T>& a) { return Array<T>(a.shape()); }
template <class T = double> Array<T> eye(i64 n) {
    Array<T> a({n, n});
    for (i64 i = 0; i < n; ++i) a(i, i) = 1;
    return a;
}
/// lo, lo + step, ... below hi.
ArrD arange(double lo, double hi, double step = 1.0);
ArrI arange(i64 n);
/// n points from lo to hi, both included.
ArrD linspace(double lo, double hi, i64 n);
/// n points from 10^lo to 10^hi, equally spaced on a log scale.
ArrD logspace(double lo, double hi, i64 n);
/// n points from lo to hi, equal ratios between neighbours.
ArrD geomspace(double lo, double hi, i64 n);

/// Standard normal, uniform and integer arrays from a Generator.
template <class T = double> Array<T> randn(Generator& g, Shape s) {
    Array<T> a(std::move(s));
    for (T& x : a) x = static_cast<T>(g.standard_normal());
    return a;
}
template <class T = double> Array<T> uniform(Generator& g, double lo, double hi, Shape s) {
    Array<T> a(std::move(s));
    for (T& x : a) x = static_cast<T>(g.uniform(lo, hi));
    return a;
}
inline ArrI randint(Generator& g, i64 lo, i64 hi, Shape s) {
    ArrI a(std::move(s));
    for (i64& x : a) x = g.integers(lo, hi);
    return a;
}

/// Join along an existing axis.
template <class T> Array<T> concat(const std::vector<Array<T>>& parts, int axis = 0) {
    if (parts.empty()) return {};
    axis = norm_axis(axis, parts[0].ndim());
    Shape s = parts[0].shape();
    s[axis] = 0;
    for (const auto& p : parts) s[axis] += p.dim(axis);
    Array<T> out(s);
    i64 at = 0;
    for (const auto& p : parts) out.set_slice(at, p, axis), at += p.dim(axis);
    return out;
}
/// Join along a new axis.
template <class T> Array<T> stack(const std::vector<Array<T>>& parts, int axis = 0) {
    std::vector<Array<T>> r;
    const int nd = parts.at(0).ndim() + 1;
    axis = norm_axis(axis, nd);
    for (const auto& p : parts) {
        Shape s(static_cast<std::size_t>(nd), 1);  // the same shape with a 1 at `axis`
        for (int i = 0, j = 0; i < nd; ++i) if (i != axis) s[static_cast<std::size_t>(i)] = p.dim(j++);
        r.push_back(p.reshape(s));
    }
    return concat(r, axis);
}
/// Repeat to a larger shape following the broadcasting rules.
template <class T> Array<T> broadcast_to(const Array<T>& a, const Shape& s) {
    return detail::binary<T>(Array<T>(s), a, [](T, T y) { return y; });
}
/// Keep entries on and below diagonal k, zero the rest (the causal mask is tril(ones)).
template <class T> Array<T> tril(Array<T> a, i64 k = 0) {
    const i64 n = a.dim(-2), m = a.dim(-1);
    for (i64 i = 0; i < a.size(); ++i)
        if (i % m > i / m % n + k) a[i] = 0;
    return a;
}
template <class T> Array<T> triu(Array<T> a, i64 k = 0) {
    const i64 n = a.dim(-2), m = a.dim(-1);
    for (i64 i = 0; i < a.size(); ++i)
        if (i % m < i / m % n + k) a[i] = 0;
    return a;
}
template <class T = double> Array<T> one_hot(const ArrI& idx, i64 n) {
    Shape s = idx.shape();
    s.push_back(n);
    Array<T> out(s);
    for (i64 i = 0; i < idx.size(); ++i) out[i * n + idx[i]] = 1;
    return out;
}
/// a[row, idx[row]] for every row of a 2-D array.
template <class T> Array<T> pick(const Array<T>& a, const ArrI& idx) {
    Array<T> out({a.dim(0)});
    for (i64 i = 0; i < a.dim(0); ++i) out[i] = a(i, idx[i]);
    return out;
}

/// Softmax along the last axis: exp(x) / sum(exp(x)), with the maximum subtracted first so that
/// exp never overflows (subtracting a constant from every score does not change the result).
template <class T> Array<T> softmax(const Array<T>& x) {
    Array<T> out(x.shape());
    const i64 m = x.dim(-1);
    for (i64 r = 0; r < x.size() / std::max<i64>(1, m); ++r) {
        const T* in = x.data() + r * m;
        T* o = out.data() + r * m;
        T top = in[0];
        for (i64 i = 1; i < m; ++i) top = in[i] > top ? in[i] : top;
        for (i64 i = 0; i < m; ++i) o[i] = in[i] == -std::numeric_limits<T>::infinity() ? T{0} : fast::exp(in[i] - top);
        const T s = pairwise_sum(o, m);
        for (i64 i = 0; i < m; ++i) o[i] /= s;
    }
    return out;
}

/// |a - b| <= atol + rtol * |b| everywhere.
template <class T> bool allclose(const Array<T>& a, const Array<T>& b, double rtol = 1e-5, double atol = 1e-8) {
    if (a.shape() != b.shape()) shape_error("allclose", a.shape(), b.shape());
    for (i64 i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]), y = static_cast<double>(b[i]);
        if (!(std::fabs(x - y) <= atol + rtol * std::fabs(y)) && !(x == y)) return false;
    }
    return true;
}
/// Largest |a[i] - b[i]|; NaN if a number is NaN.
template <class T> double max_abs_diff(const Array<T>& a, const Array<T>& b) {
    if (a.shape() != b.shape()) shape_error("max_abs_diff", a.shape(), b.shape());
    double m = 0;
    for (i64 i = 0; i < a.size(); ++i) m = worse(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
}

/// Positions that would sort the values, smallest first; equal values keep their order.
template <class C> std::vector<i64> argsort(const C& v) {
    std::vector<i64> idx(static_cast<std::size_t>(v.size()));
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](i64 a, i64 b) { return v[a] < v[b]; });
    return idx;
}

/// Print an array the way it is written on paper, `prec` digits after the point.
template <class T> std::string table(const Array<T>& a, int prec = 3, int width = 8);

template <class T> std::string repr(const Array<T>& a) {
    std::string out;
    const std::function<void(int, i64)> go = [&](int d, i64 at) {
        if (d == a.ndim()) {
            out += repr(a[at]);
            return;
        }
        i64 step = 1;
        for (int k = d + 1; k < a.ndim(); ++k) step *= a.dim(k);
        out += '[';
        for (i64 i = 0; i < a.dim(d); ++i) {
            if (i) out += ", ";
            go(d + 1, at + i * step);
        }
        out += ']';
    };
    go(0, 0);
    return out;
}
template <class T> std::string table(const Array<T>& a, int prec, int width) {
    const i64 m = a.ndim() ? a.dim(-1) : 1;
    std::string out;
    for (i64 i = 0; i < a.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) out += f("{:{}.{}f}", a[i], width, prec);
        else out += f("{:{}}", a[i], width);
        if ((i + 1) % m == 0 && i + 1 < a.size()) out += '\n';
    }
    return out;
}

}  // namespace lab
