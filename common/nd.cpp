#include "common/nd.hpp"

#include <cstring>

namespace lab {

std::string shape_str(const Shape& s) {
    std::string out = "(";
    for (std::size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
    return out + (s.size() == 1 ? ",)" : ")");
}

void shape_error(const std::string& what, const Shape& a, const Shape& b) {
    throw std::invalid_argument(what + ": shapes " + shape_str(a) + " and " + shape_str(b) + " do not fit");
}

int norm_axis(int axis, int ndim) {
    const int a = axis < 0 ? axis + ndim : axis;
    if (a < 0 || a >= ndim) throw std::invalid_argument("axis " + std::to_string(axis) + " of a " + std::to_string(ndim) + "-D array");
    return a;
}

Shape broadcast_shape(const Shape& a, const Shape& b) {
    Shape out(std::max(a.size(), b.size()));
    for (std::size_t i = 0; i < out.size(); ++i) {
        const i64 x = i < a.size() ? a[a.size() - 1 - i] : 1, y = i < b.size() ? b[b.size() - 1 - i] : 1;
        if (x != y && x != 1 && y != 1) shape_error("broadcast", a, b);
        out[out.size() - 1 - i] = x == 1 ? y : x;
    }
    return out;
}

namespace detail {
std::vector<i64> broadcast_steps(const Shape& s, const Shape& out) {
    std::vector<i64> step(out.size(), 0);
    i64 stride = 1;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const std::size_t d = s.size() - 1 - i;
        step[out.size() - 1 - i] = s[d] == 1 ? 0 : stride;
        stride *= s[d];
    }
    return step;
}
}  // namespace detail

// ---------------------------------------------------------------- matrix product

namespace {

/// The innermost block: C[0..MR) x [0..NR) += A-strip * B-strip. Keeping MR x NR running sums in
/// registers means each number of C is loaded and stored once, not once per term of the sum.
template <class T, int MR, int NR> void micro(i64 k, const T* a, const T* b, T* c, i64 ldc) {
#if defined(__GNUC__) || defined(__clang__)
    // V holds 16 bytes (NEON, SSE) or 32 (AVX2): 4 or 8 floats that are multiplied at once.
#if defined(__AVX2__)
    constexpr int bytes = 32;
#else
    constexpr int bytes = 16;
#endif
    typedef T V __attribute__((vector_size(bytes), aligned(alignof(T)), may_alias));
    constexpr int L = bytes / sizeof(T), NV = NR / L;
    V acc[MR][NV] = {};
    for (i64 p = 0; p < k; ++p, a += MR, b += NR) {
        const V* bv = reinterpret_cast<const V*>(b);
#pragma GCC unroll 8
        for (int i = 0; i < MR; ++i)
#pragma GCC unroll 8
            for (int v = 0; v < NV; ++v) acc[i][v] += a[i] * bv[v];
    }
    for (int i = 0; i < MR; ++i)
        for (int v = 0; v < NV; ++v) {
            V* cv = reinterpret_cast<V*>(c + i * ldc + v * L);
            *cv += acc[i][v];
        }
#else
    T acc[MR][NR] = {};
    for (i64 p = 0; p < k; ++p, a += MR, b += NR)
        for (int i = 0; i < MR; ++i)
            for (int j = 0; j < NR; ++j) acc[i][j] += a[i] * b[j];
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) c[i * ldc + j] += acc[i][j];
#endif
}

/// a[0] b[0] + ... + a[n-1] b[n-1], as eight running sums so that the compiler can use all of its
/// vector registers.
template <class T> T dot_product(const T* a, const T* b, i64 n) {
    T s[8] = {};
    i64 i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; ++j) s[j] += a[i + j] * b[i + j];
    T total = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (; i < n; ++i) total += a[i] * b[i];
    return total;
}

}  // namespace

template <class T> void gemm(i64 n, i64 m, i64 k, const T* A, const T* B, T* C) {
    if (m == 1) {  // matrix times column: one dot product per row
        for (i64 i = 0; i < n; ++i) C[i] += dot_product(A + i * k, B, k);
        return;
    }
    if (n == 1 || n * m * k <= 4096) {  // small: the textbook triple loop, in a cache-friendly order
        for (i64 i = 0; i < n; ++i)
            for (i64 p = 0; p < k; ++p) {
                const T x = A[i * k + p];
                const T* b = B + p * m;
                T* c = C + i * m;
                for (i64 j = 0; j < m; ++j) c[j] += x * b[j];
            }
        return;
    }
    // Large: copy blocks that fit in the L1/L2 caches into contiguous strips, then run the
    // register-sized kernel over them (Goto & van de Geijn, 2008).
    constexpr int MR = 6, NR = 64 / sizeof(T);
    constexpr i64 KC = 256;
    // One helper thread per ~50 microseconds of work; blocks of at most 96 rows fit in the cache.
    const i64 pieces = std::clamp<i64>(n * m * std::min(k, KC) / 600000, 1, num_threads());
    const i64 MC = std::clamp<i64>(((n + pieces - 1) / pieces + MR - 1) / MR * MR, MR, 96);
    const i64 strips = (m + NR - 1) / NR;
    std::vector<T> bp(static_cast<std::size_t>(strips * NR * std::min(KC, k)));
    for (i64 p0 = 0; p0 < k; p0 += KC) {
        const i64 kc = std::min(KC, k - p0);
        for (i64 s = 0; s < strips; ++s) {
            T* dst = bp.data() + s * NR * kc;
            const i64 j0 = s * NR, w = std::min<i64>(NR, m - j0);
            for (i64 p = 0; p < kc; ++p, dst += NR) {
                const T* src = B + (p0 + p) * m + j0;
                for (i64 j = 0; j < w; ++j) dst[j] = src[j];
                for (i64 j = w; j < NR; ++j) dst[j] = 0;
            }
        }
        const i64 blocks = (n + MC - 1) / MC;
        parallel_for(blocks, (blocks + pieces - 1) / pieces, [&](i64 lo, i64 hi) {
            std::vector<T> ap(static_cast<std::size_t>((MC + MR) * kc));
            T edge[MR * NR];
            for (i64 b = lo; b < hi; ++b) {
                const i64 i0 = b * MC, mc = std::min(MC, n - i0), rows = (mc + MR - 1) / MR;
                for (i64 r = 0; r < rows; ++r) {
                    T* dst = ap.data() + r * MR * kc;
                    for (int i = 0; i < MR; ++i) {
                        const i64 row = i0 + r * MR + i;
                        if (row < i0 + mc) for (i64 p = 0; p < kc; ++p) dst[p * MR + i] = A[row * k + p0 + p];
                        else for (i64 p = 0; p < kc; ++p) dst[p * MR + i] = 0;
                    }
                }
                for (i64 s = 0; s < strips; ++s) {
                    const i64 j0 = s * NR, w = std::min<i64>(NR, m - j0);
                    const T* bs = bp.data() + s * NR * kc;
                    for (i64 r = 0; r < rows; ++r) {
                        const i64 i1 = i0 + r * MR, h = std::min<i64>(MR, i0 + mc - i1);
                        const T* as = ap.data() + r * MR * kc;
                        if (h == MR && w == NR) {
                            micro<T, MR, NR>(kc, as, bs, C + i1 * m + j0, m);
                        } else {  // a partial block at the border: compute it aside, copy what exists
                            std::memset(edge, 0, sizeof edge);
                            micro<T, MR, NR>(kc, as, bs, edge, NR);
                            for (i64 i = 0; i < h; ++i)
                                for (i64 j = 0; j < w; ++j) C[(i1 + i) * m + j0 + j] += edge[i * NR + j];
                        }
                    }
                }
            }
        });
    }
}
template void gemm(i64, i64, i64, const double*, const double*, double*);
template void gemm(i64, i64, i64, const float*, const float*, float*);

template <class T> Array<T> matmul(const Array<T>& a0, const Array<T>& b0) {
    const bool row = a0.ndim() == 1, col = b0.ndim() == 1;
    const Array<T> ar = row ? a0.reshape({1, a0.size()}) : Array<T>(), bc = col ? b0.reshape({b0.size(), 1}) : Array<T>();
    const Array<T>&a = row ? ar : a0, &b = col ? bc : b0;
    if (a.ndim() < 2 || b.ndim() < 2 || a.dim(-1) != b.dim(-2)) shape_error("matmul", a0.shape(), b0.shape());
    const i64 n = a.dim(-2), k = a.dim(-1), m = b.dim(-1);
    const Shape ba(a.shape().begin(), a.shape().end() - 2), bb(b.shape().begin(), b.shape().end() - 2);
    const Shape batch = broadcast_shape(ba, bb);
    Shape s = batch;
    s.push_back(n), s.push_back(m);
    Array<T> out(s);
    const i64 pairs = count(batch);
    if (pairs == 1) {
        gemm(n, m, k, a.data(), b.data(), out.data());
    } else if (bb.empty() || count(bb) == 1) {  // one matrix for the whole batch: a single tall product
        gemm(pairs * n, m, k, a.data(), b.data(), out.data());
    } else {
        const auto sa = detail::broadcast_steps(ba, batch), sb = detail::broadcast_steps(bb, batch);
        parallel_for(pairs, std::max<i64>(1, 100000 / std::max<i64>(1, n * m * k)), [&](i64 lo, i64 hi) {
            for (i64 q = lo; q < hi; ++q) {
                i64 rest = q, ia = 0, ib = 0;
                for (int d = static_cast<int>(batch.size()) - 1; d >= 0; --d) {
                    const i64 at = rest % batch[d];
                    ia += at * sa[d], ib += at * sb[d], rest /= batch[d];
                }
                gemm(n, m, k, a.data() + ia * n * k, b.data() + ib * k * m, out.data() + q * n * m);
            }
        });
    }
    if (row && col) return out.reshape({});
    if (row) s.erase(s.end() - 2);
    if (col) s.pop_back();
    return out.reshape(s);
}
template Array<double> matmul(const Array<double>&, const Array<double>&);
template Array<float> matmul(const Array<float>&, const Array<float>&);

// ---------------------------------------------------------------- ranges

ArrD arange(double lo, double hi, double step) {
    const i64 n = std::max<i64>(0, static_cast<i64>(std::ceil((hi - lo) / step)));
    ArrD a({n});
    for (i64 i = 0; i < n; ++i) a[i] = lo + static_cast<double>(i) * step;
    return a;
}
ArrI arange(i64 n) {
    ArrI a({n});
    std::iota(a.begin(), a.end(), 0);
    return a;
}
ArrD linspace(double lo, double hi, i64 n) {
    ArrD a({n});
    const double step = n > 1 ? (hi - lo) / static_cast<double>(n - 1) : 0;
    for (i64 i = 0; i < n; ++i) a[i] = lo + static_cast<double>(i) * step;
    if (n > 1) a[n - 1] = hi;
    return a;
}
ArrD logspace(double lo, double hi, i64 n) {
    return linspace(lo, hi, n).map([](double x) { return std::pow(10.0, x); });
}
ArrD geomspace(double lo, double hi, i64 n) {
    ArrD a = logspace(std::log10(lo), std::log10(hi), n);
    if (n > 0) a[0] = lo;
    if (n > 1) a[n - 1] = hi;
    return a;
}

}  // namespace lab
