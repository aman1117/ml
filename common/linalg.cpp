#include "common/linalg.hpp"

namespace lab {

ArrD solve(ArrD A, ArrD B) {
    const i64 n = A.dim(0);
    if (A.ndim() != 2 || A.dim(1) != n || B.dim(0) != n) shape_error("solve", A.shape(), B.shape());
    const Shape bs = B.shape();
    ArrD X = B.reshape({n, -1});
    const i64 m = X.dim(1);
    for (i64 c = 0; c < n; ++c) {
        i64 p = c;  // pivot: the largest entry left in this column
        for (i64 r = c + 1; r < n; ++r)
            if (std::fabs(A(r, c)) > std::fabs(A(p, c))) p = r;
        if (A(p, c) == 0) throw std::runtime_error("solve: the matrix is singular");
        if (p != c) {
            for (i64 j = 0; j < n; ++j) std::swap(A(p, j), A(c, j));
            for (i64 j = 0; j < m; ++j) std::swap(X(p, j), X(c, j));
        }
        for (i64 r = c + 1; r < n; ++r) {
            const double k = A(r, c) / A(c, c);
            if (k == 0) continue;
            for (i64 j = c; j < n; ++j) A(r, j) -= k * A(c, j);
            for (i64 j = 0; j < m; ++j) X(r, j) -= k * X(c, j);
        }
    }
    for (i64 r = n - 1; r >= 0; --r)
        for (i64 j = 0; j < m; ++j) {
            double s = X(r, j);
            for (i64 k = r + 1; k < n; ++k) s -= A(r, k) * X(k, j);
            X(r, j) = s / A(r, r);
        }
    return X.reshape(bs);
}

ArrD inverse(const ArrD& A) { return solve(A, eye(A.dim(0))); }

double det(ArrD A) {
    const i64 n = A.dim(0);
    double d = 1;
    for (i64 c = 0; c < n; ++c) {
        i64 p = c;
        for (i64 r = c + 1; r < n; ++r)
            if (std::fabs(A(r, c)) > std::fabs(A(p, c))) p = r;
        if (A(p, c) == 0) return 0;
        if (p != c) {
            for (i64 j = 0; j < n; ++j) std::swap(A(p, j), A(c, j));
            d = -d;
        }
        d *= A(c, c);
        for (i64 r = c + 1; r < n; ++r) {
            const double k = A(r, c) / A(c, c);
            for (i64 j = c; j < n; ++j) A(r, j) -= k * A(c, j);
        }
    }
    return d;
}

QR qr(const ArrD& A) {
    const i64 m = A.dim(0), n = A.dim(1), k = std::min(m, n);
    // Mirror c is I - 2 v v^T / (v . v), where v is zero above row c. It changes only the rows from c on.
    const auto reflect = [m](const std::vector<double>& v, i64 c, ArrD& M) {
        if (v.empty()) return;
        double vv = 0;
        for (const double x : v) vv += x * x;
        for (i64 j = 0; j < M.dim(1); ++j) {
            double s = 0;
            for (i64 r = c; r < m; ++r) s += v[r] * M(r, j);
            for (i64 r = c; r < m; ++r) M(r, j) -= 2 * s / vv * v[r];
        }
    };
    ArrD R = A, Q({m, k});
    std::vector<std::vector<double>> mirrors(static_cast<std::size_t>(k));
    for (i64 c = 0; c < k; ++c) {  // choose the mirror that sends column c onto a multiple of e_c
        double len = 0;
        for (i64 r = c; r < m; ++r) len += R(r, c) * R(r, c);
        len = std::sqrt(len);
        if (len == 0) continue;
        mirrors[c].assign(static_cast<std::size_t>(m), 0.0);
        for (i64 r = c; r < m; ++r) mirrors[c][r] = R(r, c);
        mirrors[c][c] += R(c, c) >= 0 ? len : -len;
        reflect(mirrors[c], c, R);
    }
    // Q is the product of all mirrors. Only its first k columns are needed, so apply them to those of the identity.
    for (i64 i = 0; i < k; ++i) Q(i, i) = 1;
    for (i64 c = k - 1; c >= 0; --c) reflect(mirrors[c], c, Q);
    return {Q, triu(R.slice(0, k, 0))};
}

SVD svd(const ArrD& A) {
    if (A.dim(0) < A.dim(1)) {  // work on the tall transpose
        SVD s = svd(A.t());
        return {s.Vt.t(), s.S, s.U.t()};
    }
    const i64 m = A.dim(0), n = A.dim(1);
    ArrD U = A.t(), V = eye(n);  // rows of U are the columns of A: contiguous in memory
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0;
        for (i64 p = 0; p < n; ++p)
            for (i64 q = p + 1; q < n; ++q) {
                double *x = U.data() + p * m, *y = U.data() + q * m;
                double a = 0, b = 0, c = 0;
                for (i64 i = 0; i < m; ++i) a += x[i] * x[i], b += y[i] * y[i], c += x[i] * y[i];
                if (c == 0 || std::fabs(c) <= 1e-15 * std::sqrt(a * b)) continue;
                off = std::max(off, std::fabs(c) / std::sqrt(a * b));
                // The rotation that makes columns p and q orthogonal.
                const double z = (b - a) / (2 * c), t = (z >= 0 ? 1 : -1) / (std::fabs(z) + std::sqrt(1 + z * z));
                const double cs = 1 / std::sqrt(1 + t * t), sn = cs * t;
                for (i64 i = 0; i < m; ++i) {
                    const double xi = x[i];
                    x[i] = cs * xi - sn * y[i], y[i] = sn * xi + cs * y[i];
                }
                double *vp = V.data() + p * n, *vq = V.data() + q * n;
                for (i64 i = 0; i < n; ++i) {
                    const double vi = vp[i];
                    vp[i] = cs * vi - sn * vq[i], vq[i] = sn * vi + cs * vq[i];
                }
            }
        if (off < 1e-15) break;
    }
    std::vector<double> s(static_cast<std::size_t>(n));
    for (i64 j = 0; j < n; ++j) s[j] = norm(U.row(j));
    std::vector<i64> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) { return s[a] > s[b]; });
    ArrD S({n}), Uo({n, m}), Vo({n, n});
    for (i64 j = 0; j < n; ++j) {
        const i64 k = order[j];
        S[j] = s[k];
        if (s[k] > 0) Uo.set_row(j, U.row(k) / s[k]);
        Vo.set_row(j, V.row(k));
    }
    return {Uo.t(), S, Vo};
}

i64 matrix_rank(const ArrD& A, double tol) {
    const ArrD S = svd(A).S;
    if (tol < 0) tol = S[0] * static_cast<double>(std::max(A.dim(0), A.dim(1))) * std::numeric_limits<double>::epsilon();
    return std::count_if(S.begin(), S.end(), [&](double s) { return s > tol; });
}

Eigen eigh(const ArrD& A0) {
    const i64 n = A0.dim(0);
    ArrD A = A0, V = eye(n);
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0, diag = 0;
        for (i64 i = 0; i < n; ++i)
            for (i64 j = 0; j < n; ++j) (i == j ? diag : off) += A(i, j) * A(i, j);
        if (off <= 1e-30 * (diag + 1e-300)) break;
        for (i64 p = 0; p < n; ++p)
            for (i64 q = p + 1; q < n; ++q) {
                if (A(p, q) == 0) continue;
                const double z = (A(q, q) - A(p, p)) / (2 * A(p, q));
                const double t = (z >= 0 ? 1 : -1) / (std::fabs(z) + std::sqrt(1 + z * z));
                const double c = 1 / std::sqrt(1 + t * t), s = c * t;
                for (i64 k = 0; k < n; ++k) {
                    const double x = A(k, p), y = A(k, q);
                    A(k, p) = c * x - s * y, A(k, q) = s * x + c * y;
                }
                for (i64 k = 0; k < n; ++k) {
                    const double x = A(p, k), y = A(q, k);
                    A(p, k) = c * x - s * y, A(q, k) = s * x + c * y;
                }
                for (i64 k = 0; k < n; ++k) {
                    const double x = V(k, p), y = V(k, q);
                    V(k, p) = c * x - s * y, V(k, q) = s * x + c * y;
                }
            }
    }
    ArrD w({n});
    for (i64 i = 0; i < n; ++i) w[i] = A(i, i);
    const std::vector<i64> order = argsort(w);
    return {w.take(order), V.take(order, 1)};
}

std::vector<std::complex<double>> eigvals(const ArrD& A) {
    using C = std::complex<double>;
    const i64 n = A.dim(0);
    std::vector<C> h(static_cast<std::size_t>(n * n));
    for (i64 i = 0; i < n * n; ++i) h[i] = A[i];
    const auto H = [&](i64 i, i64 j) -> C& { return h[i * n + j]; };
    std::vector<C> ev;
    for (i64 hi = n - 1; hi >= 0;) {  // shifted QR iteration, one eigenvalue at a time
        if (hi == 0) {
            ev.push_back(H(0, 0));
            break;
        }
        int it = 0;
        for (; it < 10000; ++it) {
            double low = 0;
            for (i64 j = 0; j < hi; ++j) low += std::abs(H(hi, j));
            if (low < 1e-14 * (std::abs(H(hi, hi)) + 1e-300) || low < 1e-300) break;
            // Wilkinson's shift: the eigenvalue of the last 2 x 2 block closest to the corner.
            const C a = H(hi - 1, hi - 1), b = H(hi - 1, hi), c = H(hi, hi - 1), d = H(hi, hi);
            const C tr = a + d, disc = std::sqrt(tr * tr - 4.0 * (a * d - b * c));
            const C r1 = (tr + disc) / 2.0, r2 = (tr - disc) / 2.0;
            C mu = std::abs(r1 - d) < std::abs(r2 - d) ? r1 : r2;
            if (it % 30 == 29) mu += low;
            const i64 m = hi + 1;
            for (i64 i = 0; i < m; ++i) H(i, i) -= mu;
            // QR by modified Gram-Schmidt, then H = R Q + mu I.
            std::vector<C> q(static_cast<std::size_t>(m * m)), r(static_cast<std::size_t>(m * m));
            for (i64 j = 0; j < m; ++j) {
                std::vector<C> v(static_cast<std::size_t>(m));
                for (i64 i = 0; i < m; ++i) v[i] = H(i, j);
                for (int pass = 0; pass < 2; ++pass)
                    for (i64 k = 0; k < j; ++k) {
                        C s = 0;
                        for (i64 i = 0; i < m; ++i) s += std::conj(q[i * m + k]) * v[i];
                        r[k * m + j] += s;
                        for (i64 i = 0; i < m; ++i) v[i] -= s * q[i * m + k];
                    }
                double len = 0;
                for (const C x : v) len += std::norm(x);
                len = std::sqrt(len);
                r[j * m + j] = len;
                for (i64 i = 0; i < m; ++i) q[i * m + j] = len > 0 ? v[i] / len : C(i == j ? 1 : 0);
            }
            for (i64 i = 0; i < m; ++i)
                for (i64 j = 0; j < m; ++j) {
                    C s = 0;
                    for (i64 k = i; k < m; ++k) s += r[i * m + k] * q[k * m + j];
                    H(i, j) = s + (i == j ? mu : C(0));
                }
        }
        ev.push_back(H(hi, hi));
        --hi;
    }
    std::stable_sort(ev.begin(), ev.end(), [](C a, C b) { return std::abs(a) > std::abs(b); });
    return ev;
}

ArrD lstsq(const ArrD& A, const ArrD& B) {
    const QR f = qr(A);
    return solve(f.R, matmul(f.Q.t(), B));
}

ArrD polyfit(const ArrD& x, const ArrD& y, int deg) {
    ArrD A({x.size(), deg + 1});
    for (i64 i = 0; i < x.size(); ++i)
        for (int k = 0; k <= deg; ++k) A(i, k) = std::pow(x[i], deg - k);
    return lstsq(A, y);
}

}  // namespace lab
