#pragma once
/// @file
/// Dense linear algebra for small matrices, written for clarity: solving, factorising, and the
/// singular value decomposition. The math repo's `eigen_svd/` module explains what they compute, and
/// derives power iteration and least squares.

#include <complex>
#include <vector>

#include "common/nd.hpp"

namespace lab {

/// Solve A X = B by Gaussian elimination with partial pivoting. Throws if A is singular.
ArrD solve(ArrD A, ArrD B);
ArrD inverse(const ArrD& A);
double det(ArrD A);

/// A = Q R with orthonormal columns in Q and upper-triangular R (Householder reflections).
struct QR {
    ArrD Q, R;
};
QR qr(const ArrD& A);

/// A = U diag(S) Vt, singular values in decreasing order (one-sided Jacobi rotations).
struct SVD {
    ArrD U, S, Vt;
};
SVD svd(const ArrD& A);
/// Number of singular values above tol (default: the usual max(n, m) * eps * largest).
i64 matrix_rank(const ArrD& A, double tol = -1);

/// Eigenvalues (increasing) and eigenvectors (columns) of a symmetric matrix (Jacobi rotations).
struct Eigen {
    ArrD values, vectors;
};
Eigen eigh(const ArrD& A);
/// Eigenvalues of any square matrix (QR iteration with shifts), largest modulus first.
std::vector<std::complex<double>> eigvals(const ArrD& A);

/// The X that minimises |A X - B|^2.
ArrD lstsq(const ArrD& A, const ArrD& B);
/// Coefficients c[0] x^deg + ... + c[deg] of the least-squares polynomial.
ArrD polyfit(const ArrD& x, const ArrD& y, int deg);

}  // namespace lab
