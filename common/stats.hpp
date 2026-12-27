#pragma once
/// @file
/// Summary statistics over anything you can iterate: std::vector<double>, Array<double>, ...

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

namespace lab {

template <class C> std::vector<double> to_vec(const C& c) {
    std::vector<double> v;
    v.reserve(static_cast<std::size_t>(std::distance(std::begin(c), std::end(c))));
    for (const auto& x : c) v.push_back(static_cast<double>(x));
    return v;
}
inline std::vector<double> to_vec(std::initializer_list<double> c) { return c; }

/// Correctly rounded sum (Shewchuk, 1997): keeps every lost low-order bit in a list of partials.
template <class C> double fsum(const C& c) {
    std::vector<double> p;
    for (const auto& item : c) {
        double x = static_cast<double>(item);
        std::size_t i = 0;
        for (double y : p) {
            if (std::fabs(x) < std::fabs(y)) std::swap(x, y);
            const double hi = x + y, lo = y - (hi - x);
            if (lo != 0) p[i++] = lo;
            x = hi;
        }
        p.resize(i);
        p.push_back(x);
    }
    double hi = 0, lo = 0;
    std::size_t n = p.size();
    if (n > 0) {
        hi = p[--n];
        while (n > 0) {
            const double x = hi, y = p[--n];
            hi = x + y;
            lo = y - (hi - x);
            if (lo != 0) break;
        }
        if (n > 0 && ((lo < 0 && p[n - 1] < 0) || (lo > 0 && p[n - 1] > 0))) {  // round half to even
            const double y = lo * 2, x = hi + y;
            if (y == x - hi) hi = x;
        }
    }
    return hi;
}

/// Plain left-to-right total.
template <class C> double total(const C& c) {
    double s = 0;
    for (const auto& x : c) s += static_cast<double>(x);
    return s;
}
template <class C> double average(const C& c) {
    const auto n = std::distance(std::begin(c), std::end(c));
    return n ? total(c) / static_cast<double>(n) : std::numeric_limits<double>::quiet_NaN();
}
/// Average squared distance from the mean; ddof = 1 divides by n - 1 (unbiased for a sample).
template <class C> double variance(const C& c, int ddof = 0) {
    const double m = average(c);
    double s = 0;
    std::int64_t n = 0;
    for (const auto& x : c) s += (static_cast<double>(x) - m) * (static_cast<double>(x) - m), ++n;
    return n > ddof ? s / static_cast<double>(n - ddof) : std::numeric_limits<double>::quiet_NaN();
}
template <class C> double std_dev(const C& c, int ddof = 0) { return std::sqrt(variance(c, ddof)); }

/// The value below which q percent of the sorted data lie, interpolating between neighbours.
/// `sorted` must already be in increasing order.
inline double percentile_sorted(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return std::numeric_limits<double>::quiet_NaN();
    const double pos = static_cast<double>(sorted.size() - 1) * q / 100;
    const auto lo = static_cast<std::size_t>(pos);
    const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - static_cast<double>(lo));
}
template <class C> double percentile(const C& c, double q) {
    std::vector<double> v = to_vec(c);
    std::sort(v.begin(), v.end());
    return percentile_sorted(v, q);
}
template <class C> double median(const C& c) { return percentile(c, 50); }

template <class A, class B> double covariance(const A& a, const B& b, int ddof = 0) {
    const std::vector<double> x = to_vec(a), y = to_vec(b);
    const double mx = average(x), my = average(y);
    double s = 0;
    for (std::size_t i = 0; i < x.size(); ++i) s += (x[i] - mx) * (y[i] - my);
    return s / static_cast<double>(static_cast<std::int64_t>(x.size()) - ddof);
}
/// Pearson correlation, in [-1, 1].
template <class A, class B> double correlation(const A& a, const B& b) {
    return covariance(a, b) / (std_dev(a) * std_dev(b));
}

/// Standard normal CDF and its inverse.
inline double normal_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
double normal_quantile(double p);
/// P(X > x) for a chi-square variable with k degrees of freedom.
double chi2_sf(double x, double k);
/// Regularised incomplete gamma P(a, x) and beta I_x(a, b).
double gamma_p(double a, double x);
double beta_inc(double a, double b, double x);
/// Two-sided p-value of Student's t with `dof` degrees of freedom.
double t_two_sided(double t, double dof);

/// Counts of values in equal-width bins over [lo, hi] (the last bin includes hi).
struct Histogram {
    std::vector<double> edges;
    std::vector<double> counts;
};
Histogram histogram(const std::vector<double>& v, int bins, double lo, double hi);

/// Number of k-element subsets of n things, as a double (exact while it fits in 53 bits).
double choose(double n, double k);
double log_factorial(double n);

}  // namespace lab
