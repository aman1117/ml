#include "common/stats.hpp"

#include <stdexcept>

namespace lab {

double normal_quantile(double p) {
    if (p <= 0) return -std::numeric_limits<double>::infinity();
    if (p >= 1) return std::numeric_limits<double>::infinity();
    // Start from Acklam's rational approximation (error < 1.2e-9), then polish with Halley's method.
    static constexpr double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                                   1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static constexpr double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                   6.680131188771972e+01, -1.328068155288572e+01};
    static constexpr double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                   -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                   3.754408661907416e+00};
    double x;
    if (p < 0.02425 || p > 1 - 0.02425) {
        const double q = std::sqrt(-2 * std::log(std::min(p, 1 - p)));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        if (p > 0.5) x = -x;
    } else {
        const double q = p - 0.5, r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    }
    for (int i = 0; i < 2; ++i) {
        const double e = normal_cdf(x) - p;
        const double u = e * std::sqrt(2 * 3.14159265358979323846) * std::exp(x * x / 2);
        x -= u / (1 + x * u / 2);
    }
    return x;
}

double gamma_p(double a, double x) {
    if (x <= 0) return 0;
    const double front = std::exp(-x + a * std::log(x) - std::lgamma(a));
    if (x < a + 1) {  // power series
        double term = 1 / a, s = term;
        for (int n = 1; n < 10000 && std::fabs(term) > 1e-17 * std::fabs(s); ++n) term *= x / (a + n), s += term;
        return s * front;
    }
    double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;  // continued fraction (Lentz)
    for (int i = 1; i < 10000; ++i) {
        const double an = -i * (i - a);
        b += 2;
        d = 1 / (an * d + b == 0 ? 1e-300 : an * d + b);
        c = b + an / c == 0 ? 1e-300 : b + an / c;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1) < 1e-16) break;
    }
    return 1 - front * h;
}

double chi2_sf(double x, double k) { return x <= 0 ? 1.0 : 1 - gamma_p(k / 2, x / 2); }

double beta_inc(double a, double b, double x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    if (x > (a + 1) / (a + b + 2)) return 1 - beta_inc(b, a, 1 - x);
    const double front = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log1p(-x));
    double c = 1, d = 1 - (a + b) * x / (a + 1);
    d = 1 / (d == 0 ? 1e-300 : d);
    double h = d;
    for (int m = 1; m < 10000; ++m) {
        double num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
        d = 1 + num * d, c = 1 + num / c;
        d = 1 / (d == 0 ? 1e-300 : d), c = c == 0 ? 1e-300 : c;
        h *= d * c;
        num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
        d = 1 + num * d, c = 1 + num / c;
        d = 1 / (d == 0 ? 1e-300 : d), c = c == 0 ? 1e-300 : c;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1) < 1e-16) break;
    }
    return front * h / a;
}

double t_two_sided(double t, double dof) { return beta_inc(dof / 2, 0.5, dof / (dof + t * t)); }

Histogram histogram(const std::vector<double>& v, int bins, double lo, double hi) {
    Histogram h;
    for (int i = 0; i <= bins; ++i) h.edges.push_back(lo + (hi - lo) * i / bins);
    h.counts.assign(static_cast<std::size_t>(bins), 0);
    for (const double x : v) {
        if (x < lo || x > hi || std::isnan(x)) continue;
        int k = std::min(bins - 1, static_cast<int>((x - lo) / (hi - lo) * bins));
        if (x < h.edges[k]) --k;
        else if (k + 1 < bins && x >= h.edges[k + 1]) ++k;
        h.counts[k] += 1;
    }
    return h;
}

double choose(double n, double k) {
    if (k < 0 || k > n) return 0;
    k = std::min(k, n - k);
    double r = 1;
    for (double i = 1; i <= k; ++i) r = r * (n - k + i) / i;
    return r < 9007199254740992.0 ? std::nearbyint(r) : r;
}

double log_factorial(double n) { return std::lgamma(n + 1); }

}  // namespace lab
