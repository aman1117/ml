#pragma once
/// @file
/// Statistics for evals from scratch: how sure are you that the number is real?
/// (README sections 6-7; Miller 2024, "Adding Error Bars to Evals".)
///
///   error bars        standard error, percentile bootstrap CI (Efron & Tibshirani), clustered
///                     standard errors and the cluster bootstrap when questions come in groups
///                     (passages, documents, conversations)
///   A vs B            paired bootstrap CI of the difference, paired permutation (sign-flip) test,
///                     McNemar's test for 0/1 scores, and the unpaired tests you should NOT use
///                     when both models saw the same questions (two-proportion z-test, unpaired
///                     permutation)
///   planning          minimum detectable effect and required sample size for a given accuracy,
///                     significance level and power (paired and not)
///   many comparisons  Bonferroni and Holm corrections

#include <functional>
#include <map>
#include <optional>

#include "common/random.hpp"
#include "evals/metrics.hpp"

namespace evals {

/// The standard-normal quantile, e.g. z_of(0.975) = 1.96.
inline double z_of(double p) { return normal_quantile(p); }

// ---------------------------------------------------------------- error bars for one model

/// Standard deviation: divide by n - 1 (ddof = 1) for a sample, by n (ddof = 0) for a whole
/// population.
inline double std_of(const std::vector<double>& x, int ddof = 0) {
    const double m = mean(x);
    std::vector<double> squares;
    for (const double v : x) squares.push_back((v - m) * (v - m));
    return std::sqrt(sum(squares) / static_cast<double>(static_cast<i64>(x.size()) - ddof));
}

/// Standard error of the mean, SE = s / sqrt(n).
inline double mean_se(const std::vector<double>& x) {
    return x.size() > 1 ? std_of(x, 1) / std::sqrt(static_cast<double>(x.size())) : std::nan("");
}

/// mean ± z_{1-alpha/2} · SE: what Miller 2024 recommends reporting by default.
inline Interval clt_ci(const std::vector<double>& x, double alpha = 0.05) {
    const double m = mean(x), half = z_of(1 - alpha / 2) * mean_se(x);
    return {m - half, m + half};
}

using Statistic = std::function<double(const std::vector<double>&)>;

/// Resample the n examples WITH replacement n_boot times; return the statistic of every resample.
inline std::vector<double> bootstrap_stats(const std::vector<double>& x, i64 n_boot = 10000, u64 seed = 0,
                                           const Statistic& stat = mean) {
    Generator rng(seed);
    std::vector<double> stats, resample(x.size());
    for (i64 b = 0; b < n_boot; ++b) {
        for (double& r : resample) r = x[rng.integers(static_cast<i64>(x.size()))];
        stats.push_back(stat(resample));
    }
    return stats;
}

struct Bootstrap {
    double lo, hi;
    std::vector<double> stats;  ///< the statistic of every resample
};
inline Bootstrap percentile_interval(std::vector<double> stats, double alpha = 0.05) {
    return {percentile(stats, 100 * (alpha / 2)), percentile(stats, 100 * (1 - alpha / 2)), std::move(stats)};
}
/// Percentile bootstrap: the alpha/2 and 1-alpha/2 quantiles of the resampled statistic. Works for
/// any statistic (median, F1, ratio of sums), no formula needed.
inline Bootstrap bootstrap_ci(const std::vector<double>& x, i64 n_boot = 10000, double alpha = 0.05, u64 seed = 0,
                              const Statistic& stat = mean) {
    return percentile_interval(bootstrap_stats(x, n_boot, seed, stat), alpha);
}

/// Bootstrap that resamples whole CLUSTERS (passages, documents, conversations) with replacement
/// and keeps all of each cluster's examples together. The mean is a ratio (sum of scores / number
/// of examples) because clusters differ in size.
inline std::vector<double> cluster_bootstrap_stats(const std::vector<double>& x, const std::vector<i64>& clusters,
                                                   i64 n_boot = 10000, u64 seed = 0) {
    std::map<i64, std::pair<double, double>> by_cluster;  // sum of scores, number of examples
    for (std::size_t i = 0; i < x.size(); ++i)
        by_cluster[clusters[i]].first += x[i], by_cluster[clusters[i]].second += 1;
    std::vector<std::pair<double, double>> groups;
    for (const auto& [id, group] : by_cluster) groups.push_back(group);
    Generator rng(seed);
    std::vector<double> stats;
    for (i64 b = 0; b < n_boot; ++b) {
        double total = 0, count = 0;
        for (std::size_t k = 0; k < groups.size(); ++k) {
            const auto& [score, size] = groups[rng.integers(static_cast<i64>(groups.size()))];
            total += score, count += size;
        }
        stats.push_back(total / count);
    }
    return stats;
}

/// Cluster-robust SE of the mean (Miller 2024, eq. 4): questions that share a passage / document /
/// task are correlated, so they carry less information than independent ones. Sum the deviations
/// INSIDE each cluster first:
///
///     SE_clustered = sqrt( Σ_c ( Σ_{i in c} (x_i - x̄) )² ) / n
///
/// With one example per cluster this is the usual SE (population form, ddof = 0). The cross terms
/// (x_i - x̄)(x_j - x̄) for i != j in the same cluster are what make it bigger when cluster members
/// fail or succeed together.
inline double clustered_se(const std::vector<double>& x, const std::vector<i64>& clusters) {
    const double m = mean(x);
    Dict<i64, double> sums;
    for (std::size_t i = 0; i < x.size(); ++i) sums[clusters[i]] += x[i] - m;
    double total = 0;
    for (const auto& [id, s] : sums) total += s * s;
    return std::sqrt(total) / static_cast<double>(x.size());
}

// ---------------------------------------------------------------- two models on the SAME examples

/// b - a, example by example.
inline std::vector<double> differences(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> d(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) d[i] = b[i] - a[i];
    return d;
}

struct PairedBootstrap {
    double diff, lo, hi;
    std::vector<double> stats;
};
/// CI of mean(b - a), resampling EXAMPLES (both models' scores move together, so the per-question
/// difficulty cancels).
inline PairedBootstrap paired_bootstrap(const std::vector<double>& a, const std::vector<double>& b, i64 n_boot = 10000,
                                        double alpha = 0.05, u64 seed = 0) {
    const std::vector<double> d = differences(a, b);
    Bootstrap boot = bootstrap_ci(d, n_boot, alpha, seed);
    return {mean(d), boot.lo, boot.hi, std::move(boot.stats)};
}

/// Two-sided sign-flip test. Under H0 "A and B are exchangeable", the label of each pair is
/// arbitrary, so every per-example difference d_i could have had either sign. p = fraction of
/// random sign patterns whose |mean| is at least the observed one (with the +1 correction, so that
/// p is never exactly 0).
inline double paired_permutation_test(const std::vector<double>& a, const std::vector<double>& b, i64 n_perm = 10000,
                                      u64 seed = 0) {
    const std::vector<double> d = differences(a, b);
    const double observed = std::fabs(mean(d));
    Generator rng(seed);
    std::vector<double> flipped(d.size());
    i64 hits = 0;
    for (i64 k = 0; k < n_perm; ++k) {
        for (std::size_t i = 0; i < d.size(); ++i) flipped[i] = rng.integers(2) ? d[i] : -d[i];
        hits += std::fabs(mean(flipped)) >= observed - 1e-12;
    }
    return static_cast<double>(hits + 1) / static_cast<double>(n_perm + 1);
}

/// Shuffle the A/B labels across ALL 2n scores, ignoring which question each came from. Valid but
/// wasteful when the scores are paired (README section 7).
inline double unpaired_permutation_test(const std::vector<double>& a, const std::vector<double>& b, i64 n_perm = 10000,
                                        u64 seed = 0) {
    const double observed = std::fabs(mean(b) - mean(a));
    std::vector<double> pooled = a;
    pooled.insert(pooled.end(), b.begin(), b.end());
    Generator rng(seed);
    i64 hits = 0;
    for (i64 k = 0; k < n_perm; ++k) {
        std::vector<double> p = pooled;
        rng.shuffle(p);
        const auto cut = p.begin() + static_cast<i64>(a.size());
        hits += std::fabs(mean({cut, p.end()}) - mean({p.begin(), cut})) >= observed - 1e-12;
    }
    return static_cast<double>(hits + 1) / static_cast<double>(n_perm + 1);
}

/// The classic unpaired test for two accuracies (pooled variance), two-sided p-value.
inline double two_proportion_ztest(const std::vector<double>& a, const std::vector<double>& b) {
    const double na = static_cast<double>(a.size()), nb = static_cast<double>(b.size());
    const double p = (sum(a) + sum(b)) / (na + nb);
    const double se = std::sqrt(p * (1 - p) * (1 / na + 1 / nb));
    if (se == 0) return 1.0;
    const double z = (mean(b) - mean(a)) / se;
    return std::erfc(std::fabs(z) / std::numbers::sqrt2);  // 2 · P(Z > |z|), exact also for tiny values
}

/// P(X <= k) for X ~ Binomial(n, p), summed in log space so that n can be large.
inline double binomial_cdf(i64 k, i64 n, double p = 0.5) {
    if (k < 0) return 0.0;
    std::vector<double> logs;
    for (i64 i = 0; i <= k; ++i)
        logs.push_back(log_factorial(static_cast<double>(n)) - log_factorial(static_cast<double>(i)) -
                       log_factorial(static_cast<double>(n - i)) + static_cast<double>(i) * std::log(p) +
                       static_cast<double>(n - i) * std::log(1 - p));
    const double top = *std::max_element(logs.begin(), logs.end());
    double s = 0;
    for (const double v : logs) s += std::exp(v - top);
    return std::min(1.0, std::exp(top) * s);
}

/// McNemar's test for paired 0/1 outcomes. Only the DISCORDANT pairs matter:
///     b = A right, B wrong        c = A wrong, B right
/// Under H0 each discordant pair is a fair coin, so b ~ Binomial(b + c, 1/2).
/// exact:      p = 2 · P(X <= min(b, c))                   (capped at 1)
/// otherwise:  chi² = (|b - c| - 1)² / (b + c) with 1 degree of freedom (continuity-corrected).
inline double mcnemar(i64 b, i64 c, bool exact = true) {
    const i64 n = b + c;
    if (n == 0) return 1.0;
    if (exact) return std::min(1.0, 2 * binomial_cdf(std::min(b, c), n));
    const double gap = static_cast<double>(std::abs(b - c)) - 1, chi2 = gap * gap / static_cast<double>(n);
    return std::erfc(std::sqrt(chi2 / 2));  // P(X > chi²) for one degree of freedom
}

/// How often two 0/1 scores agree and disagree.
struct PairTable {
    i64 both = 0, a_only = 0, b_only = 0, neither = 0;
    bool operator==(const PairTable&) const = default;
};
inline PairTable mcnemar_table(const std::vector<double>& a, const std::vector<double>& b) {
    PairTable t;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const bool a_right = a[i] > 0.5, b_right = b[i] > 0.5;
        if (a_right && b_right) ++t.both;
        else if (a_right) ++t.a_only;
        else if (b_right) ++t.b_only;
        else ++t.neither;
    }
    return t;
}

// ---------------------------------------------------------------- planning: how many examples?

/// Smallest accuracy difference an UNPAIRED test detects with the given power, with n examples per
/// model at accuracy ≈ p:  (z_a + z_b) · sqrt(2 p (1-p) / n).
inline double mde_unpaired(i64 n, double p, double alpha = 0.05, double power = 0.8) {
    return (z_of(1 - alpha / 2) + z_of(power)) * std::sqrt(2 * p * (1 - p) / static_cast<double>(n));
}

/// Same for a PAIRED test: only the spread of the per-question differences matters. For 0/1 scores,
/// sd_diff² ≈ discordant rate (fraction of questions on which the models disagree), usually far
/// below 2p(1-p).
inline double mde_paired(i64 n, double sd_diff, double alpha = 0.05, double power = 0.8) {
    return (z_of(1 - alpha / 2) + z_of(power)) * sd_diff / std::sqrt(static_cast<double>(n));
}

/// Examples per model for a two-proportion z-test to detect p1 vs p2 (Fleiss).
inline i64 required_n_unpaired(double p1, double p2, double alpha = 0.05, double power = 0.8) {
    const double pbar = (p1 + p2) / 2;
    const double num =
        z_of(1 - alpha / 2) * std::sqrt(2 * pbar * (1 - pbar)) + z_of(power) * std::sqrt(p1 * (1 - p1) + p2 * (1 - p2));
    return static_cast<i64>(std::ceil(num * num / ((p1 - p2) * (p1 - p2))));
}

/// Examples (shared by both models) for McNemar to detect an accuracy gain delta when a fraction
/// `discordant` of the questions get different outcomes (Connor 1987):
///     n = (z_a sqrt(ψ) + z_b sqrt(ψ - δ²))² / δ²
inline i64 required_n_paired(double delta, double discordant, double alpha = 0.05, double power = 0.8) {
    const double num = z_of(1 - alpha / 2) * std::sqrt(discordant) +
                       z_of(power) * std::sqrt(std::max(discordant - delta * delta, 1e-12));
    return static_cast<i64>(std::ceil(num * num / (delta * delta)));
}

// ---------------------------------------------------------------- many comparisons

/// Reject p_i if p_i < alpha / m. Controls the chance of ANY false alarm.
inline std::vector<bool> bonferroni(const std::vector<double>& pvals, double alpha = 0.05) {
    std::vector<bool> reject;
    for (const double p : pvals) reject.push_back(p < alpha / static_cast<double>(pvals.size()));
    return reject;
}

/// Holm (1979) step-down: sort the p-values, compare the i-th smallest (i = 0, 1, ...) with
/// alpha / (m - i), stop at the first failure. Same guarantee as Bonferroni, never less powerful.
inline std::vector<bool> holm(const std::vector<double>& pvals, double alpha = 0.05) {
    const std::vector<i64> order = argsort(pvals);
    std::vector<bool> reject(pvals.size(), false);
    for (std::size_t rank = 0; rank < order.size(); ++rank) {
        if (pvals[order[rank]] >= alpha / static_cast<double>(pvals.size() - rank)) break;
        reject[order[rank]] = true;
    }
    return reject;
}

// ---------------------------------------------------------------- the whole comparison

inline double correlation_of(const std::vector<double>& a, const std::vector<double>& b) {
    return std_of(a) > 0 && std_of(b) > 0 ? correlation(a, b) : 0.0;
}

/// Are all scores 0 or 1?
inline bool is_binary(const std::vector<double>& x) {
    return std::all_of(x.begin(), x.end(), [](double v) { return v == 0.0 || v == 1.0; });
}

struct Comparison {
    i64 n = 0;
    double mean_a = 0, mean_b = 0;
    double diff = 0;  ///< mean of b - a
    Interval ci{};    ///< of diff, from the paired bootstrap
    double se_paired = 0, se_unpaired = 0;
    double corr = 0;  ///< correlation of the two models' scores
    std::string test;
    double p = 1, p_unpaired = 1;
    std::optional<PairTable> table;  ///< for 0/1 scores
};
/// Everything the regression gate needs about B - A on the same examples. Scores that are all 0 or 1
/// get McNemar's test, other scores the paired permutation test.
inline Comparison compare_paired(const std::vector<double>& a, const std::vector<double>& b, double alpha = 0.05,
                                 i64 n_boot = 10000, u64 seed = 0) {
    const PairedBootstrap boot = paired_bootstrap(a, b, n_boot, alpha, seed);
    Comparison r;
    r.n = static_cast<i64>(a.size());
    r.mean_a = mean(a), r.mean_b = mean(b), r.diff = boot.diff;
    r.ci = {boot.lo, boot.hi};
    r.se_paired = mean_se(differences(a, b)), r.se_unpaired = std::hypot(mean_se(a), mean_se(b));
    r.corr = correlation_of(a, b);
    if (is_binary(a) && is_binary(b)) {
        r.table = mcnemar_table(a, b);
        r.test = "McNemar (exact)", r.p = mcnemar(r.table->a_only, r.table->b_only);
        r.p_unpaired = two_proportion_ztest(a, b);
    } else {
        r.test = "paired permutation", r.p = paired_permutation_test(a, b, 10000, seed);
        r.p_unpaired = unpaired_permutation_test(a, b, 2000, seed);
    }
    return r;
}

}  // namespace evals
