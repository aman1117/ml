#pragma once
/// @file
/// Eval metrics from scratch: what number do you compute for ONE example, and how do you turn many
/// examples into one score? (README sections 5 and 8-11.)
///
///   answer matching   exact match, SQuAD-normalized exact match, token-level F1
///   sampling          the unbiased pass@k estimator (Chen et al. 2021) and pass^k
///   likelihood        perplexity, bits per character, bits per byte from log-probs
///   calibration       ECE (equal-width and equal-mass bins), reliability-diagram data, Brier
///                     score, temperature scaling with a hand-derived gradient
///   agreement         raw agreement and Cohen's kappa (judge vs human, human vs human)
///   error bars        the standard error of an accuracy, and the Wilson interval
///
/// metrics_check.cpp verifies each function against brute force, simulation, or known values.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/dict.hpp"
#include "common/nd.hpp"
#include "common/stats.hpp"
#include "common/text.hpp"

namespace evals {

using namespace lab;

inline double sum(const std::vector<double>& x) { return pairwise_sum(x.data(), static_cast<i64>(x.size())); }
inline double mean(const std::vector<double>& x) { return sum(x) / static_cast<double>(x.size()); }
/// Position of the largest value (the first one, if there are several).
inline i64 argmax(const std::vector<double>& x) { return std::max_element(x.begin(), x.end()) - x.begin(); }

struct Interval {
    double lo, hi;
};

// ---------------------------------------------------------------- answer matching (SQuAD style)

/// The SQuAD v1.1 normalization: lowercase, drop punctuation, drop the articles a/an/the, collapse
/// whitespace. Same order as the official script.
///
/// remove_articles = false exists because dropping articles is WRONG when the answer itself can be
/// an article: "the" and "a" both normalize to "" and would count as a match (README section 5
/// measures how often that happens).
inline std::string normalize_answer(const std::string& s, bool remove_articles = true) {
    std::string kept;
    for (const char c : lower(s))
        if (!std::ispunct(static_cast<unsigned char>(c))) kept += c;
    std::vector<std::string> words = split(kept);
    if (remove_articles) std::erase_if(words, [](const std::string& w) { return w == "a" || w == "an" || w == "the"; });
    return join(words, " ");
}

/// Strict: the raw strings must be identical (after stripping outer whitespace).
inline double exact_match(const std::string& pred, const std::string& gold) { return strip(pred) == strip(gold); }

inline double normalized_exact_match(const std::string& pred, const std::string& gold, bool remove_articles = true) {
    return normalize_answer(pred, remove_articles) == normalize_answer(gold, remove_articles);
}

/// Bag-of-tokens F1 between normalized answers (the SQuAD definition). Precision = shared / words
/// of pred, recall = shared / words of gold, and a word that occurs twice in both is shared twice.
/// If either side is empty, F1 is 1 when both are empty and 0 otherwise.
inline double token_f1(const std::string& pred, const std::string& gold, bool remove_articles = true) {
    const std::vector<std::string> p = split(normalize_answer(pred, remove_articles));
    const std::vector<std::string> g = split(normalize_answer(gold, remove_articles));
    if (p.empty() || g.empty()) return p == g;
    const Dict<std::string, i64> in_gold = tally(g);
    i64 same = 0;
    for (const auto& [word, n] : tally(p)) same += std::min(n, in_gold.get(word));
    if (same == 0) return 0.0;
    const double precision = static_cast<double>(same) / static_cast<double>(p.size());
    const double recall = static_cast<double>(same) / static_cast<double>(g.size());
    return 2 * precision * recall / (precision + recall);
}

/// SQuAD and most QA sets give several acceptable answers: take the best score.
template <class Metric>
double best_over_golds(Metric metric, const std::string& pred, const std::vector<std::string>& golds) {
    double best = 0;
    for (const std::string& gold : golds) best = std::max(best, metric(pred, gold));
    return best;
}

// ---------------------------------------------------------------- pass@k (Chen et al. 2021)

/// Unbiased estimate of P(at least one of k samples is correct), given that c of n >= k samples
/// were correct.
///
///     pass@k = 1 - C(n-c, k) / C(n, k)        (choose k of the n without a correct one)
///            = 1 - prod_{i=n-c+1..n} (1 - k / i)
///
/// The product form never builds huge binomial coefficients, so it is numerically stable for n in
/// the hundreds and more.
inline double pass_at_k(i64 n, i64 c, i64 k) {
    if (k > n) throw std::invalid_argument(f("need n >= k samples (n={}, k={})", n, k));
    if (n - c < k) return 1.0;  // every k-subset contains a correct sample
    double all_wrong = 1.0;
    for (i64 i = n - c + 1; i <= n; ++i) all_wrong *= 1.0 - static_cast<double>(k) / static_cast<double>(i);
    return 1.0 - all_wrong;
}

/// Unbiased estimate of pass^k = P(ALL k samples are correct) = p^k: the reliability metric for
/// agents (tau-bench, Yao et al. 2024; see ../agents/).
///
///     pass^k = C(c, k) / C(n, k) = prod_{i=0..k-1} (c - i) / (n - i)
inline double pass_hat_k(i64 n, i64 c, i64 k) {
    if (k > n) throw std::invalid_argument(f("need n >= k samples (n={}, k={})", n, k));
    if (c < k) return 0.0;
    double all_right = 1.0;
    for (i64 i = 0; i < k; ++i) all_right *= static_cast<double>(c - i) / static_cast<double>(n - i);
    return all_right;
}

/// The textbook formula if you KNEW the per-sample success rate p.
inline double pass_at_k_naive(double per_sample_p, i64 k) {
    return 1.0 - std::pow(1.0 - per_sample_p, static_cast<double>(k));
}

// ---------------------------------------------------------------- likelihood

/// exp(mean negative log-likelihood per token, in nats).
inline double perplexity(double mean_nll_nats) { return std::exp(mean_nll_nats); }

/// Total NLL in nats -> bits (1 bit = ln 2 nats) -> per character.
inline double bits_per_char(double total_nll_nats, i64 n_chars) {
    return total_nll_nats / std::numbers::ln2 / static_cast<double>(n_chars);
}

/// Like bits_per_char but per UTF-8 byte: comparable across tokenizers, because every tokenizer
/// must ultimately explain the same bytes.
inline double bits_per_byte(double total_nll_nats, i64 n_bytes) {
    return total_nll_nats / std::numbers::ln2 / static_cast<double>(n_bytes);
}

/// A per-TOKEN perplexity as bits per byte: total bits = n_tokens · log2(ppl).
inline double token_ppl_to_bpb(double token_ppl, i64 n_tokens, i64 n_bytes) {
    return static_cast<double>(n_tokens) * std::log2(token_ppl) / static_cast<double>(n_bytes);
}

// ---------------------------------------------------------------- calibration (Guo et al. 2017)

/// Equal-WIDTH bins split [0, 1] into intervals of the same length. Equal-MASS bins put the same
/// number of predictions in every bin (their edges are quantiles of the confidences), so no bin is
/// nearly empty: less noisy when confidences pile up near 1.
enum class Binning { equal_width, equal_mass };

inline std::vector<double> bin_edges(const std::vector<double>& conf, int n_bins, Binning binning) {
    std::vector<double> edges = linspace(0.0, 1.0, n_bins + 1).vec();
    if (binning == Binning::equal_mass)
        for (int b = 1; b < n_bins; ++b) edges[b] = percentile(conf, 100 * edges[b]);
    return edges;
}

/// One bar of a reliability diagram. Confidence and accuracy are NaN in an empty bin.
struct Bin {
    double lo, hi;
    i64 count;
    double conf, acc;
};
/// Per bin: its range, how many predictions fall in it, their mean confidence and their accuracy.
/// The diagram plots accuracy against confidence; perfect calibration is the diagonal.
inline std::vector<Bin> reliability_data(const std::vector<double>& conf, const std::vector<double>& correct,
                                         int n_bins = 10, Binning binning = Binning::equal_width) {
    const std::vector<double> edges = bin_edges(conf, n_bins, binning);
    const i64 N = static_cast<i64>(conf.size());
    std::vector<int> which(conf.size());
    if (binning == Binning::equal_mass) {  // by rank, so the bins stay equal even with tied confidences
        const std::vector<i64> order = argsort(conf);
        for (i64 rank = 0; rank < N; ++rank) which[order[rank]] = static_cast<int>(rank * n_bins / N);
    } else {
        for (i64 i = 0; i < N; ++i) {
            const auto above = std::upper_bound(edges.begin(), edges.end(), conf[i]) - edges.begin();
            which[i] = std::clamp(static_cast<int>(above) - 1, 0, n_bins - 1);
        }
    }
    std::vector<std::vector<double>> confs(n_bins), hits(n_bins);
    for (i64 i = 0; i < N; ++i) confs[which[i]].push_back(conf[i]), hits[which[i]].push_back(correct[i]);
    std::vector<Bin> bins;
    for (int b = 0; b < n_bins; ++b)
        bins.push_back({edges[b], edges[b + 1], static_cast<i64>(confs[b].size()), mean(confs[b]), mean(hits[b])});
    return bins;
}

/// Expected calibration error = Σ_bins (n_b / N) · |accuracy_b - confidence_b|.
inline double ece(const std::vector<double>& conf, const std::vector<double>& correct, int n_bins = 10,
                  Binning binning = Binning::equal_width) {
    double total = 0;
    for (const Bin& b : reliability_data(conf, correct, n_bins, binning))
        if (b.count)
            total += static_cast<double>(b.count) / static_cast<double>(conf.size()) * std::fabs(b.acc - b.conf);
    return total;
}

/// Mean over examples of Σ_classes (p_c - onehot_c)². 0 = perfect, 2 = worst.
inline double brier_multiclass(const ArrD& probs, const ArrI& targets) {
    const ArrD miss = probs - one_hot(targets, probs.dim(1));
    return lab::mean(lab::sum(miss * miss, 1));
}

/// Mean of (confidence - correct)² for a yes/no prediction.
inline double brier_binary(const std::vector<double>& conf, const std::vector<double>& correct) {
    std::vector<double> d(conf.size());
    for (std::size_t i = 0; i < conf.size(); ++i) d[i] = (conf[i] - correct[i]) * (conf[i] - correct[i]);
    return mean(d);
}

struct TemperatureNll {
    double nll, slope, curvature;
};
/// Mean NLL of softmax(β z) and its first two derivatives in β = 1/T.
///
///     NLL(β)    = mean_i [ -β z_i,y + logsumexp(β z_i) ]
///     dNLL/dβ   = mean_i [ -z_i,y + E_p[z_i] ]           (p = softmax(β z_i))
///     d²NLL/dβ² = mean_i [ Var_p[z_i] ]  >= 0            convex in β: there is one minimum
///
/// logits: (N, V), targets: one class per row.
inline TemperatureNll temperature_nll(const ArrD& logits, const ArrI& targets, double beta) {
    const i64 N = logits.dim(0), V = logits.dim(1);
    std::vector<double> nll(N), slope(N), curvature(N), e(V), pz(V), pzz(V);
    for (i64 i = 0; i < N; ++i) {
        const double* z = logits.data() + i * V;
        const double top = *std::max_element(z, z + V) * beta;
        for (i64 c = 0; c < V; ++c) e[c] = std::exp(z[c] * beta - top);
        const double total = sum(e);
        for (i64 c = 0; c < V; ++c) pz[c] = e[c] / total * z[c], pzz[c] = pz[c] * z[c];
        const double zy = z[targets[i]], ez = sum(pz);
        nll[i] = -beta * zy + (top + std::log(total));
        slope[i] = -zy + ez;
        curvature[i] = sum(pzz) - ez * ez;  // E[z²] - E[z]²
    }
    return {mean(nll), mean(slope), mean(curvature)};
}

/// Temperature scaling (Guo et al. 2017): one scalar T, fit on held-out data by minimizing the NLL.
/// It changes confidences but never the argmax, so accuracy is unchanged. Newton's method on
/// β = 1/T: step = slope / curvature.
inline double fit_temperature(const ArrD& logits, const ArrI& targets, int iters = 50) {
    const double smallest = 1e-3;  // β must stay positive
    double beta = 1.0;
    for (int i = 0; i < iters; ++i) {
        const TemperatureNll at = temperature_nll(logits, targets, beta);
        double step = at.slope / std::max(at.curvature, 1e-12);
        // One minimum does not mean that a full step cannot jump over it. If it lands higher than
        // it started, go only half as far.
        while (std::fabs(step) > 1e-10 &&
               temperature_nll(logits, targets, std::max(beta - step, smallest)).nll > at.nll)
            step /= 2;
        beta = std::max(beta - step, smallest);
        if (std::fabs(step) < 1e-10) break;
    }
    return 1.0 / beta;
}

// ---------------------------------------------------------------- agreement between two raters

/// Fraction of items on which the two raters say the same.
template <class C>
double raw_agreement(const C& a, const C& b) {
    i64 same = 0;
    for (std::size_t i = 0; i < a.size(); ++i) same += a[i] == b[i];
    return static_cast<double>(same) / static_cast<double>(a.size());
}

/// kappa = (p_o - p_e) / (1 - p_e): agreement beyond what two raters with the same label
/// frequencies would reach by chance. 1 = perfect, 0 = chance.
template <class C>
double cohens_kappa(const C& a, const C& b) {
    using Label = typename C::value_type;
    const double n = static_cast<double>(a.size());
    const Dict<Label, i64> in_a = tally(a), in_b = tally(b);
    double p_e = 0;
    for (const auto& [label, count] : in_a)
        p_e += static_cast<double>(count) / n * (static_cast<double>(in_b.get(label)) / n);
    const double p_o = raw_agreement(a, b);
    if (p_e == 1.0) return p_o == 1.0 ? 1.0 : 0.0;
    return (p_o - p_e) / (1.0 - p_e);
}

// ---------------------------------------------------------------- error bars for an accuracy

/// Standard error of a mean of n independent 0/1 scores: sqrt(p(1-p)/n).
inline double accuracy_se(double p, i64 n) { return std::sqrt(p * (1.0 - p) / static_cast<double>(n)); }

/// Interval for k right out of n. Better than p ± z·SE when p is near 0 or 1 or n is small: it
/// never leaves [0, 1], and it is not zero wide when all answers are right (or all wrong).
inline Interval wilson_interval(double k, double n, double z = 1.959964) {
    const double p = k / n, denom = 1 + z * z / n;
    const double center = (p + z * z / (2 * n)) / denom;
    const double half = z * std::sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom;
    return {center - half, center + half};
}

}  // namespace evals
