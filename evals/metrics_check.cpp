/// Metrics check: every metric and statistical test in metrics.hpp and eval_stats.hpp against an
/// independent answer (brute force, simulation, or a known value). If a formula is wrong, a check
/// fails. Try it: break a line (e.g. start the loop of pass_at_k at n - c instead of n - c + 1, or
/// make clustered_se ignore the clusters) and run it again.
///
///     EM / F1              hand-computed SQuAD cases, including the article trap
///     pass@k, pass^k       == enumerating every k-subset of n samples (small n), == Monte Carlo,
///                          and stable where C(n, k) is too large for a double
///     likelihood           nats -> bits -> per char / per byte / per token conversions
///     calibration          ECE of a perfectly calibrated simulator ≈ 0, of an overconfident one ≈
///                          its gap; equal-mass bins are equal; Brier on known values;
///                          temperature-scaling derivatives vs finite differences, and the fit
///                          recovers a known T, also where plain Newton steps fail
///     agreement            Cohen's kappa on textbook tables
///     bootstrap            95% CIs cover the true accuracy ≈ 95% of the time
///     permutation test     p-values uniform under H0 (KS distance), small under an effect, and
///                          equal to exact enumeration for small n
///     McNemar              exact binomial and chi² p-values on known tables
///     clustered SE         == plain SE for singleton clusters; matches the true spread of the mean
///                          on simulated clustered data
///     sample size          a test run at the computed n has ≈ the promised power
///
///     ./run evals/metrics_check
#include <bit>

#include "common/check.hpp"
#include "evals/eval_stats.hpp"

using namespace evals;

int n_checks = 0, n_passed = 0;

void check(const std::string& name, bool ok, const std::string& detail = "") {
    ++n_checks, n_passed += ok;
    print("  {:62} {:32} {}", name, detail, ok ? "OK" : "FAIL");
}
bool close(double a, double b, double tol = 1e-9) { return std::fabs(a - b) <= tol; }

/// n zeros and ones, where a one has probability p.
std::vector<double> coin_flips(Generator& rng, i64 n, double p) {
    std::vector<double> x(static_cast<std::size_t>(n));
    for (double& v : x) v = rng.random() < p;
    return x;
}
/// 1 where a random number falls below the claimed confidence (minus a shift).
std::vector<double> outcomes(Generator& rng, const std::vector<double>& conf, double shift = 0) {
    std::vector<double> right;
    for (const double c : conf) right.push_back(rng.random() < c - shift);
    return right;
}

// ---------------------------------------------------------------- answer matching

void check_matching() {
    print("Answer matching (SQuAD definitions)");
    check("normalized EM: 'The Cat!' == 'cat'", normalized_exact_match("The Cat!", "cat") == 1.0);
    check("strict EM: 'The Cat!' != 'cat'", exact_match("The Cat!", "cat") == 0.0);
    double f1 = token_f1("the cat sat", "a cat sat on the mat");  // 2 shared; P = 2/2, R = 2/4
    check("F1('the cat sat', 'a cat sat on the mat') = 2/3", close(f1, 2 / 3.), f("{:.4f}", f1));
    f1 = token_f1("honey honey bread", "honey bread bread");  // shared: one honey, one bread
    check("F1 counts multiplicities: 2 shared of 3 and 3 -> 2/3", close(f1, 2 / 3.), f("{:.4f}", f1));
    check("article trap: 'the' vs 'a' match after SQuAD normalization",
          normalized_exact_match("the", "a") == 1.0 && normalized_exact_match("the", "a", false) == 0.0);
    check("F1 of two empty answers is 1, empty vs non-empty is 0",
          token_f1("the", "a") == 1.0 && token_f1("", "honey") == 0.0);
    const auto em = [](const std::string& pred, const std::string& gold) { return normalized_exact_match(pred, gold); };
    check("max over several gold answers", best_over_golds(em, "grey", {"gray", "grey"}) == 1.0);
}

// ---------------------------------------------------------------- pass@k

/// A whole number of any size: digits in base 2^32, smallest first. Just enough for C(3000, 300),
/// which has 1,400 bits.
struct BigInt {
    std::vector<u32> digits = {1};
    void multiply(u32 m) {
        u64 carry = 0;
        for (u32& d : digits) {
            carry += static_cast<u64>(d) * m;
            d = static_cast<u32>(carry);  // the low half stays, the high half moves on
            carry >>= 32;
        }
        if (carry) digits.push_back(static_cast<u32>(carry));
    }
    void divide(u32 m) {  // long division; only used where nothing remains
        u64 rest = 0;
        for (auto d = digits.rbegin(); d != digits.rend(); ++d) {
            rest = rest << 32 | *d;
            *d = static_cast<u32>(rest / m);
            rest %= m;
        }
        while (digits.size() > 1 && digits.back() == 0) digits.pop_back();
    }
    /// The leading three digits as a number, and how many digits follow.
    std::pair<double, int> leading() const {
        double x = 0;
        const int n = static_cast<int>(digits.size()), skipped = std::max(0, n - 3);
        for (int i = n - 1; i >= skipped; --i) x = x * 4294967296.0 + digits[i];
        return {x, skipped};
    }
};
/// C(n, k) = n/1 · (n-1)/2 · ... : after every step the product is a whole number.
BigInt choose_exactly(u32 n, u32 k) {
    BigInt c;
    for (u32 i = 1; i <= k; ++i) c.multiply(n - i + 1), c.divide(i);
    return c;
}

void check_pass_at_k() {
    print("\npass@k and pass^k (Chen et al. 2021)");
    double worst = 0, worst_hat = 0;
    for (i64 n = 1; n <= 8; ++n)
        for (i64 c = 0; c <= n; ++c)
            for (i64 k = 1; k <= n; ++k) {
                i64 subsets = 0, any = 0, every = 0;  // samples 0..c-1 are the correct ones
                for (u32 s = 0; s < 1u << n; ++s) {
                    if (std::popcount(s) != k) continue;
                    const i64 right = std::popcount(s & ((1u << c) - 1));
                    ++subsets, any += right > 0, every += right == k;
                }
                worst = std::max(
                    worst, std::fabs(pass_at_k(n, c, k) - static_cast<double>(any) / static_cast<double>(subsets)));
                worst_hat = std::max(worst_hat, std::fabs(pass_hat_k(n, c, k) -
                                                          static_cast<double>(every) / static_cast<double>(subsets)));
            }
    check("pass@k == enumerate all k-subsets (every n <= 8, c, k)", worst < 1e-12, f("max |diff| {:.1e}", worst));
    check("pass^k == enumerate all k-subsets (every n <= 8, c, k)", worst_hat < 1e-12,
          f("max |diff| {:.1e}", worst_hat));

    Generator rng(0);
    const i64 trials = 200000;
    i64 hits = 0;
    for (i64 t = 0; t < trials;
         ++t) {  // the 5 smallest of 20 random keys are a random 5-subset; samples 0..2 are correct
        const std::vector<i64> order = argsort(rng.random(20));
        hits += std::any_of(order.begin(), order.begin() + 5, [](i64 i) { return i < 3; });
    }
    const double mc = static_cast<double>(hits) / static_cast<double>(trials), exact5 = pass_at_k(20, 3, 5);
    check(f("pass@5 (n=20, c=3) == Monte Carlo over {:,} draws", trials), std::fabs(mc - exact5) < 0.005,
          f("{:.4f} vs {:.4f}", exact5, mc));

    const auto [wrong, wrong_zeros] = choose_exactly(3000 - 20, 300).leading();
    const auto [all, all_zeros] = choose_exactly(3000, 300).leading();
    const double exact = 1 - wrong / all * std::pow(4294967296.0, wrong_zeros - all_zeros),
                 got = pass_at_k(3000, 20, 300);
    const bool too_big = std::isinf(all * std::pow(4294967296.0, all_zeros));
    check("stable at n=3000, k=300: product form == exact integers", close(got, exact, 1e-12),
          f("{:.6f}; float {}", got, too_big ? "C(n,k) overflows" : "is large enough"));
    check("pass@k with 1 sample is the plain success rate", close(pass_at_k(10, 3, 1), 0.3));
}

// ---------------------------------------------------------------- likelihood

void check_likelihood() {
    print("\nLikelihood conversions");
    const i64 n = 1000;
    const double total = static_cast<double>(n) * std::log(44.0);  // a uniform model over 44 characters
    check("uniform over 44 chars: log2(44) bits/char, perplexity 44",
          close(bits_per_char(total, n), std::log2(44.0)) && close(perplexity(total / n), 44.0),
          f("{:.4f} bits", bits_per_char(total, n)));
    const std::string text = "héllo wörld";
    const i64 chars = static_cast<i64>(utf8_len(text)), bytes = static_cast<i64>(text.size());
    const double nll = 17.3;
    check("bits/char · chars == bits/byte · bytes (same total bits)",
          close(bits_per_char(nll, chars) * static_cast<double>(chars),
                bits_per_byte(nll, bytes) * static_cast<double>(bytes)),
          f("{} chars, {} bytes", chars, bytes));
    Generator rng(1);
    std::vector<double> lp;  // the log-probs of 25 tokens
    for (const double p : rng.uniform(0.05, 0.9, 25)) lp.push_back(std::log(p));
    check("token perplexity -> bits/byte == total NLL -> bits/byte",
          close(token_ppl_to_bpb(perplexity(-mean(lp)), 25, 80), bits_per_byte(-sum(lp), 80)));
}

// ---------------------------------------------------------------- calibration

void check_calibration() {
    print("\nCalibration");
    Generator rng(0);
    const std::vector<double> conf = rng.uniform(0.0, 1.0, 200000),
                              right = outcomes(rng, conf);  // right exactly as often as it claims
    const double by_width = ece(conf, right), by_mass = ece(conf, right, 10, Binning::equal_mass);
    check("perfectly calibrated simulator: ECE ≈ 0 (both binnings)", by_width < 0.005 && by_mass < 0.005,
          f("width {:.4f}, mass {:.4f}", by_width, by_mass));
    const std::vector<double> conf2 = rng.uniform(0.3, 1.0, 200000), right2 = outcomes(rng, conf2, 0.1);
    const double e2 = ece(conf2, right2);
    check("overconfident by 0.10 everywhere: ECE ≈ 0.10", std::fabs(e2 - 0.10) < 0.005, f("{:.4f}", e2));
    std::vector<i64> counts;
    for (const Bin& b : reliability_data({conf2.begin(), conf2.begin() + 1000}, {right2.begin(), right2.begin() + 1000},
                                         10, Binning::equal_mass))
        counts.push_back(b.count);
    check("equal-mass bins hold equal counts", std::count(counts.begin(), counts.end(), counts[0]) == 10,
          f("[{}, {}, {}]...", counts[0], counts[1], counts[2]));
    const double b = brier_multiclass(ArrD::of({{1.0, 0.0}, {0.5, 0.5}}), ArrI::of({0, 1}));
    check("Brier([[1,0],[.5,.5]], targets [0,1]) = 0.25", close(b, 0.25), f("{:.4f}", b));
    check("binary Brier: always say 0.5 -> 0.25", close(brier_binary({0.5, 0.5, 0.5, 0.5}, {1, 0, 1, 0}), 0.25));

    const ArrD z = randn(rng, {500, 6}) * 3;
    const ArrI t = randint(rng, 0, 6, {500});
    const double beta = 0.7, h = 1e-5;
    const TemperatureNll at = temperature_nll(z, t, beta), above = temperature_nll(z, t, beta + h),
                         below = temperature_nll(z, t, beta - h);
    const double slope_gap = std::fabs(at.slope - (above.nll - below.nll) / (2 * h)),
                 curvature_gap = std::fabs(at.curvature - (above.slope - below.slope) / (2 * h));
    check("temperature scaling: dNLL/dβ, d²NLL/dβ² vs finite diff", slope_gap < 1e-7 && curvature_gap < 1e-6,
          f("{:.1e}, {:.1e}", slope_gap, curvature_gap));

    const ArrD logits = randn(rng, {20000, 8}) * 4,
               truth = softmax(logits / 2.0);  // the TRUE distribution has temperature 2
    ArrI labels({20000});
    for (i64 i = 0; i < labels.size(); ++i) {  // one draw from each row
        const double u = rng.random();
        double cumulative = 0;
        for (i64 c = 0; c < 8; ++c) labels[i] += (cumulative += truth(i, c)) < u;
    }
    const double T = fit_temperature(logits, labels);
    check("fit_temperature recovers the true temperature 2.0", std::fabs(T - 2.0) < 0.05, f("T = {:.3f}", T));

    // Logit 10 for one class and 0 for the 49 others, but right only 6 times out of 10. The best
    // temperature makes the confidence 60%: e^(10/T) / (e^(10/T) + 49) = 0.6. Full Newton steps
    // jump back and forth across it for ever.
    ArrD sure({10, 50});
    for (i64 i = 0; i < 10; ++i) sure(i, 0) = 10;
    const double fitted = fit_temperature(sure, ArrI::of({0, 0, 0, 0, 0, 0, 1, 1, 1, 1})),
                 known = 10 / std::log(0.6 * 49 / 0.4);
    check("fit_temperature where a full Newton step jumps too far", close(fitted, known, 1e-6),
          f("T = {:.3f}", fitted));
}

// ---------------------------------------------------------------- agreement

void check_agreement() {
    print("\nAgreement");
    // The textbook example: 50 items, yes/yes 20, yes/no 5, no/yes 10, no/no 15.
    const std::string a = repeat("y", 25) + repeat("n", 25),
                      b = repeat("y", 20) + repeat("n", 5) + repeat("y", 10) + repeat("n", 15);
    check("Cohen's kappa on the 20/5/10/15 table = 0.4", close(cohens_kappa(a, b), 0.4),
          f("{:.4f}", cohens_kappa(a, b)));
    check("raw agreement on that table = 0.7", close(raw_agreement(a, b), 0.7));
    check("identical raters: kappa = 1", close(cohens_kappa(a, a), 1.0));
    Generator rng(0);
    const std::vector<i64> x = rng.integers(0, 3, 20000), y = rng.integers(0, 3, 20000);
    const double k0 = cohens_kappa(x, y);
    check("independent raters: kappa ≈ 0", std::fabs(k0) < 0.02, f("{:+.4f}", k0));
}

// ---------------------------------------------------------------- statistics

void check_bootstrap() {
    print("\nBootstrap confidence intervals");
    Generator rng(0);
    const double p = 0.7;
    const int sims = 400;
    int covered = 0;
    for (int i = 0; i < sims; ++i) {
        const Bootstrap ci = bootstrap_ci(coin_flips(rng, 100, p), 1000, 0.05, static_cast<u64>(i));
        covered += ci.lo <= p && p <= ci.hi;
    }
    const double coverage = static_cast<double>(covered) / sims;
    check(f("95% CI covers the true accuracy ({} datasets, n=100)", sims), 0.92 <= coverage && coverage <= 0.975,
          f("coverage {:.3f}", coverage));
    const std::vector<double> x = rng.standard_normal(400);
    const Bootstrap ci = bootstrap_ci(x, 4000);
    const Interval clt = clt_ci(x);
    check("bootstrap CI ≈ CLT CI for the mean of 400 normal draws",
          std::fabs(ci.lo - clt.lo) < 0.02 && std::fabs(ci.hi - clt.hi) < 0.02,
          f("[{:.3f}, {:.3f}] vs [{:.3f}, {:.3f}]", ci.lo, ci.hi, clt.lo, clt.hi));
}

/// x plus fresh noise and a shift.
std::vector<double> noisy_copy(Generator& rng, const std::vector<double>& x, double shift) {
    std::vector<double> y;
    for (const double v : x) y.push_back(v + shift + rng.standard_normal());
    return y;
}

void check_permutation() {
    print("\nPaired permutation test");
    Generator rng(0);
    std::vector<double> ps;
    for (u64 i = 0; i < 300; ++i) {
        const std::vector<double> a = rng.standard_normal(40), b = noisy_copy(rng, a, 0);  // same mean: H0 is true
        ps.push_back(paired_permutation_test(a, b, 500, i));
    }
    std::sort(ps.begin(), ps.end());
    double ks = 0;  // Kolmogorov-Smirnov: the largest gap between the sorted p-values and an even spread
    for (std::size_t i = 0; i < ps.size(); ++i) ks = std::max(ks, std::fabs(ps[i] - static_cast<double>(i + 1) / 300));
    check("H0 true: p-values ~ Uniform(0, 1) (KS distance, 300 tests)", ks < 0.1, f("KS D = {:.3f}", ks));
    const double rate =
        static_cast<double>(std::count_if(ps.begin(), ps.end(), [](double p) { return p < 0.05; })) / 300;
    check("H0 true: false-alarm rate at alpha = 0.05 ≈ 5%", 0.02 <= rate && rate <= 0.09, f("{:.3f}", rate));

    std::vector<std::vector<double>> starts(50);
    for (std::vector<double>& a : starts) a = rng.standard_normal(40);
    std::vector<double> effect;
    for (std::size_t i = 0; i < starts.size(); ++i)
        effect.push_back(paired_permutation_test(starts[i], noisy_copy(rng, starts[i], 0.6), 500, i));
    check("real effect (+0.6 sd, n=40): p-values small", median(effect) < 0.01, f("median p {:.4f}", median(effect)));

    std::vector<double> d = rng.standard_normal(10);
    for (double& v : d) v += 0.5;
    i64 hits = 0;
    for (u32 signs = 0; signs < 1024; ++signs) {  // every way to flip 10 signs
        std::vector<double> flipped = d;
        for (int i = 0; i < 10; ++i)
            if (signs >> i & 1) flipped[i] = -d[i];
        hits += std::fabs(mean(flipped)) >= std::fabs(mean(d)) - 1e-12;
    }
    const double exact = static_cast<double>(hits) / 1024,
                 mc = paired_permutation_test(std::vector<double>(10), d, 20000);
    check("n=10: Monte Carlo p == exact enumeration of 1024 sign flips", std::fabs(mc - exact) < 0.01,
          f("{:.4f} vs {:.4f}", mc, exact));
}

void check_mcnemar() {
    print("\nMcNemar's test");
    double p = mcnemar(10, 2);
    check("exact, b=10 c=2: p = 2·(1+12+66)/4096 = 0.03857", close(p, 2 * 79 / 4096., 1e-12), f("{:.5f}", p));
    p = mcnemar(10, 2, false);
    check("chi², b=10 c=2: (|10-2|-1)²/12 = 4.083 -> p = 0.04331", std::fabs(p - 0.043308) < 1e-5, f("{:.5f}", p));
    check("exact, b=0 c=5: p = 2/32 = 0.0625", close(mcnemar(0, 5), 0.0625));
    check("no disagreement or b == c: p = 1", mcnemar(0, 0) == 1.0 && mcnemar(7, 7) == 1.0);
    const double big = mcnemar(600, 540);
    check("large table (b+c = 1140) without overflow", 0.07 < big && big < 0.09, f("p = {:.4f}", big));
    check("2x2 table from paired scores",
          mcnemar_table({1, 1, 0, 0, 1, 0}, {1, 0, 1, 1, 1, 0}) == PairTable{2, 1, 2, 1});
}

void check_clustered() {
    print("\nClustered standard errors (Miller 2024)");
    Generator rng(0);
    const std::vector<double> x = rng.random(200);
    check("one example per cluster == plain SE (ddof = 0)",
          close(clustered_se(x, arange(200).vec()), std_of(x) / std::sqrt(200.0), 1e-12));
    const i64 groups = 40, size = 10;
    std::vector<i64> clusters;
    for (i64 i = 0; i < groups * size; ++i) clusters.push_back(i / size);
    std::vector<double> means, naive, clustered;
    for (int s = 0; s < 2000; ++s) {
        const std::vector<double> difficulty =
            rng.standard_normal(static_cast<std::size_t>(groups));  // shared by the questions of a passage
        std::vector<double> y;
        for (const i64 g : clusters) y.push_back(rng.random() < 0.6 + difficulty[g] * 0.15);
        means.push_back(mean(y)), naive.push_back(mean_se(y)), clustered.push_back(clustered_se(y, clusters));
    }
    const double true_sd = std_of(means), ratio = mean(clustered) / true_sd, naive_ratio = mean(naive) / true_sd;
    check("clustered data: clustered SE ≈ true spread of the mean", 0.9 < ratio && ratio < 1.05,
          f("ratio {:.2f}", ratio));
    check("clustered data: naive SE underestimates it", naive_ratio < 0.75, f("ratio {:.2f}", naive_ratio));
}

void check_power() {
    print("\nSample size and power");
    Generator rng(0);
    const int sims = 2000;
    i64 n = required_n_unpaired(0.70, 0.80);
    int rejected = 0;
    for (int s = 0; s < sims; ++s) {
        const std::vector<double> a = coin_flips(rng, n, 0.70), b = coin_flips(rng, n, 0.80);
        rejected += two_proportion_ztest(a, b) < 0.05;
    }
    double power = static_cast<double>(rejected) / sims;
    check(f("unpaired: n = {}/model -> 80% power for 70% vs 80%", n), 0.76 <= power && power <= 0.85,
          f("simulated power {:.3f}", power));

    const double delta = 0.05, psi = 0.15;
    n = required_n_paired(delta, psi);
    rejected = 0;
    for (int s = 0; s < sims; ++s) {
        i64 a_only = 0, b_only = 0;
        for (const double u : rng.random(static_cast<std::size_t>(n))) {
            if (u < (psi + delta) / 2) ++b_only;  // new right, old wrong
            else if (u < psi) ++a_only;
        }
        rejected += mcnemar(a_only, b_only, false) < 0.05;
    }
    power = static_cast<double>(rejected) / sims;
    check(f("paired: n = {} -> 80% power, +5 pts, 15% discordant", n), 0.74 <= power && power <= 0.86,
          f("simulated power {:.3f}", power));
    const double mde = mde_unpaired(required_n_unpaired(0.70, 0.80), 0.75);
    check("MDE at the required n ≈ the effect it was sized for", std::fabs(mde - 0.10) < 0.01, f("{:.4f}", mde));
    const std::vector<double> ps = {0.01, 0.015, 0.03, 0.2};
    check("Holm rejects 2, Bonferroni 1 of p = [.01, .015, .03, .2]",
          holm(ps) == std::vector<bool>{true, true, false, false} &&
              bonferroni(ps) == std::vector<bool>{true, false, false, false});
}

int main() {
    const double t0 = now();
    check_matching();
    check_pass_at_k();
    check_likelihood();
    check_calibration();
    check_agreement();
    check_bootstrap();
    check_permutation();
    check_mcnemar();
    check_clustered();
    check_power();
    print("\n{}/{} checks passed in {:.1f} s", n_passed, n_checks, now() - t0);
    print("Metrics check {}", n_passed == n_checks ? "PASSED" : "FAILED");
    return n_passed == n_checks ? 0 : 1;
}
