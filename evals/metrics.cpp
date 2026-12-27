/// Worked examples of every metric in metrics.hpp.
///
///     ./run evals/metrics
#include "evals/metrics.hpp"

#include "common/random.hpp"

using namespace evals;

int main() {
    print("Answer matching (SQuAD normalization: lowercase, no punctuation, no articles):");
    const std::vector<std::pair<std::string, std::string>> answers = {{"The Lighthouse.", "lighthouse"},
                                                                      {"a jar of honey", "honey"},
                                                                      {"the", "a"},
                                                                      {"bread and honey", "honey and bread"}};
    for (const auto& [pred, gold] : answers)
        print("  pred {!r:20} gold {!r:18} EM {:.0f}  normalized EM {:.0f}  F1 {:.2f}", pred, gold,
              exact_match(pred, gold), normalized_exact_match(pred, gold), token_f1(pred, gold));

    print("\npass@k from n = 20 samples with c correct (unbiased, Chen et al. 2021):");
    for (const i64 c : {1, 4, 10})
        print("  c = {:2}: pass@1 {:.3f}  pass@5 {:.3f}  pass@10 {:.3f}   pass^5 {:.4f}", c, pass_at_k(20, c, 1),
              pass_at_k(20, c, 5), pass_at_k(20, c, 10), pass_hat_k(20, c, 5));

    const double uniform = std::log(44.0);
    print("\nLikelihood: a model that is uniform over 44 characters has");
    print("  {:.3f} nats/char = {:.3f} bits/char = perplexity {:.0f}", uniform, bits_per_char(uniform, 1),
          perplexity(uniform));
    print("  a per-token perplexity of 20 at 4 bytes/token = {:.3f} bits per byte", token_ppl_to_bpb(20, 1, 4));

    Generator rng(0);
    const std::vector<double> conf = rng.uniform(0.3, 1.0, 5000);
    std::vector<double> correct;
    for (const double c : conf) correct.push_back(rng.random() < c - 0.1);
    print("\nCalibration of a simulated model whose confidence is 0.1 too high:");
    print("  ECE equal-width {:.3f}, equal-mass {:.3f}, Brier {:.3f}", ece(conf, correct),
          ece(conf, correct, 10, Binning::equal_mass), brier_binary(conf, correct));

    const std::string a = "AABB", b = "ABBB";
    print("\nkappa of two raters [A A B B] vs [A B B B]: {:.2f} (raw agreement {:.2f})", cohens_kappa(a, b),
          raw_agreement(a, b));
    const Interval w = wilson_interval(70, 100);
    print("accuracy 0.70 on n = 100: SE {:.3f}, 95% CI ±{:.3f}, Wilson [{:.3f}, {:.3f}]", accuracy_se(0.7, 100),
          1.96 * accuracy_se(0.7, 100), w.lo, w.hi);
}
