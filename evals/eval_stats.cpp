/// Worked example of the statistics in eval_stats.hpp, on simulated scores.
///
///     ./run evals/eval_stats
#include "evals/eval_stats.hpp"

using namespace evals;

int main() {
    Generator rng(0);
    const std::size_t n = 200;
    const std::vector<double> difficulty = rng.random(n);  // shared by both models: this is why pairing helps
    std::vector<double> a, b;
    for (const double d : difficulty) a.push_back(rng.random() > d * 0.9);
    for (const double score : a) {  // B repairs 30% of A's mistakes and breaks 5% of its right answers
        const double u = rng.random();
        b.push_back(score == 0 && u < 0.3 ? 1.0 : score == 1 && u < 0.05 ? 0.0 : score);
    }
    print("Simulated: {} questions, model A acc {:.3f}, model B acc {:.3f}", n, mean(a), mean(b));
    const Interval clt = clt_ci(a);
    const Bootstrap boot = bootstrap_ci(a);
    print("  A: CLT 95% CI [{:.3f}, {:.3f}], bootstrap [{:.3f}, {:.3f}]", clt.lo, clt.hi, boot.lo, boot.hi);
    const Comparison r = compare_paired(a, b);
    print("  B - A = {:+.3f}, paired 95% CI [{:+.3f}, {:+.3f}]", r.diff, r.ci.lo, r.ci.hi);
    print("  table (both, A only, B only, neither) = ({}, {}, {}, {})", r.table->both, r.table->a_only, r.table->b_only,
          r.table->neither);
    print("  {} p = {:.2g}; unpaired z-test p = {:.2g}", r.test, r.p, r.p_unpaired);
    print("  SE of the difference: paired {:.4f} vs unpaired {:.4f}", r.se_paired, r.se_unpaired);
    const std::vector<i64> rank = argsort(argsort(difficulty));
    std::vector<i64> clusters;  // 20 groups of similar difficulty
    for (const i64 k : rank) clusters.push_back(k / 10);
    print("  if questions came in 20 groups of 10 similar ones: SE {:.4f} -> clustered {:.4f}", mean_se(a),
          clustered_se(a, clusters));

    print("\nPlanning at 70% accuracy, alpha 0.05, power 0.8:");
    print("  unpaired: n = {} per model to detect +5 points", required_n_unpaired(0.70, 0.75));
    print("  paired, 10% of questions discordant: n = {}", required_n_paired(0.05, 0.10));
    print("  with n = 500: MDE unpaired {:.3f}, paired {:.3f}", mde_unpaired(500, 0.7),
          mde_paired(500, std::sqrt(0.10)));
    print("  with n = 42 (tasks/mc.jsonl): ±{:.2f} for one model, but MDE unpaired {:.2f},",
          1.96 * accuracy_se(0.7, 42), mde_unpaired(42, 0.7));
    print("                                paired {:.2f} (10% discordant) to {:.2f} (30%)",
          mde_paired(42, std::sqrt(0.10)), mde_paired(42, std::sqrt(0.30)));
    const std::vector<double> ps = {0.01, 0.015, 0.03, 0.2};
    print("\nFour tasks with p = {}: Bonferroni rejects {}, Holm {}", ps, bonferroni(ps), holm(ps));
}
