/// Draw the pictures used in evals/README.md (saved to evals/images/).
///
/// Every number in every figure comes from a real computation in this folder:
///   - the repo's models (models.hpp), trained on demand and cached in evals/out/models/,
///   - harness runs (harness.hpp), cached in evals/out/<task>/,
///   - a small sweep of 12 GPT training runs (4 step counts x 3 seeds) for the Goodhart /
///     selection-bias picture,
///   - the simulated judge on the 40 human-labeled pairs (judge.hpp).
///
///     ./run evals/make_figures        (minutes the first time, seconds once evals/out/ is filled)
#include "common/plot.hpp"
#include "evals/contamination.hpp"
#include "evals/judge.hpp"

using namespace evals;
using namespace lab::plot;

const std::string BLUE = "#1f77b4", ORANGE = "#ff7f0e", GREEN = "#2ca02c", RED = "#d62728", PURPLE = "#9467bd",
                  GREY = "#7f7f7f", NOTE = "#555555";
const std::map<std::string, std::string> MODEL_COLOR = {
    {"gpt", BLUE}, {"gpt@steps=300", ORANGE}, {"rnn", GREEN}, {"bigram", GREY}, {"gpt-full", RED}};

void save(Figure& fig, const std::string& name) { fig.save("evals/images/" + name + ".svg"); }

std::vector<double> heldout_scores(const Records& recs) { return scores_of(of_split(recs, "heldout")); }
/// The scores at some positions, repeats allowed.
std::vector<double> pick(const std::vector<double>& x, const std::vector<i64>& at) {
    std::vector<double> out;
    for (const i64 i : at) out.push_back(x[i]);
    return out;
}
/// A vertical error bar from lo to hi.
void error_bar(Axes& ax, double x, double lo, double hi, double cap) {
    ax.vline(x, lo, hi, color("#222222"), lw(1.5), zorder(3));
    for (const double y : {lo, hi}) ax.hline(y, x - cap, x + cap, color("#222222"), lw(1.5), zorder(3));
}

// ---------------------------------------------------------------- 1. the pipeline

void fig_pipeline(const Run& run, const Gate& gate) {
    const Record& r =
        *std::find_if(run.records.begin(), run.records.end(), [](const Record& x) { return x.id == "w695"; });
    const Json& held = run.summary["splits"]["heldout"];
    const std::string DATA = "#dbe9f6", MODEL = "#ffe8cc", SCORE = "#e3f4e1", GATE = "#fbe3e3";
    const std::string target = r.target.str(), output = r.output.str();
    struct Step {
        std::string name, text, face;
    };
    const std::vector<Step> top = {
        {"eval set", f("tasks/next_word.jsonl\nid {}, split {}\ntarget \"{}\"", r.id, r.split, target), DATA},
        {"prompt template", f("\"{{context}}\"\n\n\"…{}\"", r.input.substr(r.input.size() - 26)), DATA},
        {"model call",
         f("gpt (weights {}…)\ngreedy, stop at a space\nresponse cache + latency",
           run.summary["model_fingerprint"].str().substr(0, 6)),
         MODEL},
        {"raw output", f("\"{}\"\nseed per example\n(task, id, run seed)", output), MODEL}};
    const std::vector<Step> bottom = {
        {"compare vs baseline",
         f("new: {}\ndiff {:+.3f}\nMcNemar p = {:.0e}\n→ {}: exit {}", gate.candidate, gate.diff, gate.p, gate.decision,
           gate.passes() ? 0 : 1),
         GATE},
        {"aggregate + error bars",
         f("held-out {:.3f}\n95% CI [{:.3f}, {:.3f}]\nclustered SE {:.3f}", held["mean"].number(),
           held["ci95_bootstrap"][0].number(), held["ci95_bootstrap"][1].number(), held["se_clustered"].number()),
         SCORE},
        {"per-example log (JSONL)", f("{} lines: input, output,\nscore, latency, cached", run.summary["n"].integer()),
         SCORE},
        {"normalize + score",
         f("\"{}\" vs \"{}\"\nstrict EM {:.0f}\nnormalized EM {:.0f}", output, target, r["em_strict"], r.score),
         SCORE}};

    Figure fig(13, 5.6);
    Axes& ax = fig.axes();
    ax.set_xlim(0, 14).set_ylim(0, 6.2).axis_off();
    const auto x_of = [](std::size_t k) { return 1.7 + 3.53 * static_cast<double>(k); };
    const double w = 2.95, h = 2.0;
    const auto draw = [&](const Step& s, double x, double y) {
        ax.box(x, y, w, h, "", fc(s.face), lw(1.5), rounding(0.12));
        ax.text(x, y + 0.68, s.name, ha("center"), va("center"), fontsize(12.5), bold(), zorder(4));
        ax.text(x, y - 0.2, s.text, ha("center"), va("center"), fontsize(11.5), zorder(4));
    };
    for (std::size_t k = 0; k < 4; ++k) {
        draw(top[k], x_of(k), 4.5), draw(bottom[k], x_of(k), 1.6);
        if (k == 3) continue;
        ax.arrow({x_of(k) + w / 2, 4.5}, {x_of(k + 1) - w / 2, 4.5}, lw(2), ms(16));
        ax.arrow({x_of(k + 1) - w / 2, 1.6}, {x_of(k) + w / 2, 1.6}, lw(2), ms(16));
    }
    ax.arrow({x_of(3), 3.5}, {x_of(3), 2.6}, lw(2), ms(16));
    ax.text(7, 6.0, "One eval example, end to end (./run evals/harness run --task next_word --model gpt)", ha("center"),
            va("center"), fontsize(14), bold());
    ax.text(7, 0.2,
            "blue = data     orange = the model (the only part that changes between runs)     "
            "green = deterministic scoring and statistics     red = the CI gate",
            ha("center"), va("center"), fontsize(11), color(NOTE));
    save(fig, "pipeline");
}

// ---------------------------------------------------------------- 2. CI width vs n, and how many examples you need

void fig_ci_width(const std::vector<double>& gpt, double disagree) {
    Figure fig(13, 5);
    const auto axes = fig.subplots(1, 2);
    Axes& ax = *axes[0];
    const ArrD ns = logspace(1, 4, 200);
    for (const auto& [p, c] : std::vector<std::pair<double, std::string>>{{0.5, RED}, {0.8, BLUE}, {0.95, GREEN}})
        ax.plot(ns, ns.map([p = p](double n) { return 196 * std::sqrt(p * (1 - p) / n); }), color(c), lw(2.2),
                label(f("accuracy {:.0%}: ±1.96·√(p(1-p)/n)", p)));
    Generator rng(0);
    const std::vector<i64> sizes = {25, 50, 100, 216};
    std::vector<double> widths;
    const i64 total = static_cast<i64>(gpt.size());
    for (const i64 n : sizes) {
        std::vector<double> half;
        for (u64 i = 0; i < 200; ++i) {
            const Bootstrap b = bootstrap_ci(n < total ? pick(gpt, rng.choice(total, n, false)) : gpt, 500, 0.05, i);
            half.push_back((b.hi - b.lo) / 2);
        }
        widths.push_back(mean(half) * 100);
    }
    ax.plot(sizes, widths, "o", color("black"), ms(8), zorder(5),
            label(f("bootstrap, subsets of our next_word run (accuracy {:.2f})", mean(gpt))));
    for (const auto& [n, name] : std::vector<std::pair<double, std::string>>{
             {42, "mc (42)"}, {216, "next_word (216)"}, {556, "calibration (556)"}}) {
        ax.axvline(n, color("#999999"), lw(1), ls(":"));
        ax.text(n * 1.07, 9.4, name, rotation(90), va("center"), fontsize(10), color(NOTE));
    }
    ax.set_xscale("log")
        .set_ylim(0, 19)
        .set_xlabel("number of eval examples n (log scale)")
        .set_ylabel("95% CI half-width (accuracy points)");
    ax.set_title("Error bars shrink like 1/√n").legend(loc("upper right"));

    Axes& need = *axes[1];
    Vec gains, unpaired;
    for (const double d : linspace(0.01, 0.15, 60))
        gains.push_back(d * 100), unpaired.push_back(static_cast<double>(required_n_unpaired(0.7, 0.7 + d)));
    need.plot(gains, unpaired, color("black"), lw(2.4), label("unpaired (two independent samples), per model"));
    for (const auto& [psi, c] :
         std::vector<std::pair<double, std::string>>{{0.30, ORANGE}, {0.15, BLUE}, {0.05, GREEN}}) {
        Vec x, y;
        for (const double d : linspace(0.01, 0.15, 60))
            if (d < psi) x.push_back(d * 100), y.push_back(static_cast<double>(required_n_paired(d, psi)));
        need.plot(x, y, color(c), lw(2.2), label(f("paired, models disagree on {:.0%} of the questions", psi)));
    }
    need.axhline(216, color("#999999"), ls(":"), lw(1));
    need.text(0.7, 190, "our held-out\nnext_word set (216)", va("top"), fontsize(10), color(NOTE));
    need.text(0.02, 0.03, f("our real pair: gpt and gpt@seed=1 disagree on {:.0%} of the held-out questions", disagree),
              axes_coords(), fontsize(10), color(NOTE));
    need.set_yscale("log")
        .set_ylim(35, 60000)
        .set_xlabel("true accuracy gain to detect (points, base accuracy 70%)")
        .set_ylabel("examples needed (log scale)");
    need.set_title("How many examples? (alpha 0.05, power 80%)").legend(loc("upper right"));
    save(fig, "ci_width");
    std::vector<std::string> parts;
    for (std::size_t k = 0; k < sizes.size(); ++k) parts.push_back(f("n={}: ±{:.1f} pts", sizes[k], widths[k]));
    print("  CI half-widths from subsets of the gpt run: {}", join(parts, ", "));
}

// ---------------------------------------------------------------- 3. the bootstrap, over questions or paragraphs

void fig_bootstrap(const Records& recs) {
    const Records held = of_split(recs, "heldout");
    const std::vector<double> x = scores_of(held);
    std::vector<i64> paragraphs;
    for (const Record& r : held) paragraphs.push_back(*r.cluster);
    const Bootstrap by_question = bootstrap_ci(x);
    const Bootstrap by_paragraph = percentile_interval(cluster_bootstrap_stats(x, paragraphs));
    const double n = static_cast<double>(x.size()), m = mean(x), se = mean_se(x);
    const double se_clustered = clustered_se(x, paragraphs);

    Figure fig(13, 4.8);
    const auto axes = fig.subplots(1, 2);
    Axes& ax = *axes[0];
    std::map<double, double> count;
    for (const double v : by_question.stats) ++count[v];
    Vec at, height, bell;
    for (const auto& [value, c] : count) at.push_back(value), height.push_back(c);
    ax.bar(at, height, 0.9 / n, color("#9ecae1"));
    const ArrD grid = linspace(at.front(), at.back(), 200);
    for (const double g : grid)
        bell.push_back(10000 / n * std::exp(-0.5 * (g - m) / se * (g - m) / se) /
                       (se * std::sqrt(2 * std::numbers::pi)));
    ax.plot(grid, bell, color("black"), lw(1.8), label("normal (CLT) curve"));
    ax.axvline(m, color(BLUE), lw(2), ls("--"), label(f("observed {:.3f}", m)));
    ax.axvline(by_question.lo, color(RED), lw(2),
               label(f("percentile CI\n[{:.3f}, {:.3f}]", by_question.lo, by_question.hi)));
    ax.axvline(by_question.hi, color(RED), lw(2));
    ax.set_title(f("10,000 bootstrap resamples of the {} held-out questions", x.size()))
        .set_xlabel("accuracy of a resample")
        .set_ylabel("count");
    ax.set_xlim(at.front() - 0.005, at.back() + 0.045).legend(loc("upper right"));

    Axes& two = *axes[1];
    const auto [lo_q, hi_q] = std::minmax_element(by_question.stats.begin(), by_question.stats.end());
    const auto [lo_p, hi_p] = std::minmax_element(by_paragraph.stats.begin(), by_paragraph.stats.end());
    const Vec bins = linspace(std::min(*lo_q, *lo_p), std::max(*hi_q, *hi_p), 50).vec();
    two.hist(by_question.stats, bins, alpha(0.6), color(BLUE),
             label(f("resample questions: CI [{:.3f}, {:.3f}], SE {:.3f}", by_question.lo, by_question.hi, se)));
    two.hist(by_paragraph.stats, bins, alpha(0.5), color(ORANGE),
             label(f("resample paragraphs: CI [{:.3f}, {:.3f}], SE {:.3f}", by_paragraph.lo, by_paragraph.hi,
                     se_clustered)));
    two.set_title(f("Questions come in {} paragraphs: resample those",
                    std::set<i64>(paragraphs.begin(), paragraphs.end()).size()))
        .set_xlabel("accuracy of a resample")
        .set_ylim(0, 2300);
    two.legend(loc("upper right"));
    save(fig, "bootstrap");
    print("  bootstrap CI {:.3f}-{:.3f}; cluster bootstrap {:.3f}-{:.3f}; SE {:.3f} vs clustered {:.3f}",
          by_question.lo, by_question.hi, by_paragraph.lo, by_paragraph.hi, se, se_clustered);
}

// ---------------------------------------------------------------- 4. paired vs unpaired

struct ModelPair {
    std::string a, b;
    std::vector<double> xa, xb;
};

void fig_paired(const std::vector<ModelPair>& pairs, const ModelPair& real) {
    Figure fig(13, 5);
    const auto axes = fig.subplots(1, 2);
    Axes& ax = *axes[0];
    Vec left, right, unpaired, paired, at;
    std::vector<std::string> names;
    for (std::size_t k = 0; k < pairs.size(); ++k) {
        const auto& [a, b, xa, xb] = pairs[k];
        at.push_back(static_cast<double>(k)), left.push_back(at.back() - 0.2), right.push_back(at.back() + 0.2);
        unpaired.push_back(std::hypot(mean_se(xa), mean_se(xb))), paired.push_back(mean_se(differences(xa, xb)));
        names.push_back(replace_all(b, ",", ",\n") + "\nvs " + a);
        ax.text(at.back(), std::max(unpaired.back(), paired.back()) + 0.001, f("corr {:.2f}", correlation_of(xa, xb)),
                ha("center"), fontsize(10.5));
    }
    ax.bar(left, unpaired, 0.4, color("#bbbbbb"), label("unpaired SE of the difference"))
        .bar(right, paired, 0.4, color(BLUE), label("paired SE (same questions)"));
    ax.set_xticks(at, names).set_ylim(0, 0.06).set_ylabel("standard error of B - A");
    ax.set_title(f("Same {} held-out questions: pairing shrinks the SE", real.xa.size()))
        .legend(loc("upper right"), ncol(2));

    Axes& power = *axes[1];
    Generator rng(0);
    const std::vector<i64> ns = {50, 100, 200, 400, 800, 1600, 3200};
    const int sims = 600;
    Vec with_pairs, without;
    for (const i64 n : ns) {
        int found = 0, found_unpaired = 0;
        for (int s = 0; s < sims; ++s) {
            const std::vector<i64> at_random =
                rng.integers(0, static_cast<i64>(real.xa.size()), static_cast<std::size_t>(n));
            const std::vector<double> a = pick(real.xa, at_random), b = pick(real.xb, at_random);
            const PairTable t = mcnemar_table(a, b);
            found += mcnemar(t.a_only, t.b_only) < 0.05;
            found_unpaired += two_proportion_ztest(a, b) < 0.05;
        }
        with_pairs.push_back(static_cast<double>(found) / sims);
        without.push_back(static_cast<double>(found_unpaired) / sims);
    }
    power.plot(ns, with_pairs, "o-", color(BLUE), lw(2.4), label("paired (McNemar exact)"))
        .plot(ns, without, "s-", color("#888888"), lw(2.4), label("unpaired (two-proportion z-test)"));
    power.axhline(0.8, color("#999999"), ls(":"), lw(1)).text(48, 0.82, "80% power", fontsize(10), color(NOTE));
    const double gap = mean(real.xb) - mean(real.xa);
    power.set_xscale("log")
        .set_ylim(0, 1.02)
        .set_xlabel("questions per eval (resampled from the real paired results, log scale)")
        .set_ylabel("chance of detecting the difference");
    power.set_title(f("Power: {} vs {} ({:+.3f})", real.b, real.a, gap)).legend(loc("lower right"));
    save(fig, "paired_power");

    for (std::size_t k = 0; k < pairs.size(); ++k)
        print("  {} vs {}: diff {:+.3f}, SE paired {:.4f} vs unpaired {:.4f}, corr {:.2f}", pairs[k].b, pairs[k].a,
              mean(pairs[k].xb) - mean(pairs[k].xa), paired[k], unpaired[k], correlation_of(pairs[k].xa, pairs[k].xb));
    std::vector<std::string> parts;
    for (std::size_t k = 0; k < ns.size(); ++k)
        parts.push_back(f("n={}: {:.2f}/{:.2f}", ns[k], with_pairs[k], without[k]));
    print("  power ({} vs {}, diff {:+.3f}): {}", real.b, real.a, gap, join(parts, ", "));
    const PairTable t = mcnemar_table(real.xa, real.xb);
    const double changed = static_cast<double>(t.a_only + t.b_only) / static_cast<double>(real.xa.size());
    const double delta = round_to(gap, 3), disagree = round_to(changed, 3);
    print("  formulas for 80% power: required_n_paired({}, {}) = {}, required_n_unpaired({:.3f}, {:.3f}) = {}", delta,
          disagree, required_n_paired(delta, disagree), mean(real.xa), mean(real.xb),
          required_n_unpaired(mean(real.xa), mean(real.xb)));
}

// ---------------------------------------------------------------- 5. pass@k

/// The mean of an estimator (pass_at_k or pass_hat_k) over all words, for k = 1..20.
Vec pass_curve(const Records& recs, double (*estimate)(i64 n, i64 c, i64 k)) {
    Vec curve;
    for (i64 k = 1; k <= 20; ++k) {
        std::vector<double> per_word;
        for (const Record& r : recs)
            per_word.push_back(estimate(r.details["n"].integer(), r.details["c"].integer(), k));
        curve.push_back(mean(per_word));
    }
    return curve;
}

void fig_pass_at_k(const Dict<std::string, Records>& runs) {
    const Vec ks = arange(1, 21).vec();
    Figure fig(13, 5.2);
    const auto axes = fig.subplots(1, 2);
    Axes& ax = *axes[0];
    for (const auto& [p, c] :
         std::vector<std::pair<double, std::string>>{{0.05, RED}, {0.2, ORANGE}, {0.5, BLUE}, {0.9, GREEN}}) {
        Vec any, all;
        for (const double k : ks) any.push_back(1 - std::pow(1 - p, k)), all.push_back(std::pow(p, k));
        ax.plot(ks, any, color(c), lw(2.4), label(f("p = {}", p))).plot(ks, all, color(c), lw(1.6), ls("--"));
    }
    ax.set_xticks({1, 5, 10, 15, 20})
        .set_yticks({0, 0.2, 0.4, 0.6, 0.8, 1})
        .set_ylim(-0.03, 1.17)
        .set_xlabel("k (attempts)")
        .set_ylabel("probability");
    ax.set_title(
          "One question with success rate p per attempt\n"
          "solid: pass@k = 1-(1-p)^k (ANY of k succeeds)\n"
          "dashed: pass^k = p^k (ALL k succeed)",
          fontsize(12))
        .legend(loc("upper center"), ncol(4), fontsize(10.5));

    Axes& real = *axes[1];
    std::vector<std::string> lines;
    std::size_t words = 0;
    for (const auto& [spec, recs] : runs) {
        const Vec any = pass_curve(recs, pass_at_k), all = pass_curve(recs, pass_hat_k);
        Vec naive;
        for (const double k : ks) naive.push_back(pass_at_k_naive(any[0], static_cast<i64>(k)));
        const std::string c = MODEL_COLOR.at(spec);
        real.plot(ks, any, color(c), lw(2.6), label(spec + ": pass@k"))
            .plot(ks, all, color(c), lw(1.8), ls("--"), label(spec + ": pass^k"))
            .plot(ks, naive, color(c), lw(1.6), ls(":"));
        lines.push_back(
            f("  {}: pass@1 {:.3f} pass@5 {:.3f} pass@20 {:.3f} | pass^5 {:.3f} pass^20 {:.3f} | naive pass@20 {:.3f}",
              spec, any[0], any[4], any[19], all[4], all[19], naive[19]));
        words = recs.size();
    }
    real.set_xticks({1, 5, 10, 15, 20})
        .set_yticks({0, 0.2, 0.4, 0.6, 0.8, 1})
        .set_ylim(-0.03, 1.25)
        .set_xlabel("k (samples at temperature 1)")
        .set_ylabel(f("rate over {} held-out words", words));
    real.set_title(
            "Real: next_word_sample, 20 samples per word\n"
            "dotted: 1-(1-pass@1)^k, as if every word were equally hard",
            fontsize(12))
        .legend(loc("upper center"), ncol(3), fontsize(10));
    save(fig, "pass_at_k");
    for (const std::string& line : lines) print("{}", line);
}

// ---------------------------------------------------------------- 6. reliability diagrams and temperature scaling

struct Predictions {
    ArrD logits;   ///< (N, V)
    ArrI targets;  ///< (N)
};
/// The model's logits on the held-out part of the calibration task.
Predictions heldout_predictions(const std::string& spec) {
    std::vector<std::string> contexts;
    std::vector<i64> targets;
    for (const Json& ex : find_task("calibration").examples())
        if (ex["split"].str() == "heldout")
            contexts.push_back(ex["context"].str()), targets.push_back(ex["target_id"].integer());
    return {get_model(spec, false)->next_char_logits(contexts), ArrI::from(targets)};
}

/// One reliability diagram: accuracy per bin, the gap to the confidence, and the bin counts below.
std::string reliability_panel(Axes& ax, Axes& counts, const std::string& title, const std::string& name,
                              const ArrD& probs, const ArrI& targets, const std::string& c) {
    std::vector<double> conf = lab::max(probs, 1).vec(), correct, nll;
    const ArrI best = argmax(probs, 1);
    for (i64 i = 0; i < targets.size(); ++i)
        correct.push_back(best[i] == targets[i]), nll.push_back(-std::log(probs(i, targets[i])));
    Vec centers, n;
    for (const Bin& b : reliability_data(conf, correct)) {
        const double mid = (b.lo + b.hi) / 2;
        centers.push_back(mid), n.push_back(static_cast<double>(b.count));
        if (b.count == 0) continue;
        ax.bar(Vec{mid}, Vec{b.acc}, 0.095, color(c), alpha(0.85));
        ax.bar(Vec{mid}, Vec{std::fabs(b.conf - b.acc)}, 0.095, base(std::min(b.acc, b.conf)), color("none"),
               ec(b.conf > b.acc ? RED : GREEN), hatch("///"), lw(1));
    }
    ax.plot({0, 1}, {0, 1}, "k--", lw(1.2));
    const double by_width = ece(conf, correct), by_mass = ece(conf, correct, 10, Binning::equal_mass);
    ax.set_xlim(0, 1).set_ylim(0, 1).set_title(title, fontsize(12.5));
    ax.text(0.03, 0.97,
            f("acc {:.3f}, mean conf {:.3f}\nECE width {:.3f}, mass {:.3f}\nBrier {:.3f}", mean(correct), mean(conf),
              by_width, by_mass, brier_binary(conf, correct)),
            axes_coords(), va("top"), fontsize(10.5));
    counts.bar(centers, n, 0.095, color("#999999")).set_xlim(0, 1).set_xlabel("confidence (top-1 probability)");
    return f("{}: ECE width {:.3f} mass {:.3f} acc {:.3f} conf {:.3f} NLL {:.3f}", name, by_width, by_mass,
             mean(correct), mean(conf), mean(nll));
}

void fig_reliability() {
    const Predictions gpt = heldout_predictions("gpt"), young = heldout_predictions("gpt@steps=300");
    std::vector<i64> dev, test;  // every other example
    for (i64 i = 0; i < gpt.targets.size(); ++i) (i % 2 == 0 ? dev : test).push_back(i);
    const double T = fit_temperature(gpt.logits.take(dev), gpt.targets.take(dev));
    const ArrD z = gpt.logits.take(test);
    const ArrI t = gpt.targets.take(test);
    Figure fig(14, 6);
    const auto ax = fig.subplots(2, 3, {.width_ratios = {}, .height_ratios = {4, 1}});
    const std::vector<std::string> lines = {
        reliability_panel(*ax[0], *ax[3], "gpt, held-out (test half)", "gpt", softmax(z), t, BLUE),
        reliability_panel(*ax[1], *ax[4], f("gpt + temperature scaling, T = {:.2f}\n(T fit on the other half)", T),
                          "gpt + temperature scaling", softmax(z / T), t, PURPLE),
        reliability_panel(*ax[2], *ax[5], "gpt@steps=300, held-out (test half)", "gpt@steps=300",
                          softmax(young.logits.take(test)), young.targets.take(test), ORANGE)};
    ax[0]->set_ylabel("accuracy in the bin");
    ax[3]->set_ylabel("count");
    fig.suptitle(
        "Reliability diagrams, next-character prediction on held-out text\n"
        "(bars = accuracy; hatched = gap to confidence, red = overconfident)",
        fontsize(14));
    save(fig, "reliability");
    print("  temperature scaling: T = {:.2f}; {}", T, join(lines, "; "));
}

// ---------------------------------------------------------------- 7. the judge

void fig_judge() {
    const std::vector<Pair> pairs = load_pairs();
    SimulatedJudge judge;
    const JudgeReport report = evaluate(judge, pairs, 5, false);
    const std::vector<SweepRow> rows = sweep(pairs);
    Figure fig(13.5, 5);
    const auto axes = fig.subplots(1, 2);
    Axes& ax = *axes[0];
    const std::vector<std::string> colors = {"#a8a8a8", "#808080", BLUE, ORANGE, GREEN, PURPLE};
    std::vector<std::string> names, kappas, sweeps;
    Vec at;
    for (const auto& [protocol, s] : report.table) {
        const double x = static_cast<double>(names.size());
        ax.bar(Vec{x}, Vec{s.kappa}, 0.8, color(colors[names.size()]));
        ax.text(x, 0.03, f("{:.2f}", s.kappa), ha("center"), fontsize(12), color("white"), bold(), zorder(4));
        error_bar(ax, x, s.ci.lo, s.ci.hi, 0.07);
        at.push_back(x), names.push_back(replace_all(protocol, " + ", "\n+ "));
        kappas.push_back(f("{} {:.3f}", protocol, s.kappa));
    }
    ax.set_xticks(at, names)
        .set_ylim(0, 1.08)
        .set_ylabel("Cohen's kappa vs human labels")
        .set_title("Default judge (position 0.3, verbosity 0.2, noise 0.15)", fontsize(12.5));
    ax.text(0.02, 0.98,
            f("{} labeled pairs; error bars = 95% bootstrap CI\n"
              "position consistency {:.0%}; first shown wins {:.0%}\n"
              "longer answer wins {:.0%} (human: {:.0%})",
              pairs.size(), report.bias.consistency, report.bias.first_wins, report.bias.longer_judge,
              report.bias.longer_human),
            axes_coords(), va("top"), fontsize(10.5));

    Axes& two = *axes[1];
    struct Look {
        std::string protocol, color, format;
    };
    for (const Look& l : std::vector<Look>{{"swap + majority-5", GREEN, "D-"},
                                           {"pointwise", PURPLE, "--"},
                                           {"swap-debiased", BLUE, "^-"},
                                           {"majority-5", ORANGE, "s-"},
                                           {"single", "#a8a8a8", "o-"}}) {
        Vec x, y;
        for (const SweepRow& row : rows) x.push_back(row.position_bias), y.push_back(row.kappa.at(l.protocol));
        two.plot(x, y, l.format, color(l.color), lw(2.4), label(l.protocol));
    }
    two.set_ylim(0, 0.8)
        .set_xlabel("position bias of the judge (bonus for the answer shown first)")
        .set_ylabel("mean kappa vs human (20 judge seeds)");
    two.set_title("Voting averages noise, not bias; swapping removes bias", fontsize(12.5))
        .legend(loc("lower left"), fontsize(10.5));
    save(fig, "judge");
    for (const SweepRow& row : rows)
        sweeps.push_back(
            f("{:.1f}: {:.2f}/{:.2f}", row.position_bias, row.kappa.at("single"), row.kappa.at("swap + majority-5")));
    print("  judge kappas: {}", join(kappas, ", "));
    print("  sweep (bias: single / swap+majority): {}", join(sweeps, ", "));
}

// ---------------------------------------------------------------- 8. contamination

void fig_contamination(const Dict<std::string, Records>& by_model) {
    const std::vector<Contamination> found = analyze("gpt");
    const Contamination &words = find_result(found, "next_word", 8), &sentences = find_result(found, "bpc", 13);
    Figure fig(13.5, 5);
    const auto axes = fig.subplots(1, 2);
    Axes& ax = *axes[0];
    const double w = 0.8 / static_cast<double>(by_model.size());
    double shift = -0.4 + w / 2;
    for (const auto& [spec, recs] : by_model) {
        const Records held = of_split(recs, "heldout");
        std::vector<std::vector<double>> groups = {scores_of(of_split(recs, "train")), {}, {}};
        for (std::size_t i = 0; i < held.size(); ++i) groups[words.matches[i] ? 1 : 2].push_back(held[i].score);
        Vec x, height;
        for (std::size_t g = 0; g < 3; ++g) {
            const Interval ci = wilson_interval(sum(groups[g]), static_cast<double>(groups[g].size()));
            x.push_back(static_cast<double>(g) + shift), height.push_back(mean(groups[g]));
            error_bar(ax, x.back(), ci.lo, ci.hi, 0.025);
        }
        ax.bar(x, height, w * 0.95, color(MODEL_COLOR.at(spec)), label(spec));
        shift += w;
    }
    ax.set_xticks({0, 1, 2}, {"train split\n(trained on)", "held-out,\n8-gram contaminated", "held-out,\nclean"})
        .set_ylim(0, 1.2)
        .set_ylabel("next_word exact match");
    ax.set_title(f("Same models, three subsets ({} of {} held-out words flagged)", words.flagged(), words.held.size()),
                 fontsize(12.5))
        .legend(loc("upper center"), ncol(4), fontsize(10.5));

    Axes& two = *axes[1];
    Generator rng(0);
    for (const bool flagged : {false, true}) {
        Vec x, y;
        for (std::size_t i = 0; i < sentences.held.size(); ++i)
            if (sentences.matches[i].has_value() == flagged) y.push_back(sentences.held[i].score);
        const double center = flagged ? 1 : 0;
        for (std::size_t i = 0; i < y.size(); ++i)
            x.push_back(center + rng.uniform(-0.12, 0.12));  // side by side, so that no point hides another
        const std::string c = flagged ? RED : BLUE;
        two.scatter(x, y, ms(8), color(c), alpha(0.8),
                    label(f("{} (n = {})", flagged ? "13-gram contaminated" : "clean", y.size())));
        two.hline(mean(y), center - 0.25, center + 0.25, color(c), lw(3))
            .text(center + 0.28, mean(y), f("mean {:.2f}", mean(y)), va("center"), fontsize(11));
    }
    two.set_xticks({0, 1}, {"clean", "contaminated"})
        .set_xlim(-0.5, 1.7)
        .set_ylabel("bits per character (lower = better)");
    two.set_title(f("gpt on the {} held-out sentences (bpc task)", sentences.held.size()), fontsize(12.5))
        .legend(loc("upper right"), fontsize(10.5));
    save(fig, "contamination");
}

// ---------------------------------------------------------------- 9. Goodhart: the best of many runs on a small set

/// Pick the best of 12 runs on a small dev set and report its dev score: how far is that from what
/// the same model scores on fresh data (the test half)?
void fig_goodhart(const Dict<std::string, std::vector<double>>& sweep_scores) {
    const std::vector<std::string> names = sweep_scores.keys();
    const std::vector<std::vector<double>> scores = sweep_scores.values();
    const i64 n = static_cast<i64>(scores[0].size()), splits = 2000, shown = 40;
    Generator rng(0);
    const std::vector<i64> sizes = {10, 20, 40, 60, 108};
    Vec inflation, regret, dev_shown, test_shown;
    std::vector<double> picked(names.size(), 0);  // how often each run is the pick on 40 words
    for (const i64 m : sizes) {
        std::vector<double> dev_of_pick, test_of_pick, too_high, missed;
        for (i64 s = 0; s < splits; ++s) {
            const std::vector<i64> p = rng.permutation(n);
            std::vector<double> dev, test;  // one score per run: on the first m words, on the second half
            for (const std::vector<double>& x : scores) {
                dev.push_back(mean(pick(x, {p.begin(), p.begin() + m})));
                test.push_back(mean(pick(x, {p.begin() + n / 2, p.end()})));
            }
            const i64 b = argmax(dev);
            dev_of_pick.push_back(dev[b]), test_of_pick.push_back(test[b]);
            too_high.push_back(dev[b] - test[b]);
            missed.push_back(*std::max_element(test.begin(), test.end()) - test[b]);
            picked[b] += m == shown;
        }
        inflation.push_back(mean(too_high)), regret.push_back(mean(missed));
        if (m == shown) dev_shown = dev_of_pick, test_shown = test_of_pick;
    }
    std::vector<double> full;
    for (const std::vector<double>& x : scores) full.push_back(mean(x));
    const double best = *std::max_element(full.begin(), full.end());
    const double dev_mean = mean(dev_shown), test_mean = mean(test_shown);

    Figure fig(13.5, 5.2);
    const auto axes = fig.subplots(1, 2);
    Axes& ax = *axes[0];
    Vec x = dev_shown, y = test_shown;
    for (Vec* v : {&x, &y})
        for (double& e : *v) e += rng.uniform(-0.004, 0.004);  // many points fall on the same place
    ax.scatter(x, y, ms(3), alpha(0.25), color(BLUE));
    ax.plot({0.1, 0.62}, {0.1, 0.62}, "k--", lw(1))
        .text(0.375, 0.405, "test = dev", ha("right"), fontsize(10), color(NOTE));
    ax.scatter({dev_mean}, {test_mean}, marker("X"), ms(15), color(RED), zorder(5),
               label(f("mean: dev {:.3f}, test {:.3f}", dev_mean, test_mean)));
    ax.axhline(best, color(GREEN), lw(1.8), ls(":"), zorder(3))
        .text(0.612, best + 0.008, f("best run on all {} words: {:.3f}", n, best), ha("right"), fontsize(10.5),
              color(GREEN), bbox("white", "none", 0.15, 0.85), zorder(4));
    ax.set_xlim(0.1, 0.62)
        .set_ylim(0.1, 0.45)
        .set_xlabel(f("dev accuracy of the run picked on {} random held-out words", shown))
        .set_ylabel("its accuracy on 108 other held-out words");
    ax.set_title(f("Best of 12 training runs, picked on {} words, {:,} times", shown, splits), fontsize(12.5))
        .legend(loc("upper left"), fontsize(10.5));

    Axes& two = *axes[1];
    Vec up, down;
    for (const double v : inflation) up.push_back(v * 100);
    for (const double v : regret) down.push_back(v * 100);
    two.plot(sizes, up, "o-", color(RED), lw(2.5), label("reported (dev) score - true (test) score of the pick"))
        .plot(sizes, down, "s-", color(BLUE), lw(2.5), label("best run's test score - the pick's test score"));
    two.axhline(0, color("black"), lw(0.8))
        .set_xlabel("dev set size used to pick the best of 12 runs")
        .set_ylabel(f("accuracy points (mean over {:,} splits)", splits));
    two.set_title("Selecting on a small set inflates the score you report", fontsize(12.5))
        .legend(loc("upper right"), fontsize(10.5));
    save(fig, "goodhart");

    std::vector<std::string> all, by_size;
    for (std::size_t k = 0; k < names.size(); ++k) all.push_back(f("{} {:.3f}", split(names[k], "@")[1], full[k]));
    for (std::size_t k = 0; k < sizes.size(); ++k)
        by_size.push_back(f("{}: {:+.1f} pts (regret {:.1f})", sizes[k], up[k], down[k]));
    print("  sweep, held-out accuracy on all {} words: {}", n, join(all, ", "));
    print("  picked on {} dev words: mean dev {:.3f} vs test {:.3f}; most often picked: {}", shown, dev_mean, test_mean,
          names[argmax(picked)]);
    print("  inflation by dev size: {}", join(by_size, ", "));
}

int main() {
    const double t0 = now();
    std::vector<std::string> sweep_specs;
    for (const int steps : {600, 1000, 1500, 2000})
        for (const int seed : {0, 1, 2}) sweep_specs.push_back(f("gpt@steps={},seed={}", steps, seed));
    print("models and harness runs (trained / evaluated on demand, cached in evals/out/)...");
    const std::vector<std::string> specs = {"gpt", "gpt@steps=300", "gpt@seed=1", "rnn", "bigram", "gpt-full"};
    std::vector<std::string> every = specs;
    every.insert(every.end(), sweep_specs.begin(), sweep_specs.end());
    train_missing(every);
    Dict<std::string, Run> next_word;
    for (const std::string& s : specs) next_word[s] = load_or_run("next_word", s, true);
    Dict<std::string, Records> samples;
    for (const std::string s : {"gpt", "rnn", "gpt@steps=300"}) samples[s] = load_or_run("next_word_sample", s).records;
    const auto heldout = [&](const std::string& spec) { return heldout_scores(next_word.at(spec).records); };
    const std::vector<double> gpt = heldout("gpt"), seed1 = heldout("gpt@seed=1");

    CompareOptions quiet;
    quiet.verbose = false;
    fig_pipeline(next_word.at("gpt"), compare(results_path("next_word", "gpt") + ".summary.json",
                                              results_path("next_word", "gpt@steps=300") + ".summary.json", quiet));
    std::vector<double> disagree;
    for (std::size_t i = 0; i < gpt.size(); ++i) disagree.push_back(gpt[i] != seed1[i]);
    fig_ci_width(gpt, mean(disagree));
    fig_bootstrap(next_word.at("gpt").records);

    print("harness runs of the 12-run sweep for the Goodhart picture...");
    Dict<std::string, std::vector<double>> sweep_scores;
    for (const std::string& s : sweep_specs)
        sweep_scores[s] = heldout_scores(load_or_run("next_word", s, true).records);
    fig_paired({{"gpt", "gpt@seed=1", gpt, seed1},
                {"gpt", "gpt@steps=1500,seed=1", gpt, sweep_scores.at("gpt@steps=1500,seed=1")},
                {"gpt", "gpt@steps=300", gpt, heldout("gpt@steps=300")},
                {"rnn", "bigram", heldout("rnn"), heldout("bigram")}},
               {"gpt@steps=1000,seed=1", "gpt@steps=1500", sweep_scores.at("gpt@steps=1000,seed=1"),
                sweep_scores.at("gpt@steps=1500,seed=0")});
    fig_pass_at_k(samples);
    fig_reliability();
    fig_judge();
    Dict<std::string, Records> four;
    for (const std::string s : {"gpt", "rnn", "bigram", "gpt-full"}) four[s] = next_word.at(s).records;
    fig_contamination(four);
    fig_goodhart(sweep_scores);
    print("done in {:.0f} s", now() - t0);
}
