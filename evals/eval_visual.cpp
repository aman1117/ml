/// Watch an eval happen, step by step, in your terminal: one example from prompt to score, then a
/// whole run with its error bar, the bootstrap behind that error bar, and finally the paired
/// comparison that a CI regression gate makes.
///
///   STEP 1  one held-out example: the prompt, greedy decoding char by char (with the model's
///           probabilities), the raw output, normalization, EM / F1, the JSONL record
///   STEP 2  the run accumulates: running accuracy ± 95% CI after 10, 20, 50, ... examples
///   STEP 3  the bootstrap: a few resamples by hand, then 10,000 as a text histogram
///   STEP 4  A vs B on the SAME examples: the 2x2 table, McNemar, the paired bootstrap of the
///           difference, and the CI gate's decision
///
/// Models are trained on demand (models.hpp), which takes a while the first time.
///
///     ./run evals/eval_visual                         (press Enter between steps)
///     ./run evals/eval_visual --new gpt@seed=1        (a change that is just noise)
///     ./run evals/eval_visual --no-pause              (or: < /dev/null)
#include "common/args.hpp"
#include "common/term.hpp"
#include "evals/harness.hpp"

using namespace evals;

const int BAR = 50;

void next_step() {
    lab::pause("\n  [Enter] next step ");
    print("\n{}\n", repeat("=", 78));
}

/// Make spaces and line ends visible.
std::string visible(const std::string& s) { return replace_all(replace_all(s, " ", "␣"), "\n", "↵"); }

/// An axis from 0 to 1 with the CI as ═══ and the mean as ●.
std::string interval_bar(double lo, double hi, double mean) {
    const auto at = [](double v) { return static_cast<int>(round_even(v * (BAR - 1))); };
    std::vector<std::string> cells(BAR, "·");
    for (int i = std::max(0, at(lo)); i < std::min(BAR, at(hi) + 1); ++i) cells[i] = "═";
    cells[std::clamp(at(mean), 0, BAR - 1)] = "●";
    return join(cells, "");
}

/// Bin edges for a histogram. Accuracies are multiples of 1/n: every bin then covers the same
/// number of possible values, so that no bin stays empty just because of where its edges are.
std::vector<double> histogram_edges(const std::vector<double>& values, int bins) {
    const std::set<double> unique(values.begin(), values.end());
    const double lo = *unique.begin(), hi = *unique.rbegin();
    if (unique.size() < 2 || unique.size() >= 1000) return linspace(lo, hi, bins + 1).vec();
    double step = hi - lo;  // the smallest gap between two values
    for (auto a = unique.begin(), b = std::next(a); b != unique.end(); ++a, ++b) step = std::min(step, *b - *a);
    const double width = step * std::max(1.0, std::ceil((hi - lo) / step / bins + 1e-9));
    return arange(lo - step / 2, hi + width, width).vec();
}
/// A vertical text histogram; `marks` are values to flag with ▲ underneath.
void print_histogram(const std::vector<double>& values, const std::vector<double>& marks) {
    const int height = 8;
    const std::vector<double> edges = histogram_edges(values, 24);
    const std::size_t bins = edges.size() - 1;
    const auto bin_of = [&](double v) {  // edges[k] <= v < edges[k + 1]; the last bin has both ends
        const auto k = std::upper_bound(edges.begin(), edges.end(), v) - edges.begin() - 1;
        return std::min(static_cast<std::size_t>(std::max<i64>(0, k)), bins - 1);
    };
    std::vector<double> counts(bins, 0);
    for (const double v : values) counts[bin_of(v)] += 1;
    const double top = *std::max_element(counts.begin(), counts.end());
    for (int level = height; level > 0; --level) {
        std::string row;
        for (const double c : counts) row += c / top * height >= level - 0.5 ? "██" : "  ";
        print("     {}", row);
    }
    std::vector<std::string> under(bins, "  ");
    for (const double m : marks)
        if (edges.front() <= m && m <= edges.back()) under[bin_of(m)] = "▲▲";
    print("     {}", join(under, ""));
    print("     {:.3f}{}{:.3f}", edges.front(), repeat(" ", 2 * static_cast<i64>(bins) - 12), edges.back());
}

void step1(Model& model, const Records& recs, const std::string& wanted) {
    const Records held = of_split(recs, "heldout");
    // Without a wish: an example where normalization matters, if there is one.
    const auto it =
        wanted.empty()
            ? std::find_if(held.begin(), held.end(), [](const Record& r) { return r["em_strict"] != r.score; })
            : std::find_if(recs.begin(), recs.end(), [&](const Record& r) { return r.id == wanted; });
    if (!wanted.empty() && it == recs.end()) stop("no example with the id " + wanted);
    const Record& r = wanted.empty() && it == held.end() ? held.front() : *it;
    const std::string target = r.target.str();
    print("STEP 1: ONE example, from prompt to score (task next_word, id {}, split {})\n", r.id, r.split);
    print("   prompt  {}", cyan(repr(r.input)));
    print("   target  {}   (the word that really comes next)\n", green(repr(target)));
    print("   greedy decoding, one character at a time (stop at a space):");
    std::string out;
    for (int t = 0; t < 20; ++t) {
        const ArrD p = softmax(model.next_char_logits({r.input + out})).row(0);
        std::vector<i64> order = argsort(p);
        std::reverse(order.begin(), order.end());
        std::vector<std::string> best;
        for (int k = 0; k < 3; ++k) best.push_back(f("{} {:4.0%}", visible(model.vocab[order[k]]), p[order[k]]));
        print("     after {:14} → {}", out.empty() ? "(prompt)" : visible("…" + out), join(best, "  "));
        const std::string& c = model.vocab[order[0]];
        if (c == " " || c == "\n") break;
        out += c;
    }
    print("\n   raw output        {}", yellow(repr(out)));
    print("   normalized        {} vs {}   (lowercase, no punctuation, collapse spaces)",
          yellow(repr(normalize_answer(out, false))), green(repr(normalize_answer(target, false))));
    print("\n   strict EM {:.0f}   normalized EM {:.0f}   F1 {:.2f}   SQuAD EM (also drops a/an/the) {:.0f}",
          exact_match(out, target), normalized_exact_match(out, target, false), token_f1(out, target, false),
          normalized_exact_match(out, target));
    print("{}", dim("\n   The harness logs one JSON line per example (evals/out/next_word/gpt.jsonl):"));
    const Json line = r.to_json();
    Json shown = Json::object();
    for (const char* key : {"id", "split", "output", "target", "score", "em_strict", "latency_ms", "cached"})
        shown[key] = line[key];
    print("{}", dim("   " + shown.dump()));
    next_step();
}

/// Returns the held-out scores in file order.
std::vector<double> step2(const Records& recs) {
    const std::vector<double> in_file = scores_of(of_split(recs, "heldout"));
    const i64 total = static_cast<i64>(in_file.size());
    Generator rng(0);
    std::vector<double> x;
    for (const i64 i : rng.permutation(total)) x.push_back(in_file[i]);
    print("STEP 2: the run accumulates: running accuracy ± 95% CI (mean ± 1.96·SE), {} held-out examples", total);
    print("   in random order\n");
    print("   {:>4}  {:>8}  {:>15}   0{}1", "n", "accuracy", "95% CI", repeat(" ", BAR - 2));
    for (const i64 n : {i64{5}, i64{10}, i64{20}, i64{50}, i64{100}, i64{150}, total}) {
        const double m = mean({x.begin(), x.begin() + n}), se = accuracy_se(m, n);
        const double lo = std::max(0.0, m - 1.96 * se), hi = std::min(1.0, m + 1.96 * se);
        print("   {:4}  {:8.3f}  [{:.3f}, {:.3f}]   {}", n, m, lo, hi, interval_bar(lo, hi, m));
    }
    print("{}", dim(f("\n   The CI shrinks like 1/√n: 4× the examples for half the width. With {} examples\n"
                      "   the accuracy is only known to about ±{:.3f}: a 3-point 'improvement' would be invisible.",
                      total, 1.96 * accuracy_se(mean(x), total))));
    print("{}", dim(f("\n   Why random order? In FILE order the running accuracy after 150 examples is {:.3f},\n"
                      "   far outside this CI: the last paragraphs repeat the start of the story (section 12).\n"
                      "   Neighbouring examples are not independent; that is what clustered standard errors are for.",
                      mean({in_file.begin(), in_file.begin() + 150}))));
    next_step();
    return in_file;
}

void step3(const std::vector<double>& x) {
    print("STEP 3: where the error bar comes from: the bootstrap\n");
    print("   Pretend the eval set IS the population. Draw n examples from it WITH replacement,");
    print("   recompute the accuracy, repeat. The spread of those accuracies is the error bar.\n");
    const i64 n = static_cast<i64>(x.size());
    Generator rng(0);
    for (int b = 1; b <= 3; ++b) {
        const std::vector<i64> picks = rng.integers(0, n, x.size());
        std::vector<int> times(x.size(), 0);
        std::vector<double> resample;
        for (const i64 i : picks) ++times[i], resample.push_back(x[i]);
        const auto left_out = std::count(times.begin(), times.end(), 0);
        const auto repeated = std::count_if(times.begin(), times.end(), [](int t) { return t > 1; });
        print(
            "   resample {}: picks #{}, #{}, #{}, … ({} examples left out, {} picked twice or more) → accuracy {:.3f}",
            b, picks[0], picks[1], picks[2], left_out, repeated, mean(resample));
    }
    const i64 n_boot = 10000;
    const Bootstrap boot = bootstrap_ci(x, n_boot);
    const Interval clt = clt_ci(x);
    print("\n   {:,} resamples:", n_boot);
    print_histogram(boot.stats, {boot.lo, boot.hi});
    print("\n   percentile CI: the 2.5% and 97.5% quantiles (▲) = [{:.3f}, {:.3f}]", boot.lo, boot.hi);
    print("   CLT formula    mean ± 1.96·SE              = [{:.3f}, {:.3f}]", clt.lo, clt.hi);
    print("{}", dim("\n   They agree here. The bootstrap also works for statistics with no formula (F1, median,\n"
                    "   bits/char as a ratio of sums), and resampling whole CLUSTERS handles grouped questions."));
    next_step();
}

void step4(const std::string& base, const std::string& candidate) {
    const std::vector<double> a = scores_of(of_split(load_or_run("next_word", base).records, "heldout"));
    const std::vector<double> b = scores_of(of_split(load_or_run("next_word", candidate).records, "heldout"));
    const std::string file_a = results_path("next_word", base) + ".summary.json";
    const std::string file_b = results_path("next_word", candidate) + ".summary.json";
    print("STEP 4: is the new model worse? base = {}, new = {}, same held-out examples\n", cyan(base),
          yellow(candidate));
    const PairTable t = mcnemar_table(a, b);
    print("   {:16}{:>12}{:>12}", "", "new right", "new wrong");
    print("   {:16}{:12}{}", "base right", t.both, red(f("{:12}", t.a_only)));
    print("   {:16}{}{:12}\n", "base wrong", green(f("{:12}", t.b_only)), t.neither);
    print("   Only the {} DISAGREEMENTS carry information. If the models were equally good, each one",
          t.a_only + t.b_only);
    print("   would be a coin flip: McNemar asks how surprising {} vs {} is → p = {:.3g}", t.a_only, t.b_only,
          mcnemar(t.a_only, t.b_only));
    const PairedBootstrap boot = paired_bootstrap(a, b);
    print("\n   paired bootstrap of new - base (resample QUESTIONS, keep each pair together):");
    print_histogram(boot.stats, {boot.lo, boot.hi, 0.0});
    const auto [low, high] = std::minmax_element(boot.stats.begin(), boot.stats.end());
    print("   difference {:+.3f}, 95% CI [{:+.3f}, {:+.3f}]   (▲ = CI ends{})", boot.diff, boot.lo, boot.hi,
          *low <= 0 && 0 <= *high ? " and 0" : "; every resample is on the same side of 0");
    print("   paired SE {:.4f} vs unpaired SE {:.4f}: pairing removes the shared question difficulty",
          mean_se(differences(a, b)), std::hypot(mean_se(a), mean_se(b)));
    print("\n   The CI gate: ./run evals/harness compare {} \\\n                                            {}",
          shown_path(file_a), shown_path(file_b));
    CompareOptions quiet;
    quiet.verbose = false;
    const Gate gate = compare(file_a, file_b, quiet);
    print("   → {}  (exit code {})", gate.passes() ? green(gate.decision) : red(gate.decision), gate.passes() ? 0 : 1);
    if (gate.passes())
        print("{}", dim(f("   'No significant change' is not 'no change': with n = {} this comparison only reliably\n"
                          "   detects differences larger than ±{:.3f} (80% power). Use --margin to demand that.",
                          gate.n, gate.mde)));
    next_step();
}

int main(int argc, char** argv) {
    Args args(argc, argv, "An eval step by step: one example, a run, its error bar, and a comparison.");
    const std::string base = args.str("--base", "gpt", "baseline model spec");
    const std::string candidate = args.str("--new", "gpt@steps=300", "candidate model spec");
    const std::string example = args.str("--example", "", "example id for step 1, e.g. w600");
    if (args.flag("--no-pause")) no_pause();
    args.done();

    const std::unique_ptr<Model> model = get_model(base);
    const Records recs = load_or_run("next_word", base).records;
    print("STEP 0: an eval = a fixed set of examples + a way to ask the model + a scorer + statistics.\n");
    print("   model {}: the mini-GPT of ../transformer/, trained on paragraphs 0-16 of the story", cyan(base));
    print("   task  {}: {}; {} examples, {} of them held out", cyan("next_word"), find_task("next_word").description,
          recs.size(), of_split(recs, "heldout").size());
    print("{}", dim("   (examples in the 'train' split are text the model was trained on: those measure memory)"));
    next_step();
    step1(*model, recs, example);
    step3(step2(recs));
    step4(base, candidate);
    print("Done. The same machinery runs every task: ./run evals/harness list");
}
