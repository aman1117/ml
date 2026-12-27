/// Batched log-likelihood scoring (loglikelihood.hpp): one batch against one request at a time, the
/// lm-eval layout, four scoring rules, and the effect of the stride.
///
///     ./run evals/loglikelihood        (trains the models first if evals/out/models/ is empty)
#include "evals/loglikelihood.hpp"

using namespace evals;

double max_gap(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
    double gap = 0;
    for (std::size_t r = 0; r < a.size(); ++r)
        for (std::size_t i = 0; i < a[r].size(); ++i) gap = std::max(gap, std::fabs(a[r][i] - b[r][i]));
    return gap;
}
/// The three GPTs, loaded once.
GPTModel& gpt(const std::string& spec) {
    static std::map<std::string, std::unique_ptr<Model>> models;
    if (!models.contains(spec)) models[spec] = get_model(spec);
    return dynamic_cast<GPTModel&>(*models[spec]);
}

int main() {
    const std::vector<Question> questions = load_questions();
    const std::vector<Request> requests = requests_of(questions);
    const double n_questions = static_cast<double>(questions.size());

    print("Part 1: one padded batch == the harness scoring (one request at a time)");
    GPTModel& m = gpt("gpt");
    const i64 T = m.T;
    double t0 = now();
    const std::vector<std::vector<double>> rolling = score_rolling(m, requests);
    const double t_batch = now() - t0;
    t0 = now();
    std::vector<std::vector<double>> one_by_one;
    std::size_t n_chars = 0;
    for (const Request& r : requests)
        one_by_one.push_back(m.logprobs(r.context, r.continuation)), n_chars += one_by_one.back().size();
    const double t_single = now() - t0;
    const double gap = max_gap(rolling, one_by_one);
    print("  {} questions x 4 choices = {} requests, {} scored chars", questions.size(), requests.size(), n_chars);
    print("  max |log p_batch - log p_harness| over all {} chars = {:.1e}", n_chars, gap);
    if (!(gap < 1e-10)) throw std::logic_error("the batch gives other scores than the harness");
    print("  padded batches of 256 windows {:.0f} ms vs one request at a time {:.0f} ms ✔\n", t_batch * 1e3,
          t_single * 1e3);

    print("Part 2: the lm-eval request layout (one row per request, left-truncated)");
    t0 = now();
    const SingleWindow single = score_single_window(m, requests);
    const double t_rows = now() - t0;
    std::vector<Request> fitting;  // the same requests, with the context cut so that ctx + cont fits in T + 1
    for (const Request& r : requests) {
        const std::size_t room = static_cast<std::size_t>(T) + 1 - r.continuation.size();
        fitting.push_back({r.context.substr(r.context.size() - room), r.continuation});
    }
    const double gap_fit = max_gap(score_single_window(m, fitting).logprobs, score_rolling(m, fitting));
    if (!(gap_fit < 1e-10)) throw std::logic_error("the two layouts disagree although the context is the same");
    print("  {} rows instead of {}: {:.0f} ms. When context + continuation fit in T + 1 = {}", requests.size(), n_chars,
          t_rows * 1e3, T + 1);
    print("  chars, both layouts give every char the same context: max |diff| {:.1e} ✔", gap_fit);
    std::vector<double> shift;
    for (std::size_t r = 0; r < requests.size(); ++r)
        shift.push_back(std::fabs(sum(single.logprobs[r]) - sum(rolling[r])));
    print("  Our 48-char contexts do NOT fit: in one row, the k-th continuation char from the end sees only");
    print("  T + 1 - k chars, so the choice's sum log p differs from per-char windows by up to {:.2f} nats",
          *std::max_element(shift.begin(), shift.end()));
    const Right with_rolling = score_rules(questions, rolling, rolling, single.greedy);
    const Right with_single = score_rules(questions, single.logprobs, single.logprobs, single.greedy);
    i64 flips = 0;
    for (std::size_t q = 0; q < questions.size(); ++q) flips += with_rolling.at("sum")[q] != with_single.at("sum")[q];
    print("  (mean {:.2f}); multiple-choice decisions that change: {} of {}.\n", mean(shift), flips, questions.size());

    print("Part 3: scoring rules on tasks/mc.jsonl (accuracy, 95% Wilson interval)");
    std::vector<Request> neutral;
    for (const Request& r : requests) neutral.push_back({NEUTRAL, r.continuation});
    print("  {:16}{:>20}{:>20}{:>20}{:>20}", "model", "sum (acc)", "mean (acc_norm)", "pmi", "greedy");
    Dict<std::string, Right> per_model;
    for (const std::string spec : {"gpt", "gpt@steps=300", "gpt-full"}) {
        GPTModel& g = gpt(spec);
        const Right right = score_rules(questions, score_rolling(g, requests), score_rolling(g, neutral),
                                        score_single_window(g, requests).greedy);
        std::string cells;
        for (const auto& [rule, ok] : right) {
            const double hits = static_cast<double>(std::count(ok.begin(), ok.end(), true));
            const Interval w = wilson_interval(hits, n_questions);
            cells += f("{:>20}", f("{:.3f} [{:.2f}, {:.2f}]", hits / n_questions, w.lo, w.hi));
        }
        print("  {:16}{}", spec, cells);
        per_model[spec] = right;
    }
    std::vector<bool> longest;  // is the right answer longer than every other choice?
    for (const Question& q : questions) {
        std::size_t other = 0;
        for (std::size_t c = 0; c < q.choices.size(); ++c)
            if (static_cast<i64>(c) != q.answer) other = std::max(other, q.choices[c].size());
        longest.push_back(q.choices[static_cast<std::size_t>(q.answer)].size() > other);
    }
    const auto n_longest = std::count(longest.begin(), longest.end(), true);
    print("\n  gpt@steps=300 on the {} questions whose right answer is the LONGEST choice:", n_longest);
    for (const std::string rule : {"sum", "mean", "pmi"}) {
        const std::vector<bool>& ok = per_model.at("gpt@steps=300").at(rule);
        std::vector<double> on_longest, on_rest;
        for (std::size_t q = 0; q < questions.size(); ++q) (longest[q] ? on_longest : on_rest).push_back(ok[q]);
        print("    {:5} {:.2f} on those, {:.2f} on the other {}", rule, mean(on_longest), mean(on_rest),
              on_rest.size());
    }
    print("  Sum log p charges every extra character, so long right answers lose; the mean");
    print("  removes that penalty but can favour long fluent wrong answers. No rule is free.\n");

    print("Part 4: one model, one text, different bits/char (window T = {})", T);
    const std::string text = load_story();
    const i64 off = split_offset(text);
    const std::vector<i64> all = m.encode(text), training(all.begin(), all.begin() + off);
    print("  {:16} {:9}{:>20}{:>20}{:>20}", "model", "text", f("stride {}", T), f("stride {}", T / 2), "stride 1");
    for (const std::string spec : {"gpt", "gpt@steps=300"})
        for (const bool held : {true, false}) {
            std::string cells;
            for (const i64 stride : {T, T / 2, i64{1}}) {
                const Strided s = held ? score_with_stride(gpt(spec), all, off, stride)
                                       : score_with_stride(gpt(spec), training, T, stride);
                cells += f("{:>20}", f("{:.3f} (ctx {:4.1f})", s.bits_per_char, s.context));
            }
            print("  {:16} {:9}{}", spec, held ? "held-out" : "train", cells);
        }
    print("  ctx = mean number of context chars per scored char. Same weights, same text:");
    print("  the number moves with the stride, so always report the stride you used.");
}
