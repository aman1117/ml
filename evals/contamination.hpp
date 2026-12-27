#pragma once
/// @file
/// Contamination: is the eval set inside the training data? (README section 12.)
///
/// Our "held-out" split is the last 7 paragraphs of the story, never trained on. But the story
/// repeats itself ("Good morning," said the keeper. "Will you come in and see the light?" appears
/// near the start AND at the end), so some held-out examples are verbatim copies of training text.
/// This is exactly what happens when a web-scale pretraining crawl contains a benchmark, or when a
/// fine-tuning set is built from the same logs as its test set.
///
/// Detection (the GPT-3 recipe, Brown et al. 2020, simplified): normalize text to lowercase words
/// without punctuation, collect every n-gram (n words in a row) of the TRAINING text, and flag an
/// eval example if any of its n-grams is in that set. Examples shorter than n words are flagged if
/// the whole example appears in the training text, but only if they have at least MIN_WORDS words:
/// the one-word sentence "Rain." appears inside the training text ("the rain beat on the windows")
/// without being a copy of anything. We try n = 13 (GPT-3, conservative) and n = 8 (catches shorter
/// copies).
///
/// Then the point of the exercise: score the model separately on clean and contaminated examples.
/// If the contaminated ones score much higher, your headline number is inflated by memorization, and
/// only the clean subset measures generalization.

#include <string_view>
#include <unordered_set>

#include "evals/harness.hpp"

namespace evals {

inline const std::vector<i64> NGRAMS = {13, 8};
inline constexpr i64 MIN_WORDS = 4;  ///< shorter examples are too short to call contaminated

inline std::vector<std::string> words_of(const std::string& text) { return split(normalize_answer(text, false)); }

/// Every run of n words, joined by spaces.
inline std::vector<std::string> ngrams(const std::vector<std::string>& words, i64 n) {
    std::vector<std::string> out;
    for (auto first = words.begin(); words.end() - first >= n; ++first) out.push_back(join({first, first + n}, " "));
    return out;
}

/// The text of the training split, prepared for the search.
struct TrainingText {
    std::string words;  ///< with a space at both ends, so that " rain " only matches a whole word
    std::unordered_set<std::string> grams;
    i64 n;

    explicit TrainingText(i64 n) : n(n) {
        const std::string text = load_story();
        const std::vector<std::string> all = words_of(text.substr(0, static_cast<std::size_t>(split_offset(text))));
        words = " " + join(all, " ") + " ";
        for (std::string& g : ngrams(all, n)) grams.insert(std::move(g));
    }
    /// The words that an example shares with the training text, or nothing if it is clean.
    std::optional<std::string> match(const std::vector<std::string>& example) const {
        if (static_cast<i64>(example.size()) >= n) {
            for (const std::string& g : ngrams(example, n))
                if (grams.contains(g)) return g;
            return std::nullopt;
        }
        const std::string whole = join(example, " ");
        if (static_cast<i64>(example.size()) < MIN_WORDS || !contains(words, " " + whole + " ")) return std::nullopt;
        return whole;
    }
};

/// What the model sees for this example: context + answer (the first context word may be cut in half
/// by the 64-character window, so it is dropped).
inline std::string example_text(const Record& r, const std::string& task) {
    if (task == "bpc") return r.target.str();
    const std::size_t space = r.input.find(' ');
    return r.input.substr(space == std::string::npos ? 0 : space + 1) + r.target.str();
}

struct Group {
    i64 n;
    double mean;
    Interval ci;
};
/// Mean score of some examples, with a 95% CI: the bootstrap, or the Wilson interval for right /
/// wrong scores. (With 4 right answers out of 4, every resample is 4 out of 4 too. The bootstrap
/// interval would have the width 0 and claim to be certain.)
inline Group group_of(const std::vector<double>& x) {
    const i64 n = static_cast<i64>(x.size());
    if (n < 2) return {n, mean(x), {std::nan(""), std::nan("")}};
    if (is_binary(x)) return {n, mean(x), wilson_interval(sum(x), static_cast<double>(n))};
    const Bootstrap b = bootstrap_ci(x, 2000);
    return {n, mean(x), {b.lo, b.hi}};
}

/// One task checked with one n-gram length.
struct Contamination {
    std::string task;
    i64 n;
    Records held;                                     ///< the held-out examples
    std::vector<std::optional<std::string>> matches;  ///< for each of them: the shared words, if any
    Group clean, contaminated;
    double overall, train_mean;  ///< all held-out examples; the training split

    i64 flagged() const { return contaminated.n; }
};

inline std::vector<Contamination> analyze(const std::string& model) {
    std::vector<Contamination> out;
    for (const std::string task : {"next_word", "bpc"}) {
        const Records recs = load_or_run(task, model).records;
        const double train_mean = mean(scores_of(of_split(recs, "train")));
        for (const i64 n : NGRAMS) {
            const TrainingText training(n);
            Contamination c{task, n, of_split(recs, "heldout"), {}, {}, {}, 0, train_mean};
            std::vector<double> clean, contaminated;
            for (const Record& r : c.held) {
                c.matches.push_back(training.match(words_of(example_text(r, task))));
                (c.matches.back() ? contaminated : clean).push_back(r.score);
            }
            c.clean = group_of(clean), c.contaminated = group_of(contaminated), c.overall = mean(scores_of(c.held));
            out.push_back(std::move(c));
        }
    }
    return out;
}
inline const Contamination& find_result(const std::vector<Contamination>& results, std::string_view task, i64 n) {
    return *std::find_if(results.begin(), results.end(),
                         [&](const Contamination& c) { return c.task == task && c.n == n; });
}

inline void report(const std::vector<Contamination>& results, const std::string& model) {
    const std::string text = load_story();
    const i64 off = split_offset(text);
    print("training text: {} chars ({} words); held-out examples are checked against it.\n", off,
          words_of(text.substr(0, static_cast<std::size_t>(off))).size());
    for (const std::string task : {"next_word", "bpc"}) {
        print("{} ({}), model {}:", task,
              task == "bpc" ? "bits/char, lower is better" : "exact match, higher is better", model);
        for (const i64 n : NGRAMS) {
            const Contamination& r = find_result(results, task, n);
            const i64 total = static_cast<i64>(r.held.size());
            print("  {:2}-gram: {:3} of {} held-out examples flagged ({:.0%})", n, r.flagged(), total,
                  static_cast<double>(r.flagged()) / static_cast<double>(total));
            print("           clean        {:.3f} [{:.3f}, {:.3f}]  (n = {})", r.clean.mean, r.clean.ci.lo,
                  r.clean.ci.hi, r.clean.n);
            print("           contaminated {:.3f} [{:.3f}, {:.3f}]  (n = {})", r.contaminated.mean,
                  r.contaminated.ci.lo, r.contaminated.ci.hi, r.contaminated.n);
        }
        const Contamination& r = find_result(results, task, 13);
        print("  for reference: all held-out {:.3f}, in-training examples {:.3f}\n", r.overall, r.train_mean);
    }

    const Contamination& r = find_result(results, "bpc", 13);
    print("Flagged held-out sentences (13-gram), with the training n-gram that matched:");
    std::vector<std::string> too_short;
    for (std::size_t i = 0; i < r.held.size(); ++i) {
        const std::string& sentence = r.held[i].target.str();
        if (r.matches[i])
            print("  {:.2f} bits/char  {:64} <- '{}'", r.held[i].score, repr(sentence.substr(0, 60)),
                  r.matches[i]->substr(0, 50));
        if (static_cast<i64>(words_of(sentence).size()) < MIN_WORDS) too_short.push_back(sentence);
    }
    if (!too_short.empty())
        print(
            "  (too short to judge, counted as clean: {}; with no minimum length, 'rain' would match "
            "'the rain beat on the windows', a false positive)",
            too_short);
    print("\nThe lesson: the contaminated examples are the 'easy' ones because the model has seen them.");
    print("Report the clean subset separately, or remove the contaminated examples from the eval set.");
}

}  // namespace evals
