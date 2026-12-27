#pragma once
/// @file
/// Batched log-likelihood evaluation: the "loglikelihood" request of lm-evaluation-harness (Gao et
/// al.), behind every multiple-choice benchmark (MMLU, HellaSwag, ARC, ...): no generation, just
/// "how likely is each answer?". (README section 9.)
///
/// 1. ONE BATCH. Score every (context, choice) of tasks/mc.jsonl with one padded batch, and check
///    that every per-character log-prob equals the scoring of the harness (GPTModel::logprobs: one
///    request at a time, one window per character).
/// 2. THE lm-eval WAY. One row per request: context + continuation, left-truncated to the model's
///    window, right-padded, a mask selects the continuation positions:
///        input = the last T + 1 characters of (ctx + cont), without the last one
///        targets = the same characters, shifted by one
///    T times fewer rows than one window per character, at the price of LESS context for the first
///    characters of the continuation. We measure both effects.
/// 3. SCORING RULES for multiple choice, on the same log-probs:
///        sum      Σ log p(choice chars)          lm-eval "acc"; penalizes long choices
///        mean     Σ log p / len(choice)          lm-eval "acc_norm" (length in characters)
///        pmi      Σ log p(choice | ctx) - Σ log p(choice | neutral ctx)
///                 (how much the CONTEXT raised the choice's probability)
///        greedy   is the choice exactly what greedy decoding would produce?
/// 4. PERPLEXITY WINDOWS. bits/char of the held-out text with windows that don't overlap (what
///    evaluate() in ../transformer/transformer.hpp does) vs a sliding window with stride s: same
///    model, same text, different number.

#include <numeric>

#include "common/json.hpp"
#include "evals/models.hpp"

namespace evals {

inline const std::string NEUTRAL = "\n\n";  ///< "no context": the start of a paragraph

struct Request {
    std::string context, continuation;
};

/// A multiple-choice question; `answer` is the number of the right choice.
struct Question {
    std::string context;
    std::vector<std::string> choices;
    i64 answer;
};
inline std::vector<Question> load_questions() {
    std::vector<Question> out;
    for (const Json& q : Json::parse_lines(read_file(repo_path("evals/tasks/mc.jsonl")))) {
        out.push_back({q["context"].str(), {}, q["answer"].integer()});
        for (const Json& c : q["choices"].items()) out.back().choices.push_back(c.str());
    }
    return out;
}
/// One request per choice, in order.
inline std::vector<Request> requests_of(const std::vector<Question>& questions) {
    std::vector<Request> out;
    for (const Question& q : questions)
        for (const std::string& c : q.choices) out.push_back({q.context, c});
    return out;
}

/// One character to predict: the characters it may look at (at most T) and its own id.
struct Target {
    std::vector<i64> window;
    i64 id;
};
/// log p of every target, given its own window. All windows go through the model as right-padded
/// rows: with a causal mask, padding AFTER the last character of a window cannot change the scores
/// at that character.
inline std::vector<double> score_targets(const GPTModel& m, const std::vector<Target>& targets) {
    const i64 batch = 256, n = static_cast<i64>(targets.size());  // rows per forward pass, so that memory stays small
    std::vector<double> out(targets.size());
    parallel_for((n + batch - 1) / batch, 1, [&](i64 first, i64 last) {
        transformer::GPT<double> gpt = m.gpt;  // a copy per thread: forward() writes into the layers
        for (i64 lo = first * batch; lo < std::min(n, last * batch); lo += batch) {
            const i64 rows = std::min(batch, n - lo);
            ArrI x({rows, m.T});  // 0 = padding: any character would do
            for (i64 r = 0; r < rows; ++r)
                std::copy(targets[lo + r].window.begin(), targets[lo + r].window.end(), x.begin() + r * m.T);
            const ArrD z = gpt.forward(x);  // (rows, T, V)
            ArrD at_end({rows, z.dim(2)});
            for (i64 r = 0; r < rows; ++r)
                at_end.set_row(r, z.row(r).row(static_cast<i64>(targets[lo + r].window.size()) - 1));
            const ArrD lp = log_softmax(at_end);
            for (i64 r = 0; r < rows; ++r) out[lo + r] = lp(r, targets[lo + r].id);
        }
    });
    return out;
}

/// Every character of every continuation gets its OWN window: the T characters right before it.
/// Returns the log-probs of each request (the same numbers as GPTModel::logprobs).
inline std::vector<std::vector<double>> score_rolling(GPTModel& m, const std::vector<Request>& requests) {
    std::vector<Target> targets;
    std::vector<std::size_t> owner;
    for (std::size_t r = 0; r < requests.size(); ++r) {
        const std::vector<i64> ids = m.encode(requests[r].context + requests[r].continuation);
        const i64 first = static_cast<i64>(m.encode_prompt(requests[r].context).size());
        for (i64 t = first; t < static_cast<i64>(ids.size()); ++t) {
            targets.push_back({{ids.begin() + std::max<i64>(0, t - m.T), ids.begin() + t}, ids[t]});
            owner.push_back(r);
        }
    }
    const std::vector<double> lp = score_targets(m, targets);
    std::vector<std::vector<double>> out(requests.size());
    for (std::size_t j = 0; j < lp.size(); ++j) out[owner[j]].push_back(lp[j]);
    return out;
}

struct SingleWindow {
    std::vector<std::vector<double>> logprobs;  ///< per request, per character of the continuation
    std::vector<bool> greedy;                   ///< is the continuation what greedy decoding gives?
};
/// lm-evaluation-harness style: ONE row per request.
inline SingleWindow score_single_window(GPTModel& m, const std::vector<Request>& requests) {
    std::vector<std::vector<i64>> rows;
    std::vector<i64> lengths;
    for (const Request& r : requests) {
        std::vector<i64> ids = m.encode(r.context + r.continuation);
        const i64 n = static_cast<i64>(m.encode(r.continuation).size());
        if (n > m.T) throw std::invalid_argument("continuation longer than the window");
        ids.erase(ids.begin(), ids.end() - std::min<i64>(m.T + 1, static_cast<i64>(ids.size())));
        rows.push_back(std::move(ids)), lengths.push_back(n);
    }
    // Longest row first, as lm-eval does: a batch that does not fit in memory then fails at once.
    std::vector<i64> order(rows.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) { return rows[a].size() > rows[b].size(); });

    const i64 B = static_cast<i64>(rows.size());
    ArrI x({B, m.T}), y({B, m.T});
    Mask mask({B, m.T});  // 1 where a character of the continuation is predicted
    for (i64 b = 0; b < B; ++b) {
        const std::vector<i64>& ids = rows[order[b]];
        const i64 last = static_cast<i64>(ids.size()) - 1;
        std::copy(ids.begin(), ids.end() - 1, x.begin() + b * m.T);
        std::copy(ids.begin() + 1, ids.end(), y.begin() + b * m.T);
        for (i64 t = last - lengths[order[b]]; t < last; ++t) mask(b, t) = 1;
    }
    const ArrD lp = log_softmax(m.gpt.forward(x));  // (B, T, V)
    const ArrI best = argmax(lp, -1);               // (B, T)
    SingleWindow out{std::vector<std::vector<double>>(rows.size()), std::vector<bool>(rows.size(), true)};
    for (i64 b = 0; b < B; ++b)
        for (i64 t = 0; t < m.T; ++t) {
            if (!mask(b, t)) continue;
            out.logprobs[order[b]].push_back(lp(b, t, y(b, t)));
            if (best(b, t) != y(b, t)) out.greedy[order[b]] = false;
        }
    return out;
}

/// Which questions each scoring rule gets right.
using Right = Dict<std::string, std::vector<bool>>;
inline Right score_rules(const std::vector<Question>& questions, const std::vector<std::vector<double>>& lp,
                         const std::vector<std::vector<double>>& lp_neutral, const std::vector<bool>& greedy) {
    Right right;
    std::size_t j = 0;  // the request of the first choice
    for (const Question& q : questions) {
        std::vector<double> total, average, pmi;
        i64 greedy_choices = 0;
        for (std::size_t c = 0; c < q.choices.size(); ++c) {
            total.push_back(sum(lp[j + c]));
            average.push_back(mean(lp[j + c]));
            pmi.push_back(sum(lp[j + c]) - sum(lp_neutral[j + c]));
            greedy_choices += greedy[j + c];
        }
        right["sum"].push_back(argmax(total) == q.answer);
        right["mean"].push_back(argmax(average) == q.answer);
        right["pmi"].push_back(argmax(pmi) == q.answer);
        right["greedy"].push_back(greedy[j + static_cast<std::size_t>(q.answer)] && greedy_choices == 1);
        j += q.choices.size();
    }
    return right;
}

struct Strided {
    double bits_per_char, context;  ///< context: how many characters a scored character sees on average
};
/// bits/char of ids[first:] scored with windows of T characters that start every `stride`
/// characters: each target is scored once, by the first window that contains it, so it sees between
/// T - stride + 1 and T characters. stride = T is windows that don't overlap (the first character of
/// each window sees 1 character); stride = 1 gives every target the full window.
inline Strided score_with_stride(GPTModel& m, const std::vector<i64>& ids, i64 first, i64 stride) {
    std::vector<Target> targets;
    std::vector<double> contexts;
    for (i64 t = first; t < static_cast<i64>(ids.size()); ++t) {
        // The first multiple of the stride that is at most T characters away.
        const i64 start = t <= m.T ? 0 : (t - m.T + stride - 1) / stride * stride;
        targets.push_back({{ids.begin() + start, ids.begin() + t}, ids[t]});
        contexts.push_back(static_cast<double>(t - start));
    }
    return {bits_per_char(-sum(score_targets(m, targets)), static_cast<i64>(targets.size())), mean(contexts)};
}

}  // namespace evals
