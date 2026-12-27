#pragma once
/// @file
/// LLM-as-a-judge from scratch: rubric prompts, pairwise and pointwise grading, position-swap
/// debiasing, majority voting, and the step everybody skips: measuring the judge against HUMAN
/// labels before trusting it. (README section 11.)
///
/// The labeled set is evals/tasks/judge_pairs.jsonl: 40 questions about the story, each with a
/// reference answer, two candidate answers (A, B) and a human verdict (A, B or tie). It
/// deliberately contains the cases that fool judges: long fluent WRONG answers vs short right ones,
/// and pairs that only differ in length (ties).
///
/// The default judge is SIMULATED so the lesson is reproducible offline: a deterministic function
/// with the two biases Zheng et al. (2023) measured in GPT-4 / Claude judges, plus noise. Each one
/// is a knob you can turn:
///     quality     token F1 of the answer against the reference (a reference-guided grader)
///     position    + position bias to whichever answer is shown FIRST
///     verbosity   + verbosity bias per doubling of the answer's length vs the reference
///     noise       + noise · N(0, 1), a different draw per sample (like temperature > 0)
/// A real judge (HttpJudge) goes through exactly the same protocol code.

#include <filesystem>

#include "common/hash.hpp"
#include "common/json.hpp"
#include "common/net.hpp"
#include "common/process.hpp"
#include "evals/eval_stats.hpp"

namespace evals {

inline const std::string PAIRWISE_RUBRIC =
    R"(You are an impartial judge. Compare two answers to a question about a short story.

[Question]
{}
[Reference answer]
{}
[Answer A]
{}
[Answer B]
{}

Judge which answer is more CORRECT and more faithful to the reference. An answer
that adds details not in the story is wrong. Do not let the order of the answers,
their length, or their style influence you. If both are equally correct (or equally
wrong), it is a tie. Explain in one or two sentences, then output exactly one of:
[[A]] if A is better, [[B]] if B is better, [[C]] for a tie.)";

inline const std::string POINTWISE_RUBRIC =
    R"(You are an impartial judge. Rate the answer to a question about a short story.

[Question]
{}
[Reference answer]
{}
[Answer]
{}

10 = fully correct and faithful to the reference, 5 = partly correct, 1 = wrong or
invented. Length and style do not matter. Explain briefly, then output "Rating: [[n]]".)";

/// Two answers to one question, and which of them a human prefers: "A", "B" or "tie".
struct Pair {
    std::string question, reference, answer_a, answer_b, human, kind;
};
inline std::vector<Pair> load_pairs() {
    std::vector<Pair> pairs;
    for (const Json& p : Json::parse_lines(read_file(repo_path("evals/tasks/judge_pairs.jsonl"))))
        pairs.push_back({p["question"].str(), p["reference"].str(), p["answer_a"].str(), p["answer_b"].str(),
                         p["human"].str(), p["kind"].str()});
    return pairs;
}

// ---------------------------------------------------------------- judges

class Judge {
  public:
    virtual ~Judge() = default;
    /// "A" if the answer shown first is better, "B" if the second one is, or "tie". `sample` numbers
    /// the times the same question is asked: a noisy judge may answer differently each time.
    virtual std::string pairwise(const std::string& question, const std::string& reference, const std::string& first,
                                 const std::string& second, i64 sample = 0) = 0;
    /// A rating from 1 to 10. There is no "first" answer here, so no position bias.
    virtual i64 pointwise(const std::string& question, const std::string& reference, const std::string& answer,
                          i64 sample = 0) = 0;
    std::string name;
};

struct Biases {
    double position = 0.3, verbosity = 0.2, noise = 0.15;
};
/// A deterministic stand-in for an LLM judge with KNOWN biases.
class SimulatedJudge : public Judge {
  public:
    explicit SimulatedJudge(const Biases& biases = {}, i64 seed = 0, double tie_margin = 0.08)
        : b_(biases), seed_(seed), tie_margin_(tie_margin) {
        name = f("simulated(position {}, verbosity {}, noise {})", b_.position, b_.verbosity, b_.noise);
    }
    std::string pairwise(const std::string& question, const std::string& reference, const std::string& first,
                         const std::string& second, i64 sample = 0) override {
        const double margin = appeal(first, reference) - appeal(second, reference) + b_.position +
                              b_.noise * draw(f("pair|{}|{}|{}|{}", question, first, second, sample));
        if (std::fabs(margin) < tie_margin_) return "tie";
        return margin > 0 ? "A" : "B";
    }
    i64 pointwise(const std::string& question, const std::string& reference, const std::string& answer,
                  i64 sample = 0) override {
        const double s = appeal(answer, reference) + b_.noise * draw(f("point|{}|{}|{}", question, answer, sample));
        return std::clamp<i64>(round_even(1 + 9 * s), 1, 10);
    }

  private:
    /// What this judge "likes": correctness (F1 vs the reference) + length.
    double appeal(const std::string& answer, const std::string& reference) const {
        const auto words = [](const std::string& s) {
            return static_cast<double>(std::max<std::size_t>(1, split(s).size()));
        };
        return token_f1(answer, reference) + b_.verbosity * std::log2(words(answer) / words(reference));
    }
    /// A standard normal number that depends only on what is judged, on the sample and on the seed.
    double draw(const std::string& what) const { return Generator(crc32(f("{}|{}", what, seed_))).standard_normal(); }

    Biases b_;
    i64 seed_;
    double tie_margin_;
};

/// Any OpenAI-compatible /chat/completions endpoint, e.g. a local llama.cpp, vLLM or Ollama server.
class HttpJudge : public Judge {
  public:
    HttpJudge(const std::string& base_url, std::string api_key, std::string model)
        : url_(rstrip(base_url, "/") + "/chat/completions"), key_(std::move(api_key)), model_(std::move(model)) {
        name = "http(" + model_ + ")";
    }
    std::string pairwise(const std::string& question, const std::string& reference, const std::string& first,
                         const std::string& second, i64 = 0) override {
        std::string verdict = "tie";
        for (const std::string& v : bracketed(ask(f(PAIRWISE_RUBRIC, question, reference, first, second)))) {
            if (v == "A" || v == "B") verdict = v;
            else if (v == "C") verdict = "tie";
        }
        return verdict;
    }
    i64 pointwise(const std::string& question, const std::string& reference, const std::string& answer,
                  i64 = 0) override {
        i64 rating = 5;
        for (const std::string& v : bracketed(ask(f(POINTWISE_RUBRIC, question, reference, answer))))
            if (!v.empty() && v.size() < 4 && v.find_first_not_of("0123456789") == std::string::npos)
                rating = std::stoi(v);
        return rating;
    }

  private:
    /// The texts between [[ and ]].
    static std::vector<std::string> bracketed(const std::string& reply) {
        std::vector<std::string> out;
        for (std::size_t open = reply.find("[["); open != std::string::npos; open = reply.find("[[", open + 1)) {
            const std::size_t close = reply.find("]]", open);
            if (close != std::string::npos) out.push_back(reply.substr(open + 2, close - open - 2));
        }
        return out;
    }
    std::string ask(const std::string& prompt) const {
        const Json message = Json::object({{"role", "user"}, {"content", prompt}});
        const std::string body =
            Json::object({{"model", model_}, {"temperature", 0.0}, {"messages", Json::array({message})}}).dump();
        std::string reply;
        if (url_.starts_with("https://")) {
            // https needs encryption, which common/net.hpp does not have, so the system's curl sends
            // this request. It reads the key from the environment itself: a key on the command line
            // would be visible in the list of running programs.
            const std::string file = repo_path("evals/out/judge_request.json");
            write_file(file, body);
            const RunResult r =
                run_program({"curl", "--silent", "--show-error", "--fail-with-body", "--max-time", "60", "--variable",
                             "%OPENAI_API_KEY", "--expand-header", "Authorization: Bearer {{OPENAI_API_KEY}}",
                             "--header", "Content-Type: application/json", "--data-binary", "@" + file, url_});
            std::filesystem::remove(file);
            if (r.exit_code != 0) throw std::runtime_error(r.output.empty() ? "cannot run curl" : strip(r.output));
            reply = r.output;
        } else {
            const HttpResponse r = http_request(
                "POST", url_, body, {{"Content-Type", "application/json"}, {"Authorization", "Bearer " + key_}}, 60);
            if (r.status != 200)
                throw std::runtime_error(
                    f("HTTP {} {}: {}", r.status, http_reason(r.status), utf8_prefix(r.body, 200)));
            reply = r.body;
        }
        return Json::parse(reply)["choices"][0]["message"]["content"].str();
    }

    std::string url_, key_, model_;
};

// ---------------------------------------------------------------- protocols: how to ask, how to combine the answers

inline std::string flip(const std::string& verdict) { return verdict == "A" ? "B" : verdict == "B" ? "A" : "tie"; }

inline std::string majority(const std::vector<std::string>& votes) {
    const auto a = std::count(votes.begin(), votes.end(), "A"), b = std::count(votes.begin(), votes.end(), "B");
    return a > b ? "A" : b > a ? "B" : "tie";
}

using Verdicts = Dict<std::string, std::vector<std::string>>;  ///< protocol -> one verdict per pair
/// Every protocol's verdict on every pair, in the ORIGINAL A/B order.
inline Verdicts verdicts(Judge& judge, const std::vector<Pair>& pairs, i64 k = 5) {
    Verdicts out;
    for (const Pair& p : pairs) {
        std::vector<std::string> forward, backward;  // A shown first, B shown first
        for (i64 s = 0; s < k; ++s)
            forward.push_back(judge.pairwise(p.question, p.reference, p.answer_a, p.answer_b, s));
        for (i64 s = 0; s < k; ++s)
            backward.push_back(flip(judge.pairwise(p.question, p.reference, p.answer_b, p.answer_a, s)));
        out["single"].push_back(forward[0]);
        out["swapped"].push_back(backward[0]);
        // MT-Bench's conservative rule: a win only counts if it survives the swap.
        out["swap-debiased"].push_back(forward[0] == backward[0] ? forward[0] : "tie");
        out[f("majority-{}", k)].push_back(majority(forward));
        std::vector<std::string> both = forward;
        both.insert(both.end(), backward.begin(), backward.end());
        out[f("swap + majority-{}", k)].push_back(majority(both));
        const i64 a = judge.pointwise(p.question, p.reference, p.answer_a);
        const i64 b = judge.pointwise(p.question, p.reference, p.answer_b);
        out["pointwise"].push_back(a > b ? "A" : b > a ? "B" : "tie");
    }
    return out;
}

/// Bootstrap CI of kappa: with 40 items, the uncertainty is NOT small.
inline Interval kappa_ci(const std::vector<std::string>& human, const std::vector<std::string>& judged,
                         i64 n_boot = 2000, u64 seed = 0) {
    Generator rng(seed);
    std::vector<double> kappas;
    std::vector<std::string> h(human.size()), j(human.size());
    for (i64 b = 0; b < n_boot; ++b) {
        for (std::size_t i = 0; i < h.size(); ++i) {
            const i64 pick = rng.integers(static_cast<i64>(human.size()));
            h[i] = human[pick], j[i] = judged[pick];
        }
        kappas.push_back(cohens_kappa(h, j));
    }
    const Bootstrap ci = percentile_interval(kappas);
    return {ci.lo, ci.hi};
}

struct BiasReport {
    double consistency;   ///< how often the verdict stays the same after swapping A and B
    double first_wins;    ///< how often the answer shown first wins, among verdicts that are not ties
    double longer_judge;  ///< how often the longer answer wins, for the judge ...
    double longer_human;  ///< ... and for the human
};
inline BiasReport bias_report(Judge& judge, const std::vector<Pair>& pairs) {
    std::vector<double> consistent, first, longer_judge, longer_human;
    for (const Pair& p : pairs) {
        const std::string v1 = judge.pairwise(p.question, p.reference, p.answer_a, p.answer_b);
        // The order it is SHOWN in counts: here "A" means answer_b.
        const std::string v2 = judge.pairwise(p.question, p.reference, p.answer_b, p.answer_a);
        consistent.push_back(v1 == flip(v2));
        for (const std::string& v : {v1, v2})
            if (v != "tie") first.push_back(v == "A");
        const std::size_t len_a = split(p.answer_a).size(), len_b = split(p.answer_b).size();
        if (len_a == len_b || v1 == "tie") continue;
        const std::string longer = len_a > len_b ? "A" : "B";
        longer_judge.push_back(v1 == longer);
        if (p.human != "tie") longer_human.push_back(p.human == longer);
    }
    return {mean(consistent), mean(first), mean(longer_judge), mean(longer_human)};
}

struct ProtocolScore {
    double kappa;
    Interval ci;
    double agree, ties;
};
struct JudgeReport {
    Dict<std::string, ProtocolScore> table;
    BiasReport bias;
};
/// Compare every protocol with the human labels.
inline JudgeReport evaluate(Judge& judge, const std::vector<Pair>& pairs, i64 k = 5, bool verbose = true) {
    std::vector<std::string> human;
    for (const Pair& p : pairs) human.push_back(p.human);
    JudgeReport r;
    for (const auto& [protocol, v] : verdicts(judge, pairs, k)) {
        const double ties = static_cast<double>(std::count(v.begin(), v.end(), "tie")) / static_cast<double>(v.size());
        r.table[protocol] = {cohens_kappa(human, v), kappa_ci(human, v), raw_agreement(human, v), ties};
    }
    r.bias = bias_report(judge, pairs);
    if (!verbose) return r;

    const Dict<std::string, i64> labels = tally(human);
    print("judge: {}\n{} labeled pairs; human verdicts: A {}, B {}, tie {}\n", judge.name, pairs.size(),
          labels.get("A"), labels.get("B"), labels.get("tie"));
    print("  {:22} {:>6}  {:>18}  {:>9}  {:>5}", "protocol", "kappa", "95% CI (bootstrap)", "agreement", "ties");
    for (const auto& [protocol, s] : r.table)
        print("  {:22} {:6.3f}  [{:+.2f}, {:+.2f}]       {:7.1%}  {:5.0%}", protocol, s.kappa, s.ci.lo, s.ci.hi,
              s.agree, s.ties);
    print("\n  position consistency (same verdict after swapping A and B): {:.0%}", r.bias.consistency);
    print("  first-shown answer wins {:.0%} of non-tie verdicts (an unbiased judge: ~50%)", r.bias.first_wins);
    print("  longer answer wins {:.0%} of the judge's decisions vs {:.0%} of the human's", r.bias.longer_judge,
          r.bias.longer_human);
    return r;
}

struct SweepRow {
    double position_bias;
    Dict<std::string, double> kappa;  ///< per protocol
};
/// Mean kappa of each protocol (over `seeds` judge seeds, i.e. different noise draws) as the
/// position bias grows, verbosity and noise fixed.
inline std::vector<SweepRow> sweep(const std::vector<Pair>& pairs, i64 k = 5, double verbosity = 0.2,
                                   double noise = 0.15, i64 seeds = 20) {
    std::vector<std::string> human;
    for (const Pair& p : pairs) human.push_back(p.human);
    std::vector<SweepRow> rows;
    for (const double position : {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}) {
        Dict<std::string, std::vector<double>> kappas;
        for (i64 seed = 0; seed < seeds; ++seed) {
            SimulatedJudge judge({position, verbosity, noise}, seed);
            for (const auto& [protocol, v] : verdicts(judge, pairs, k))
                kappas[protocol].push_back(cohens_kappa(human, v));
        }
        SweepRow row{position, {}};
        for (const auto& [protocol, values] : kappas) row.kappa[protocol] = mean(values);
        rows.push_back(row);
    }
    return rows;
}

}  // namespace evals
