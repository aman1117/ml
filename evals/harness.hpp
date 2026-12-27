#pragma once
/// @file
/// A tiny eval harness from scratch: the part of lm-evaluation-harness / OpenAI evals / every
/// internal eval stack that actually matters, in one file. (README sections 3 and 14.)
///
///     Task      name + examples (JSONL) + prompt template + how to call the model + scorer (one
///               example -> score) + aggregation (scores -> metrics)
///     Model     anything with generate / logprobs / next_char_logits (models.hpp wraps the repo's
///               GPT, RNN and a bigram baseline)
///     run       deterministic per-example seeds, a response cache keyed on the model's weight
///               fingerprint, a per-example JSONL log (input, output, score, latency), and a summary
///               JSON with bootstrap and clustered error bars
///     compare   a PAIRED test of a new results file against a stored baseline; harness.cpp exits
///               with status 1 on a statistically significant regression (CI gate)
///
/// Tasks (evals/tasks/*.jsonl, built from ../rnn/input.txt by build_tasks(); "heldout" = paragraphs
/// the models never trained on, "train" = paragraphs they did):
///     bpc               bits per character of each sentence given the text before it
///     next_word         greedy-decode the next word of the story; exact match
///     next_word_sample  sample 20 next words at temperature 1 (held-out words); pass@k, pass^k
///     calibration       next-character confidence vs accuracy (ECE, Brier)
///     mc                hand-written multiple-choice completions, scored by log-likelihood

#include <filesystem>
#include <functional>
#include <optional>

#include "common/hash.hpp"
#include "common/json.hpp"
#include "evals/eval_stats.hpp"
#include "evals/models.hpp"

namespace evals {

inline const std::string RUN_DIR = repo_path("evals/out");
inline const std::vector<i64> PASS_KS = {1, 2, 5, 10, 20};

/// Part of every cache key. The weight fingerprint can't see changes to the DECODING code (sampler,
/// stop rule, windows): bump this when you change them, or the cache will happily serve answers
/// from the old code.
inline constexpr int CACHE_VERSION = 2;

// ---------------------------------------------------------------- tasks

/// One scored example: one line of evals/out/<task>/<model>.jsonl.
struct Record {
    std::string id, split;
    std::optional<i64> cluster;  ///< the paragraph: its questions succeed or fail together
    std::string input;
    Json target, output;  ///< output is null for tasks that generate no text
    double latency_ms = 0;
    bool cached = false;
    double score = 0;
    Json details = Json::object();  ///< what else the scorer reports, e.g. {"em_strict": 1.0, "f1": 1.0}

    /// One of the details as a number: r["f1"].
    double operator[](const std::string& key) const { return details.at(key).number(); }

    Json to_json() const {
        Json j = Json::object({{"id", id},
                               {"split", split},
                               {"cluster", cluster ? Json(*cluster) : Json()},
                               {"input", input},
                               {"target", target},
                               {"output", output},
                               {"latency_ms", latency_ms},
                               {"cached", cached},
                               {"score", score}});
        for (const auto& [key, value] : details.members()) j[key] = value;
        return j;
    }
    static Record from_json(const Json& j) {
        Record r;
        r.id = j["id"].str(), r.split = j["split"].str();
        if (!j["cluster"].is_null()) r.cluster = j["cluster"].integer();
        r.input = j["input"].str(), r.target = j["target"], r.output = j["output"];
        r.latency_ms = j["latency_ms"].number(), r.cached = j["cached"].boolean(), r.score = j["score"].number();
        bool detail = false;
        for (const auto& [key, value] : j.members()) {
            if (detail) r.details[key] = value;
            detail |= key == "score";  // everything after the score is a detail
        }
        return r;
    }
};
using Records = std::vector<Record>;

inline Records of_split(const Records& recs, const std::string& split) {
    Records out;
    std::copy_if(recs.begin(), recs.end(), std::back_inserter(out),
                 [&](const Record& r) { return split == "all" || r.split == split; });
    return out;
}
inline std::vector<double> scores_of(const Records& recs) {
    std::vector<double> x;
    for (const Record& r : recs) x.push_back(r.score);
    return x;
}
inline std::vector<double> details_of(const Records& recs, const std::string& key) {
    std::vector<double> x;
    for (const Record& r : recs) x.push_back(r[key]);
    return x;
}

/// What the harness asks the model for, and what the scorer then gets as its response.
enum class Call {
    generate,   ///< a list of completions
    logprobs,   ///< log p of every character of the target
    choices,    ///< the same for every answer of a multiple-choice question
    next_char,  ///< the probability of every character of the vocabulary
};

struct Task {
    std::string name, file, description;
    std::string prompt;  ///< template: "{context}" is replaced by that field of the example
    Call call;
    std::function<Json(const Json& example, const Json& response)> scorer;  ///< -> {"score": ..., details}
    std::function<Json(const Records&)> aggregate;  ///< -> corpus-level metrics beyond mean(score) ± CI
    std::string metric;                             ///< what "score" means
    bool higher_is_better = true;
    std::optional<GenerateOptions> sampling = std::nullopt;  ///< for Call::generate
    std::vector<std::string> splits = {};                    ///< only these splits (empty = all)

    std::string path() const { return repo_path("evals/tasks/" + file); }
    std::vector<Json> examples() const {
        std::vector<Json> out;
        for (const Json& ex : Json::parse_lines(read_file(path())))
            if (splits.empty() || std::find(splits.begin(), splits.end(), ex["split"].str()) != splits.end())
                out.push_back(ex);
        return out;
    }
    std::string call_name() const {
        static const std::vector<std::string> names = {"generate", "logprobs", "choices", "next_char"};
        return names[static_cast<std::size_t>(call)];
    }
    Json call_options() const {
        if (!sampling) return Json::object();
        return Json::object({{"n", sampling->n},
                             {"temperature", sampling->temperature},
                             {"max_chars", sampling->max_chars},
                             {"stop", sampling->stop}});
    }
    /// Hash of the examples AND of the task definition: changing the split filter or the sampling
    /// parameters must invalidate stored results just like editing the JSONL does.
    std::string hash() const {
        const Json definition = Json::array({prompt, call_name(), call_options(), splits});
        return hex(sha1(read_file(path()) + definition.canonical())).substr(0, 12);
    }
};

// ---------------------------------------------------------------- scorers: example + response -> score and details

inline std::vector<double> numbers(const Json& list) {
    std::vector<double> x;
    for (const Json& v : list.items()) x.push_back(v.number());
    return x;
}

inline Json score_bpc(const Json& ex, const Json& logprobs) {
    const std::string& target = ex["target"].str();
    const double nll = -sum(numbers(logprobs));
    const i64 n_chars = static_cast<i64>(utf8_len(target));
    return Json::object(
        {{"score", bits_per_char(nll, n_chars)}, {"nll_nats", nll}, {"n_chars", n_chars}, {"n_bytes", target.size()}});
}

inline Json score_next_word(const Json& ex, const Json& completions) {
    const std::string &out = completions[0].str(), &gold = ex["target"].str();
    return Json::object({{"score", normalized_exact_match(out, gold, false)},
                         {"em_strict", exact_match(out, gold)},
                         {"em_squad", normalized_exact_match(out, gold)},
                         {"f1", token_f1(out, gold, false)},
                         {"normalized", normalize_answer(out, false)}});
}

inline Json score_samples(const Json& ex, const Json& completions) {
    i64 c = 0;
    for (const Json& s : completions.items()) c += normalized_exact_match(s.str(), ex["target"].str(), false) == 1.0;
    const i64 n = static_cast<i64>(completions.size());
    Json j = Json::object({{"score", static_cast<double>(c) / static_cast<double>(n)}, {"n", n}, {"c", c}});
    for (const i64 k : PASS_KS) j[f("pass@{}", k)] = pass_at_k(n, c, k);
    for (const i64 k : PASS_KS) j[f("pass^{}", k)] = pass_hat_k(n, c, k);
    return j;
}

inline Json score_next_char(const Json& ex, const Json& probs) {
    const std::vector<double> p = numbers(probs);
    const i64 target = ex["target_id"].integer(), best = argmax(p);
    return Json::object({{"score", best == target ? 1.0 : 0.0},
                         {"pred_id", best},
                         {"conf", p[best]},
                         {"p_target", p[target]},
                         {"nll", -std::log(std::max(p[target], 1e-300))},
                         {"brier", brier_multiclass(ArrD({1, static_cast<i64>(p.size())}, p), ArrI::of({target}))}});
}

inline Json score_choices(const Json& ex, const Json& choice_logprobs) {
    std::vector<double> sums, means;
    std::vector<i64> lengths;
    for (const Json& lp : choice_logprobs.items()) sums.push_back(sum(numbers(lp))), means.push_back(mean(numbers(lp)));
    for (const Json& c : ex["choices"].items()) lengths.push_back(static_cast<i64>(utf8_len(c.str())));
    const i64 answer = ex["answer"].integer(), by_sum = argmax(sums), by_mean = argmax(means);
    return Json::object({{"score", by_sum == answer ? 1.0 : 0.0},
                         {"acc_norm", by_mean == answer ? 1.0 : 0.0},
                         {"pred_sum", by_sum},
                         {"pred_mean", by_mean},
                         {"sum_logprobs", sums},
                         {"choice_lens", lengths}});
}

// ---------------------------------------------------------------- aggregations: corpus-level metrics

/// Micro average: all bits divided by all characters, so long sentences count more. (The mean of
/// `score` gives every sentence the same weight.)
inline Json aggregate_bpc(const Records& recs) {
    double nll = 0;
    i64 chars = 0, bytes = 0;
    for (const Record& r : recs)
        nll += r["nll_nats"], chars += r.details["n_chars"].integer(), bytes += r.details["n_bytes"].integer();
    return Json::object({{"bits_per_char_micro", bits_per_char(nll, chars)},
                         {"bits_per_byte", bits_per_byte(nll, bytes)},
                         {"perplexity_per_char", perplexity(nll / static_cast<double>(chars))},
                         {"n_chars", chars}});
}
/// The mean of each of these details.
inline Json aggregate_means(const Records& recs, const std::vector<std::string>& keys) {
    Json j = Json::object();
    for (const std::string& key : keys) j[key] = mean(details_of(recs, key));
    return j;
}
inline Json aggregate_calibration(const Records& recs) {
    const std::vector<double> conf = details_of(recs, "conf"), correct = scores_of(recs);
    return Json::object({{"mean_conf", mean(conf)},
                         {"ece_width", ece(conf, correct)},
                         {"ece_mass", ece(conf, correct, 10, Binning::equal_mass)},
                         {"brier", mean(details_of(recs, "brier"))},
                         {"nll", mean(details_of(recs, "nll"))}});
}

inline std::vector<Task> make_tasks() {
    const auto means = [](std::vector<std::string> keys) {
        return [keys](const Records& recs) { return aggregate_means(recs, keys); };
    };
    std::vector<std::string> pass_keys;
    for (const char* kind : {"pass@", "pass^"})
        for (const i64 k : PASS_KS) pass_keys.push_back(kind + std::to_string(k));
    const GenerateOptions greedy_word{.n = 1, .temperature = 0.0, .max_chars = 20, .stop = " \n"};
    const GenerateOptions sampled_words{.n = 20, .temperature = 1.0, .max_chars = 20, .stop = " \n"};
    const std::vector<std::string> heldout_only = {"heldout"};
    return {
        {"bpc", "bpc.jsonl", "bits per character of each sentence, given the text before it", "{context}",
         Call::logprobs, score_bpc, aggregate_bpc, "bits/char (lower is better)", false},
        {"next_word", "next_word.jsonl", "greedy next word, normalized exact match", "{context}", Call::generate,
         score_next_word, means({"em_strict", "em_squad", "f1"}), "exact match (normalized)", true, greedy_word},
        // 20 samples per example: held-out words only, to stay fast
        {"next_word_sample", "next_word.jsonl", "20 sampled next words at T = 1: pass@k", "{context}", Call::generate,
         score_samples, means(pass_keys), "pass@1 (unbiased, n=20)", true, sampled_words, heldout_only},
        {"calibration", "calibration.jsonl", "next-char top-1 accuracy vs confidence", "{context}", Call::next_char,
         score_next_char, aggregate_calibration, "top-1 accuracy"},
        {"mc", "mc.jsonl", "multiple-choice continuation by log-likelihood", "{context}", Call::choices, score_choices,
         means({"acc_norm"}), "accuracy (sum of log-probs)"},
    };
}
inline const std::vector<Task>& tasks() {
    static const std::vector<Task> all = make_tasks();
    return all;
}
inline const Task& find_task(const std::string& name) {
    std::vector<std::string> names;
    for (const Task& t : tasks()) {
        if (t.name == name) return t;
        names.push_back(t.name);
    }
    stop(f("unknown task {!r}; choose from {}", name, join(names, ", ")));
}

// ---------------------------------------------------------------- running

/// Append-only JSONL file: [key, response] per line. The key includes the model's weight
/// fingerprint and every argument of the call (prompt, sampling parameters, seed), so a hit is
/// guaranteed to be the answer the model would give again.
class ResponseCache {
  public:
    explicit ResponseCache(std::string path) : path_(std::move(path)) {  // "" = keep nothing on disk
        if (path_.empty()) return;
        std::filesystem::create_directories(std::filesystem::path(path_).parent_path());
        if (!file_exists(path_)) return;
        for (const Json& line : Json::parse_lines(read_file(path_))) data_[line[0].str()] = line[1];
    }
    static std::string key(const Json& parts) { return hex(sha1(parts.canonical())); }
    const Json* find(const std::string& key) const {
        const auto it = data_.find(key);
        return it == data_.end() ? nullptr : &it->second;
    }
    void put(const std::string& key, const Json& response) {
        data_[key] = response;
        if (!path_.empty()) append_file(path_, Json::array({key, response}).dump() + "\n");
    }

  private:
    std::string path_;
    Dict<std::string, Json> data_;
};

/// Each example gets its own seed derived from (task, id, run seed), so its samples do not change
/// when you add, remove or reorder other examples.
inline u32 example_seed(const std::string& task, const std::string& id, i64 run_seed) {
    return crc32(f("{}|{}|{}", task, id, run_seed));
}

/// "{context}" -> the field "context" of the example.
inline std::string fill_template(const std::string& prompt, const Json& ex) {
    std::string out;
    for (std::size_t at = 0; at < prompt.size();) {
        const std::size_t open = prompt.find('{', at), close = prompt.find('}', open);
        if (close == std::string::npos) return out + prompt.substr(at);
        out += prompt.substr(at, open - at) + ex.at(prompt.substr(open + 1, close - open - 1)).str();
        at = close + 1;
    }
    return out;
}

inline Json call_model(Model& model, const Task& task, const std::string& prompt, const Json& ex, u64 seed) {
    switch (task.call) {
        case Call::generate: {
            GenerateOptions o = *task.sampling;
            o.seed = seed;
            return model.generate(prompt, o);
        }
        case Call::logprobs:
            return model.logprobs(prompt, ex["target"].str());
        case Call::choices: {
            Json all = Json::array();
            for (const Json& c : ex["choices"].items()) all.push_back(model.logprobs(prompt, c.str()));
            return all;
        }
        case Call::next_char:
            break;
    }
    return softmax(model.next_char_logits({prompt})).vec();
}

/// Every metric of one model on one task, per split.
inline Json summarize(const Records& recs, const Task& task) {
    std::set<std::string> splits;
    for (const Record& r : recs) splits.insert(r.split);
    std::vector<std::string> groups(splits.begin(), splits.end());
    if (groups.size() > 1) groups.insert(groups.begin(), "all");
    Json out = Json::object();
    for (const std::string& name : groups) {
        const Records rs = of_split(recs, name);
        const std::vector<double> x = scores_of(rs);
        std::vector<i64> clusters;
        for (const Record& r : rs)
            if (r.cluster) clusters.push_back(*r.cluster);
        const Bootstrap boot = bootstrap_ci(x, 2000);
        Json s =
            Json::object({{"n", rs.size()},
                          {"mean", mean(x)},
                          {"se", mean_se(x)},
                          {"ci95_bootstrap", std::vector<double>{boot.lo, boot.hi}},
                          {"se_clustered", clusters.size() == x.size() ? Json(clustered_se(x, clusters)) : Json()}});
        const Json extra = task.aggregate(rs);
        for (const auto& [key, value] : extra.members()) s[key] = value;
        out[name] = s;
    }
    return out;
}

inline void print_summary(const Json& s, const std::string& path) {
    print("\n{} | {} (weights {}) | {} examples | {} s | cache hits {}/{}", s["task"].str(), s["model"].str(),
          s["model_fingerprint"].str(), s["n"].integer(), s["elapsed_s"].number(), s["cache_hits"].integer(),
          s["n"].integer());
    print("  metric: {}", s["metric"].str());
    for (const auto& [split, r] : s["splits"].members()) {
        std::vector<std::string> extra;
        for (const auto& [key, value] : r.members())
            if (value.type() == Json::Real && key != "mean" && key != "se" && key != "se_clustered")
                extra.push_back(f("{} {:.3f}", key, value.number()));
        const Json& clustered = r["se_clustered"];
        print("  {:8} n={:4}  {:.3f}  95% CI [{:.3f}, {:.3f}]  SE {:.3f}{}", split, r["n"].integer(),
              r["mean"].number(), r["ci95_bootstrap"][0].number(), r["ci95_bootstrap"][1].number(), r["se"].number(),
              clustered.is_null() || clustered.number() == 0 ? "" : f(" clustered SE {:.3f}", clustered.number()));
        if (!extra.empty()) print("  {:8} {}", "", join(extra, "  "));
    }
    print("  -> {}", shown_path(path));
}

/// evals/out/<task>/<model>, without the ending: "gpt@steps=300" becomes "gpt_steps300".
inline std::string results_path(const std::string& task, const std::string& model,
                                const std::string& out_dir = RUN_DIR) {
    std::string safe;
    for (const char c : model) {
        if (c == '=') continue;
        const bool plain = std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '-';
        if (plain) safe += c;
        else if (safe.empty() || safe.back() != '_') safe += '_';
    }
    return out_dir + "/" + task + "/" + safe;
}

struct RunOptions {
    i64 seed = 0;
    bool use_cache = true;
    std::optional<i64> limit;  ///< only the first examples
    std::string out_dir = RUN_DIR;
    bool verbose = true;
};
/// Evaluate one model on one task; write <task>/<model>.jsonl + .summary.json. Returns the summary.
inline Json run_task(const Task& task, Model& model, const RunOptions& o = {}) {
    std::vector<Json> examples = task.examples();
    if (o.limit) examples.resize(std::min(examples.size(), static_cast<std::size_t>(std::max<i64>(0, *o.limit))));
    if (examples.empty()) stop(f("task {} has no examples to run", task.name));
    ResponseCache cache(o.use_cache ? o.out_dir + "/cache/" + model.fingerprint + ".jsonl" : "");
    const std::string base = results_path(task.name, model.name, o.out_dir);

    Records recs;
    i64 hits = 0;
    const double t0 = now();
    for (const Json& ex : examples) {
        const std::string prompt = fill_template(task.prompt, ex), id = ex["id"].str();
        const u32 seed = example_seed(task.name, id, o.seed);
        const std::string key =
            ResponseCache::key(Json::array({CACHE_VERSION, model.fingerprint, task.call_name(), prompt,
                                            ex.get("target"), ex.get("choices"), task.call_options(), seed}));
        const double t1 = now();
        const Json* known = cache.find(key);
        const Json response = known ? *known : call_model(model, task, prompt, ex, seed);
        if (!known) cache.put(key, response);
        hits += known != nullptr;
        const double latency = (now() - t1) * 1000;

        Record r;
        r.id = id, r.split = ex.get("split", "all").str();
        if (ex.contains("para")) r.cluster = ex["para"].integer();
        r.input = prompt, r.target = ex.get("target", ex.get("answer"));
        if (task.call == Call::generate) r.output = response.size() == 1 ? response[0] : response;
        r.latency_ms = round_to(latency, 3), r.cached = known != nullptr;
        r.details = task.scorer(ex, response);
        r.score = r["score"];
        r.details.erase("score");
        recs.push_back(std::move(r));
    }
    std::string lines;
    for (const Record& r : recs) lines += r.to_json().dump() + "\n";
    write_file(base + ".jsonl", lines);

    const Json summary = Json::object({{"task", task.name},
                                       {"model", model.name},
                                       {"model_fingerprint", model.fingerprint},
                                       {"task_file", task.file},
                                       {"task_sha1", task.hash()},
                                       {"seed", o.seed},
                                       {"metric", task.metric},
                                       {"higher_is_better", task.higher_is_better},
                                       {"results_file", std::filesystem::path(base).filename().string() + ".jsonl"},
                                       {"n", recs.size()},
                                       {"cache_hits", hits},
                                       {"elapsed_s", round_to(now() - t0, 2)},
                                       {"splits", summarize(recs, task)}});
    write_file(base + ".summary.json", summary.pretty());
    if (o.verbose) print_summary(summary, base + ".summary.json");
    std::fflush(stdout);
    return summary;
}

struct Run {
    Json summary;
    Records records;
};
inline Run load_results(const std::string& summary_path) {
    if (!file_exists(summary_path)) stop("no results at " + shown_path(summary_path) + " (run the task first)");
    Run run{Json::parse(read_file(summary_path)), {}};
    const std::filesystem::path log =
        std::filesystem::path(summary_path).parent_path() / run.summary["results_file"].str();
    for (const Json& line : Json::parse_lines(read_file(log.string()))) run.records.push_back(Record::from_json(line));
    return run;
}

/// Results of one model on one task: read the stored run if it was made with these exact weights and
/// this task file, otherwise run it.
inline Run load_or_run(const std::string& task_name, const std::string& spec, bool verbose = false) {
    const Task& task = find_task(task_name);
    const std::string path = results_path(task_name, spec) + ".summary.json";
    const std::unique_ptr<Model> model = get_model(spec, verbose);
    if (file_exists(path)) {
        Run stored = load_results(path);
        if (stored.summary["model_fingerprint"].str() == model->fingerprint &&
            stored.summary["task_sha1"].str() == task.hash())
            return stored;
    }
    RunOptions o;
    o.verbose = false;
    const Json s = run_task(task, *model, o);
    if (verbose) {
        const Json& splits = s["splits"];
        print("[harness] ran {} on {}: held-out {:.3f} ({} s)", task_name, spec,
              splits.get("heldout", splits.get("all"))["mean"].number(), s["elapsed_s"].number());
        std::fflush(stdout);
    }
    return load_results(path);
}

// ---------------------------------------------------------------- comparing against a baseline: the regression gate

struct Gate : Comparison {
    std::string task, metric, split, base, candidate;
    std::string decision;  ///< REGRESSION, IMPROVEMENT, NO SIGNIFICANT CHANGE or INCONCLUSIVE
    bool higher_is_better = true;
    double alpha = 0.05, mde = 0;
    std::optional<double> margin;
    bool passes() const { return decision != "REGRESSION" && decision != "INCONCLUSIVE"; }
};

inline void print_compare(const Gate& r) {
    print("\ncompare {} on split '{}': {} paired examples (metric: {}; {} is better)", r.task, r.split, r.n, r.metric,
          r.higher_is_better ? "higher" : "lower");
    print("  base {:>18}: {:.4f}", r.base, r.mean_a);
    print("  new  {:>18}: {:.4f}", r.candidate, r.mean_b);
    print("  new - base = {:+.4f}   paired bootstrap 95% CI [{:+.4f}, {:+.4f}]", r.diff, r.ci.lo, r.ci.hi);
    if (r.table)
        print("  both right {}, only base right {}, only new right {}, both wrong {}", r.table->both, r.table->a_only,
              r.table->b_only, r.table->neither);
    print("  {} p = {:.3g}   (an unpaired test would give p = {:.3g}; score correlation {:.2f})", r.test, r.p,
          r.p_unpaired, r.corr);
    print("  smallest change this comparison can reliably detect (80% power): ±{:.4f}", r.mde);
    const std::string note =
        r.decision == "INCONCLUSIVE" ? f(": the CI allows a drop larger than the margin {}", *r.margin) : "";
    print("  DECISION: {} at alpha = {}{} -> CI gate {}", r.decision, r.alpha, note,
          r.passes() ? "PASS (exit 0)" : "FAIL (exit 1)");
}

struct CompareOptions {
    std::string split;  ///< "" = heldout if there is one, else all
    double alpha = 0.05;
    std::optional<double> margin;  ///< also fail unless the CI rules out a drop bigger than this
    bool verbose = true;
};
/// Pair the two runs by example id and test new - base.
inline Gate compare(const std::string& base_path, const std::string& new_path, const CompareOptions& o = {}) {
    const Run a = load_results(base_path), b = load_results(new_path);
    const Json &sa = a.summary, &sb = b.summary;
    if (sa["task"] != sb["task"] || sa["task_sha1"] != sb["task_sha1"])
        stop(f("not the same eval: {}@{} vs {}@{}", sa["task"].str(), sa["task_sha1"].str(), sb["task"].str(),
               sb["task_sha1"].str()));
    const bool has_heldout = !of_split(a.records, "heldout").empty();
    const std::string split = !o.split.empty() ? o.split : has_heldout ? "heldout" : "all";
    std::map<std::string, double> in_a, in_b;
    for (const Record& r : of_split(a.records, split)) in_a[r.id] = r.score;
    for (const Record& r : of_split(b.records, split)) in_b[r.id] = r.score;
    std::vector<double> xa, xb;  // the scores of the examples in both runs, in the order of their ids
    for (const auto& [id, score] : in_a)
        if (const auto it = in_b.find(id); it != in_b.end()) xa.push_back(score), xb.push_back(it->second);
    if (xa.empty()) stop("the two runs have no example of split '" + split + "' in common");
    if (xa.size() < in_a.size() || xa.size() < in_b.size())
        eprint("warning: only {} examples are in both runs", xa.size());

    Gate r{compare_paired(xa, xb, o.alpha),
           sa["task"].str(),
           sa["metric"].str(),
           split,
           sa["model"].str(),
           sb["model"].str(),
           "NO SIGNIFICANT CHANGE",
           sa["higher_is_better"].boolean(),
           o.alpha,
           0,
           o.margin};
    r.mde = mde_paired(r.n, std::max(std_of(differences(xa, xb), 1), 1e-12), o.alpha);
    const double sign = r.higher_is_better ? 1.0 : -1.0;  // sign · difference > 0 means the new model is better
    const double worst_gain = std::min(sign * r.ci.lo, sign * r.ci.hi);
    if (r.p < o.alpha) r.decision = sign * r.diff > 0 ? "IMPROVEMENT" : "REGRESSION";
    if (o.margin && r.decision != "REGRESSION" && worst_gain < -*o.margin)
        r.decision = "INCONCLUSIVE";  // can't rule out a drop bigger than the margin
    if (o.verbose) print_compare(r);
    return r;
}

// ---------------------------------------------------------------- building the task files from the story

/// The sentences of a paragraph. Each one starts at a character that is not a space and ends at the
/// first . ! or ? with a space (or the end of the paragraph) behind it. A closing quote belongs to
/// the sentence.
inline std::vector<Span> sentence_spans(const std::string& paragraph) {
    const i64 n = static_cast<i64>(paragraph.size());
    const auto at = [&](i64 i) { return i < n ? paragraph[static_cast<std::size_t>(i)] : ' '; };
    std::vector<Span> spans;
    i64 start = 0;
    for (i64 i = 0; i < n; ++i) {
        if (i == start && at(i) == ' ') ++start;
        const bool stops = at(i) == '.' || at(i) == '!' || at(i) == '?';
        const i64 end = at(i + 1) == '"' ? i + 2 : i + 1;
        if (i <= start || !stops || at(end) != ' ') continue;
        spans.push_back({start, end});
        start = end;
        i = end - 1;
    }
    return spans;
}

/// Deterministically regenerate bpc / next_word / calibration .jsonl. (mc.jsonl and
/// judge_pairs.jsonl are hand-written and are not touched.)
inline void build_tasks() {
    const std::string text = load_story();
    const Vocab vocab = story_vocab();
    const i64 off = split_offset(text), n = static_cast<i64>(text.size());
    const auto between = [&](i64 lo, i64 hi) {
        return text.substr(static_cast<std::size_t>(lo), static_cast<std::size_t>(hi - lo));
    };
    const auto example = [&](const std::string& id, i64 pos, i64 para, i64 context, const std::string& target) {
        return Json::object({{"id", id},
                             {"split", pos >= off ? "heldout" : "train"},
                             {"para", para},
                             {"context", between(std::max<i64>(0, pos - context), pos)},
                             {"target", target}});
    };
    const auto write = [&](const std::string& name, const std::vector<Json>& rows) {
        std::string lines;
        for (const Json& r : rows) lines += r.dump({-1, ", ", ": ", false, false}) + "\n";
        write_file(repo_path("evals/tasks/" + name), lines);
        const auto held =
            std::count_if(rows.begin(), rows.end(), [](const Json& r) { return r["split"].str() == "heldout"; });
        print("  wrote tasks/{}: {} examples ({} heldout)", name, rows.size(), held);
    };

    std::vector<Json> sentences, words, characters;
    const std::vector<Span> paragraphs = paragraph_spans(text);
    for (std::size_t p = 0; p < paragraphs.size(); ++p)
        for (const Span& s : sentence_spans(between(paragraphs[p].start, paragraphs[p].end))) {
            const i64 start = paragraphs[p].start + s.start;
            if (start > 0)  // the very first sentence has no text before it
                sentences.push_back(example(f("s{:03}", sentences.size()), start, static_cast<i64>(p), 64,
                                            between(start, paragraphs[p].start + s.end)));
        }
    write("bpc.jsonl", sentences);

    const std::string space = " \n";
    for (std::size_t start = 0; (start = text.find_first_not_of(space, start)) != std::string::npos;) {
        const std::size_t end = std::min(text.find_first_of(space, start), text.size());
        const i64 pos = static_cast<i64>(start);
        if (pos >= 32)  // every prompt gets at least the GPT's full window of 32 characters
            words.push_back(example(f("w{:03}", words.size()), pos, paragraph_of(text, pos), 64,
                                    between(pos, static_cast<i64>(end))));
        start = end;
    }
    write("next_word.jsonl", words);

    Generator rng(0);
    std::vector<i64> at;
    for (const i64 k : rng.choice(off - 32, 300, false)) at.push_back(32 + k);  // 300 characters of the training text
    std::sort(at.begin(), at.end());
    for (i64 pos = off; pos < n; pos += 2) at.push_back(pos);  // every other held-out character
    for (const i64 pos : at) {
        characters.push_back(
            example(f("c{:04}", characters.size()), pos, paragraph_of(text, pos), 32, between(pos, pos + 1)));
        characters.back()["target_id"] = vocab.id(between(pos, pos + 1));
    }
    write("calibration.jsonl", characters);
}

}  // namespace evals
