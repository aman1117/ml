#pragma once
/// @file
/// Production monitoring from the request log, from scratch: what an on-call engineer (and the
/// dashboards and pagers behind them) computes from serving/out/requests.jsonl.
///
///   1. SLIs and SLOs: availability, latency p50/p95/p99, TTFT, tokens/s, and the ERROR BUDGET: with
///      a 99% availability SLO, 1% of requests may fail. The burn rate is (observed error rate) / 1%.
///      Burn rate 1 spends the budget exactly at the end of the SLO period; 14.4 spends 2% of a
///      30-day budget in one hour.
///   2. A FAILURE-MODE TAXONOMY: every request is classified (timeouts, 4xx validation, 429 overload,
///      slow clients, disconnects, empty output, degenerate repetition, max-token truncation, unknown
///      characters, context truncation, latency outliers) with counts, first-seen times and examples.
///   3. QUALITY BY MODEL VERSION: failure rates per version with a statistical test, which is how a
///      bad canary gets caught.
///   4. DRIFT of the input distribution: prompt length and character histogram of a reference window
///      against later windows, with PSI and KL divergence.
///   5. ALERT RULES: thresholds and multi-window burn rates (Google SRE workbook).
///   6. A markdown report, and an export of failing requests as eval cases for ../evals/: production
///      failures become regression tests.

#include "serving/common.hpp"

namespace serving {

// ---------------------------------------------------------------- the log

/// One line of the request log. Text fields are "" where the log says null.
struct Record {
    double t = 0;  ///< arrival, seconds since 1970
    i64 status = 0, output_tokens = 0, prompt_chars = 0, unknown_chars = 0, loop_period = 0, queue_depth = 0;
    double latency_s = 0, rep4 = 0;
    std::optional<double> queue_s, ttft_s, tpot_s;
    std::string request_id, model_version, error_type, finish_reason, prompt, prompt_sha;
    std::optional<std::string> output;  ///< nothing if the server does not log texts
    bool prompt_truncated = false, has_stop = false;
    Json log;                        ///< the complete line, for the export
    std::vector<std::string> modes;  ///< failure modes, filled in by taxonomy()

    bool ok() const { return status == 200 && error_type.empty(); }
    /// Everything counts for the availability SLI except the client's own faults.
    bool counts_for_slo() const {
        return status != 400 && status != 408 && status != 411 && status != 413 && status != 499;
    }
    bool has_mode(const std::string& m) const { return std::find(modes.begin(), modes.end(), m) != modes.end(); }
};
/// Throws if a field that every line must have is missing.
inline Record read_record(const Json& log) {
    const auto text = [&](const char* key) { return log.get(key).is_string() ? log[key].str() : ""; };
    const auto count = [&](const char* key) { return log.get(key).is_number() ? log[key].integer() : 0; };
    const auto real = [&](const char* key) {
        return log.get(key).is_number() ? std::optional(log[key].number()) : std::nullopt;
    };
    Record r;
    r.t = parse_time(log.at("ts").str()), r.status = log.at("status").integer();
    r.request_id = log.at("request_id").str(), r.model_version = log.at("model_version").str();
    r.output_tokens = count("output_tokens"), r.prompt_chars = count("prompt_chars");
    r.unknown_chars = count("unknown_chars"), r.queue_depth = count("queue_depth");
    r.latency_s = real("latency_s").value_or(0), r.queue_s = real("queue_s");
    r.ttft_s = real("ttft_s"), r.tpot_s = real("tpot_s");
    r.error_type = text("error_type"), r.finish_reason = text("finish_reason");
    r.prompt = text("prompt"), r.prompt_sha = text("prompt_sha");
    if (log.get("output").is_string()) r.output = text("output");
    r.rep4 = real("rep4").value_or(repetition_ratio(r.output.value_or("")));
    r.loop_period = log.get("loop_period").is_number() ? count("loop_period") : loop_period(r.output.value_or(""));
    r.prompt_truncated = log.get("prompt_truncated") == Json(true), r.has_stop = log.get("stop").size() > 0;
    r.log = log;
    return r;
}

struct Log {
    std::vector<Record> records;  ///< in order of arrival
    i64 malformed = 0;            ///< lines that could not be read
};
/// A monitoring job that crashes on one bad line is blind exactly when things go wrong, so bad lines
/// are counted and skipped.
inline Log load_log(const std::string& path) {
    Log log;
    for (const std::string& line : split_lines(read_file(path))) {
        try {
            log.records.push_back(read_record(Json::parse(line)));
        } catch (const std::exception&) {
            ++log.malformed;
        }
    }
    std::stable_sort(log.records.begin(), log.records.end(),
                     [](const Record& a, const Record& b) { return a.t < b.t; });
    return log;
}

// ---------------------------------------------------------------- 1. SLIs, SLOs, error budget

struct SLIs {
    i64 n = 0, valid = 0, good = 0;
    double slo, latency_slo_s;
    double span_s, requests_per_s, tokens_per_s;
    double latency_good;  ///< share of successes within the latency SLO
    Percentiles latency, ttft;
    double availability() const { return static_cast<double>(good) / static_cast<double>(std::max<i64>(1, valid)); }
    /// How many times the whole error budget was used: observed error rate / allowed error rate.
    double budget_used() const { return (1 - availability()) / (1 - slo); }
    double good_per_s() const { return static_cast<double>(good) / span_s; }
    /// Little's law: requests in flight = arrivals per second x MEAN time in the system.
    double in_flight() const { return good_per_s() * latency.mean; }
};
inline SLIs slis(const std::vector<Record>& log, double slo = 0.99, double latency_slo_s = 0.05) {
    i64 valid = 0;
    std::vector<double> latency, ttft;
    double tokens = 0, fast = 0;
    for (const Record& r : log) {
        valid += r.counts_for_slo();
        if (!r.ok()) continue;
        latency.push_back(r.latency_s), fast += r.latency_s <= latency_slo_s;
        tokens += static_cast<double>(r.output_tokens);
        if (r.ttft_s) ttft.push_back(*r.ttft_s);
    }
    const double span = std::max(log.back().t - log.front().t, 1e-9), good = static_cast<double>(latency.size());
    return {static_cast<i64>(log.size()),
            valid,
            static_cast<i64>(latency.size()),
            slo,
            latency_slo_s,
            span,
            static_cast<double>(log.size()) / span,
            tokens / span,
            good > 0 ? fast / good : 1,
            Percentiles(latency),
            Percentiles(ttft)};
}

struct BurnRates {
    std::vector<double> t, rate;  ///< seconds since the first request; 1 = spends the budget exactly
};
/// Burn rate of the availability SLO over a sliding window, evaluated every half second.
inline BurnRates burn_rates(const std::vector<Record>& log, double window_s, double slo) {
    const double t0 = log.front().t;
    BurnRates out;
    for (const double end : arange(t0 + 0.5, log.back().t + 0.5, 0.5)) {
        double bad = 0, n = 0;
        for (const Record& r : log)
            if (r.t > end - window_s && r.t <= end && r.counts_for_slo()) bad += !r.ok(), ++n;
        out.t.push_back(end - t0);
        out.rate.push_back(n > 0 ? bad / n / (1 - slo) : 0);
    }
    return out;
}

// ---------------------------------------------------------------- 2. failure-mode taxonomy

struct Mode {
    std::string name, description;
    bool against_slo;  ///< counts against the availability SLO
};
inline const std::vector<Mode> MODES = {
    {"timeout", "request exceeded its timeout_s (504)", true},
    {"validation_4xx", "rejected by request validation (400/411/413)", false},
    {"overload_429", "queue full, backpressure (429)", true},
    {"slow_client", "body not received within the read timeout (408)", false},
    {"client_disconnect", "client hung up mid-request (499)", false},
    {"server_error_5xx", "internal / engine error (500/503)", true},
    {"empty_output", "200 but the completion is empty or whitespace", false},
    {"degenerate_repetition", "output stuck in a loop (repeating suffix or 4-gram repetition >= 0.35)", false},
    {"max_token_truncation", "a stop sequence was requested but max_tokens hit first", false},
    {"unknown_chars", "prompt contains characters the model never saw (dropped)", false},
    {"context_truncation", "prompt longer than the 32-token context (only the end used)", false},
    {"latency_outlier", "latency per output token far above the median (see latency_outlier_threshold)", false}};
constexpr double REP_THRESHOLD = 0.35;

/// Which latency per output token is unusual? median + 4 "robust standard deviations", all measured
/// on the logarithms, because latencies have a long tail. The robust standard deviation is 1.4826 ×
/// the median distance from the median: for a bell curve it equals the usual one, but a few extreme
/// values cannot inflate it.
inline double latency_outlier_threshold(const std::vector<Record>& log) {
    std::vector<double> x;
    for (const Record& r : log)
        if (r.ok() && r.output_tokens >= 10) x.push_back(std::log(r.latency_s / static_cast<double>(r.output_tokens)));
    if (x.size() < 10) return std::numeric_limits<double>::infinity();
    const double middle = median(x);
    for (double& v : x) v = std::fabs(v - middle);
    return std::exp(middle + 4 * std::max(1.4826 * median(x), 1e-6));
}

/// All failure modes of one request; it can have several.
inline std::vector<std::string> classify(const Record& r, double slow_per_token) {
    std::vector<std::string> modes;
    const i64 s = r.status, n = r.output_tokens;
    if (r.error_type == "timeout" || s == 504) modes.push_back("timeout");
    else if (s == 400 || s == 411 || s == 413) modes.push_back("validation_4xx");
    else if (s == 429) modes.push_back("overload_429");
    else if (s == 408) modes.push_back("slow_client");
    else if (s == 499) modes.push_back("client_disconnect");
    else if (s >= 500) modes.push_back("server_error_5xx");
    if (r.ok()) {
        if (r.output && strip(*r.output).empty()) modes.push_back("empty_output");
        if (n >= 20 && (r.loop_period > 0 || r.rep4 >= REP_THRESHOLD)) modes.push_back("degenerate_repetition");
        if (r.has_stop && r.finish_reason == "length") modes.push_back("max_token_truncation");
        if (n >= 10 && r.latency_s / static_cast<double>(n) > slow_per_token) modes.push_back("latency_outlier");
    }
    if (r.unknown_chars > 0) modes.push_back("unknown_chars");
    if (r.prompt_truncated) modes.push_back("context_truncation");
    return modes;
}

struct ModeCount {
    Mode mode;
    i64 count = 0;
    std::optional<double> first_seen = {};  ///< seconds after the first request
    std::vector<Record> examples = {};      ///< the first three
    Dict<std::string, i64> subtypes = {};   ///< error types, for the validation and server errors
};
struct Taxonomy {
    std::vector<ModeCount> modes;
    double slow_per_token;  ///< the latency-outlier threshold, seconds per output token
    const ModeCount& operator[](const std::string& name) const {
        return *std::find_if(modes.begin(), modes.end(), [&](const ModeCount& m) { return m.mode.name == name; });
    }
};
/// Classify every request (fills in Record::modes) and count.
inline Taxonomy taxonomy(std::vector<Record>& log) {
    Taxonomy t{{}, latency_outlier_threshold(log)};
    for (Record& r : log) r.modes = classify(r, t.slow_per_token);
    for (const Mode& mode : MODES) {
        ModeCount c{mode};
        for (const Record& r : log) {
            if (!r.has_mode(mode.name)) continue;
            ++c.count;
            if (!c.first_seen) c.first_seen = r.t - log.front().t;
            if (c.examples.size() < 3) c.examples.push_back(r);
            if (mode.name == "validation_4xx" || mode.name == "server_error_5xx") ++c.subtypes[r.error_type];
        }
        t.modes.push_back(std::move(c));
    }
    return t;
}

// ---------------------------------------------------------------- 3. quality by model version

/// How many standard errors two failure rates k1/n1 and k2/n2 are apart, if both versions were
/// equally good (then the best guess for the common rate is the pooled one).
inline double two_proportion_z(i64 k1, i64 n1, i64 k2, i64 n2) {
    if (n1 == 0 || n2 == 0) return 0;
    const double a = static_cast<double>(n1), b = static_cast<double>(n2), x = static_cast<double>(k1),
                 y = static_cast<double>(k2);
    const double pooled = (x + y) / (a + b), se = std::sqrt(std::max(pooled * (1 - pooled) * (1 / a + 1 / b), 1e-300));
    return (x / a - y / b) / se;
}
/// Fisher's exact test. There are k1 + k2 failures among n1 + n2 requests. Deal them out at random:
/// how likely is it that k1 or more of them fall on the n1 requests of the first version? This stays
/// right when failures are rare, where the bell curve behind z is a poor approximation.
inline double fisher_p(i64 k1, i64 n1, i64 k2, i64 n2) {
    const auto log_choose = [](i64 n, i64 k) {
        return log_factorial(static_cast<double>(n)) - log_factorial(static_cast<double>(k)) -
               log_factorial(static_cast<double>(n - k));
    };
    const i64 failures = k1 + k2;
    double p = 0;
    for (i64 k = std::max(k1, failures - n2); k <= std::min(failures, n1); ++k)
        p += std::exp(log_choose(n1, k) + log_choose(n2, failures - k) - log_choose(n1 + n2, failures));
    return std::min(p, 1.0);
}

struct VersionQuality {
    std::string version;
    i64 n = 0, ok = 0, degenerate = 0;
    double first = 0;  ///< when it was seen first
    double p95 = 0, mean_rep4 = 0;
    double z = 0, p = 1;  ///< its degenerate rate against that of all other versions
    double rate() const { return static_cast<double>(degenerate) / static_cast<double>(std::max<i64>(1, ok)); }
};
inline std::vector<VersionQuality> by_version(const std::vector<Record>& log) {
    std::map<std::string, VersionQuality> found;
    i64 all_ok = 0, all_degenerate = 0;
    std::map<std::string, std::vector<double>> latency, rep4;
    for (const Record& r : log) {
        VersionQuality& v = found[r.model_version];
        if (v.n++ == 0) v.version = r.model_version, v.first = r.t - log.front().t;
        if (!r.ok()) continue;
        const bool bad = r.has_mode("degenerate_repetition");
        ++v.ok, ++all_ok, v.degenerate += bad, all_degenerate += bad;
        latency[r.model_version].push_back(r.latency_s);
        if (r.output_tokens >= 20) rep4[r.model_version].push_back(r.rep4);
    }
    std::vector<VersionQuality> out;
    for (auto& [name, v] : found) {
        v.p95 = percentile(latency[name], 95);
        v.mean_rep4 = rep4[name].empty() ? 0 : average(rep4[name]);
        v.z = two_proportion_z(v.degenerate, v.ok, all_degenerate - v.degenerate, all_ok - v.ok);
        v.p = fisher_p(v.degenerate, v.ok, all_degenerate - v.degenerate, all_ok - v.ok);
        out.push_back(v);
    }
    return out;
}

// ---------------------------------------------------------------- 4. drift

/// Counts -> shares. A little is added to every count, because an empty bin would make the logarithms
/// below infinite; the result depends on how much.
inline std::vector<double> shares(std::vector<double> counts) {
    for (double& c : counts) c += 1e-4;
    const double sum = total(counts);
    for (double& c : counts) c /= sum;
    return counts;
}
/// KL(p || q) = Σ p ln(p / q): 0 if the two distributions are equal.
inline double kl(const std::vector<double>& p_counts, const std::vector<double>& q_counts) {
    const std::vector<double> p = shares(p_counts), q = shares(q_counts);
    double sum = 0;
    for (std::size_t i = 0; i < p.size(); ++i) sum += p[i] * std::log(p[i] / q[i]);
    return sum;
}
/// Population Stability Index: Σ (c - r) ln(c / r) over bins, for the shares r (reference) and c
/// (current). It is KL(c || r) + KL(r || c). Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift,
/// > 0.25 major shift.
inline double psi(const std::vector<double>& ref_counts, const std::vector<double>& cur_counts) {
    const std::vector<double> r = shares(ref_counts), c = shares(cur_counts);
    double sum = 0;
    for (std::size_t i = 0; i < r.size(); ++i) sum += (c[i] - r[i]) * std::log(c[i] / r[i]);
    return sum;
}

inline const std::vector<std::string> CHAR_CLASSES = {"lower", "upper", "space", "punct", "digit", "other"};
inline std::size_t char_class(char32_t c) {
    if (c >= 'a' && c <= 'z') return 0;
    if (c >= 'A' && c <= 'Z') return 1;
    if (c == ' ' || (c >= '\t' && c <= '\r')) return 2;
    if (std::u32string_view(U".,;:!?'\"-()").find(c) != std::u32string_view::npos) return 3;
    if (c >= '0' && c <= '9') return 4;
    return 5;
}

/// Three histograms of the prompts of some requests.
struct Features {
    std::vector<double> length, chars, classes;
};
/// The bins, chosen on the reference window.
struct Bins {
    std::vector<double> length_edges;  ///< deciles: each bin holds about 10% of the reference
    std::u32string alphabet;           ///< one bin per character, plus one for "never seen in the reference"

    explicit Bins(const std::vector<const Record*>& reference) {
        std::vector<double> lengths;
        std::set<char32_t> seen;
        for (const Record* r : reference) {
            lengths.push_back(static_cast<double>(r->prompt_chars));
            for (const char32_t c : utf8_decode(r->prompt)) seen.insert(c);
        }
        std::sort(lengths.begin(), lengths.end());
        std::set<double> edges;
        for (int decile = 1; decile < 10; ++decile) edges.insert(percentile_sorted(lengths, 10 * decile));
        length_edges.assign(edges.begin(), edges.end());
        alphabet.assign(seen.begin(), seen.end());
    }
    Features count(const std::vector<const Record*>& window) const {
        Features f{std::vector<double>(length_edges.size() + 1), std::vector<double>(alphabet.size() + 1),
                   std::vector<double>(CHAR_CLASSES.size())};
        for (const Record* r : window) {
            ++f.length[static_cast<std::size_t>(
                std::upper_bound(length_edges.begin(), length_edges.end(), static_cast<double>(r->prompt_chars)) -
                length_edges.begin())];
            for (const char32_t c : utf8_decode(r->prompt))
                ++f.chars[std::min(alphabet.find(c), alphabet.size())], ++f.classes[char_class(c)];
        }
        return f;
    }
};

struct DriftWindow {
    double t = 0;  ///< its middle, seconds after the first request
    i64 n = 0;
    double mean_length = 0, median_length = 0, unknown_rate = 0;
    double psi_length = 0, psi_chars = 0, psi_classes = 0, kl_chars = 0;  ///< against the reference
    Features features = {};
};
struct Drift {
    DriftWindow reference;             ///< the first 30% of the log
    DriftWindow current;               ///< the last 10%
    std::vector<DriftWindow> windows;  ///< ten equal parts of the log
    std::vector<double> length_edges;
};
inline Drift drift(const std::vector<Record>& log) {
    const double t0 = log.front().t, t1 = log.back().t;
    const auto select = [&](const auto& wanted) {
        std::vector<const Record*> w;
        for (const Record& r : log)
            if (r.prompt_chars > 0 && wanted(r.t)) w.push_back(&r);
        return w;
    };
    const std::vector<const Record*> first = select([&](double t) { return t <= t0 + 0.3 * (t1 - t0); });
    const Bins bins(first);
    const Features ref = bins.count(first);
    const auto measure = [&](const std::vector<const Record*>& w, double t) {
        DriftWindow d{t, static_cast<i64>(w.size())};
        std::vector<double> lengths;
        double unknown = 0;
        for (const Record* r : w)
            lengths.push_back(static_cast<double>(r->prompt_chars)), unknown += r->unknown_chars > 0;
        d.mean_length = average(lengths), d.median_length = median(lengths);
        d.unknown_rate = unknown / static_cast<double>(w.size());
        d.features = bins.count(w);
        d.psi_length = psi(ref.length, d.features.length), d.psi_chars = psi(ref.chars, d.features.chars);
        d.psi_classes = psi(ref.classes, d.features.classes);
        d.kl_chars = kl(d.features.chars, ref.chars);
        return d;
    };
    Drift out{measure(first, 0), {}, {}, bins.length_edges};
    const ArrD bounds = linspace(t0, t1 + 1e-6, 11);
    for (int i = 0; i < 10; ++i)
        if (const auto w = select([&](double t) { return t >= bounds[i] && t < bounds[i + 1]; }); !w.empty())
            out.windows.push_back(measure(w, (bounds[i] + bounds[i + 1]) / 2 - t0));
    out.current = out.windows.back();
    return out;
}

// ---------------------------------------------------------------- 5. alerts

struct BurnRule {
    std::string name;
    double long_s, short_s, threshold;
};
/// The SRE workbook pages on 1 h & 5 min > 14.4 and on 6 h & 30 min > 6. Our logs span seconds, so
/// the windows are scaled down (the thresholds are not).
inline const std::vector<BurnRule> BURN_RULES = {{"fast burn (page)", 5, 1, 14.4}, {"slow burn (page)", 15, 3, 6}};

struct Analysis {
    SLIs slis;
    Taxonomy taxonomy;
    std::vector<VersionQuality> versions;
    Drift drift;
};
struct Alert {
    std::string name;
    bool firing;
    std::string detail;
};
/// Multi-window burn rate: fire only if BOTH the long window (the problem is big enough to matter)
/// and the short window (it is still happening) burn faster than the threshold.
inline Alert burn_alert(const std::vector<Record>& log, const BurnRule& rule, double slo) {
    const BurnRates slow = burn_rates(log, rule.long_s, slo), quick = burn_rates(log, rule.short_s, slo);
    std::string first;
    for (std::size_t i = 0; i < slow.t.size() && first.empty(); ++i)
        if (slow.rate[i] > rule.threshold && quick.rate[i] > rule.threshold)
            first = f("first at t = {:.1f} s; ", slow.t[i]);
    const auto peak = [](const BurnRates& b) { return *std::max_element(b.rate.begin(), b.rate.end()); };
    return {"availability " + rule.name, !first.empty(),
            f("{}max burn {:.1f} over {:g} s, {:.1f} over {:g} s; threshold {}", first, peak(slow), rule.long_s,
              peak(quick), rule.short_s, rule.threshold)};
}
inline std::vector<Alert> alerts(const std::vector<Record>& log, const Analysis& a) {
    std::vector<Alert> out;
    for (const BurnRule& rule : BURN_RULES) out.push_back(burn_alert(log, rule, a.slis.slo));
    out.push_back({"error budget exhausted (ticket)", a.slis.budget_used() > 1,
                   f("{:.1f}x the budget used over the whole log", a.slis.budget_used())});
    out.push_back({"p95 latency > SLO", a.slis.latency.p95 > a.slis.latency_slo_s,
                   f("p95 {:.1f} ms vs {:.0f} ms", a.slis.latency.p95 * 1e3, a.slis.latency_slo_s * 1e3)});
    const double n = static_cast<double>(log.size());
    const double overload = static_cast<double>(a.taxonomy["overload_429"].count) / n,
                 errors = static_cast<double>(a.taxonomy["server_error_5xx"].count) / n;
    out.push_back({"overload (429 rate > 2%)", overload > 0.02, f("{:.1%} of requests", overload)});
    out.push_back({"server errors (5xx > 0.5%)", errors > 0.005, f("{:.1%}", errors)});
    if (a.versions.size() > 1)
        for (const VersionQuality& v : a.versions)
            out.push_back({"quality regression " + v.version, v.rate() > 0.02 && v.p < 0.01,
                           f("degenerate {}/{} = {:.1%}, z = {:+.1f}, exact p = {:.1g} for being worse than the rest",
                             v.degenerate, v.ok, v.rate(), v.z, v.p)});
    const DriftWindow& d = a.drift.current;
    out.push_back({"input drift (PSI > 0.25)", std::max(d.psi_length, d.psi_chars) > 0.25,
                   f("prompt length PSI {:.2f}, characters PSI {:.2f}", d.psi_length, d.psi_chars)});
    const std::size_t recent = std::max<std::size_t>(1, log.size() / 5);
    double unseen = 0;
    for (std::size_t i = log.size() - recent; i < log.size(); ++i) unseen += log[i].unknown_chars > 0;
    unseen /= static_cast<double>(recent);
    out.push_back({"unseen characters (> 10% of recent prompts)", unseen > 0.10,
                   f("{:.0%} of the last 20% of requests", unseen)});
    return out;
}

inline Analysis analyze(std::vector<Record>& log, double slo = 0.99, double latency_slo_s = 0.05) {
    Analysis a{slis(log, slo, latency_slo_s), taxonomy(log), {}, drift(log)};
    a.versions = by_version(log);  // needs the modes that taxonomy() filled in
    return a;
}

// ---------------------------------------------------------------- 6. eval export and report

/// What should be true of the answer once the failure is fixed. Overload, slow clients and
/// disconnects have no entry: they are capacity or client problems, not the model's behaviour.
inline std::optional<Json> eval_check(const std::string& mode, const Record& r) {
    const auto check = [](const char* type) { return Json::object({{"type", type}}); };
    const auto check_value = [](const char* type, const Json& value) {
        return Json::object({{"type", type}, {"value", value}});
    };
    if (mode == "degenerate_repetition") return check_value("max_repetition_ratio", REP_THRESHOLD);
    if (mode == "empty_output") return check("non_empty_output");
    if (mode == "max_token_truncation") return check_value("finish_reason", "stop");
    if (mode == "unknown_chars") return check("no_dropped_characters");
    if (mode == "context_truncation") return check("prompt_fits_context");
    if (mode == "validation_4xx") return check_value("expect_status", 400);
    if (mode == "timeout") return check_value("max_latency_s", r.log.get("timeout_s"));
    if (mode == "latency_outlier")
        return check_value("max_latency_per_token_s",
                           round_to(r.latency_s / static_cast<double>(std::max<i64>(1, r.output_tokens)), 6));
    return std::nullopt;
}
/// One eval case per (failure mode, prompt), at most 20 per mode (the first ones seen): the prompt
/// and parameters to replay, what we saw, and the check that should pass once it is fixed.
inline std::vector<Json> eval_cases(const std::vector<Record>& log, i64 per_mode = 20) {
    std::set<std::pair<std::string, std::string>> seen;
    std::map<std::string, i64> made;
    std::vector<Json> cases;
    for (const Record& r : log)
        for (const std::string& mode : r.modes) {
            const std::optional<Json> check = eval_check(mode, r);
            if (!check || made[mode] >= per_mode || !seen.insert({mode, r.prompt_sha}).second) continue;
            ++made[mode];
            const auto copy = [&](const std::vector<const char*>& keys) {
                Json j = Json::object();
                for (const char* k : keys) j[k] = r.log.get(k);
                return j;
            };
            cases.push_back(Json::object(
                {{"id", f("prod-{}-{}", mode, r.prompt_sha.empty() ? r.request_id : r.prompt_sha)},
                 {"source", "production"},
                 {"failure_mode", mode},
                 {"request_id", r.request_id},
                 {"ts", r.log["ts"]},
                 {"model_version", r.model_version},
                 {"input", copy({"prompt", "max_tokens", "temperature", "top_k", "seed", "stop"})},
                 {"params_raw", r.log.get("params")},
                 {"observed", copy({"status", "error_type", "output", "finish_reason", "rep4", "latency_s"})},
                 {"check", *check}}));
        }
    return cases;
}

/// The first characters of whatever text shows the problem best.
inline std::string snippet(const Record& r, std::size_t n = 50) {
    for (const char* key : {"output", "prompt", "params"})
        if (const Json text = r.log.get(key); text.is_string() && !text.str().empty())
            return f("{}: {}", key, repr(utf8_prefix(text.str(), n)));
    return "";
}

/// The whole analysis as a markdown page.
inline std::string markdown_report(const std::string& source, const Analysis& a, const std::vector<Alert>& rules,
                                   i64 malformed, std::size_t n_cases) {
    std::string s;
    const auto line = [&](const std::string& l = "") { s += l + "\n"; };
    const SLIs& i = a.slis;
    line(f("# Serving report: `{}`\n", source));
    line(f("{} requests over {:.1f} s ({:.1f} req/s), {} malformed log lines.\n", i.n, i.span_s, i.requests_per_s,
           malformed));
    line("## SLIs\n\n| SLI | value |\n|---|---|");
    line(f("| availability (good / valid) | {:.2%} ({}/{}) |", i.availability(), i.good, i.valid));
    line(f("| error budget ({:.1%} SLO) | {:.1f}x used |", i.slo, i.budget_used()));
    line(f("| latency p50 / p95 / p99 | {:.1f} / {:.1f} / {:.1f} ms |", i.latency.p50 * 1e3, i.latency.p95 * 1e3,
           i.latency.p99 * 1e3));
    line(f("| mean latency x {:.1f} successes/s = requests in flight | {:.1f} ms -> {:.2f} |", i.good_per_s(),
           i.latency.mean * 1e3, i.in_flight()));
    line(f("| TTFT p50 / p95 / p99 | {:.2f} / {:.1f} / {:.1f} ms |", i.ttft.p50 * 1e3, i.ttft.p95 * 1e3,
           i.ttft.p99 * 1e3));
    line(f("| successes under {:.0f} ms | {:.1%} |", i.latency_slo_s * 1e3, i.latency_good));
    line(f("| throughput | {:,.0f} tokens/s |\n", i.tokens_per_s));
    line("## Alerts\n\n| rule | state | detail |\n|---|---|---|");
    for (const Alert& r : rules) line(f("| {} | {} | {} |", r.name, r.firing ? "**FIRING**" : "ok", r.detail));
    line(
        "\n## Failure modes\n\n| mode | count | % | first seen | counts vs SLO | example |\n|---|---|---|---|---|---|");
    for (const ModeCount& m : a.taxonomy.modes)
        line(f("| {} | {} | {:.1%} | {} | {} | {} |", m.mode.name, m.count,
               static_cast<double>(m.count) / static_cast<double>(i.n),
               m.first_seen ? f("{:.1f} s", *m.first_seen) : "-", m.mode.against_slo ? "yes" : "no",
               m.examples.empty()
                   ? ""
                   : replace_all(f("`{}` {}", m.examples[0].request_id, snippet(m.examples[0])), "|", "/")));
    line(f("\nLatency outlier threshold: {:.3f} ms per output token.\n", a.taxonomy.slow_per_token * 1e3));
    line(
        "## By model version\n\n| version | requests | ok | first seen | p95 latency | mean rep4 | degenerate | z | "
        "exact p |\n|---|---|---|---|---|---|---|---|---|");
    for (const VersionQuality& v : a.versions)
        line(f("| {} | {} | {} | {:.1f} s | {:.1f} ms | {:.3f} | {} ({:.1%}) | {:+.1f} | {:.1g} |", v.version, v.n,
               v.ok, v.first, v.p95 * 1e3, v.mean_rep4, v.degenerate, v.rate(), v.z, v.p));
    const DriftWindow &ref = a.drift.reference, &cur = a.drift.current;
    line("\n## Input drift (reference: first 30% of the log, current: last 10%)\n");
    line(f("- prompt length: mean {:.0f} -> {:.0f}, median {:.0f} -> {:.0f} chars, PSI {:.2f}", ref.mean_length,
           cur.mean_length, ref.median_length, cur.median_length, cur.psi_length));
    line(f("- characters: PSI {:.2f}, KL(current || reference) {:.2f}, character-class PSI {:.2f}\n", cur.psi_chars,
           cur.kl_chars, cur.psi_classes));
    line(
        "| window (s) | requests | mean length | unknown-char rate | PSI length | PSI chars "
        "|\n|---|---|---|---|---|---|");
    for (const DriftWindow& w : a.drift.windows)
        line(f("| {:.1f} | {} | {:.0f} | {:.0%} | {:.2f} | {:.2f} |", w.t, w.n, w.mean_length, w.unknown_rate,
               w.psi_length, w.psi_chars));
    line(
        f("\n## Eval cases\n\n{} failing requests exported to `eval_cases.jsonl` (one per failure mode and prompt) for "
          "`../evals/`: replay them after a fix and keep them as a regression gate.",
          n_cases));
    return s;
}

// ---------------------------------------------------------------- a log with KNOWN failures

/// How many failures of each mode synthetic_log() contains. serving_check.cpp tests the analysis on it.
inline const std::map<std::string, i64> SYNTHETIC_FAILURES = {
    {"timeout", 4},       {"validation_4xx", 6},        {"overload_429", 5},
    {"slow_client", 1},   {"client_disconnect", 2},     {"server_error_5xx", 1},
    {"empty_output", 3},  {"degenerate_repetition", 4}, {"max_token_truncation", 2},
    {"unknown_chars", 3}, {"context_truncation", 2},    {"latency_outlier", 1}};

inline std::vector<Record> synthetic_log(i64 n_normal = 200, u64 seed = 0) {
    const std::vector<std::string> words = split("keeper climbed stairs and girl saw light over the sea");
    Generator rng(seed);
    std::vector<Record> log;
    const auto add = [&](i64 copies, std::vector<Json::Member> changes) {
        for (; copies > 0; --copies) {
            const i64 i = static_cast<i64>(log.size());
            std::string out;  // six of the ten words: varied text, no loops
            const std::vector<i64> order = rng.permutation(static_cast<i64>(words.size()));
            for (std::size_t k = 0; k < 6; ++k) out += (k ? " " : "") + words[static_cast<std::size_t>(order[k])];
            Json r = Json::object({{"ts", iso_time(1.7e9 + static_cast<double>(i) * 0.05)},
                                   {"request_id", f("syn-{}", i)},
                                   {"model_version", "gpt-test"},
                                   {"status", 200},
                                   {"error_type", nullptr},
                                   {"prompt", "The keeper"},
                                   {"prompt_chars", 10},
                                   {"prompt_sha", f("s{}", i)},
                                   {"unknown_chars", 0},
                                   {"prompt_truncated", false},
                                   {"max_tokens", 40},
                                   {"temperature", 0.8},
                                   {"top_k", nullptr},
                                   {"seed", i},
                                   {"stop", nullptr},
                                   {"output", out},
                                   {"output_tokens", out.size()},
                                   {"finish_reason", "length"},
                                   {"latency_s", 0.02 * (1 + 0.05 * rng.random())},
                                   {"ttft_s", 0.001},
                                   {"timeout_s", 10.0}});
            for (const auto& [key, value] : changes) r[key] = value;
            log.push_back(read_record(r));
        }
    };
    const auto& E = SYNTHETIC_FAILURES;
    add(n_normal, {});
    add(E.at("timeout"), {{"status", 504}, {"error_type", "timeout"}, {"output", ""}, {"output_tokens", 0}});
    add(E.at("validation_4xx") - 1,
        {{"status", 400}, {"error_type", "invalid_temperature"}, {"output", nullptr}, {"output_tokens", 0}});
    add(1, {{"status", 413}, {"error_type", "body_too_large"}, {"output", nullptr}, {"output_tokens", 0}});
    add(E.at("overload_429"),
        {{"status", 429}, {"error_type", "overloaded"}, {"output", nullptr}, {"output_tokens", 0}});
    add(E.at("slow_client"),
        {{"status", 408}, {"error_type", "slow_client"}, {"output", nullptr}, {"output_tokens", 0}});
    add(E.at("client_disconnect"),
        {{"status", 499}, {"error_type", "client_disconnected"}, {"output", "the"}, {"output_tokens", 3}});
    add(E.at("server_error_5xx"),
        {{"status", 500}, {"error_type", "internal_error"}, {"output", nullptr}, {"output_tokens", 0}});
    add(E.at("empty_output"),
        {{"output", "   "}, {"output_tokens", 3}, {"finish_reason", "stop"}, {"stop", Json::array({" "})}});
    const std::string loop = repeat("the light and ", 6);
    add(E.at("degenerate_repetition"), {{"output", loop}, {"output_tokens", loop.size()}});
    add(E.at("max_token_truncation"), {{"stop", Json::array({"."})}});
    add(E.at("unknown_chars"), {{"prompt", "Hello! café"}, {"prompt_chars", 11}, {"unknown_chars", 3}});
    add(E.at("context_truncation"), {{"prompt", repeat("x", 100)}, {"prompt_chars", 100}, {"prompt_truncated", true}});
    add(E.at("latency_outlier"), {{"latency_s", 5.0}});
    return log;
}

}  // namespace serving
