/// Analyze a request log of the server: SLOs, failure modes, quality by model version, input drift,
/// alerts (monitor.hpp). Writes report.md and eval_cases.jsonl next to the log.
///
/// Run (after ./run serving/load_test):
///     ./run serving/monitor
///     ./run serving/monitor --log serving/out/requests.jsonl --slo 0.995
///     ./run serving/monitor --synthetic        (on a generated log with known failures)
#include "serving/monitor.hpp"

#include <filesystem>

#include "common/args.hpp"

using namespace serving;

namespace {

void print_slis(const SLIs& s) {
    print("== SLIs ==");
    print("  availability {:.2%} ({} good / {} valid; 400/408/499 are the client's fault and excluded)",
          s.availability(), s.good, s.valid);
    print("  error budget for a {:.1%} SLO: {:.1f}x the budget used (burn rate over the whole log)", s.slo,
          s.budget_used());
    print("  latency p50 {:.1f} ms, p95 {:.1f} ms, p99 {:.1f} ms; {:.1%} under {:.0f} ms", s.latency.p50 * 1e3,
          s.latency.p95 * 1e3, s.latency.p99 * 1e3, s.latency_good, s.latency_slo_s * 1e3);
    print("  mean latency {:.1f} ms x {:.1f} successes/s = {:.2f} requests in flight on average (Little's law)",
          s.latency.mean * 1e3, s.good_per_s(), s.in_flight());
    print("  TTFT p50 {:.2f} ms, p95 {:.1f} ms, p99 {:.1f} ms; throughput {:,.0f} tokens/s", s.ttft.p50 * 1e3,
          s.ttft.p95 * 1e3, s.ttft.p99 * 1e3, s.tokens_per_s);
}

void print_modes(const Taxonomy& t, i64 n) {
    print("\n== Failure modes ==");
    for (const ModeCount& m : t.modes) {
        std::vector<std::string> sub;
        for (const auto& [type, count] : most_common(m.subtypes)) sub.push_back(f("{}: {}", type, count));
        print("  {:22s} {:4d} {:6.1%}  {}{}", m.mode.name, m.count,
              static_cast<double>(m.count) / static_cast<double>(n),
              m.first_seen ? f("first at {:5.1f} s", *m.first_seen) : "",
              sub.empty() ? "" : " (" + join(sub, ", ") + ")");
        const std::string& name = m.mode.name;
        if (m.count > 0 && (name == "degenerate_repetition" || name == "empty_output" || name == "timeout" ||
                            name == "max_token_truncation"))
            print("      e.g. {}: {}", m.examples[0].request_id, snippet(m.examples[0], 60));
    }
}

void print_versions(const std::vector<VersionQuality>& versions) {
    print("\n== By model version ==");
    for (const VersionQuality& v : versions)
        print(
            "  {}: {} requests from t = {:.1f} s, p95 {:.1f} ms, mean rep4 {:.3f}, degenerate {}/{} = {:.1%} (z = "
            "{:+.1f}; exact p = {:.1g} for being worse than the rest)",
            v.version, v.n, v.first, v.p95 * 1e3, v.mean_rep4, v.degenerate, v.ok, v.rate(), v.z, v.p);
}

void print_drift(const Drift& d) {
    const DriftWindow &ref = d.reference, &cur = d.current;
    print("\n== Input drift (reference: first 30%, {} prompts; current: last 10%, {}) ==", ref.n, cur.n);
    print("  prompt length: mean {:.0f} -> {:.0f} chars, median {:.0f} -> {:.0f}, PSI {:.2f}", ref.mean_length,
          cur.mean_length, ref.median_length, cur.median_length, cur.psi_length);
    print("  characters: PSI {:.2f}, KL(current || reference) {:.2f}; character classes PSI {:.2f}", cur.psi_chars,
          cur.kl_chars, cur.psi_classes);
    std::vector<std::string> parts;
    for (const DriftWindow& w : d.windows) parts.push_back(f("{:.0f}s {:.2f}/{:.2f}", w.t, w.psi_length, w.psi_chars));
    print("  PSI over time (length / chars): {}", join(parts, "  "));
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Analyze a request log: SLOs, failure modes, drift, alerts, eval cases.");
    const std::string path = args.str("--log", log_path("requests.jsonl"));
    const double slo = args.real("--slo", 0.99, "availability SLO");
    const double latency_slo = args.real("--latency-slo", 0.05, "seconds");
    const bool synthetic = args.flag("--synthetic", "analyze a generated log");
    args.done();
    if (!synthetic && !file_exists(path)) {
        print("No log at {}. Make one with: ./run serving/load_test", shown_path(path));
        return 1;
    }
    Log log = synthetic ? Log{synthetic_log()} : load_log(path);
    const std::string folder =
        synthetic ? log_path("synthetic") : std::filesystem::absolute(path).parent_path().string();
    std::filesystem::create_directories(folder);

    const Analysis a = analyze(log.records, slo, latency_slo);
    const std::vector<Alert> rules = alerts(log.records, a);
    print("{} requests over {:.1f} s ({:.1f} req/s), {} malformed lines\n", a.slis.n, a.slis.span_s,
          a.slis.requests_per_s, log.malformed);
    print_slis(a.slis);
    print_modes(a.taxonomy, a.slis.n);
    print_versions(a.versions);
    print_drift(a.drift);
    print("\n== Alerts ==");
    for (const Alert& r : rules) print("  [{}] {}: {}", r.firing ? "FIRING" : "  ok  ", r.name, r.detail);

    std::string lines;
    const std::vector<Json> cases = eval_cases(log.records);
    for (const Json& c : cases) lines += c.dump({-1, ", ", ": ", false, false}) + "\n";
    write_file(folder + "/eval_cases.jsonl", lines);
    write_file(folder + "/report.md",
               markdown_report(synthetic ? "synthetic" : shown_path(path), a, rules, log.malformed, cases.size()));
    print("\nwrote {} and {} eval cases to {}", shown_path(folder + "/report.md"), cases.size(),
          shown_path(folder + "/eval_cases.jsonl"));
}
