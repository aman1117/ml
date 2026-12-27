/// Draw the pictures used in serving/README.md (saved to serving/images/).
///
/// Every number in every figure is computed here or read from a real run:
///   - batching.hpp: replayed request traces (static vs continuous), the paged KV cache, the
///     max-batch sweep;
///   - kernels.hpp: this CPU's roofline, and decode throughput of a 53M-parameter GPT;
///   - quantize.hpp: size and quality of every quantization scheme, the outlier test;
///   - speculative.hpp: acceptance rate and speed-up against γ, and the distribution test;
///   - the server's request log serving/out/requests.jsonl (made here by the load test if it does
///     not exist, ~23 s) and monitor.hpp's analysis of it.
///
///     ./run serving/make_figures        (~60 s, plus the load test)
#include "common/plot.hpp"
#include "serving/batching.hpp"
#include "serving/kernels.hpp"
#include "serving/load_test.hpp"
#include "serving/monitor.hpp"
#include "serving/speculative.hpp"

using namespace serving;
using namespace lab::plot;

namespace {

const std::string STATIC = "#d62728", CONTINUOUS = "#2ca02c", BLUE = "#1f77b4", GREY = "#7f7f7f", ORANGE = "#ff7f0e",
                  PURPLE = "#9467bd";

void save(Figure& fig, const std::string& name) { fig.save("serving/images/" + name + ".svg"); }

// ---------------------------------------------------------------- the load test

struct Observed {
    std::vector<Record> log;
    Analysis analysis;
    std::vector<Alert> rules;
    std::vector<std::string> versions;  ///< in order of appearance: the stable one first
    std::vector<const Record*> ok(const std::string& version = "") const {
        std::vector<const Record*> out;
        for (const Record& r : log)
            if (r.ok() && (version.empty() || r.model_version == version)) out.push_back(&r);
        return out;
    }
};
Observed observe() {
    const std::string path = log_path("requests.jsonl");
    if (!file_exists(path) || load_log(path).records.size() < 500) {
        print("no full load-test log yet: running the load test (~23 s)");
        run_load_test({});
    }
    std::vector<Record> log = load_log(path).records;
    Analysis a = analyze(log);
    std::vector<Alert> rules = alerts(log, a);
    std::vector<std::string> versions;
    for (const Record& r : log)
        if (std::find(versions.begin(), versions.end(), r.model_version) == versions.end())
            versions.push_back(r.model_version);
    return {std::move(log), std::move(a), std::move(rules), std::move(versions)};
}

void fig_lifecycle(const Observed& o) {
    std::vector<double> queue, first, latency, per_token, tokens;
    for (const Record* r : o.ok()) {
        queue.push_back(*r->queue_s * 1e3), first.push_back(*r->ttft_s * 1e3), latency.push_back(r->latency_s * 1e3);
        tokens.push_back(static_cast<double>(r->output_tokens));
        if (r->tpot_s) per_token.push_back(*r->tpot_s * 1e3);
    }
    const double q = median(queue), ttft = median(first), total_ms = median(latency);
    Figure fig(14, 6.4);
    Axes& ax = fig.axes();
    ax.set_xlim(-0.2, 15.4).set_ylim(-1.75, 5.3).axis_off();
    struct Stage {
        double x;
        std::string text, face;
    };
    const std::vector<Stage> stages = {{1.0, "client\nPOST /v1/\ncompletions", "#dbe9f6"},
                                       {3.6, "handler thread\nparse + validate\n(400 if bad)", "#ece4f5"},
                                       {6.2, "bounded queue\n(429 if full)", "#fdf1c7"},
                                       {8.8, "engine thread\nadmit: KV blocks\n+ PREFILL", "#ffe8cc"},
                                       {11.4, "DECODE steps\n(batched with\nother requests)", "#ffe8cc"},
                                       {14.0, "stream tokens\n(SSE chunks)\nor JSON", "#e3f4e1"}};
    const double y = 3.6;
    for (std::size_t i = 0; i < stages.size(); ++i) {
        ax.box(stages[i].x, y, 2.1, 1.5, stages[i].text, fc(stages[i].face), lw(1.5), fontsize(11));
        if (i > 0) ax.arrow({stages[i - 1].x + 1.05, y}, {stages[i].x - 1.05, y}, lw(1.8), shrink(1));
    }
    ax.text(11.4, y + 0.95, "↻ one token per step,\nuntil max_tokens or stop", ha("center"), va("bottom"),
            fontsize(10.5), color("#b35900"));
    ax.box(14.0, 1.4, 2.4, 1.0, "1 JSON log line\n+ /metrics update", fc("#fbe3e3"), lw(1.5), fontsize(11));
    ax.arrow({14.0, y - 0.75}, {14.0, 1.9}, lw(1.8), shrink(1));
    ax.box(9.6, 1.4, 4.4, 1.0, "monitor.cpp: SLIs, failure modes,\ndrift, alerts, eval cases", fc("white"), lw(1.5),
           fontsize(11));
    ax.arrow({12.8, 1.4}, {11.8, 1.4}, lw(1.8), shrink(1));
    ax.box(3.6, 1.4, 5.0, 1.0, "timeout_s (504), client gone (499),\nslow body (408), shutdown (503)", fc("#f2f2f2"),
           lw(1.5), fontsize(11));
    ax.text(3.6, 0.72, "every stage can fail; every failure is logged with a type", ha("center"), va("top"),
            fontsize(10), color("#555555"));
    // The median request of the load test, to scale.
    const double x0 = 0.5, scale = 14.4 / total_ms;
    ax.text(x0, -0.25,
            f("the median request of the load test, to scale: queue {:.2f} ms, first token after {:.2f} ms, then "
              "{:.0f} tokens at {:.3f} ms each: {:.1f} ms in total",
              q, ttft, median(tokens), median(per_token), total_ms),
            fontsize(10.5), va("bottom"));
    ax.rect(x0, -0.95, q * scale, 0.55, fc("#fdf1c7"), ec("black"), lw(1));
    ax.rect(x0 + q * scale, -0.95, (ttft - q) * scale, 0.55, fc(ORANGE), ec("black"), lw(1));
    ax.rect(x0 + ttft * scale, -0.95, (total_ms - ttft) * scale, 0.55, fc("#8fd08f"), ec("black"), lw(1));
    ax.text(x0 + (ttft + total_ms) / 2 * scale, -0.68,
            "decode: one engine step per token, shared with the other running requests", ha("center"), va("center"),
            fontsize(10.5));
    ax.text(x0 + ttft / 2 * scale, -1.08, "queue + prefill", ha("center"), va("top"), fontsize(10));
    ax.set_title("The life of a request in serving/server.hpp", fontsize(15));
    save(fig, "request_lifecycle");
}

void fig_latency_cdf(const Observed& o) {
    Figure fig(13, 4.9);
    const auto ax = fig.subplots(1, 2);
    const auto draw = [&](Axes& a, const std::string& name, auto value) {
        std::vector<double> all;
        for (std::size_t v = 0; v < o.versions.size(); ++v) {
            std::vector<double> x, y;
            for (const Record* r : o.ok(o.versions[v])) x.push_back(value(*r) * 1e3);
            std::sort(x.begin(), x.end());
            for (std::size_t i = 0; i < x.size(); ++i)
                y.push_back(static_cast<double>(i + 1) / static_cast<double>(x.size()));
            a.plot(x, y, color(v == 0 ? BLUE : ORANGE), lw(2), label(f("{} ({} ok)", o.versions[v], x.size())));
            all.insert(all.end(), x.begin(), x.end());
        }
        const Percentiles p(all);
        const std::vector<std::pair<double, std::string>> marks = {{p.p50, "p50"}, {p.p95, "p95"}, {p.p99, "p99"}};
        for (std::size_t i = 0; i < marks.size(); ++i) {
            const auto& [x, mark] = marks[i];
            a.axvline(x, color(GREY), ls(i == 0 ? "-" : i == 1 ? "--" : ":"), lw(1.2));
            a.text(x, 0.04 + 0.1 * static_cast<double>(i),
                   f(" {} {:.{}f} ms ", mark, x,
                     x < 1    ? 2
                     : x < 10 ? 1
                              : 0),
                   fontsize(10), color("#444444"), ha(i == 1 ? "right" : "left"));
        }
        a.set_xscale("log")
            .set_xlim(0.8 * *std::min_element(all.begin(), all.end()), 9 * p.p99)
            .set_xlabel("milliseconds (log scale)")
            .set_ylabel("fraction of successful requests ≤ x")
            .set_title(name);
        a.legend(loc("upper left"));
    };
    draw(*ax[0], "end-to-end latency", [](const Record& r) { return r.latency_s; });
    draw(*ax[1], "time to first token", [](const Record& r) { return r.ttft_s.value_or(0); });
    fig.suptitle("Latency CDF of the load test: height 0.9 at x means that 90% of the requests took x or less");
    save(fig, "latency_cdf");
}

void fig_taxonomy(const Observed& o) {
    Figure fig(11, 5.8);
    Axes& ax = fig.axes();
    std::vector<std::string> names, face;
    std::vector<double> counts;
    for (const ModeCount& m : o.analysis.taxonomy.modes) {
        names.push_back(m.mode.name), counts.push_back(static_cast<double>(m.count));
        face.push_back(m.mode.against_slo ? STATIC : BLUE);
    }
    ax.barh(names, counts, 0.76, colors(face));
    for (std::size_t i = 0; i < names.size(); ++i) {
        const ModeCount& m = o.analysis.taxonomy.modes[i];
        ax.text(counts[i] + 4, static_cast<double>(i),
                f("{} ({:.1%}){}", m.count, counts[i] / static_cast<double>(o.log.size()),
                  m.first_seen ? f(", first at {:.1f} s", *m.first_seen) : ""),
                va("center"), fontsize(10));
    }
    ax.invert_y()
        .set_xlim(0, *std::max_element(counts.begin(), counts.end()) * 1.38)
        .set_xlabel("requests (a request can have several modes)");
    ax.legend({patch_handle("counts against the availability SLO", fc(STATIC)),
               patch_handle("quality / input / client issue", fc(BLUE))},
              loc("center right"), fontsize(10.5));
    ax.set_title(f("Failure modes in {} logged requests (monitor.cpp)", o.log.size()));
    save(fig, "failure_taxonomy");
}

void fig_drift(const Observed& o) {
    const Drift& d = o.analysis.drift;
    Figure fig(16, 5);
    const auto ax = fig.subplots(1, 3);
    Vec t, by_length, by_char;
    for (const DriftWindow& w : d.windows)
        t.push_back(w.t), by_length.push_back(w.psi_length), by_char.push_back(w.psi_chars);
    ax[0]->axhline(0.1, color(GREY), ls(":"), lw(1.2)).axhline(0.25, color(STATIC), ls("--"), lw(1.2));
    ax[0]
        ->text(19.6, 0.27, "0.25: major shift", color(STATIC), fontsize(10), ha("right"))
        .text(19.6, 0.092, "0.1: moderate", color("#555555"), fontsize(10), ha("right"), va("top"));
    ax[0]
        ->plot(t, by_length, "o-", color(BLUE), lw(1.8), label("prompt length"))
        .plot(t, by_char, "s-", color(ORANGE), lw(1.8), label("character histogram"));
    ax[0]
        ->set_yscale("log")
        .set_ylim(0.01, 30)
        .set_xlabel("time in the load test (s)")
        .set_ylabel("PSI against the first 30%")
        .set_title("Drift, window by window");
    ax[0]->legend(loc("upper left"));

    const auto compare = [&](Axes& a, const std::vector<double>& ref, const std::vector<double>& cur,
                             const std::vector<std::string>& names, const std::string& c, double turn) {
        Vec left, right, r, q, at;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double x = static_cast<double>(i);
            at.push_back(x), left.push_back(x - 0.2), right.push_back(x + 0.2);
            r.push_back(ref[i] / total(ref)), q.push_back(cur[i] / total(cur));
        }
        a.bar(left, r, 0.4, color(GREY), label("reference (first 30%)"))
            .bar(right, q, 0.4, color(c), label("last 10%"));
        a.set_xticks(at, names, rotation(turn), fontsize(10))
            .set_ylabel("share")
            .legend(loc(turn > 0 ? "upper left" : "upper right"));
    };
    std::vector<std::string> bins = {f("<{:.0f}", d.length_edges[0])};
    for (const double e : d.length_edges) bins.push_back(f("≥{:.0f}", e));
    compare(*ax[1], d.reference.features.length, d.current.features.length, bins, BLUE, 45);
    ax[1]
        ->set_xlabel("prompt length (characters; bins of 10% of the reference)")
        .set_title(f("Prompt length: PSI {:.2f}", d.current.psi_length));
    compare(*ax[2], d.reference.features.classes, d.current.features.classes, CHAR_CLASSES, ORANGE, 0);
    ax[2]->set_title(f("Character classes: PSI {:.2f}\n(single characters: PSI {:.2f}, KL {:.2f})",
                       d.current.psi_classes, d.current.psi_chars, d.current.kl_chars));
    fig.suptitle("Input drift: from 10 s on, half of the clients send long ALL-CAPS prompts");
    save(fig, "drift_psi");
}

void fig_dashboard(const Observed& o) {
    const double t0 = o.log.front().t, end = o.log.back().t - t0;
    const int seconds = static_cast<int>(std::ceil(end));
    Vec middle;
    for (int s = 0; s < seconds; ++s) middle.push_back(s + 0.5);
    const auto second = [&](const Record& r) { return static_cast<std::size_t>(std::min(r.t - t0, seconds - 1e-9)); };
    Figure fig(17, 9);
    const auto ax = fig.subplots(2, 3);

    const std::vector<std::tuple<std::string, std::function<bool(const Record&)>, std::string>> outcomes = {
        {"200", [](const Record& r) { return r.ok(); }, CONTINUOUS},
        {"4xx: the client's fault", [](const Record& r) { return !r.counts_for_slo(); }, BLUE},
        {"429: overload", [](const Record& r) { return r.status == 429; }, ORANGE},
        {"5xx / timeout", [](const Record& r) { return r.status >= 500; }, STATIC}};
    Vec bottom(middle.size());
    for (const auto& [name, belongs, c] : outcomes) {
        Vec n(middle.size());
        for (const Record& r : o.log)
            if (belongs(r)) ++n[second(r)];
        ax[0]->bar(middle, n, 1.0, color(c), base(bottom), label(name));
        for (std::size_t i = 0; i < n.size(); ++i) bottom[i] += n[i];
    }
    ax[0]->set_title("requests per second, by outcome").legend(loc("upper left"));

    std::vector<std::vector<double>> latency(middle.size());
    Vec tokens(middle.size());
    for (const Record* r : o.ok())
        latency[second(*r)].push_back(r->latency_s * 1e3), tokens[second(*r)] += static_cast<double>(r->output_tokens);
    for (const auto& [q, style] : {std::pair{50, "-"}, std::pair{95, "--"}, std::pair{99, ":"}}) {
        Vec y;
        for (const auto& l : latency) y.push_back(percentile(l, q));
        ax[1]->plot(middle, y, ls(style), color(BLUE), lw(1.8), label(f("p{}", q)));
    }
    const double slo_ms = o.analysis.slis.latency_slo_s * 1e3;
    ax[1]
        ->axhline(slo_ms, color(STATIC), lw(1.2))
        .set_yscale("log")
        .set_title(f("latency (ms), SLO line at {:.0f} ms", slo_ms))
        .legend(loc("upper right"));

    ax[2]
        ->plot(middle, tokens, color(CONTINUOUS), lw(1.8))
        .fill_between(middle, tokens, 0.0, color(CONTINUOUS), alpha(0.2))
        .set_title("tokens generated per second");

    Vec at, depth;
    for (const Record& r : o.log) at.push_back(r.t - t0), depth.push_back(static_cast<double>(r.queue_depth));
    ax[3]->scatter(at, depth, ms(2.6), color(ORANGE)).set_title("queue depth seen at arrival (both models)");

    for (std::size_t i = 0; i < BURN_RULES.size(); ++i) {
        const BurnRates b = burn_rates(o.log, BURN_RULES[i].long_s, o.analysis.slis.slo);
        const std::string c = i == 0 ? STATIC : PURPLE;
        ax[4]
            ->plot(b.t, b.rate, color(c), lw(1.8),
                   label(f("{:g} s window, threshold {:g}", BURN_RULES[i].long_s, BURN_RULES[i].threshold)))
            .axhline(BURN_RULES[i].threshold, color(c), ls(":"), lw(1.2));
    }
    ax[4]
        ->set_yscale("log")
        .set_ylim(0.3, 150)
        .set_title("availability error-budget burn rate (99% SLO)")
        .legend(loc("upper left"));

    double highest = 1;
    for (std::size_t v = 0; v < o.versions.size(); ++v) {
        Vec x, share;
        double bad = 0;
        for (const Record* r : o.ok(o.versions[v])) {
            bad += r->has_mode("degenerate_repetition");
            x.push_back(r->t - t0), share.push_back(100 * bad / static_cast<double>(x.size()));
            if (x.size() >= 20) highest = std::max(highest, share.back());  // the first shares are pure luck
        }
        ax[5]->step(x, share, where("post"), color(v == 0 ? BLUE : ORANGE), lw(1.8),
                    label(f("{}{}: {:.0f}/{}", o.versions[v], v == 0 ? "" : " (canary)", bad, x.size())));
    }
    ax[5]->set_ylim(-0.03 * highest, 1.5 * highest);  // with room for the legend
    ax[5]->set_title("degenerate outputs so far (%), by version").legend(loc("upper right"));

    const double canary =
        o.analysis.versions.size() > 1 ? std::max(o.analysis.versions[0].first, o.analysis.versions[1].first) : 0;
    for (Axes* a : ax) a->axvline(canary, color(GREY), ls("--"), lw(1.2)).set_xlabel("time (s)").set_xlim(0, seconds);
    std::vector<std::string> firing;
    for (const Alert& r : o.rules)
        if (r.firing) firing.push_back(r.name.substr(0, r.name.find(" (")));
    const std::size_t shown = std::min<std::size_t>(4, firing.size());
    fig.suptitle(f("A dashboard drawn from the request log (dashed line: the canary starts)\n{} alerts firing: {}{}",
                   firing.size(), join({firing.begin(), firing.begin() + static_cast<std::ptrdiff_t>(shown)}, ", "),
                   firing.size() > shown ? ", ..." : ""),
                 fontsize(14));
    save(fig, "dashboard");
}

// ---------------------------------------------------------------- batching

void fig_roofline() {
    Figure fig(13.5, 5.4);
    const auto ax = fig.subplots(1, 2);
    const double bandwidth = 2.0, peak = 312;  // A100: 2 TB/s memory, 312 TFLOP/s in bf16
    const Vec x = logspace(-1, 4, 60).vec();
    Vec roof;
    for (const double v : x) roof.push_back(std::min(peak, bandwidth * v));
    ax[0]->plot({0.1, peak / bandwidth, 1e4}, {0.1 * bandwidth, peak, peak}, color("black"), lw(2));
    ax[0]
        ->axvline(peak / bandwidth, color(GREY), ls(":"), lw(1.2))
        .text(peak / bandwidth * 1.15, 0.35, f("ridge point\n≈ {:.0f} FLOPs/byte", peak / bandwidth), fontsize(10),
              color("#555555"));
    for (const double b : {1, 8, 64}) {
        ax[0]->scatter({b}, {bandwidth * b}, ms(8), color(BLUE), zorder(3));
        ax[0]->text(b, bandwidth * b, f("decode, batch {:.0f}", b), offset(9, -10), fontsize(10.5), color(BLUE));
    }
    ax[0]
        ->scatter({2048}, {peak}, ms(8), marker("s"), color(ORANGE), zorder(3))
        .text(2048, peak, "prefill, 2,048 tokens", offset(0, -9), ha("center"), va("top"), fontsize(10.5),
              color("#b35900"));
    ax[0]
        ->text(0.13, 60, "memory-bound:\nspeed = bandwidth\n× intensity", fontsize(10.5), va("center"))
        .text(1000, 480, "compute-bound", fontsize(10.5));
    ax[0]
        ->set_xscale("log")
        .set_yscale("log")
        .set_ylim(0.1, 1500)
        .set_xlabel("arithmetic intensity (FLOPs per byte moved)")
        .set_ylabel("attainable TFLOP/s");
    ax[0]->set_title("Sketch: a 7B model in fp16 on an A100\n(intensity ≈ tokens in the batch)");

    const Roofline r = measure_roofline();
    const double gb = r.bandwidth / 1e9, top = r.peak / 1e9;
    ax[1]->plot({0.2, top / gb, 1000}, {0.2 * gb, top, top}, color("black"), lw(2),
                label(f("roof: reads {:.0f} GB/s, best product {:.0f} GFLOP/s", gb, top)));
    Vec intensity, general, few, streaming;
    for (const RooflinePoint& p : r.points) {
        intensity.push_back(p.intensity), general.push_back(p.general / 1e9);
        if (p.streaming > 0) few.push_back(p.intensity), streaming.push_back(p.streaming / 1e9);
        if (p.rows == 1 || p.rows == 8 || p.rows == 64)
            ax[1]->text(p.intensity, p.streaming / 1e9, f("b={}", p.rows), offset(-4, 6), ha("right"), fontsize(10),
                        color(BLUE));
        if (p.rows == 2 || p.rows == 16 || p.rows == 256 || p.rows == 2048)
            ax[1]->text(p.intensity, p.general / 1e9, f("b={}", p.rows), offset(6, -10), fontsize(10),
                        color("#b35900"));
    }
    ax[1]->plot(few, streaming, "o-", color(BLUE), ms(6), lw(1.8), label("one pass over W (kernels.hpp)"));
    ax[1]->plot(intensity, general, "s-", color(ORANGE), ms(5.5), lw(1.8),
                label("general matmul: copies W into blocks first"));
    ax[1]
        ->set_xscale("log")
        .set_yscale("log")
        .set_xlim(0.2, 1000)
        .set_ylim(4, top * 2.2)
        .set_xlabel("arithmetic intensity (FLOPs per byte moved)")
        .set_ylabel("GFLOP/s");
    ax[1]
        ->set_title("Measured on this CPU: y = x W for b rows of x\n(W: 4096 × 4096 float, 64 MB)")
        .legend(loc("lower right"));
    fig.suptitle("Why decode is memory-bound and prefill is compute-bound");
    save(fig, "roofline");
}

void fig_gantt(GPT<float>& model, const std::vector<i64>& data) {
    const std::vector<Request> trace = make_trace(data, 30, 1000, 1);
    const Replay runs[] = {replay(model, trace, "static", {.max_batch = 4}),
                           replay(model, trace, "continuous", {.max_batch = 4})};
    double end = 0;
    for (const Replay& r : runs)
        for (const Request& q : r.requests) end = std::max(end, *q.t_finish * 1e3);
    Figure fig(12.5, 9);
    const auto ax = fig.subplots(2, 1);
    for (int k = 0; k < 2; ++k) {
        const std::string c = k == 0 ? STATIC : CONTINUOUS;
        const Summary s = summarize(runs[k]);
        for (std::size_t i = 0; i < runs[k].requests.size(); ++i) {
            const Request& q = runs[k].requests[i];
            const double y = static_cast<double>(i), arrival = q.arrival * 1e3, first = *q.t_first * 1e3,
                         last = q.token_times.back() * 1e3, finish = *q.t_finish * 1e3;
            ax[k]
                ->rect(arrival, y - 0.4, first - arrival, 0.8, fc("#d9d9d9"), ec("none"))
                .rect(first, y - 0.4, last - first, 0.8, fc(c), ec("none"));
            if (finish > last + 1e-6)
                ax[k]->rect(last, y - 0.4, finish - last, 0.8, fc("#f7caca"), ec(c), lw(0.6), hatch("///"));
            ax[k]->plot({arrival, arrival}, {y - 0.45, y + 0.45}, color("black"), lw(1.5));
        }
        ax[k]->set_xlim(0, end * 1.02).set_ylim(-1, 30).invert_y().set_ylabel("request (by arrival)");
        ax[k]->set_title(
            f("{} batching, at most 4 at a time: median latency {:.1f} ms, p99 {:.1f} ms, {:,.0f} tokens/s",
              k == 0 ? "static" : "continuous", s.latency.p50 * 1e3, s.latency.p99 * 1e3, s.throughput));
    }
    ax[1]->set_xlabel("time (ms; compute is real, idle gaps are simulated)");
    ax[0]->legend(
        {patch_handle("waiting (queue + prefill)", fc("#d9d9d9")), patch_handle("generating tokens", fc(STATIC)),
         patch_handle("done, waiting for the longest request of its batch", fc("#f7caca"), ec(STATIC), hatch("///"))},
        loc("upper right"), fontsize(10.5));
    ax[1]->legend(
        {patch_handle("waiting (queue + prefill)", fc("#d9d9d9")), patch_handle("generating tokens", fc(CONTINUOUS))},
        loc("upper right"), fontsize(10.5));
    fig.suptitle("30 random arrivals (1,000 per second) replayed on the real mini-GPT");
    save(fig, "batching_gantt");
}

/// Reserved but unused share of the KV memory, averaged over the busy time.
double waste(const Replay& r, i64 TimelineStep::* reserved) {
    double used = 0, all = 0;
    for (const TimelineStep& s : r.timeline) {
        used += (s.t1 - s.t0) * static_cast<double>(s.used_tokens);
        all += (s.t1 - s.t0) * static_cast<double>(s.*reserved);
    }
    return 1 - used / all;
}

void fig_kv(GPT<float>& model, const std::vector<i64>& data) {
    const std::vector<Request> trace = make_trace(data);
    const Replay fixed = replay(model, trace, "static", {.max_batch = 16}),
                 paged = replay(model, trace, "continuous", {.max_batch = 16});
    Figure fig(17, 5.4);
    const auto ax = fig.subplots(1, 3, {.width_ratios = {1.45, 0.95, 1.05}});
    // A step curve has thousands of steps: read it at 700 moments.
    const auto curve = [&](const Replay& r, i64 TimelineStep::* value, const std::string& name, const std::string& c,
                           const std::string& style) {
        Vec x, y;
        std::size_t k = 0;
        for (const double t : linspace(0, r.timeline.back().t1, 700)) {
            while (k + 1 < r.timeline.size() && r.timeline[k].t1 < t) ++k;
            x.push_back(t * 1e3), y.push_back(t < r.timeline[k].t0 ? 0 : static_cast<double>(r.timeline[k].*value));
        }
        ax[0]->plot(x, y, color(c), ls(style), lw(1.3), label(name));
    };
    curve(fixed, &TimelineStep::reserved_tokens, "static: rectangles", STATIC, "-");
    curve(paged, &TimelineStep::contiguous_tokens, "continuous: longest length reserved", ORANGE, "-");
    curve(paged, &TimelineStep::reserved_tokens, "continuous: paged, blocks of 8", BLUE, "-");
    curve(paged, &TimelineStep::used_tokens, "continuous: tokens really cached", "black", ":");
    ax[0]
        ->set_ylim(0, 700)
        .set_xlabel("time (ms)")
        .set_ylabel("KV cache (tokens; 1 KB each)")
        .set_title("KV memory over the replayed trace")
        .legend(loc("upper right"), ncol(2));

    const TimelineStep& busiest = *std::max_element(
        paged.timeline.begin(), paged.timeline.end(),
        [](const TimelineStep& a, const TimelineStep& b) { return a.tables.size() < b.tables.size(); });
    const std::vector<std::string> palette = {"#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a",
                                              "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94",
                                              "#e377c2", "#f7b6d2", "#bcbd22", "#17becf"};
    std::vector<std::string> face(64, "white");
    std::size_t owner = 0;
    for (const auto& [rid, table] : busiest.tables) {
        for (const i64 b : table) face[b] = palette[owner % palette.size()];
        ++owner;
    }
    for (int b = 0; b < 64; ++b) {
        const double x = b % 8, y = 7 - b / 8;
        ax[1]->rect(x, y, 1, 1, fc(face[b]), ec("#888888"), lw(0.7));
        ax[1]->text(x + 0.5, y + 0.5, f("{}", b), ha("center"), va("center"), fontsize(9.5),
                    color(face[b] == "white" ? "#aaaaaa" : "black"));
    }
    ax[1]->set_xlim(0, 8).set_ylim(0, 8).set_aspect_equal().axis_off();
    ax[1]->set_title(f("The 64 physical blocks at t = {:.0f} ms:\n{} requests (colours), {} free (white)",
                       busiest.t1 * 1e3, busiest.tables.size(), std::count(face.begin(), face.end(), "white")));

    std::vector<std::string> names, bar_colors;
    Vec share;
    for (const i64 block : {1, 2, 4, 8, 16, 32}) {
        share.push_back(100 * waste(replay(model, trace, "continuous", {.max_batch = 16, .block_size = block}, 1),
                                    &TimelineStep::reserved_tokens));
        names.push_back(f("{}", block)), bar_colors.push_back(BLUE);
    }
    share.push_back(100 * waste(paged, &TimelineStep::contiguous_tokens));
    names.push_back("longest\nlength"), bar_colors.push_back(ORANGE);
    share.push_back(100 * waste(fixed, &TimelineStep::reserved_tokens));
    names.push_back("static"), bar_colors.push_back(STATIC);
    ax[2]->bar(names, share, 0.8, colors(bar_colors));
    for (std::size_t i = 0; i < share.size(); ++i)
        ax[2]->text(static_cast<double>(i), share[i] + 1, f("{:.0f}%", share[i]), ha("center"), va("bottom"),
                    fontsize(10.5));
    ax[2]
        ->set_ylim(0, 1.12 * *std::max_element(share.begin(), share.end()))
        .set_ylabel("reserved but unused KV memory (%)")
        .set_xlabel("paged: block size in tokens (blue), or reserved in one piece");
    ax[2]->set_title("Waste, averaged over time");
    save(fig, "kv_paging");
    std::vector<std::string> parts;
    for (std::size_t i = 0; i < share.size(); ++i)
        parts.push_back(f("{} {:.0f}%", replace_all(names[i], "\n", " "), share[i]));
    print("  KV waste: {}", join(parts, ", "));
}

void fig_tradeoff(GPT<float>& model, const std::vector<i64>& data) {
    const std::vector<Request> saturated = make_trace(data, 300, 10000);
    Figure fig(13.5, 5.2);
    const auto ax = fig.subplots(1, 2);
    for (const std::string policy : {"static", "continuous"}) {
        const std::string c = policy == "static" ? STATIC : CONTINUOUS;
        Vec x, y;
        for (const i64 b : {1, 2, 4, 8, 16, 32, 64}) {
            const Summary s = summarize(replay(model, saturated, policy, {.max_batch = b}));
            x.push_back(s.throughput / 1000), y.push_back(s.tpot.p50 * 1e3);
            ax[0]->text(x.back(), y.back(), f("{}", b), offset(6, 5), fontsize(10), color(c));
        }
        ax[0]->plot(x, y, "o-", color(c), lw(2), label(policy));
    }
    ax[0]
        ->set_yscale("log")
        .set_xlabel("throughput (thousand tokens/s, saturated server)")
        .set_ylabel("time per output token, median (ms, log scale)")
        .set_title("The mini-GPT: largest batch 1 to 64 (labels)")
        .legend(loc("lower right"));

    const ThroughputCurve t = throughput_curve(big_model());
    Vec x, speed, step;
    for (const auto& r : t.rows) {
        x.push_back(static_cast<double>(x.size()));
        speed.push_back(r.tokens_per_s()), step.push_back(r.step_s * 1e3);
    }
    std::vector<std::string> names;
    for (const auto& r : t.rows) names.push_back(f("{}", r.batch));
    ax[1]
        ->plot(x, speed, "o-", color(BLUE), lw(2))
        .set_xticks(x, names)
        .set_ylim(0, 1.15 * *std::max_element(speed.begin(), speed.end()))
        .set_xlabel("batch size")
        .set_ylabel("decode tokens/s", color(BLUE));
    Axes& right = ax[1]->twinx();
    right.plot(x, step, "s--", color(ORANGE), lw(1.8))
        .set_yscale("log")
        .set_ylabel("ms per decode step (log scale)", color("#b35900"));
    ax[1]->set_title(
        f("A {:.0f}M-parameter GPT: {}× the batch costs\n{:.1f}× the time at first, {}× the batch {:.0f}× in the end",
          static_cast<double>(t.n_params) / 1e6, t.rows[2].batch, step[2] / step[0], t.rows.back().batch,
          step.back() / step[0]));
    fig.suptitle("The throughput-latency trade-off of the batch size");
    save(fig, "throughput_latency");
}

// ---------------------------------------------------------------- quantization

std::string short_name(const std::string& label) {
    static const std::map<std::string, std::string> names = {{"int8 per-tensor", "int8\ntensor"},
                                                             {"int8 per-channel", "int8\nchannel"},
                                                             {"int4 per-channel", "int4\nchannel"},
                                                             {"int4 group 64", "int4\ngroup 64"},
                                                             {"int4 group 32", "int4\ngroup 32"}};
    const auto it = names.find(label);
    return it == names.end() ? label : it->second;
}

void fig_quantization(GPT<float>& model, const Vocab& vocab) {
    const QuantizationResults q = measure_quantization(model, vocab);
    std::vector<std::string> names;
    Vec at, kb, changed, extra;
    for (const VariantResult& v : q.variants) {
        at.push_back(static_cast<double>(at.size())), names.push_back(short_name(v.label));
        kb.push_back(static_cast<double>(v.bytes) / 1024), changed.push_back(100 * (1 - v.agreement));
        extra.push_back(v.train_loss - q.variants[0].train_loss);
    }
    Figure fig(17, 5.2);
    const auto ax = fig.subplots(1, 3);
    ax[0]
        ->bar(at, kb, 0.8, color(BLUE))
        .set_xticks(at, names, fontsize(10))
        .set_ylim(0, 470)
        .set_ylabel("model size (KB)")
        .set_title("Size, and how many times smaller\n(embeddings + LayerNorms stay fp32)");
    for (std::size_t i = 1; i < kb.size(); ++i)
        ax[0]->text(at[i], kb[i] + 6, f("{:.1f}×", kb[0] / kb[i]), ha("center"), fontsize(10.5));
    ax[1]
        ->bar(at, changed, 0.6, color(PURPLE))
        .set_xticks(at, names, fontsize(10))
        .set_ylim(0, 1.15 * *std::max_element(changed.begin(), changed.end()))
        .set_ylabel("% of next-character predictions that change", color("#6b4c9a"));
    ax[1]->set_title("Quality: int8 is nearly free, int4 is not");
    Axes& right = ax[1]->twinx();
    right.plot(at, extra, "o-", color(ORANGE), lw(1.8))
        .set_ylim(-0.002, 1.15 * *std::max_element(extra.begin(), extra.end()))
        .set_ylabel("extra loss on the memorized training text", color("#b35900"));

    Vec left, shifted, before, after;
    std::vector<std::string> schemes;
    for (const VariantResult& v : q.outlier) {
        if (v.label == "fp32") continue;
        const double x = static_cast<double>(schemes.size());
        const auto original = std::find_if(q.variants.begin(), q.variants.end(),
                                           [&](const VariantResult& w) { return w.label == v.label; });
        left.push_back(x - 0.2), shifted.push_back(x + 0.2);
        before.push_back(100 * (1 - original->agreement)), after.push_back(100 * (1 - v.agreement));
        schemes.push_back(short_name(v.label));
        ax[2]->text(x + 0.2, after.back() + 0.3, f("{:.0%} of the\nother weights\nbecome 0", v.zero_fraction),
                    ha("center"), va("bottom"), fontsize(9.5));
    }
    ax[2]
        ->bar(left, before, 0.4, color(GREY), label("original weights"))
        .bar(shifted, after, 0.4, color(STATIC), label("one column of W_v × 50 (same function)"));
    ax[2]
        ->set_xticks({0, 1, 2}, schemes, fontsize(10))
        .set_ylim(0, 1.5 * *std::max_element(after.begin(), after.end()))
        .set_ylabel("% of next-character predictions that change")
        .set_title("The outlier problem")
        .legend(loc("upper right"));
    fig.suptitle("Weight quantization of the mini-GPT, compared with fp32 on held-out text");
    save(fig, "quantization");
}

// ---------------------------------------------------------------- speculative decoding

void fig_speculative(GPT<float>& target, const Vocab& vocab) {
    GPT<float> small = get_draft(vocab);
    GPTDraft<float> gpt(small);
    NGramDraft ngram(train_ids(vocab), vocab.size());
    Figure fig(16, 9.4);
    const auto ax = fig.subplots(2, 2);
    const std::vector<std::tuple<std::string, Draft*, std::string>> drafts = {
        {"GPT draft (1 layer, d = 32)", &gpt, PURPLE}, {"6-gram draft (counts)", &ngram, CONTINUOUS}};
    double fastest = 1;
    for (const auto& [name, draft, c] : drafts) {
        const Sweep s = sweep(target, *draft, vocab, 0.8);
        Vec g, tested, kept, per_round, theory, speedup;
        for (const SweepRow& r : s.rows) {
            g.push_back(static_cast<double>(r.gamma)), tested.push_back(r.stats.alpha());
            kept.push_back(static_cast<double>(r.stats.accepted) / static_cast<double>(r.stats.proposed));
            per_round.push_back(r.tokens_per_round()), theory.push_back(expected_tokens(r.stats.alpha(), r.gamma));
            speedup.push_back(r.speedup), fastest = std::max(fastest, r.speedup);
        }
        ax[0]
            ->plot(g, tested, "o-", color(c), lw(2), label(name + ": α = accepted / tested"))
            .plot(g, kept, "s--", color(c), lw(1.5), ms(4.5), label(name + ": accepted / drafted"));
        ax[1]
            ->plot(g, per_round, "o-", color(c), lw(2), label(name))
            .plot(g, theory, ls(":"), color(c), lw(1.8), label("1 + α + ... + α^γ"));
        ax[2]->plot(g, speedup, "o-", color(c), lw(2), label(name));
    }
    const CallCosts cost = call_costs(target, small, ngram);
    ax[0]
        ->set_ylim(0, 1.32)
        .set_yticks({0, 0.2, 0.4, 0.6, 0.8, 1})
        .set_title(
            "A tested draft passes with the same chance at every γ;\nmore and more drafts are thrown away untested")
        .legend(loc("upper center"), ncol(2));
    ax[1]->set_title("Tokens per round (one draft + one target pass)").legend(loc("upper left"));
    ax[2]
        ->axhline(1, color(GREY), ls(":"), lw(1.2))
        .set_ylim(0, 1.2 * fastest)
        .set_ylabel("speed-up over plain decoding");
    ax[2]
        ->set_title(f(
            "Speed: checking 5 tokens costs {:.1f} single steps here,\na GPT draft step {:.2f}, a 6-gram lookup {:.2f}",
            cost.target_pass / cost.target_step, cost.draft_step / cost.target_step,
            cost.ngram_lookup / cost.target_step))
        .legend(loc("lower left"));
    for (int i = 0; i < 3; ++i) ax[i]->set_xlabel("γ (drafted tokens per round)");

    const std::vector<i64> prompt = vocab.encode("The ");
    constexpr i64 runs = 20000;
    const DistributionTest test = distribution_test(target, gpt, prompt, runs);
    const Probs exact = exact_marginals(target, prompt, 1.0, 2)[1];
    std::vector<i64> best = argsort(exact);
    std::reverse(best.begin(), best.end());
    best.resize(8);
    Vec left, right, p, q, at;
    std::vector<std::string> names;
    for (const i64 c : best) {
        const double x = static_cast<double>(at.size());
        at.push_back(x), left.push_back(x - 0.2), right.push_back(x + 0.2);
        p.push_back(exact[c]), q.push_back(test.counts[1][c] / runs), names.push_back(repr(vocab[c]));
    }
    ax[3]
        ->bar(left, p, 0.4, color(GREY), label("target alone, exact"))
        .bar(right, q, 0.4, color(CONTINUOUS), label("speculative (γ = 3), 20,000 runs"));
    ax[3]->set_xticks(at, names).set_ylabel("probability").legend(loc("upper right"));
    ax[3]->set_title(f("The 2nd generated character after 'The ' (temperature 1):\nTV {:.4f}, chi² {:.0f} < {:.0f}",
                       test.tokens[1].tv, test.tokens[1].chi2, test.tokens[1].critical));
    save(fig, "speculative");
}

}  // namespace

int main() {
    auto [model, vocab, version] = get_model();
    const std::vector<i64> data = train_ids(vocab);
    const Observed o = observe();
    fig_lifecycle(o);
    fig_roofline();
    fig_gantt(model, data);
    fig_kv(model, data);
    fig_tradeoff(model, data);
    fig_quantization(model, vocab);
    fig_speculative(model, vocab);
    fig_latency_cdf(o);
    fig_taxonomy(o);
    fig_drift(o);
    fig_dashboard(o);
}
