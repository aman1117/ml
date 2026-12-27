#pragma once
/// @file
/// Load generation for the inference server the way real traffic arrives, with faults on purpose.
///
/// The load is OPEN-LOOP: requests arrive at random moments (Poisson, fixed seed) whether or not
/// earlier ones have finished, like independent users. (A closed loop, where N clients wait for each
/// answer before sending the next request, hides overload: when the server slows down, the clients
/// slow down with it.)
///
/// Traffic (fractions are per request):
///   normal       story-like prompts (5-40 characters of the training text), mixed sampling settings,
///                some streamed, some with a stop sequence ('.', '\n' or ' ')
///   oversized    prompts of 600-2,000 characters                -> 400 prompt_too_long
///   invalid      temperature -1, max_tokens 0, a typo in a field name, top_k 999, stream "yes",
///                broken JSON                                    -> 400
///   unseen       characters the model never saw (digits, '!', 'é', '✓')
///   timeout      timeout_s of 0.5-2 ms for 200 tokens           -> 504
///   slow         a client that sends half its body, stalls longer than the server's read timeout,
///                then sends the rest                            -> 408 slow_client
///   disconnect   a streaming client that hangs up after 3 tokens -> 499 in the log
///   greedy       temperature 0 with long outputs
///   burst        at 60% of the run, `--burst` requests at once  -> 429 (queue full)
///   drift        in the second half, half the clients send LONG ALL-CAPS prompts (context truncation
///                + unknown characters: the input distribution moves, which the monitor should see)
///   canary       at 40% of the run a new model version (the 6 times smaller draft model of
///                speculative.hpp, "to cut cost") starts getting 30% of the traffic. It loops ("ten
///                steps, ten steps, ...") far more often: the monitor should catch the regression.

#include <semaphore>

#include "serving/server.hpp"

namespace serving {

// ---------------------------------------------------------------- the schedule

struct Planned {
    double t;  ///< seconds after the start
    std::string kind;
    std::string body;  ///< what is sent, usually JSON
};
struct Traffic {
    double duration = 20, rate = 40;
    u64 seed = 0;
    i64 burst = 150;
    bool faults = true, drift = true;
};

/// A random piece of text that starts at a word, lo to hi characters long.
inline std::string word_slice(const std::string& text, Generator& rng, i64 lo, i64 hi) {
    for (int attempt = 0; attempt < 100; ++attempt) {
        const auto at = static_cast<std::size_t>(rng.integers(0, static_cast<i64>(text.size()) - hi));
        if (at == 0 || text[at - 1] == ' ' || text[at - 1] == '\n')
            return text.substr(at, static_cast<std::size_t>(rng.integers(lo, hi + 1)));
    }
    return text.substr(0, static_cast<std::size_t>(lo));
}
template <class T>
const T& pick_one(const std::vector<T>& items, Generator& rng) {
    return items[static_cast<std::size_t>(rng.integers(0, static_cast<i64>(items.size())))];
}

/// Every request of the run, decided in advance by the seed.
inline std::vector<Planned> make_schedule(const Traffic& o) {
    const std::vector<std::pair<std::string, double>> faults = {
        {"oversized", 0.02}, {"invalid", 0.04},    {"unseen", 0.04}, {"timeout", 0.02},
        {"slow", 0.01},      {"disconnect", 0.02}, {"greedy", 0.08}};
    const std::vector<std::string> unseen = {"Hello! ", "Room 101: ", "café ", "✓ done. ",
                                             "Q&A: ",   "x = 42; ",   "#tag ", "@user "};
    const std::string story = read_file(transformer::default_text()), held = read_file(heldout_path());
    Generator rng(o.seed);
    std::vector<Planned> out;
    for (double t = rng.exponential(1 / o.rate); t < o.duration; t += rng.exponential(1 / o.rate)) {
        std::string kind = "normal";
        if (double u = rng.random(); o.faults)
            for (const auto& [name, fraction] : faults)
                if ((u -= fraction) < 0) {
                    kind = name;
                    break;
                }
        Json p = Json::object({{"prompt", word_slice(story, rng, 5, 40)}});
        p["max_tokens"] = static_cast<i64>(std::clamp(rng.lognormal(std::log(48.0), 0.6), 4.0, 200.0));
        p["temperature"] = pick_one<double>({0.8, 0.8, 0.8, 1.0, 1.2}, rng);
        p["seed"] = rng.integers(0, i64{1} << 31);
        if (rng.random() < 0.3) p["stream"] = true;
        if (rng.random() < 0.25) p["stop"] = Json::array({pick_one<std::string>({".", "\n", " "}, rng)});
        if (o.drift && t > o.duration / 2 && rng.random() < 0.5 && kind == "normal") {
            kind = "drift";
            p["prompt"] = upper(word_slice(held, rng, 60, 300));
        }
        if (kind == "oversized")
            p["prompt"] = (story + story).substr(0, static_cast<std::size_t>(rng.integers(600, 2000)));
        if (kind == "unseen") p["prompt"] = pick_one(unseen, rng) + p["prompt"].str();
        if (kind == "timeout") p["max_tokens"] = 200, p["timeout_s"] = rng.uniform(0.0005, 0.002);
        if (kind == "disconnect") p["max_tokens"] = 200, p["stream"] = true;
        if (kind == "greedy") p["temperature"] = 0.0, p["max_tokens"] = rng.integers(100, 200), p.erase("stop");
        std::string body = p.dump();
        if (kind == "invalid") {
            switch (rng.integers(0, 6)) {
                case 0:
                    p["temperature"] = -1;
                    break;
                case 1:
                    p["max_tokens"] = 0;
                    break;
                case 2:
                    p["max_token"] = Json(p["max_tokens"]), p.erase("max_tokens");
                    break;
                case 3:
                    p["top_k"] = 999;
                    break;
                case 4:
                    p["stream"] = "yes";
                    break;
                default:
                    p = Json();
            }
            body = p.is_null() ? "{'prompt': 'single quotes are not JSON'" : p.dump();
        }
        out.push_back({t, kind, body});
    }
    if (o.faults)
        for (i64 i = 0; i < o.burst; ++i) {
            Json p = Json::object({{"prompt", word_slice(story, rng, 5, 40)}, {"max_tokens", 120}});
            p["seed"] = rng.integers(0, i64{1} << 31);
            out.push_back({0.6 * o.duration + static_cast<double>(i) * 1e-4, "burst", p.dump()});
        }
    std::stable_sort(out.begin(), out.end(), [](const Planned& a, const Planned& b) { return a.t < b.t; });
    return out;
}

// ---------------------------------------------------------------- the clients

struct Outcome {
    int status = -1;  ///< -1: no answer
    std::string error_type;
    i64 tokens = 0;
    std::optional<double> ttft;
    double latency = 0;  ///< seconds, measured here
};

/// One well-behaved request.
inline void post(const std::string& url, const std::string& body, Outcome& out) {
    const double t0 = now();
    std::optional<double> first_piece;
    const HttpResponse r = http_request("POST", url + "/v1/completions", body, {{"Content-Type", "application/json"}},
                                        30, [&](std::string_view) {
                                            if (!first_piece) first_piece = now() - t0;
                                        });
    out.status = r.status;
    if (r.headers.at("content-type") != "text/event-stream") {
        const Json answer = Json::parse(r.body);
        if (r.status != 200) out.error_type = answer["error"]["type"].str();
        else
            out.tokens = answer["usage"]["completion_tokens"].integer(), out.ttft = answer["timing"]["ttft_s"].number();
        return;
    }
    out.ttft = first_piece;
    for (const std::string& line : split_lines(r.body)) {
        if (!line.starts_with("data: {")) continue;
        const Json event = Json::parse(line.substr(6));
        if (event.contains("error")) out.error_type = event["error"]["type"].str();
        else if (event.contains("usage")) out.tokens = event["usage"]["completion_tokens"].integer();
    }
}
inline int status_of(const std::string& response) {
    return response.size() > 12 ? std::stoi(response.substr(9, 3)) : -1;
}

/// Sends half its body, stalls, then sends the rest.
inline void slow_client(const Url& u, const std::string& head, const std::string& body, double stall, Outcome& out) {
    Socket s = Socket::connect(u.host, u.port);
    s.send_all(head + body.substr(0, body.size() / 2));
    std::this_thread::sleep_for(std::chrono::duration<double>(stall));
    s.send_all(body.substr(body.size() / 2));
    std::string answer;
    for (std::string more; !(more = s.receive(65536)).empty();) answer += more;
    out.status = status_of(answer);
}
/// Reads three events of a stream and hangs up.
inline void impatient_client(const Url& u, const std::string& head, const std::string& body, Outcome& out) {
    const double t0 = now();
    Socket s = Socket::connect(u.host, u.port);
    s.send_all(head + body);
    std::string answer;
    while (count_of(answer, "data: ") < 3) {
        const std::string more = s.receive(65536);
        if (more.empty()) break;
        answer += more;
        if (!out.ttft && contains(answer, "data: ")) out.ttft = now() - t0;
    }
    out.status = status_of(answer);
    out.error_type = "hung_up";
}

inline Outcome fire(const std::string& url, const Planned& p, double read_timeout) {
    const Url u = Url::parse(url);
    const std::string head =
        f("POST /v1/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: "
          "{}\r\nConnection: close\r\n\r\n",
          u.host, p.body.size());
    Outcome out;
    const double t0 = now();
    try {
        if (p.kind == "slow") slow_client(u, head, p.body, read_timeout + 0.5, out);
        else if (p.kind == "disconnect") impatient_client(u, head, p.body, out);
        else post(url, p.body, out);
    } catch (const std::exception&) {  // the server closed the connection on us
        out.error_type = "connection";
    }
    out.latency = now() - t0;
    return out;
}

/// Fire the schedule on time, whatever the server does. `rollout` runs once, at time `rollout_at`.
inline std::vector<Outcome> run_load(const std::string& url, const std::vector<Planned>& schedule, double read_timeout,
                                     double rollout_at, const std::function<void()>& rollout) {
    std::vector<Outcome> results(schedule.size());
    std::counting_semaphore<> due(0);  // how many requests may be sent by now
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> clients;
    for (int i = 0; i < 256; ++i)
        clients.emplace_back([&] {
            for (;;) {
                due.acquire();
                const std::size_t k = next++;
                if (k >= schedule.size()) return;
                results[k] = fire(url, schedule[k], read_timeout);
            }
        });
    const double start = now();
    const auto wait_until = [&](double t) {
        std::this_thread::sleep_for(std::chrono::duration<double>(std::max(0.0, start + t - now())));
    };
    bool rolled_out = false;
    for (const Planned& p : schedule) {
        if (rollout && !rolled_out && p.t >= rollout_at) wait_until(rollout_at), rollout(), rolled_out = true;
        wait_until(p.t);
        due.release();
    }
    print("  all {} requests sent after {:.1f} s; waiting for the last answers...", schedule.size(), now() - start);
    due.release(static_cast<std::ptrdiff_t>(clients.size()));  // one more each: the signal to stop
    for (std::thread& c : clients) c.join();
    return results;
}

// ---------------------------------------------------------------- the report

using Counts = std::map<std::string, i64>;
inline std::string listed(const Counts& c) {
    std::vector<std::string> parts;
    for (const auto& [name, n] : c) parts.push_back(f("{}: {}", name, n));
    return join(parts, ", ");
}
inline void report(const std::vector<Planned>& schedule, const std::vector<Outcome>& results, double wall,
                   const std::string& metrics_text) {
    Counts by_status;
    std::map<std::string, Counts> by_kind;
    std::vector<double> latency, ttft;
    double tokens = 0;
    for (std::size_t i = 0; i < results.size(); ++i) {
        const Outcome& r = results[i];
        ++by_status[std::to_string(r.status)], ++by_kind[schedule[i].kind][std::to_string(r.status)];
        if (r.status != 200 || !r.error_type.empty()) continue;
        latency.push_back(r.latency), tokens += static_cast<double>(r.tokens);
        if (r.ttft) ttft.push_back(*r.ttft);
    }
    const double n = static_cast<double>(results.size()), good = static_cast<double>(latency.size());
    print("\n== Load test: {} requests in {:.1f} s ==", results.size(), wall);
    print("  successful: {} ({:.1f} req/s, {:,.0f} tokens/s); error rate {:.1%}", latency.size(), good / wall,
          tokens / wall, 1 - good / n);
    print("  by status: {}", listed(by_status));
    print("  by kind:");
    for (const auto& [kind, counts] : by_kind) print("    {:10s} {}", kind, listed(counts));
    const Percentiles l(latency), t(ttft);
    print("  client-side latency of successful requests: p50 {:.1f} ms, p95 {:.1f} ms, p99 {:.1f} ms", l.p50 * 1e3,
          l.p95 * 1e3, l.p99 * 1e3);
    print("  time to first token: p50 {:.2f} ms, p95 {:.1f} ms, p99 {:.1f} ms", t.p50 * 1e3, t.p95 * 1e3, t.p99 * 1e3);
    if (metrics_text.empty()) return print("  the server does not answer any more: no /metrics");
    Counts served;
    double generated = 0, steps = 0;
    for (const auto& [name, v] : parse_prometheus(metrics_text)) {
        if (name.starts_with("serving_requests_total")) served[split(name, "\"")[1]] = static_cast<i64>(v);
        if (name.starts_with("serving_generated_tokens")) generated += v;
        if (name.starts_with("serving_engine_steps")) steps += v;
    }
    print("  the server's own /metrics: requests by status {}, {:,.0f} tokens generated, {:,.0f} engine steps", served,
          generated, steps);
}

// ---------------------------------------------------------------- the whole test

struct LoadTest {
    std::string url;  ///< a running server; "" starts one in this process
    Traffic traffic;
    ServerOptions server;                           ///< for our own server
    bool canary = true;                             ///< roll out the draft model during the run (own server)
    double canary_fraction = 0.3, canary_at = 0.4;  ///< its share of the traffic, and when (a fraction of the run)
};
/// The server's /metrics, or "" if nobody answers.
inline std::string fetch_metrics(const std::string& url) {
    try {
        return http_request("GET", url + "/metrics").body;
    } catch (const std::exception&) {
        return "";
    }
}
/// Runs the traffic, prints a report, and leaves the server's request log in o.server.log_file.
inline void run_load_test(LoadTest o) {
    ServerOptions& s = o.server;
    s.port = 0, s.quiet = true, s.read_timeout = 2;
    const bool own = o.url.empty(), canary = own && o.canary;
    std::unique_ptr<InferenceServer> server;
    if (own) {
        if (file_exists(s.log_file)) write_file(s.log_file, "");  // a fresh log for this run
        server = build_server(s, canary);
        server->start();
        o.url = server->url();
        print("started a server in this process on {} (logs -> {})", o.url, shown_path(s.log_file));
    }
    const Traffic& t = o.traffic;
    const std::vector<Planned> schedule = make_schedule(t);
    print("schedule: {} requests over {:.0f} s (Poisson {:g}/s{})", schedule.size(), t.duration, t.rate,
          t.faults ? f(" + a burst of {} at {:.0f} s", t.burst, 0.6 * t.duration) : "");
    const double rollout_at = o.canary_at * t.duration;
    std::function<void()> rollout;
    if (canary) {
        print("canary: {} gets {:.0%} of traffic from {:.0f} s (stable: {})", server->canary_version(),
              o.canary_fraction, rollout_at, server->version());
        rollout = [&] { server->set_canary(o.canary_fraction); };
    }
    const double t0 = now();
    const std::vector<Outcome> results = run_load(o.url, schedule, s.read_timeout, rollout_at, rollout);
    report(schedule, results, now() - t0, fetch_metrics(o.url));
    if (!own) return;
    server->shutdown();
    print("\nserver stopped; {} log lines in {}. Next: ./run serving/monitor",
          split_lines(read_file(s.log_file)).size(), shown_path(s.log_file));
}

}  // namespace serving
