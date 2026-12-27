/// Correctness checks for everything in serving/: each fast implementation is compared with a
/// brute-force or reference computation. Tiny random-weight models in double keep it exact and fast.
///
///   1. static padded batching == one-at-a-time generation, greedy and seeded sampling, including
///      prompts longer than the window and window slides
///   2. continuous batching (+ preemption, stop sequences, late arrivals) == one at a time
///   3. paged KV-cache reads == the contiguous KV cache, bit for bit
///   4. int8 / int4 error <= scale / 2 for every weight; int4 pack/unpack round trip exact; the
///      quantized product == x · dequantized W; the kernels of kernels.hpp == plain arithmetic
///   5. speculative decoding: the accept/reject rule reproduces p (and a naive rule fails the same
///      test), greedy speculative == greedy target, and sampled tokens match the target's exact
///      distribution
///   6. the server over real HTTP (a tiny model on a free port): validation, response schema, stream,
///      /metrics, slow and oversized requests, the log
///   7. percentiles, Prometheus histogram buckets, PSI/KL identities, Fisher's exact test
///   8. the failure taxonomy on a synthetic log with known failures
///
///     ./run serving/serving_check
#include "serving/batching.hpp"
#include "serving/kernels.hpp"
#include "serving/monitor.hpp"
#include "serving/server.hpp"
#include "serving/speculative.hpp"

using namespace serving;

namespace {

Checks checks("Serving");

std::vector<i64> random_ids(Generator& rng, i64 V, i64 n) { return rng.integers(0, V, static_cast<std::size_t>(n)); }

// ---------------------------------------------------------------- 1-3

/// Prompts of 1 to T+6 tokens (some longer than the window), outputs long enough to slide the window
/// more than once.
std::vector<Request> make_requests(const Config& c, Generator& rng, i64 n, double temperature) {
    std::vector<Request> out;
    for (i64 i = 0; i < n; ++i) {
        const i64 L = rng.integers(1, c.block_size + 7);
        Request r{
            .prompt = random_ids(rng, c.vocab_size, L), .temperature = temperature, .seed = static_cast<u64>(100 + i)};
        r.max_tokens = rng.integers(3, 2 * c.block_size + 5);
        out.push_back(std::move(r));
    }
    return out;
}
std::vector<std::vector<i64>> one_at_a_time(GPT<double>& model, const std::vector<Request>& requests) {
    std::vector<std::vector<i64>> out;
    for (const Request& r : requests) out.push_back(reference_generate(model, r));
    return out;
}
bool same_outputs(const std::vector<Request>& requests, const std::vector<std::vector<i64>>& want) {
    for (std::size_t i = 0; i < want.size(); ++i)
        if (requests[i].out != want[i]) return false;
    return true;
}

void check_batching() {
    checks.section("1-3. Batching and the paged KV cache (tiny GPT, V=12, T=16, double)");
    GPT<double> model = tiny_model();
    const Config c = model.config;
    Generator rng(0);
    for (const auto& [temperature, label] : {std::pair{0.0, "greedy"}, std::pair{0.9, "sampled, per-request seeds"}}) {
        std::vector<Request> requests = make_requests(c, rng, 6, temperature);
        const auto want = one_at_a_time(model, requests);
        static_generate(model, pointers(requests));
        std::size_t shortest = SIZE_MAX, longest = 0, most = 0;
        for (const Request& r : requests) {
            shortest = std::min(shortest, r.prompt.size()), longest = std::max(longest, r.prompt.size());
            most = std::max(most, r.out.size());
        }
        checks.report(f("static padded batch == unbatched ({})", label), same_outputs(requests, want),
                      f("{} requests, prompts {}-{} tokens, up to {} new", requests.size(), shortest, longest, most));
    }

    for (const auto& [temperature, label] : {std::pair{0.0, "greedy"}, std::pair{0.9, "sampled"}}) {
        std::vector<Request> requests = make_requests(c, rng, 8, temperature);
        requests[1].stop = {{requests[1].prompt.back()}}, requests[5].stop = {{3, 4}};
        const auto want = one_at_a_time(model, requests);
        auto kv = PagedKVCache<double>::for_model(model, 7, 4);  // tight: forces preemption
        ContinuousBatcher<double> engine(model, kv, 4);
        i64 steps = 0, preemptions = 0;
        for (std::size_t next = 0; next < requests.size() || engine.has_work(); ++steps) {
            if (next < requests.size() && steps % 3 == 0)
                engine.add(requests[next++]);  // one new arrival every 3 steps
            engine.step();
        }
        for (const Request& r : requests) preemptions += r.n_preempted;
        const bool freed = static_cast<i64>(kv.free.size()) == kv.num_blocks;
        checks.report(f("continuous batching == unbatched ({}), all KV blocks freed", label),
                      same_outputs(requests, want) && freed,
                      f("{} staggered requests, {} steps, {} preemptions, freed: {}", requests.size(), steps,
                        preemptions, freed));
    }

    const std::vector<i64> ids = random_ids(rng, c.vocab_size, c.block_size);
    KVCache<double> cache = prefill(model, {ids.begin(), ids.begin() + 5}).cache;
    auto kv = PagedKVCache<double>::for_model(model, 8, 3);
    std::rotate(kv.free.begin(), kv.free.end() - 3, kv.free.end());  // scattered physical blocks
    const i64 layers = c.n_layer, nh = c.n_head, hs = c.d_model / c.n_head;
    kv.ensure(0, 5);
    for (i64 l = 0; l < layers; ++l) kv.write_seq(0, l, cache.k[l], cache.v[l]);
    for (i64 t = 5; t < c.block_size; ++t) {
        decode_step(model, ids[t], cache);
        kv.ensure(0, t + 1);
        const auto newest = [&](const Array<double>& a) { return a.slice(t, t + 1, 1).reshape({1, nh, 1, hs}); };
        for (i64 l = 0; l < layers; ++l) kv.write_tokens(l, {0}, {t}, newest(cache.k[l]), newest(cache.v[l]));
    }
    // The same query, once through the block table and once over the contiguous cache.
    bool same = true;
    const ArrD q = randn(rng, {1, nh, 1, hs});
    std::vector<i64> at;
    for (i64 t = 0; t < c.block_size; ++t) at.push_back(t * hs);
    for (i64 l = 0; l < layers; ++l) {
        ArrD contiguous({1, 1, nh * hs});
        std::vector<double> scratch;
        for (i64 h = 0; h < nh; ++h)
            attend_in_place(&q(0, h, 0, 0), &cache.k[l](h, 0, 0), &cache.v[l](h, 0, 0), at, hs, 0.5,
                            &contiguous(0, 0, h * hs), scratch);
        same = same && kv.attend(l, {0}, q, 0.5) == contiguous;
    }
    checks.report("attention through the block table == over a contiguous KV cache, bit for bit", same,
                  f("{} tokens in blocks {}", c.block_size, kv.sequences.at(0).table));
}

// ---------------------------------------------------------------- 4

/// |W - Ŵ| <= s / 2 for every weight.
bool within_half_a_step(const Array<float>& W, const Quantized& q) {
    for (i64 i = 0; i < W.dim(0); ++i)
        for (i64 j = 0; j < W.dim(1); ++j)
            if (std::fabs(W(i, j) - static_cast<float>(q.q(i, j)) * q.scale(i, j)) > q.scale(i, j) / 2 + 1e-7f)
                return false;
    return true;
}

void check_quantization() {
    checks.section("4. Quantization and kernels");
    Generator rng(1);
    Array<float> W({128, 96});
    for (float& w : W) w = static_cast<float>(rng.standard_normal() * 0.05);
    W(3, 7) = 1.5;  // an outlier
    checks.report("int8 per-tensor |W - Ŵ| <= s/2 everywhere", within_half_a_step(W, quant_int8_tensor(W)));
    checks.report("int8 per-channel |W - Ŵ| <= s_j/2 everywhere", within_half_a_step(W, quant_int8_channel(W)));
    bool ok = true;
    for (const i64 group : {32, 64}) {
        const Quantized q = quant_int4_group(W, group);
        ok = ok && within_half_a_step(W, q) && min(q.q) >= -7 && max(q.q) <= 7;
    }
    checks.report("int4 group 32/64 |W - Ŵ| <= s_g/2 everywhere, q in [-7, 7]", ok);
    Array<i8> pairs({2, 256});
    Array<u8> bytes({1, 256});
    for (int i = 0; i < 256; ++i)
        pairs(0, i) = static_cast<i8>(i / 16 - 8), pairs(1, i) = static_cast<i8>(i % 16 - 8),
                 bytes(0, i) = static_cast<u8>(i);
    checks.report("int4 pack/unpack round-trip (all 256 nibble pairs, all 256 bytes)",
                  unpack_int4(pack_int4(pairs)) == pairs && pack_int4(unpack_int4(bytes)) == bytes);

    Generator any(0);
    Linear<double> layer(128, 96, any);
    layer.W = W.as<double>(), layer.b = randn(rng, {96});
    const ArrD x = randn(rng, {5, 3, 128});
    double worst = 0;
    for (const Variant& v : {VARIANTS[1], VARIANTS[2], VARIANTS[3], VARIANTS[6]}) {
        QLinear<double> small(layer, v.scheme, v.group);
        worst = std::max(worst, max_abs_diff(small.forward(x), matmul(x, small.dequantize()) + layer.b));
    }
    checks.report("quantized forward == x · dequantized W + b (4 schemes)", worst < 1e-10,
                  f("max |diff| = {:.1e}", worst));

    const std::vector<i8> low(1024, -127), high(1024, 127);
    checks.report("int8 dot product: 32-bit sums don't overflow",
                  dot_product(low.data(), high.data(), 1024) == -127 * 127 * 1024);
    Linear<float> plain(128, 96, any);
    plain.W = W;
    const Array<float> xf = x.as<float>(), exact = plain.forward(xf);
    StreamLinear<float> streamed(plain);
    StreamLinear<i8> integer(plain);
    const double off = max_abs_diff(integer.forward(xf), exact) / max(abs(exact));
    checks.report("streaming kernels == general matmul", max_abs_diff(streamed.forward(xf), exact) < 1e-5 && off < 0.03,
                  f("int8 is off by at most {:.1%} of the largest output", off));

    GPT<double> model = tiny_model();
    const ArrI idx = randint(rng, 0, 12, {3, 16});
    const ArrD full = model.forward(idx);
    BatchCache<double> cache(model, 3);
    batch_prefill(model, idx.slice(0, 1, 1), cache);
    worst = 0;
    for (i64 t = 1; t < 16; ++t)
        worst = std::max(worst, max_abs_diff(batch_decode(model, idx.col(t).vec(), cache),
                                             full.slice(t, t + 1, 1).reshape({3, 12})));
    const Array<float> z = randn<float>(rng, {4, 64});
    transformer::GELU<float> gelu;
    transformer::LayerNorm<float> norm(64);
    const double fused = std::max(max_abs_diff(gelu.forward(z), fused_gelu(z)),
                                  max_abs_diff(norm.forward(z), fused_layer_norm(norm, z)));
    checks.report("in-place decoder == full forward pass; fused loops == separate ones", worst < 1e-10 && fused < 1e-5,
                  f("max |diff| = {:.1e} and {:.1e}", worst, fused));
}

// ---------------------------------------------------------------- 5

void check_speculative() {
    checks.section("5. Speculative decoding");
    const RuleTest r = rule_test(10, 100000);
    checks.report("accept/reject rule: output ~ p (chi-square, 100k draws)", r.exact.ok() && r.exact.tv < 0.01,
                  f("TV {:.4f}, chi² {:.1f} < {:.1f}", r.exact.tv, r.exact.chi2, r.exact.critical));
    checks.report("...and the same test rejects a naive rule", !r.naive.ok(),
                  f("TV {:.3f}, chi² {:.0f}", r.naive.tv, r.naive.chi2));
    GPT<double> target = tiny_model({.vocab_size = 8, .n_layer = 2, .n_head = 2, .d_model = 16, .block_size = 12}, 1);
    GPT<double> small =
        tiny_model({.vocab_size = 8, .n_layer = 1, .n_head = 2, .d_model = 8, .block_size = 12}, 2, 0.2);
    GPTDraft<double> draft(small);
    Generator rng(3), unused(0);
    bool same = true;
    for (const i64 gamma : {1, 3, 5})
        for (int repeat = 0; repeat < 3; ++repeat) {
            const std::vector<i64> ids = random_ids(rng, 8, rng.integers(1, 14));
            same = same && speculative_generate(target, draft, ids, 40, unused, {.gamma = gamma, .temperature = 0}) ==
                               generate_ids(target, ids, 40, unused, {.temperature = 0});
        }
    checks.report("greedy speculative == greedy target (γ = 1, 3, 5; window slides)", same);
    const DistributionTest d = distribution_test(target, draft, {1, 2, 3}, 3000);
    bool ok = true;
    std::vector<std::string> parts;
    for (const Fit& fit : d.tokens)
        ok = ok && fit.ok(), parts.push_back(f("TV {:.3f} chi² {:.1f}<{:.1f}", fit.tv, fit.chi2, fit.critical));
    checks.report("sampled tokens 1-3 match the target's exact marginals (3,000 runs)", ok,
                  f("{}; {}/{} drafts accepted", join(parts, ", "), d.stats.accepted, d.stats.proposed));
}

// ---------------------------------------------------------------- 6

void check_validation() {
    const auto J = [](const std::string& text) { return Json::parse(text); };
    const std::vector<std::pair<Json, std::string>> bad = {
        {J(R"({"prompt": ""})"), "invalid_prompt"},
        {Json::object({{"prompt", repeat("a", 600)}}), "prompt_too_long"},
        {J(R"({"prompt": "a", "max_tokens": 0})"), "invalid_max_tokens"},
        {J(R"({"prompt": "a", "max_tokens": true})"), "invalid_max_tokens"},
        {J(R"({"prompt": "a", "temperature": -1})"), "invalid_temperature"},
        {J(R"({"prompt": "a", "temperature": NaN})"), "invalid_temperature"},
        {J(R"({"prompt": "a", "top_k": 99})"), "invalid_top_k"},
        {J(R"({"prompt": "a", "max_token": 5})"), "unknown_field"},
        {J(R"({"prompt": "a", "stream": "yes"})"), "invalid_stream"},
        {J(R"({"prompt": "a", "stop": ["x", "x", "x", "x", "x"]})"), "invalid_stop"},
        {J(R"({"prompt": "a", "timeout_s": 0})"), "invalid_timeout"},
        {J(R"(["a"])"), "invalid_body"}};
    const Json good = J(
        R"({"prompt": "abc", "max_tokens": 5, "temperature": 0.5, "top_k": 3, "seed": 1, "stop": ".", "stream": false,
            "timeout_s": 2})");
    bool ok = validate_completion(good, 12).stop == std::vector<std::string>{"."};
    for (const auto& [body, want] : bad) {
        try {
            validate_completion(body, 12);
            ok = false;
        } catch (const ApiError& e) {
            ok = ok && e.status == 400 && e.type == want;
        }
    }
    checks.report(f("request validation: 1 valid + {} invalid bodies -> 400 + error type", bad.size()), ok);
}

void check_server() {
    checks.section("6. Server");
    check_validation();
    const Vocab vocab(std::vector<std::string>{"a", "b", "c", "d", "e", "f", "g", "h", "i", "j", " ", "."});
    GPT<float> model = tiny_model<float>();
    ServerOptions o;
    o.port = 0, o.quiet = true, o.read_timeout = 0.3;
    o.engine.max_batch = 4, o.engine.queue_size = 4;
    o.log_file = log_path("check/requests.jsonl");
    InferenceServer server(model, vocab, "gpt-tiny", o);
    server.start();
    const std::string url = server.url() + "/v1/completions";

    HttpResponse r = http_request("POST", url, R"({"prompt": "abc!", "max_tokens": 7, "seed": 3})");
    const Json answer = Json::parse(r.body);
    const std::vector<std::string> errors = check_response_schema(answer);
    const std::string want = vocab.decode(reference_generate(model, {.prompt = {0, 1, 2}, .max_tokens = 7, .seed = 3}));
    checks.report("POST /v1/completions: 200, schema valid, text == unbatched generation",
                  r.status == 200 && errors.empty() && answer["choices"][0]["text"].str() == want &&
                      answer["warnings"].size() == 1,
                  errors.empty() ? f("usage {}, warnings {}", answer["usage"], answer["warnings"]) : repr(errors));

    r = http_request("POST", url, R"({"prompt": "abc", "temperature": 7})");
    checks.report("invalid request over HTTP -> 400 invalid_temperature",
                  r.status == 400 && Json::parse(r.body)["error"]["type"].str() == "invalid_temperature");

    r = http_request("POST", url, R"({"prompt": "ab", "max_tokens": 5, "stream": true, "seed": 4})");
    std::vector<std::string> events;
    for (const std::string& line : split_lines(r.body))
        if (line.starts_with("data: ")) events.push_back(line.substr(6));
    std::string text;
    for (std::size_t i = 0; i + 2 < events.size(); ++i) text += Json::parse(events[i])["choices"][0]["text"].str();
    checks.report("stream: server-sent events, pieces concatenate to the final text",
                  r.headers["content-type"] == "text/event-stream" && events.size() == 7 && events.back() == "[DONE]" &&
                      text == Json::parse(events[5])["choices"][0]["text"].str());

    auto m = parse_prometheus(http_request("GET", server.url() + "/metrics").body);
    checks.report("/metrics counts the requests by status",
                  m[R"(serving_requests_total{status="200"})"] == 2 &&
                      m[R"(serving_requests_total{status="400"})"] == 1 && m["serving_generated_tokens_total"] == 12,
                  "200: 2, 400: 1, 12 tokens");

    std::vector<int> statuses;
    for (const std::string head :
         {"Content-Length: 40\r\n", "Content-Length: 999999\r\n", ""}) {  // stalls after 4 bytes, too large, no length
        Socket s = Socket::connect("127.0.0.1", Url::parse(url).port);
        s.send_all("POST /v1/completions HTTP/1.1\r\n" + head + "\r\n{\"pr");
        const std::string got = s.receive(4096);
        statuses.push_back(got.size() > 12 ? std::stoi(got.substr(9, 3)) : -1);
    }
    checks.report("slow, oversized and length-less bodies -> 408, 413, 411",
                  statuses == std::vector<int>{408, 413, 411});

    server.shutdown(2);
    statuses.clear();
    bool complete = true;
    for (const Json& line : Json::parse_lines(read_file(o.log_file))) {
        statuses.push_back(static_cast<int>(line["status"].integer()));
        complete = complete && line.contains("latency_s") && line.contains("model_version");
    }
    checks.report("one structured JSON log line per request",
                  complete && statuses == std::vector<int>{200, 400, 200, 408, 413, 411}, f("statuses {}", statuses));
    std::filesystem::remove_all(log_path("check"));
}

// ---------------------------------------------------------------- 7-8

/// The k-th smallest value (from 0), found by counting instead of sorting.
double value_at_rank(const std::vector<double>& v, i64 k) {
    for (const double x : v) {
        const auto below = std::count_if(v.begin(), v.end(), [&](double y) { return y < x; }),
                   up_to = std::count_if(v.begin(), v.end(), [&](double y) { return y <= x; });
        if (below <= k && k < up_to) return x;
    }
    return 0;
}

void check_statistics() {
    checks.section("7-8. Metrics, drift statistics and the log analyzer");
    Generator rng(5);
    double worst = 0;
    for (const i64 n : {1, 2, 3, 10, 101, 1000}) {
        std::vector<double> x = rng.exponential(1, static_cast<std::size_t>(n));
        x.insert(x.end(), static_cast<std::size_t>(n / 3), 0.5);  // ties too
        const i64 last = static_cast<i64>(x.size()) - 1;
        for (const double q : {0.0, 1.0, 25.0, 50.0, 90.0, 95.0, 99.0, 99.9, 100.0}) {
            const double position = static_cast<double>(last) * q / 100;
            const i64 below = static_cast<i64>(position);
            const double a = value_at_rank(x, below), b = value_at_rank(x, std::min(below + 1, last));
            worst =
                std::max(worst, std::fabs(percentile(x, q) - (a + (b - a) * (position - static_cast<double>(below)))));
        }
    }
    checks.report("percentile() == ranks found by counting (n = 1..1000, q = 0..100, ties)", worst < 1e-12,
                  f("max |diff| = {:.1e}", worst));

    LatencyHistogram h("h", "test", {0.1, 0.5, 1.0});
    const std::vector<double> xs = rng.exponential(0.5, std::size_t{500});
    for (const double x : xs) h.observe(x);
    auto m = parse_prometheus(h.render());
    bool ok = m["h_bucket{le=\"+Inf\"}"] == 500 && m["h_count"] == 500 && std::fabs(m["h_sum"] - total(xs)) < 1e-3;
    for (const double limit : {0.1, 0.5, 1.0})
        ok = ok && m[f("h_bucket{{le=\"{:g}\"}}", limit)] ==
                       static_cast<double>(std::count_if(xs.begin(), xs.end(), [&](double x) { return x <= limit; }));
    checks.report("Prometheus histogram: cumulative buckets == brute-force counts", ok);

    const std::vector<double> ones(6, 1.0), p = rng.dirichlet(ones), q = rng.dirichlet(ones);
    checks.report("PSI(p, p) = 0 and PSI(p, q) = KL(p||q) + KL(q||p)",
                  std::fabs(psi(p, p)) < 1e-12 && std::fabs(psi(p, q) - (kl(p, q) + kl(q, p))) < 1e-9);

    // Every way to place 4 failures on 5 + 7 requests is equally likely: count those with 3 or more
    // on the first five.
    double ways = 0, bad = 0;
    for (u32 set = 0; set < 1u << 12; ++set)
        if (std::popcount(set) == 4) ++ways, bad += std::popcount(set & 31u) >= 3;
    checks.report("Fisher's exact test == counting every arrangement",
                  std::fabs(fisher_p(3, 5, 1, 7) - bad / ways) < 1e-12, f("p = {:.4f}", bad / ways));

    std::vector<Record> log = synthetic_log();
    std::map<std::string, i64> got;
    std::vector<std::string> parts;
    for (const ModeCount& c : taxonomy(log).modes)
        got[c.mode.name] = c.count, parts.push_back(f("{} {}", c.mode.name, c.count));
    checks.report("failure taxonomy on a synthetic log == the injected failures", got == SYNTHETIC_FAILURES,
                  join(parts, ", "));
}

}  // namespace

int main() {
    check_batching();
    check_quantization();
    check_speculative();
    check_server();
    check_statistics();
    return checks.finish();
}
