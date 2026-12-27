/// Static batching, a paged KV cache and continuous batching (batching.hpp), checked against
/// one-at-a-time generation and then measured on a replayed trace of requests.
///
/// Sections 4 and 5 show why batching pays: a decode step has a fixed cost that all requests of the
/// batch share, and on a model that does not fit in the CPU's caches that cost is reading the
/// weights from memory. A decode step is memory-bound, a prefill compute-bound (the "roofline").
///
///     ./run serving/batching                                             (~25 s)
///     ./run serving/batching --requests 400 --rate 2000 --max-batch 16
///     ./run serving/batching --no-roofline
#include "serving/batching.hpp"

#include "common/args.hpp"
#include "serving/kernels.hpp"

using namespace serving;

namespace {

void check_static(GPT<double>& model, const Vocab& vocab) {
    print("\n== 1. Static batching = one-at-a-time generation (double, greedy) ==");
    const std::vector<std::string> prompts = {"The keeper", "She", "One winter night a great storm",
                                              "Good morning,\" said"};
    std::vector<Request> requests;
    for (const std::string& p : prompts)
        requests.push_back({.prompt = vocab.encode(p), .max_tokens = 50, .temperature = 0});
    const std::vector<Request> untouched = requests;
    static_generate(model, pointers(requests));
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        const bool same = requests[i].out == reference_generate(model, untouched[i]);
        print("  {:36s} -> {}...  same as unbatched: {}", repr(prompts[i]),
              repr(vocab.decode(requests[i].out).substr(0, 34)), same);
    }
}

void check_continuous(GPT<double>& model, const Vocab& vocab, i64 block_size) {
    print("\n== 2. Continuous batching with a paged KV cache (double, seeded sampling) ==");
    const std::vector<std::string> prompts = {"The keeper", "She", "One winter night a great storm",
                                              "Good morning,\" said"};
    const std::vector<i64> lengths = {5, 60, 20, 45, 30, 8, 70, 12};
    std::vector<Request> requests;
    for (std::size_t i = 0; i < lengths.size(); ++i)
        requests.push_back({.prompt = vocab.encode(prompts[i % 4]), .max_tokens = lengths[i], .seed = i});
    const std::vector<Request> untouched = requests;

    auto kv = PagedKVCache<double>::for_model(model, 10, block_size);
    ContinuousBatcher<double> engine(model, kv, 4);
    for (std::size_t i = 0; i < 4; ++i) engine.add(requests[i]);
    i64 steps = 0, preemptions = 0;
    std::vector<i64> joined_at;
    for (; engine.has_work(); ++steps) {
        if (steps > 0 && steps % 3 == 0 && steps <= 12) {
            engine.add(requests[static_cast<std::size_t>(4 + steps / 3 - 1)]);
            joined_at.push_back(steps);
        }
        engine.step();
    }
    bool same = true;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        same = same && requests[i].out == reference_generate(model, untouched[i]);
        preemptions += requests[i].n_preempted;
    }
    print(
        "  8 requests (4 joining mid-flight at steps {}), pool of 10 blocks x {} tokens, {} engine steps, {} "
        "preemptions",
        joined_at, block_size, steps, preemptions);
    print("  every output identical to unbatched generation with the same seed: {}", same);
}

void print_summary(const std::string& name, const Summary& s) {
    print(
        "  {:11s} {:7.0f} tok/s | TTFT p50 {:6.2f} p95 {:6.2f} p99 {:6.2f} ms | TPOT p50 {:6.3f} ms | latency p50 "
        "{:6.2f} p95 {:6.2f} p99 {:6.2f} ms",
        name, s.throughput, s.ttft.p50 * 1e3, s.ttft.p95 * 1e3, s.ttft.p99 * 1e3, s.tpot.p50 * 1e3, s.latency.p50 * 1e3,
        s.latency.p95 * 1e3, s.latency.p99 * 1e3);
}

void compare_policies(GPT<float>& model, const std::vector<i64>& data, i64 n, double rate, const ReplayOptions& o) {
    print("\n== 3. Replaying a trace: {} requests, Poisson {:.0f} req/s, max batch {} ==", n, rate, o.max_batch);
    const std::vector<Request> trace = make_trace(data, n, rate);
    i64 shortest = trace[0].max_tokens, longest = 0, total = 0;
    for (const Request& r : trace)
        shortest = std::min(shortest, r.max_tokens), longest = std::max(longest, r.max_tokens), total += r.max_tokens;
    print("  prompts 4-32 chars, outputs {}-{} tokens (mean {:.0f}, total {:,})", shortest, longest,
          static_cast<double>(total) / static_cast<double>(n), total);
    const Replay rs = replay(model, trace, "static", o), rc = replay(model, trace, "continuous", o);
    const Summary st = summarize(rs), co = summarize(rc);
    print_summary("static", st);
    print_summary("continuous", co);
    for (const auto& [name, s] : {std::pair{"static", st}, std::pair{"continuous", co}})
        print(
            "  {:11s} KV cache: {:6.1f} tokens in use on average, {:6.1f} reserved ({:.0%} utilized), peak {} tokens = "
            "{:.0f} KB",
            name, s.kv_used, s.kv_reserved, s.kv_used / s.kv_reserved, s.kv_peak,
            static_cast<double>(s.kv_peak * rc.bytes_per_token) / 1024);
    print("  continuous vs static: {:.2f}x throughput, {:.1f}x lower p99 latency, {:.1f}x lower median TTFT",
          co.throughput / st.throughput, st.latency.p99 / co.latency.p99, st.ttft.p50 / co.ttft.p50);
}

void sweep_batch_size(GPT<float>& model, const std::vector<i64>& data, i64 n, double rate, i64 block_size) {
    print("\n== 3b. Saturated: the same {} requests at {:.0f} req/s (capacity), max batch swept ==", n, rate);
    const std::vector<Request> trace = make_trace(data, n, rate);
    print("  {:>5s} {:>11s} {:>9s} {:>10s} {:>9s} {:>11s}", "batch", "policy", "tokens/s", "TPOT p50", "TTFT p50",
          "latency p50");
    for (const i64 max_batch : {1, 4, 16, 64})
        for (const std::string policy : {"static", "continuous"}) {
            const Summary s =
                summarize(replay(model, trace, policy, {.max_batch = max_batch, .block_size = block_size}));
            print("  {:5d} {:>11s} {:9.0f} {:7.3f} ms {:6.1f} ms {:8.1f} ms", max_batch, policy, s.throughput,
                  s.tpot.p50 * 1e3, s.ttft.p50 * 1e3, s.latency.p50 * 1e3);
        }
    print(
        "  Continuous: a bigger batch gives more tokens/s, but each step is longer (TPOT up): the\n"
        "  throughput-latency trade-off. Static: the slots of finished requests waste that gain.");
}

void prefill_against_decode(GPT<float>& model, const std::vector<i64>& data) {
    print("\n== 4. Prefill vs decode on the real model (float) ==");
    const PrefillDecode m = measure_prefill_decode(model, data);
    print("  prefill: {} tokens in one pass = {:.3f} ms -> {:,.0f} tokens/s", m.T, m.prefill_s * 1e3,
          static_cast<double>(m.T) / m.prefill_s);
    for (const DecodeSpeed& d : m.decode)
        print("  decode batch {:3d}: {:.3f} ms/step -> {:8,.0f} tokens/s", d.batch, d.step_s * 1e3, d.tokens_per_s());
}

void roofline() {
    const Roofline r = measure_roofline();
    print("\n== 5. Roofline of this CPU: y = x W, W = {} x {} float ({} MB) ==", r.d, r.d, r.d * r.d * 4 / (1 << 20));
    print("  memory bandwidth (reading): {:.0f} GB/s; best matmul: {:.0f} GFLOP/s; ridge point ≈ {:.0f} FLOPs/byte",
          r.bandwidth / 1e9, r.peak / 1e9, r.peak / r.bandwidth);
    print("  {:26s} {:>30s} {:>32s}", "", "one pass over W (kernels.hpp)", "general matmul (common/nd.cpp)");
    const auto cell = [](const RooflinePoint& p, double speed) {
        return speed > 0 ? f("{:6.0f} GFLOP/s {:7.2f} ms", speed / 1e9, p.flops / speed * 1e3) : "-";
    };
    for (const RooflinePoint& p : r.points)
        print("  b = {:5d} rows: {:6.1f} FLOP/B {:>30s} {:>32s}", p.rows, p.intensity, cell(p, p.streaming),
              cell(p, p.general));
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Static and continuous batching over a paged KV cache.");
    const i64 n = args.integer("--requests", 300);
    const double rate = args.real("--rate", 1000, "mean arrivals per second");
    ReplayOptions o;
    o.max_batch = args.integer("--max-batch", 16);
    o.block_size = args.integer("--block-size", 8, "KV block size in tokens");
    const bool no_roofline = args.flag("--no-roofline", "skip section 5");
    args.done();

    auto [model, vocab, version] = get_model();
    GPT<double> precise = get_model<double>(false).model;
    const std::vector<i64> data = train_ids(vocab);
    check_static(precise, vocab);
    check_continuous(precise, vocab, o.block_size);
    compare_policies(model, data, n, rate, o);
    sweep_batch_size(model, data, n, 10 * rate, o.block_size);
    prefill_against_decode(model, data);
    if (!no_roofline) roofline();
    print(
        "\n  For a 7B model in fp16 on an A100 (2 TB/s, 312 TFLOP/s): every decode step\n"
        "  reads 14 GB of weights = 7 ms, so batch 1 tops out at ~140 tokens/s while using\n"
        "  ~0.6% of the FLOPs; the ridge is at ~156 FLOPs/byte, i.e. batch ~156.");
}
