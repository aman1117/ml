/// Equivalence check: every distributed trick in this folder must compute EXACTLY what one device
/// computes on the full batch (in double, so "equal" means equal up to the order of summation,
/// ~1e-15). It plays the role of ../transformer/gradient_check.cpp.
///
///     collectives        ring all-reduce == sum; reduce-scatter / all-gather; bytes sent per rank
///                        == 2(W-1)/W · n; the same for collectives.hpp, over real connections
///     data parallel      W workers' averaged gradients == 1 worker on the full batch; after 3 AdamW
///                        steps all replicas are identical and == 1 worker
///     grad accumulation  k micro-batches (loss / k) == one big batch
///     ZeRO-1/2/3 (FSDP)  sharded AdamW updates == plain AdamW (stage 3: freed parameters are NaN, so
///                        a missing all-gather would fail)
///     tensor parallel    Megatron MLP and attention (t = 2, 4): outputs, input gradients and weight
///                        gradients == unsharded
///     pipeline parallel  GPipe and 1F1B micro-batch gradients == full batch; simulated bubble ==
///                        (p-1)/(m+p-1)
///     mixed precision    our fp16/bf16 rounding == the nearest of all fp16 numbers / the bf16 bit
///                        trick; power-of-2 loss scaling gives the gradients back exactly; dynamic
///                        scaling skips overflowing steps
///
/// Try breaking a line (drop the `g /= W` in data_parallel_grads, or the `/ m` of c.dlogits in
/// run_pipeline) and run it again.
///
///     ./run distributed/equivalence_check
#include <exception>
#include <mutex>
#include <thread>

#include "distributed/collectives.hpp"
#include "distributed/parallel_training.hpp"
#include "distributed/precision.hpp"

using namespace distributed;

namespace {

constexpr double TOL = 1e-12;       // double, different orders of summation
constexpr double TOL_ADAM = 1e-10;  // after AdamW steps: see max_diff_split (key bias b_k)
std::vector<bool> results;

void report(const std::string& name, double err, double tol = TOL, const std::string& extra = "") {
    const bool ok = err <= tol;  // false for NaN
    results.push_back(ok);
    print("  {:62s} max |diff| = {:.1e}  {}{}", name, err, ok ? "OK" : "FAIL", extra);
}
void check_flag(const std::string& name, bool ok, const std::string& extra = "") {
    results.push_back(ok);
    print("  {:62s} {}  {}", name, extra, ok ? "OK" : "FAIL");
}
template <class C, class F> double worst(const C& items, F fn) {
    double w = 0;
    for (const auto& x : items) w = worse(w, fn(x));
    return w;
}

void collectives(Generator& rng) {
    print("Collectives (simulated ranks, double)");
    for (const auto& [W, n] : {std::pair<i64, i64>{2, 10}, {3, 11}, {4, 1000}, {7, 99}}) {
        std::vector<ArrD> arrays;
        for (i64 r = 0; r < W; ++r) arrays.push_back(randn(rng, {n}));
        CommLog log(W);
        const std::vector<ArrD> out = ring_all_reduce(arrays, &log);
        const ArrD total = sum(stack(arrays), 0);
        const i64 expect = 2 * (W - 1) * n * 8 / W;
        report(f("ring all-reduce W={} n={} == sum (every rank)", W, n), worst(out, [&](const ArrD& o) { return max_abs_diff(o, total); }), TOL,
               n % W == 0 ? f("  [sent/rank {} B, 2(W-1)/W·n·8 = {}]", log.busiest(), expect) : "");
        const bool same = std::all_of(log.sent.begin(), log.sent.end(), [&](i64 b) { return b == expect; });
        if (n % W == 0) check_flag(f("ring all-reduce W={}: every rank sends 2(W-1)/W·n", W), same);
    }
    constexpr i64 W = 4;
    std::vector<ArrD> arrays;
    for (i64 r = 0; r < W; ++r) arrays.push_back(randn(rng, {12}));
    const ArrD total = sum(stack(arrays), 0);
    const std::vector<ArrD> shards = reduce_scatter(arrays), parts = split_evenly(total, W);
    double err = 0;
    for (i64 r = 0; r < W; ++r) err = worse(err, max_abs_diff(shards[r], parts[r]));
    report("reduce-scatter: rank r gets chunk r of the sum", err);
    report("all-gather(reduce-scatter(x)) == all-reduce(x)", worst(all_gather(shards), [&](const ArrD& a) { return max_abs_diff(a, total); }));
}

/// collectives.hpp with real connections. The ranks are threads here; to TCP that makes no difference.
void real_collectives() {
    print("\nCollectives over TCP (collectives.hpp, 4 ranks)");
    constexpr int W = 4;
    constexpr i64 n = 100'000;
    const auto with_ranks = [](bool verify, const std::function<void(ProcessGroup&)>& body) {
        const int port = free_port();
        std::mutex m;
        std::string error;  // of the first rank that failed
        std::vector<std::thread> ranks;
        for (int r = 0; r < W; ++r) ranks.emplace_back([&, r] {
            try {
                ProcessGroup g(r, W, port, 20, verify);
                body(g);
            } catch (const std::exception& e) {
                const std::lock_guard lock(m);
                if (error.empty()) error = e.what();
            }
        });
        for (std::thread& t : ranks) t.join();
        return error;
    };
    std::vector<ArrD> arrays;
    for (int r = 0; r < W; ++r) {
        Generator rng(static_cast<u64>(r));
        arrays.push_back(randn(rng, {n}));
    }
    const ArrD total = sum(stack(arrays), 0);
    std::vector<ArrD> reduced(W), gathered(W), copied(W);
    std::vector<i64> sent(W);
    const std::string error = with_ranks(false, [&](ProcessGroup& g) {
        ArrD x = arrays[g.rank];
        g.all_reduce(x);
        sent[g.rank] = g.bytes_sent;
        reduced[g.rank] = x;
        gathered[g.rank] = g.all_gather(g.reduce_scatter(arrays[g.rank]));
        copied[g.rank] = arrays[g.rank];
        g.broadcast(copied[g.rank], 2);
    });
    if (!error.empty()) return check_flag("4 ranks can talk to each other: " + error, false);
    report("ring all-reduce == sum (every rank)", worst(reduced, [&](const ArrD& a) { return max_abs_diff(a, total); }));
    check_flag("every rank sends 2(W-1)/W·n", std::all_of(sent.begin(), sent.end(), [](i64 b) { return b == 2 * (W - 1) * n * 8 / W; }));
    report("all-gather(reduce-scatter(x)) == all-reduce(x)", worst(gathered, [&](const ArrD& a) { return max_abs_diff(a, reduced[0]); }), 0);
    report("broadcast: every rank has rank 2's numbers", worst(copied, [&](const ArrD& a) { return max_abs_diff(a, arrays[2]); }), 0);
    const std::string mismatch = with_ranks(true, [&](ProcessGroup& g) {
        ArrD x = arrays[g.rank];
        if (g.rank != 1) g.all_reduce(x);  // the classic bug: one rank takes another path
        g.barrier();
    });
    check_flag("verify: a rank that skips a collective is found", contains(mismatch, "do not agree"));
}

void data_parallel(const Model& model, const std::vector<i64>& data, Generator& rng) {
    print("\nData parallelism and gradient accumulation");
    const auto [x, y] = transformer::get_batch(data, 8, 8, rng);
    Model whole = model;
    const ArrD reference = batch_grads(whole, x, y);
    for (const i64 W : {2, 4, 8}) {
        std::vector<Model> replicas(static_cast<std::size_t>(W), model);
        const std::vector<ArrD> grads = data_parallel_grads(replicas, x, y);
        report(f("DP W={}: all-reduced grads / W == full-batch grads", W), worst(grads, [&](const ArrD& g) { return max_abs_diff(g, reference); }));
    }
    DataParallelRun run = data_parallel_train(model, data, 4);
    double spread = 0;
    for (Model& m : run.replicas) spread = worse(spread, max_diff(run.replicas[0], m));
    report("DP W=4, 3 AdamW steps: replicas identical", spread, 0);
    report("DP W=4, 3 AdamW steps: params == 1 worker, full batch", max_diff(run.replicas[0], run.single), TOL_ADAM);
    for (const i64 k : {2, 4, 8})
        report(f("grad accumulation k={} (loss / k) == one batch of 8", k), max_abs_diff(accumulated_grads(model, x, y, k), reference));
}

void zero(const Model& model, const std::vector<i64>& data) {
    print("\nZeRO / FSDP (W = 4, 3 steps) vs plain AdamW on the full batch");
    std::vector<transformer::Batch> batches;
    for (u64 i = 0; i < 3; ++i) {
        Generator rng(10 + i);
        batches.push_back(transformer::get_batch(data, 8, 8, rng));
    }
    Model single = model;
    transformer::AdamW<double> opt(single.params());
    for (const auto& [x, y] : batches) batch_grads(single, x, y), opt.step(1e-2);
    for (const int stage : {1, 2, 3}) {
        ZeroSimulator z(model, 4, stage);
        for (const auto& [x, y] : batches) z.step(x, y, 1e-2);
        Model full = z.full_model();
        report(f("ZeRO-{}: updated params == AdamW", stage), max_diff(full, single), TOL_ADAM);
        if (stage < 3) {
            double err = 0;
            for (Model& r : z.replicas) err = worse(err, max_diff(r, full));
            report(f("ZeRO-{}: every rank's full params == the shards (all-gather)", stage), err);
        } else {
            bool freed = true;
            for (Model& r : z.replicas)
                for (const double v : flat_values(r.params())) freed &= std::isnan(v);
            check_flag("ZeRO-3: between steps no rank holds full params", freed, "(all freed)");
            check_flag("ZeRO-3: a freed parameter (NaN) never compares as equal", std::isnan(max_diff(z.replicas[0], full)));
        }
        const double kept = z.bytes_per_rank().total(), formula = zero_bytes_per_gpu(static_cast<double>(single.n_params()), 4, stage).total();
        check_flag(f("ZeRO-{}: bytes/rank == ZeRO paper formula", stage), kept == formula, f("({:.0f} B)", kept));
    }
}

void tensor_parallel(Generator& rng) {
    print("\nMegatron tensor parallelism (one MLP, one attention layer)");
    constexpr i64 C = 16, nh = 4, B = 2, T = 8;
    transformer::MLP<double> mlp(C, rng);
    transformer::CausalSelfAttention<double> attn(C, nh, rng);
    for (transformer::Linear<double>* layer : {&*mlp.c_fc, &*mlp.c_proj, &*attn.c_attn, &*attn.c_proj})
        for (const auto& p : layer->params()) *p.value = 0.3 * randn(rng, p.value->shape());
    const ArrD x = randn(rng, {B, T, C}), dy = randn(rng, {B, T, C});
    const auto compare = [](const std::string& name, i64 t, const TensorParallelResult& r, const ArrD& y, const ArrD& dx, double grads) {
        report(f("TP {} t={}: output y", name, t), max_abs_diff(r.y, y));
        report(f("TP {} t={}: input gradient dx", name, t), max_abs_diff(r.dx, dx));
        report(f("TP {} t={}: all weight gradients", name, t), grads);
    };
    const ArrD y1 = mlp.forward(x), dx1 = mlp.backward(dy), y2 = attn.forward(x), dx2 = attn.backward(dy);
    for (const i64 t : {2, 4}) {
        const TensorParallelResult r = tp_mlp(mlp, x, dy, t);
        compare("MLP", t, r, y1, dx1, r.grad_diff(*mlp.c_fc, *mlp.c_proj));
    }
    for (const i64 t : {2, 4}) {
        const TensorParallelResult r = tp_attention(attn, x, dy, t);
        compare("attention", t, r, y2, dx2, r.grad_diff(*attn.c_attn, *attn.c_proj));
    }
}

void pipeline(i64 V, const std::vector<i64>& data, Generator& rng) {
    print("\nPipeline parallelism (4-block GPT, p = 4 stages)");
    const std::vector<std::pair<std::string, Schedule (*)(i64, i64)>> schedules = {{"GPipe", schedule_gpipe}, {"1F1B", schedule_1f1b}};
    const Model model = small_gpt(V, 4);
    const auto [x, y] = transformer::get_batch(data, 8, 8, rng);
    Model whole = model;
    const double loss = whole.loss(x, y);
    const ArrD grads = batch_grads(whole, x, y);
    for (const auto& [name, schedule] : schedules)
        for (const auto& [p, m] : {std::pair<i64, i64>{4, 4}, {2, 8}}) {
            const PipelineResult r = run_pipeline(model, x, y, p, m, schedule);
            report(f("{} p={} m={}: grads == full batch (loss {:.4f})", name, p, m, r.loss), worse(max_abs_diff(r.grads, grads), std::fabs(r.loss - loss)));
        }
    for (const auto& [p, m] : {std::pair<i64, i64>{4, 4}, {4, 8}, {8, 16}}) {
        const double formula = static_cast<double>(p - 1) / static_cast<double>(m + p - 1);
        for (const auto& [name, schedule] : schedules)
            report(f("{} p={} m={}: bubble == (p-1)/(m+p-1)", name, p, m), std::fabs(simulate_schedule(schedule(p, m)).bubble - formula));
        std::vector<i64> limit;
        for (i64 s = 0; s < p; ++s) limit.push_back(std::min(p - s, m));
        const std::vector<i64> stash = simulate_schedule(schedule_1f1b(p, m)).stash;
        check_flag(f("1F1B p={} m={}: stage s stashes at most p-s micro-batches", p, m), stash == limit, repr(stash));
    }
}

/// A second way to round to fp16, with no trick in it: write down all of its numbers and look for the
/// nearest one. Between two equally near ones, take the one whose last bit is 0.
class AllFp16Numbers {
  public:
    AllFp16Numbers() {
        // The positive codes in increasing order: 5 exponent bits, then 10 mantissa bits. The last one,
        // 0x7C00, means inf; as a number it would be 65536, and what is nearest to it overflows.
        for (int code = 0; code <= 0x7C00; ++code) {
            const int e = code >> 10, m = code & 1023;
            numbers_.push_back(e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25));
        }
    }
    int nearest_code(double a) const {
        const int hi = static_cast<int>(std::lower_bound(numbers_.begin(), numbers_.end() - 1, a) - numbers_.begin());
        if (hi == 0 || numbers_[hi] <= a) return hi;
        const double up = numbers_[hi] - a, down = a - numbers_[hi - 1];
        return up < down || (up == down && hi % 2 == 0) ? hi : hi - 1;
    }
    double round(double x) const {
        const int code = nearest_code(std::fabs(x));
        return std::copysign(code == 0x7C00 ? std::numeric_limits<double>::infinity() : numbers_[code], x);
    }

  private:
    std::vector<double> numbers_;
};

void mixed_precision(i64 V, const std::vector<i64>& data, Generator& rng) {
    print("\nNumber formats and loss scaling");
    constexpr i64 n = 200'000;
    const ArrD z = randn(rng, {n});  // sizes from e^-22 to e^13: subnormal in fp16, normal, and too big
    ArrF x({n});
    for (i64 i = 0; i < n; ++i) x[i] = static_cast<float>(z[i] * std::exp(rng.uniform(-22, 13)));
    const std::vector<float> special = {65504.0f, 65519.99f, 65520.0f, 0x1p-25f, 3 * 0x1p-26f, -0.0f};
    std::copy(special.begin(), special.end(), x.begin());
    const AllFp16Numbers fp16;
    bool generic = true, trick16 = true, trick_bf16 = true, bits = true;
    for (i64 i = 0; i < n; ++i) {
        const double right = fp16.round(x[i]);
        generic &= round_to_format(x[i], format("fp16")) == right;
        trick16 &= to_fp16(x[i]) == right;
        trick_bf16 &= to_bf16(x[i]) == round_to_format(x[i], format("bf16"));
        if (i < 2000) bits &= encode_bits(x[i], format("fp16")).all() == f("{:d}{:015b}", std::signbit(x[i]) ? 1 : 0, fp16.nearest_code(std::fabs(x[i])));
    }
    check_flag("round_to_format(fp16) == nearest of all fp16 numbers", generic);
    check_flag("to_fp16 (bit trick) == nearest of all fp16 numbers", trick16);
    check_flag("to_bf16 (bit trick) == round_to_format(bf16)", trick_bf16);
    check_flag("encode_bits(fp16) == the code of that number", bits);
    Generator noise(0);
    double total = 0;
    for (int i = 0; i < 1'000'000; ++i) total += to_bf16_stochastic(1.0f + 0x1p-10f, noise);
    report("stochastic rounding is unbiased: E[SR(1 + 2^-10)]", std::fabs(total / 1e6 - (1 + 0x1p-10)), 1.5e-5);  // std of this mean: 2.6e-6

    Model model = small_gpt(V);
    const auto batch = transformer::get_batch(data, 8, 8, rng);
    const ArrD plain = batch_grads(model, batch.x, batch.y);
    for (const int k : {10, 20}) {
        const double S = std::ldexp(1.0, k);
        model.loss(batch.x, batch.y);
        model.dlogits *= S;
        model.backward();
        report(f("double: loss x 2^{} then grads / S == unscaled grads", k), max_abs_diff(flat_grads(model.params()) / S, plain), 0);
    }

    // fp16 emulation at a 0.5M-token batch: without scaling, small gradients vanish; with S they come back.
    const transformer::GPT<float> start({V, 2, 4, 16, 8}, 0);
    const auto grads = [&](const char* compute, double S, double accum) {
        RoundedGPT m(start, cast_to(compute));
        m.loss(batch.x, batch.y);
        m.gpt.dlogits *= static_cast<float>(S / accum);
        m.backward();
        std::vector<ArrD> out;
        for (const auto& p : m.gpt.params()) out.push_back(p.grad->as<double>() * (accum / S));
        return out;
    };
    const std::vector<ArrD> exact = grads("fp32", 1, 1);
    const auto rel_error = [&](const std::vector<ArrD>& g) {  // the worst ‖g16 - g32‖ / ‖g32‖ of all parameter arrays
        double w = 0;
        for (std::size_t k = 0; k < g.size(); ++k)
            if (norm(exact[k]) > 0) w = worse(w, norm(g[k] - exact[k]) / norm(exact[k]));
        return w;
    };
    const double unscaled = rel_error(grads("fp16", 1, 1024)), scaled = rel_error(grads("fp16", 0x1p16, 1024));
    report("fp16 + loss scale 2^16: grads == fp32 grads (worst rel.)", scaled, 5e-3, f("  [no scaling: {:.2f}]", unscaled));
    check_flag("fp16, no scaling, 0.5M-token batch: a tensor's grads are lost", unscaled > 0.3, f("(worst rel. error {:.2f})", unscaled));
    DynamicLossScaler scaler{0x1p16, 2};
    scaler.update(true);
    const bool halved = scaler.scale == 0x1p15 && scaler.skipped == 1;
    scaler.update(false), scaler.update(false);
    check_flag("dynamic scaler: overflow -> skip + halve; 2 clean steps -> double", halved && scaler.scale == 0x1p16);
}

}  // namespace

int main() {
    const double t0 = now();
    const transformer::Corpus corpus = transformer::load_text();
    const i64 V = corpus.vocab.size();
    Generator rng(0);
    const Model model = small_gpt(V);
    collectives(rng);
    real_collectives();
    data_parallel(model, corpus.data, rng);
    zero(model, corpus.data);
    tensor_parallel(rng);
    pipeline(V, corpus.data, rng);
    mixed_precision(V, corpus.data, rng);
    const auto passed = std::count(results.begin(), results.end(), true);
    const bool ok = passed == std::ssize(results);
    print("\n{}/{} checks passed in {:.1f} s", passed, results.size(), now() - t0);
    print("Equivalence check {}", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
