/// Every way to split a training step over several workers, on a small GPT, with the traffic counted
/// and the result compared with one worker (parallel_training.hpp).
///
///     ./run distributed/parallel_training
#include "distributed/parallel_training.hpp"

using namespace distributed;

namespace {

void show_all_reduce(Generator& rng) {
    print("1. Ring all-reduce: reduce-scatter (W-1 steps) + all-gather (W-1 steps)\n");
    constexpr i64 n = 1'000'000;  // one million fp32 gradients = 4 MB per worker
    print("   n = {:,} fp32 numbers ({:.0f} MB) per worker\n", n, n * 4 / 1e6);
    print("   {:>4s} {:>6s} {:>21s} {:>15s} {:>21s} {:>10s}", "W", "steps", "ring: MB sent/worker", "= 2(W-1)/W·n·4", "naive: MB via rank 0", "max |err|");
    for (const i64 W : {2, 4, 8, 16}) {
        std::vector<ArrF> arrays;
        for (i64 r = 0; r < W; ++r) arrays.push_back(randn<float>(rng, {n}));
        CommLog ring(W), naive(W);
        const std::vector<ArrF> result = ring_all_reduce(arrays, &ring);
        naive_all_reduce(arrays, &naive);
        const ArrF total = sum(stack(arrays), 0);
        double err = 0;
        for (const ArrF& a : result) err = worse(err, max_abs_diff(a, total));
        const double formula = 2 * static_cast<double>(W - 1) / static_cast<double>(W) * n * 4;
        print("   {:4d} {:6d} {:21.2f} {:15.2f} {:21.1f} {:10.1e}", W, 2 * (W - 1), static_cast<double>(ring.busiest()) / 1e6, formula / 1e6,
              static_cast<double>(naive.sent[0]) / 1e6, err);
    }
    print("\n   Per-worker traffic approaches 2n however many workers there are; the naive");
    print("   version funnels (W-1)·n through rank 0. (float sums in a different order");
    print("   differ in the last bits; in double below the results are exact to 1e-15.)\n");
}

void show_data_parallel(const Model& model, const std::vector<i64>& data) {
    print("2. Data parallelism: 4 replicas vs 1 worker on the full batch (3 AdamW steps)\n");
    DataParallelRun run = data_parallel_train(model, data, 4);
    double spread = 0;
    for (Model& m : run.replicas) spread = worse(spread, max_diff(run.replicas[0], m));
    const SplitDiff d = max_diff_split(run.replicas[0], run.single);
    print("   max |param difference| between replicas      : {:.1e}", spread);
    print("   max |param difference| replica 0 vs 1 worker : {:.1e}, and {:.1e} in the key biases b_k", d.rest, d.key_biases);
    print("   (b_k's true gradient is 0, so its computed gradient is round-off, which Adam");
    print("   divides by its own RMS: a different summation order shows up there.)\n");
}

void show_accumulation(const Model& model, const std::vector<i64>& data, Generator& rng) {
    print("3. Gradient accumulation: 4 micro-batches of 2 == one batch of 8\n");
    const auto [x, y] = transformer::get_batch(data, 8, 8, rng);
    Model whole = model;
    const double diff = max_abs_diff(batch_grads(whole, x, y), accumulated_grads(model, x, y, 4));
    print("   max |grad difference| = {:.1e}   (each micro-loss divided by 4, the number of micro-batches)\n", diff);
}

void show_zero(const Model& model, const std::vector<i64>& data) {
    print("4. ZeRO / FSDP on W = 4 ranks (3 steps), vs plain AdamW on the full batch\n");
    print("   {:8s} {:>17s} {:>8s} {:>8s} {:>8s} {:>8s} {:>13s} {:>23s}",
          "", "max |Δ| vs AdamW", "(b_k)", "params", "grads", "optim", "total B/rank", "numbers sent/rank/step");
    std::vector<transformer::Batch> batches;
    for (u64 i = 0; i < 3; ++i) {
        Generator rng(10 + i);
        batches.push_back(transformer::get_batch(data, 8, 8, rng));
    }
    Model single = model;
    transformer::AdamW<double> opt(single.params());
    for (const auto& [x, y] : batches) batch_grads(single, x, y), opt.step(1e-2);
    const i64 P = single.n_params();
    print("   {:8s} {:>17s} {:>8s} {:8d} {:8d} {:8d} {:13d} {:23d}", "DP", "", "", 2 * P, 2 * P, 12 * P, 16 * P, 2 * 3 * P / 4);
    double dp_ratio = 0;
    i64 peak = 0;
    for (const int stage : {1, 2, 3}) {
        ZeroSimulator zero(model, 4, stage);
        for (const auto& [x, y] : batches) zero.step(x, y, 1e-2);
        Model result = zero.full_model();
        const SplitDiff d = max_diff_split(result, single);
        const ZeroBytes b = zero.bytes_per_rank();
        const i64 sent = zero.log.busiest() / 8 / 3;  // numbers of 8 bytes, 3 steps
        print("   ZeRO-{:<3d} {:17.1e} {:8.0e} {:8.0f} {:8.0f} {:8.0f} {:13.0f} {:23d}", stage, d.rest, d.key_biases,
              b.weights, b.grads, b.optimizer, b.total(), sent);
        dp_ratio = static_cast<double>(sent) / static_cast<double>(2 * 3 * P / 4), peak = zero.peak_gathered;
    }
    print("\n   {:,} params; bytes as a bf16 mixed-precision run would store them (2 + 2 + 12 per param).", P);
    print("   DP all-reduces 2(W-1)/W·P numbers; ZeRO-1/2 send the same (reduce-scatter grads + all-gather");
    print("   params). ZeRO-3 sends {:.1f}x: each block's parameters are gathered twice (forward and", dp_ratio);
    print("   backward) + the reduce-scatter; that would be 1.5x, but the root unit is gathered once. Peak");
    print("   gathered parameters on a rank: {:,} of {:,} (the root unit + one block), not the whole model.\n", peak, P);
}

void show_tensor_parallel(Generator& rng) {
    print("5. Megatron tensor parallelism (t = 2 and 4), one MLP and one attention layer\n");
    constexpr i64 C = 16, nh = 4, B = 2, T = 8;
    transformer::MLP<double> mlp(C, rng);
    transformer::CausalSelfAttention<double> attn(C, nh, rng);
    for (transformer::Linear<double>* layer : {&*mlp.c_fc, &*mlp.c_proj, &*attn.c_attn, &*attn.c_proj})
        for (const auto& p : layer->params()) *p.value = 0.3 * randn(rng, p.value->shape());
    const ArrD x = randn(rng, {B, T, C}), dy = randn(rng, {B, T, C});
    const auto compare = [&](const std::string& name, const ArrD& y, const ArrD& dx, i64 t, const TensorParallelResult& r, double grads, const CommLog& log) {
        print("   {:9s} t={}: |Δy| {:.0e}  |Δdx| {:.0e}  |Δgrads| {:.0e}  | 2 all-reduces of (B,T,C) = {:,} B sent per rank",
              name, t, max_abs_diff(r.y, y), max_abs_diff(r.dx, dx), grads, log.busiest());
    };
    const ArrD y1 = mlp.forward(x), dx1 = mlp.backward(dy), y2 = attn.forward(x), dx2 = attn.backward(dy);
    for (const i64 t : {2, 4}) {
        CommLog log(t);
        const TensorParallelResult r = tp_mlp(mlp, x, dy, t, &log);
        compare("MLP", y1, dx1, t, r, r.grad_diff(*mlp.c_fc, *mlp.c_proj), log);
    }
    for (const i64 t : {2, 4}) {
        CommLog log(t);
        const TensorParallelResult r = tp_attention(attn, x, dy, t, &log);
        compare("attention", y2, dx2, t, r, r.grad_diff(*attn.c_attn, *attn.c_proj), log);
    }
    print("\n   Each rank stores 1/t of the layer's weights and does 1/t of its FLOPs. The price:");
    print("   an all-reduce of the activations in forward and backward, in EVERY layer, on");
    print("   the critical path. That is why TP stays inside a node (NVLink), typically t <= 8.\n");
}

double bubble_formula(i64 p, i64 m) { return static_cast<double>(p - 1) / static_cast<double>(m + p - 1); }

void show_pipeline(i64 V, const std::vector<i64>& data, Generator& rng) {
    print("6. Pipeline parallelism: p = 4 stages, m micro-batches, backward = 2x forward\n");
    const std::vector<std::pair<std::string, Schedule (*)(i64, i64)>> schedules = {{"GPipe", schedule_gpipe}, {"1F1B", schedule_1f1b}};
    for (const i64 m : {4, 8})
        for (const auto& [name, schedule] : schedules) {
            const Timeline t = simulate_schedule(schedule(4, m));
            print("   {} m={}: makespan {:.0f} time units, bubble {:.1%} (formula (p-1)/(m+p-1) = {:.1%}), stashed micro-batches per stage {}",
                  name, m, t.makespan, t.bubble, bubble_formula(4, m), t.stash);
            if (m == 4) print("{}\n", join(gantt_text(t, 4), "\n"));
        }
    const Model deep = small_gpt(V, 4);
    const auto [x, y] = transformer::get_batch(data, 8, 8, rng);
    Model whole = deep;
    const double loss = whole.loss(x, y);
    const ArrD grads = batch_grads(whole, x, y);
    for (const auto& [name, schedule] : schedules) {
        const PipelineResult r = run_pipeline(deep, x, y, 4, 4, schedule);
        print("   executed {} on a 4-block GPT: loss {:.6f} vs {:.6f}, max |grad difference| {:.1e}", name, r.loss, loss, max_abs_diff(r.grads, grads));
    }
    print("\n   {:>3s} {:>4s} {:>7s}", "p", "m", "bubble");
    for (const auto& [p, m] : {std::pair{4, 4}, {4, 16}, {8, 8}, {8, 32}, {16, 64}}) print("   {:3d} {:4d} {:7.1%}", p, m, bubble_formula(p, m));
    print("\n   More micro-batches shrink the bubble, but GPipe must stash all m of them; 1F1B caps it at p.");
}

}  // namespace

int main() {
    const transformer::Corpus corpus = transformer::load_text();
    const i64 V = corpus.vocab.size();
    Generator rng(0);
    show_all_reduce(rng);
    const Model model = small_gpt(V);
    show_data_parallel(model, corpus.data);
    show_accumulation(model, corpus.data, rng);
    show_zero(model, corpus.data);
    show_tensor_parallel(rng);
    show_pipeline(V, corpus.data, rng);
}
