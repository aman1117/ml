/// Tools that make training cheaper on ONE device, on the mini-GPT of ../transformer/transformer_autograd.hpp,
/// measured on this CPU:
///
///   1. Activation checkpointing: peak memory of a training step, and the extra time for running the
///      forward pass again. No block / every 3rd / every 2nd / every block. Plus what the graph really
///      stores per layer, against Korthikanti et al.'s formula.
///   2. Gradient accumulation: 4 micro-batches of 2 == one batch of 8 (gradients), with a quarter of the
///      activations.
///   3. bf16 "autocast", emulated with precision.hpp: this shows its ACCURACY, not its speed.
///   4. Fusion, the main trick of compilers such as torch.compile: the same block written as separate
///      array operations and as one loop.
///   5. A profile: which operations the time goes to.
///   6. MFU on this CPU: the model's FLOPs per second / the best matmul we can measure.
///
/// This program counts every byte on the heap: it replaces the global operator new and delete.
///
///     ./run distributed/train_efficient
///     ./run distributed/train_efficient --threads 4 --rounds 30     (more rounds: better times on a busy computer)
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <new>
#include <thread>
#include <unordered_set>

#include "common/args.hpp"
#include "common/json.hpp"
#include "common/stats.hpp"
#include "distributed/precision.hpp"
#include "transformer/transformer_autograd.hpp"

using namespace lab;
using transformer::Batch;
using transformer::Config;
using transformer::Corpus;
namespace ag = transformer_autograd;

// ---------------------------------------------------------------- counting bytes

namespace {
std::atomic<i64> live_bytes{0}, peak_bytes{0}, allocated_bytes{0};

/// The size of every block in use, by address: a small hash table of our own, because std::unordered_map would
/// call operator new again. Writing the size in front of each block would be simpler, but it changes what we
/// measure. Many arrays here have exactly 2 MB. If they need a little more, macOS takes the memory back after
/// every use. Getting it again made the step WITHOUT checkpointing over 10% slower, and checkpointing looked
/// only half as expensive as it is.
struct Block {
    void* at;
    std::size_t bytes;
    Block* next;
};
Block* buckets[1 << 14] = {};
/// The addresses of big blocks are round numbers. The product with a big odd number mixes their digits; its top
/// 14 bits choose the bucket.
Block** bucket(void* p) { return &buckets[std::uint64_t{std::bit_cast<std::uintptr_t>(p)} * 0x9E3779B97F4A7C15 >> 50]; }

/// Protects the table: the threads of a matmul ask for memory too. (The last delete comes after the end of
/// main(), when a std::mutex may already be destroyed.)
std::atomic_flag in_use;
struct Lock {
    Lock() { while (in_use.test_and_set(std::memory_order_acquire)) std::this_thread::yield(); }
    ~Lock() { in_use.clear(std::memory_order_release); }
};

void* take(std::size_t n) noexcept {
    void* p = std::malloc(std::max<std::size_t>(n, 1));
    auto* b = static_cast<Block*>(std::malloc(sizeof(Block)));
    if (!p || !b) {
        std::free(p), std::free(b);
        return nullptr;
    }
    const Lock lock;
    *b = {p, n, *bucket(p)};
    *bucket(p) = b;
    allocated_bytes += static_cast<i64>(n);
    live_bytes += static_cast<i64>(n);
    if (live_bytes > peak_bytes) peak_bytes = live_bytes.load();
    return p;
}
void give_back(void* p) noexcept {
    Block* b = nullptr;
    if (p) {
        const Lock lock;
        Block** link = bucket(p);
        while (*link && (*link)->at != p) link = &(*link)->next;
        b = *link;
        if (b) *link = b->next, live_bytes -= static_cast<i64>(b->bytes);
    }
    std::free(b), std::free(p);
}
}  // namespace

/// Every std::vector, and so every Array, gets its memory from here.
void* operator new(std::size_t n) {
    if (void* p = take(n)) return p;
    throw std::bad_alloc();
}
/// Some library functions (std::stable_sort) ask in this way and give the memory back with the same delete.
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return take(n); }
void operator delete(void* p) noexcept { give_back(p); }
void operator delete(void* p, std::size_t) noexcept { give_back(p); }

namespace {

/// Highest number of bytes in use while fn runs, above what was in use before.
/// It can move by 0.1 MB from run to run: every thread of a matmul has a work buffer, and the peak depends
/// on how many of them exist at that moment.
template <class F> i64 peak_memory(F fn) {
    const i64 before = live_bytes;
    peak_bytes = before;
    fn();
    return peak_bytes - before;
}

// ---------------------------------------------------------------- the model and one training step

const Config BIG{.n_layer = 6, .n_head = 8, .d_model = 256, .block_size = 256};  // bigger than ../transformer/'s, still CPU-sized
constexpr i64 BATCH = 8;

Batch random_batch(const Corpus& corpus, i64 B, i64 T, u64 seed) {
    TorchRng rng(seed);
    return ag::random_batch(corpus.data, B, T, rng);
}

/// The loss, with every k-th block checkpointed (0: none, 1: all): only the INPUT of the block is
/// kept, and everything inside is computed again when the gradient arrives.
template <class R> Tensor<R> loss_with_checkpoints(const ag::GPT<R>& model, const Batch& b, i64 every) {
    Tensor<R> x = model.wte(b.x) + model.wpe(arange(b.x.dim(1)));
    for (std::size_t i = 0; i < model.blocks.size(); ++i) {
        const ag::Block<R>& block = model.blocks[i];
        if (every > 0 && static_cast<i64>(i) % every == 0) x = checkpoint<R>([&block](const Tensor<R>& h) { return block(h); }, x);
        else x = block(x);
    }
    return cross_entropy((*model.lm_head)((*model.ln_f)(x)), b.y);
}

/// Forward and backward pass over a batch, cut into `accumulation` micro-batches. Each micro-loss is
/// divided by their number, and the gradients add up.
template <class R> void train_step(ag::GPT<R>& model, const Batch& b, i64 every = 0, i64 accumulation = 1) {
    model.zero_grad();
    const i64 n = b.x.dim(0) / accumulation;
    for (i64 k = 0; k < accumulation; ++k) {
        const Batch micro{b.x.slice(k * n, (k + 1) * n), b.y.slice(k * n, (k + 1) * n)};
        (loss_with_checkpoints(model, micro, every) / static_cast<R>(accumulation)).backward();
    }
}

struct Variant {
    std::string label;
    i64 every = 0, accumulation = 1;
};
const std::vector<Variant> CHECKPOINTS = {{"none", 0}, {"every 3rd block", 3}, {"every 2nd block", 2}, {"every block", 1}};
const std::vector<Variant> ACCUMULATIONS = {{"8 x 1", 0, 1}, {"4 x 2", 0, 2}, {"2 x 4", 0, 4}, {"1 x 8", 0, 8}};

/// The timings behind the tables and the MFU. Timings drift (turbo, heat, other programs), so everything is
/// timed in turns, and the best of each is kept.
struct Timings {
    std::map<std::pair<i64, i64>, double> step;  ///< seconds per training step for (every, accumulation)
    double product = 1e9;                        ///< seconds for one PEAK_N x PEAK_N matmul
};
constexpr i64 PEAK_N = 2048;

Timings measure(ag::GPT<float>& model, const Batch& b, i64 rounds) {
    Timings t;
    for (const auto* variants : {&CHECKPOINTS, &ACCUMULATIONS})
        for (const Variant& v : *variants) t.step[{v.every, v.accumulation}] = 1e9;  // the plain step is in both: timed once
    Generator rng(0);
    const ArrF p = randn<float>(rng, {PEAK_N, PEAK_N}), q = randn<float>(rng, {PEAK_N, PEAK_N});
    const auto time = [](double& best, const auto& fn) {
        const double t0 = now();
        fn();
        best = std::min(best, now() - t0);
    };
    train_step(model, b);  // warm up
    for (i64 r = 0; r < rounds; ++r) {
        for (auto& [variant, seconds] : t.step) time(seconds, [&] { train_step(model, b, variant.first, variant.second); });
        time(t.product, [&] { matmul(p, q); });
    }
    return t;
}

std::string mb(double bytes) { return f("{:.1f} MB", bytes / 1e6); }
template <class T> std::string mb(T bytes) { return mb(static_cast<double>(bytes)); }

// ---------------------------------------------------------------- 1. checkpointing

/// Bytes of the values that these operations left in the graph of `loss`.
i64 kept_by(const Tensor<float>& loss, const std::vector<std::string>& ops) {
    i64 bytes = 0;
    std::vector<const Node<float>*> todo = {loss.node().get()};
    std::unordered_set<const Node<float>*> seen;
    while (!todo.empty()) {
        const Node<float>* n = todo.back();
        todo.pop_back();
        if (!seen.insert(n).second) continue;
        if (std::find(ops.begin(), ops.end(), n->op) != ops.end()) bytes += n->value.size() * 4;
        for (const auto& p : n->parents) todo.push_back(p.get());
    }
    return bytes;
}

Json show_checkpointing(ag::GPT<float>& model, const Batch& b, const Timings& times) {
    print("1. Activation checkpointing: peak memory of one training step vs time\n");
    const Config& c = model.config;
    const double sbh = static_cast<double>(b.x.size() * c.d_model), L = static_cast<double>(c.n_layer);
    const double needed = 32 + 2 * static_cast<double>(c.n_head * c.block_size) / static_cast<double>(c.d_model);  // + 2·a·s/h
    {
        const i64 before = live_bytes;
        const Tensor<float> x = model.wte(b.x) + model.wpe(arange(c.block_size));
        Tensor<float> h = x;
        const i64 start = live_bytes;
        for (const auto& block : model.blocks) h = block(h);
        const double per_layer = static_cast<double>(live_bytes - start) / L;
        const Tensor<float> loss = cross_entropy((*model.lm_head)((*model.ln_f)(h)), b.y);
        const double copies = static_cast<double>(kept_by(loss, {"slice", "reshape", "permute"})) / L;
        print("   after the forward pass the graph holds {} for the backward pass (without the weights):", mb(live_bytes - before));
        print("   {} per layer = {:.1f}·s·b·h in 16-bit units", mb(per_layer), per_layer / (2 * sbh));
        print("   Korthikanti et al. count 34·s·b·h + 5·a·s²·b with dropout. Without dropout there are no masks");
        print("   and no dropped copies: 32·s·b·h + 2·a·s²·b = {:.0f}·s·b·h are needed. Our simple engine keeps", needed);
        print("   the output of every operation; {:.0f}·s·b·h are copies made by slice, reshape and swapaxes, which", copies / (2 * sbh));
        print("   a big framework avoids. With a fused attention kernel (no T×T matrix) it stores the 32·s·b·h.\n");
    }
    print("   {:16s} {:>12s} {:>8s} {:>10s} {:>8s}", "checkpoint", "peak memory", "vs none", "step time", "vs none");
    Json rows = Json::array();
    double plain_peak = 0;
    for (const Variant& v : CHECKPOINTS) {
        model.zero_grad();
        const double peak = static_cast<double>(peak_memory([&] { train_step(model, b, v.every); }));
        const double seconds = times.step.at({v.every, 1}), plain = times.step.at({0, 1});
        if (v.every == 0) plain_peak = peak;
        print("   {:16s} {:>12s} {:7.0%} {:8.0f} ms {:7.0%}", v.label, mb(peak), peak / plain_peak, seconds * 1e3, seconds / plain);
        rows.push_back(Json::object({{"label", v.label}, {"peak", peak}, {"time", seconds}}));
    }
    print("\n   (peak includes the {} of gradients created by the backward pass, and one block that is being", mb(model.n_params() * 4));
    print("   computed again). Checkpointing every block keeps only each block's input and pays one extra");
    print("   forward pass (≈ 1/3 of a step, so ≈ +33% in theory). Big runs often checkpoint only the parts");
    print("   that are cheap to compute and big to store ('selective', Korthikanti et al. 2022).\n");
    return rows;
}

// ---------------------------------------------------------------- 2. gradient accumulation

Json show_accumulation(ag::GPT<float>& model, const Batch& b, const Timings& times) {
    print("2. Gradient accumulation: same gradients, a fraction of the activations\n");
    ag::GPT<double> exact(model.config);  // the comparison of the gradients is made in double
    std::vector<ArrD> whole;
    print("   {:20s} {:>12s} {:>10s} {:>26s}", "micro-batch x steps", "peak memory", "step time", "max |grad - batch-8 grad|");
    Json rows = Json::array();
    for (const Variant& v : ACCUMULATIONS) {
        const i64 k = v.accumulation;
        const double seconds = times.step.at({0, k});
        train_step(exact, b, 0, k);
        double diff = 0;
        const auto params = exact.parameters();
        for (std::size_t j = 0; j < params.size(); ++j) {
            if (k == 1) whole.push_back(params[j].grad());
            diff = worse(diff, max_abs_diff(params[j].grad(), whole[j]));
        }
        exact.zero_grad(), model.zero_grad();
        const i64 peak = peak_memory([&] { train_step(model, b, 0, k); });
        print("   {:20s} {:>12s} {:8.0f} ms {:26.1e}", v.label, mb(peak), seconds * 1e3, diff);
        rows.push_back(Json::object({{"accum", k}, {"peak", peak}, {"time", seconds}, {"diff", diff}}));
    }
    print("\n   (double for the gradient comparison.) Each micro-loss is divided by the number of");
    print("   micro-batches. Memory falls with the micro-batch; time per sample rises a little");
    print("   because small matmuls use the cores less well.\n");
    return rows;
}

// ---------------------------------------------------------------- 3. bf16

/// A cast to bf16: rounds the numbers on their way forward and the gradient on its way back.
Tensor<float> bf16(const Tensor<float>& x) {
    static const distributed::Cast round = distributed::cast_to("bf16");
    const auto n = x.node();
    return Tensor<float>(round(x.value()), "bf16", {x}, [n](const ArrF& g) { n->add_grad(round(g)); });
}
/// What autocast does with the GPT: products (linear layers, attention) and the GELU between them take
/// and give bf16. LayerNorm, the residual sums, the loss and the weights themselves stay in fp32.
Tensor<float> autocast_loss(const ag::GPT<float>& model, const Batch& b) {
    const auto product = [](const Linear<float>& l, const Tensor<float>& x) { return bf16(linear(bf16(x), bf16(l.W), l.b.defined() ? bf16(l.b) : l.b)); };
    const i64 B = b.x.dim(0), T = b.x.dim(1), C = model.config.d_model, heads = model.config.n_head;
    Tensor<float> x = model.wte(b.x) + model.wpe(arange(T));
    for (const ag::Block<float>& block : model.blocks) {
        const Tensor<float> qkv = product(block.attn.c_attn, block.ln_1(x));
        const auto part = [&](i64 i) { return qkv.slice(i * C, (i + 1) * C, 2).reshape({B, T, heads, C / heads}).swapaxes(1, 2); };
        const Tensor<float> y = bf16(attention(part(0), part(1), part(2), {.causal = true}));
        x = x + product(block.attn.c_proj, y.swapaxes(1, 2).reshape({B, T, C}));
        x = x + product(block.mlp.c_proj, bf16(gelu(product(block.mlp.c_fc, block.ln_2(x)))));
    }
    return cross_entropy(product(*model.lm_head, (*model.ln_f)(x)), b.y);
}

Json show_bf16(const Corpus& corpus) {
    constexpr i64 steps = 60;
    print("3. bf16 autocast, emulated\n");
    print("   This program has no 16-bit arithmetic. Every product is computed in fp32 and its inputs and outputs");
    print("   are rounded to bf16 (precision.hpp). So this shows what bf16 does to the RESULT, not to the speed.");
    print("   Measured on ../transformer/'s small default GPT (2 layers, d 64, T 32, batch 16):");
    const Config small{.vocab_size = corpus.vocab.size()};
    const auto train = [&](bool rounded) {
        manual_seed(0);
        ag::GPT<float> model(small);
        const auto loss = [&](const Batch& b) { return rounded ? autocast_loss(model, b) : model.loss(b.x, b.y); };
        std::vector<double> losses = {loss(random_batch(corpus, 16, small.block_size, 0)).item()};  // before any training
        AdamW<float> opt(model.parameters(), 3e-3, 0.1, 0.9, 0.95);
        for (i64 step = 0; step < steps; ++step) {
            const Tensor<float> l = loss(random_batch(corpus, 16, small.block_size, static_cast<u64>(100 + step)));
            opt.zero_grad();
            l.backward();
            opt.step();
            losses.push_back(l.item());
        }
        return losses;
    };
    const std::vector<double> fp32 = train(false), low = train(true);
    const auto last = [](const std::vector<double>& v) { return average(std::vector<double>(v.end() - 10, v.end())); };
    print("   loss at the same weights: fp32 {:.5f}, bf16 autocast {:.5f} (|Δ| = {:.1e})", fp32[0], low[0], std::fabs(fp32[0] - low[0]));
    print("   {} training steps, same batches: mean loss of the last 10 steps fp32 {:.4f}, bf16 {:.4f}", steps, last(fp32), last(low));
    print("   Autocast runs matmuls in bf16 and keeps reductions (LayerNorm, loss) and the weights in fp32:");
    print("   the master-weights recipe of precision.cpp, done for you. bf16 needs no loss scaling. Whether it");
    print("   is FASTER depends on the hardware: on GPUs (tensor cores) bf16 matmuls are 2x+ faster than fp32");
    print("   and use half the memory traffic; a CPU without bf16 instructions is much slower with it.\n");
    return Json::object({{"loss32", fp32[0]}, {"loss16", low[0]}, {"curve32", fp32}, {"curve16", low}});
}

// ---------------------------------------------------------------- 4. fusion

constexpr float EPS = 1e-5f, GELU_A = 0.044715f, GELU_K = 0.7978846f;  // K = sqrt(2 / pi)

/// Residual sum, LayerNorm and GELU as an eager framework runs them: one operation after the other, each
/// one reads whole arrays from memory and writes a new one.
ArrF separate_operations(const ArrF& x, const ArrF& dx, const ArrF& gamma, const ArrF& beta) {
    const ArrF s = x + dx;
    const ArrF centred = s - mean(s, -1, true);
    const ArrF z = centred / sqrt(mean(centred * centred, -1, true) + EPS);
    const ArrF y = z * gamma + beta;
    const ArrF t = tanh(GELU_K * (y + GELU_A * y * y * y));
    return 0.5f * y * (1.0f + t);
}
/// The same as one loop, as a compiler rewrites it: each row goes through all operations while it is in
/// the fastest cache, and only the result is written to memory.
ArrF one_fused_loop(const ArrF& x, const ArrF& dx, const ArrF& gamma, const ArrF& beta) {
    const i64 C = gamma.size();
    ArrF out(x.shape());
    std::vector<float> s(static_cast<std::size_t>(C));
    for (i64 row = 0; row < x.size() / C; ++row) {
        const float *a = x.data() + row * C, *b = dx.data() + row * C;
        float* o = out.data() + row * C;
        for (i64 i = 0; i < C; ++i) s[i] = a[i] + b[i];
        const float mu = pairwise_sum(s.data(), C) / static_cast<float>(C);
        for (i64 i = 0; i < C; ++i) s[i] -= mu, o[i] = s[i] * s[i];
        const float sd = std::sqrt(pairwise_sum(o, C) / static_cast<float>(C) + EPS);
        for (i64 i = 0; i < C; ++i) {
            const float y = s[i] / sd * gamma[i] + beta[i];
            o[i] = 0.5f * y * (1.0f + fast::tanh(GELU_K * (y + GELU_A * y * y * y)));
        }
    }
    return out;
}

Json show_fusion() {
    print("4. Fusion: what a compiler such as torch.compile does\n");
    Generator rng(0);
    const i64 N = BATCH * BIG.block_size, C = BIG.d_model;
    const ArrF x = randn<float>(rng, {N, C}), dx = randn<float>(rng, {N, C}), gamma = randn<float>(rng, {C}), beta = randn<float>(rng, {C});
    print("   residual sum + LayerNorm + GELU on {:,} tokens x {} numbers, one thread:", N, C);
    ArrF results[2];
    double seconds[2];
    i64 bytes[2];
    for (const int fused : {0, 1}) {
        const auto run = fused ? one_fused_loop : separate_operations;
        const i64 before = allocated_bytes;
        results[fused] = run(x, dx, gamma, beta);
        bytes[fused] = allocated_bytes - before;
        seconds[fused] = 1e9;
        for (int r = 0; r < 20; ++r) {
            const double t0 = now();
            run(x, dx, gamma, beta);
            seconds[fused] = std::min(seconds[fused], now() - t0);
        }
        print("   {:26s} {:6.2f} ms, {:>8s} of new arrays", fused ? "one fused loop" : "separate array operations", seconds[fused] * 1e3, mb(bytes[fused]));
    }
    print("   {:.1f}x faster; max |difference| {:.1e} (rounding)", seconds[0] / seconds[1], max_abs_diff(results[0], results[1]));
    print("   The compiler finds chains of element-wise operations in your code and writes such loops (on a GPU:");
    print("   one kernel instead of many). The matmuls are unchanged. Compile once, run millions of steps.\n");
    return Json::object({{"separate_ms", seconds[0] * 1e3}, {"fused_ms", seconds[1] * 1e3}});
}

// ---------------------------------------------------------------- 5. profile, 6. MFU

void show_profile(ag::GPT<float>& model, const Batch& b, i64 rounds) {
    print("5. Profile: where one training step's time goes (fp32)\n");
    std::vector<Profiler::Row> rows;
    double fastest = 1e9;
    for (i64 r = 0; r < rounds; ++r) {  // show the least disturbed step
        const Profiler p;
        const double t0 = now();
        train_step(model, b);
        if (const double seconds = now() - t0; seconds < fastest) fastest = seconds, rows = p.table(100);
    }
    double all = 0, products = 0;
    for (const auto& r : rows) {
        all += r.forward + r.backward;
        if (r.op == "linear" || r.op == "attention") products += r.forward + r.backward;
    }
    print("   {:15s} {:>6s} {:>10s} {:>10s} {:>7s}", "operation", "calls", "forward", "backward", "share");
    for (std::size_t i = 0; i < std::min<std::size_t>(10, rows.size()); ++i)
        print("   {:15s} {:6d} {:7.1f} ms {:7.1f} ms {:7.1%}", rows[i].op, rows[i].calls, rows[i].forward * 1e3, rows[i].backward * 1e3,
              (rows[i].forward + rows[i].backward) / all);
    print("\n   The matmuls (linear and attention, forward and backward) take {:.0%}. Everything else is element-wise", products / all);
    print("   work that waits for memory, which is what fusion targets: even if it cost nothing, the step would");
    print("   be at most 1/{:.2f} = {:.1f}x faster (Amdahl's law).\n", products / all, all / products);
}

Json show_mfu(const ag::GPT<float>& model, const Batch& b, const Timings& times) {
    print("6. MFU on this CPU\n");
    const Config& c = model.config;
    const double peak = 2 * std::pow(PEAK_N, 3) / times.product;  // an n x n product: n³ multiplications and n³ additions
    const double tokens = static_cast<double>(b.x.size()) / times.step.at({0, 1});
    // 6N for the matmuls, forward and backward, where N leaves out the positions (they are only looked
    // up); 12·L·T·d for the attention scores (PaLM's formula).
    const double per_token = static_cast<double>(6 * (model.n_params() - model.wpe.W.size()) + 12 * c.n_layer * c.block_size * c.d_model);
    print("   best fp32 matmul ({} x {}): {:.0f} GFLOP/s  <- our 'peak'", PEAK_N, PEAK_N, peak / 1e9);
    print("   training: {:,.0f} tokens/s x {:.1f} MFLOP/token (6N + 12·L·T·d) = {:.0f} GFLOP/s", tokens, per_token / 1e6, tokens * per_token / 1e9);
    print("   MFU = {:.0%} of the measured fp32 matmul peak", tokens * per_token / peak);
    print("   (On GPUs MFU uses the datasheet peak, e.g. 989 TFLOP/s bf16 for an H100; 40-55% is");
    print("   good for LLM training. Small matrices, element-wise ops, the optimizer step and,");
    print("   at scale, communication and pipeline bubbles are what keep it below 100%.)");
    return Json::object({{"peak32", peak}, {"tokens_per_s", tokens}, {"flops_per_token", per_token}, {"mfu", tokens * per_token / peak}});
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Checkpointing, gradient accumulation, bf16, fusion, a profile and MFU, measured on this CPU.");
    const i64 threads = args.integer("--threads", std::min(6, num_threads()));
    const i64 rounds = std::max<i64>(1, args.integer("--rounds", 6, "every time is the best of this many"));
    args.done();
    set_num_threads(static_cast<int>(threads));

    const Corpus corpus = transformer::load_text();
    Config c = BIG;
    c.vocab_size = corpus.vocab.size();
    manual_seed(0);
    ag::GPT<float> model(c);
    const Batch b = random_batch(corpus, BATCH, c.block_size, 0);
    print("GPT: {} layers, d_model {}, {} heads, context {}, {:,} params ({} fp32); batch {} x {} = {:,} tokens; {} threads\n",
          c.n_layer, c.d_model, c.n_head, c.block_size, model.n_params(), mb(model.n_params() * 4), BATCH, c.block_size, b.x.size(), threads);
    Json results = Json::object();
    results["threads"] = threads;
    const Timings times = measure(model, b, rounds);
    results["checkpointing"] = show_checkpointing(model, b, times);
    results["accumulation"] = show_accumulation(model, b, times);
    results["bf16"] = show_bf16(corpus);
    results["fusion"] = show_fusion();
    show_profile(model, b, rounds);
    results["mfu"] = show_mfu(model, b, times);
    const std::string path = repo_path("distributed/out/efficient.json");
    write_file(path, results.pretty());
    print("\nsaved {}", shown_path(path));
}
