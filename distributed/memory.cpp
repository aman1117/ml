/// Prints the tables of memory.hpp for four real model shapes: parameters, model states,
/// activations, ZeRO, 3D layouts, FLOPs and training time, bytes on the wire.
///
///     ./run distributed/memory
///     ./run distributed/memory --model 70B --gpus 1024 --tp 8 --pp 4 --micro-batch 1
#include "distributed/memory.hpp"

#include "common/args.hpp"

using namespace distributed;

namespace {

std::string bytes(double x) { return x >= 1e12 ? f("{:.1f} TB", x / 1e12) : x >= GB ? f("{:.1f} GB", x / GB) : f("{:.0f} MB", x / 1e6); }
std::string number(double x) { return x >= 1e9 ? f("{:.2f}B", x / 1e9) : f("{:.0f}M", x / 1e6); }
double params(const ModelShape& m) { return static_cast<double>(n_params(m)); }

void print_params() {
    print("1. Parameter counts from the shapes\n");
    print("  {:6s} {:>3s} {:>6s} {:>5s} {:>3s} {:>6s} {:>7s} {:>6s} {:>5s} {:>8s} {:>9s} {:>8s}",
          "model", "L", "d", "heads", "kv", "ffn", "MLP", "V", "seq", "params", "published", "12·L·d²");
    for (const ModelShape& m : MODELS)
        print("  {:6s} {:3d} {:6d} {:5d} {:3d} {:6d} {:>7s} {:6d} {:5d} {:>8s} {:>9s} {:>8s}",
              m.name, m.L, m.d, m.heads, m.kv_heads, m.ffn, m.swiglu ? "SwiGLU" : "GELU", m.V, m.seq, number(params(m)), number(m.published),
              number(static_cast<double>(12 * m.L * m.d * m.d)));
    print();
}

void print_model_states() {
    print("2. Model states: the 16 bytes/param rule (mixed-precision AdamW, no sharding)\n");
    print("  {:6s} {:>11s} {:>14s} {:>16s} {:>11s} {:>11s} {:>11s} {:>10s}",
          "model", "bf16 W (2)", "bf16 grad (2)", "fp32 master (4)", "Adam m (4)", "Adam v (4)", "total (16)", "80 GB GPUs");
    for (const ModelShape& m : MODELS) {
        const ModelStates b = model_state_bytes(params(m));
        print("  {:6s} {:>11s} {:>14s} {:>16s} {:>11s} {:>11s} {:>11s} {:10.1f}", m.name, bytes(b.weights_bf16), bytes(b.grads_bf16),
              bytes(b.master_fp32), bytes(b.adam_m), bytes(b.adam_v), bytes(b.total()), b.total() / H100.memory);
    }
    print("\n  Inference needs only the 2 bytes/param of weights (+ KV cache); training needs 8x that");
    print("  before a single activation is stored.\n");
}

void print_activations() {
    print("3. Activations for ONE sequence (b = 1, s = model's context), all layers + logits\n");
    print("  {:6s} {:>5s} {:>10s} {:>13s} {:>10s} {:>10s} {:>10s}", "model", "seq", "per layer", "no recompute", "selective", "full ckpt", "attn share");
    for (const ModelShape& m : MODELS) {
        const auto all = [&](Recompute r) { return bytes(activation_bytes(m, 1, 0, 1, r)); };
        const double attention = 5 * static_cast<double>(m.heads * m.seq) / static_cast<double>(m.d);  // 5·a·s/h
        print("  {:6s} {:5d} {:>10s} {:>13s} {:>10s} {:>10s} {:10.0%}", m.name, m.seq, bytes(activation_bytes_per_layer(m)),
              all(Recompute::None), all(Recompute::Selective), all(Recompute::Full), attention / (34 + attention));
    }
    print("\n  'attn share' = the 5·a·s/h part (scores + softmax) of a layer's activations. It");
    print("  grows with s: that is why FlashAttention / selective recompute matter so much.");
    print("  Activations scale with batch x sequence; model states do not.\n");
}

void print_zero() {
    print("4. ZeRO: model-state bytes per GPU\n");
    out("  Sanity check vs the ZeRO paper (Figure 1: Ψ = 7.5B, N_d = 64): ");
    for (int stage = 0; stage < 4; ++stage) out("{}stage {}: {:.1f} GB", stage ? ", " : "", stage, zero_bytes_per_gpu(7.5e9, 64, stage).total() / GB);
    print("\n  (paper: 120 GB, 31.4 GB, 16.6 GB, 1.9 GB)\n");
    for (const int n : {8, 64, 1024}) {
        print("  N = {} GPUs   {:>10s} {:>10s} {:>10s} {:>10s}", n, "plain DP", "ZeRO-1", "ZeRO-2", "ZeRO-3");
        for (const ModelShape& m : MODELS) {
            out("  {:12s}", m.name);
            for (int stage = 0; stage < 4; ++stage) out(" {:>10s}", bytes(zero_bytes_per_gpu(params(m), n, stage).total()));
            print();
        }
        print();
    }
}

void print_layouts() {
    print("5. 3D layouts: per-GPU memory = model states / (TP·PP), sharded over DP, + activations");
    print("   (micro-batch 1, selective recompute, TP with sequence parallelism, 1F1B)\n");
    print("  {:5s} {:>3s} {:>3s} {:>4s} {:>5s} {:>4s} {:>9s} {:>8s} {:>9s}  fits 80 GB?",
          "model", "TP", "PP", "DP", "GPUs", "ZeRO", "states", "activ.", "total");
    struct Case {
        const char* model;
        i64 tp, pp, dp;
        int zero;
    };
    const std::vector<Case> cases = {{"7B", 1, 1, 64, 0},  {"7B", 1, 1, 64, 3}, {"7B", 2, 1, 32, 1},
                                     {"70B", 1, 1, 64, 3}, {"70B", 8, 1, 8, 1}, {"70B", 8, 4, 32, 1}};
    for (const auto& [model, tp, pp, dp, zero] : cases) {
        const LayoutBytes b = layout_bytes_per_gpu(model_shape(model), tp, pp, dp, 1, zero);
        print("  {:5s} {:3d} {:3d} {:4d} {:5d} {:4d} {:>9s} {:>8s} {:>9s}  {}", model, tp, pp, dp, tp * pp * dp, zero,
              bytes(b.states), bytes(b.activations), bytes(b.total()), b.total() < 80 * GB ? "yes" : "NO");
    }
    print();
}

void print_compute() {
    print("6. Compute: FLOPs = 6·N·D (+ attention), time, MFU\n");
    const ModelShape& m = model_shape("7B");
    const double D = 1e12, n = 1024, use = 0.4, flops = train_flops(m, D), days = training_days(m, D, n, H100, use);
    print("  7B on 1T tokens: 6·N·D = {:.2e} FLOPs, with attention {:.2e} FLOPs", train_flops(m, D, false), flops);
    print("  on {:.0f} H100s (989 TFLOP/s bf16 dense each) at {:.0%} MFU: {:.1f} hours = {:.2f} days", n, use, days * 24, days);
    print("  on one H100: {:.1f} years\n", training_days(m, D, 1, H100, use) / 365.25);
    print("  {:6s} {:>17s} {:>9s} {:>16s} {:>25s}", "model", "tokens (20/param)", "FLOPs", "H100-hours @40%", "wall-clock on 1024 H100s");
    for (const ModelShape& x : MODELS) {
        const double tokens = 20 * params(x), hours = training_days(x, tokens, 1024) * 24;  // 20 tokens per parameter: Chinchilla
        const std::string wall_clock = hours < 1 ? f("{:.1f} min", hours * 60) : f("{:.1f} h", hours);
        print("  {:6s} {:17.2e} {:9.2e} {:16,.0f} {:>25s}", x.name, tokens, train_flops(x, tokens), hours * 1024, wall_clock);
    }
    print("\n  Reality check, LLaMA-2 (Touvron et al. 2023, Table 2): 2T tokens on A100-80GB");
    for (const auto& [model, hours] : {std::pair{"7B", 184320}, {"70B", 1720320}}) {
        const double tokens_per_second = 2e12 / (hours * 3600.0);  // of one GPU
        const ModelShape& x = model_shape(model);
        print("    {:4s} {:>9,} GPU-hours  ->  implied MFU = {:.0%} (counting 6·N·D only: {:.0%})", model, hours,
              mfu(x, tokens_per_second, 1, A100), mfu(x, tokens_per_second, 1, A100, false));
    }
    print("  PaLM 540B reached 46.2% MFU on 6144 TPU v4 (Chowdhery et al. 2022); LLaMA-3 405B");
    print("  38-43% on 8-16k H100s (Llama team 2024). 40% is a good, not a pessimistic, guess.\n");
}

void print_comm() {
    print("7. Bytes each GPU sends per step (bf16 gradients/params, ring collectives)\n");
    print("  {:6s} {:>6s} {:>14s} {:>12s} {:>16s} {:>21s}", "model", "N GPUs", "DP all-reduce", "ZeRO-3/FSDP", "at 50 GB/s (IB)", "at 450 GB/s (NVLink)");
    for (const char* name : {"1.3B", "7B", "70B"})
        for (const int n : {8, 64}) {
            const double N = params(model_shape(name)), dp = comm_bytes_per_gpu(N, n, 0);
            print("  {:6s} {:6d} {:>14s} {:>12s} {:15.2f}s {:20.2f}s", name, n, bytes(dp), bytes(comm_bytes_per_gpu(N, n, 3)), dp / 50e9, dp / 450e9);
        }
    print("\n  Per-GPU traffic is ~constant in N (ring algorithms): that is why data parallelism");
    print("  scales. It must hide behind the backward pass (DDP buckets) or it stalls the GPUs.\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> names;
    for (const ModelShape& m : MODELS) names.push_back(m.name);
    Args args(argc, argv, "Memory and compute calculator for training a GPT.");
    const std::string model = args.choice("--model", "7B", names, "work out one layout for this model");
    const i64 gpus = args.integer("--gpus", 64), tp = args.integer("--tp", 1, "GPUs that share every matrix"), pp = args.integer("--pp", 1, "pipeline stages");
    const std::string zero = args.choice("--zero", "1", {"0", "1", "2", "3"}, "ZeRO stage over the data-parallel group");
    const i64 micro_batch = args.integer("--micro-batch", 1, "sequences");
    const std::string recompute = args.choice("--recompute", "selective", {"none", "selective", "full"});
    args.done();

    if (args.given("--model")) {
        const ModelShape& m = model_shape(model);
        const i64 dp = gpus / (tp * pp);
        const Recompute r = recompute == "none" ? Recompute::None : recompute == "full" ? Recompute::Full : Recompute::Selective;
        const LayoutBytes b = layout_bytes_per_gpu(m, tp, pp, dp, micro_batch, zero[0] - '0', r);
        print("{}: {} params on {} GPUs = TP {} x PP {} x DP {}, ZeRO-{}, micro-batch {}, {} recompute",
              model, number(params(m)), gpus, tp, pp, dp, zero, micro_batch, recompute);
        print("  model states {} + activations {} = {} per GPU", bytes(b.states), bytes(b.activations), bytes(b.total()));
        return 0;
    }
    print_params();
    print_model_states();
    print_activations();
    print_zero();
    print_layouts();
    print_compute();
    print_comm();
}
