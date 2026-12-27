/// Watch a ring all-reduce happen, message by message, in your terminal. Then watch one ZeRO-3 (FSDP)
/// training step: who holds which parameters when.
///
/// Part 1: 4 workers, each with its own gradient vector of 8 numbers, cut into 4 chunks. Goal: every
/// worker ends with the SUM of the 4 vectors.
///   - reduce-scatter (3 steps): each worker passes one chunk to its right neighbour, which adds it
///     to its own copy. After 3 steps worker r holds the complete sum of chunk r (green).
///   - all-gather (3 steps): the complete chunks travel once around the ring.
///   - each worker sent 6 messages of 2 numbers = 12 numbers = 2(W-1)/W · 8, instead of rank 0
///     receiving and sending 3 x 8 = 24 each way.
/// Part 2: one ZeRO-3 step of the mini-GPT on 4 ranks (ZeroSimulator in parallel_training.hpp): gather
/// a unit's parameters, use them, free them; reduce-scatter the gradients; each rank updates only its
/// own shard.
///
///     ./run distributed/allreduce_visual              (press Enter for the next step)
///     ./run distributed/allreduce_visual --no-pause
#include "common/args.hpp"
#include "common/term.hpp"
#include "distributed/parallel_training.hpp"

using namespace distributed;

namespace {

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 78) + "\n");
}

std::string numbers(const ArrD& v) {
    std::vector<std::string> s;
    for (const double x : v) s.push_back(f("{:2.0f}", x));
    return join(s, " ");
}

/// Whose gradients are summed into rank r's copy of chunk c: parts[r][c].
using Contributions = std::vector<std::vector<std::set<i64>>>;

/// One row per worker: the numbers of each chunk, and who is in them. `fresh` marks what has just arrived.
void show_table(const Chunks<double>& chunks, const Contributions& parts, const std::vector<Send>& fresh = {}) {
    const i64 W = std::ssize(chunks);
    out("            ");
    for (i64 c = 0; c < W; ++c) out("{:<18s}", f("chunk {}", c));
    print();
    for (i64 r = 0; r < W; ++r) {
        out("  worker {}  ", r);
        for (i64 c = 0; c < W; ++c) {
            std::vector<std::string> who;
            for (const i64 w : parts[r][c]) who.push_back(std::to_string(w));
            const std::string cell = f("[{}] {:<8s}  ", numbers(chunks[r][c]), join(who, "+"));
            const bool arrived = std::any_of(fresh.begin(), fresh.end(), [&](const Send& s) { return s.dst == r && s.chunk == c; });
            out("{}", std::ssize(parts[r][c]) == W ? green(cell) : arrived ? yellow(cell) : cell);
        }
        print();
    }
    print("{}", dim("\n  [numbers] then which workers' gradients are summed into this copy (yellow = just arrived, green = complete)"));
}

void show_ring() {
    constexpr i64 W = 4, n = 8;
    Generator rng(3);
    std::vector<ArrD> grads;
    for (i64 r = 0; r < W; ++r) grads.push_back(randint(rng, 1, 10, {n}).as<double>());
    const ArrD total = sum(stack(grads), 0);
    Chunks<double> chunks = chunk_all(grads);
    Contributions parts(W);
    for (i64 r = 0; r < W; ++r) parts[r].assign(W, {r});

    print("PART 1: RING ALL-REDUCE\n");
    print("  {} workers did forward + backward on their own slice of the batch. Each has a gradient", W);
    print("  vector of {} numbers. Data parallelism needs every worker to end up with the SUM.\n", n);
    for (i64 r = 0; r < W; ++r) print("   worker {}: {}", r, cyan(numbers(grads[r])));
    print("   {:8s}: {}   <- the goal, on every worker", "sum", green(numbers(total)));
    print("\n  Workers sit on a ring 0 → 1 → 2 → 3 → 0 and only talk to their right neighbour.");
    print("  Each vector is cut into {} chunks of {} numbers:\n", W, n / W);
    show_table(chunks, parts);
    next_step();

    CommLog log(W);
    const auto arrows = [](const std::vector<Send>& sends) {
        std::vector<std::string> s;
        for (const Send& m : sends) s.push_back(magenta(f("W{} ──chunk {}──▶ W{}", m.src, m.chunk, m.dst)));
        return join(s, "   ");
    };
    ring_reduce_scatter(chunks, &log, [&](i64 s, const std::vector<Send>& sends) {
        for (const Send& m : sends) parts[m.dst][m.chunk].insert(parts[m.src][m.chunk].begin(), parts[m.src][m.chunk].end());
        print("REDUCE-SCATTER step {}/{}: worker r sends chunk (r - {}) mod {} to worker r+1, which ADDS it\n", s + 1, W - 1, s + 1, W);
        print("  {}", arrows(sends));
        print("{}", dim("  (all 4 sends happen at the same time, each on its own link)\n"));
        show_table(chunks, parts, sends);
        if (s == W - 2) {
            print("\n  After {} steps worker r holds the COMPLETE sum of chunk r (diagonal, green).", W - 1);
            print("  That alone is a reduce-scatter: ZeRO and FSDP stop here for gradients.");
        }
        next_step();
    });
    ring_all_gather(chunks, &log, [&](i64 s, const std::vector<Send>& sends) {
        for (const Send& m : sends) parts[m.dst][m.chunk] = parts[m.src][m.chunk];
        out("ALL-GATHER step {}/{}: worker r forwards complete chunk (r - {}) mod {} to worker r+1, ", s + 1, W - 1, s, W);
        print("which OVERWRITES its copy\n");
        print("  {}\n", arrows(sends));
        show_table(chunks, parts, sends);
        next_step();
    });

    print("RESULT\n");
    bool ok = true;
    for (i64 r = 0; r < W; ++r) {
        const ArrD mine = concat(chunks[r]);
        ok &= mine == total;
        print("   worker {}: {}", r, green(numbers(mine)));
    }
    out("\n  Every worker has the sum: {}.  {} steps, and each worker sent {} numbers", ok ? green("yes") : "NO", 2 * (W - 1), log.busiest() / 8);
    print(" = 2(W-1)/W · n = 2·{}/{}·{}.", W - 1, W, n);
    print("  Naive (everyone sends to worker 0, it sends the sum back): worker 0 receives {} and sends {}.", (W - 1) * n, (W - 1) * n);
    print("\n  Per-worker traffic → 2n as W grows, so a ring all-reduce over 1,000 GPUs costs each GPU");
    print("  about the same bandwidth as over 8. Its latency grows with the 2(W-1) steps, which is why");
    print("  NCCL also uses trees, and why gradients are sent in big buckets.");
    next_step();
}

void show_zero_step() {
    constexpr i64 W = 4;
    const transformer::Corpus corpus = transformer::load_text();
    Model model = small_gpt(corpus.vocab.size());
    ZeroSimulator z(model, W, 3);
    Generator rng(0);
    const auto [x, y] = transformer::get_batch(corpus.data, 8, 8, rng);
    z.step(x, y, 1e-2);
    const i64 total = model.n_params();

    print("PART 2: ONE ZeRO-3 / FSDP STEP\n");
    print("  The mini-GPT ({:,} parameters) on {} ranks. Its parameters are grouped into FSDP units,", total, W);
    print("  each flattened and cut into 4 equal shards. Rank r PERMANENTLY owns shard r of each unit:");
    print("  its bf16 parameters, its fp32 master copy, Adam's m and v, and its slice of the gradient.\n");
    out("  {:8s} {:>7s}  ", "unit", "params");
    for (i64 r = 0; r < W; ++r) out("{:>9s}", f("rank {}", r));
    print();
    i64 own = 0;
    for (const Unit& u : z.units) {
        print("  {:8s} {:7,d}  {}", u.name, u.size, repeat(cyan(f("{:9,d}", u.shard)), W));
        own += u.shard;
    }
    print("  {:8s} {:7,d}  {}{}", "total", total, repeat(f("{:9,d}", own), W), dim("   (shards are padded to a multiple of 4)"));
    print("\n  Memory per rank at rest: 1/4 of everything. (16 bytes/param / 4 = 4 bytes/param.)");
    next_step();

    print("WHAT RANK 0 DOES DURING THE STEP (every rank does the same, in lockstep)\n");
    i64 peak = 0;
    for (const auto& e : z.trace)
        if (e.rank == 0) peak = std::max(peak, e.held);
    std::set<std::string> seen;  // blocks that were gathered once: in the forward pass
    for (const auto& [rank, what, unit, held] : z.trace) {
        if (rank != 0) continue;
        std::string line;
        if (what == "all-gather") {
            const bool again = !seen.insert(unit).second;
            const std::string why = unit == "root" ? "for the whole step" : again ? "for the backward" : "for the forward";
            line = yellow(f("all-gather {:6s}", unit)) + f(" {:42s}", why);
        } else if (what == "free") {
            line = dim(f("{:60s}", "free       " + unit));
        } else {
            line = green(f("{:60s}", "reduce-scatter grads + Adam on my shard of " + unit));
        }
        print("  {} holds {:5,d} {}", line, held, bar(static_cast<double>(held), static_cast<double>(peak), 40));
    }
    print("\n  Peak: {:,} of {:,} parameters (my shards + the full root unit + ONE block),", peak, total);
    print("  not the whole model.");
    print("  Real FSDP prefetches the next unit while computing this one (2 blocks in memory)");
    print("  and reduce-scatters each block's gradients as soon as its backward is done.");
    next_step();

    const i64 sent = z.log.sent[0] / 8, plain = 2 * 3 * total / 4;
    const double ratio = static_cast<double>(sent) / static_cast<double>(plain);
    print("WHY IT IS STILL EXACT\n");
    print("  - The all-gather rebuilds exactly the parameters plain training would use.");
    print("  - The reduce-scatter gives rank r the sum of everyone's gradient for ITS shard, which is");
    print("    all it needs: AdamW is element-wise, so updating 4 shards separately = updating the whole.");
    print("  - Freed parameters are overwritten with NaN in this simulation: if anything used them,");
    print("    the loss would be NaN. equivalence_check.cpp compares with plain AdamW: equal to 1e-12.");
    print("\n  Cost: rank 0 sent {:,} numbers this step (blocks gathered twice, the root once, + reduce-", sent);
    print("  scatter) vs {:,} for plain data parallelism's all-reduce: {:.1f}x the traffic for 1/{} of the memory.", plain, ratio, W);
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "A ring all-reduce and a ZeRO-3 step, one message at a time.");
    if (args.flag("--no-pause", "print everything without waiting")) no_pause();
    const i64 part = args.integer("--part", 0, "show only part 1 or 2");
    args.done();
    if (part != 2) show_ring();
    if (part != 1) show_zero_step();
}
