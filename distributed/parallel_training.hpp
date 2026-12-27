#pragma once
/// @file
/// Distributed training, simulated: W "workers" in one process, every message explicit. The model
/// is the mini-GPT of ../transformer/transformer.hpp with its hand-written backward pass, in
/// double, so that equal means equal. (collectives.hpp and ddp.cpp do it with real processes.)
///
/// What this teaches (README sections 6-11):
///   1. Collectives: a hand-written RING all-reduce = reduce-scatter (W-1 steps) + all-gather (W-1
///      steps). Each worker sends 2(W-1)/W of the data, whatever W is.
///   2. Data parallelism: W replicas, each gets 1/W of the batch; all-reduce the gradients, divide by
///      W, take identical AdamW steps. The replicas stay identical, and equal to one worker on the
///      whole batch.
///   3. Gradient accumulation: k micro-batches, each loss / k, summed = one big batch.
///   4. ZeRO-1/2/3 (stage 3 = FSDP): every rank keeps 1/W of the optimizer state (1), of the gradients
///      (2), of the parameters (3). Parameters are all-gathered unit by unit right before use and
///      then freed (overwritten with NaN here, so that a missing gather cannot go unnoticed);
///      gradients are reduce-scattered; each rank updates only its own shard.
///   5. Megatron tensor parallelism: the MLP as column-parallel W1 + row-parallel W2 (one all-reduce
///      forward, one backward), attention split by heads.
///   6. Pipeline parallelism: GPipe and 1F1B schedules, simulated in time (idle fraction
///      (p-1)/(m+p-1)), then executed on the real GPT cut into stages.
///
/// equivalence_check.cpp proves that each of these equals the computation on a single device.

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "distributed/memory.hpp"
#include "transformer/transformer.hpp"

namespace distributed {

using namespace lab;
using Model = transformer::GPT<double>;
using Params = transformer::Params<double>;

// ================================================================ 1. collectives
// A rank is a position in a std::vector; a message is a copy.

/// Cut an array into `parts` pieces along its first axis, as equal as possible (the first ones are
/// one longer if it does not divide).
template <class R> std::vector<Array<R>> split_evenly(const Array<R>& a, i64 parts) {
    std::vector<Array<R>> out;
    const i64 n = a.dim(0);
    for (i64 i = 0, lo = 0; i < parts; ++i) {
        const i64 hi = lo + n / parts + (i < n % parts ? 1 : 0);
        out.push_back(a.slice(lo, hi));
        lo = hi;
    }
    return out;
}

/// Counts the bytes that every rank sends.
struct CommLog {
    explicit CommLog(i64 world) : sent(static_cast<std::size_t>(world)) {}
    std::vector<i64> sent;
    template <class R> void count(i64 src, const Array<R>& message) { sent[src] += message.size() * static_cast<i64>(sizeof(R)); }
    i64 busiest() const { return *std::max_element(sent.begin(), sent.end()); }
};

/// chunks[r][c] = rank r's copy of chunk c.
template <class R> using Chunks = std::vector<std::vector<Array<R>>>;
struct Send {
    i64 src, dst, chunk;
};
/// Called after every step of a ring, with the messages that travelled in it (for the visuals).
using OnStep = std::function<void(i64 step, const std::vector<Send>& sends)>;

/// One step of a ring: every rank r sends its copy of chunk (r - back) mod W to rank r+1, all at the
/// same time. combine(mine, received) says what the receiver does with it.
template <class R, class F> std::vector<Send> ring_step(Chunks<R>& chunks, i64 back, CommLog* log, F combine) {
    const i64 W = std::ssize(chunks);
    std::vector<Send> sends;
    std::vector<Array<R>> wire;
    for (i64 r = 0; r < W; ++r) {
        const Send s{r, (r + 1) % W, floormod(r - back, W)};
        sends.push_back(s);
        wire.push_back(chunks[r][s.chunk]);
        if (log) log->count(r, wire.back());
    }
    for (i64 r = 0; r < W; ++r) combine(chunks[sends[r].dst][sends[r].chunk], wire[r]);
    return sends;
}

/// In step s, rank r sends its partial sum of chunk (r-s-1) mod W to rank r+1, which ADDS its own copy.
/// A chunk travels around the ring and picks up everybody's contribution; after W-1 steps rank r
/// holds the FULL sum of chunk r (and useless partial sums of the others).
template <class R> void ring_reduce_scatter(Chunks<R>& chunks, CommLog* log = nullptr, const OnStep& after_step = nullptr) {
    for (i64 s = 0; s + 1 < std::ssize(chunks); ++s) {
        const auto sends = ring_step(chunks, s + 1, log, [](Array<R>& mine, const Array<R>& got) { mine += got; });
        if (after_step) after_step(s, sends);
    }
}
/// In step s, rank r forwards chunk (r-s) mod W, which it owns (s = 0) or has just received, to rank
/// r+1, which OVERWRITES its copy.
template <class R> void ring_all_gather(Chunks<R>& chunks, CommLog* log = nullptr, const OnStep& after_step = nullptr) {
    for (i64 s = 0; s + 1 < std::ssize(chunks); ++s) {
        const auto sends = ring_step(chunks, s, log, [](Array<R>& mine, const Array<R>& got) { mine = got; });
        if (after_step) after_step(s, sends);
    }
}

template <class R> Chunks<R> chunk_all(const std::vector<Array<R>>& arrays) {
    Chunks<R> chunks;
    for (const Array<R>& a : arrays) chunks.push_back(split_evenly(a.flatten(), std::ssize(arrays)));
    return chunks;
}
/// The sum of the W arrays, delivered to every rank, in 2(W-1) steps.
template <class R> std::vector<Array<R>> ring_all_reduce(const std::vector<Array<R>>& arrays, CommLog* log = nullptr) {
    Chunks<R> chunks = chunk_all(arrays);
    ring_reduce_scatter(chunks, log);
    ring_all_gather(chunks, log);
    std::vector<Array<R>> out;
    for (const auto& c : chunks) out.push_back(concat(c).reshape(arrays[0].shape()));
    return out;
}
/// Rank r gets chunk r of the sum.
template <class R> std::vector<Array<R>> reduce_scatter(const std::vector<Array<R>>& arrays, CommLog* log = nullptr) {
    Chunks<R> chunks = chunk_all(arrays);
    ring_reduce_scatter(chunks, log);
    std::vector<Array<R>> out;
    for (std::size_t r = 0; r < chunks.size(); ++r) out.push_back(chunks[r][r]);
    return out;
}
/// Every rank gets the shards of all ranks, one after the other.
template <class R> std::vector<Array<R>> all_gather(const std::vector<Array<R>>& shards, CommLog* log = nullptr) {
    Chunks<R> chunks(shards.size());
    for (std::size_t r = 0; r < shards.size(); ++r)
        for (std::size_t c = 0; c < shards.size(); ++c) chunks[r].push_back(c == r ? shards[r] : zeros_like(shards[c]));
    ring_all_gather(chunks, log);
    std::vector<Array<R>> out;
    for (const auto& c : chunks) out.push_back(concat(c));
    return out;
}
/// Everyone sends everything to rank 0, which sums and sends the result back. Rank 0's link carries
/// 2(W-1)·n numbers: this does not scale.
template <class R> std::vector<Array<R>> naive_all_reduce(const std::vector<Array<R>>& arrays, CommLog* log = nullptr) {
    Array<R> total = arrays[0];
    for (std::size_t r = 1; r < arrays.size(); ++r) {
        if (log) log->count(static_cast<i64>(r), arrays[r]);
        total += arrays[r];
    }
    if (log)
        for (std::size_t r = 1; r < arrays.size(); ++r) log->count(0, total);
    return std::vector<Array<R>>(arrays.size(), total);
}

// ================================================================ helpers: a small GPT, flat parameters

/// A tiny GPT with values that are not special anywhere (biases are not 0, gains are not 1).
inline Model small_gpt(i64 vocab, i64 n_layer = 2, i64 n_head = 4, i64 d_model = 16, i64 block_size = 8, u64 seed = 0) {
    Model model({vocab, n_layer, n_head, d_model, block_size}, seed);
    Generator rng(seed + 100);
    for (const auto& p : model.params()) *p.value = randn(rng, p.value->shape()) * 0.2 + (p.name.ends_with("gamma") ? 1.0 : 0.0);
    return model;
}

/// All values (or gradients) of some parameters as one long vector, and back.
inline ArrD flat_values(const Params& params) {
    std::vector<ArrD> parts;
    for (const auto& p : params) parts.push_back(p.value->flatten());
    return concat(parts);
}
inline ArrD flat_grads(const Params& params) {
    std::vector<ArrD> parts;
    for (const auto& p : params) parts.push_back(p.grad->flatten());
    return concat(parts);
}
inline void set_values(const Params& params, const ArrD& flat) {
    i64 at = 0;
    for (const auto& p : params) std::copy_n(flat.begin() + at, p.value->size(), p.value->begin()), at += p.value->size();
}
inline void set_grads(const Params& params, const ArrD& flat) {
    i64 at = 0;
    for (const auto& p : params) *p.grad = flat.slice(at, at + p.value->size()).reshape(p.value->shape()), at += p.value->size();
}

/// Largest difference between the parameters of two models.
inline double max_diff(Model& a, Model& b) { return max_abs_diff(flat_values(a.params()), flat_values(b.params())); }

/// The same, with the biases of the attention keys apart. The true gradient of a key bias b_k is
/// exactly 0 (softmax ignores a constant shift, see ../transformer/ section 7), so its computed
/// gradient is pure round-off (~1e-16). Adam divides that by its own size: round-off differences
/// between two orders of summation become differences of 1e-12 in the parameters there.
struct SplitDiff {
    double rest = 0, key_biases = 0;
};
inline SplitDiff max_diff_split(Model& a, Model& b) {
    SplitDiff d;
    const Params p = a.params(), q = b.params();
    const i64 C = a.config.d_model;
    for (std::size_t k = 0; k < p.size(); ++k)
        for (i64 i = 0; i < p[k].value->size(); ++i) {
            const bool key_bias = p[k].name.ends_with("c_attn.b") && i >= C && i < 2 * C;  // b_qkv = [b_q b_k b_v]
            double& worst = key_bias ? d.key_biases : d.rest;
            worst = worse(worst, std::fabs((*p[k].value)[i] - (*q[k].value)[i]));
        }
    return d;
}

/// The gradient of the mean loss of one batch, flat.
inline ArrD batch_grads(Model& model, const ArrI& x, const ArrI& y) {
    model.loss(x, y);
    model.backward();
    return flat_grads(model.params());
}

// ================================================================ 2. data parallelism, 3. gradient accumulation

/// Each replica takes 1/W of the rows and computes the gradient of the mean loss over ITS tokens. The
/// all-reduced sum / W is the gradient of the mean over all tokens, because the slices are equally
/// big. Returns every rank's copy of the result.
inline std::vector<ArrD> data_parallel_grads(std::vector<Model>& replicas, const ArrI& x, const ArrI& y, CommLog* log = nullptr) {
    const i64 W = std::ssize(replicas);
    const auto xs = split_evenly(x, W), ys = split_evenly(y, W);
    std::vector<ArrD> local;
    for (i64 r = 0; r < W; ++r) local.push_back(batch_grads(replicas[r], xs[r], ys[r]));
    std::vector<ArrD> grads = ring_all_reduce(local, log);
    for (ArrD& g : grads) g /= static_cast<double>(W);
    return grads;
}

/// W replicas of `model` (rank 0's weights, broadcast to all) after some AdamW steps, and the
/// reference: a single worker trained on the full batches.
struct DataParallelRun {
    std::vector<Model> replicas;
    Model single;
};
inline DataParallelRun data_parallel_train(const Model& model, const std::vector<i64>& data, i64 W, i64 steps = 3, i64 B = 8, double lr = 1e-2,
                                           u64 seed = 0) {
    DataParallelRun run{std::vector<Model>(static_cast<std::size_t>(W), model), model};
    std::vector<transformer::AdamW<double>> opts;
    for (Model& m : run.replicas) opts.emplace_back(m.params());
    transformer::AdamW<double> opt(run.single.params());
    Generator rng(seed);
    for (i64 step = 0; step < steps; ++step) {
        const auto [x, y] = transformer::get_batch(data, B, model.config.block_size, rng);
        const std::vector<ArrD> grads = data_parallel_grads(run.replicas, x, y);
        for (i64 r = 0; r < W; ++r) {
            set_grads(run.replicas[r].params(), grads[r]);
            opts[r].step(lr);
        }
        batch_grads(run.single, x, y);
        opt.step(lr);
    }
    return run;
}

/// k micro-batches; each micro-loss / k; the gradients add up.
inline ArrD accumulated_grads(Model model, const ArrI& x, const ArrI& y, i64 k) {
    const auto xs = split_evenly(x, k), ys = split_evenly(y, k);
    ArrD total({model.n_params()});
    for (i64 j = 0; j < k; ++j) total += batch_grads(model, xs[j], ys[j]) / static_cast<double>(k);
    return total;
}

// ================================================================ 4. ZeRO / FSDP

/// Parameters that are gathered together. FSDP wraps each block; the "root" unit (embeddings, final
/// LayerNorm, head) is used at both ends of the model, so it stays gathered for the whole step.
struct Unit {
    std::string name;
    std::vector<std::size_t> members;  ///< positions in Model::params()
    i64 size = 0;                      ///< numbers in it
    i64 shard = 0;                     ///< numbers in one shard: size / W, rounded up
};
inline std::vector<Unit> fsdp_units(Model& model, i64 W) {
    std::vector<Unit> units = {{"root", {}}};
    for (i64 i = 0; i < model.config.n_layer; ++i) units.push_back({f("block{}", i), {}});
    const Params params = model.params();
    for (std::size_t k = 0; k < params.size(); ++k) {
        const bool in_block = params[k].name.starts_with("h.");  // "h.3.attn.c_proj.W" belongs to block 3
        Unit& u = units[in_block ? static_cast<std::size_t>(std::stoi(params[k].name.substr(2))) + 1 : 0];
        u.members.push_back(k);
        u.size += params[k].value->size();
        u.shard = (u.size + W - 1) / W;
    }
    return units;
}

/// The AdamW of ../transformer/ on one flat shard. Every operation works element by element, so
/// updating the shards separately gives the same numbers as updating the whole vector.
struct FlatAdamW {
    ArrD m, v;
    Mask decay;  ///< 1 where the number belongs to a matrix: only matrices decay
    double b1 = 0.9, b2 = 0.95, eps = 1e-8, weight_decay = 0.1;
    int t = 0;

    explicit FlatAdamW(Mask in_matrix) : m(in_matrix.shape()), v(in_matrix.shape()), decay(std::move(in_matrix)) {}
    void step(ArrD& p, const ArrD& g, double lr) {
        ++t;
        const double c1 = 1 - std::pow(b1, t), c2 = 1 - std::pow(b2, t);
        for (i64 i = 0; i < p.size(); ++i) {
            m[i] = b1 * m[i] + (1 - b1) * g[i];
            v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
            if (decay[i]) p[i] -= lr * weight_decay * p[i];
            p[i] -= lr * (m[i] / c1) / (std::sqrt(v[i] / c2) + eps);
        }
    }
};

/// W ranks that train one GPT with ZeRO stage 1, 2 or 3.
///
/// The parameters of every unit are flattened into one vector, padded to a multiple of W, and cut
/// into W equal shards. Rank r owns shard r of every unit: its fp32 master weights and Adam's m and v
/// (all stages), its reduced gradient (stage 2 and 3), its compute weights (stage 3).
class ZeroSimulator {
  public:
    struct Event {
        i64 rank;
        std::string what, unit;
        i64 held;  ///< parameters that the rank holds after it
    };

    ZeroSimulator(const Model& model, i64 W, int stage)
        : W(W), stage(stage), log(W), replicas(static_cast<std::size_t>(W), model), live_(static_cast<std::size_t>(W)) {
        Model start = model;
        const Params params = start.params();
        units = fsdp_units(start, W);
        for (const Unit& u : units) {
            ArrD flat({u.shard * W});
            Mask decay({u.shard * W});
            i64 at = 0;
            for (const std::size_t k : u.members)
                for (const double x : *params[k].value) flat[at] = x, decay[at++] = params[k].value->ndim() >= 2;
            shards.push_back(split_evenly(flat, W));
            opts.emplace_back();
            for (Mask& d : split_evenly(decay, W)) opts.back().emplace_back(std::move(d));
        }
        if (stage == 3)
            for (i64 r = 0; r < W; ++r)
                for (std::size_t u = 0; u < units.size(); ++u) free_unit(r, u);
    }

    /// One optimizer step on a batch: each rank computes the gradient of its 1/W of the rows.
    void step(const ArrI& x, const ArrI& y, double lr) {
        const auto xs = split_evenly(x, W), ys = split_evenly(y, W);
        for (i64 r = 0; r < W; ++r) {
            if (stage < 3) batch_grads(replicas[r], xs[r], ys[r]);
            else gather_use_free(r, xs[r], ys[r]);
        }
        for (std::size_t u = 0; u < units.size(); ++u) {
            const ArrD padding({units[u].shard * W - units[u].size});
            std::vector<ArrD> grads;
            for (i64 r = 0; r < W; ++r) grads.push_back(concat<double>({flat_grads(members(r, u)), padding}));
            // Rank r receives the SUM of everybody's gradient for shard r. (A real system does this for
            // each unit during the backward pass, overlapped with it.)
            const std::vector<ArrD> mine = reduce_scatter(grads, &log);
            for (i64 r = 0; r < W; ++r) {
                opts[u][r].step(shards[u][r], mine[r] / static_cast<double>(W), lr);
                trace.push_back({r, "update", units[u].name, held(r)});
            }
            if (stage == 3) continue;
            const std::vector<ArrD> full = all_gather(shards[u], &log);  // stages 1 and 2 keep whole parameters
            for (i64 r = 0; r < W; ++r) set_values(members(r, u), full[r]);
        }
    }

    /// The current model, put together from the shards.
    Model full_model() const {
        Model m = replicas[0];
        for (std::size_t u = 0; u < units.size(); ++u) set_values(pick(m, u), concat(shards[u]));
        return m;
    }
    /// What each rank keeps between steps, if this were a mixed-precision run: bf16 weights and
    /// gradients (2 bytes per number), fp32 master weights, m and v (4 bytes).
    ZeroBytes bytes_per_rank() const {
        i64 owned = 0, whole = 0, adam = 0;
        for (std::size_t u = 0; u < units.size(); ++u) {
            owned += shards[u][0].size(), whole += units[u].shard * W;
            adam += opts[u][0].m.size() + opts[u][0].v.size();
        }
        const i64 weights = stage >= 3 ? owned : whole, grads = stage >= 2 ? owned : whole;
        return {2.0 * static_cast<double>(weights), 2.0 * static_cast<double>(grads), 4.0 * static_cast<double>(owned + adam)};
    }
    /// Parameters that rank r holds now: its own shards, and the rest of every gathered unit.
    i64 held(i64 r) const {
        i64 n = 0;
        for (std::size_t u = 0; u < units.size(); ++u) n += units[u].shard * (live_[r].count(u) ? W : 1);
        return n;
    }

    i64 W;
    int stage;
    CommLog log;
    std::vector<Unit> units;
    std::vector<Model> replicas;               ///< the arrays that each rank computes with
    std::vector<std::vector<ArrD>> shards;     ///< shards[u][r]: the master weights that rank r owns
    std::vector<std::vector<FlatAdamW>> opts;  ///< opts[u][r]
    i64 peak_gathered = 0;                     ///< most parameters that were gathered at the same time on one rank
    std::vector<Event> trace;                  ///< for allreduce_visual.cpp

  private:
    Params pick(Model& m, std::size_t u) const {
        const Params all = m.params();
        Params out;
        for (const std::size_t k : units[u].members) out.push_back(all[k]);
        return out;
    }
    Params members(i64 r, std::size_t u) { return pick(replicas[r], u); }

    /// Stage 3: forward and backward pass of rank r. Each block's weights are gathered right before
    /// they are used and freed right after, twice: the backward pass needs them again.
    void gather_use_free(i64 r, const ArrI& x, const ArrI& y) {
        Model& m = replicas[r];
        const std::size_t root = 0, L = m.blocks.size();
        gather(r, root);
        ArrD h = m.wte.forward(x) + m.wpe.forward(arange(x.dim(1)));
        for (std::size_t i = 0; i < L; ++i) {
            gather(r, i + 1);
            h = m.blocks[i].forward(h);
            free_unit(r, i + 1);
        }
        const auto loss = transformer::cross_entropy(m.lm_head->forward(m.ln_f.forward(h)), y);
        ArrD dh = m.ln_f.backward(m.lm_head->backward(loss.dlogits));
        for (std::size_t i = L; i-- > 0;) {
            gather(r, i + 1);
            dh = m.blocks[i].backward(dh);
            free_unit(r, i + 1);
        }
        m.wte.backward(dh);
        m.wpe.backward(sum(dh, 0));
        free_unit(r, root);
    }
    /// All-gather: copy all shards of unit u into the arrays that rank r computes with. (Really this is
    /// ONE collective of all ranks. Here each rank fetches the W-1 shards it misses: the same traffic.)
    void gather(i64 r, std::size_t u) {
        for (i64 src = 0; src < W; ++src)
            if (src != r) log.count(src, shards[u][src]);
        set_values(members(r, u), concat(shards[u]));
        live_[r].insert(u);
        i64 gathered = 0;
        for (const std::size_t v : live_[r]) gathered += units[v].shard * W;
        peak_gathered = std::max(peak_gathered, gathered);
        trace.push_back({r, "all-gather", units[u].name, held(r)});
    }
    void free_unit(i64 r, std::size_t u) {
        // Using a freed weight poisons the loss.
        for (const auto& p : members(r, u)) p.value->fill(std::numeric_limits<double>::quiet_NaN());
        if (live_[r].erase(u)) trace.push_back({r, "free", units[u].name, held(r)});
    }

    std::vector<std::set<std::size_t>> live_;  // the units that are gathered on each rank
};

// ================================================================ 5. Megatron tensor parallelism

/// What a layer computes on t ranks, with the weight gradients put together as in the whole layer: W1
/// is the column-parallel matrix (c_fc or c_attn), W2 the row-parallel one (c_proj).
struct TensorParallelResult {
    ArrD y, dx, dW1, db1, dW2, db2;

    /// Largest difference from the gradients that the whole layer computed.
    double grad_diff(const transformer::Linear<double>& first, const transformer::Linear<double>& second) const {
        return worse(worse(max_abs_diff(dW1, first.dW), max_abs_diff(db1, first.db)),
                      worse(max_abs_diff(dW2, second.dW), max_abs_diff(db2, second.db)));
    }
};

/// Rank i gets a slice of the hidden units: columns of W1 (C -> 4C/t) and the matching rows of W2
/// (4C/t -> C, without bias: that is added once, after the sum).
inline std::vector<transformer::MLP<double>> shard_mlp(const transformer::MLP<double>& mlp, i64 t) {
    const transformer::Linear<double>&fc = *mlp.c_fc, &proj = *mlp.c_proj;
    const i64 C = fc.W.dim(0), w = fc.W.dim(1) / t;
    Generator rng(0);  // the initial values are overwritten
    std::vector<transformer::MLP<double>> shards;
    for (i64 i = 0; i < t; ++i) {
        transformer::MLP<double> s(C, rng);
        s.c_fc->W = fc.W.slice(i * w, (i + 1) * w, 1), s.c_fc->b = fc.b.slice(i * w, (i + 1) * w);
        s.c_proj->W = proj.W.slice(i * w, (i + 1) * w), s.c_proj->b = ArrD();
        shards.push_back(std::move(s));
    }
    return shards;
}

/// The gradient of a bias that is added to every token: the sum over all tokens.
inline ArrD bias_grad(const ArrD& dy) { return sum(dy.reshape({-1, dy.dim(-1)}), 0); }

/// The MLP on t ranks, forward and backward.
///
///     forward   x is on every rank, no communication. Rank i computes y_i = GELU(x W1_i + b1_i) W2_i, a
///               PARTIAL sum of shape (B, T, C):       y = all-reduce(y_i) + b2       <- 1 collective
///     backward  dy is on every rank. Rank i computes its dW2_i, dW1_i, db1_i alone, and a partial dx_i:
///                                                     dx = all-reduce(dx_i)          <- 1 collective
inline TensorParallelResult tp_mlp(const transformer::MLP<double>& mlp, const ArrD& x, const ArrD& dy, i64 t, CommLog* log = nullptr) {
    std::vector<transformer::MLP<double>> shards = shard_mlp(mlp, t);
    std::vector<ArrD> ys, dxs, dW1, db1, dW2;
    for (auto& s : shards) ys.push_back(s.forward(x));
    const ArrD y = ring_all_reduce(ys, log)[0] + mlp.c_proj->b;
    for (auto& s : shards) {
        dxs.push_back(s.backward(dy));
        dW1.push_back(s.c_fc->dW), db1.push_back(s.c_fc->db), dW2.push_back(s.c_proj->dW);
    }
    const ArrD dx = ring_all_reduce(dxs, log)[0];
    return {y, dx, concat(dW1, 1), concat(db1), concat(dW2, 0), bias_grad(dy)};
}

/// Attention is split by heads: rank i gets heads i·nh/t to (i+1)·nh/t, that is, the matching columns
/// of the q, k AND v parts of W_qkv (column-parallel) and the matching rows of W_o (row-parallel).
struct AttentionShard {
    transformer::CausalSelfAttention<double> attn;
    std::vector<i64> columns;  ///< of W_qkv
};
inline std::vector<AttentionShard> shard_attention(const transformer::CausalSelfAttention<double>& attn, i64 t) {
    const i64 C = attn.c_proj->W.dim(0), w = C / t;  // w: columns per rank inside each of q, k and v
    Generator rng(0);
    std::vector<AttentionShard> shards;
    for (i64 i = 0; i < t; ++i) {
        AttentionShard s{{C, attn.n_head, rng}, {}};
        for (i64 part = 0; part < 3; ++part)
            for (i64 j = 0; j < w; ++j) s.columns.push_back(part * C + i * w + j);
        s.attn.n_head = attn.n_head / t;  // the heads stay whole (hs = C / nh), there are fewer of them
        s.attn.c_attn->W = attn.c_attn->W.take(s.columns, 1), s.attn.c_attn->b = attn.c_attn->b.take(s.columns);
        s.attn.c_proj->W = attn.c_proj->W.slice(i * w, (i + 1) * w), s.attn.c_proj->b = ArrD();
        shards.push_back(std::move(s));
    }
    return shards;
}
/// Heads do not see each other before W_o, so attention too needs one all-reduce forward and one back.
inline TensorParallelResult tp_attention(const transformer::CausalSelfAttention<double>& attn, const ArrD& x, const ArrD& dy, i64 t,
                                         CommLog* log = nullptr) {
    std::vector<AttentionShard> shards = shard_attention(attn, t);
    std::vector<ArrD> ys, dxs, dW2;
    ArrD dW1(attn.c_attn->W.shape()), db1(attn.c_attn->b.shape());
    for (auto& s : shards) ys.push_back(s.attn.forward(x));
    const ArrD y = ring_all_reduce(ys, log)[0] + attn.c_proj->b;
    for (auto& s : shards) {
        dxs.push_back(s.attn.backward(dy)), dW2.push_back(s.attn.c_proj->dW);
        for (std::size_t j = 0; j < s.columns.size(); ++j) {
            db1[s.columns[j]] = s.attn.c_attn->db[static_cast<i64>(j)];
            for (i64 row = 0; row < dW1.dim(0); ++row) dW1(row, s.columns[j]) = s.attn.c_attn->dW(row, j);
        }
    }
    return {y, ring_all_reduce(dxs, log)[0], dW1, db1, concat(dW2, 0), bias_grad(dy)};
}

// ================================================================ 6. pipeline parallelism

/// One piece of work of a stage: the forward ('F') or backward ('B') pass of micro-batch mb.
struct Op {
    char kind;
    i64 mb;
};
using Schedule = std::vector<std::vector<Op>>;  ///< for each stage, its work in order

/// GPipe: every stage runs ALL m forward passes, then all m backward passes.
inline Schedule schedule_gpipe(i64 p, i64 m) {
    std::vector<Op> ops;
    for (const char kind : {'F', 'B'})
        for (i64 i = 0; i < m; ++i) ops.push_back({kind, i});
    return Schedule(static_cast<std::size_t>(p), ops);
}
/// 1F1B (PipeDream-Flush, Megatron's default): stage s runs p-s-1 forward passes to warm up, then one
/// forward and one backward in turn, then the backward passes that are left. The idle time is the
/// same as GPipe's, but at most p-s micro-batches are in flight on stage s, instead of m.
inline Schedule schedule_1f1b(i64 p, i64 m) {
    Schedule out;
    for (i64 s = 0; s < p; ++s) {
        const i64 warm = std::min(p - s - 1, m);
        std::vector<Op> ops;
        for (i64 i = 0; i < warm; ++i) ops.push_back({'F', i});
        for (i64 i = 0; i < m - warm; ++i) ops.push_back({'F', warm + i}), ops.push_back({'B', i});
        for (i64 i = m - warm; i < m; ++i) ops.push_back({'B', i});
        out.push_back(ops);
    }
    return out;
}

struct TimedOp {
    i64 stage;
    Op op;
    double start, end;
};
struct Timeline {
    std::vector<TimedOp> ops;
    double makespan = 0;     ///< when the last one ends
    double bubble = 0;       ///< fraction of the time that the stages are idle
    std::vector<i64> stash;  ///< per stage: most micro-batches whose activations it holds at once
};
/// Run the lists of a schedule in time. F(s, i) needs F(s-1, i), the activations; B(s, i) needs F(s, i)
/// and B(s+1, i), the gradient.
inline Timeline simulate_schedule(const Schedule& schedule, double t_forward = 1, double t_backward = 2) {
    const i64 p = std::ssize(schedule);
    Timeline t;
    std::map<std::tuple<char, i64, i64>, double> done;  // (kind, stage, micro-batch) -> when it ended
    std::vector<double> free_at(static_cast<std::size_t>(p));
    std::vector<std::size_t> next(static_cast<std::size_t>(p));
    for (bool progress = true; progress;) {
        progress = false;
        for (i64 s = 0; s < p; ++s) {
            if (next[s] == schedule[s].size()) continue;
            const Op op = schedule[s][next[s]];
            std::vector<std::tuple<char, i64, i64>> needs;
            if (op.kind == 'F' && s > 0) needs = {{'F', s - 1, op.mb}};
            if (op.kind == 'B') needs = {{'F', s, op.mb}};
            if (op.kind == 'B' && s < p - 1) needs.push_back({'B', s + 1, op.mb});
            if (!std::all_of(needs.begin(), needs.end(), [&](const auto& n) { return done.contains(n); })) continue;
            double start = free_at[s];
            for (const auto& n : needs) start = std::max(start, done.at(n));
            const double end = start + (op.kind == 'F' ? t_forward : t_backward);
            done[{op.kind, s, op.mb}] = free_at[s] = end;
            t.ops.push_back({s, op, start, end});
            ++next[s];
            progress = true;
        }
    }
    double busy = 0;
    for (i64 s = 0; s < p; ++s) {
        if (next[s] < schedule[s].size()) throw std::runtime_error("deadlock: the schedule waits for itself");
        i64 now = 0, most = 0;
        for (const Op& op : schedule[s]) now += op.kind == 'F' ? 1 : -1, most = std::max(most, now);
        t.stash.push_back(most);
    }
    for (const TimedOp& o : t.ops) t.makespan = std::max(t.makespan, o.end), busy += o.end - o.start;
    t.bubble = 1 - busy / (static_cast<double>(p) * t.makespan);
    return t;
}

/// The first block of every stage, and the end: stage s owns blocks [edges[s], edges[s+1]).
inline std::vector<i64> stage_edges(i64 n_layer, i64 p) {
    std::vector<i64> edges;
    for (i64 s = 0; s <= p; ++s) edges.push_back(round_even(static_cast<double>(s * n_layer) / static_cast<double>(p)));
    return edges;
}

struct PipelineResult {
    ArrD grads;  ///< accumulated over the micro-batches, flat
    double loss;
};
/// Execute a schedule on the real GPT, in the order of its simulated timeline. Stage 0 also owns the
/// embeddings, stage p-1 the last LayerNorm, the head and the loss.
///
/// Every micro-batch gets its own copy of the model as a stash for its activations (the layers keep
/// them as members); all copies have the same weights.
inline PipelineResult run_pipeline(const Model& model, const ArrI& x, const ArrI& y, i64 p, i64 m, Schedule (*schedule)(i64, i64) = schedule_1f1b,
                                   CommLog* log = nullptr) {
    std::vector<TimedOp> ops = simulate_schedule(schedule(p, m)).ops;
    std::stable_sort(ops.begin(), ops.end(), [](const TimedOp& a, const TimedOp& b) {
        return std::pair(a.start, a.stage) < std::pair(b.start, b.stage);
    });
    const std::vector<i64> edges = stage_edges(model.config.n_layer, p);
    const auto xs = split_evenly(x, m), ys = split_evenly(y, m);
    std::vector<Model> stash(static_cast<std::size_t>(m), model);
    std::vector<ArrD> wire(static_cast<std::size_t>(m));  // for each micro-batch, the last tensor that one stage sent to another
    const auto send = [&](i64 from, i64 mb, ArrD message) {
        if (log) log->count(from, message);
        wire[mb] = std::move(message);
    };
    PipelineResult result{ArrD({stash[0].n_params()}), 0};
    for (const auto& [s, op, start, end] : ops) {
        Model& c = stash[op.mb];
        if (op.kind == 'F') {
            ArrD h = s == 0 ? c.wte.forward(xs[op.mb]) + c.wpe.forward(arange(x.dim(1))) : wire[op.mb];
            for (i64 b = edges[s]; b < edges[s + 1]; ++b) h = c.blocks[b].forward(h);
            if (s < p - 1) {
                send(s, op.mb, std::move(h));  // the activations, to the next stage
            } else {
                auto loss = transformer::cross_entropy(c.lm_head->forward(c.ln_f.forward(h)), ys[op.mb]);
                c.dlogits = loss.dlogits / static_cast<double>(m);  // the batch's loss is the mean of the m micro-losses
                result.loss += loss.value / static_cast<double>(m);
            }
        } else {
            ArrD dh = s == p - 1 ? c.ln_f.backward(c.lm_head->backward(c.dlogits)) : wire[op.mb];
            for (i64 b = edges[s + 1]; b-- > edges[s];) dh = c.blocks[b].backward(dh);
            if (s > 0) {
                send(s, op.mb, std::move(dh));  // the gradient, back to the stage before
            } else {
                c.wte.backward(dh);
                c.wpe.backward(sum(dh, 0));
            }
        }
    }
    for (Model& c : stash) result.grads += flat_grads(c.params());
    return result;
}

/// The timeline as text: one row per stage, F or B and the micro-batch, "." where the stage is idle.
inline std::vector<std::string> gantt_text(const Timeline& t, i64 p) {
    std::vector<std::string> rows;
    for (i64 s = 0; s < p; ++s) {
        std::vector<std::string> cells(static_cast<std::size_t>(round_even(t.makespan)), "  .");
        for (const TimedOp& o : t.ops)
            for (i64 k = round_even(o.start); o.stage == s && k < round_even(o.end); ++k) cells[k] = f(" {}{}", o.op.kind, o.op.mb);
        rows.push_back(f("    stage {} |", s) + join(cells, ""));
    }
    return rows;
}

}  // namespace distributed
