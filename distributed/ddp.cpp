/// Data parallelism with real processes on this computer, training the mini-GPT of
/// ../transformer/transformer_autograd.hpp. The processes talk through collectives.hpp.
///
///   (a) Manual DDP: every rank starts from DIFFERENT random weights, rank 0's are broadcast to all;
///       after the backward pass, all_reduce(gradient) / W for every parameter; AdamW. Checks that
///       all ranks hold identical weights, and that they equal one process trained on the
///       concatenated batch (in double).
///   (b) Bucketed DDP, what PyTorch's DistributedDataParallel does: gradients are collected in
///       buckets, and a second thread all-reduces a bucket as soon as it is full, WHILE the backward
///       pass goes on. A sampler gives each rank different data; `sync = false` skips the all-reduce
///       in the first micro-batches of a gradient accumulation. Checked against one process on the
///       union of all ranks' micro-batches.
///   (c) Sharded training, what PyTorch's FSDP does: each rank keeps 1/W of the parameters and of
///       Adam's state, gathers a block's weights right before it needs them, and gets its part of the
///       gradients by reduce-scatter. The same check.
///   (d) Throughput against the number of processes W (weak scaling: a fixed batch per rank), and how
///       long one all-reduce of the gradients takes.
///
///     ./run distributed/ddp                     starts 4 copies of itself for (a) to (c), then 1, 2, 4
///                                               and 8 copies for (d)
///     ./run distributed/ddp --parts b           just one part
/// or start the ranks by hand, each in its own terminal (rank 0 meets the others at the port):
///     ./run distributed/ddp --rank 0 --world 2 --port 29500
///     ./run distributed/ddp --rank 1 --world 2 --port 29500
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <thread>

#include "common/args.hpp"
#include "common/json.hpp"
#include "common/process.hpp"
#include "distributed/collectives.hpp"
#include "transformer/transformer_autograd.hpp"

using namespace lab;
using distributed::ProcessGroup;
using transformer::Batch;
using transformer::Corpus;
namespace ag = transformer_autograd;

namespace {

constexpr double TOL = 1e-10;  // for "equal to one process", in double
bool all_equal = true;         // the result of the checks, which rank 0 makes

/// Only rank 0 speaks.
template <class... A> void say(const ProcessGroup& g, std::string_view text, const A&... a) {
    if (g.rank != 0) return;
    print(text, a...);
    std::fflush(stdout);
}

// ---------------------------------------------------------------- models and data

/// The numbers are drawn as float for every R, so that a seed means the same weights in both formats.
template <class R> std::unique_ptr<ag::GPT<R>> make_model(const transformer::Config& c, u64 seed) {
    manual_seed(seed);
    const ag::GPT<float> drawn(c);
    auto model = std::make_unique<ag::GPT<R>>(c);
    const auto from = drawn.parameters();
    auto to = model->parameters();
    for (std::size_t k = 0; k < to.size(); ++k) to[k].value() = from[k].value().template as<R>();
    return model;
}
template <class R> AdamW<R> make_optimizer(std::vector<Tensor<R>> params) { return AdamW<R>(std::move(params), 3e-3, 0.1, 0.9, 0.95); }

template <class R> Array<R> flat_params(const Module<R>& model) {
    std::vector<Array<R>> parts;
    for (const Tensor<R>& p : model.parameters()) parts.push_back(p.value().flatten());
    return concat(parts);
}
/// max |rank r's numbers - rank 0's numbers| over all ranks.
template <class R> double spread(ProcessGroup& g, const Array<R>& mine) {
    const Array<R> all = g.all_gather(mine).reshape({g.world, mine.size()});
    double worst = 0;
    for (int r = 1; r < g.world; ++r) worst = worse(worst, max_abs_diff(all.row(r), all.row(0)));
    return worst;
}

/// The same sequence of batches on every rank: the same seed.
std::vector<Batch> global_batches(const Corpus& corpus, i64 steps, i64 B, i64 T) {
    TorchRng rng(0);
    std::vector<Batch> out;
    for (i64 i = 0; i < steps; ++i) out.push_back(ag::random_batch(corpus.data, B, T, rng));
    return out;
}
/// Rank r's slice of a batch: 1/W of the rows.
Batch slice_for(const ProcessGroup& g, const Batch& b) {
    const i64 n = b.x.dim(0) / g.world;
    return {b.x.slice(g.rank * n, (g.rank + 1) * n), b.y.slice(g.rank * n, (g.rank + 1) * n)};
}

/// One process, the full batch every step: what all the parts below must reproduce.
ArrD train_alone(const transformer::Config& c, const std::vector<Batch>& batches) {
    const auto model = make_model<double>(c, 1000);
    AdamW<double> opt = make_optimizer(model->parameters());
    for (const Batch& b : batches) {
        opt.zero_grad();
        model->loss(b.x, b.y).backward();
        opt.step();
    }
    return flat_params(*model);
}
/// The verdict on rank 0: the replicas are identical (`apart` is 0), and equal to one process up to rounding.
double compare(const ArrD& mine, const ArrD& alone, double apart = 0) {
    const double diff = max_abs_diff(mine, alone);
    if (!(diff < TOL) || apart != 0) all_equal = false;  // both are true for NaN
    return diff;
}

// ---------------------------------------------------------------- (a) manual data parallelism

void manual_ddp(ProcessGroup& g, const Corpus& corpus, const transformer::Config& c) {
    constexpr i64 steps = 5, local_batch = 4;
    const auto model = make_model<double>(c, static_cast<u64>(1000 + g.rank));  // different on every rank, on purpose
    const double before = spread(g, flat_params(*model));
    for (Tensor<double>& p : model->parameters()) g.broadcast(p.value());  // everyone starts from rank 0's weights
    const double after = spread(g, flat_params(*model));
    say(g, "(a) manual DDP, W = {}, double, {} AdamW steps, {} sequences per rank", g.world, steps, local_batch);
    say(g, "    weights differ across ranks before broadcast: max |Δ| = {:.2f}; after: {:.1e}", before, after);
    AdamW<double> opt = make_optimizer(model->parameters());
    const std::vector<Batch> batches = global_batches(corpus, steps, g.world * local_batch, c.block_size);
    double seconds = 0;
    for (const Batch& b : batches) {
        const Batch mine = slice_for(g, b);
        opt.zero_grad();
        model->loss(mine.x, mine.y).backward();
        const double t0 = now();
        for (Tensor<double>& p : model->parameters()) {
            g.all_reduce(p.grad());
            p.grad() /= g.world;  // the sum of the ranks' means / W = the mean over the whole batch
        }
        seconds += now() - t0;
        opt.step();
    }
    const ArrD mine = flat_params(*model);
    const double apart = spread(g, mine);
    if (g.rank != 0) return;
    const double diff = compare(mine, train_alone(c, batches), apart);
    say(g, "    after training: ranks differ by {:.1e}; rank 0 vs ONE process on the concatenated batch: {:.1e}", apart, diff);
    say(g, "    {} all-reduce calls per step, {:.1f} ms of communication per step on rank 0\n", model->parameters().size(), seconds / steps * 1e3);
}

// ---------------------------------------------------------------- (b) buckets that travel during the backward pass

/// Data parallelism with the communication hidden behind the backward pass.
///
/// The parameters are put into buckets in reverse order, because the backward pass finishes the
/// gradients of the last layer first. When a gradient is ready, its hook copies it into its bucket;
/// when a bucket is full, a second thread all-reduces it while this thread goes on with the backward
/// pass of earlier layers. At the end there is little left to wait for.
template <class R> class BucketedDDP {
  public:
    BucketedDDP(const std::vector<Tensor<R>>& params, ProcessGroup& g, double bucket_mb) : g_(g) {
        for (Tensor<R> p : params) g.broadcast(p.value());  // all replicas start equal
        i64 numbers = 0;
        for (auto p = params.rbegin(); p != params.rend(); ++p) {
            if (numbers == 0) buckets_.emplace_back();
            buckets_.back().members.push_back({*p, numbers});
            numbers += p->size();
            const bool full = static_cast<double>(numbers) * sizeof(R) >= bucket_mb * 1024 * 1024;
            if (full || p + 1 == params.rend()) buckets_.back().flat = Array<R>({numbers}), numbers = 0;
        }
        for (Bucket& b : buckets_) {
            b.missing = b.members.size();
            for (auto& [p, at] : b.members)
                p.on_grad([this, &b, at = at](Array<R>& grad) {
                    if (!sync) return;  // the gradient stays in place, and the next backward pass adds to it
                    std::copy(grad.begin(), grad.end(), b.flat.begin() + at);
                    const std::lock_guard lock(m_);
                    if (--b.missing == 0) wake_.notify_all();
                });
        }
        sender_ = std::thread([this] { send_buckets(); });
    }
    ~BucketedDDP() {
        for (Bucket& b : buckets_)
            for (auto& [p, at] : b.members) p.on_grad(nullptr);
        {
            const std::lock_guard lock(m_);
            stop_ = true;
        }
        wake_.notify_all();
        sender_.join();
    }
    BucketedDDP(const BucketedDDP&) = delete;
    BucketedDDP& operator=(const BucketedDDP&) = delete;

    /// Set it to false for the first micro-batches of a gradient accumulation (no_sync() in PyTorch):
    /// one all-reduce of the accumulated sum is enough.
    bool sync = true;

    /// After backward(): wait for the last bucket and put the averages where the optimizer looks.
    /// Returns how many buckets had already come back.
    std::size_t finish() {
        std::unique_lock lock(m_);
        const std::size_t early = done_;
        for (const Bucket& b : buckets_)
            if (b.missing > 0) throw std::logic_error("a parameter got no gradient, so its bucket would never leave (in PyTorch: find_unused_parameters)");
        wake_.wait(lock, [&] { return done_ == buckets_.size() || error_; });
        if (error_) std::rethrow_exception(error_);
        for (Bucket& b : buckets_) {
            for (auto& [p, at] : b.members) std::copy_n(b.flat.begin() + at, p.size(), p.grad().begin());
            b.missing = b.members.size();
        }
        done_ = 0;
        return early;
    }
    std::vector<i64> bucket_bytes() const {
        std::vector<i64> out;
        for (const Bucket& b : buckets_) out.push_back(b.flat.size() * static_cast<i64>(sizeof(R)));
        return out;
    }

  private:
    struct Bucket {
        std::vector<std::pair<Tensor<R>, i64>> members;  // parameters, and where each one starts in `flat`
        Array<R> flat;
        std::size_t missing = 0;  // gradients that have not arrived yet
    };
    /// The second thread. The buckets leave in the same order on every rank, because collectives must
    /// match: a full bucket waits for the ones before it.
    void send_buckets() {
        std::unique_lock lock(m_);
        for (;;) {
            wake_.wait(lock, [&] { return stop_ || (done_ < buckets_.size() && buckets_[done_].missing == 0); });
            if (stop_) return;
            Bucket& b = buckets_[done_];
            lock.unlock();
            try {
                g_.all_reduce(b.flat);
                b.flat /= static_cast<R>(g_.world);
            } catch (const std::exception&) {
                lock.lock();
                error_ = std::current_exception();
                wake_.notify_all();
                return;
            }
            lock.lock();
            ++done_;
            wake_.notify_all();
        }
    }

    ProcessGroup& g_;
    std::deque<Bucket> buckets_;  // a deque: the hooks keep references to the buckets
    std::mutex m_;                // protects missing, done_, stop_ and error_
    std::condition_variable wake_;
    std::size_t done_ = 0;        // buckets that have come back in this step
    bool stop_ = false;
    std::exception_ptr error_;
    std::thread sender_;
};

/// Which windows of the text rank r trains on: everybody shuffles all of them with the same seed and
/// takes every W-th. (PyTorch's DistributedSampler. For another epoch, use another seed on all ranks.)
std::vector<i64> sample_for_rank(i64 n_windows, int rank, int world, u64 seed = 0) {
    const std::vector<i64> order = TorchRng(seed).randperm(n_windows);
    std::vector<i64> mine;
    for (i64 i = rank; i < n_windows / world * world; i += world) mine.push_back(order[i]);
    return mine;
}

void bucketed_ddp(ProcessGroup& g, const Corpus& corpus, const transformer::Config& c) {
    constexpr i64 steps = 4, micro_batch = 2, accumulation = 2, per_step = micro_batch * accumulation;
    const i64 n_windows = std::ssize(corpus.data) - c.block_size - 1;
    const auto model = make_model<double>(c, static_cast<u64>(1000 + g.rank));
    BucketedDDP<double> ddp(model->parameters(), g, 0.1);  // small buckets, so that this small model has several
    const double start = spread(g, flat_params(*model));
    AdamW<double> opt = make_optimizer(model->parameters());
    const std::vector<i64> windows = sample_for_rank(n_windows, g.rank, g.world);
    std::size_t early = 0;
    for (i64 step = 0; step < steps; ++step) {
        opt.zero_grad();
        for (i64 k = 0; k < accumulation; ++k) {
            const auto first = windows.begin() + step * per_step + k * micro_batch;
            const Batch b = transformer::windows(corpus.data, {first, first + micro_batch}, c.block_size);
            ddp.sync = k == accumulation - 1;  // only the last backward pass sends the accumulated gradients
            (model->loss(b.x, b.y) / static_cast<double>(accumulation)).backward();
        }
        early = ddp.finish();
        opt.step();
    }
    const ArrD mine = flat_params(*model);
    const double apart = spread(g, mine);
    if (g.rank != 0) return;
    std::vector<Batch> batches;  // what all ranks together saw in each step
    for (i64 step = 0; step < steps; ++step) {
        std::vector<i64> all;
        for (int r = 0; r < g.world; ++r) {
            const std::vector<i64> w = sample_for_rank(n_windows, r, g.world);
            all.insert(all.end(), w.begin() + step * per_step, w.begin() + (step + 1) * per_step);
        }
        batches.push_back(transformer::windows(corpus.data, all, c.block_size));
    }
    const double diff = compare(mine, train_alone(c, batches), apart);
    std::vector<std::string> kb;
    for (const i64 b : ddp.bucket_bytes()) kb.push_back(f("{:.0f}", static_cast<double>(b) / 1e3));
    say(g, "(b) bucketed DDP, W = {}: the sampler gives each rank {} of the {} windows;", g.world, windows.size(), n_windows);
    say(g, "    {} micro-batches of {} per step (only the last one sends), global batch = {}·{}·{} = {} sequences", accumulation, micro_batch,
        g.world, accumulation, micro_batch, g.world * per_step);
    say(g, "    weights identical after the start (rank 0's are broadcast): {:.1e}; after {} steps: {:.1e}", start, steps, apart);
    say(g, "    rank 0 vs ONE process on the union of all ranks' micro-batches: {:.1e}", diff);
    say(g, "    gradient buckets (0.1 MB or a little more): {} buckets of {} kB;", kb.size(), join(kb, ", "));
    say(g, "    each one is all-reduced as soon as it is full, while the backward pass goes on:");
    say(g, "    in the last step, {} of the {} came back before it ended\n", early, kb.size());
}

// ---------------------------------------------------------------- (c) sharded parameters and optimizer state

/// Does nothing to the numbers, but calls fn when the backward pass arrives at this point.
template <class R> Tensor<R> when_backward_arrives(const Tensor<R>& x, std::function<void()> fn) {
    const auto n = x.node();
    return Tensor<R>(x.value(), "hook", {x}, [n, fn](const Array<R>& g) {
        fn();
        n->add_grad(g);
    });
}

/// A GPT whose weights live on W ranks (FSDP, fully sharded data parallel, is ZeRO stage 3).
///
/// Each unit (a block; or the "root": embeddings, last LayerNorm, head) is one flat vector, padded and
/// cut into W shards, and rank r keeps shard r. The model's own tensors are empty most of the time: a
/// unit's weights are gathered right before use and freed right after, in the forward and again in
/// the backward pass. The optimizer sees only this rank's shards.
template <class R> class ShardedGPT {
  public:
    ShardedGPT(ag::GPT<R>& model, ProcessGroup& g) : model_(model), g_(g), units_(model.blocks.size() + 1) {
        std::vector<Array<R>> flat(units_.size());
        for (const auto& [name, p] : model.named_parameters()) {
            const bool in_block = name.starts_with("h.");  // "h.1.mlp.c_fc.W" belongs to block 1
            Unit& u = units_[in_block ? static_cast<std::size_t>(std::stoi(name.substr(2))) + 1 : 0];
            u.members.push_back({p, p.shape()});
            u.size += p.size();
        }
        for (Unit& u : units_) {
            const i64 n = (u.size + g.world - 1) / g.world;
            u.shard = parameter(flatten(u, n * g.world, values).slice(g.rank * n, (g.rank + 1) * n));
            free_weights(u);
        }
    }
    /// What this rank owns: hand it to the optimizer.
    std::vector<Tensor<R>> shards() const {
        std::vector<Tensor<R>> out;
        for (const Unit& u : units_) out.push_back(u.shard);
        return out;
    }
    /// Forward and backward pass. Afterwards every shard has its gradient, averaged over the ranks.
    void forward_backward(const ArrI& idx, const ArrI& targets) {
        gather(units_[0]);
        Tensor<R> x = model_.wte(idx) + model_.wpe(arange(idx.dim(1)));
        for (std::size_t i = 0; i < model_.blocks.size(); ++i) {
            Unit& u = units_[i + 1];
            x = when_backward_arrives(x, [this, &u] { scatter_grads(u); });  // here the block's backward pass is over
            gather(u);
            x = model_.blocks[i](x);
            free_weights(u);
            x = when_backward_arrives(x, [this, &u] { gather(u); });  // here it begins, and needs the weights again
        }
        const Tensor<R> loss = cross_entropy((*model_.lm_head)((*model_.ln_f)(x)), targets);
        loss.backward();
        scatter_grads(units_[0]);
    }
    /// Fill the model with its whole weights again (to look at them).
    void gather_all() {
        for (Unit& u : units_) gather(u);
    }
    i64 most_in_memory = 0;  ///< parameters on this rank at the same time: its shards + gathered units

  private:
    struct Unit {
        std::vector<std::pair<Tensor<R>, Shape>> members;
        i64 size = 0;
        Tensor<R> shard;
    };
    static const Array<R>& values(const Tensor<R>& p) { return p.value(); }
    static const Array<R>& grads(const Tensor<R>& p) { return p.grad(); }
    /// The values (or gradients) of a unit, one after the other, padded with zeros.
    static Array<R> flatten(const Unit& u, i64 length, const Array<R>& (*part)(const Tensor<R>&)) {
        Array<R> flat({length});
        auto at = flat.begin();
        for (const auto& [p, shape] : u.members) at = std::copy(part(p).begin(), part(p).end(), at);
        return flat;
    }
    void gather(Unit& u) {
        const Array<R> flat = g_.all_gather(u.shard.value());
        i64 at = 0;
        for (auto& [p, shape] : u.members) p.value() = flat.slice(at, at + count(shape)).reshape(shape), at += count(shape);
        i64 held = 0;
        for (const Unit& v : units_) held += v.members[0].first.value().empty() ? v.shard.size() : v.shard.size() * g_.world;
        most_in_memory = std::max(most_in_memory, held);
    }
    static void free_weights(Unit& u) {
        for (auto& [p, shape] : u.members) p.value() = Array<R>();
    }
    /// Give away this rank's gradient of the unit, and keep the average of everybody's for its shard.
    void scatter_grads(Unit& u) {
        u.shard.grad() = g_.reduce_scatter(flatten(u, u.shard.size() * g_.world, grads)) / static_cast<R>(g_.world);
        for (auto& [p, shape] : u.members) p.zero_grad();
        free_weights(u);
    }

    ag::GPT<R>& model_;
    ProcessGroup& g_;
    std::vector<Unit> units_;  // the root, then one per block
};

/// AdamW that can say how many numbers it remembers.
template <class R> class CountingAdamW : public AdamW<R> {
  public:
    using AdamW<R>::AdamW;
    i64 state_size() const {
        i64 n = 0;
        for (const auto& s : this->state_) n += s.m.size() + s.v.size();
        return n;
    }
};

void sharded(ProcessGroup& g, const Corpus& corpus, const transformer::Config& c) {
    constexpr i64 steps = 5, local_batch = 4;
    const auto model = make_model<double>(c, 1000);  // each rank keeps a part of what it draws, so the same seed everywhere
    const i64 total = model->n_params();
    ShardedGPT<double> fsdp(*model, g);
    CountingAdamW<double> opt(fsdp.shards(), 3e-3, 0.1, 0.9, 0.95);
    const std::vector<Batch> batches = global_batches(corpus, steps, g.world * local_batch, c.block_size);
    for (const Batch& b : batches) {
        const Batch mine = slice_for(g, b);
        opt.zero_grad();
        fsdp.forward_backward(mine.x, mine.y);
        opt.step();  // each rank updates only its own shards
    }
    ArrD local({1});
    for (const Tensor<double>& s : fsdp.shards()) local[0] += static_cast<double>(s.size());
    const i64 most = fsdp.most_in_memory;
    fsdp.gather_all();
    std::vector<std::string> sizes;
    for (const double n : g.all_gather(local)) sizes.push_back(f("{:,.0f}", n));
    if (g.rank != 0) return;
    const double diff = compare(flat_params(*model), train_alone(c, batches));
    say(g, "(c) FSDP: one unit per block + root, sharded over W = {}", g.world);
    say(g, "    parameters per rank: {} of {:,} ({:.0%})", join(sizes, ", "), total, local[0] / static_cast<double>(total));
    say(g, "    Adam m+v per rank: {:,} numbers (vs {:,} unsharded)", opt.state_size(), 2 * total);
    say(g, "    most parameters in memory at once: {:,} (own shards + the whole root + one block)", most);
    say(g, "    after {} steps, gathered params vs ONE process on the full batch: {:.1e}\n", steps, diff);
}

// ---------------------------------------------------------------- (d) throughput

/// Weak scaling. Two runs in the same W processes. First each process trains ALONE (no communication:
/// this shows how W processes slow each other down by sharing cores, caches and memory bandwidth),
/// then with DDP. The gap between the two is the price of the all-reduce. Timings drift, so the two
/// take turns, and the best round counts.
Json throughput(ProcessGroup& g, const Corpus& corpus, i64 rounds) {
    constexpr i64 steps = 10, warmup = 2, local_batch = 16;
    const transformer::Config c{.vocab_size = corpus.vocab.size(), .n_layer = 4, .n_head = 4, .d_model = 128, .block_size = 64};
    const auto seconds = [&](ag::GPT<float>& model, BucketedDDP<float>* ddp) {
        AdamW<float> opt = make_optimizer(model.parameters());
        TorchRng rng(static_cast<u64>(g.rank));
        double t0 = 0;
        for (i64 i = 0; i < warmup + steps; ++i) {
            if (i == warmup) g.barrier(), t0 = now();
            const Batch b = ag::random_batch(corpus.data, local_batch, c.block_size, rng);
            opt.zero_grad();
            model.loss(b.x, b.y).backward();
            if (ddp) ddp->finish();
            opt.step();
        }
        g.barrier();
        return now() - t0;
    };
    const auto alone = make_model<float>(c, 0), model = make_model<float>(c, 0);
    BucketedDDP<float> ddp(model->parameters(), g, 1);
    ArrF grads({model->n_params()});  // as many numbers as there are gradients
    const auto one_all_reduce = [&] {
        g.barrier();
        const double t0 = now();
        for (int i = 0; i < 10; ++i) g.all_reduce(grads);
        return (now() - t0) / 10;
    };
    double t_alone = 1e9, t_ddp = 1e9, t_reduce = 1e9;
    for (i64 round = 0; round < rounds; ++round) {
        t_alone = std::min(t_alone, seconds(*alone, nullptr));
        t_ddp = std::min(t_ddp, seconds(*model, &ddp));
        t_reduce = std::min(t_reduce, one_all_reduce());
    }
    const double tokens = static_cast<double>(g.world * local_batch * c.block_size * steps);
    return Json::object({{"W", g.world},
                         {"tokens_per_s", tokens / t_ddp},
                         {"alone_tokens_per_s", tokens / t_alone},
                         {"step_ms", t_ddp / steps * 1e3},
                         {"alone_step_ms", t_alone / steps * 1e3},
                         {"allreduce_ms", t_reduce * 1e3},
                         {"params", grads.size()},
                         {"grad_mb", static_cast<double>(grads.size()) * 4 / 1e6},
                         {"local_batch", local_batch},
                         {"T", c.block_size}});
}

void print_throughput(const Json& rows, i64 threads) {
    struct Row {
        double W, alone, ddp, alone_ms, ddp_ms, reduce_ms;  // tokens/s, then milliseconds
    };
    std::vector<Row> table;
    for (const Json& r : rows.items()) {
        const auto num = [&](const char* key) { return r[key].number(); };
        table.push_back({num("W"), num("alone_tokens_per_s"), num("tokens_per_s"), num("alone_step_ms"), num("step_ms"), num("allreduce_ms")});
    }
    const double one = table[0].alone / table[0].W;  // a process that has the machine for itself
    const Json& setup = rows[0];
    print("(d) Throughput, weak scaling: {} sequences x {} tokens per rank per step,", setup["local_batch"].integer(), setup["T"].integer());
    print("    GPT with {:,} params ({:.1f} MB of fp32 gradients), {} threads per process, DDP", setup["params"].integer(), setup["grad_mb"].number(), threads);
    print("    {:>3s} {:>15s} {:>11s} {:>13s} {:>20s} {:>18s}",
          "W", "no comm: tok/s", "DDP: tok/s", "DDP speed-up", "step alone/DDP (ms)", "1 all-reduce (ms)");
    for (const Row& r : table)
        print("    {:3.0f} {:15,.0f} {:11,.0f} {:12.2f}x {:11.1f} / {:5.1f} {:18.2f}", r.W, r.alone, r.ddp, r.ddp / one, r.alone_ms, r.ddp_ms, r.reduce_ms);
    const Row& last = table.back();
    print("\n    At W = {:.0f}: W processes that never talk already run {:.0%} as fast per process as one alone", last.W, last.alone / (last.W * one));
    print("    (they share cores, caches and memory bandwidth); DDP then costs another {:.0%}, {:.1f} ms per step:", 1 - last.ddp / last.alone, last.ddp_ms - last.alone_ms);
    print("    one all-reduce takes {:.1f} ms (a part is hidden behind the backward pass), and now every step", last.reduce_ms);
    print("    waits for the slowest process.");
}

// ---------------------------------------------------------------- one rank, and the launcher

struct Options {
    int rank = -1, world = 4, port = 0;
    std::string parts = "abcd", row_file;
    i64 threads = 2, rounds = 3;
    double timeout = 120;
    bool verify = false;
};

int be_a_rank(const Options& o) {
    set_num_threads(static_cast<int>(o.threads));
    const Corpus corpus = transformer::load_text();
    const transformer::Config small{.vocab_size = corpus.vocab.size()};  // the default size of ../transformer/
    ProcessGroup g(o.rank, o.world, o.port, o.timeout, o.verify);
    if (contains(o.parts, "a")) manual_ddp(g, corpus, small);
    if (contains(o.parts, "b")) bucketed_ddp(g, corpus, small);
    if (contains(o.parts, "c")) sharded(g, corpus, small);
    if (contains(o.parts, "d")) {
        const Json r = throughput(g, corpus, o.rounds);
        if (o.row_file.empty()) {
            say(g, "(d) W = {}: DDP {:,.0f} tokens/s ({:.1f} ms per step; {:,.0f} tokens/s without communication);", g.world, r["tokens_per_s"].number(),
                r["step_ms"].number(), r["alone_tokens_per_s"].number());
            say(g, "    one all-reduce of {:.1f} MB: {:.2f} ms", r["grad_mb"].number(), r["allreduce_ms"].number());
        } else if (g.rank == 0) {
            write_file(o.row_file, r.dump());
        }
    }
    g.barrier();
    return all_equal ? 0 : 1;
}

/// Start W copies of this program, one per rank, and wait until all are done.
bool launch(int world, const std::string& parts, const Options& o) {
    const std::string port = std::to_string(distributed::free_port());
    std::vector<Child> ranks;
    for (int r = 0; r < world; ++r) {
        std::vector<std::string> command = {self_path(), "--rank", std::to_string(r), "--world", std::to_string(world), "--port", port,
                                            "--parts", parts, "--threads", std::to_string(o.threads), "--rounds", std::to_string(o.rounds),
                                            "--timeout", f("{:g}", o.timeout)};
        if (parts == "d") command.insert(command.end(), {"--row-file", o.row_file});
        if (o.verify) command.push_back("--verify");
        ranks.emplace_back(command);
    }
    bool ok = true;
    for (Child& c : ranks) ok &= c.wait() == 0;
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Data-parallel training with real processes.");
    Options o;
    o.world = static_cast<int>(args.integer("--world", o.world, "number of processes for parts a to c"));
    const std::vector<i64> worlds = args.integers("--speed-worlds", {1, 2, 4, 8}, "numbers of processes for part d");
    o.threads = args.integer("--threads", o.threads, "per process");
    o.rounds = std::max<i64>(1, args.integer("--rounds", o.rounds, "part d: every time is the best of this many"));
    o.parts = args.str("--parts", o.parts, "which parts to run");
    o.timeout = args.real("--timeout", o.timeout, "seconds that a rank waits for another one before it gives up");
    o.verify = args.flag("--verify", "check before every collective that all ranks call the same one");
    o.rank = static_cast<int>(args.integer("--rank", o.rank, "be this rank, instead of starting all of them"));
    o.port = static_cast<int>(args.integer("--port", 29500, "where rank 0 waits for the others"));
    o.row_file = args.str("--row-file", "", "used by the launcher: where rank 0 leaves the result of part d");
    args.done();
    try {
        if (o.rank >= 0) return be_a_rank(o);

        const double t0 = now();
        const std::string checks = replace_all(o.parts, "d", "");
        if (!checks.empty()) {
            print("Starting {} processes on this computer ({} threads each)\n", o.world, o.threads);
            if (!launch(o.world, checks, o)) throw std::runtime_error("a rank failed, or the ranks do not agree with one process");
        }
        if (contains(o.parts, "d")) {
            const std::string result = repo_path("distributed/out/ddp_scaling.json");
            o.row_file = repo_path("distributed/out/ddp_row.json");
            Json rows = Json::array();
            for (const i64 W : worlds) {
                if (!launch(static_cast<int>(W), "d", o)) throw std::runtime_error("a rank failed");
                rows.push_back(Json::parse(read_file(o.row_file)));
            }
            std::filesystem::remove(o.row_file);
            print_throughput(rows, o.threads);
            write_file(result, Json::object({{"threads", o.threads}, {"rows", rows}}).pretty());
            print("    saved {}", shown_path(result));
        }
        print("\nTotal {:.1f} s", now() - t0);
    } catch (const std::exception& e) {
        eprint("{}", e.what());
        return 1;
    }
}
