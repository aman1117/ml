#pragma once
/// @file
/// Batched generation for the mini-GPT: why a server batches, and how.
///
/// One request at a time, a decode step reads ALL the weights to produce ONE token. A batch of B
/// requests reads the weights once for B tokens. This file builds the three ways to do it:
///
///   1. STATIC (padded) batching: left-pad B prompts to the same length, run ONE masked forward
///      pass (the attention mask hides the pads, every row has its own positions 0..L_i-1), then
///      decode all rows together until the LONGEST is done. serving_check.cpp proves it equal to
///      one-at-a-time generation (../transformer/generate.hpp).
///   2. A PAGED KV cache (PagedAttention, Kwon et al. 2023): one pool of fixed-size blocks, a free
///      list, and a block table per sequence that maps token positions to physical blocks. Memory
///      is allocated as tokens arrive and freed the moment a request ends. Attention reads K and
///      V in place, through the table.
///   3. CONTINUOUS (iteration-level) batching (Orca, Yu et al. 2022): the scheduler runs one decode
///      step for every running request, then immediately admits waiting requests into the free
///      slots and blocks, instead of waiting for the whole batch to finish. Linear layers run on
///      all tokens at once; only attention is per sequence (Orca's "selective batching").
///
/// Then it replays a trace of random arrivals through static and continuous batching on the real
/// model and measures throughput, TTFT (time to first token), TPOT (time per output token), latency
/// percentiles and KV-cache memory.
///
/// Our model only learned the positions 0..31, so (exactly like generate.hpp) when a sequence's
/// window is full we keep its last 16 tokens, prefill them again and go on.

#include <atomic>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <unordered_map>

#include "serving/common.hpp"

namespace serving {

constexpr i64 ceil_div(i64 a, i64 b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------- one generation request

struct Request {
    std::vector<i64> prompt;
    i64 max_tokens = 1;
    double temperature = 0.8;
    i64 top_k = 0;                            ///< 0 keeps every token
    std::optional<u64> seed = {};             ///< none: a different answer each time
    std::vector<std::vector<i64>> stop = {};  ///< end as soon as the output ends with one of these
    double arrival = 0;
    i64 rid = next_id();

    // Filled in while it runs.
    std::vector<i64> ids = prompt;   ///< prompt + generated: the whole history
    std::vector<i64> out = {};       ///< generated only
    i64 window_start = 0;            ///< the KV cache holds ids[window_start .. end-1): all but the newest token
    i64 cached = 0;                  ///< how many tokens that is
    std::string finish_reason = {};  ///< "" while it runs, then "stop", "length", or why it was aborted
    i64 n_preempted = 0, order = 0;
    bool fresh = false;                                 ///< admitted in this very step
    std::optional<double> t_first = {}, t_finish = {};  // set by whoever runs the engine
    std::vector<double> token_times = {};
    /// Its own random numbers: the answer must not depend on who else is in the batch.
    Generator rng{seed ? *seed : std::random_device{}()};

    bool done() const { return !finish_reason.empty(); }
    void emit(i64 token) {
        out.push_back(token);
        ids.push_back(token);
        for (const std::vector<i64>& s : stop)
            if (out.size() >= s.size() && std::equal(s.begin(), s.end(), out.end() - static_cast<i64>(s.size())))
                finish_reason = "stop";
        if (!done() && static_cast<i64>(out.size()) >= max_tokens) finish_reason = "length";
    }
    /// The newest n tokens of the history, or all of them if there are fewer.
    std::vector<i64> last(i64 n) const {
        return {ids.end() - std::min<i64>(n, static_cast<i64>(ids.size())), ids.end()};
    }

    static i64 next_id() {
        static std::atomic<i64> n{0};
        return n++;
    }
};
/// Schedulers work on requests that somebody else owns and keeps alive until they are done.
using Batch = std::vector<Request*>;
inline Batch pointers(std::vector<Request>& requests) {
    Batch b;
    for (Request& r : requests) b.push_back(&r);
    return b;
}

// ---------------------------------------------------------------- 1. static batching

/// Token embedding + position embedding, one row per token: (n, C).
template <class R>
Array<R> embed(const GPT<R>& model, const std::vector<i64>& tokens, const std::vector<i64>& positions) {
    return model.wte.weight.take(tokens) + model.wpe.weight.take(positions);
}
/// softmax(q Kᵀ · scale, masked) V for many queries at once.   q: (B, nh, tq, hs)   K, V: (B, nh, tk, hs)
/// mask: (B, tq, tk), 1 where query token i may see key j. Every head uses the same mask.
template <class R>
Array<R> attend(const Array<R>& q, const Array<R>& K, const Array<R>& V, const Mask& mask, double scale) {
    Array<R> scores = matmul(q, K.swapaxes(-1, -2)) * static_cast<R>(scale);
    const i64 B = q.dim(0), nh = q.dim(1), cells = mask.size() / B;
    R* s = scores.data();
    for (i64 b = 0; b < B; ++b)
        for (i64 h = 0; h < nh; ++h, s += cells)
            for (i64 c = 0; c < cells; ++c)
                if (!mask[b * cells + c]) s[c] = -std::numeric_limits<R>::infinity();
    return matmul(softmax(scores), V);
}

/// K, V per layer as rectangles (B, nh, T, hs), allocated once for the whole batch. `width` columns
/// are in use. Row b has length[b] real tokens in the LAST used columns; the columns before them are
/// padding. The next token of row b gets position length[b].
template <class R>
struct PaddedCache {
    std::vector<Array<R>> k, v;
    i64 width = 0;
    std::vector<i64> length;

    /// Copy the first n columns of row `from` of `part` into row b, starting at `column`.
    static void put(Array<R>& whole, i64 b, i64 column, const Array<R>& part, i64 from, i64 n) {
        for (i64 h = 0; h < whole.dim(1); ++h)
            std::copy_n(&part(from, h, 0, 0), n * whole.dim(3), &whole(b, h, column, 0));
    }
};
template <class R>
struct PaddedPrefill {
    Array<R> logits;  ///< (B, V) for the token after each prompt
    PaddedCache<R> cache;
};

/// ONE forward pass over B prompts of different lengths, padded on the left:
///
///     row 0:  ·  ·  T  h  e        real: 0 0 1 1 1   positions: 0 0 0 1 2
///     row 1:  T  h  e     k        real: 1 1 1 1 1   positions: 0 1 2 3 4
///
/// Left padding puts the LAST token of every prompt into the last column, so the next-token logits
/// of all rows are those of the last column.
template <class R>
PaddedPrefill<R> padded_prefill(GPT<R>& model, const std::vector<std::vector<i64>>& prompts) {
    const i64 B = static_cast<i64>(prompts.size()), C = model.config.d_model;
    PaddedPrefill<R> out;
    PaddedCache<R>& cache = out.cache;
    for (const auto& p : prompts) cache.length.push_back(static_cast<i64>(p.size()));
    const i64 W = cache.width = *std::max_element(cache.length.begin(), cache.length.end());
    std::vector<i64> tokens(static_cast<std::size_t>(B * W)), positions(tokens.size());
    Mask mask({B, W, W});
    for (i64 b = 0; b < B; ++b) {
        const i64 pads = W - cache.length[b];
        for (i64 j = pads; j < W; ++j) tokens[b * W + j] = prompts[b][j - pads], positions[b * W + j] = j - pads;
        // Query i may see key j if j <= i (causal) AND j is a real token. A pad query sees only itself:
        // then its softmax row is never all -inf (no NaN), and no real token ever reads its output.
        for (i64 i = 0; i < W; ++i)
            for (i64 j = 0; j <= i; ++j) mask(b, i, j) = j >= pads || j == i;
    }
    Array<R> x = embed(model, tokens, positions).reshape({B, W, C});
    for (Block<R>& blk : model.blocks) {
        CausalSelfAttention<R>& a = blk.attn;
        a.project(blk.ln_1.forward(x));  // q, k, v: (B, nh, W, hs)
        x += a.c_proj->forward(a.merge_heads(attend(a.q, a.k, a.v, mask, a.scale)));
        x += blk.mlp.forward(blk.ln_2.forward(x));
        const Shape room = {B, a.n_head, model.config.block_size, a.hs};
        cache.k.emplace_back(room), cache.v.emplace_back(room);
        for (i64 b = 0; b < B; ++b)
            cache.put(cache.k.back(), b, 0, a.k, b, W), cache.put(cache.v.back(), b, 0, a.v, b, W);
    }
    out.logits = model.unembed(model.ln_f.forward(x.slice(W - 1, W, 1))).reshape({B, model.config.vocab_size});
    return out;
}

/// Feed one new token per row (row b at position length[b]), add it to the cache, and return the
/// next logits (B, V).
template <class R>
Array<R> padded_decode(GPT<R>& model, const std::vector<i64>& tokens, PaddedCache<R>& cache) {
    const i64 B = static_cast<i64>(tokens.size()), C = model.config.d_model, column = cache.width;
    Array<R> x = embed(model, tokens, cache.length).reshape({B, 1, C});
    std::vector<i64> at;
    std::vector<R> scratch;
    for (std::size_t l = 0; l < model.blocks.size(); ++l) {
        Block<R>& blk = model.blocks[l];
        CausalSelfAttention<R>& a = blk.attn;
        a.project(blk.ln_1.forward(x));  // (B, nh, 1, hs)
        Array<R> y({B, 1, C});
        for (i64 b = 0; b < B; ++b) {
            cache.put(cache.k[l], b, column, a.k, b, 1), cache.put(cache.v[l], b, column, a.v, b, 1);
            at.clear();
            for (i64 j = column - cache.length[b]; j <= column; ++j) at.push_back(j * a.hs);  // the pads are never read
            for (i64 h = 0; h < a.n_head; ++h)
                attend_in_place(&a.q(b, h, 0, 0), &cache.k[l](b, h, 0, 0), &cache.v[l](b, h, 0, 0), at, a.hs, a.scale,
                                &y(b, 0, h * a.hs), scratch);
        }
        x += a.c_proj->forward(y);
        x += blk.mlp.forward(blk.ln_2.forward(x));
    }
    ++cache.width;
    for (i64& n : cache.length) ++n;
    return model.unembed(model.ln_f.forward(x)).reshape({B, model.config.vocab_size});
}

/// The window of these rows is full: replace each row's cache by a fresh prefill of windows[i] (its
/// most recent tokens), aligned to the right so that the batch stays a rectangle. Then move
/// everything to the left if there are columns that are padding in every row.
template <class R>
void refill_rows(GPT<R>& model, PaddedCache<R>& cache, const std::vector<i64>& rows,
                 const std::vector<std::vector<i64>>& windows) {
    const PaddedCache<R> fresh = padded_prefill(model, windows).cache;
    const i64 column = cache.width - fresh.width;
    for (std::size_t l = 0; l < cache.k.size(); ++l)
        for (std::size_t i = 0; i < rows.size(); ++i) {
            cache.put(cache.k[l], rows[i], column, fresh.k[l], static_cast<i64>(i), fresh.width);
            cache.put(cache.v[l], rows[i], column, fresh.v[l], static_cast<i64>(i), fresh.width);
        }
    for (std::size_t i = 0; i < rows.size(); ++i) cache.length[rows[i]] = fresh.length[i];
    const i64 spare = cache.width - *std::max_element(cache.length.begin(), cache.length.end());
    if (spare == 0) return;
    for (std::vector<Array<R>>* side : {&cache.k, &cache.v})
        for (Array<R>& a : *side) a.set_slice(0, a.slice(spare, cache.width, 2), 2);
    cache.width -= spare;
}

/// Called after the prefill and after every decode step.
template <class R>
using OnStep = std::function<void(const PaddedCache<R>&)>;

/// Generate for a batch of requests together, until EVERY row is finished.
///
/// Every row follows the rules of generate_ids(): prefill the last T prompt tokens; when the window
/// is full (T tokens) after sampling a token, prefill the last T/2 tokens again. (We prefill
/// T/2 - 1 of them and let the batched decode step feed the newest one: the same logits, and every
/// row stays on one token per step.) Rows that are finished go on greedily until the longest row is
/// done: that wasted work is exactly what static batching costs.
template <class R>
void static_generate(GPT<R>& model, const Batch& batch, const OnStep<R>& on_step = nullptr) {
    const i64 T = model.config.block_size;
    std::vector<std::vector<i64>> history, windows;
    for (const Request* r : batch) history.push_back(r->prompt), windows.push_back(r->last(T));
    auto [logits, cache] = padded_prefill(model, windows);  // the caches have room for T columns
    for (;;) {
        std::vector<i64> tokens;
        bool all_done = true;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            Request& r = *batch[i];
            const Array<R> z = logits.row(static_cast<i64>(i));
            if (r.done()) {
                tokens.push_back(argmax(z));  // a wasted slot: keep the rectangle going
            } else {
                r.emit(sample_next(z, r.temperature, r.top_k, r.rng));
                tokens.push_back(r.out.back());
            }
            history[i].push_back(tokens.back());
            all_done = all_done && r.done();
        }
        if (on_step) on_step(cache);
        if (all_done) return;
        std::vector<i64> full;
        windows.clear();
        for (std::size_t i = 0; i < batch.size(); ++i)
            if (cache.length[i] == T)
                full.push_back(static_cast<i64>(i)),
                    windows.emplace_back(history[i].end() - T / 2, history[i].end() - 1);
        if (!full.empty()) refill_rows(model, cache, full, windows);
        logits = padded_decode(model, tokens, cache);
    }
}

// ---------------------------------------------------------------- 2. paged KV cache

/// Paged KV memory for all sequences, as in vLLM.
///
/// Two pools (one for K, one for V) of shape (n_layer, num_blocks, block_size, nh, hs). A sequence
/// owns a list of block ids, its BLOCK TABLE: the token at position p lives in block
/// table[p / block_size], slot p % block_size. Blocks come from a FREE LIST and go back to it when
/// the sequence ends. So no memory is reserved for tokens that were never generated, and the only
/// waste is the unfilled tail of each sequence's last block.
template <class R>
class PagedKVCache {
  public:
    struct Sequence {
        std::vector<i64> table;
        i64 length = 0;  ///< tokens stored
    };
    struct Stats {
        i64 used_blocks, used_tokens, reserved_tokens;
    };

    PagedKVCache(i64 n_layer, i64 n_head, i64 head_size, i64 num_blocks, i64 block_size = 8)
        : k({n_layer, num_blocks, block_size, n_head, head_size}),
          v(k.shape()),
          num_blocks(num_blocks),
          block_size(block_size),
          nh_(n_head),
          hs_(head_size) {
        for (i64 b = 0; b < num_blocks; ++b) free.push_back(b);
    }
    static PagedKVCache for_model(const GPT<R>& model, i64 num_blocks, i64 block_size = 8) {
        const CausalSelfAttention<R>& a = model.blocks[0].attn;
        return {static_cast<i64>(model.blocks.size()), a.n_head, a.hs, num_blocks, block_size};
    }
    i64 bytes_per_token() const { return 2 * k.dim(0) * nh_ * hs_ * static_cast<i64>(sizeof(R)); }

    /// Make sure that seq has blocks for n_tokens positions. All or nothing: false if the free list
    /// is too short (the caller must wait or preempt somebody).
    bool ensure(i64 seq, i64 n_tokens) {
        const auto it = sequences.find(seq);
        const i64 have = it == sequences.end() ? 0 : static_cast<i64>(it->second.table.size());
        const i64 need = ceil_div(n_tokens, block_size) - have;
        if (need > static_cast<i64>(free.size())) return false;
        std::vector<i64>& table = sequences[seq].table;
        for (i64 i = 0; i < need; ++i) table.push_back(free.front()), free.pop_front();
        return true;
    }
    void release(i64 seq) {
        const auto it = sequences.find(seq);
        if (it == sequences.end()) return;
        free.insert(free.end(), it->second.table.begin(), it->second.table.end());
        sequences.erase(it);
    }

    /// Store the k, v (nh, t, hs) of a prefill at positions start .. start + t - 1.
    void write_seq(i64 seq, i64 layer, const Array<R>& new_k, const Array<R>& new_v, i64 start = 0) {
        const i64 t = new_k.dim(1);
        for (i64 p = 0; p < t; ++p)
            write(sequences.at(seq), layer, start + p, new_k.data() + p * hs_, new_v.data() + p * hs_, t * hs_);
    }
    /// One new token per sequence: k, v (B, nh, 1, hs) at positions[b].
    void write_tokens(i64 layer, const std::vector<i64>& seqs, const std::vector<i64>& positions, const Array<R>& new_k,
                      const Array<R>& new_v) {
        for (std::size_t b = 0; b < seqs.size(); ++b) {
            const i64 at = static_cast<i64>(b) * nh_ * hs_;
            write(sequences.at(seqs[b]), layer, positions[b], new_k.data() + at, new_v.data() + at, hs_);
        }
    }
    /// The PagedAttention kernel: one new query per sequence, q (B, nh, 1, hs), against all tokens of
    /// its sequence. K and V are read where they lie, through the block tables; nothing is copied.
    /// Returns (B, 1, nh · hs): the heads side by side.
    Array<R> attend(i64 layer, const std::vector<i64>& seqs, const Array<R>& q, double scale) const {
        const i64 B = static_cast<i64>(seqs.size());
        Array<R> out({B, 1, nh_ * hs_});
        std::vector<i64> at;
        std::vector<R> scratch;
        for (i64 b = 0; b < B; ++b) {
            const Sequence& s = sequences.at(seqs[b]);
            at.clear();
            for (i64 p = 0; p < s.length; ++p) at.push_back(address(layer, s.table[p / block_size], p % block_size));
            for (i64 h = 0; h < nh_; ++h)
                attend_in_place(&q(b, h, 0, 0), k.data() + h * hs_, v.data() + h * hs_, at, hs_, scale,
                                &out(b, 0, h * hs_), scratch);
        }
        return out;
    }

    Stats stats() const {
        Stats s{num_blocks - static_cast<i64>(free.size()), 0, 0};
        for (const auto& [id, q] : sequences) s.used_tokens += q.length;
        s.reserved_tokens = s.used_blocks * block_size;
        return s;
    }

    Array<R> k, v;
    i64 num_blocks, block_size;
    std::deque<i64> free;               ///< ids of unused blocks
    std::map<i64, Sequence> sequences;  ///< by request id

  private:
    /// Where the heads of one slot start in a pool.
    i64 address(i64 layer, i64 block, i64 slot) const {
        return ((layer * num_blocks + block) * block_size + slot) * nh_ * hs_;
    }
    /// Copy the nh vectors of one token (one every `stride` numbers) into its slot.
    void write(Sequence& q, i64 layer, i64 position, const R* new_k, const R* new_v, i64 stride) {
        const i64 to = address(layer, q.table[position / block_size], position % block_size);
        for (i64 h = 0; h < nh_; ++h) {
            std::copy_n(new_k + h * stride, hs_, k.data() + to + h * hs_);
            std::copy_n(new_v + h * stride, hs_, v.data() + to + h * hs_);
        }
        q.length = std::max(q.length, position + 1);
    }
    i64 nh_, hs_;
};

// ---------------------------------------------------------------- 3. continuous batching

/// What one engine step did.
struct StepResult {
    std::vector<std::pair<Request*, i64>> tokens;    ///< (request, new token)
    std::vector<std::pair<Request*, i64>> prefills;  ///< (request, tokens prefilled): an admission or a window slide
    Batch decoded, finished, preempted;
};

/// Iteration-level scheduler over a PagedKVCache. step():
///
///   1. ADMIT waiting requests (first come, first served) while there is a free slot (max_batch)
///      and enough free KV blocks for the prompt: prefill it, write its K, V into its blocks,
///      sample its first token.
///   2. For every other running request, make room for one more token: slide its window if it is
///      full, take a new block if it crosses a block boundary. If the pool is empty, PREEMPT the
///      most recently admitted request: free its blocks and put it back at the front of the queue;
///      its cache is recomputed later (vLLM's "recompute" preemption).
///   3. ONE batched decode step for all of them; sample; finished requests free their blocks at
///      once, so the next step can admit someone new.
template <class R>
class ContinuousBatcher {
  public:
    ContinuousBatcher(GPT<R>& model, PagedKVCache<R>& kv, i64 max_batch = 8)
        : model(model), kv(kv), max_batch(max_batch), T_(model.config.block_size) {}

    void add(Request& r) { waiting.push_back(&r); }
    bool has_work() const { return !waiting.empty() || !running.empty(); }
    /// Cancel (timeout, client gone): free its memory wherever it is.
    void abort(Request& r, const std::string& reason) {
        std::erase(waiting, &r);
        std::erase(running, &r);
        kv.release(r.rid);
        r.finish_reason = reason;
    }

    StepResult step() {
        StepResult res;
        admit(res);
        const Batch batch = make_room(res);
        if (batch.empty()) return res;
        const Array<R> logits = decode(batch);
        for (std::size_t b = 0; b < batch.size(); ++b) {
            sample(*batch[b], logits.row(static_cast<i64>(b)), res);
            res.decoded.push_back(batch[b]);
            if (batch[b]->done()) std::erase(running, batch[b]);
        }
        return res;
    }

    GPT<R>& model;
    PagedKVCache<R>& kv;
    i64 max_batch;
    std::deque<Request*> waiting;
    Batch running;

  private:
    void sample(Request& r, const Array<R>& logits, StepResult& res) {
        r.emit(sample_next(logits, r.temperature, r.top_k, r.rng));
        res.tokens.push_back({&r, r.out.back()});
        if (!r.done()) return;
        kv.release(r.rid);
        res.finished.push_back(&r);
    }

    /// Prefill `window` and store its K, V in r's blocks. Nothing if there is no memory, or if
    /// fewer than `reserve` blocks would be left free afterwards.
    std::optional<Array<R>> load(Request& r, const std::vector<i64>& window, i64 reserve = 0) {
        const i64 n = static_cast<i64>(window.size()), need = ceil_div(n, kv.block_size);
        if (static_cast<i64>(kv.free.size()) - need < reserve || !kv.ensure(r.rid, n)) return std::nullopt;
        const transformer::Prefilled<R> p = prefill(model, window);
        for (std::size_t l = 0; l < model.blocks.size(); ++l)
            kv.write_seq(r.rid, static_cast<i64>(l), p.cache.k[l], p.cache.v[l]);
        r.cached = n;
        return p.logits;
    }

    void admit(StepResult& res) {
        while (!waiting.empty() && static_cast<i64>(running.size()) < max_batch) {
            Request& r = *waiting.front();
            const bool is_new = r.out.empty();
            if (is_new) r.window_start = std::max<i64>(0, static_cast<i64>(r.prompt.size()) - T_);
            // A new request needs its whole window; a preempted one exactly the cache it had: all
            // but its newest token.
            const std::vector<i64> window(r.ids.begin() + r.window_start, r.ids.end() - (is_new ? 0 : 1));
            // Leave one free block per running request so that they can grow (otherwise the
            // newcomer is preempted again at once: thrashing).
            const std::optional<Array<R>> logits = load(r, window, static_cast<i64>(running.size()));
            if (!logits) break;  // first come, first served: later, smaller requests don't jump the queue
            waiting.pop_front();
            r.order = admitted_++, r.fresh = true;
            res.prefills.push_back({&r, r.cached});
            if (is_new) sample(r, *logits, res);
            if (!r.done()) running.push_back(&r);
        }
    }

    /// The requests that decode in this step, each with room for one more token.
    Batch make_room(StepResult& res) {
        Batch old;
        for (Request* r : running) {
            if (!r->fresh) old.push_back(r);
            r->fresh = false;
        }
        const auto is_running = [&](const Request* r) {
            return std::find(running.begin(), running.end(), r) != running.end();
        };
        for (Request* r : old) {
            if (!is_running(r)) continue;  // preempted to make room for an earlier request
            if (r->cached == T_) {         // window full: keep the last T/2 tokens (as generate.hpp does)
                kv.release(r->rid);
                r->window_start = static_cast<i64>(r->ids.size()) - T_ / 2;
                load(*r, {r->ids.begin() + r->window_start, r->ids.end() - 1});  // always fits: we just freed more
                res.prefills.push_back({r, r->cached});
            }
            while (is_running(r) && !kv.ensure(r->rid, r->cached + 1))
                preempt(**std::max_element(running.begin(), running.end(),
                                           [](const Request* a, const Request* b) { return a->order < b->order; }),
                        res);
        }
        std::erase_if(old, [&](const Request* r) { return !is_running(r); });
        return old;
    }
    void preempt(Request& r, StepResult& res) {
        kv.release(r.rid);
        std::erase(running, &r);
        waiting.push_front(&r);
        ++r.n_preempted;
        res.preempted.push_back(&r);
    }

    /// Selective batching: every Linear, LayerNorm and MLP sees all B new tokens as one (B, 1, C)
    /// array (the weights are read once); attention reads each sequence's own blocks.
    Array<R> decode(const Batch& batch) {
        const i64 B = static_cast<i64>(batch.size());
        std::vector<i64> seqs, tokens, positions;
        for (Request* r : batch) {
            seqs.push_back(r->rid), tokens.push_back(r->ids.back());
            positions.push_back(r->cached++);  // of the newest token in its window
        }
        Array<R> x = embed(model, tokens, positions).reshape({B, 1, model.config.d_model});
        for (std::size_t i = 0; i < model.blocks.size(); ++i) {
            const i64 l = static_cast<i64>(i);
            Block<R>& blk = model.blocks[i];
            CausalSelfAttention<R>& a = blk.attn;
            a.project(blk.ln_1.forward(x));                       // batched: q, k, v (B, nh, 1, hs)
            kv.write_tokens(l, seqs, positions, a.k, a.v);        // into each request's own blocks
            const Array<R> y = kv.attend(l, seqs, a.q, a.scale);  // per request, through the block tables
            x += a.c_proj->forward(y);                            // batched
            x += blk.mlp.forward(blk.ln_2.forward(x));            // batched
        }
        return model.unembed(model.ln_f.forward(x)).reshape({B, model.config.vocab_size});
    }

    i64 T_, admitted_ = 0;
};

/// The answer without batching: generate_ids() with a KV cache, cut at the first stop sequence.
template <class R>
std::vector<i64> reference_generate(GPT<R>& model, Request r) {
    for (const i64 token :
         generate_ids(model, r.prompt, r.max_tokens, r.rng, {.temperature = r.temperature, .top_k = r.top_k})) {
        r.emit(token);
        if (r.done()) break;
    }
    return r.out;
}

// ---------------------------------------------------------------- 4. replaying a trace of requests

/// n requests that arrive at random moments, `rate` per second on average (a Poisson process: the
/// gaps are exponentially distributed). Prompts are random slices of the text (4 to 32 characters).
/// Output lengths are log-normal, as in real chat traffic: many short ones and a long tail.
inline std::vector<Request> make_trace(const std::vector<i64>& data, i64 n = 300, double rate = 1000, u64 seed = 0) {
    constexpr i64 min_prompt = 4, max_prompt = 32, min_out = 4, max_out = 160;
    constexpr double median_out = 40;
    Generator rng(seed);
    std::vector<double> arrival = rng.exponential(1 / rate, static_cast<std::size_t>(n));
    std::partial_sum(arrival.begin(), arrival.end(), arrival.begin());
    std::vector<Request> trace;
    for (i64 i = 0; i < n; ++i) {
        const i64 L = rng.integers(min_prompt, max_prompt + 1), at = rng.integers(0, static_cast<i64>(data.size()) - L);
        const double length = rng.lognormal(std::log(median_out), 0.7);
        trace.push_back({.prompt = {data.begin() + at, data.begin() + at + L},
                         .max_tokens = static_cast<i64>(std::clamp<double>(length, min_out, max_out)),
                         .seed = static_cast<u64>(i),
                         .arrival = arrival[i],
                         .rid = i});
    }
    return trace;
}

/// One engine step of a replay: when it ran and how much KV memory was in use after it.
struct TimelineStep {
    double t0, t1;
    i64 used_tokens, reserved_tokens;
    i64 contiguous_tokens;  ///< what a contiguous allocator would reserve: min(T, prompt + max_tokens) per request
    std::map<i64, std::vector<i64>> tables;  ///< block tables by request (paged cache only)
};
struct Replay {
    std::vector<Request> requests;
    std::vector<TimelineStep> timeline;
    i64 bytes_per_token;
    /// Seconds spent computing.
    double busy() const {
        double s = 0;
        for (const TimelineStep& t : timeline) s += t.t1 - t.t0;
        return s;
    }
};
struct ReplayOptions {
    i64 max_batch = 8, block_size = 8, num_blocks = 0;  ///< 0 blocks: enough for max_batch full windows
};

/// Replay a trace. Compute is REAL (every engine step is timed, on one core); waiting for the next
/// arrival is simulated (the clock jumps), so 300 requests take well under a second.
template <class R>
Replay replay_continuous(GPT<R>& model, const std::vector<Request>& trace, const ReplayOptions& o = {}) {
    const i64 T = model.config.block_size;
    auto kv = PagedKVCache<R>::for_model(model, o.num_blocks ? o.num_blocks : o.max_batch * ceil_div(T, o.block_size),
                                         o.block_size);
    ContinuousBatcher<R> engine(model, kv, o.max_batch);
    Replay out{trace, {}, kv.bytes_per_token()};
    double clock = 0;
    for (std::size_t next = 0; next < trace.size() || engine.has_work();) {
        while (next < trace.size() && out.requests[next].arrival <= clock) engine.add(out.requests[next++]);
        if (!engine.has_work()) {
            clock = out.requests[next].arrival;
            continue;
        }
        const double begin = cpu_time(), t0 = clock;
        const StepResult res = engine.step();
        clock += cpu_time() - begin;
        for (const auto& [r, token] : res.tokens) {
            r->token_times.push_back(clock);
            if (!r->t_first) r->t_first = clock;
        }
        for (Request* r : res.finished) r->t_finish = clock;
        const auto s = kv.stats();
        TimelineStep step{t0, clock, s.used_tokens, s.reserved_tokens, 0, {}};
        for (const Request* r : engine.running) {
            step.contiguous_tokens += std::min(T, static_cast<i64>(r->prompt.size()) + r->max_tokens);
            step.tables[r->rid] = kv.sequences.at(r->rid).table;
        }
        out.timeline.push_back(std::move(step));
    }
    return out;
}

template <class R>
Replay replay_static(GPT<R>& model, const std::vector<Request>& trace, const ReplayOptions& o = {}) {
    const i64 T = model.config.block_size;
    Replay out{trace, {}, PagedKVCache<R>::for_model(model, 1).bytes_per_token()};
    double clock = 0;
    for (std::size_t next = 0; next < trace.size();) {
        clock = std::max(clock, out.requests[next].arrival);
        Batch batch;
        while (next < trace.size() && static_cast<i64>(batch.size()) < o.max_batch &&
               out.requests[next].arrival <= clock)
            batch.push_back(&out.requests[next++]);
        i64 longest_prompt = 0, longest_output = 0;
        for (const Request* r : batch) {
            longest_prompt = std::max(longest_prompt, std::min(T, static_cast<i64>(r->prompt.size())));
            longest_output = std::max(longest_output, r->max_tokens);
        }
        // A static cache is allocated in advance for the longest row: B x (longest prompt + longest output).
        const i64 reserved = static_cast<i64>(batch.size()) * std::min(T, longest_prompt + longest_output);
        double begin = cpu_time(), t0 = clock;
        static_generate<R>(model, batch, [&](const PaddedCache<R>& cache) {
            clock += cpu_time() - begin;
            i64 used = 0;
            for (std::size_t i = 0; i < batch.size(); ++i) {
                Request& r = *batch[i];
                if (r.out.size() > r.token_times.size()) r.token_times.push_back(clock);
                if (!r.t_first) r.t_first = clock;
                if (!r.done()) used += cache.length[i];
            }
            out.timeline.push_back({t0, clock, used, reserved, reserved, {}});
            t0 = clock, begin = cpu_time();
        });
        // A static batch returns one rectangle of tokens when its LONGEST row is done: every
        // request in it finishes then, and keeps its slot busy until then.
        for (Request* r : batch) r->t_finish = clock;
    }
    return out;
}

/// The fastest of several replays: the one that other programs disturbed least.
template <class R>
Replay replay(GPT<R>& model, const std::vector<Request>& trace, const std::string& policy, const ReplayOptions& o = {},
              int repeats = 5) {
    const OneCore one_core;
    std::optional<Replay> best;
    for (int i = 0; i < repeats; ++i) {
        Replay r = policy == "static" ? replay_static(model, trace, o) : replay_continuous(model, trace, o);
        if (!best || r.busy() < best->busy()) best = std::move(r);
    }
    return *best;
}

/// Throughput and latency percentiles of one replayed trace.
struct Summary {
    double throughput;            ///< generated tokens per second
    double kv_used, kv_reserved;  ///< KV tokens, averaged over the busy time
    i64 kv_peak;
    Percentiles ttft, tpot, latency;  ///< seconds
};
inline Summary summarize(const Replay& r) {
    std::vector<double> ttft, tpot, latency;
    double start = r.requests[0].arrival, end = 0, tokens = 0;
    for (const Request& q : r.requests) {
        start = std::min(start, q.arrival), end = std::max(end, *q.t_finish);
        tokens += static_cast<double>(q.out.size());
        ttft.push_back(*q.t_first - q.arrival);
        latency.push_back(*q.t_finish - q.arrival);
        if (q.out.size() > 1)
            tpot.push_back((q.token_times.back() - q.token_times.front()) / static_cast<double>(q.out.size() - 1));
    }
    double used = 0, reserved = 0;
    i64 peak = 0;
    for (const TimelineStep& s : r.timeline) {
        const double dt = s.t1 - s.t0;
        used += dt * static_cast<double>(s.used_tokens), reserved += dt * static_cast<double>(s.reserved_tokens);
        peak = std::max(peak, s.reserved_tokens);
    }
    return {tokens / (end - start), used / r.busy(),   reserved / r.busy(), peak,
            Percentiles(ttft),      Percentiles(tpot), Percentiles(latency)};
}

// ---------------------------------------------------------------- 5. prefill against decode

struct DecodeSpeed {
    i64 batch;
    double step_s;  ///< median time of one step
    double tokens_per_s() const { return static_cast<double>(batch) / step_s; }
};
struct PrefillDecode {
    i64 T;
    double prefill_s;
    std::vector<DecodeSpeed> decode;
};
/// Tokens per second of the real model: a prefill of T tokens in one pass, and decode steps.
template <class R>
PrefillDecode measure_prefill_decode(GPT<R>& model, const std::vector<i64>& ids,
                                     const std::vector<i64>& batches = {1, 2, 4, 8, 16, 32, 64}) {
    const i64 T = model.config.block_size;
    const std::vector<i64> prompt(ids.begin(), ids.begin() + T);
    PrefillDecode out{T, best_time([&] { prefill(model, prompt); }, 20), {}};
    for (const i64 B : batches) {
        std::vector<double> times;
        for (int run = 0; run < 5; ++run) {
            auto kv = PagedKVCache<R>::for_model(model, B * ceil_div(T, 8), 8);
            ContinuousBatcher<R> engine(model, kv, B);
            std::vector<Request> requests;
            for (i64 i = 0; i < B; ++i)
                requests.push_back({.prompt = {ids.begin() + i, ids.begin() + i + T / 2},
                                    .max_tokens = 1000000,
                                    .seed = static_cast<u64>(i)});
            for (Request& r : requests) engine.add(r);
            engine.step();                         // admit and prefill everybody
            for (i64 s = 0; s < T / 2 - 4; ++s) {  // decode steps only: no window is full yet
                const double t0 = now();
                engine.step();
                times.push_back(now() - t0);
            }
        }
        out.decode.push_back({B, median(times)});
    }
    return out;
}

}  // namespace serving
