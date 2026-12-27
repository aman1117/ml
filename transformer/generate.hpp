#pragma once
/// @file
/// Text generation with a KV CACHE: the trick every real LLM server uses to generate quickly.
///
///   1. PREFILL: run the whole prompt through the model in ONE parallel forward pass, and keep
///      every layer's keys K and values V (the "KV cache").
///   2. DECODE, one token at a time: for the newest token only, compute its q, k, v; append k, v to
///      the cache; attend with q over ALL cached keys; sample the next token from the logits.
///
/// Without the cache, step t recomputes keys and values for all t previous tokens (O(t²) work per
/// new token in attention, O(t) for the rest). With it, a new token costs O(t) for attention and
/// O(1) for everything else.
///
/// Our model learned the positions 0..block_size-1 only (absolute position embeddings). When the
/// window is full, the cached keys would all need new positions, so we keep the last block_size/2
/// tokens, prefill them again, and continue. (Models with RoPE or a long context avoid this.)

#include "transformer/transformer.hpp"

namespace transformer {

/// Per layer: K and V of every token seen so far, each (nh, t, hs).
template <class R> struct KVCache {
    std::vector<Array<R>> k, v;
    i64 length() const { return k.empty() ? 0 : k[0].dim(1); }
    i64 bytes() const {
        i64 n = 0;
        for (std::size_t l = 0; l < k.size(); ++l) n += (k[l].size() + v[l].size()) * static_cast<i64>(sizeof(R));
        return n;
    }
};

template <class R> struct Prefilled {
    Array<R> logits;  ///< (V) scores for the token after the prompt
    KVCache<R> cache;
};
/// One parallel forward pass over the prompt.
template <class R> Prefilled<R> prefill(GPT<R>& model, const std::vector<i64>& ids) {
    const i64 T = static_cast<i64>(ids.size());
    Prefilled<R> out{model.forward(ArrI({1, T}, ids)).row(0).row(T - 1), {}};
    for (Block<R>& blk : model.blocks) {
        out.cache.k.push_back(blk.attn.k.row(0));  // the attention layer kept K and V: (nh, T, hs)
        out.cache.v.push_back(blk.attn.v.row(0));
    }
    return out;
}

/// Feed ONE new token (at position cache.length()), add it to the cache, return its logits.
template <class R> Array<R> decode_step(GPT<R>& model, i64 token, KVCache<R>& cache) {
    const i64 C = model.config.d_model, pos = cache.length();
    Array<R> x = (model.wte.weight.row(token) + model.wpe.weight.row(pos)).reshape({1, 1, C});  // one sequence of one token
    for (std::size_t l = 0; l < model.blocks.size(); ++l) {
        Block<R>& blk = model.blocks[l];
        CausalSelfAttention<R>& a = blk.attn;
        a.project(blk.ln_1.forward(x));  // q, k, v of the new token: (1, nh, 1, hs)
        Array<R>&K = cache.k[l], &V = cache.v[l];
        K = concat<R>({K, a.k.row(0)}, 1);  // (nh, t + 1, hs)
        V = concat<R>({V, a.v.row(0)}, 1);
        // No mask needed: the cache only holds the past and the token itself.
        const Array<R> att = softmax(matmul(a.q.row(0), K.swapaxes(1, 2)) * static_cast<R>(a.scale));  // (nh, 1, t + 1)
        x += a.c_proj->forward(matmul(att, V).reshape({1, 1, C}));  // (nh, 1, hs) -> the heads side by side
        x += blk.mlp.forward(blk.ln_2.forward(x));
    }
    return model.unembed(model.ln_f.forward(x)).reshape({model.config.vocab_size});
}

struct SampleOptions {
    double temperature = 0.8;
    i64 top_k = 0;  ///< 0 = keep every token
    bool use_cache = true;
};
/// n new ids that continue `ids`.
template <class R> std::vector<i64> generate_ids(GPT<R>& model, std::vector<i64> ids, i64 n, Generator& rng, const SampleOptions& o = {}) {
    const std::size_t start = ids.size();
    if (!o.use_cache) {  // the simple way: recompute everything for every new token
        ids = model.generate(ids, n, o.temperature, o.top_k, rng);
        return {ids.begin() + static_cast<i64>(start), ids.end()};
    }
    const i64 T = model.config.block_size;
    const auto last = [&](i64 k) { return std::vector<i64>(ids.end() - std::min<i64>(k, static_cast<i64>(ids.size())), ids.end()); };
    Prefilled<R> state = prefill(model, last(T));
    for (i64 i = 0; i < n; ++i) {
        ids.push_back(sample_next(state.logits, o.temperature, o.top_k, rng));
        if (state.cache.length() == T) state = prefill(model, last(T / 2));  // window full: start again from the newer half
        else state.logits = decode_step(model, ids.back(), state.cache);
    }
    return {ids.begin() + static_cast<i64>(start), ids.end()};
}

struct CacheCheck {
    double max_diff;
    i64 T;
    i64 cache_bytes;
};
/// Prefill of one token plus decode steps must give the same logits as one full forward pass.
template <class R> CacheCheck check_cache(GPT<R>& model, std::vector<i64> ids) {
    const i64 T = std::min<i64>(static_cast<i64>(ids.size()), model.config.block_size);
    ids.resize(static_cast<std::size_t>(T));
    const Array<R> full = model.forward(ArrI({1, T}, ids)).row(0);  // (T, V): every position at once
    Prefilled<R> state = prefill(model, {ids[0]});
    double diff = max_abs_diff(state.logits, full.row(0));
    for (i64 t = 1; t < T; ++t) diff = std::max(diff, max_abs_diff(decode_step(model, ids[t], state.cache), full.row(t)));
    return {diff, T, state.cache.bytes()};
}

}  // namespace transformer
