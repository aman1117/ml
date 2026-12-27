#pragma once
/// @file
/// Text generation with a KV CACHE that SLIDES (a "rolling buffer"), for the LLaMA of llama.hpp.
///
/// What is new compared with ../transformer/generate.hpp:
///   1. The cache stores only n_kv_head heads per layer: K and V are arrays of shape
///      (n_layer, n_kv_head, window, head_size). With GQA (2 KV heads for 4 query heads) it is half the
///      size of the GPT's cache; with MQA (1 KV head) a quarter.
///   2. The window can SLIDE without a new prefill. Keys are stored already rotated by RoPE at their
///      absolute position p, and a score q_m·k_p depends only on m - p. So when the window is full, the
///      newest token simply overwrites the oldest slot (slot = p mod window) and every cached key stays
///      valid forever. The GPT could not do this: its learned position table only had positions 0..31,
///      so it had to keep the last 16 tokens and run them through the model again at new positions.
///      This is Mistral's "rolling buffer cache". What it computes is exactly sliding-window attention
///      (every token, at every layer, sees the last `window` tokens), and check_sliding() proves that
///      against a full forward pass with a band mask.

#include "llama/llama.hpp"

namespace llama {

// ---------------------------------------------------------------- the cache

/// The K and V of the last `window` tokens of every layer: (n_layer, n_kv_head, window, head_size).
/// The token at absolute position p lives in slot p mod window. Slots are NOT in time order once the
/// buffer has wrapped, and that is fine: the position is baked into each key by RoPE, and attention is
/// a weighted SUM over the cached keys, which doesn't care about their order.
template <class R> struct KVCache {
    KVCache(const Config& c, i64 window) : k({c.n_layer, c.n_kv_head, window, c.d_model / c.n_head}), v(k.shape()), window(window) {}
    /// Store what one K/V head computed for the token at position p: hs numbers for K, hs for V.
    void put(i64 layer, i64 head, i64 p, const R* key, const R* value) {
        std::copy_n(key, k.dim(-1), &k(layer, head, p % window, 0));
        std::copy_n(value, v.dim(-1), &v(layer, head, p % window, 0));
    }
    i64 bytes() const { return (k.size() + v.size()) * static_cast<i64>(sizeof(R)); }

    Array<R> k, v;
    i64 window;
    i64 pos = 0;  ///< tokens seen so far = the absolute position of the next token
};

template <class R> struct Prefilled {
    Array<R> logits;  ///< (V) scores for the token after the prompt
    KVCache<R> cache;
};
/// One parallel forward pass over the prompt (with the sliding-window mask, in case the prompt is longer
/// than the window), then the K and V of its last `window` tokens. window = 0: the training length.
template <class R> Prefilled<R> prefill(LLaMA<R>& model, const std::vector<i64>& ids, i64 window = 0) {
    if (window == 0) window = model.config.block_size;
    const i64 T = static_cast<i64>(ids.size());
    Prefilled<R> out{model.forward(ArrI({1, T}, ids), window).row(0).row(T - 1), KVCache<R>(model.config, window)};
    for (i64 l = 0; l < model.config.n_layer; ++l) {
        const Attention<R>& a = model.layers[l].attention;
        for (i64 head = 0; head < a.n_kv_head; ++head)
            for (i64 p = std::max<i64>(0, T - window); p < T; ++p) out.cache.put(l, head, p, &a.k(0, head, p, 0), &a.v(0, head, p, 0));  // k is already rotated at p
    }
    out.cache.pos = T;
    return out;
}

/// Feed ONE new token at absolute position cache.pos; returns its logits. Nothing is ever computed
/// again, however long the generation runs.
template <class R> Array<R> decode_step(LLaMA<R>& model, i64 token, KVCache<R>& cache) {
    const Config& c = model.config;
    const i64 hs = c.d_model / c.n_head, p = cache.pos, filled = std::min(p + 1, cache.window);  // slots in use, with this token
    const Angles<R> angle = rope_angles<R>(p, 1, hs, c.rope_base);
    Array<R> x = model.tok_embeddings.weight.row(token).reshape({1, 1, c.d_model});  // one sequence of one token, no position added!
    for (i64 l = 0; l < c.n_layer; ++l) {
        Block<R>& blk = model.layers[l];
        Attention<R>& a = blk.attention;
        const Array<R> h = blk.attention_norm.forward(x);
        const Array<R> q = rope_rotate(a.split_heads(a.wq.forward(h), a.n_head), angle);     // (1, nh, 1, hs)
        const Array<R> k = rope_rotate(a.split_heads(a.wk.forward(h), a.n_kv_head), angle);  // (1, nkv, 1, hs)
        const Array<R> v = a.split_heads(a.wv.forward(h), a.n_kv_head);
        for (i64 head = 0; head < a.n_kv_head; ++head)  // overwrites the oldest token once the buffer is full
            cache.put(l, head, p, k.data() + head * hs, v.data() + head * hs);
        Array<R> y({1, 1, c.d_model});
        for (i64 head = 0; head < a.n_head; ++head) {
            const R *K = &cache.k(l, head / a.groups, 0, 0), *V = &cache.v(l, head / a.groups, 0, 0);  // the K/V head of its group
            Array<R> scores({filled});
            gemm(filled, 1, hs, K, q.data() + head * hs, scores.data());     // K q: one score per slot
            const Array<R> att = softmax(scores * static_cast<R>(a.scale));  // no mask needed: the cache only holds the past
            gemm(1, hs, filled, att.data(), V, y.data() + head * hs);        // att V: the weighted sum over the slots
        }
        x += a.wo.forward(y);
        x += blk.feed_forward.forward(blk.ffn_norm.forward(x));
    }
    ++cache.pos;
    return model.unembed(model.norm.forward(x)).reshape({c.vocab_size});
}

struct SampleOptions {
    double temperature = 0.8;
    i64 top_k = 0;  ///< 0 = keep every token
    bool use_cache = true;
};
/// n new ids that continue `ids`.
template <class R> std::vector<i64> generate_ids(LLaMA<R>& model, const std::vector<i64>& ids, i64 n, Generator& rng, const SampleOptions& o = {}) {
    if (!o.use_cache) {  // recompute the last block_size tokens for every new token
        const std::vector<i64> all = model.generate(ids, n, o.temperature, o.top_k, rng);
        return {all.begin() + static_cast<i64>(ids.size()), all.end()};
    }
    Prefilled<R> state = prefill(model, ids);
    std::vector<i64> out;
    for (i64 i = 0; i < n; ++i) {
        out.push_back(sample_next(state.logits, o.temperature, o.top_k, rng));
        state.logits = decode_step(model, out.back(), state.cache);  // never prefills again
    }
    return out;
}

// ---------------------------------------------------------------- proofs

template <class R> struct Decoded {
    Array<R> logits;  ///< (T, V), one row per token
    KVCache<R> cache;
};
/// Logits for every position, feeding the tokens one by one through the cache.
template <class R> Decoded<R> decode_all(LLaMA<R>& model, const std::vector<i64>& ids, i64 window) {
    Prefilled<R> state = prefill(model, {ids[0]}, window);
    Array<R> logits({static_cast<i64>(ids.size()), model.config.vocab_size});
    logits.set_row(0, state.logits);
    for (std::size_t t = 1; t < ids.size(); ++t) logits.set_row(static_cast<i64>(t), decode_step(model, ids[t], state.cache));
    return {std::move(logits), std::move(state.cache)};
}

template <class R> struct CacheCheck {
    double max_diff;
    KVCache<R> cache;
};
/// Decoding token by token must give the same logits as ONE forward pass in which every token sees the
/// last `window` tokens (a band mask). For ids that fit into the window this is ordinary causal attention.
template <class R> CacheCheck<R> check_sliding(LLaMA<R>& model, const std::vector<i64>& ids, i64 window) {
    Decoded<R> d = decode_all(model, ids, window);
    const Array<R> full = model.forward(ArrI({1, static_cast<i64>(ids.size())}, ids), window).row(0);
    return {max_abs_diff(d.logits, full), std::move(d.cache)};
}

struct Strategy {
    std::string name;
    double loss;
};
/// Loss per character on every target at position >= W of the whole text, with 4 ways of handling a
/// text that is longer than the training length W.
template <class R> std::vector<Strategy> context_strategies(LLaMA<R>& model, const std::vector<i64>& data, i64 W) {
    const i64 N = static_cast<i64>(data.size()), V = model.config.vocab_size, half = W / 2;
    const std::vector<i64> inputs(data.begin(), data.end() - 1);
    // Mean loss when row i of the logits predicts character W + i.
    const auto loss_from_W = [&](const Array<R>& logits) {
        const i64 n = logits.dim(0);
        return transformer::cross_entropy(logits, ArrI({n}, std::vector<i64>(data.begin() + W, data.begin() + W + n))).value;
    };
    // The windows of W characters that start at every `stride`-th character, each in a forward pass of
    // its own (positions 0..W-1): the logits of their rows first..W-1, one window after the other.
    const auto windows = [&](i64 stride, i64 first) {
        std::vector<Array<R>> rows;
        for (i64 start = 0; start < N - W;) {
            std::vector<i64> starts;
            for (; start < N - W && starts.size() < 128; start += stride) starts.push_back(start);
            rows.push_back(model.forward(transformer::windows(data, starts, W).x).slice(first, W, 1).reshape({-1, V}));
        }
        return concat(rows);
    };

    // (a) The sliding cache: each token sees the last W tokens at EVERY layer.
    const double sliding = loss_from_W(decode_all(model, inputs, W).logits.slice(W - 1, N - 1));
    // (b) Compute the last W tokens again for every new token.
    const double recompute = loss_from_W(windows(1, W - 1));
    // (c) The GPT's way: when the window is full, keep the last W/2 tokens and prefill them again. So
    //     every target is predicted inside a window that starts at a multiple of W/2, with W/2 + 1 .. W
    //     tokens of context. The first rows predict the characters before W: they don't count.
    const Array<R> rows = windows(half, half);
    const double prefill_half = loss_from_W(rows.slice(W - half - 1, rows.dim(0)));
    // (d) No window at all: offsets up to N - 2, which training never saw.
    const double unlimited = loss_from_W(decode_all(model, inputs, N).logits.slice(W - 1, N - 1));
    return {{"sliding KV cache (this program)", sliding},
            {"recompute last W tokens (--no-cache)", recompute},
            {"re-prefill last W/2 (the GPT's way)", prefill_half},
            {"unlimited context (offsets > W unseen)", unlimited}};
}

// ---------------------------------------------------------------- memory and arithmetic of real models

struct RealModel {
    std::string name;
    Config config;
    i64 window = 0;  ///< sliding window in tokens, 0 = none
};
/// Published configurations (Meta's params.json, or the Hugging Face config.json of each model).
inline const std::vector<RealModel> REAL_MODELS = {
    {"LLaMA-2-7B", {.vocab_size = 32000, .n_layer = 32, .n_head = 32, .n_kv_head = 32, .d_model = 4096, .ffn_hidden = 11008}},
    {"LLaMA-2-70B", {.vocab_size = 32000, .n_layer = 80, .n_head = 64, .n_kv_head = 8, .d_model = 8192, .ffn_hidden = 28672}},
    {"(70B if it were MHA)", {.vocab_size = 32000, .n_layer = 80, .n_head = 64, .n_kv_head = 64, .d_model = 8192, .ffn_hidden = 28672}},
    {"Mistral-7B v0.1", {.vocab_size = 32000, .n_layer = 32, .n_head = 32, .n_kv_head = 8, .d_model = 4096, .ffn_hidden = 14336}, 4096},
    {"Llama-3-8B", {.vocab_size = 128256, .n_layer = 32, .n_head = 32, .n_kv_head = 8, .d_model = 4096, .ffn_hidden = 14336}},
    {"Qwen2.5-7B", {.vocab_size = 152064, .n_layer = 28, .n_head = 28, .n_kv_head = 4, .d_model = 3584, .ffn_hidden = 18944}},  // + 129k biases on q, k, v
};

/// Bytes that one token adds to the KV cache: 2 (K and V) × layers × K/V heads × head size × bytes per number.
inline i64 kv_bytes_per_token(const Config& c, i64 bytes_per_number = 2) { return 2 * c.n_layer * c.n_kv_head * (c.d_model / c.n_head) * bytes_per_number; }

struct Flops {
    double weights, attention;
};
/// Forward FLOPs for one token that attends over T tokens (one multiply-add = 2 FLOPs): the matrix
/// products with weights, and the attention scores + weighted sums. The embedding is a lookup: free.
inline Flops flops_per_token(const Config& c, i64 T) {
    const double d = static_cast<double>(c.d_model), L = static_cast<double>(c.n_layer), kv = static_cast<double>(c.n_kv_head) * d / static_cast<double>(c.n_head);
    const double weights = L * (2 * d * d + 2 * d * kv + 3 * d * static_cast<double>(c.ffn_hidden)) + d * static_cast<double>(c.vocab_size);
    return {2 * weights, 2 * L * 2 * d * static_cast<double>(T)};  // q·k for T keys and A·v, for every query head
}

}  // namespace llama
