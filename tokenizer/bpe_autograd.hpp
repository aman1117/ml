#pragma once
/// @file
/// BPE as whole-array operations, and the question that matters: does a GPT learn better from
/// characters or from BPE tokens? Compared fairly, in bits per byte.
///
/// 1. The same BPE trainer without any bookkeeping, the way you would count pairs on a GPU or in a
///    data pipeline: the corpus is one long array of ids with -1 between the chunks, one counter per
///    possible pair, and a merge rewrites the whole array. It must learn EXACTLY the same merges as
///    train_bpe() in bpe.hpp.
///
/// 2. The mini-GPT of ../transformer/transformer_autograd.hpp (used unchanged) trained on the same text
///    cut in three ways: characters, BPE-512 and BPE-4096. Same model shape, same batch size, same
///    number of steps and the same context length IN TOKENS, so roughly the same compute. Held out: the
///    last 10% of the corpus.
///
///    The loss per token can't be compared across tokenizers: a BPE token carries ~3 bytes, so
///    predicting it is harder than predicting one character, but you need fewer of them. The fair unit
///    is the cost of the whole text:
///        bits per byte = Σ_tokens -ln p (nats) / (ln 2 · number of UTF-8 bytes predicted)
///    which does not depend on how the text was cut up. Lower is better; a uniform guess over the 256
///    byte values is 8 bits per byte.
///
/// bpe_autograd.cpp runs both parts; make_figures.cpp draws the learning curves.

#include <memory>
#include <numbers>

#include "common/archive.hpp"
#include "common/vocab.hpp"
#include "tokenizer/bpe.hpp"
#include "transformer/transformer_autograd.hpp"

namespace tokenizer_autograd {

using namespace lab;
using tokenizer::Corpus;
using tokenizer::Ids;
using tokenizer::Pair;
using tokenizer::Tokenizer;
using GPT = transformer_autograd::GPT<float>;

// ---------------------------------------------------------------- part 1: BPE training with whole-array operations

/// Learn vocab_size - 256 merges, counting every pair again for every merge. Each loop over i below is
/// one array operation: its steps don't depend on each other, so they could all run at the same time.
inline std::vector<Pair> train_bpe_arrays(const std::string& text, i64 vocab_size, const tokenizer::Pattern& pattern = tokenizer::GPT4) {
    Ids ids;                  // every distinct chunk once, with a -1 after it: no pair crosses a chunk
    std::vector<i64> weight;  // for every element, how often its chunk occurs
    for (const auto& [chunk, n] : tally(tokenizer::split_text(text, pattern))) {
        for (const i64 byte : tokenizer::to_ids(chunk)) ids.push_back(byte);
        ids.push_back(-1);
        weight.insert(weight.end(), chunk.size() + 1, n);
    }

    std::vector<i32> count(static_cast<std::size_t>(vocab_size * vocab_size));  // one per possible pair
    std::vector<Pair> merges;
    for (i64 id = 256; id < vocab_size; ++id) {
        const std::size_t n = ids.size();
        // Gather: one number per pair, a·V + b, so that a smaller pair has a smaller number. -1: no pair here.
        std::vector<i64> code(n, -1);
        for (std::size_t i = 0; i + 1 < n; ++i)
            if (ids[i] >= 0 && ids[i + 1] >= 0) code[i] = ids[i] * vocab_size + ids[i + 1];
        // Scatter-add: every pair adds its weight to its own counter.
        for (std::size_t i = 0; i < n; ++i)
            if (code[i] >= 0) count[code[i]] += static_cast<i32>(weight[i]);
        // Argmax: the highest count; ties go to the smallest pair.
        i64 best = -1;
        for (const i64 c : code)
            if (c >= 0 && (best < 0 || count[c] > count[best] || (count[c] == count[best] && c < best))) best = c;
        for (const i64 c : code)
            if (c >= 0) count[c] = 0;
        if (best < 0) break;
        merges.push_back({best / vocab_size, best % vocab_size});

        // Where does a merged pair start? In "aaaa" the pair (a, a) matches at 0, 1 and 2, and a merge fits
        // at 0 and 2: at every second place, counted from the start of its run of matches.
        std::vector<u8> starts(n);
        std::size_t run_start = 0;  // the last start so far: on a GPU, a running maximum
        for (std::size_t i = 0; i < n; ++i) {
            if (code[i] != best) continue;
            if (i == 0 || code[i - 1] != best) run_start = i;
            starts[i] = (i - run_start) % 2 == 0;
        }
        // Rewrite: the left half becomes the new token, the right half is dropped.
        std::size_t kept = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0 && starts[i - 1]) continue;
            ids[kept] = starts[i] ? id : ids[i];
            weight[kept++] = weight[i];
        }
        ids.resize(kept), weight.resize(kept);
    }
    return merges;
}

// ---------------------------------------------------------------- part 2: characters vs BPE, in bits per byte

struct Options {
    i64 n_layer = 3, n_head = 4, d_model = 96, block_size = 128;  ///< block_size: context length in TOKENS
    double dropout = 0.1;
    i64 batch_size = 32, steps = 600, warmup = 60, eval_every = 50;
    double lr = 3e-3, weight_decay = 0.1;
};

/// The corpus as ids, for one way of cutting it.
struct Data {
    std::string label;
    i64 V;                       ///< vocabulary size
    Ids train, val;
    Ids train_end;               ///< the end of the training text, as long as val: shows the gap between the two
    std::vector<i64> n_bytes;    ///< the size of every token
};

/// The end of the training text, as many characters as the held-out text has.
inline std::string end_of_train(const Corpus& text) { return utf8_sub(text.train, utf8_len(text.train) - utf8_len(text.val)); }

inline Data as_characters(const Corpus& text, const Vocab& chars) {
    Data d{"chars", chars.size(), chars.encode(text.train), chars.encode(text.val), chars.encode(end_of_train(text)), {}};
    for (const std::string& c : chars.chars) d.n_bytes.push_back(static_cast<i64>(c.size()));
    return d;
}
inline Data as_tokens(const Corpus& text, const Tokenizer& tok) {
    Data d{f("BPE-{}", tok.first_special()), tok.n_vocab(), tok.encode_ordinary(text.train), tok.encode_ordinary(text.val), tok.encode_ordinary(end_of_train(text)), {}};
    for (const std::string& t : tok.vocab) d.n_bytes.push_back(static_cast<i64>(t.size()));
    return d;
}

struct Score {
    double bits_per_byte;   ///< Σ loss over every predicted token / (ln 2 · bytes of those tokens)
    double nats_per_token;  ///< the plain mean loss, to show why that number misleads
    double bytes_per_token;
};
/// Score the model on all windows of T tokens that don't overlap.
inline Score evaluate(GPT& model, const Ids& data, const std::vector<i64>& n_bytes, i64 T) {
    const NoGrad no_grad;
    model.eval();
    const transformer::Batch all = transformer::all_windows(data, T);
    double nats = 0, bytes = 0;
    for (i64 lo = 0; lo < all.x.dim(0); lo += 64) {
        const ArrI x = all.x.slice(lo, lo + 64), y = all.y.slice(lo, lo + 64);
        nats += static_cast<double>(model.loss(x, y).item()) * static_cast<double>(y.size());  // mean -> sum
    }
    for (const i64 id : all.y) bytes += static_cast<double>(n_bytes[id]);
    model.train();
    const double tokens = static_cast<double>(all.y.size());
    return {nats / (std::numbers::ln2 * bytes), nats / tokens, bytes / tokens};
}

/// One evaluation during training.
struct Point {
    i64 step;
    double bytes_seen, seconds, train_bpb, val_bpb, val_nats;
};
struct Result {
    std::string label;
    i64 V = 0, n_params = 0;
    double train_bpt = 0, val_bpt = 0;  ///< bytes per token
    std::vector<Point> history;

    const Point& last() const { return history.back(); }
    const Point& best() const {
        return *std::min_element(history.begin(), history.end(), [](const Point& a, const Point& b) { return a.val_bpb < b.val_bpb; });
    }
    /// Bits per byte of a model that has learned nothing and gives each of its V tokens the same chance.
    double uniform_bpb() const { return std::log2(static_cast<double>(V)) / val_bpt; }
};

inline std::unique_ptr<GPT> new_model(const Data& d, const Options& o) {
    manual_seed(0);
    return std::make_unique<GPT>(transformer::Config{.vocab_size = d.V, .n_layer = o.n_layer, .n_head = o.n_head, .d_model = o.d_model, .block_size = o.block_size}, o.dropout);
}

/// Train the model on d.train and measure it every o.eval_every steps.
inline Result fit(GPT& model, const Data& d, const Options& o, bool verbose = true) {
    const i64 T = o.block_size, n_tables = model.wte.W.size() + model.lm_head->W.size();
    double n_bytes = 0;
    for (const i64 id : d.train) n_bytes += static_cast<double>(d.n_bytes[id]);
    Result r{d.label, d.V, model.n_params(), n_bytes / static_cast<double>(d.train.size()), 0, {}};
    if (verbose)
        print("\n{}: V = {}, {:,} training tokens ({:.2f} bytes/token), {:,} params ({:,} = {:.0%} in wte + lm_head). Context {} tokens ≈ {:.0f} bytes", d.label, d.V, d.train.size(), r.train_bpt,
              r.n_params, n_tables, static_cast<double>(n_tables) / static_cast<double>(r.n_params), T, static_cast<double>(T) * r.train_bpt);

    AdamW<float> opt = transformer_autograd::make_optimizer(model, o.lr, o.weight_decay);
    TorchRng batches(0);
    const double t0 = now();
    for (i64 step = 0; step <= o.steps; ++step) {
        if (step % o.eval_every == 0 || step == o.steps) {
            const Score val = evaluate(model, d.val, d.n_bytes, T), train = evaluate(model, d.train_end, d.n_bytes, T);
            const Point p{step, static_cast<double>(step * o.batch_size * T) * r.train_bpt, now() - t0, train.bits_per_byte, val.bits_per_byte, val.nats_per_token};
            r.history.push_back(p), r.val_bpt = val.bytes_per_token;
            if (verbose)
                print("  step {:5d} | train {:.3f} | val {:.3f} bits/byte | val loss {:.3f} nats/token | {:4.1f} MB seen | {:5.1f} s", step, p.train_bpb, p.val_bpb, p.val_nats, p.bytes_seen / 1e6, p.seconds);
        }
        if (step == o.steps) break;
        opt.set_lr(o.lr * transformer::lr_at(step, 1.0, o.warmup, o.steps));  // warmup + cosine
        const transformer::Batch b = transformer_autograd::random_batch(d.train, o.batch_size, T, batches);
        const Tensor<float> loss = model.loss(b.x, b.y);
        opt.zero_grad();
        loss.backward();
        clip_grad_norm(model.parameters(), 1.0);
        opt.step();
    }
    return r;
}

// ---------------------------------------------------------------- saved results

inline std::string results_path() { return repo_path("tokenizer/bpe_autograd.bin"); }

inline void save_results(const std::string& path, const std::vector<Result>& results) {
    Archive a;
    std::vector<std::string> labels;
    for (const Result& r : results) {
        labels.push_back(r.label);
        ArrD h({static_cast<i64>(r.history.size()), 6});
        for (std::size_t i = 0; i < r.history.size(); ++i) {
            const Point& p = r.history[i];
            h.set_row(static_cast<i64>(i), ArrD::of({static_cast<double>(p.step), p.bytes_seen, p.seconds, p.train_bpb, p.val_bpb, p.val_nats}));
        }
        a.put(r.label + ".history", h);
        a.put(r.label + ".sizes", std::vector<double>{static_cast<double>(r.V), static_cast<double>(r.n_params), r.train_bpt, r.val_bpt});
    }
    a.put_text("labels", Json(labels).dump());
    a.save(path);
}
inline std::vector<Result> load_results(const std::string& path) {
    const Archive a = Archive::load(path);
    std::vector<Result> results;
    for (const Json& j : Json::parse(a.text("labels")).items()) {
        const std::string& label = j.str();
        const ArrD s = a.get<double>(label + ".sizes"), h = a.get<double>(label + ".history");
        Result r{label, static_cast<i64>(s[0]), static_cast<i64>(s[1]), s[2], s[3], {}};
        for (i64 i = 0; i < h.dim(0); ++i) r.history.push_back({static_cast<i64>(h(i, 0)), h(i, 1), h(i, 2), h(i, 3), h(i, 4), h(i, 5)});
        results.push_back(std::move(r));
    }
    return results;
}

}  // namespace tokenizer_autograd
