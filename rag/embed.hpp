#pragma once
/// @file
/// A dense bi-encoder trained FROM SCRATCH, with a hand-written backward pass.
///
/// BM25 only matches words that are literally shared. A dense retriever maps the query and every
/// chunk to a vector, so that "texts about the same thing" end up close even when they use different
/// words. The famous ones (DPR, E5, OpenAI embeddings) are Transformers pretrained on billions of
/// tokens. Ours must train in seconds on 230 KB of text, so every part is the smallest thing that
/// still teaches the real mechanism:
///
///   text -> features   lower-case words (stopwords dropped) + their character trigrams ("<gate>" ->
///                      "<ga", "gat", "ate", "te>"), each HASHED into one of B = 2^15 buckets (the
///                      hashing trick: no vocabulary, no unknown words; an unseen word like "gating"
///                      still shares trigrams with "gate")
///   features -> x      x = Σ_j w_j E[id_j]   a weighted mean of embedding rows (an "embedding bag").
///                      w_j = idf of the bucket (rare features count more), trigrams down-weighted
///                      by 0.5, normalised to sum to 1
///   x -> z             z = x + tanh(x W1 + b1) W2         a residual MLP
///   z -> e             e = z / ‖z‖                        unit length: dot product = cosine
///
///   E: (B, D)  W1: (D, D)  b1: (D)  W2: (D, D)    D = 128, 4.2M parameters (99.2% of them in E)
///
/// The SAME encoder embeds queries and chunks (a "siamese" or shared bi-encoder).
///
/// Training: InfoNCE with in-batch negatives (Oord et al. 2018; DPR, Karpukhin et al. 2020). A batch
/// has N (query, positive passage) pairs. Score every query against every passage, S = Q Pᵀ / τ
/// (N, N), and do softmax cross-entropy with the diagonal as the target: each query must pick its
/// own passage out of the N in the batch. The other N - 1 passages are free negatives. τ = 0.05
/// sharpens the softmax (cosines live in [-1, 1]; /τ stretches them to [-20, 20]).
///
/// Where do (query, passage) pairs come from with NO labelled questions? We mine them from the corpus
/// itself (self-supervision), three kinds, made anew every epoch:
///   heading   section title -> a paragraph of that section ("Why divide by √d_k?" -> the paragraph
///             explaining it). Closest to a real question -> answer pair.
///   ict       one sentence -> the rest of its paragraph (the Inverse Cloze Task, Lee et al. 2019):
///             learn which statements belong together, with the sentence REMOVED so the model can't
///             just match identical words.
///   drop      30-50% of a paragraph's content words, shuffled -> the paragraph. A keyword-style
///             query; teaches robustness to missing words and order.
/// Pairs from the same section are "false negatives" for each other (two paragraphs under one heading
/// both answer the heading query), so their off-diagonal scores are masked. With only ~1,000 pairs per
/// epoch and 4.2M parameters the model memorises fast, so every training text also goes through
/// FEATURE DROPOUT: half of its hashed features are dropped at random, a fresh subset each time (a
/// cheap augmentation, like word dropout). 10% of the sections are held out to measure generalisation
/// to unseen text. The eval questions in qa.jsonl are NEVER used for training.
///
/// embed.cpp trains it; gradient_check.cpp checks every backward pass here against finite differences.

#include <cmath>
#include <numbers>
#include <set>
#include <string>
#include <vector>

#include "common/archive.hpp"
#include "common/check.hpp"
#include "common/hash.hpp"
#include "common/parallel.hpp"
#include "rag/bm25.hpp"
#include "rag/chunking.hpp"

namespace rag {

// ---------------------------------------------------------------- text -> hashed bag of features

inline constexpr i64 N_BUCKETS = 1 << 15;

struct Feature {
    i64 id;           ///< bucket
    bool is_trigram;  ///< false: a whole word
};
/// CRC-32 as a hash function: fast, and the same on every machine.
inline i64 bucket(const std::string& s, i64 n_buckets) { return crc32(s) % n_buckets; }

/// "gate" -> the word itself and the trigrams "<ga", "gat", "ate", "te>".
inline std::vector<Feature> token_features(const std::string& token, i64 n_buckets) {
    const std::string w = "<" + token + ">";
    std::vector<Feature> out = {{bucket("w:" + token, n_buckets), false}};
    for (std::size_t i = 0; i + 3 <= w.size(); ++i) out.push_back({bucket("t:" + w.substr(i, 3), n_buckets), true});
    return out;
}
/// The words of a text without the stopwords ("<empty>" if none is left).
inline Tokens text_tokens(const std::string& text) {
    Tokens out = tokenize(text, false);
    if (out.empty()) out.push_back("<empty>");
    return out;
}
/// All features of a text, one entry per occurrence.
inline std::vector<Feature> raw_features(const std::string& text, i64 n_buckets) {
    std::vector<Feature> out;
    for (const std::string& t : text_tokens(text))
        for (const Feature& f : token_features(t, n_buckets)) out.push_back(f);
    return out;
}
/// idf per bucket over a set of texts (the paragraphs of the corpus). A bucket that was never seen
/// gets the largest idf: an unknown feature is as informative as the rarest one.
inline ArrF feature_idf(const std::vector<std::string>& texts, i64 n_buckets) {
    ArrD df({n_buckets});
    for (const std::string& t : texts) {
        std::set<i64> ids;
        for (const Feature& f : raw_features(t, n_buckets)) ids.insert(f.id);
        for (const i64 id : ids) ++df[id];
    }
    return (log((1.0 + static_cast<double>(texts.size())) / (1.0 + df)) + 1.0).as<float>();
}

/// A batch of texts as lists of (feature id, weight). Text i owns the entries offsets[i] ..
/// offsets[i + 1] - 1, each feature once, and its weights sum to 1.
struct Bags {
    std::vector<i64> ids;
    std::vector<double> w;
    std::vector<i64> offsets = {0};
    i64 size() const { return static_cast<i64>(offsets.size()) - 1; }
};
struct BagOptions {
    double trigram_weight = 0.5;
    double drop = 0;           ///< feature dropout (training only): a fresh random subset each time
    Generator* rng = nullptr;  ///< for the dropout
};
inline Bags make_bags(const std::vector<std::string>& texts, const ArrF& idf, const BagOptions& o = {}) {
    Bags out;
    for (const std::string& t : texts) {
        std::vector<Feature> feats = raw_features(t, idf.size());
        if (o.drop > 0) {
            const std::vector<double> u = o.rng->random(feats.size());
            const i64 always = o.rng->integers(static_cast<i64>(feats.size()));  // never drop everything
            std::vector<Feature> kept;
            for (std::size_t j = 0; j < feats.size(); ++j)
                if (u[j] >= o.drop || static_cast<i64>(j) == always) kept.push_back(feats[j]);
            feats = std::move(kept);
        }
        std::stable_sort(feats.begin(), feats.end(), [](const Feature& a, const Feature& b) { return a.id < b.id; });
        const std::size_t first = out.ids.size();
        double total = 0;
        for (const Feature& f : feats) {
            const double w = idf[f.id] * (f.is_trigram ? o.trigram_weight : 1.0);
            if (out.ids.size() == first || out.ids.back() != f.id) out.ids.push_back(f.id), out.w.push_back(0);
            out.w.back() += w;  // repeated features are merged
            total += w;
        }
        for (std::size_t j = first; j < out.w.size(); ++j) out.w[j] /= total;
        out.offsets.push_back(static_cast<i64>(out.ids.size()));
    }
    return out;
}

// ---------------------------------------------------------------- the encoder

/// Unit vectors and the lengths they had: e = z / ‖z‖, one vector per row.
template <class T> struct Normalized {
    Array<T> e, length;
};
template <class T> Normalized<T> l2_normalize(const Array<T>& z) {
    const Array<T> n = norm(z, -1, true);
    return {z / n, n};
}
/// The Jacobian of z / ‖z‖ is (I − e eᵀ) / ‖z‖: it removes the part of the gradient along e, because
/// making z longer doesn't change e, only rotating it does.
template <class T> Array<T> l2_normalize_backward(const Array<T>& de, const Normalized<T>& out) {
    return (de - out.e * sum(de * out.e, -1, true)) / out.length;
}

/// Gradients of all parameters. dE is SPARSE: a batch touches a few thousand of the 32,768 rows, so
/// only those are stored. dE row j belongs to E row rows[j].
template <class T> struct Grads {
    std::vector<i64> rows;
    Array<T> E, W1, b1, W2;
    /// dE with all its zeros, for the checks.
    Array<T> dense_E(i64 n_buckets) const {
        Array<T> out({n_buckets, E.dim(1)});
        for (std::size_t j = 0; j < rows.size(); ++j) out.set_row(rows[j], E.row(static_cast<i64>(j)));
        return out;
    }
};

struct EncoderConfig {
    i64 n_buckets = N_BUCKETS, dim = 128;
    double tau = 0.05, trigram_weight = 0.5;
};

/// Embedding bag -> residual MLP -> L2 normalisation. T is float to train and double to check.
template <class T> class Encoder {
  public:
    explicit Encoder(const EncoderConfig& c = {}, ArrF idf = {}, u64 seed = 0) : config(c), idf(idf.empty() ? ArrF({c.n_buckets}, 1.0f) : std::move(idf)) {
        Generator rng(seed);
        const double sd = 1 / std::sqrt(static_cast<double>(c.dim));
        const auto init = [&](Shape s, double scale) { return (randn(rng, std::move(s)) * scale).template as<T>(); };
        E = init({c.n_buckets, c.dim}, sd);
        W1 = init({c.dim, c.dim}, sd);
        b1 = Array<T>({c.dim});
        // W2 starts small, so at first z ≈ x: a random projection of the bag of features, i.e. a fuzzy
        // lexical matcher. Training bends it from there.
        W2 = init({c.dim, c.dim}, 0.1 * sd);
    }
    /// (name, array) of every parameter.
    std::vector<std::pair<std::string, Array<T>*>> params() { return {{"E", &E}, {"W1", &W1}, {"b1", &b1}, {"W2", &W2}}; }
    i64 n_params() const { return E.size() + W1.size() + b1.size() + W2.size(); }

    Bags bags(const std::vector<std::string>& texts, double drop = 0, Generator* rng = nullptr) const {
        return make_bags(texts, idf, {config.trigram_weight, drop, rng});
    }

    /// What the backward pass needs from the forward pass.
    struct Cache {
        Array<T> x, h;      ///< (n, D): the weighted means, and tanh(x W1 + b1)
        Normalized<T> out;  ///< the embeddings, and the lengths before normalisation
    };
    /// Unit vectors, one row per text.
    Array<T> forward(const Bags& bags, Cache* cache = nullptr) const {
        const i64 D = config.dim;
        Array<T> x({bags.size(), D});
        for (i64 i = 0; i < bags.size(); ++i)
            for (i64 j = bags.offsets[i]; j < bags.offsets[i + 1]; ++j) add_scaled(x.data() + i * D, static_cast<T>(bags.w[j]), E.data() + bags.ids[j] * D);
        Array<T> h = tanh(matmul(x, W1) + b1);
        Normalized<T> out = l2_normalize(x + matmul(h, W2));
        if (!cache) return std::move(out.e);
        *cache = {std::move(x), std::move(h), std::move(out)};
        return cache->out.e;
    }
    /// de = dL/de (n, D) -> the gradients of all parameters.
    Grads<T> backward(const Array<T>& de, const Bags& bags, const Cache& c) const {
        const i64 D = config.dim;
        Grads<T> g;
        const Array<T> dz = l2_normalize_backward(de, c.out);
        g.W2 = matmul(c.h.t(), dz);
        const Array<T> du = matmul(dz, W2.t()) * (T{1} - c.h * c.h);  // through tanh
        g.W1 = matmul(c.x.t(), du);
        g.b1 = sum(du, 0);
        const Array<T> dx = dz + matmul(du, W1.t());  // residual: the gradient also skips the MLP
        // embedding bag: x_i = Σ_j w_ij E[id_ij]  ->  dE[id_ij] += w_ij dx_i
        g.rows = bags.ids;
        std::sort(g.rows.begin(), g.rows.end());
        g.rows.erase(std::unique(g.rows.begin(), g.rows.end()), g.rows.end());
        g.E = Array<T>({static_cast<i64>(g.rows.size()), D});
        for (i64 i = 0; i < bags.size(); ++i)
            for (i64 j = bags.offsets[i]; j < bags.offsets[i + 1]; ++j) {
                const i64 row = std::lower_bound(g.rows.begin(), g.rows.end(), bags.ids[j]) - g.rows.begin();
                add_scaled(g.E.data() + row * D, static_cast<T>(bags.w[j]), dx.data() + i * D);
            }
        return g;
    }

    Array<T> encode(const std::vector<std::string>& texts) const { return forward(bags(texts)); }

    EncoderConfig config;
    ArrF idf;                 ///< per bucket
    Array<T> E, W1, b1, W2;

  private:
    /// out += w · in, for one row of D numbers.
    void add_scaled(T* out, T w, const T* in) const {
        for (i64 d = 0; d < config.dim; ++d) out[d] += w * in[d];
    }
};

// ---------------------------------------------------------------- InfoNCE with in-batch negatives

template <class T> struct InfoNCE {
    double loss;
    Array<T> dq, dd;  ///< dL/d(queries), dL/d(passages)
};
/// q: (N, D) queries, d: (M, D) passages with M >= N. The positive of q_i is d_i, every other row of d
/// is a negative (rows N .. M - 1 are extra or hard negatives).
/// mask: (N, M), 1 = ignore this pair (a known false negative).
///
///     L = -(1/N) Σ_i log softmax(S_i)_i,   S = q dᵀ / τ                          (N, M)
///     dS = (softmax(S) - onehot) / N,   dq = dS d / τ,   dd = dSᵀ q / τ
template <class T> InfoNCE<T> info_nce(const Array<T>& q, const Array<T>& d, double tau, const Mask* mask = nullptr) {
    const i64 N = q.dim(0);
    const T t = static_cast<T>(tau);
    Array<T> S = matmul(q, d.t()) / t;
    if (mask)
        for (i64 i = 0; i < S.size(); ++i)
            if ((*mask)[i]) S[i] = static_cast<T>(-1e9);
    Array<T> dS = softmax(S);
    double loss = 0;
    for (i64 i = 0; i < N; ++i) {
        loss -= std::log(static_cast<double>(dS(i, i)) + 1e-30) / static_cast<double>(N);
        dS(i, i) -= 1;
    }
    dS /= static_cast<T>(N);
    return {loss, matmul(dS, d) / t, matmul(dS.t(), q) / t};
}

// ---------------------------------------------------------------- training pairs mined from the corpus

/// "3. The **LSTM** equations" -> "The LSTM equations".
inline std::string clean_title(std::string t) {
    const auto number = t.find_first_not_of("0123456789");
    if (number != 0 && number != std::string::npos && t[number] == '.') t = lstrip(t.substr(number + 1));
    return replace_all(replace_all(t, "`", ""), "*", "");
}

/// One prose paragraph.
struct Unit {
    std::string group;  ///< the section it belongs to, e.g. "lstm/README.md#4711"
    std::string title;  ///< title of that section
    std::string text;
    std::vector<std::string> sentences;
};
inline std::vector<Unit> corpus_units() {
    std::vector<Unit> out;
    for (const Doc& d : load_corpus())
        for (const Span region : own_regions(d)) {
            const Section& sec = d.section_at(region.start);
            const std::string title = clean_title(sec.title);
            if (title == "Files" || title == "Resources" || title == "Suggested order") continue;  // file names and reading lists
            for (const Block& b : blocks(d.text, region)) {
                Unit u{f("{}#{}", d.name, sec.span.start), title, cut(d.text, b.span), {}};
                if (b.is_code || u.text.starts_with("#") || u.text.starts_with("![") || b.span.size() < 60) continue;
                for (const Span s : sentence_spans(d.text, b)) u.sentences.push_back(cut(d.text, s));
                out.push_back(std::move(u));
            }
        }
    return out;
}
inline std::vector<std::string> group_names(const std::vector<Unit>& units) {
    std::set<std::string> g;
    for (const Unit& u : units) g.insert(u.group);
    return {g.begin(), g.end()};
}

struct Pair {
    std::string query, passage, group, kind;
};
using Kinds = std::set<std::string>;
inline const Kinds ALL_KINDS = {"heading", "ict", "drop"};

/// One fresh sample of training pairs.
inline std::vector<Pair> make_pairs(const std::vector<Unit>& units, Generator& rng, const Kinds& kinds = ALL_KINDS) {
    std::vector<Pair> out;
    for (const Unit& u : units) {
        if (kinds.contains("heading")) out.push_back({u.title, u.text, u.group, "heading"});
        if (kinds.contains("ict") && u.sentences.size() >= 2) {
            std::vector<std::string> rest = u.sentences;
            const i64 k = rng.integers(static_cast<i64>(rest.size()));
            const std::string sentence = rest[k];
            rest.erase(rest.begin() + k);
            out.push_back({sentence, join(rest, " "), u.group, "ict"});
        }
        if (kinds.contains("drop")) {
            const Tokens words = text_tokens(u.text);
            const std::vector<double> dice = rng.random(words.size());
            const double keep = rng.uniform(0.3, 0.5);
            Tokens q;
            for (std::size_t i = 0; i < words.size(); ++i)
                if (dice[i] < keep) q.push_back(words[i]);
            if (q.empty()) q.assign(words.begin(), words.begin() + static_cast<i64>(std::min<std::size_t>(3, words.size())));
            rng.shuffle(q);
            if (q.size() > 24) q.resize(24);
            out.push_back({join(q, " "), u.text, u.group, "drop"});
        }
    }
    return out;
}

struct UnitSplit {
    std::vector<Unit> train, val;
};
/// Hold out whole sections, so that validation text was never seen.
inline UnitSplit split_groups(const std::vector<Unit>& units, double val_frac, u64 seed = 0) {
    const std::vector<std::string> groups = group_names(units);
    const i64 n = static_cast<i64>(groups.size());
    std::set<std::string> val;
    Generator rng(seed);
    if (val_frac > 0)
        for (const i64 i : rng.choice(n, round_even(val_frac * static_cast<double>(n)), false)) val.insert(groups[i]);
    UnitSplit out;
    for (const Unit& u : units) (val.contains(u.group) ? out.val : out.train).push_back(u);
    return out;
}

/// 1 where query i and passage j come from the same section but j != i.
inline Mask group_mask(const std::vector<std::string>& queries, const std::vector<std::string>& passages) {
    Mask m({static_cast<i64>(queries.size()), static_cast<i64>(passages.size())});
    for (i64 i = 0; i < m.dim(0); ++i)
        for (i64 j = 0; j < m.dim(1); ++j) m(i, j) = i != j && queries[i] == passages[j];
    return m;
}
/// One field of every pair, as a list: column(pairs, &Pair::query).
inline std::vector<std::string> column(const std::vector<Pair>& pairs, std::string Pair::* field) {
    std::vector<std::string> out;
    for (const Pair& p : pairs) out.push_back(p.*field);
    return out;
}

// ---------------------------------------------------------------- training

/// Adam (Kingma & Ba 2015). The embedding table gets LAZY updates: only the rows in the batch, each
/// with its own step count. A dense update would let the running means of all 32,768 rows decay at
/// every step.
template <class T> class Adam {
  public:
    explicit Adam(const Encoder<T>& enc) : E_(enc.E), W1_(enc.W1), b1_(enc.b1), W2_(enc.W2), seen_(static_cast<std::size_t>(enc.E.dim(0))) {}
    void step(Encoder<T>& enc, const Grads<T>& g, double lr) {
        ++t_;
        const i64 D = enc.E.dim(1);
        for (std::size_t j = 0; j < g.rows.size(); ++j) E_.update(enc.E, g.rows[j] * D, g.E.data() + static_cast<i64>(j) * D, D, ++seen_[g.rows[j]], lr);
        W1_.update(enc.W1, 0, g.W1.data(), g.W1.size(), t_, lr);
        b1_.update(enc.b1, 0, g.b1.data(), g.b1.size(), t_, lr);
        W2_.update(enc.W2, 0, g.W2.data(), g.W2.size(), t_, lr);
    }

  private:
    /// Running means of the gradient (m) and of its square (v) for one array.
    struct Moments {
        Array<T> m, v;
        explicit Moments(const Array<T>& p) : m(p.shape()), v(p.shape()) {}
        /// Update n numbers of p from position `at` on; t counts the updates they have had.
        void update(Array<T>& p, i64 at, const T* grad, i64 n, i64 t, double lr) {
            constexpr T beta1 = static_cast<T>(0.9), beta2 = static_cast<T>(0.999), eps = static_cast<T>(1e-8);
            constexpr T new1 = static_cast<T>(1 - 0.9), new2 = static_cast<T>(1 - 0.999);
            // m and v start at 0, so early on they are too small; dividing by c1 and c2 repairs that.
            const double c1 = 1 - std::pow(0.9, static_cast<double>(t)), c2 = 1 - std::pow(0.999, static_cast<double>(t));
            const T step = static_cast<T>(lr / c1), root = static_cast<T>(1 / std::sqrt(c2));
            T *pp = p.data() + at, *mm = m.data() + at, *vv = v.data() + at;
            for (i64 i = 0; i < n; ++i) {
                mm[i] = beta1 * mm[i] + new1 * grad[i];
                vv[i] = beta2 * vv[i] + new2 * grad[i] * grad[i];
                pp[i] -= step * mm[i] / (std::sqrt(vv[i]) * root + eps);
            }
        }
    };
    Moments E_, W1_, b1_, W2_;
    std::vector<i64> seen_;  ///< updates per row of E
    i64 t_ = 0;
};

/// How often does a query pick its own passage among ALL passages of `pairs`? A passage from the same
/// section is not counted as a mistake.
inline double in_batch_accuracy(const Encoder<float>& enc, const std::vector<Pair>& pairs) {
    if (pairs.empty()) return std::numeric_limits<double>::quiet_NaN();
    ArrF S = matmul(enc.encode(column(pairs, &Pair::query)), enc.encode(column(pairs, &Pair::passage)).t());
    const std::vector<std::string> groups = column(pairs, &Pair::group);
    S = where(group_mask(groups, groups), -std::numeric_limits<float>::infinity(), S);
    return mean(equal(argmax(S, 1), arange(S.dim(0))));
}

struct TrainOptions {
    i64 steps = 1200, batch = 128;
    double lr = 3e-3, tau = 0.05;
    i64 dim = 128;
    u64 seed = 0;
    double val_frac = 0.1;
    Kinds kinds = ALL_KINDS;
    double trigram_weight = 0.5, feat_drop = 0.5;
    bool verbose = true;
};
struct History {
    std::vector<double> step, loss, val_step, val_acc;
};
struct Trained {
    Encoder<float> enc;
    History history;
};

/// At most 4 threads while this object lives: our matrices are small, and more threads would only wait
/// for each other.
struct FewThreads {
    const int before = num_threads();
    FewThreads() { set_num_threads(std::min(4, before)); }
    ~FewThreads() { set_num_threads(before); }
};

inline Trained train(const TrainOptions& o = {}) {
    const FewThreads few;
    Generator rng(o.seed), val_rng(o.seed + 1), count_rng(o.seed);
    const std::vector<Unit> units = corpus_units();
    const UnitSplit split = split_groups(units, o.val_frac, o.seed);
    std::vector<std::string> texts;
    for (const Unit& u : units) texts.push_back(u.text);
    Trained out{Encoder<float>({.dim = o.dim, .tau = o.tau, .trigram_weight = o.trigram_weight}, feature_idf(texts, N_BUCKETS), o.seed), {}};
    Encoder<float>& enc = out.enc;
    History& hist = out.history;
    Adam<float> opt(enc);
    const std::vector<Pair> val_pairs = make_pairs(split.val, val_rng, o.kinds);
    const double chance = std::log(static_cast<double>(o.batch)), t0 = now();
    if (o.verbose) {
        print("self-supervised pairs per epoch: {} from {} paragraphs in {} sections (+{} val pairs from {} held-out sections)", make_pairs(split.train, count_rng, o.kinds).size(),
              split.train.size(), group_names(split.train).size(), val_pairs.size(), group_names(split.val).size());
        print("encoder: {:,} buckets x D={} + residual MLP = {:,} params, tau={}, batch={} (in-batch negatives: {} per query)", N_BUCKETS, o.dim, enc.n_params(), o.tau, o.batch,
              o.batch - 1);
    }
    const auto validate = [&](i64 step) {
        hist.val_step.push_back(static_cast<double>(step));
        hist.val_acc.push_back(in_batch_accuracy(enc, val_pairs));
        return hist.val_acc.back();
    };
    const double first = validate(0);
    if (o.verbose) print("step     0 | val top-1 among {} passages: {:.3f} (random init)", val_pairs.size(), first);

    std::vector<Pair> pairs;
    std::size_t pos = 0;
    double smooth = 0;
    for (i64 step = 1; step <= o.steps; ++step) {
        const auto n = static_cast<std::size_t>(o.batch);
        if (pos + n > pairs.size()) {  // new epoch: fresh ict and drop samples, new order
            const std::vector<Pair> fresh = make_pairs(split.train, rng, o.kinds);
            pairs.clear();
            for (const i64 i : rng.permutation(static_cast<i64>(fresh.size()))) pairs.push_back(fresh[i]);
            pos = 0;
        }
        const std::vector<Pair> batch(pairs.begin() + static_cast<i64>(pos), pairs.begin() + static_cast<i64>(std::min(pos + n, pairs.size())));
        pos += n;
        std::vector<std::string> inputs = column(batch, &Pair::query);  // queries first, then their passages
        for (const Pair& p : batch) inputs.push_back(p.passage);
        const Bags bags = enc.bags(inputs, o.feat_drop, &rng);

        Encoder<float>::Cache cache;
        const ArrF e = enc.forward(bags, &cache);
        const i64 N = static_cast<i64>(batch.size());
        const std::vector<std::string> groups = column(batch, &Pair::group);
        const Mask mask = group_mask(groups, groups);
        const InfoNCE<float> l = info_nce(e.slice(0, N), e.slice(N, 2 * N), o.tau, &mask);
        const Grads<float> g = enc.backward(concat<float>({l.dq, l.dd}), bags, cache);
        const double cosine = 0.5 * (1 + std::cos(std::numbers::pi * static_cast<double>(step) / static_cast<double>(o.steps)));
        opt.step(enc, g, o.lr * std::max(cosine, 0.05));

        smooth = step == 1 ? l.loss : 0.95 * smooth + 0.05 * l.loss;
        hist.step.push_back(static_cast<double>(step));
        hist.loss.push_back(l.loss);
        if (step % 100 == 0 || step == o.steps) {
            const double acc = validate(step);
            if (o.verbose) print("step {:5d} | InfoNCE loss {:.3f} (chance ln {} = {:.2f}) | val top-1 {:.3f} | {:5.1f} s", step, smooth, o.batch, chance, acc, now() - t0);
        }
    }
    return out;
}

// ---------------------------------------------------------------- the trained model on disk

inline const std::string EMBEDDER_PATH = repo_path("rag/embedder.bin");

inline void save_embedder(const Trained& t, const std::string& path = EMBEDDER_PATH) {
    Archive a;
    const Encoder<float>& e = t.enc;
    a.put("n_buckets", static_cast<double>(e.config.n_buckets)), a.put("dim", static_cast<double>(e.config.dim));
    a.put("tau", e.config.tau), a.put("trigram_weight", e.config.trigram_weight);
    a.put("idf", e.idf), a.put("E", e.E), a.put("W1", e.W1), a.put("b1", e.b1), a.put("W2", e.W2);
    a.put("step", t.history.step), a.put("loss", t.history.loss), a.put("val_step", t.history.val_step), a.put("val_acc", t.history.val_acc);
    a.save(path);
}
inline Trained load_embedder(const std::string& path = EMBEDDER_PATH) {
    const Archive a = Archive::load(path);
    const EncoderConfig c{static_cast<i64>(a.number("n_buckets")), static_cast<i64>(a.number("dim")), a.number("tau"), a.number("trigram_weight")};
    Trained t{Encoder<float>(c, a.get<float>("idf")), {a.get<double>("step").vec(), a.get<double>("loss").vec(), a.get<double>("val_step").vec(), a.get<double>("val_acc").vec()}};
    for (auto& [name, p] : t.enc.params()) *p = a.get<float>(name);
    return t;
}
/// The trained embedder: load rag/embedder.bin, or train it first.
inline Trained get_embedder() {
    if (file_exists(EMBEDDER_PATH)) return load_embedder();
    print("No {} yet, so training the bi-encoder first.", shown_path(EMBEDDER_PATH));
    print("To keep it, it is saved; to retrain: ./run rag/embed\n");
    TrainOptions o;
    o.verbose = false;
    const Trained t = train(o);
    save_embedder(t);
    return t;
}

}  // namespace rag
