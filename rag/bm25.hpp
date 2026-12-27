#pragma once
/// @file
/// Sparse retrieval from scratch: a tokenizer, an inverted index, TF-IDF and BM25.
///
/// Sparse = one dimension per vocabulary word, almost all zeros. A chunk matches a query only
/// through words they SHARE, weighted so that rare words count more than common ones. Crude, but
/// hard to beat on queries full of exact names ("pack_padded_sequence", "ALiBi", "124M"), it needs
/// no training, and it explains itself: every score is a sum of per-term contributions you can
/// print (BM25::explain).
///
/// BM25 (Robertson & Zaragoza 2009), for query q and chunk d of length |d|:
///
///     score(q, d) = Σ_{t in q}  idf(t) · tf(t,d) · (k1 + 1) / ( tf(t,d) + k1 · (1 − b + b · |d| / avgdl) )
///     idf(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
///
///   - tf saturates: the 10th "attention" in a chunk adds far less than the 1st (k1 sets how fast;
///     k1 → 0 is "present or not", k1 → ∞ is raw tf),
///   - long chunks are penalised (b = 0 no length normalisation, b = 1 full),
///   - rare terms (small df) get a big idf.
///
/// TF-IDF (the baseline): weight (1 + ln tf) · idf per term, cosine between the query and chunk
/// vectors. No saturation knob, and length is handled by the vector norm.
///
/// Both are scored "term at a time" from an inverted index: for each query term, walk its posting
/// list (the chunks that contain it) and add its contribution. Chunks with no query term are never
/// touched, which is why search engines scale to billions of documents. gradient_check.cpp verifies
/// both against a dense brute-force formula.
///
/// bm25.cpp prints index statistics, one query explained term by term, and a k1 x b grid.

#include <cmath>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include "common/dict.hpp"
#include "common/nd.hpp"
#include "common/text.hpp"

namespace rag {

using namespace lab;

// ---------------------------------------------------------------- text -> tokens

inline const std::unordered_set<std::string> STOPWORDS = [] {
    const std::vector<std::string> words = split(R"(
        a an the and or but if of to in on at by for with from as is are was were be been being
        it its this that these those which who whom what when where why how do does did done
        not no can could should would will shall may might must than then so such into over
        under about after before between through during each per via we you i our your their
        they them he she his her my me us also just only very more most less much many some any
        all both other same own there here up down out off again once too nor get gets got use
        used uses using)");
    return std::unordered_set<std::string>(words.begin(), words.end());
}();

/// Runs of letters and digits in lower case: "W_hh" -> "w", "hh".
inline std::vector<std::string> words_of(const std::string& text) {
    std::vector<std::string> out;
    std::string word;
    for (const char c : lower(text) + " ") {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) word += c;
        else if (!word.empty()) out.push_back(std::exchange(word, ""));
    }
    return out;
}

/// A deliberately tiny suffix stripper (a few of Porter's step-1 rules). It only has to map a word
/// and its variants to the SAME string, not to a real word: gates/gate/gated -> gat,
/// computing/compute -> comput, layers -> layer.
inline std::string stem(std::string w) {
    const auto ends = [&](std::string_view s) { return w.ends_with(s); };
    if (w.size() <= 3 || w.find_first_not_of("0123456789") == std::string::npos) return w;
    if (ends("ies") && w.size() > 4) w.replace(w.size() - 3, 3, "y");
    else if (ends("sses")) w.resize(w.size() - 2);
    else if (ends("s") && !ends("ss") && !ends("us") && !ends("is")) w.pop_back();
    for (const std::string suffix : {"ing", "ed"})
        if (ends(suffix) && w.size() >= suffix.size() + 3) {
            w.resize(w.size() - suffix.size());
            const char last = w.back();
            if (w.size() > 3 && last == w[w.size() - 2] && last != 'l' && last != 's' && last != 'z') w.pop_back();  // running -> runn -> run
            break;
        }
    if (ends("ly") && w.size() > 5) w.resize(w.size() - 2);
    if (ends("e") && w.size() > 4) w.pop_back();
    return w;
}

using Tokens = std::vector<std::string>;

/// Lower case -> runs of letters and digits -> drop stopwords -> stem.
/// "top-k" -> "top", "k"; "The d_k values" -> "d", "k", "valu".
inline Tokens tokenize(const std::string& text, bool stemming = true, bool drop_stopwords = true) {
    Tokens out;
    for (const std::string& w : words_of(text))
        if (!drop_stopwords || !STOPWORDS.contains(w)) out.push_back(stemming ? stem(w) : w);
    return out;
}
inline std::vector<Tokens> tokenize_all(const std::vector<std::string>& texts, bool stemming = true, bool drop_stopwords = true) {
    std::vector<Tokens> out;
    for (const std::string& t : texts) out.push_back(tokenize(t, stemming, drop_stopwords));
    return out;
}
/// Each term once, in the order of its first use.
inline Tokens unique_terms(const Tokens& tokens) { return tally(tokens).keys(); }

// ---------------------------------------------------------------- the inverted index

/// Where a term occurs: the chunks that contain it, and how often it occurs in each.
struct Postings {
    std::vector<i64> chunk;
    std::vector<double> tf;
};

class InvertedIndex {
  public:
    explicit InvertedIndex(const std::vector<Tokens>& chunks) : N(static_cast<i64>(chunks.size())), length({N}) {
        std::map<std::string, Postings> lists;  // a map keeps the terms sorted
        for (i64 i = 0; i < N; ++i) {
            length[i] = static_cast<double>(chunks[i].size());
            for (const auto& [term, tf] : tally(chunks[i])) {
                lists[term].chunk.push_back(i);
                lists[term].tf.push_back(static_cast<double>(tf));
            }
        }
        avgdl = mean(length);
        std::vector<double> counts;
        for (auto& [term, p] : lists) {
            vocab[term] = static_cast<i64>(terms.size());
            terms.push_back(term);
            counts.push_back(static_cast<double>(p.chunk.size()));
            postings.push_back(std::move(p));
        }
        df = ArrD::from(counts);
    }
    /// The number of a term, or -1 if no chunk contains it.
    i64 find(const std::string& term) const {
        const auto it = vocab.find(term);
        return it == vocab.end() ? -1 : it->second;
    }
    i64 n_postings() const { return static_cast<i64>(sum(df)); }

    i64 N;                          ///< number of chunks
    ArrD length;                    ///< tokens per chunk
    double avgdl = 0;               ///< average length
    std::vector<std::string> terms;  ///< in alphabetical order
    std::map<std::string, i64> vocab;  ///< term -> its position in `terms`
    std::vector<Postings> postings;  ///< one list per term
    ArrD df;                        ///< document frequency: chunks that contain the term
};

/// One term's share of a chunk's score.
struct Contribution {
    std::string term;
    i64 tf = 0, df = 0;
    double idf = 0, score = 0;
};

class BM25 {
  public:
    explicit BM25(const std::vector<Tokens>& chunks, double k1 = 1.2, double b = 0.75)
        : index(chunks), k1(k1), b(b), idf(index.df.map([N = static_cast<double>(index.N)](double df) { return std::log(1.0 + (N - df + 0.5) / (df + 0.5)); })),
          norm(k1 * ((1 - b) + b * index.length / index.avgdl)) {}

    /// idf · tf · (k1 + 1) / (tf + norm) for the j-th entry of a term's posting list.
    double contribution(i64 term, std::size_t j) const {
        const Postings& p = index.postings[term];
        return idf[term] * p.tf[j] * (k1 + 1) / (p.tf[j] + norm[p.chunk[j]]);
    }
    /// The score of every chunk.
    ArrD score(const Tokens& query) const {
        ArrD out({index.N});
        for (const std::string& term : unique_terms(query))
            if (const i64 t = index.find(term); t >= 0)
                for (std::size_t j = 0; j < index.postings[t].chunk.size(); ++j) out[index.postings[t].chunk[j]] += contribution(t, j);
        return out;
    }
    /// Why did this chunk get its score? One entry per query term.
    std::vector<Contribution> explain(const Tokens& query, i64 chunk) const {
        std::vector<Contribution> out;
        for (const std::string& term : unique_terms(query)) {
            Contribution c{term};
            if (const i64 t = index.find(term); t >= 0) {
                const Postings& p = index.postings[t];
                c.df = static_cast<i64>(index.df[t]), c.idf = idf[t];
                const auto it = std::find(p.chunk.begin(), p.chunk.end(), chunk);
                if (it != p.chunk.end()) {
                    const auto j = static_cast<std::size_t>(it - p.chunk.begin());
                    c.tf = static_cast<i64>(p.tf[j]), c.score = contribution(t, j);
                }
            }
            out.push_back(c);
        }
        return out;
    }

    InvertedIndex index;
    double k1, b;
    ArrD idf;   ///< per term
    ArrD norm;  ///< per chunk: k1 · (1 − b + b · |d| / avgdl)
};

/// Cosine similarity of (1 + ln tf) · idf vectors, scored from the same inverted index.
class TFIDF {
  public:
    explicit TFIDF(const std::vector<Tokens>& chunks)
        : index(chunks), idf(index.df.map([N = static_cast<double>(index.N)](double df) { return std::log((1 + N) / (1 + df)) + 1.0; })), chunk_norm({index.N}) {
        for (i64 t = 0; t < idf.size(); ++t)
            for (std::size_t j = 0; j < index.postings[t].chunk.size(); ++j) chunk_norm[index.postings[t].chunk[j]] += square(weight(t, j));
        chunk_norm = sqrt(maximum(chunk_norm, 1e-12));
    }
    double weight(i64 term, std::size_t j) const { return (1 + std::log(index.postings[term].tf[j])) * idf[term]; }
    ArrD score(const Tokens& query) const {
        ArrD out({index.N});
        double q2 = 0;  // squared length of the query vector
        for (const auto& [term, tf] : tally(query)) {
            const i64 t = index.find(term);
            if (t < 0) continue;
            const double w = (1 + std::log(static_cast<double>(tf))) * idf[t];
            q2 += w * w;
            for (std::size_t j = 0; j < index.postings[t].chunk.size(); ++j) out[index.postings[t].chunk[j]] += w * weight(t, j);
        }
        return out / chunk_norm / std::max(std::sqrt(q2), 1e-12);
    }

    InvertedIndex index;
    ArrD idf;         ///< smoothed: ln((1 + N) / (1 + df)) + 1, never 0
    ArrD chunk_norm;  ///< length of each chunk's vector

  private:
    static double square(double x) { return x * x; }
};

// ---------------------------------------------------------------- dense references for gradient_check.cpp

/// The same formulas without an index: a (chunks, vocabulary) table of counts, most of them 0.
struct CountTable {
    ArrD tf, df;
    std::map<std::string, i64> vocab;
    explicit CountTable(const std::vector<Tokens>& chunks) {
        for (const Tokens& c : chunks)
            for (const std::string& t : c) vocab[t];
        i64 n = 0;
        for (auto& [term, id] : vocab) id = n++;
        tf = ArrD({static_cast<i64>(chunks.size()), n});
        for (i64 i = 0; i < tf.dim(0); ++i)
            for (const std::string& t : chunks[i]) tf(i, vocab[t]) += 1;
        df = sum((tf > 0.0).as<double>(), 0);
    }
};
inline ArrD bm25_bruteforce(const std::vector<Tokens>& chunks, const Tokens& query, double k1 = 1.2, double b = 0.75) {
    const CountTable m(chunks);
    const double N = static_cast<double>(m.tf.dim(0));
    const ArrD length = sum(m.tf, 1, true);  // (chunks, 1)
    ArrD wanted({m.df.size()});             // 1 for the terms of the query
    for (const std::string& t : query)
        if (m.vocab.count(t)) wanted[m.vocab.at(t)] = 1;
    const ArrD idf = log(1.0 + (N - m.df + 0.5) / (m.df + 0.5));
    const ArrD saturated = m.tf * (k1 + 1) / (m.tf + k1 * ((1 - b) + b * length / mean(length)));
    return matmul(saturated, wanted * idf);
}
inline ArrD tfidf_bruteforce(const std::vector<Tokens>& chunks, const Tokens& query) {
    const CountTable m(chunks);
    const double N = static_cast<double>(m.tf.dim(0));
    const ArrD idf = log((1 + N) / (1.0 + m.df)) + 1.0;
    const auto weights = [&](const ArrD& tf) { return tf.map([](double x) { return x > 0 ? 1 + std::log(x) : 0.0; }) * idf; };
    ArrD query_tf({idf.size()});
    for (const std::string& t : query)
        if (m.vocab.count(t)) query_tf[m.vocab.at(t)] += 1;
    const ArrD W = weights(m.tf), w = weights(query_tf);
    return matmul(W, w) / norm(W, 1) / std::max(norm(w), 1e-12);
}

}  // namespace rag
