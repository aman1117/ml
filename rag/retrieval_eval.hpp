#pragma once
/// @file
/// Retrieval evaluation from scratch: which retriever finds the evidence, for which kind of
/// question, and how sure can we be with 57 questions?
///
/// Retrievers compared on qa.jsonl (all over the same chunks):
///   tfidf          cosine of (1 + ln tf)·idf vectors                          (bm25.hpp)
///   bm25           Okapi BM25, k1 = 1.2, b = 0.75                             (bm25.hpp)
///   dense          our bi-encoder, exact cosine search                        (embed.hpp)
///   hybrid         Reciprocal Rank Fusion of bm25 and dense (Cormack et al. 2009):
///                      RRF(d) = Σ_r 1 / (60 + rank_r(d))
///                  uses only RANKS, so a BM25 score of 14.2 and a cosine of 0.61 never have to be put
///                  on the same scale
///   hybrid+rerank  re-order hybrid's top 20 with a small learned "cross-feature" reranker: logistic
///                  regression on features of the (question, chunk) PAIR (BM25, cosine, idf-weighted
///                  term coverage, query-bigram phrase matches, terms in the heading path, RRF
///                  score). Trained with 5-fold cross-validation over questions, so no question is
///                  ever scored by a model that saw its labels.
///   hybrid+mmr     Maximal Marginal Relevance on hybrid's top 20: trade relevance for diversity
///                  (λ = 0.7), which can help multi-hop questions
///
/// Metrics, per answerable question and then averaged. A question has 1-2 evidence SLOTS, and a chunk
/// satisfies a slot if it covers at least half of the gold evidence span:
///   recall@k     fraction of slots satisfied by the top k            (did we find it?)
///   precision@k  fraction of the top k chunks that satisfy any slot  (how much noise?)
///   MRR          mean of 1 / rank of the first relevant chunk        (how high?)
///   nDCG@k       Σ gain_i / log2(i + 1) over the top k, divided by the same sum for the best possible
///                ranking; gain_i = number of NEW slots that chunk i satisfies
/// Uncertainty: 95% bootstrap confidence intervals (resample the questions with replacement 2,000
/// times), and a paired bootstrap for "is A better than B?".
///
/// retrieval_eval.cpp prints the whole comparison.

#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/stats.hpp"
#include "rag/bm25.hpp"
#include "rag/chunking.hpp"
#include "rag/embed.hpp"
#include "rag/index.hpp"

namespace rag {

inline const std::vector<std::string> METHODS = {"tfidf", "bm25", "dense", "hybrid", "hybrid+rerank", "hybrid+mmr"};
inline const std::vector<std::string> FEATURES = {"bm25/max", "cosine", "idf coverage", "bigram match", "heading coverage", "rrf"};
inline constexpr i64 RRF_K = 60, N_CAND = 20;

// ---------------------------------------------------------------- labels: evidence spans -> relevant chunks

/// Does the chunk contain at least half of the evidence?
inline bool covers(const Chunk& c, const Evidence& e) {
    if (c.doc != e.file || !e.span) return false;
    const i64 overlap = std::min(c.span.end, e.span->end) - std::max(c.span.start, e.span->start);
    return 2 * overlap >= e.span->size();
}
using Relevant = std::vector<std::set<i64>>;  ///< for each evidence slot, the ids of the chunks that satisfy it

inline Relevant relevance(const Question& q, const Chunks& chunks) {
    Relevant out;
    for (const Slot& slot : q.slots) {
        out.emplace_back();
        for (const Chunk& c : chunks)
            if (std::any_of(slot.begin(), slot.end(), [&](const Evidence& e) { return covers(c, e); })) out.back().insert(c.id);
    }
    return out;
}
/// The chunks that satisfy any slot.
inline std::set<i64> any_slot(const Relevant& slots) {
    std::set<i64> out;
    for (const std::set<i64>& s : slots) out.insert(s.begin(), s.end());
    return out;
}

/// The questions and, per question id, the relevant chunks of one chunking.
struct EvalSet {
    std::vector<Question> questions;
    std::map<std::string, Relevant> relevant;
};
inline EvalSet load_eval(const std::string& chunker = DEFAULT_CHUNKER) {
    EvalSet out{load_qa(), {}};
    for (const Question& q : out.questions) out.relevant[q.id] = relevance(q, get_chunks(chunker));
    return out;
}

// ---------------------------------------------------------------- metrics

/// The numbers of one question; averaged over the questions, `mrr` is the mean reciprocal rank.
struct Metrics {
    double recall1 = 0, recall3 = 0, recall5 = 0, recall10 = 0;
    double precision1 = 0, precision3 = 0, precision5 = 0, precision10 = 0;
    double mrr = 0, ndcg10 = 0;
};
/// Names one number of the struct: &Metrics::recall5.
using Metric = double Metrics::*;

/// Discounted cumulative gain: a gain at rank 1 counts fully, at rank 3 half, at rank 7 a third.
inline double dcg(const std::vector<i64>& gains) {
    double s = 0;
    for (std::size_t i = 0; i < gains.size(); ++i) s += static_cast<double>(gains[i]) / std::log2(static_cast<double>(i) + 2);
    return s;
}
/// Walk down a ranking: the gain of a chunk is the number of slots it satisfies for the first time.
inline std::vector<i64> gains_of(const std::vector<i64>& ranking, Relevant open) {
    std::vector<i64> out;
    for (const i64 c : ranking) out.push_back(static_cast<i64>(std::erase_if(open, [&](const std::set<i64>& slot) { return slot.contains(c); })));
    return out;
}
/// The best possible ranking: always take the chunk that satisfies the most open slots.
inline std::vector<i64> ideal_ranking(Relevant open) {
    const std::set<i64> relevant = any_slot(open);
    std::vector<i64> out;
    while (!open.empty()) {
        i64 best = -1, most = 0;
        for (const i64 c : relevant) {
            const i64 n = std::count_if(open.begin(), open.end(), [&](const std::set<i64>& slot) { return slot.contains(c); });
            if (n > most) most = n, best = c;
        }
        if (most == 0) break;  // no chunk satisfies the remaining slots
        std::erase_if(open, [&](const std::set<i64>& slot) { return slot.contains(best); });
        out.push_back(best);
    }
    return out;
}

/// All metrics of one ranked list of chunk ids.
inline Metrics evaluate_ranking(const std::vector<i64>& ranking, const Relevant& slots) {
    const std::set<i64> relevant = any_slot(slots);
    const auto top = [&](std::size_t k) { return std::vector<i64>(ranking.begin(), ranking.begin() + static_cast<i64>(std::min(k, ranking.size()))); };
    const auto at = [&](std::size_t k, double& recall, double& precision) {
        i64 satisfied = 0, hits = 0;
        for (const i64 g : gains_of(top(k), slots)) satisfied += g;
        for (const i64 c : top(k)) hits += relevant.contains(c);
        recall = static_cast<double>(satisfied) / static_cast<double>(slots.size());
        precision = static_cast<double>(hits) / static_cast<double>(k);
    };
    Metrics m;
    at(1, m.recall1, m.precision1), at(3, m.recall3, m.precision3), at(5, m.recall5, m.precision5), at(10, m.recall10, m.precision10);
    for (std::size_t i = 0; i < ranking.size() && m.mrr == 0; ++i)
        if (relevant.contains(ranking[i])) m.mrr = 1.0 / static_cast<double>(i + 1);
    const double best = dcg(gains_of(ideal_ranking(slots), slots));
    m.ndcg10 = best > 0 ? dcg(gains_of(top(10), slots)) / best : 0;
    return m;
}

struct Interval {
    double mean, lo, hi;
};
/// Means of 2,000 resamples (with replacement) of the values, sorted.
inline std::vector<double> bootstrap_means(const std::vector<double>& v, i64 n_boot = 2000, u64 seed = 0) {
    Generator rng(seed);
    std::vector<double> means, sample(v.size());
    for (i64 b = 0; b < n_boot; ++b) {
        for (double& x : sample) x = v[rng.integers(static_cast<i64>(v.size()))];
        means.push_back(average(sample));
    }
    std::sort(means.begin(), means.end());
    return means;
}
/// Mean and 95% percentile bootstrap interval.
inline Interval bootstrap_ci(const std::vector<double>& v) {
    const std::vector<double> means = bootstrap_means(v);
    return {average(v), percentile_sorted(means, 2.5), percentile_sorted(means, 97.5)};
}
/// Interval of mean(a - b) when a and b are scores on the SAME questions, and the share of resamples
/// in which a does not beat b (a one-sided bootstrap p-value).
struct PairedResult {
    Interval diff;
    double p_no_gain;
};
inline PairedResult paired_bootstrap(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> d;
    for (std::size_t i = 0; i < a.size(); ++i) d.push_back(a[i] - b[i]);
    const std::vector<double> means = bootstrap_means(d);  // sorted: the ones <= 0 come first
    const auto not_better = std::upper_bound(means.begin(), means.end(), 0.0) - means.begin();
    return {bootstrap_ci(d), static_cast<double>(not_better) / static_cast<double>(means.size())};
}

// ---------------------------------------------------------------- the retrieval system

/// Reciprocal Rank Fusion scores for n items from several rankings (best first).
inline ArrD rrf(const std::vector<std::vector<i64>>& rankings, i64 n, i64 k = RRF_K) {
    ArrD s({n});
    for (const std::vector<i64>& r : rankings)
        for (std::size_t i = 0; i < r.size(); ++i) s[r[i]] += 1.0 / static_cast<double>(k + 1 + static_cast<i64>(i));
    return s;
}
/// Neighbouring tokens: the phrases of two words.
inline std::set<std::pair<std::string, std::string>> bigrams(const Tokens& t) {
    std::set<std::pair<std::string, std::string>> out;
    for (std::size_t i = 0; i + 1 < t.size(); ++i) out.insert({t[i], t[i + 1]});
    return out;
}
inline double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

/// Everything needed to search one chunking of the corpus.
class Retriever {
  public:
    explicit Retriever(const std::string& chunker = DEFAULT_CHUNKER) : Retriever(chunker, get_embedder().enc) {}
    Retriever(const std::string& chunker, Encoder<float> encoder)
        : chunker(chunker), chunks(get_chunks(chunker)), enc(std::move(encoder)), tokens(tokenize_all(texts_of(chunks))), bm25(tokens), tfidf(tokens), index(enc.encode(texts_of(chunks))) {
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            const Tokens h = tokenize(chunks[i].heading);
            words_.push_back({{tokens[i].begin(), tokens[i].end()}, {h.begin(), h.end()}, bigrams(tokens[i])});
        }
    }

    /// What several stages need to know about a query, computed once.
    struct Query {
        Tokens tokens;
        ArrF vec;
        ArrD bm25, dense, rrf;                             ///< a score per chunk
        std::vector<i64> rank_bm25, rank_dense, rank_hybrid;  ///< chunk ids, best first
    };
    const Query& query(const std::string& question) {
        const auto it = cache_.find(question);
        if (it != cache_.end()) return it->second;
        Query q;
        q.tokens = tokenize(question);
        q.vec = enc.encode({question}).row(0);
        q.bm25 = bm25.score(q.tokens);
        q.dense = index.scores(q.vec).as<double>();
        q.rank_bm25 = argsort(-q.bm25), q.rank_dense = argsort(-q.dense);
        const auto top100 = [](const std::vector<i64>& r) { return std::vector<i64>(r.begin(), r.begin() + static_cast<i64>(std::min<std::size_t>(100, r.size()))); };
        q.rrf = rrf({top100(q.rank_bm25), top100(q.rank_dense)}, static_cast<i64>(chunks.size()));
        q.rank_hybrid = argsort(-q.rrf);
        return cache_[question] = std::move(q);
    }
    /// Forget a question, so that the next search does all the work again (to measure its time).
    void forget(const std::string& question) { cache_.erase(question); }

    /// Weight of each query term in the coverage features and in the extractive generator: its BM25
    /// idf (the largest one if no chunk has the term), divided by the sum over the query.
    std::map<std::string, double> term_shares(const Tokens& query) const {
        std::map<std::string, double> out;
        double total = 0;
        for (const std::string& t : unique_terms(query)) {
            const i64 k = bm25.index.find(t);
            total += out[t] = k >= 0 ? bm25.idf[k] : max(bm25.idf);
        }
        for (auto& [term, share] : out) share /= total;
        return out;
    }

    /// (candidates, 6): the features of each (question, chunk) pair, see FEATURES.
    ArrD features(const std::string& question, const std::vector<i64>& candidates) {
        const Query& q = query(question);
        const std::map<std::string, double> shares = term_shares(q.tokens);
        const auto phrases = bigrams(q.tokens);
        double top = 0;
        for (const i64 c : candidates) top = std::max(top, q.bm25[c]);
        ArrD F({static_cast<i64>(candidates.size()), static_cast<i64>(FEATURES.size())});
        for (i64 r = 0; r < F.dim(0); ++r) {
            const i64 c = candidates[r];
            const Words& w = words_[c];
            F(r, 0) = q.bm25[c] / (top + 1e-9);
            F(r, 1) = q.dense[c];
            for (const auto& [term, share] : shares) F(r, 2) += w.body.contains(term) * share, F(r, 4) += w.heading.contains(term) * share;
            const auto found = std::count_if(phrases.begin(), phrases.end(), [&](const auto& p) { return w.bigrams.contains(p); });
            F(r, 3) = static_cast<double>(found) / static_cast<double>(std::max<std::size_t>(1, phrases.size()));
            F(r, 5) = q.rrf[c] * RRF_K / 2;  // about 1 when both retrievers rank it first
        }
        return F;
    }
    /// P(relevant) for each candidate, with the weights w (6 features and a bias).
    ArrD rerank_scores(const std::string& question, const std::vector<i64>& candidates, const ArrD& w) {
        const ArrD F = features(question, candidates);
        return (matmul(F, w.slice(0, F.dim(1))) + w[F.dim(1)]).map(sigmoid);
    }
    /// Maximal Marginal Relevance: pick the next chunk with the largest
    /// λ·sim(q, d) - (1 - λ)·max_{already picked p} sim(d, p).
    std::vector<i64> mmr(const std::string& question, const std::vector<i64>& candidates, i64 k = 10, double lam = 0.7) {
        const Query& q = query(question);
        const i64 n = static_cast<i64>(candidates.size());
        const ArrD cosine = q.dense.take(candidates), fused = q.rrf.take(candidates);
        const double lo = min(cosine), hi = max(cosine);
        const ArrD wanted = 0.5 * (cosine - lo) / (hi - lo + 1e-9) + 0.5 * fused / (max(fused) + 1e-12);
        const ArrF E = index.X.take(candidates), sim = matmul(E, E.t());
        std::vector<i64> picked, out;
        while (static_cast<i64>(picked.size()) < std::min(k, n)) {
            i64 best = -1;
            double best_score = 0;
            for (i64 i = 0; i < n; ++i) {
                if (std::find(picked.begin(), picked.end(), i) != picked.end()) continue;
                double redundant = picked.empty() ? 0 : -1;
                for (const i64 p : picked) redundant = std::max(redundant, static_cast<double>(sim(i, p)));
                const double score = lam * wanted[i] - (1 - lam) * redundant;
                if (best < 0 || score > best_score) best = i, best_score = score;
            }
            picked.push_back(best);
            out.push_back(candidates[best]);
        }
        return out;
    }

    /// The top k chunk ids of one method. `w` = reranker weights (default: `reranker`).
    std::vector<i64> search(const std::string& method, const std::string& question, i64 k = 10, const ArrD* w = nullptr) {
        const Query& q = query(question);
        const auto first = [](const std::vector<i64>& r, i64 n) { return std::vector<i64>(r.begin(), r.begin() + std::min(n, static_cast<i64>(r.size()))); };
        if (method == "bm25") return first(q.rank_bm25, k);
        if (method == "tfidf") return first(argsort(-tfidf.score(q.tokens)), k);
        if (method == "dense") return first(q.rank_dense, k);
        if (method == "hybrid") return first(q.rank_hybrid, k);
        const std::vector<i64> candidates = first(q.rank_hybrid, N_CAND);
        if (method == "hybrid+mmr") return mmr(question, candidates, k);
        if (method != "hybrid+rerank") throw std::invalid_argument("unknown retriever " + method);
        std::vector<i64> out;
        for (const i64 i : argsort(-rerank_scores(question, candidates, w ? *w : reranker))) out.push_back(candidates[i]);
        return first(out, k);
    }

    std::string chunker;
    const Chunks& chunks;
    Encoder<float> enc;
    std::vector<Tokens> tokens;  ///< of each chunk
    BM25 bm25;
    TFIDF tfidf;
    ExactIndex index;            ///< the chunk embeddings
    ArrD reranker;               ///< weights for new questions, set by cross_validate()

  private:
    struct Words {
        std::set<std::string> body, heading;
        std::set<std::pair<std::string, std::string>> bigrams;
    };
    std::vector<Words> words_;  // of each chunk
    std::unordered_map<std::string, Query> cache_;
};

// ---------------------------------------------------------------- the reranker: logistic regression

/// Batch gradient descent on the mean logistic loss + L2 (not on the bias). No class re-weighting, on
/// purpose: then the output is meant to be a CALIBRATED probability that a chunk is relevant (about 1 in
/// 16 candidates is), which rag_pipeline.hpp uses to abstain. retrieval_eval.cpp checks the calibration.
inline ArrD train_logreg(const ArrD& X, const ArrD& y, double l2 = 1e-3, int steps = 2000, double lr = 1.0) {
    const i64 n = X.dim(0), D = X.dim(1);
    const ArrD Xb = concat<double>({X, ones({n, 1})}, 1), Xt = Xb.t();
    ArrD w({D + 1});
    for (int s = 0; s < steps; ++s) {
        const ArrD p = matmul(Xb, w).map(sigmoid);
        ArrD g = matmul(Xt, p - y) / static_cast<double>(n);
        for (i64 d = 0; d < D; ++d) g[d] += l2 * w[d];
        w -= g * lr;
    }
    return w;
}
/// Train on the top-20 candidates of these questions. Label 1 = satisfies an evidence slot.
inline ArrD train_reranker(Retriever& ret, const std::vector<Question>& qs, const EvalSet& eval) {
    std::vector<ArrD> X;
    std::vector<double> y;
    for (const Question& q : qs) {
        const std::vector<i64> candidates = ret.search("hybrid", q.question, N_CAND);
        const std::set<i64> relevant = any_slot(eval.relevant.at(q.id));
        X.push_back(ret.features(q.question, candidates));
        for (const i64 c : candidates) y.push_back(relevant.contains(c));
    }
    return train_logreg(concat(X), ArrD::from(y));
}

/// Deal the questions out to 5 folds in the order of their ids, answerable and unanswerable ones
/// separately, so that every fold gets both.
inline std::map<std::string, int> fold_of(const std::vector<Question>& qs, int n_folds = 5) {
    std::set<std::string> ids[2];
    for (const Question& q : qs) ids[q.answerable()].insert(q.id);
    std::map<std::string, int> out;
    for (const std::set<std::string>& group : ids) {
        int i = 0;
        for (const std::string& id : group) out[id] = i++ % n_folds;
    }
    return out;
}
using QuestionWeights = std::map<std::string, ArrD>;  ///< question id -> reranker weights to use for it

/// One reranker per fold, trained on the answerable questions of the OTHER folds. Also sets
/// ret.reranker, trained on all of them, for new questions.
inline QuestionWeights cross_validate(Retriever& ret, const EvalSet& eval, int n_folds = 5) {
    const std::map<std::string, int> folds = fold_of(eval.questions, n_folds);
    const std::vector<Question> all = answerable(eval.questions);
    std::vector<ArrD> w;
    for (int f = 0; f < n_folds; ++f) {
        std::vector<Question> others;
        for (const Question& q : all)
            if (folds.at(q.id) != f) others.push_back(q);
        w.push_back(train_reranker(ret, others, eval));
    }
    ret.reranker = train_reranker(ret, all, eval);
    QuestionWeights out;
    for (const Question& q : eval.questions) out[q.id] = w[folds.at(q.id)];
    return out;
}

// ---------------------------------------------------------------- running the comparison

using Scores = std::map<std::string, Metrics>;  ///< question id -> metrics

/// One retriever on all answerable questions. `weights` is needed for hybrid+rerank.
inline Scores run_method(Retriever& ret, const EvalSet& eval, const std::string& method, const QuestionWeights* weights = nullptr) {
    Scores out;
    for (const Question& q : eval.questions)
        if (q.answerable()) out[q.id] = evaluate_ranking(ret.search(method, q.question, 10, weights ? &weights->at(q.id) : nullptr), eval.relevant.at(q.id));
    return out;
}
/// Several retrievers; `weights` come from cross_validate().
inline std::map<std::string, Scores> run_all(Retriever& ret, const EvalSet& eval, const QuestionWeights& weights, const std::vector<std::string>& methods = METHODS) {
    std::map<std::string, Scores> out;
    for (const std::string& m : methods) out[m] = run_method(ret, eval, m, &weights);
    return out;
}
/// One metric of every question, or of the questions of one type.
inline std::vector<double> metric_values(const Scores& s, const EvalSet& eval, Metric metric, const std::string& type = "") {
    std::vector<double> out;
    for (const Question& q : eval.questions)
        if (q.answerable() && (type.empty() || q.type == type)) out.push_back(s.at(q.id).*metric);
    return out;
}
inline double mean_metric(const Scores& s, const EvalSet& eval, Metric metric, const std::string& type = "") { return average(metric_values(s, eval, metric, type)); }

}  // namespace rag
