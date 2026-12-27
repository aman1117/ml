#pragma once
/// @file
/// Vector search from scratch: exact brute force, IVF (k-means buckets) and product quantization
/// (PQ), with the recall / latency / memory trade-offs measured.
///
/// Once chunks are vectors, retrieval is "find the k rows of X (n, D) with the largest dot product
/// with q". Exact search is one matrix-vector product plus a partial sort:
///
///     scores = X q              (n)     n·D multiply-adds, reads all n·D floats
///     top-k  = one pass over the scores that keeps the k best in a small heap
///
/// At n = 319 chunks that takes microseconds and nothing else is worth discussing. At 100 million
/// vectors × 768 dims (307 GB in float32) it is impossible per query, and you need APPROXIMATE
/// nearest-neighbour (ANN) search, which trades a little recall for a lot of speed and/or memory:
///
///   IVF (inverted file): k-means the vectors into nlist clusters. At query time score the nlist
///       centroids, open only the nprobe closest clusters, and search exactly inside them. Speed-up
///       ≈ nlist / nprobe; misses happen when a true neighbour sits in a cluster you didn't open.
///   PQ (product quantization, Jégou et al. 2011): split each D-dim vector into m sub-vectors,
///       k-means each subspace to 256 centroids, and store only the m centroid ids: m BYTES per
///       vector instead of 4·D. Dot products are computed from an (m, 256) lookup table per query
///       ("asymmetric distance computation", ADC). Memory ÷ 4D/m; recall drops because vectors are
///       approximated. Re-scoring the top R candidates with the exact vectors recovers most of it.
///   HNSW (Malkov & Yashunin 2018, not built here): a layered proximity graph walked greedily; the
///       default in most vector databases. See the README.
///
/// index_benchmark.hpp measures all of this on our corpus and on 100,000 synthetic vectors; index.cpp runs it.

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "common/check.hpp"
#include "common/nd.hpp"
#include "common/stats.hpp"

namespace rag {

using namespace lab;

/// Positions of the k largest scores, best first (equal scores: smaller position first). The heap
/// holds the k best so far with the worst of them on top, so almost every score costs a single
/// comparison: O(n) in practice, and only the k winners are ever sorted.
template <class C> std::vector<i64> topk(const C& scores, i64 k) {
    using Entry = std::pair<double, i64>;  // (score, position)
    const auto better = [](const Entry& a, const Entry& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
    const i64 n = static_cast<i64>(scores.size());
    k = std::min(k, n);
    std::vector<Entry> best;
    for (i64 i = 0; i < k; ++i) best.push_back({scores[i], i});
    std::make_heap(best.begin(), best.end(), better);
    for (i64 i = k; k > 0 && i < n; ++i) {
        if (scores[i] <= best.front().first) continue;
        std::pop_heap(best.begin(), best.end(), better);
        best.back() = {scores[i], i};
        std::push_heap(best.begin(), best.end(), better);
    }
    std::sort_heap(best.begin(), best.end(), better);
    std::vector<i64> out;
    for (const Entry& e : best) out.push_back(e.second);
    return out;
}

class ExactIndex {
  public:
    explicit ExactIndex(ArrF X) : X(std::move(X)) {}
    ArrF scores(const ArrF& q) const { return matmul(X, q); }
    std::vector<i64> search(const ArrF& q, i64 k = 10) const { return topk(scores(q), k); }
    /// All queries at once, one per row of Q: a single matrix product. Returns ids (nq, k).
    ArrI search_all(const ArrF& Q, i64 k = 10) const {
        const ArrF S = matmul(Q, X.t());
        ArrI out({Q.dim(0), std::min(k, X.dim(0))});
        parallel_for(Q.dim(0), 1, [&](i64 lo, i64 hi) {
            for (i64 i = lo; i < hi; ++i) out.set_row(i, ArrI::from(topk(S.row(i), k)));
        });
        return out;
    }
    double bytes() const { return 4.0 * static_cast<double>(X.size()); }

    ArrF X;  ///< (n, D)
};

// ---------------------------------------------------------------- k-means

/// For each row of X: the best centroid, and how well it fits.
struct Assignment {
    std::vector<i64> cluster;
    std::vector<float> fit;
};
/// The nearest centroid has the largest x·c − |c|²/2, because |x − c|² = |x|² − 2 (x·c − |c|²/2).
/// `spherical` means all centroids have length 1; then x·c alone decides.
inline Assignment assign(const ArrF& X, const ArrF& C, bool spherical) {
    const i64 n = X.dim(0), k = C.dim(0), D = X.dim(1), batch = 20000;
    const ArrF Ct = C.t(), half = spherical ? ArrF({k}) : sum(C * C, 1) * 0.5f;
    Assignment out{std::vector<i64>(static_cast<std::size_t>(n)), std::vector<float>(static_cast<std::size_t>(n))};
    for (i64 start = 0; start < n; start += batch) {
        const i64 rows = std::min(batch, n - start);
        ArrF S({rows, k});
        gemm(rows, k, D, X.data() + start * D, Ct.data(), S.data());
        parallel_for(rows, 2000, [&](i64 lo, i64 hi) {
            for (i64 i = lo; i < hi; ++i) {
                float* s = S.data() + i * k;
                for (i64 c = 0; c < k; ++c) s[c] -= half[c];
                const i64 best = std::max_element(s, s + k) - s;
                out.cluster[start + i] = best, out.fit[start + i] = s[best];
            }
        });
    }
    return out;
}

struct KMeansOptions {
    int iters = 15;
    u64 seed = 0;
    bool spherical = true;  ///< cluster unit vectors by cosine
    i64 sample = 0;         ///< train on this many rows (0 = all)
};
struct KMeans {
    ArrF C;                       ///< (k, D) centroids
    std::vector<double> history;  ///< per iteration: mean cosine if spherical, else mean squared distance
};
/// Lloyd's algorithm with k-means++ seeding. spherical = true assigns by the largest dot product and
/// renormalises the centroids, which is what we want for IVF on normalised embeddings.
inline KMeans kmeans(ArrF X, i64 k, const KMeansOptions& o = {}) {
    Generator rng(o.seed);
    if (o.sample && X.dim(0) > o.sample) X = X.take(rng.choice(X.dim(0), o.sample, false));
    const i64 n = X.dim(0), D = X.dim(1);
    const ArrF x2 = sum(X * X, 1);
    KMeans out{ArrF({k, D}), {}};
    ArrF& C = out.C;
    // k-means++: each new centroid is drawn with probability ∝ its squared distance to the nearest
    // centroid chosen so far, so the seeds are spread out.
    ArrF d2({n}, std::numeric_limits<float>::max());
    i64 pick = rng.integers(n);
    for (i64 j = 0; j < k; ++j) {
        const ArrF c = X.row(pick);
        C.set_row(j, c);
        d2 = minimum(d2, maximum(x2 - 2.0f * matmul(X, c) + dot(c, c), 0.0f));
        const float total = sum(d2);
        if (j + 1 < k) pick = rng.choice((total > 0 ? d2 / total : ArrF({n}, 1.0f / static_cast<float>(n))).as<double>().vec());
    }
    for (int it = 0; it < o.iters; ++it) {
        const Assignment a = assign(X, C, o.spherical);
        double objective = 0;
        std::vector<i64> count(static_cast<std::size_t>(k));
        ArrF total({k, D});
        for (i64 i = 0; i < n; ++i) {
            objective += o.spherical ? a.fit[i] : std::max(x2[i] - 2 * a.fit[i], 0.0f);
            ++count[a.cluster[i]];
            for (i64 d = 0; d < D; ++d) total[a.cluster[i] * D + d] += X[i * D + d];
        }
        out.history.push_back(objective / static_cast<double>(n));
        std::vector<i64> empty;
        for (i64 c = 0; c < k; ++c) {
            if (count[c] == 0) empty.push_back(c);
            else C.set_row(c, total.row(c) / static_cast<float>(count[c]));
        }
        if (!empty.empty()) {  // start empty clusters again on random points
            const std::vector<i64> at = rng.choice(n, static_cast<i64>(empty.size()), false);
            for (std::size_t e = 0; e < empty.size(); ++e) C.set_row(empty[e], X.row(at[e]));
        }
        if (o.spherical) C /= norm(C, 1, true) + 1e-12f;
    }
    return out;
}

// ---------------------------------------------------------------- IVF

class IVFIndex {
  public:
    IVFIndex(const ArrF& X, i64 nlist, int iters = 15, u64 seed = 0, i64 train_size = 30000)
        : C(kmeans(X, nlist, {.iters = iters, .seed = seed, .spherical = true, .sample = train_size}).C), nlist(nlist), offsets(static_cast<std::size_t>(nlist) + 1) {
        const std::vector<i64> cluster = assign(X, C, true).cluster;
        ids = argsort(cluster);
        rows = X.take(ids);
        for (const i64 c : cluster) ++offsets[c + 1];
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    }
    /// Score the nprobe lists with the closest centroids. With fewer than k candidates in them the
    /// result is filled up with -1 ("nothing found").
    std::vector<i64> search(const ArrF& q, i64 k = 10, i64 nprobe = 8) const {
        const i64 D = q.size();
        std::vector<i64> candidates, found;
        std::vector<float> scores;
        for (const i64 c : topk(matmul(C, q), nprobe)) {
            const i64 lo = offsets[c], size = offsets[c + 1] - lo;
            candidates.insert(candidates.end(), ids.begin() + lo, ids.begin() + lo + size);
            scores.resize(candidates.size());
            gemm(size, 1, D, rows.data() + lo * D, q.data(), scores.data() + (candidates.size() - static_cast<std::size_t>(size)));
        }
        for (const i64 j : topk(scores, k)) found.push_back(candidates[j]);
        found.resize(static_cast<std::size_t>(k), -1);
        return found;
    }
    /// Average number of vectors scored per query (the work actually done).
    double average_scored(i64 nprobe) const { return static_cast<double>(nprobe) * static_cast<double>(ids.size()) / static_cast<double>(nlist); }

    ArrF C;                    ///< (nlist, D) centroids
    i64 nlist;
    std::vector<i64> offsets;  ///< list c holds the rows offsets[c] .. offsets[c + 1] - 1
    std::vector<i64> ids;      ///< original id of each stored row
    ArrF rows;                 ///< the vectors, stored list by list
};

// ---------------------------------------------------------------- PQ

class PQIndex {
  public:
    PQIndex(const ArrF& X, i64 m = 16, i64 ks = 256, int iters = 15, u64 seed = 0, i64 train_size = 20000)
        : m(m), ks(ks), sub(X.dim(1) / m), codebooks({m, ks, sub}), codes({X.dim(0), m}), X(X) {
        if (X.dim(1) % m != 0) throw std::invalid_argument("PQ: the dimension must be divisible by m");
        for (i64 j = 0; j < m; ++j) {
            const ArrF part = X.slice(j * sub, (j + 1) * sub, 1);
            const ArrF C = kmeans(part, ks, {.iters = iters, .seed = seed + static_cast<u64>(j), .spherical = false, .sample = train_size}).C;
            codebooks.set_row(j, C);
            const std::vector<i64> cluster = assign(part, C, false).cluster;
            for (i64 i = 0; i < X.dim(0); ++i) codes(i, j) = static_cast<u8>(cluster[i]);
        }
    }
    /// The stored approximation of every vector: its m centroids side by side.
    ArrF reconstruct() const {
        ArrF out(X.shape());
        for (i64 i = 0; i < codes.dim(0); ++i)
            for (i64 j = 0; j < m; ++j)
                for (i64 d = 0; d < sub; ++d) out(i, j * sub + d) = codebooks(j, codes(i, j), d);
        return out;
    }
    /// q · x̂ for every stored x̂. A dot product is a sum over the pieces, and each piece of x̂ is one
    /// of 256 centroids: so compute table(j, c) = q_j · codebook_j[c] once, then score a vector with
    /// m lookups. That reads m bytes per vector instead of 4·D.
    ArrF adc_scores(const ArrF& q) const {
        ArrF table({m, ks}), out({codes.dim(0)});
        for (i64 j = 0; j < m; ++j) gemm(ks, 1, sub, codebooks.data() + j * ks * sub, q.data() + j * sub, table.data() + j * ks);
        for (i64 i = 0; i < out.size(); ++i) {
            const u8* code = codes.data() + i * m;
            float s = 0;
            for (i64 j = 0; j < m; ++j) s += table[j * ks + code[j]];
            out[i] = s;
        }
        return out;
    }
    /// rerank > 0: take that many candidates by their codes, then score them with the exact vectors.
    std::vector<i64> search(const ArrF& q, i64 k = 10, i64 rerank = 0) const {
        const ArrF approximate = adc_scores(q);
        if (!rerank) return topk(approximate, k);
        const std::vector<i64> candidates = topk(approximate, rerank);
        std::vector<i64> out;
        for (const i64 j : topk(matmul(X.take(candidates), q), k)) out.push_back(candidates[j]);
        return out;
    }

    i64 m, ks, sub;   ///< pieces per vector, centroids per piece, numbers per piece
    ArrF codebooks;   ///< (m, ks, sub)
    Array<u8> codes;  ///< (n, m)
    ArrF X;           ///< kept ONLY for the optional exact re-scoring; real systems keep it on disk
};

// ---------------------------------------------------------------- measuring

/// Search for every row of Q. `search` maps one query to its ids.
template <class F> ArrI search_each(const ArrF& Q, F search) {
    std::vector<ArrI> rows;
    for (i64 i = 0; i < Q.dim(0); ++i) rows.push_back(ArrI::from(search(Q.row(i))));
    return stack(rows);
}
/// Fraction of the exact top-k that the approximate search also returned.
inline double recall_at_k(const ArrI& found, const ArrI& truth) {
    const i64 n = truth.dim(0), k = truth.dim(1);
    i64 hits = 0;
    for (i64 i = 0; i < n; ++i)
        for (i64 a = 0; a < k; ++a)
            for (i64 b = 0; b < found.dim(1); ++b) hits += truth(i, a) == found(i, b);
    return static_cast<double>(hits) / static_cast<double>(n * k);
}
/// Median time of one query in milliseconds, one query at a time, like the requests to a server
/// (batching queries is a different regime, made for throughput).
template <class F> double time_per_query(const ArrF& Q, F search, int repeats = 1) {
    std::vector<double> ms;
    for (int r = 0; r < repeats; ++r)
        for (i64 i = 0; i < Q.dim(0); ++i) {
            const ArrF q = Q.row(i);
            const double t = now();
            search(q);
            ms.push_back(1000 * (now() - t));
        }
    return median(ms);
}

struct Vectors {
    ArrF X, Q;  ///< the collection, and held-out queries from the same distribution
};
/// Clustered unit vectors ("topics" + noise), like real embeddings. spread = length of the noise
/// relative to the (unit) centre: 1.25 gives a cosine of about 0.62 to the centre, 0.39 between two
/// points of a cluster and 0 ± 0.09 between clusters. The clusters overlap a bit, so IVF has to
/// work for its recall (0.75 makes it trivial, 2.0 nearly uniform).
inline Vectors synthetic(i64 n, i64 D = 128, i64 n_clusters = 1000, double spread = 1.25, u64 seed = 0, i64 n_queries = 300) {
    Generator rng(seed);
    ArrF centers = randn<float>(rng, {n_clusters, D});
    centers /= norm(centers, 1, true);
    const auto draw = [&](i64 count) {
        const std::vector<i64> topic = rng.integers(0, n_clusters, static_cast<std::size_t>(count));
        ArrF out({count, D});
        std::vector<double> x(static_cast<std::size_t>(D));
        for (i64 i = 0; i < count; ++i) {
            double length = 0;
            for (i64 d = 0; d < D; ++d) {
                x[d] = centers(topic[i], d) + spread / std::sqrt(static_cast<double>(D)) * static_cast<float>(rng.standard_normal());
                length += x[d] * x[d];
            }
            for (i64 d = 0; d < D; ++d) out(i, d) = static_cast<float>(x[d] / std::sqrt(length));
        }
        return out;
    };
    Vectors v;
    v.X = draw(n);
    v.Q = draw(n_queries);
    return v;
}
/// Unit vectors in random directions: no structure at all.
inline Vectors uniform(i64 n, i64 D = 128, u64 seed = 0, i64 n_queries = 300) {
    Generator rng(seed);
    ArrF X = randn<float>(rng, {n + n_queries, D});
    X /= norm(X, 1, true);
    return {X.slice(0, n), X.slice(n, n + n_queries)};
}

}  // namespace rag
