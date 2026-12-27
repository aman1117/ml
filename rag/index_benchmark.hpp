#pragma once
/// @file
/// The benchmark of index.hpp: recall@10 against milliseconds per query and bytes per vector, one query
/// at a time. index.cpp prints it, make_figures.cpp draws it.
///
/// Three collections: the vectors of our corpus, 100,000 synthetic vectors with clusters (like real
/// embeddings), and 100,000 in random directions, without any structure.

#include "common/archive.hpp"
#include "rag/embed.hpp"
#include "rag/index.hpp"

namespace rag::benchmark {

inline const std::string RESULTS_PATH = repo_path("rag/index_results.bin");
inline constexpr i64 K = 10;  // neighbours per query

struct IvfRow {
    i64 nprobe;
    double recall, ms, scored;
};
struct IvfRun {
    double build_seconds;
    std::vector<IvfRow> rows;
};
inline IvfRun benchmark_ivf(const Vectors& v, const ArrI& truth, i64 nlist, const std::vector<i64>& nprobes) {
    const double t = now();
    const IVFIndex ivf(v.X, nlist);
    IvfRun out{now() - t, {}};
    for (const i64 p : nprobes) {
        if (p > nlist) continue;
        const auto search = [&](const ArrF& q) { return ivf.search(q, K, p); };
        out.rows.push_back({p, recall_at_k(search_each(v.Q, search), truth), time_per_query(v.Q.slice(0, 200), search), ivf.average_scored(p)});
    }
    return out;
}
inline ArrD table_of(const std::vector<IvfRow>& rows) {
    ArrD t({static_cast<i64>(rows.size()), 4});
    for (i64 i = 0; i < t.dim(0); ++i) t.set_row(i, ArrD::of({static_cast<double>(rows[i].nprobe), rows[i].recall, rows[i].ms, rows[i].scored}));
    return t;
}

inline void our_corpus(Archive& results) {
    const Encoder<float> enc = get_embedder().enc;
    std::vector<std::string> questions;
    for (const Question& q : load_qa()) questions.push_back(q.question);
    const Vectors v{enc.encode(texts_of(get_chunks())), enc.encode(questions)};
    const ExactIndex exact(v.X);
    const double ms = time_per_query(v.Q, [&](const ArrF& q) { return exact.search(q, K); }, 20);
    print("1. Our corpus: {} chunk vectors x D={} ({:.0f} KB), {} qa.jsonl questions as queries", v.X.dim(0), v.X.dim(1), exact.bytes() / 1024, v.Q.dim(0));
    print("   exact search: {:.0f} µs per query. Nothing to optimise here.", ms * 1000);
    const IvfRun ivf = benchmark_ivf(v, exact.search_all(v.Q, K), 16, {1, 2, 4, 8, 16});
    std::vector<std::string> parts;
    for (const IvfRow& r : ivf.rows) parts.push_back(f("nprobe {}: recall@10 {:.2f}", r.nprobe, r.recall));
    print("   IVF nlist=16: {}", join(parts, ", "));
    results.put("corpus_ivf", table_of(ivf.rows)), results.put("corpus_exact_ms", ms);
}

inline void product_quantization(const Vectors& v, const ArrI& truth, double exact_ms, Archive& results) {
    const i64 D = v.X.dim(1);
    print("   PQ (256 centroids per subspace; float32 = {} bytes/vector):", 4 * D);
    print("     {:>3s} {:>9s} {:>8s} {:>9s} {:>9s} {:>28s}", "m", "bytes/vec", "compress", "recall@10", "ms/query", "+ exact re-score of top 100");
    std::vector<double> all;
    for (const i64 m : {8, 16, 32}) {
        const double t = now();
        const PQIndex pq(v.X, m);
        const double built = now() - t;
        const auto codes_only = [&](const ArrF& q) { return pq.search(q, K); };
        const auto rescored = [&](const ArrF& q) { return pq.search(q, K, 100); };
        const ArrF few = v.Q.slice(0, 100);
        const double recall = recall_at_k(search_each(v.Q, codes_only), truth), ms = time_per_query(few, codes_only);
        const double recall2 = recall_at_k(search_each(v.Q, rescored), truth), ms2 = time_per_query(few, rescored), ratio = 4.0 * static_cast<double>(D) / static_cast<double>(m);
        print("     {:3d} {:9d} {:7.0f}x {:9.3f} {:9.3f} {:>28s}   (built in {:.1f} s)", m, m, ratio, recall, ms, f("recall {:.3f}, {:.2f} ms", recall2, ms2), built);
        for (const double x : {static_cast<double>(m), recall, ms, recall2, ms2, ratio}) all.push_back(x);
    }
    print("   Against {:.2f} ms for the exact scan: PQ adds up m table entries instead of {} products, and reads m bytes per", exact_ms, D);
    print("   vector instead of {}. Its main point is the memory: 16 to 64 times less.", 4 * D);
    results.put("pq", ArrD({static_cast<i64>(all.size()) / 6, 6}, all));
}

inline void synthetic_vectors(int part, const std::string& kind, const Vectors& v, Archive& results) {
    const ExactIndex exact(v.X);
    const i64 n = v.X.dim(0), nlist = round_even(std::sqrt(static_cast<double>(n)));
    const double t = now();
    const ArrI truth = exact.search_all(v.Q, K);
    const double batched = (now() - t) / static_cast<double>(v.Q.dim(0)) * 1000;
    const double one = time_per_query(v.Q.slice(0, 200), [&](const ArrF& q) { return exact.search(q, K); });
    print("\n{}. Synthetic {} unit vectors: n={:,} x D={} ({:.1f} MB float32), {} held-out queries", part, kind, n, v.X.dim(1), exact.bytes() / (1 << 20), v.Q.dim(0));
    print("   exact: {:.2f} ms per query one at a time ({:.3f} ms/query when all {} are batched into one matrix product)", one, batched, v.Q.dim(0));
    const IvfRun ivf = benchmark_ivf(v, truth, nlist, {1, 2, 4, 8, 16, 32, 64, 128});
    print("   IVF nlist={} (≈ √n), k-means on 30k samples, built in {:.1f} s:", nlist, ivf.build_seconds);
    print("     {:>6s} {:>9s} {:>9s} {:>8s} {:>15s}", "nprobe", "recall@10", "ms/query", "speed-up", "vectors scored");
    for (const IvfRow& r : ivf.rows) print("     {:6d} {:9.3f} {:9.3f} {:7.1f}x {:15,.0f}", r.nprobe, r.recall, r.ms, one / r.ms, r.scored);
    results.put(kind + "_exact_ms", one), results.put(kind + "_ivf", table_of(ivf.rows));
    if (kind == "clustered") product_quantization(v, truth, one, results);
}

/// Measure everything, print the tables, and save the numbers for make_figures.cpp.
inline void run(i64 n = 100000, i64 dim = 128) {
    Archive results;
    results.put("n", static_cast<double>(n)), results.put("dim", static_cast<double>(dim));
    our_corpus(results);
    synthetic_vectors(2, "clustered", synthetic(n, dim), results);
    synthetic_vectors(3, "uniform", uniform(n, dim), results);
    results.save(RESULTS_PATH);
    print("\nsaved {}", shown_path(RESULTS_PATH));
}

}  // namespace rag::benchmark
