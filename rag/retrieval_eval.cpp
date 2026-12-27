/// Compare the retrievers of retrieval_eval.hpp on the questions of qa.jsonl: overall, per question
/// type, pair by pair, and for every way of cutting the corpus into chunks.
///
///     ./run rag/retrieval_eval
///     ./run rag/retrieval_eval --no-ablation
#include "rag/retrieval_eval.hpp"

#include "common/args.hpp"

using namespace rag;

namespace {

const std::vector<std::string> TYPES = {"keyword", "semantic", "multihop"};

std::string with_interval(const std::vector<double>& v) {
    const Interval ci = bootstrap_ci(v);
    return f("{:.3f} [{:.2f},{:.2f}]", ci.mean, ci.lo, ci.hi);
}

void compare_methods(const EvalSet& eval, const std::map<std::string, Scores>& res) {
    print("  {:14s} {:>9s} {:>17s} {:>9s} {:>6s} {:>17s} {:>8s}", "retriever", "recall@1", "recall@5", "recall@10", "P@5", "MRR", "nDCG@10");
    for (const std::string& m : METHODS) {
        const auto avg = [&](Metric k) { return mean_metric(res.at(m), eval, k); };
        print("  {:14s} {:9.3f} {:>18s} {:9.3f} {:6.3f} {:>18s} {:8.3f}", m, avg(&Metrics::recall1), with_interval(metric_values(res.at(m), eval, &Metrics::recall5)), avg(&Metrics::recall10),
              avg(&Metrics::precision5), with_interval(metric_values(res.at(m), eval, &Metrics::mrr)), avg(&Metrics::ndcg10));
    }
}

void compare_types(const EvalSet& eval, const std::map<std::string, Scores>& res, const std::map<std::string, i64>& count) {
    print("\nrecall@5 by question type [95% CI]:");
    out("  {:14s}", "retriever");
    for (const std::string& t : TYPES) out("{:>22s}", f("{} ({})", t, count.at(t)));
    print();
    std::vector<std::string> both;
    for (const std::string& m : METHODS) {
        out("  {:14s}", m);
        for (const std::string& t : TYPES) out("{:>22s}", with_interval(metric_values(res.at(m), eval, &Metrics::recall5, t)));
        print();
        const std::vector<double> r10 = metric_values(res.at(m), eval, &Metrics::recall10, "multihop");
        both.push_back(f("{} {:.0%}", m, static_cast<double>(std::count(r10.begin(), r10.end(), 1.0)) / static_cast<double>(r10.size())));
    }
    print("  multi-hop questions with BOTH evidence slots in the top 10: {}", join(both, ", "));
}

void compare_pairs(const EvalSet& eval, const std::map<std::string, Scores>& res) {
    print("\nPaired bootstrap on recall@5 (same questions, so the noise mostly cancels):");
    const std::vector<std::pair<std::string, std::string>> pairs = {{"hybrid", "bm25"}, {"hybrid", "dense"}, {"hybrid+rerank", "hybrid"}, {"bm25", "tfidf"}, {"dense", "bm25"}};
    for (const auto& [a, b] : pairs) {
        const PairedResult r = paired_bootstrap(metric_values(res.at(a), eval, &Metrics::recall5), metric_values(res.at(b), eval, &Metrics::recall5));
        print("  {:13s} - {:6s}: {:+.3f}  95% CI [{:+.3f}, {:+.3f}]  P(no improvement) = {:.3f}", a, b, r.diff.mean, r.diff.lo, r.diff.hi, r.p_no_gain);
    }
}

/// Can the reranker's P(relevant) be taken at its word? Sort all candidates by it (each scored by the
/// model that never saw its question) and compare the average P of a group with the share that is relevant.
void check_calibration(Retriever& ret, const EvalSet& eval, const QuestionWeights& weights) {
    struct Bin {
        double upto, p = 0, relevant = 0, n = 0;
    };
    std::vector<Bin> bins = {{0.05}, {0.1}, {0.2}, {0.4}, {1.0}};
    double n = 0, hits = 0;
    for (const Question& q : answerable(eval.questions)) {
        const std::vector<i64> candidates = ret.search("hybrid", q.question, N_CAND);
        const std::set<i64> relevant = any_slot(eval.relevant.at(q.id));
        const ArrD p = ret.rerank_scores(q.question, candidates, weights.at(q.id));
        for (i64 i = 0; i < p.size(); ++i) {
            Bin& b = *std::find_if(bins.begin(), bins.end(), [&](const Bin& x) { return p[i] < x.upto; });
            const double r = relevant.contains(candidates[i]);
            b.p += p[i], b.relevant += r, ++b.n, hits += r, ++n;
        }
    }
    print("\nis P(relevant) calibrated? {:.0f} candidates, {:.1%} of them relevant:", n, hits / n);
    print("  {:>12s} {:>10s} {:>7s} {:>9s}", "P(relevant)", "candidates", "mean P", "relevant");
    double from = 0;
    for (const Bin& b : bins) {
        if (b.n > 0) print("  {:>12s} {:10.0f} {:7.2f} {:9.2f}", f("{:.2f}-{:.2f}", from, b.upto), b.n, b.p / b.n, b.relevant / b.n);
        from = b.upto;
    }
}

/// The other chunkers with the same encoder. Every table cell is known to about ±0.1, but the paired
/// differences below it are sharper: all chunkers answer the same questions.
void ablation(const Encoder<float>& enc) {
    const std::vector<std::string> methods(METHODS.begin(), METHODS.begin() + 5);
    std::map<std::string, std::map<std::string, std::vector<double>>> recall;  // chunker -> method -> recall@5 of each question
    print("\nAblation: chunking strategy x retriever (recall@5 / nDCG@10)");
    out("  {:13s} {:>6s}", "chunker", "chunks");
    for (const std::string& m : methods) out("{:>16s}", m);
    print();
    for (const Chunker& c : CHUNKERS) {
        const EvalSet eval = load_eval(c.name);
        Retriever ret(c.name, enc);
        const std::map<std::string, Scores> res = run_all(ret, eval, cross_validate(ret, eval), methods);
        out("  {:13s} {:6d}", c.name, ret.chunks.size());
        for (const std::string& m : methods) {
            recall[c.name][m] = metric_values(res.at(m), eval, &Metrics::recall5);
            out("{:>16s}", f("{:.3f} / {:.3f}", average(recall[c.name][m]), mean_metric(res.at(m), eval, &Metrics::ndcg10)));
        }
        print();
    }
    print("\n  recall@5 minus that of {}, paired (* = the 95% interval does not contain 0; luck alone gives about 1 in 20)", DEFAULT_CHUNKER);
    for (const Chunker& c : CHUNKERS) {
        if (c.name == DEFAULT_CHUNKER) continue;
        out("  {:20s}", c.name);
        for (const std::string& m : methods) {
            const Interval d = paired_bootstrap(recall[c.name][m], recall[DEFAULT_CHUNKER][m]).diff;
            out("{:>16s}", f("{:+.3f} {}", d.mean, d.lo > 1e-9 || d.hi < -1e-9 ? "*" : " "));
        }
        print();
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Which retriever finds the evidence, for which kind of question, and how sure are we?");
    const bool skip_ablation = args.flag("--no-ablation", "only the default chunks");
    args.done();
    const double t0 = now();
    const EvalSet eval = load_eval();
    const std::vector<Question> asked = answerable(eval.questions);
    std::map<std::string, i64> count;
    for (const Question& q : eval.questions) ++count[q.type];
    Retriever ret;
    const QuestionWeights weights = cross_validate(ret, eval);
    const std::map<std::string, Scores> res = run_all(ret, eval, weights);
    print("qa.jsonl: {} answerable questions ({} keyword, {} semantic, {} multi-hop), {} unanswerable (used in rag_pipeline)", asked.size(), count["keyword"], count["semantic"], count["multihop"],
          count["unanswerable"]);
    print("chunks: {}, {} chunks; 95% bootstrap CIs over questions\n", DEFAULT_CHUNKER, ret.chunks.size());
    compare_methods(eval, res);
    compare_types(eval, res, count);
    compare_pairs(eval, res);

    print("\nreranker weights (trained on all answerable questions; features are 0..1):");
    std::vector<std::string> parts;
    for (std::size_t i = 0; i < FEATURES.size(); ++i) parts.push_back(f("{} {:+.2f}", FEATURES[i], ret.reranker[static_cast<i64>(i)]));
    print("  {}, bias {:+.2f}", join(parts, ", "), ret.reranker[ret.reranker.size() - 1]);
    check_calibration(ret, eval, weights);

    print("\nquestions where BM25 and dense disagree at recall@5:");
    for (const Question& q : asked) {
        const double b = res.at("bm25").at(q.id).recall5, d = res.at("dense").at(q.id).recall5;
        if (b != d) print("  {} wins {} ({:8s}) {}", b > d ? "bm25 " : "dense", q.id, q.type, utf8_prefix(q.question, 70));
    }
    if (!skip_ablation) ablation(ret.enc);
    print("\n({:.1f} s)", now() - t0);
}
