/// Sparse retrieval at work (bm25.hpp): statistics of the inverted index, one query explained term by
/// term, and how much the two knobs k1 and b, the stemmer and the stopword list matter.
///
///     ./run rag/bm25
///     ./run rag/bm25 --query "why divide by sqrt d_k"
#include "rag/bm25.hpp"

#include "common/args.hpp"
#include "rag/retrieval_eval.hpp"

using namespace rag;

namespace {

void print_top5(const Chunks& chunks, const ArrD& scores, const BM25* explain, const Tokens& query) {
    const std::vector<i64> order = argsort(-scores);
    for (int r = 0; r < 5; ++r) {
        const Chunk& c = chunks[order[r]];
        print("  {}. {:6.{}f}  [{}] {}", r + 1, scores[c.id], explain ? 2 : 3, c.doc, utf8_prefix(c.section(), 48));
        if (!explain) continue;
        std::vector<std::string> parts;
        for (const Contribution& t : explain->explain(query, c.id))
            if (t.tf) parts.push_back(f("{}: tf {} counts as {:.2f} x idf {:.2f} = {:.2f}", t.term, t.tf, t.score / t.idf, t.idf, t.score));
        print("             {}", join(parts, ", "));
    }
}

/// Recall@5 on the answerable questions of qa.jsonl.
double recall5(const BM25& bm, const EvalSet& eval, bool stemming = true, bool drop_stopwords = true) {
    std::vector<double> r;
    for (const Question& q : answerable(eval.questions))
        r.push_back(evaluate_ranking(argsort(-bm.score(tokenize(q.question, stemming, drop_stopwords))), eval.relevant.at(q.id)).recall5);
    return average(r);
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "BM25 and TF-IDF: explain one query, then vary the settings.");
    const std::string query = args.str("--query", "What does the causal mask do?", "the question to explain");
    args.done();

    const Chunks& chunks = get_chunks();
    const std::vector<std::string> texts = texts_of(chunks);
    const std::vector<Tokens> tokens = tokenize_all(texts);
    const BM25 bm(tokens);
    const InvertedIndex& ix = bm.index;
    print("Inverted index over {} chunks (markdown+ctx): {:,} terms, {:,} postings, avg chunk length {:.1f} tokens", ix.N, ix.terms.size(), ix.n_postings(), ix.avgdl);
    std::vector<std::string> common;
    for (const i64 t : argsort(-ix.df)) {
        if (common.size() == 8) break;
        common.push_back(f("{} {:.0f}", ix.terms[t], ix.df[t]));
    }
    print("most common terms (df): {}", join(common, ", "));
    const i64 once = count_true(equal(ix.df, 1.0));
    print("terms in only one chunk: {:,} ({:.0%} of the vocabulary)", once, static_cast<double>(once) / static_cast<double>(ix.terms.size()));

    const Tokens q = tokenize(query);
    print("\nQuery: {!r}\n  tokens after lowercase / stopwords / stemming: {}", query, q);
    print("\nBM25 top 5 (k1={}, b={}):", bm.k1, bm.b);
    print_top5(chunks, bm.score(q), &bm, q);
    print("\nTF-IDF cosine top 5:");
    print_top5(chunks, TFIDF(tokens).score(q), nullptr, q);

    const EvalSet eval = load_eval();
    print("\nSensitivity on qa.jsonl ({} answerable questions): recall@5 of BM25", answerable(eval.questions).size());
    const std::vector<double> bs = {0.0, 0.25, 0.5, 0.75, 1.0};
    out("   k1 \\ b ");
    for (const double b : bs) out("{:7.2f}", b);
    print();
    for (const double k1 : {0.3, 0.6, 0.9, 1.2, 1.5, 2.0, 3.0}) {
        out("  {:6.1f}  ", k1);
        for (const double b : bs) out("{:7.3f}", recall5(BM25(tokens, k1, b), eval));
        print();
    }
    print("  (a sensitivity check, not tuning: the defaults k1=1.2, b=0.75 were fixed beforehand)");
    print("  stemming=off stopwords=removed: recall@5 = {:.3f}", recall5(BM25(tokenize_all(texts, false, true)), eval, false, true));
    print("  stemming=on  stopwords=kept   : recall@5 = {:.3f}", recall5(BM25(tokenize_all(texts, true, false)), eval, true, false));
}
