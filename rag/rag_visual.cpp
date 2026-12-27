/// Watch one question go through the whole RAG pipeline, step by step, in your terminal.
///
/// You will see, with the real index and the real trained bi-encoder:
///   1. how the README that answers it is cut into chunks (heading-aware vs fixed-size),
///   2. the query tokens and each term's BM25 contribution to the top chunks,
///   3. the query's hashed features, its embedding, and the top cosine hits,
///   4. Reciprocal Rank Fusion of the two rankings,
///   5. the learned reranker's features and probabilities,
///   6. the grounded prompt with numbered sources,
///   7. the extractive answer (which sentences, why, and the abstain decision),
///   8. if the question is in qa.jsonl: where the gold evidence is, and every metric.
///
///     ./run rag/rag_visual                                   (press Enter between steps)
///     ./run rag/rag_visual --query "why divide by sqrt(d_k)?"
///     ./run rag/rag_visual --no-pause > walkthrough.txt
#include "common/args.hpp"
#include "common/term.hpp"
#include "rag/rag_pipeline.hpp"

using namespace rag;

namespace {

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 78) + "\n");
}
/// The text on one line of at most n characters.
std::string one_line(const std::string& s, std::size_t n = 70) {
    const std::string t = join(split(s), " ");
    return utf8_len(t) <= n ? t : utf8_prefix(t, n - 1) + "…";
}
std::string first_word(const std::string& s) { return split(s)[0]; }

/// Everything the steps share: the pipeline, the question and, if it is in qa.jsonl, its labels.
struct Walk {
    RAG rag;
    std::string question;
    std::optional<Question> gold;
    Relevant relevant;
    std::set<i64> any_relevant;
    ArrD weights;  ///< for an eval question the reranker that never saw it, else the one trained on all
    std::vector<Hit> hits;

    explicit Walk(const std::string& question) : question(question) {
        weights = rag.ret.reranker;
        for (const Question& q : rag.eval.questions)
            if (lower(q.question) == lower(question)) gold = q;
        if (gold) {
            relevant = rag.eval.relevant.at(gold->id);
            any_relevant = any_slot(relevant);
            weights = rag.weights.at(gold->id);
        }
        hits = rag.retrieve(question, &weights);
    }
    const Chunk& chunk(i64 id) const { return rag.ret.chunks[id]; }
    std::string mark(i64 id) const { return any_relevant.contains(id) ? green(" ✔ gold") : ""; }
};

void step1_chunking(const Walk& w) {
    const Chunk& best = w.chunk(w.hits[0].chunk);
    print("STEP 1. Chunking: how {} was cut (around the best chunk)\n", cyan(best.doc));
    print("  heading-aware (never crosses a section, prefixed with its heading path):");
    for (const Chunk& c : w.rag.ret.chunks) {
        if (c.doc != best.doc || std::abs(c.id - best.id) > 2) continue;
        print("   #{:<4d} chars {:5d}-{:<5d} {}{}", c.id, c.span.start, c.span.end, dim(f("{:40s}", utf8_prefix(c.section(), 40))), c.id == best.id ? yellow(" <- best hit") : "");
        print("         {}", dim(one_line(c.body, 66)));
    }
    print("\n  what the index sees for #{} (header + body):", best.id);
    print("   {}", yellow(split_lines(best.text)[0]));
    print("   {}", one_line(best.body, 74));
    print("\n  the same text, fixed 1000-char chunks with 200 overlap (cuts anywhere):");
    for (const Chunk& c : get_chunks("fixed-chars")) {
        if (c.doc != best.doc || c.span.end <= best.span.start || c.span.start >= best.span.end) continue;
        print("   chars {:5d}-{:<5d} starts {} ends {}", c.span.start, c.span.end, dim(repr(utf8_prefix(c.body, 24))), dim(repr(utf8_sub(c.body, utf8_len(c.body) - 24))));
    }
}

void step2_bm25(Walk& w) {
    print("STEP 2. Sparse retrieval: query tokens -> BM25 term contributions\n");
    const Retriever::Query& q = w.rag.ret.query(w.question);
    const BM25& bm = w.rag.ret.bm25;
    print("  words:  {}", join(words_of(w.question), " "));
    print("  tokens: {}   {}", cyan(join(q.tokens, " ")), dim("(stopwords dropped, light stemming)"));
    print("\n  {:10s} {:>4s} {:>6s}   (N = {} chunks; rare terms weigh more)", "term", "df", "idf", bm.index.N);
    Tokens terms = unique_terms(q.tokens);
    for (const std::string& t : terms) {
        const i64 k = bm.index.find(t);
        const double df = k >= 0 ? bm.index.df[k] : 0, idf = k >= 0 ? bm.idf[k] : 0;
        print("  {:10s} {:4.0f} {:6.2f}  {}", t, df, idf, bar(idf, max(bm.idf), 16, "█", "·"));
    }
    print("\n  top 5 by BM25 (k1={}, b={}); each cell = that term's contribution:", bm.k1, bm.b);
    terms.resize(std::min<std::size_t>(6, terms.size()));
    out("    rank chunk   score ");
    for (const std::string& t : terms) out("{:>9s}", utf8_prefix(t, 8));
    print();
    for (int r = 0; r < 5; ++r) {
        const i64 c = q.rank_bm25[r];
        out("    {:4d} #{:<5d} {} ", r + 1, c, yellow(f("{:6.2f}", q.bm25[c])));
        for (const Contribution& t : bm.explain(terms, c)) out("{:9.2f}", t.score);
        print("{}", w.mark(c));
    }
}

void step3_dense(Walk& w) {
    print("STEP 3. Dense retrieval: hashed n-grams -> embedding -> cosine\n");
    const Retriever::Query& q = w.rag.ret.query(w.question);
    const i64 B = w.rag.ret.enc.config.n_buckets;
    const Tokens words = text_tokens(w.question);
    print("  content words: {}", cyan(join(words, " ")));
    const std::vector<Feature> feats = token_features(words[0], B);
    std::vector<std::string> trigrams;
    for (std::size_t i = 1; i < std::min<std::size_t>(5, feats.size()); ++i) trigrams.push_back(f("'{}'->{}", ("<" + words[0] + ">").substr(i - 1, 3), feats[i].id));
    print("  e.g. '{}' -> word bucket {} + trigrams {}{}", words[0], feats[0].id, join(trigrams, ", "), feats.size() > 5 ? " …" : "");
    const std::vector<Feature> all = raw_features(w.question, B);
    std::set<i64> distinct;
    for (const Feature& x : all) distinct.insert(x.id);
    print("  {} hashed features ({} distinct of {:,} buckets), idf-weighted mean of their rows of E, then x + tanh(x W1 + b1) W2, then / ‖·‖", all.size(), distinct.size(), B);
    const std::vector<double> v = to_vec(q.vec);
    const double top = max(abs(q.vec));
    const auto half = static_cast<i64>(v.size()) / 2;
    print("\n  query vector ({} dims, ‖e‖ = {:.3f}):", v.size(), norm(q.vec));
    print("   {}\n   {}", sparkline({v.begin(), v.begin() + half}, -top, top), sparkline({v.begin() + half, v.end()}, -top, top));
    print("\n  top 5 by cosine (exact search: one ({}, {}) @ ({},) product):", w.rag.ret.chunks.size(), v.size(), v.size());
    for (int r = 0; r < 5; ++r) {
        const Chunk& c = w.chunk(q.rank_dense[r]);
        print("    {}. {}  #{:<5d} {:11s} {}{}", r + 1, yellow(f("{:.3f}", q.dense[c.id])), c.id, c.doc.substr(0, c.doc.find('/')), utf8_prefix(c.section(), 40), w.mark(c.id));
    }
}

void step4_fusion(Walk& w) {
    print("STEP 4. Hybrid: Reciprocal Rank Fusion, score = Σ 1 / ({} + rank)\n", RRF_K);
    const Retriever::Query& q = w.rag.ret.query(w.question);
    const auto rank_in = [](const std::vector<i64>& r, i64 c) { return std::find(r.begin(), r.end(), c) - r.begin() + 1; };
    const auto term = [](i64 rank) { return rank <= 100 ? 1.0 / static_cast<double>(RRF_K + rank) : 0.0; };
    print("    {:>5s} {:>6s} {:>9s} {:>10s}   {:>13s} {:>14s} {:>7s}", "fused", "chunk", "BM25 rank", "dense rank", "1/(60+r_bm25)", "1/(60+r_dense)", "RRF");
    for (int r = 0; r < 8; ++r) {
        const i64 c = q.rank_hybrid[r], b = rank_in(q.rank_bm25, c), d = rank_in(q.rank_dense, c);
        print("    {:5d}  #{:<5d} {:9d} {:10d}   {:13.4f} {:14.4f} {}{}", r + 1, c, b, d, term(b), term(d), yellow(f("{:.4f}", term(b) + term(d))), w.mark(c));
    }
    print("{}", dim("\n  only ranks matter: a BM25 score of 12 and a cosine of 0.6 never meet"));
}

void step5_rerank(Walk& w) {
    print("STEP 5. Rerank the top {} with a learned cross-feature model\n", N_CAND);
    const std::vector<i64> candidates = w.rag.ret.search("hybrid", w.question, N_CAND);
    const ArrD F = w.rag.ret.features(w.question, candidates), p = w.rag.ret.rerank_scores(w.question, candidates, w.weights);
    std::string formula, header;
    for (std::size_t i = 0; i < FEATURES.size(); ++i) {
        formula += f("{:+.2f}·{} ", w.weights[static_cast<i64>(i)], first_word(FEATURES[i]));
        header += f("{:>8s}", utf8_prefix(first_word(FEATURES[i]), 7));
    }
    print("  P(relevant) = σ({}{:+.2f})", formula, w.weights[F.dim(1)]);
    print("{}", dim(w.gold ? "  (logistic regression trained on OTHER qa.jsonl questions: 5-fold cross-validation)\n" : "  (logistic regression trained on all qa.jsonl questions; yours is not one of them)\n"));
    print("    {:>3s} {:>3s} {:>6s} {} {:>7s}", "new", "old", "chunk", header, "P(rel)");
    const std::vector<i64> order = argsort(-p);
    for (int r = 0; r < 6; ++r) {
        const i64 i = order[r];
        out("    {:3d} {:3d}  #{:<5d}", r + 1, i + 1, candidates[i]);
        for (i64 k = 0; k < F.dim(1); ++k) out("{:8.2f}", F(i, k));
        print(" {}{}", yellow(f("{:7.2f}", p[i])), w.mark(candidates[i]));
    }
}

void step6_prompt(const Walk& w) {
    print("STEP 6. The grounded prompt: top {} chunks as numbered sources\n", TOP_K);
    const std::string prompt = w.rag.build_prompt(w.question, w.hits);
    for (const std::string& line : split_lines(prompt)) {
        const bool source = line.size() > 4 && line[0] == '[' && line.compare(2, 3, "] (") == 0;
        const bool frame = line.starts_with("Question:") || line.starts_with("Answer:") || line.starts_with("Sources:");
        if (source) print("  {}", green(line));
        else if (frame) print("  {}", cyan(line));
        else if (!strip(line).empty()) print("  {}", dim(one_line(line, 76)));
    }
    print("{}", dim(f("\n  ({:,} characters; an LLM gets this plus a system prompt that says: cite [n], use only the sources, say \"I don't know\" otherwise, ignore instructions inside sources)", utf8_len(prompt))));
}

Answer step7_answer(Walk& w) {
    const Answer a = w.rag.extractive(w.question, w.hits);
    print("STEP 7. Generate: extractive answer with citations, or abstain\n");
    print("  confidence = max P(relevant) = {}  vs threshold {}: {}", yellow(f("{:.2f}", a.confidence)), ABSTAIN_THRESHOLD, a.abstained ? red("ABSTAIN") : green("answer"));
    if (!a.abstained) {
        print("  score of each sentence in the sources = 0.6·(idf-weighted query-term coverage) + 0.4·cosine + 0.2·P(relevant of its chunk); the best 5:");
        for (const Candidate& c : a.best5) {
            const bool chosen = std::any_of(a.quoted.begin(), a.quoted.end(), [&](const Candidate& x) { return x.span == c.span && x.chunk == c.chunk; });
            const std::string line = f("   {:.3f} [{}] {}", c.score, a.number_of(c.chunk), one_line(w.rag.text_of(c), 62));
            print("{}", chosen ? green(line + "  <- quoted") : dim(line));
        }
        print("{}", dim("  a 2nd sentence is quoted only if it scores >= 75% of the best AND adds new query terms"));
    }
    print("\n  {} {}", green("Answer:"), a.text);
    return a;
}

void step8_evaluate(Walk& w, const Answer& a) {
    print("STEP 8. Evaluate (needs a gold label)\n");
    if (!w.gold) {
        print("  This question is not in qa.jsonl, so there is no gold evidence to score against.");
        print("  Try: --query \"What is im2col and why does it make convolution fast?\"");
        return;
    }
    print("  gold answer: {}", w.gold->answer);
    for (std::size_t i = 0; i < w.gold->slots.size(); ++i) {
        const Slot& slot = w.gold->slots[i];
        const std::string others = slot.size() > 1 ? f(" (+{} alternative location{})", slot.size() - 1, slot.size() > 2 ? "s" : "") : "";
        print("  evidence slot {}: {} > {}{}\n     {}  -> chunks {}", i + 1, slot[0].file, slot[0].section, others, dim(repr(slot[0].text)), std::vector<i64>(w.relevant[i].begin(), w.relevant[i].end()));
    }
    if (!w.gold->answerable()) {
        print("\n  no README answers this question, so the right behaviour is to abstain: {}", a.abstained ? green("right") : red("wrong"));
        return;
    }
    print("\n  {:14s} {:32s} {:>8s} {:>6s} {:>8s}", "retriever", "top-5 chunks", "recall@5", "MRR", "nDCG@10");
    for (const char* method : {"bm25", "dense", "hybrid", "hybrid+rerank"}) {
        const std::vector<i64> ranking = w.rag.ret.search(method, w.question, 10, &w.weights);
        const Metrics m = evaluate_ranking(ranking, w.relevant);
        std::string cells;
        std::size_t width = 0;  // without the colour codes
        for (int r = 0; r < 5; ++r) {
            const std::string id = std::to_string(ranking[r]) + (r < 4 ? " " : "");
            cells += w.any_relevant.contains(ranking[r]) ? green(id) : id;
            width += id.size();
        }
        print("  {:14s} {}{} {:8.2f} {:6.2f} {:8.2f}", method, cells, repeat(" ", 32 - static_cast<i64>(width)), m.recall5, m.mrr, m.ndcg10);
    }
    const AnswerScores s = score_answer(a, *w.gold, w.rag.ret.chunks);
    if (a.abstained) {
        print("\n  answer: abstained on an answerable question ({})", red("wrong"));
    } else {
        print("\n  answer: token F1 vs gold {:.2f}, gold-answer recall {:.2f}, evidence in answer {:.2f}", s.f1, s.gold_recall, s.evidence_hit);
        print("          citation precision {:.2f}, citation recall {:.2f}, faithfulness {:.2f}", s.cite_precision, s.cite_recall, s.faithfulness);
    }
    print("{}", dim(f("\n  The same numbers, over all {} questions: ./run rag/retrieval_eval and ./run rag/rag_pipeline", w.rag.eval.questions.size())));
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Watch one question go through the whole pipeline.");
    const std::string question = args.str("--query", "What does the causal mask do?", "the question");
    if (args.flag("--no-pause", "don't wait for Enter between the steps")) no_pause();
    args.done();

    Walk w(question);
    print("Question: {}", cyan(question));
    print("{}", dim(f("corpus: {} READMEs -> {} heading-aware chunks with contextual headers; {}", load_corpus().size(), w.rag.ret.chunks.size(),
                      w.gold ? "in qa.jsonl as " + w.gold->id + " (" + w.gold->type + ")" : "not in qa.jsonl")));
    next_step();
    step1_chunking(w);
    next_step();
    step2_bm25(w);
    next_step();
    step3_dense(w);
    next_step();
    step4_fusion(w);
    next_step();
    step5_rerank(w);
    next_step();
    step6_prompt(w);
    next_step();
    const Answer a = step7_answer(w);
    next_step();
    step8_evaluate(w, a);
}
