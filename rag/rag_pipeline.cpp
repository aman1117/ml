/// The whole pipeline (rag_pipeline.hpp): evaluate it on qa.jsonl, or ask it a question.
///
///     ./run rag/rag_pipeline                                    (evaluate on qa.jsonl)
///     ./run rag/rag_pipeline "what does the causal mask do?"    (ask a question)
///     ./run rag/rag_pipeline --show-prompt "why divide by sqrt(d_k)?"
///     ./run rag/rag_pipeline --chunker fixed-chars              (cut the READMEs another way)
///     OPENAI_BASE_URL=http://localhost:11434/v1 RAG_MODEL=llama3.2 ./run rag/rag_pipeline
#include "rag/rag_pipeline.hpp"

#include "common/args.hpp"

using namespace rag;

namespace {

void ask(RAG& rag, const std::string& question, bool show_prompt) {
    const std::vector<Hit> hits = rag.retrieve(question);
    print("\nQ: {}\n", question);
    print("retrieved (hybrid BM25 + dense, RRF, then reranked):");
    for (std::size_t n = 0; n < hits.size(); ++n) {
        const Chunk& c = rag.ret.chunks[hits[n].chunk];
        print("  [{}] P(relevant) {:.2f}  {} > {}", n + 1, hits[n].p, c.doc, c.section());
    }
    if (show_prompt) print("\n--- prompt sent to an LLM (system prompt + this) ---\n{}\n--- end of prompt ---", rag.build_prompt(question, hits));
    const Answer a = rag.extractive(question, hits);
    print("\nextractive answer (confidence {:.2f}, abstain below {}):\n  {}", a.confidence, ABSTAIN_THRESHOLD, a.text);
    if (env_or("OPENAI_BASE_URL").empty()) return print("\n(no LLM: set OPENAI_BASE_URL [+ RAG_MODEL, OPENAI_API_KEY] to also ask one)");
    if (const std::optional<Answer> l = rag.llm(question, hits)) {
        print("\nLLM answer ({}):\n  {}", env_or("RAG_MODEL", "llama3.2"), l->text);
        if (!l->abstained) print("  faithfulness (overlap proxy): {:.2f}", faithfulness(*l, rag.ret.chunks));
    }
}

void print_summary(const std::string& name, const AnswerTable& rows, const EvalSet& eval) {
    const std::size_t asked = answerable(eval.questions).size();
    print("\n{}: {} answerable + {} unanswerable questions", name, asked, eval.questions.size() - asked);
    print("  {:22s} {:>18s}{:>10s}{:>10s}{:>10s}", "metric", "all", "keyword", "semantic", "multihop");
    const std::vector<std::pair<std::string, AnswerMetric>> metrics = {
        {"evidence in answer", &AnswerScores::evidence_hit}, {"gold-answer recall", &AnswerScores::gold_recall}, {"token F1", &AnswerScores::f1}, {"exact match", &AnswerScores::em},
        {"citation precision", &AnswerScores::cite_precision}, {"citation recall", &AnswerScores::cite_recall}, {"faithfulness", &AnswerScores::faithfulness}};
    for (const auto& [label, metric] : metrics) {
        const std::vector<double> all = known_values(rows, eval, metric);
        if (all.empty()) continue;  // "evidence in answer" only exists for extractive answers
        const Interval ci = bootstrap_ci(all);
        out("  {:22s} {:6.3f} [{:.2f},{:.2f}]", label, ci.mean, ci.lo, ci.hi);
        for (const char* type : {"keyword", "semantic", "multihop"}) {
            const std::vector<double> v = known_values(rows, eval, metric, type);
            out("{:>10s}", v.empty() ? "-" : f("{:.3f}", average(v)));
        }
        print();
    }
    const Summary s = summarize(rows, eval);
    print("  abstained on unanswerable: {:.0%}   wrongly abstained on answerable: {:.0%}   abstention accuracy: {:.0%}", s.abstained_unanswerable, s.abstained_answerable, s.abstention_accuracy);
}

void print_latency(const AnswerTable& rows) {
    std::vector<double> retrieve, generate;
    for (const auto& [id, r] : rows) retrieve.push_back(r.ms_retrieve), generate.push_back(r.ms_generate);
    print("  latency per question (CPU, one at a time): retrieve + rerank median {:.1f} ms (p90 {:.1f}), extractive generation median {:.1f} ms (p90 {:.1f})", median(retrieve),
          percentile(retrieve, 90), median(generate), percentile(generate, 90));
}

void print_sweep(const AnswerTable& rows, const EvalSet& eval) {
    print("\n  abstention threshold sweep (max reranker probability among retrieved chunks):");
    for (const double t : {0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5}) {
        const SweepPoint s = abstained_at(t, rows, eval);
        print("    threshold {:.2f}: abstains on {:4.0%} of unanswerable, {:4.0%} of answerable", s.threshold, s.unanswerable, s.answerable);
    }
    std::vector<std::string> parts;
    for (const Question& q : eval.questions)
        if (!q.answerable()) parts.push_back(f("{} {:.2f}", q.id, rows.at(q.id).confidence));
    print("  confidence of the unanswerable questions: {}", join(parts, ", "));
    print("  (honest caveat: the threshold {} was picked from such a sweep, on these same questions and an earlier version of the READMEs; with {} unanswerable questions "
          "these numbers are anecdotes, not estimates)", ABSTAIN_THRESHOLD, parts.size());
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Answer questions about the READMEs with citations, or abstain.");
    const bool show_prompt = args.flag("--show-prompt", "print what an LLM would get");
    const bool verbose = args.flag("--verbose", "print every eval answer");
    std::vector<std::string> chunkers;
    for (const Chunker& c : CHUNKERS) chunkers.push_back(c.name);
    const std::string chunker = args.choice("--chunker", DEFAULT_CHUNKER, chunkers, "how to cut the READMEs");
    const std::vector<std::string> question = args.positional("question", "ask this instead of running the evaluation");
    args.done();
    const double t0 = now();
    RAG rag{Retriever(chunker)};
    if (!question.empty()) return ask(rag, join(question, " "), show_prompt), 0;

    const AnswerTable rows = evaluate(rag, false, verbose);
    print_summary(f("Extractive generator (top {} chunks, abstain if max P(relevant) < {})", TOP_K, ABSTAIN_THRESHOLD), rows, rag.eval);
    print_latency(rows);
    print_sweep(rows, rag.eval);
    const std::string url = env_or("OPENAI_BASE_URL");
    if (url.empty()) {
        print("\n(LLM generator skipped: set OPENAI_BASE_URL, e.g. http://localhost:11434/v1 for Ollama, plus RAG_MODEL and OPENAI_API_KEY if needed)");
    } else {
        print("\nAsking the LLM at {} ({}) all {} questions ...", url, env_or("RAG_MODEL", "llama3.2"), rag.eval.questions.size());
        const AnswerTable answers = evaluate(rag, true, verbose);
        if (!answers.empty()) print_summary("LLM generator (same retrieval and prompt)", answers, rag.eval);
    }
    print("\n({:.1f} s)", now() - t0);
}
