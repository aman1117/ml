/// The check program of this folder: everything written by hand is compared with a brute-force or
/// numerical reference. Runs in about a second.
///
/// Part 1  the eval set: every gold evidence string in qa.jsonl occurs EXACTLY ONCE in its README,
///         inside the section it names (so labels can't silently rot when the READMEs change), and
///         chunk spans are exact slices of the source.
/// Part 2  gradients (double, central differences):
///           dL/dz of L2-normalisation,
///           InfoNCE with respect to the query AND passage embeddings (with extra hard negatives and a
///           false-negative mask),
///           the embedding bag + residual MLP encoder (E, W1, b1, W2) on its own,
///           the full pipeline: texts -> encoder -> InfoNCE loss -> every parameter.
/// Part 3  retrieval: BM25 and TF-IDF from the inverted index == a dense brute-force formula; recall,
///         precision, MRR, nDCG and RRF on hand-computed examples; the faithfulness metric flags an
///         invented sentence.
/// Part 4  vector indexes: heap top-k == full sort; IVF with nprobe = nlist == exact search; PQ's
///         lookup-table scores == dot products with the reconstructed vectors; spherical k-means never
///         lowers its objective.
///
/// Try breaking a line (e.g. drop the `- out.e * ...` term in l2_normalize_backward, or the `/ t` in
/// info_nce's dd) and re-run.
///
///     ./run rag/gradient_check
#include "rag/rag_pipeline.hpp"

using namespace rag;

namespace {

bool all_ok = true;
void report(const std::string& name, bool ok, const std::string& detail = "") {
    print("  {:56s} {:34s} {}", name, detail, ok ? "OK" : "FAIL");
    all_ok &= ok;
}

/// dL/d(param) by nudging one number at a time.
template <class F> ArrD numerical_grad(F loss, ArrD& param, double eps = 1e-5) {
    ArrD grad(param.shape());
    for (i64 i = 0; i < param.size(); ++i) {
        const double old = param[i];
        param[i] = old + eps;
        const double up = loss();
        param[i] = old - eps;
        const double down = loss();
        param[i] = old;
        grad[i] = (up - down) / (2 * eps);
    }
    return grad;
}
/// The error is ‖a − b‖ / (‖a‖ + ‖b‖) over the whole array.
void report_grad(const std::string& name, const ArrD& by_hand, const ArrD& numeric) {
    const double err = norm(by_hand - numeric) / std::max(1e-20, norm(by_hand) + norm(numeric));
    report(f("{} shape={}", name, shape_str(numeric.shape())), err < 1e-6, f("relative error = {:.2e}", err));
}

// ---------------------------------------------------------------- part 1

void check_eval_set() {
    print("Part 1: the eval set and the chunks\n");
    const std::vector<Question> qs = load_qa();
    const std::vector<std::string> problems = validate_qa(qs);
    for (const std::string& p : problems) print("    {}", p);
    report(f("qa.jsonl: {} questions, {} evidence strings", qs.size(), count_evidence(qs)), problems.empty(), "each found once, in its section");
    for (const Chunker& chunker : CHUNKERS) {
        const Chunks& chunks = get_chunks(chunker.name);
        const bool markdown = chunker.name.starts_with("markdown");
        const bool ok = std::all_of(chunks.begin(), chunks.end(), [&](const Chunk& c) {
            const Doc& d = *find_doc(c.doc);
            const bool one_section = d.section_at(c.span.start).span == d.section_at(c.span.end - 1).span;
            return cut(d.text, c.span) == c.body && c.text.ends_with(c.body) && (!markdown || one_section);
        });
        report("chunker " + chunker.name, ok, f("{} chunks, {}", chunks.size(), markdown ? "exact slices, 1 section" : "body == source slice"));
    }
}

// ---------------------------------------------------------------- part 2

/// Few buckets and dimensions, and weights larger than the initial ones, so that nothing is ~0.
Encoder<double> tiny_encoder(Generator& rng) {
    const ArrF idf = lab::uniform<float>(rng, 1, 3, {40});
    Encoder<double> enc({.n_buckets = 40, .dim = 6, .tau = 0.1}, idf);
    for (auto& [name, p] : enc.params()) *p = randn(rng, p->shape()) * 0.5;
    return enc;
}
template <class F> void compare_all(const std::string& name, Encoder<double>& enc, const Grads<double>& g, F loss) {
    const std::vector<ArrD> by_hand = {g.dense_E(enc.config.n_buckets), g.W1, g.b1, g.W2};
    const auto params = enc.params();
    for (std::size_t i = 0; i < params.size(); ++i) report_grad(name + "  " + params[i].first, by_hand[i], numerical_grad(loss, *params[i].second));
}

void check_losses(Generator& rng) {
    ArrD z = randn(rng, {4, 5});
    const ArrD G = randn(rng, {4, 5});  // the loss is sum(e * G), so dL/de = G
    report_grad("l2_normalize  dz", l2_normalize_backward(G, l2_normalize(z)), numerical_grad([&] { return sum(l2_normalize(z).e * G); }, z));

    ArrD q = l2_normalize(randn(rng, {4, 5})).e;
    ArrD d = l2_normalize(randn(rng, {6, 5})).e;  // 4 positives + 2 hard negatives
    Mask mask({4, 6});
    mask(0, 2) = 1;  // pretend passage 2 is a false negative for query 0
    const auto run = [&] { return info_nce(q, d, 0.1, &mask); };
    const InfoNCE<double> l = run();
    report_grad("info_nce  dq (queries)", l.dq, numerical_grad([&] { return run().loss; }, q));
    report_grad("info_nce  dd (positives + hard negatives)", l.dd, numerical_grad([&] { return run().loss; }, d));
}

void check_encoder(Generator& rng) {
    Encoder<double> enc = tiny_encoder(rng);
    const Bags bags = enc.bags({"the causal mask hides the future", "attention weights sum to one", "BM25 saturates term frequency", "gates in an LSTM"});
    const ArrD G = randn(rng, {bags.size(), enc.config.dim});
    Encoder<double>::Cache cache;
    enc.forward(bags, &cache);
    const Grads<double> g = enc.backward(G, bags, cache);
    const auto loss = [&] { return sum(enc.forward(bags) * G); };
    compare_all("encoder alone", enc, g, loss);
    const ArrD numeric = numerical_grad(loss, enc.E);
    double left_out = 0;  // the rows that the sparse gradient does not list must not matter at all
    for (i64 r = 0; r < enc.E.dim(0); ++r)
        if (!std::binary_search(g.rows.begin(), g.rows.end(), r)) left_out += norm(numeric.row(r));
    report("encoder  sparse dE: rows left out have gradient 0", left_out == 0, f("{} of {} rows touched", g.rows.size(), enc.E.dim(0)));
}

/// One encoder for queries and passages, then InfoNCE. The last passage is a hard negative.
void check_full_pipeline(Generator& rng) {
    Encoder<double> enc = tiny_encoder(rng);
    const Bags bags = enc.bags({"what hides the future", "do attention weights sum to one", "term frequency saturation",
                                "the causal mask sets future scores to minus infinity", "softmax rows of attention sum to one",
                                "BM25 saturates tf with k1", "LSTM forget gates scale the cell state"});
    const auto run = [&](Encoder<double>::Cache* cache) {
        const ArrD e = enc.forward(bags, cache);
        return info_nce(e.slice(0, 3), e.slice(3, 7), enc.config.tau);
    };
    Encoder<double>::Cache cache;
    const InfoNCE<double> l = run(&cache);
    compare_all("full pipeline (texts -> InfoNCE)", enc, enc.backward(concat<double>({l.dq, l.dd}), bags, cache), [&] { return run(nullptr).loss; });
}

// ---------------------------------------------------------------- part 3

void check_scoring() {
    const Chunks& chunks = get_chunks();
    const std::vector<Tokens> tokens = tokenize_all(texts_of(chunks));
    const std::vector<Tokens> queries = tokenize_all({"What does the causal mask do?", "why divide by sqrt d_k", "forget gate bias LSTM", "im2col matrix multiply", "a query with zzzunknownzzz words"});
    const auto worst = [&](auto fast, auto brute) {
        double diff = 0;
        for (const Tokens& q : queries) diff = std::max(diff, max_abs_diff(fast(q), brute(q)));
        return diff;
    };
    for (const auto& [k1, b] : std::vector<std::pair<double, double>>{{1.2, 0.75}, {2.0, 0.0}, {0.5, 1.0}}) {
        const BM25 bm(tokens, k1, b);
        const double diff = worst([&](const Tokens& q) { return bm.score(q); }, [&, k = k1, bb = b](const Tokens& q) { return bm25_bruteforce(tokens, q, k, bb); });
        report(f("BM25 inverted index == brute force (k1={}, b={})", k1, b), diff < 1e-9, f("max abs diff = {:.1e}", diff));
    }
    const TFIDF tf(tokens);
    const double diff = worst([&](const Tokens& q) { return tf.score(q); }, [&](const Tokens& q) { return tfidf_bruteforce(tokens, q); });
    report("TF-IDF inverted index == brute force", diff < 1e-9, f("max abs diff = {:.1e}", diff));
    const BM25 bm(tokens);
    const ArrD scores = bm.score(queries[0]);
    double explained = 0;
    for (const Contribution& c : bm.explain(queries[0], argmax(scores))) explained += c.score;
    report("BM25::explain contributions sum to the score", std::abs(explained - max(scores)) < 1e-9);
}

void check_metrics() {
    // Ranking 5, 2, 9, 1. Chunk 2 satisfies slot 0; chunks 1 and 7 satisfy slot 1.
    const Metrics m = evaluate_ranking({5, 2, 9, 1}, {{2}, {1, 7}});
    const double ndcg = (1 / std::log2(3) + 1 / std::log2(5)) / (1 + 1 / std::log2(3));
    const ArrD got = ArrD::of({m.recall1, m.recall3, m.recall5, m.precision3, m.precision5, m.mrr, m.ndcg10}), want = ArrD::of({0, 0.5, 1, 1.0 / 3, 2.0 / 5, 0.5, ndcg});
    report("recall / precision / MRR / nDCG on a hand example", max_abs_diff(got, want) < 1e-12, f("nDCG@10 = {:.4f}", m.ndcg10));
    report("nDCG = 1 when rank 1 satisfies both slots", std::abs(evaluate_ranking({7, 3}, {{2, 7}, {7}}).ndcg10 - 1) < 1e-12);
    const ArrD fused = rrf({{0, 1, 2}, {2, 0, 1}}, 3), by_hand = ArrD::of({1.0 / 61 + 1.0 / 62, 1.0 / 62 + 1.0 / 63, 1.0 / 63 + 1.0 / 61});
    report("reciprocal rank fusion", allclose(fused, by_hand) && argsort(-fused) == std::vector<i64>{0, 2, 1}, "fused order [0, 2, 1]");
    const Interval ci = bootstrap_ci(std::vector<double>(20, 0.5));
    report("bootstrap CI of a constant is a point", ci.mean == 0.5 && ci.lo == 0.5 && ci.hi == 0.5);

    const Chunk& c = get_chunks()[argmax(BM25(tokenize_all(texts_of(get_chunks()))).score(tokenize("causal mask")))];
    std::vector<std::string> words = split(c.body);
    words.resize(std::min<std::size_t>(12, words.size()));
    const Answer::Sentence copied{join(words, " "), {c.id}}, invented{"the mask was invented by Turing in 1950", {c.id}};
    Answer honest, liar;
    honest.sentences = {copied}, liar.sentences = {copied, invented};
    const double good = faithfulness(honest, get_chunks()), bad = faithfulness(liar, get_chunks());
    report("faithfulness: copied sentence 1.0, invented one flagged", good == 1 && bad == 0.5, f("{:.1f} and {:.1f}", good, bad));
}

// ---------------------------------------------------------------- part 4

void check_indexes() {
    Generator rng(0);
    ArrF X = randn<float>(rng, {3000, 32});
    X /= norm(X, 1, true);
    const ArrF Q = X.slice(0, 20) + 0.1f * randn<float>(rng, {20, 32});
    const ExactIndex exact(X);
    const ArrI truth = exact.search_all(Q);
    const auto by_sorting = [&](const ArrF& q) {
        std::vector<i64> order = argsort(-exact.scores(q));
        order.resize(10);
        return order;
    };
    report("heap top-k == full sort top-k", truth == search_each(Q, by_sorting));
    const IVFIndex ivf(X, 16, 5);
    const bool same = truth == search_each(Q, [&](const ArrF& q) { return ivf.search(q, 10, 16); });
    std::vector<i64> everything = ivf.search(Q.row(0), X.dim(0), 16);  // no vector may be lost or stored twice
    std::sort(everything.begin(), everything.end());
    report("IVF with nprobe = nlist == exact search", same && ArrI::from(everything) == arange(X.dim(0)), "16 lists, all probed");
    const PQIndex pq(X, 8, 16, 5);
    const double diff = max_abs_diff(pq.adc_scores(Q.row(0)), matmul(pq.reconstruct(), Q.row(0)));
    report("PQ lookup-table scores == q · reconstructed vectors", diff < 1e-5, f("max diff {:.1e}", diff));
    const std::vector<double> h = kmeans(X, 20, {.iters = 8}).history;
    bool rising = true;
    for (std::size_t i = 1; i < h.size(); ++i) rising &= h[i] >= h[i - 1] - 1e-6;
    report("spherical k-means objective never decreases", rising, f("mean cosine {:.3f} -> {:.3f}", h.front(), h.back()));
}

}  // namespace

int main() {
    check_eval_set();
    print("\nPart 2: gradients (numerical vs hand-written backward, double)\n");
    Generator rng(0);
    check_losses(rng);
    check_encoder(rng);
    check_full_pipeline(rng);
    print("\nPart 3: retrieval scoring and metrics\n");
    check_scoring();
    check_metrics();
    print("\nPart 4: vector indexes\n");
    check_indexes();
    print("\nGradient check {}", all_ok ? "PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
