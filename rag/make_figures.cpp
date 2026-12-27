/// Draw the pictures used in rag/README.md (saved to rag/images/).
///
/// Every number in every figure is computed here, by the same code that the other programs run:
///   - the corpus, the chunkers and the eval set (corpus.hpp, chunking.hpp, qa.jsonl),
///   - the trained bi-encoder (rag/embedder.bin; trained first if it is missing),
///   - every retriever on every chunking (retrieval_eval.hpp),
///   - the metrics of the whole pipeline and the abstention sweep (rag_pipeline.hpp),
///   - the vector-index benchmark (rag/index_results.bin; measured first if it is missing).
///
///     ./run rag/make_figures
#include "common/args.hpp"
#include "common/linalg.hpp"
#include "common/plot.hpp"
#include "rag/index_benchmark.hpp"
#include "rag/rag_pipeline.hpp"

using namespace rag;
using namespace lab::plot;

namespace {

const std::vector<std::string> TYPES = {"keyword", "semantic", "multihop"};
const std::map<std::string, std::string> DOC_COLORS = {{"mlp", "#1f77b4"}, {"cnn", "#ff7f0e"}, {"rnn", "#2ca02c"}, {"lstm", "#d62728"}, {"attention", "#9467bd"}, {"transformer", "#8c564b"}};
const std::map<std::string, std::string> METHOD_COLORS = {{"tfidf", "#bbbbbb"}, {"bm25", "#1f77b4"}, {"dense", "#ff7f0e"}, {"hybrid", "#2ca02c"}, {"hybrid+rerank", "#9467bd"}, {"hybrid+mmr", "#8c564b"}};
const std::string BLUE = "#1f77b4", ORANGE = "#ff7f0e", RED = "#d62728", GREY = "#555555";

void save(Figure& fig, const std::string& name) { fig.save("rag/images/" + name + ".svg"); }
Vec positions(std::size_t n) { return to_vec(arange(static_cast<i64>(n))); }
std::string shorten(const std::string& s, std::size_t n) { return utf8_len(s) <= n ? s : utf8_prefix(s, n - 1) + "…"; }

/// Bars with their bootstrap intervals (which are not symmetric).
void bars_with_ci(Axes& ax, const Vec& x, const std::vector<Interval>& v, double width, const std::string& face, const std::string& name) {
    Vec mean;
    for (const Interval& i : v) mean.push_back(i.mean);
    ax.bar(x, mean, width, color(face), label(name));
    for (std::size_t i = 0; i < x.size(); ++i) {
        ax.vline(x[i], v[i].lo, v[i].hi, color("#333333"), lw(1.1), zorder(3));
        for (const double y : {v[i].lo, v[i].hi}) ax.hline(y, x[i] - width / 5, x[i] + width / 5, color("#333333"), lw(1.1), zorder(3));
    }
}

// ---------------------------------------------------------------- 1. the pipeline

void fig_pipeline(const Retriever& ret, const Summary& s) {
    const std::string INDEX = "#dbe9f6", QUERY = "#ffe8cc", GENERATE = "#e3f4e1";
    i64 chars = 0;
    for (const Doc& d : load_corpus()) chars += d.size();
    Figure fig(16.5, 7.6);
    Axes& ax = fig.axes();
    ax.set_xlim(0, 17.6).set_ylim(0, 8.1).axis_off();
    ax.rect(0.1, 4.75, 17.4, 3.25, fc("#f7fbff"), ec("#9ecae1"), lw(1), zorder(0));
    ax.rect(0.1, 0.1, 17.4, 4.5, fc("#fffaf2"), ec("#fdd0a2"), lw(1), zorder(0));
    ax.text(0.35, 7.65, "INDEX TIME (offline, run again when the documents change)", fontsize(13), color("#3182bd"), bold(), va("center"));
    ax.text(0.35, 4.25, "QUERY TIME (per question)", fontsize(13), color("#e6550d"), bold(), va("center"));
    const auto box = [&](double x, double y, double w, double h, const std::string& face, const std::string& text) { ax.box(x, y, w, h, text, fc(face), fontsize(11.5)); };
    const auto arrow = [&](Point a, Point b) { ax.arrow(a, b, color("black"), lw(1.8), shrink(0)); };

    box(1.65, 6.1, 2.5, 1.1, INDEX, f("{} READMEs\n{:,} characters", load_corpus().size(), chars));
    box(5.45, 6.1, 3.0, 1.4, INDEX, f("chunk by heading\n+ contextual header\n{} chunks", ret.chunks.size()));
    box(9.95, 6.95, 4.0, 1.0, INDEX, f("inverted index (BM25)\n{:,} terms, {:,} postings", ret.bm25.index.terms.size(), ret.bm25.index.n_postings()));
    box(9.95, 5.45, 4.0, 1.0, INDEX, f("bi-encoder ({:.1f}M parameters)\n→ {} × {} unit vectors", static_cast<double>(ret.enc.n_params()) / 1e6, ret.index.X.dim(0), ret.index.X.dim(1)));
    box(15.2, 5.6, 3.5, 1.3, INDEX, "vector index\nexact here; IVF / PQ / HNSW\nwhen there are millions");
    arrow({2.9, 6.1}, {3.95, 6.1});
    arrow({6.95, 6.35}, {7.95, 6.85});
    arrow({6.95, 5.85}, {7.95, 5.5});
    arrow({11.95, 5.45}, {13.45, 5.55});

    box(1.2, 2.45, 1.7, 0.9, QUERY, "question");
    box(4.25, 3.35, 2.7, 0.95, QUERY, "BM25 top 100\n(inverted index)");
    box(4.25, 1.55, 2.7, 0.95, QUERY, "dense top 100\n(vector index, cosine)");
    box(7.45, 2.45, 2.2, 1.0, QUERY, "RRF fusion\nΣ 1/(60 + rank)");
    box(10.3, 2.45, 2.2, 1.35, QUERY, "rerank top 20\n(logistic regression\non pair features)");
    box(13.05, 2.45, 2.0, 1.35, GENERATE, f("prompt:\nsources [1]..[{}]\n+ question", TOP_K));
    box(16.0, 3.3, 2.7, 1.0, GENERATE, "generate + cite\n(extractive or LLM)");
    box(16.0, 1.6, 2.7, 1.0, GENERATE, f("or ABSTAIN if the best\nP(relevant) < {}", ABSTAIN_THRESHOLD));
    arrow({2.05, 2.65}, {2.9, 3.2});
    arrow({2.05, 2.25}, {2.9, 1.7});
    arrow({5.6, 3.2}, {6.35, 2.7});
    arrow({5.6, 1.7}, {6.35, 2.2});
    arrow({8.55, 2.45}, {9.2, 2.45});
    arrow({11.4, 2.45}, {12.05, 2.45});
    arrow({14.05, 2.75}, {14.65, 3.2});
    arrow({14.05, 2.15}, {14.65, 1.7});
    ax.text(8.8, 0.55, f("measured: retrieval with recall@k, MRR, nDCG   |   answers: evidence in answer {:.2f}, citation precision {:.2f}, faithfulness {:.2f}, abstention accuracy {:.0%}", s.evidence_hit,
                         s.cite_precision, s.faithfulness, s.abstention_accuracy),
            ha("center"), va("center"), fontsize(11.5), color("#444444"), bbox("#ece4f5", "#9e9ac8", 0.45));
    ax.set_title("The RAG pipeline in this folder (all numbers from the real system)", bold(), fontsize(15));
    save(fig, "pipeline");
}

// ---------------------------------------------------------------- 2. chunking

/// Section 3 of the LSTM README, cut by every strategy.
void draw_cuts(Axes& ax, const std::vector<Question>& qs) {
    const Doc& d = *find_doc("lstm/README.md");
    std::vector<i64> starts;  // of the subsections of section 3
    for (const Section& s : d.sections)
        if (s.level >= 3 && s.path[1].starts_with("3.")) starts.push_back(s.span.start);
    const i64 lo = starts.at(0) - 600, hi = starts.at(3) + 300;
    const auto n = static_cast<double>(CHUNKERS.size());
    std::vector<std::string> names;
    for (std::size_t row = 0; row < CHUNKERS.size(); ++row) {
        names.push_back(CHUNKERS[row].name);
        int j = 0;
        for (const Chunk& c : get_chunks(CHUNKERS[row].name)) {
            if (c.doc != d.name || c.span.end <= lo || c.span.start >= hi) continue;
            const double x0 = static_cast<double>(std::max(c.span.start, lo)), x1 = static_cast<double>(std::min(c.span.end, hi)), y = n - 1 - static_cast<double>(row) + (j % 2 ? 0.18 : -0.18);
            ax.rect(x0, y - 0.15, x1 - x0, 0.3, fc(j % 2 ? "#fdae6b" : "#6baed6"), ec("#222222"), lw(0.8));
            ++j;
        }
    }
    int k = 0;
    for (const Section& s : d.sections) {
        if (s.span.start <= lo || s.span.start >= hi) continue;
        const double x = static_cast<double>(s.span.start);
        const bool near_end = hi - s.span.start < 900;
        ax.axvline(x, color(GREY), ls("--"), lw(1));
        ax.text(x + (near_end ? -25 : 25), n - 0.35 + 0.36 * (k++ % 2), shorten(s.title, 28), fontsize(9.5), color("#333333"), va("center"), ha(near_end ? "right" : "left"), bbox("white", "none", 0.1), zorder(4));
    }
    for (const Question& q : qs)
        for (const Slot& slot : q.slots)
            for (const Evidence& e : slot) {
                if (e.file != d.name || !e.span || e.span->start <= lo || e.span->start >= hi) continue;
                const double x = static_cast<double>(e.span->start), w = static_cast<double>(e.span->size());
                ax.rect(x, -0.8, w, 0.25, fc(RED));
                ax.text(x + w / 2, -0.92, q.id, fontsize(10), color(RED), va("top"), ha("center"));
            }
    ax.text(static_cast<double>(lo) + 20, -1.45, "red = gold evidence spans of qa.jsonl questions", fontsize(10), color(RED), va("center"), bbox("white", "none", 0.1), zorder(4));
    ax.set_xlim(static_cast<double>(lo), static_cast<double>(hi)).set_ylim(-1.65, n + 0.35).spines("left", false);
    std::reverse(names.begin(), names.end());
    ax.set_yticks(positions(names.size()), names);
    ax.set_xlabel("character position in lstm/README.md (dashed lines = section headings)");
    ax.set_title(f("The same {:,} characters cut by each strategy\n(alternating colours = consecutive chunks)", hi - lo));
}

void fig_chunking(const std::vector<Question>& qs) {
    Figure fig(16, 5.8);
    const auto ax = fig.subplots(1, 2, {.width_ratios = {2.5, 1}});
    draw_cuts(*ax[0], qs);
    Vec x = positions(CHUNKERS.size()), left, right, cross, mid;
    std::vector<std::string> names;
    for (const Chunker& c : CHUNKERS) {
        const ChunkStats st = chunk_stats(get_chunks(c.name), qs);
        const double n = static_cast<double>(st.n), at = static_cast<double>(left.size());
        left.push_back(at - 0.2), right.push_back(at + 0.2);
        cross.push_back(100 * static_cast<double>(st.cross) / n), mid.push_back(100 * static_cast<double>(st.mid) / n);
        names.push_back(f("{}\n({})", c.name, st.n));
        ax[1]->text(at - 0.2, cross.back() + 1.2, f("{:.0f}", cross.back()), ha("center"), fontsize(9.5));
        ax[1]->text(at + 0.2, mid.back() + 1.2, f("{:.0f}", mid.back()), ha("center"), fontsize(9.5));
    }
    ax[1]->bar(left, cross, 0.4, color("#9467bd"), label("spans two sections")).bar(right, mid, 0.4, color("#8c564b"), label("ends in mid-sentence"));
    ax[1]->set_xticks(x, names, fontsize(9)).set_ylim(0, 112).set_ylabel("% of the chunks").legend(loc("upper right"));
    ax[1]->set_title("Bad cuts, whole corpus\n(number of chunks in brackets)");
    save(fig, "chunking");
}

// ---------------------------------------------------------------- 3. BM25

void fig_bm25(const Retriever& ret) {
    const InvertedIndex& ix = ret.bm25.index;
    Figure fig(17, 5);
    const auto ax = fig.subplots(1, 3);
    const Vec tf = linspace(0, 12, 200).vec();
    const std::vector<std::pair<double, std::string>> k1s = {{0.5, "#9ecae1"}, {1.2, BLUE}, {2.0, "#08519c"}, {5.0, "#08306b"}};
    for (const auto& [k1, c] : k1s) {
        Vec y;
        for (const double t : tf) y.push_back(t * (k1 + 1) / (t + k1));
        ax[0]->plot(tf, y, color(c), lw(2.2), label(f("BM25, $k_1$ = {}", k1)));
    }
    Vec tf1 = linspace(1, 12, 200).vec(), grows;
    for (const double t : tf1) grows.push_back(1 + std::log(t));
    ax[0]->plot(tf1, grows, "--", color(ORANGE), lw(2), label("TF-IDF: 1 + ln tf")).plot(tf, tf, ":", color("#999999"), lw(1.5), label("raw tf"));
    ax[0]->set_ylim(0, 7).set_xlabel("term frequency in the chunk (tf)").set_ylabel("contribution / idf").legend(loc("upper right"));
    ax[0]->set_title("Saturation: the 10th hit adds little\n(chunk of average length)");

    const Vec L = linspace(0.1, 4, 200).vec();
    const double bottom = 0.75, top = 2.25;
    Vec relative = (ix.length / ix.avgdl).vec();
    const Histogram h = histogram(relative, 30, 0, 4);
    const double most = *std::max_element(h.counts.begin(), h.counts.end());
    for (std::size_t i = 0; i < h.counts.size(); ++i) ax[1]->rect(h.edges[i], bottom, h.edges[i + 1] - h.edges[i], 1.4 * h.counts[i] / most, fc("#fde0c2"), zorder(0.5));
    const std::vector<std::pair<double, std::string>> bs = {{0.0, "#999999"}, {0.25, "#9ecae1"}, {0.75, BLUE}, {1.0, "#08306b"}};
    for (const auto& [b, c] : bs) {
        Vec y;
        for (const double l : L) y.push_back(3 * 2.2 / (3 + 1.2 * (1 - b + b * l)));
        ax[1]->plot(L, y, color(c), lw(2.2), label(f("b = {}", b)));
    }
    ax[1]->set_ylim(bottom, top).set_xlim(0, 4).set_xlabel("chunk length / average length (|d| / avgdl)").set_ylabel("contribution / idf   (tf = 3, $k_1$ = 1.2)").legend(loc("upper right"));
    ax[1]->set_title("Length normalisation: long chunks count less\n(orange: how long our chunks are)");

    const double N = static_cast<double>(ix.N);
    Vec df, bm, smooth;
    for (double d = 1; d <= N; ++d) df.push_back(d), bm.push_back(std::log(1 + (N - d + 0.5) / (d + 0.5))), smooth.push_back(std::log((1 + N) / (1 + d)) + 1);
    ax[2]->plot(df, bm, color(BLUE), lw(2.2), label("BM25 idf")).plot(df, smooth, "--", color(ORANGE), lw(2), label("TF-IDF idf (smoothed)"));
    std::map<i64, std::vector<std::string>> words;  // real terms; those with the same df share a point
    for (const char* t : {"attention", "lstm", "gradient", "im2col", "alibi", "softmax", "mask", "chinchilla"})
        if (const i64 k = ix.find(tokenize(t).at(0)); k >= 0) words[k ? static_cast<i64>(ix.df[k]) : 0].push_back(t);
    bool below = true;  // labels alternate between the two sides of the curve where points are close
    for (const auto& [d, names] : words) {
        const double x = static_cast<double>(d), y = std::log(1 + (N - x + 0.5) / (x + 0.5));
        ax[2]->plot({x}, {y}, "o", color("black"), ms(5), zorder(4));
        ax[2]->text(x, y, join(names, ", "), offset(below ? -7 : 7, below ? -9 : 6), ha(below ? "right" : "left"), va("center"), fontsize(10));
        below = !below;
    }
    ax[2]->set_xscale("log").set_xlabel(f("document frequency df (out of N = {} chunks)", ix.N)).set_ylabel("idf").legend(loc("upper right"));
    ax[2]->set_title("Rare terms count more\n(points: real terms of our index)");
    save(fig, "bm25_curves");
}

// ---------------------------------------------------------------- 4. the embedding space

/// The untrained encoder: the same initial weights as at step 0 of rag/embed.
Encoder<float> untrained(const Encoder<float>& enc) { return Encoder<float>(enc.config, enc.idf); }

struct Projection {
    ArrD xy;            ///< (n, 2)
    double var1, var2;  ///< share of the variance along each axis
};
/// Principal component analysis: the two directions in which the points spread the most.
Projection pca2(const ArrF& X) {
    const ArrD centered = X.as<double>() - mean(X.as<double>(), 0);
    const SVD s = svd(centered);
    const ArrD var = s.S * s.S / sum(s.S * s.S);
    return {matmul(centered, s.Vt.slice(0, 2).t()), var[0], var[1]};
}

void fig_embeddings(const Retriever& ret) {
    Figure fig(15, 6.6);
    const auto ax = fig.subplots(1, 2);
    const std::vector<std::pair<std::string, Encoder<float>>> models = {{"random init (hashed bag of n-grams)", untrained(ret.enc)}, {"trained bi-encoder", ret.enc}};
    std::vector<std::string> doc;
    for (const Chunk& c : ret.chunks) doc.push_back(c.doc.substr(0, c.doc.find('/')));
    for (int m = 0; m < 2; ++m) {
        const auto& [name, enc] = models[m];
        const ArrF X = enc.encode(texts_of(ret.chunks)), S = matmul(X, X.t());
        std::vector<double> same, different;
        for (i64 i = 0; i < S.dim(0); ++i)
            for (i64 j = 0; j < S.dim(1); ++j)
                if (i != j) (doc[i] == doc[j] ? same : different).push_back(S(i, j));
        Projection p = pca2(X);
        std::map<std::string, std::pair<Vec, Vec>> points;
        for (i64 i = 0; i < p.xy.dim(0); ++i) points[doc[i]].first.push_back(p.xy(i, 0)), points[doc[i]].second.push_back(p.xy(i, 1));
        // The sign of a component is arbitrary: turn the picture so that attention is on the right and cnn on top.
        const double fx = average(points["attention"].first) < 0 ? -1 : 1, fy = average(points["cnn"].second) < 0 ? -1 : 1;
        for (const std::string& d : DOC_NAMES) {
            for (double& v : points[d].first) v *= fx;
            for (double& v : points[d].second) v *= fy;
            ax[m]->scatter(points[d].first, points[d].second, ms(5.5), color(DOC_COLORS.at(d)), alpha(0.75), label(d));
        }
        ax[m]->set_title(f("{}\nmean cosine: same README {:.2f}, different README {:.2f}", name, average(same), average(different)));
        ax[m]->set_xlabel(f("PC 1 ({:.0%} of the variance)", p.var1)).set_ylabel(f("PC 2 ({:.0%})", p.var2));
        print("  {}: mean cosine same README {:.3f}, different README {:.3f}, PCA variance {:.1%} + {:.1%}", name, average(same), average(different), p.var1, p.var2);
    }
    ax[1]->legend(fontsize(10.5), loc("best"));
    fig.suptitle(f("{} chunk embeddings projected to 2D with PCA, coloured by source README", ret.chunks.size()));
    save(fig, "embedding_pca");
}

// ---------------------------------------------------------------- 5. training

void fig_infonce(const Trained& t) {
    Figure fig(18.5, 6);
    const auto ax = fig.subplots(1, 3, {.width_ratios = {1.2, 1.05, 1.05}});
    const History& h = t.history;
    Vec step, smooth;
    for (std::size_t i = 24; i < h.loss.size(); ++i) step.push_back(h.step[i]), smooth.push_back(average(Vec(h.loss.begin() + static_cast<i64>(i) - 24, h.loss.begin() + static_cast<i64>(i) + 1)));
    ax[0]->plot(h.step, h.loss, color("#c6dbef"), lw(0.8), label("loss per batch")).plot(step, smooth, color(BLUE), lw(2.2), label("loss, mean of 25"));
    ax[0]->axhline(std::log(128.0), ls(":"), color("#777777"), lw(1.2));
    ax[0]->text(h.step.back(), std::log(128.0) * 1.08, "chance: ln 128 = 4.85", ha("right"), va("bottom"), fontsize(10), color("#555555"));
    ax[0]->set_yscale("log").set_ylim(0.03, 8).set_xlabel("step (batch of 128 pairs)").set_ylabel("InfoNCE loss (log scale)");
    Axes& acc = ax[0]->twinx();
    acc.plot(h.val_step, h.val_acc, "o-", color(RED), lw(1.8), ms(4.5), label("held-out sections: top-1")).set_ylim(0, 1).set_ylabel("top-1 accuracy, held-out sections", color(RED));
    ax[0]->legend(loc("upper right"), anchor(0.985, 0.9)).set_title(f("Training: loss {:.2f} → {:.2f}, held-out top-1 {:.2f} → {:.2f}", smooth.front(), smooth.back(), h.val_acc.front(), h.val_acc.back()), fontsize(12.5));

    // Eight held-out sections: does each heading find its own paragraph?
    Generator rng(3);
    std::vector<Pair> chosen, shown;
    std::set<std::string> seen;
    for (const Pair& p : make_pairs(split_groups(corpus_units(), 0.1).val, rng, {"heading"}))
        if (!seen.contains(p.group) && !seen.contains(p.query)) chosen.push_back(p), seen.insert({p.group, p.query});  // one paragraph per section, distinct titles
    for (std::size_t i = 0; i < 8; ++i) shown.push_back(chosen[i * (chosen.size() - 1) / 7]);
    const std::vector<std::pair<std::string, Encoder<float>>> models = {{"random init", untrained(t.enc)}, {"trained", t.enc}};
    std::vector<std::string> titles, paragraphs;
    for (std::size_t i = 0; i < shown.size(); ++i) titles.push_back(shorten(shown[i].query, 30)), paragraphs.push_back(std::to_string(i + 1));
    for (int m = 0; m < 2; ++m) {
        const ArrF S = matmul(models[m].second.encode(column(shown, &Pair::query)), models[m].second.encode(column(shown, &Pair::passage)).t());
        const i64 n = S.dim(0);
        const double right = mean(equal(argmax(S, 1), arange(n)));
        double diagonal = 0, rest = 0;
        for (i64 i = 0; i < n; ++i)
            for (i64 j = 0; j < n; ++j) (i == j ? diagonal : rest) += S(i, j) / static_cast<double>(i == j ? n : n * (n - 1));
        Axes& a = *ax[m + 1];
        a.imshow(S, cmap("viridis"), vmin(-0.1), vmax(1), cell_text(2), fontsize(9), auto_aspect());
        for (i64 i = 0; i < n; ++i) a.rect(static_cast<double>(i) - 0.5, static_cast<double>(i) - 0.5, 1, 1, fc("none"), ec("#ff5555"), lw(1.6), zorder(2));
        a.set_xticks(positions(shown.size()), paragraphs).set_yticks(positions(shown.size()), m == 0 ? titles : paragraphs, fontsize(9.5)).set_xlabel("paragraph of heading number ...");
        a.set_title(f("{}: cosine(heading, paragraph)\nlargest value of the row is the right one: {:.0%}", models[m].first, right), fontsize(12.5));
        print("  {}: held-out heading -> paragraph, diagonal argmax {:.0%}, mean diagonal cosine {:.2f}, mean off-diagonal {:.2f}", models[m].first, right, diagonal, rest);
    }
    ax[2]->colorbar();
    save(fig, "infonce");
}

// ---------------------------------------------------------------- 6. and 7. retrievers and chunkers

void fig_retrievers(const EvalSet& eval, const std::map<std::string, Scores>& res) {
    Figure fig(17, 5.6);
    const auto ax = fig.subplots(1, 2, {.width_ratios = {2.2, 1}});
    std::vector<std::string> groups;
    for (const std::string& t : TYPES) groups.push_back(f("{} ({} questions)", t, std::count_if(eval.questions.begin(), eval.questions.end(), [&](const Question& q) { return q.type == t; })));
    groups.push_back(f("all ({})", answerable(eval.questions).size()));
    const double w = 0.8 / static_cast<double>(METHODS.size());
    for (std::size_t i = 0; i < METHODS.size(); ++i) {
        const Scores& s = res.at(METHODS[i]);
        std::vector<Interval> v;
        for (const char* type : {"keyword", "semantic", "multihop", ""}) v.push_back(bootstrap_ci(metric_values(s, eval, &Metrics::recall5, type)));
        Vec x = positions(4);
        for (double& p : x) p += (static_cast<double>(i) - static_cast<double>(METHODS.size()) / 2 + 0.5) * w;
        bars_with_ci(*ax[0], x, v, w * 0.94, METHOD_COLORS.at(METHODS[i]), METHODS[i]);
        const std::vector<double> ks = {1, 3, 5, 10};
        ax[1]->plot(ks, Vec{mean_metric(s, eval, &Metrics::recall1), mean_metric(s, eval, &Metrics::recall3), mean_metric(s, eval, &Metrics::recall5), mean_metric(s, eval, &Metrics::recall10)}, "o-",
                    color(METHOD_COLORS.at(METHODS[i])), lw(2), label(METHODS[i]));
    }
    ax[0]->set_xticks(positions(4), groups).set_ylim(0, 1.3).set_yticks({0, 0.2, 0.4, 0.6, 0.8, 1.0}).set_ylabel("recall@5 (95% bootstrap interval)").legend(ncol(3), loc("upper right"));
    ax[0]->set_title("Which retriever finds the gold evidence in its top 5?");
    ax[1]->set_xscale("log").set_xticks({1, 3, 5, 10}, {"1", "3", "5", "10"}).set_xlabel("k (chunks retrieved)").set_ylabel("recall@k, all answerable questions").legend(loc("lower right"));
    ax[1]->set_title("Recall grows with k");
    save(fig, "retrievers");
}

void fig_ablation(const Encoder<float>& enc) {
    const std::vector<std::string> methods(METHODS.begin(), METHODS.begin() + 5);
    ArrD M({static_cast<i64>(CHUNKERS.size()), static_cast<i64>(methods.size())});
    std::vector<std::string> rows, cols;
    std::size_t asked = 0;
    for (i64 r = 0; r < M.dim(0); ++r) {
        const EvalSet eval = load_eval(CHUNKERS[r].name);
        Retriever ret(CHUNKERS[r].name, enc);
        const std::map<std::string, Scores> res = run_all(ret, eval, cross_validate(ret, eval), methods);
        for (i64 c = 0; c < M.dim(1); ++c) M(r, c) = mean_metric(res.at(methods[c]), eval, &Metrics::recall5);
        rows.push_back(CHUNKERS[r].name);
        asked = answerable(eval.questions).size();
    }
    for (const std::string& m : methods) cols.push_back(replace_all(m, "+", "\n+"));
    Figure fig(10.5, 5.2);
    Axes& ax = fig.axes();
    ax.imshow(M, cmap("Greens"), vmin(min(M) - 0.1), vmax(max(M) + 0.15), auto_aspect());
    const ArrD best = max(M, 0);
    for (i64 r = 0; r < M.dim(0); ++r)
        for (i64 c = 0; c < M.dim(1); ++c) {
            const bool top = M(r, c) == best[c];
            const auto weight = top ? bold() : zorder(3);
            ax.text(static_cast<double>(c), static_cast<double>(r), f("{:.3f}", M(r, c)), ha("center"), va("center"), fontsize(12.5), color("#111111"), weight);
            if (top) ax.rect(static_cast<double>(c) - 0.47, static_cast<double>(r) - 0.46, 0.94, 0.92, fc("none"), ec("#111111"), lw(1.6), zorder(2));
        }
    ax.set_xticks(positions(cols.size()), cols).set_yticks(positions(rows.size()), rows).set_xlabel("retriever").set_ylabel("chunking strategy").colorbar("recall@5");
    ax.set_title(f("Chunking × retriever: recall@5 on {} questions (framed = best of the column)\nEach value is known to about ±0.1: most of these differences are noise", asked), fontsize(12.5));
    save(fig, "ablation");
}

// ---------------------------------------------------------------- 8. vector indexes

void fig_ann(const Archive& r) {
    Figure fig(16, 5.8);
    const auto ax = fig.subplots(1, 2, {.width_ratios = {1.25, 1}});
    const std::vector<std::pair<std::string, std::string>> kinds = {{"clustered", BLUE}, {"uniform", "#999999"}};
    for (const auto& [kind, c] : kinds) {
        const ArrD t = r.get<double>(kind + "_ivf");  // columns: nprobe, recall, ms, vectors scored
        ax[0]->plot(t.col(2), t.col(1), "o-", color(c), lw(2), label("IVF, " + kind + " vectors"));
        if (kind == "clustered")
            for (i64 i = 0; i < t.dim(0); ++i) ax[0]->text(t(i, 2), t(i, 1), i == 0 ? "nprobe 1" : f("{:.0f}", t(i, 0)), offset(0, 9), ha("center"), fontsize(9.5), color(c));
    }
    const ArrD pq = r.get<double>("pq");  // columns: m, recall, ms, recall and ms with re-scoring, compression
    ax[0]->plot({r.number("clustered_exact_ms")}, {1.0}, "s", color("black"), ms(9), label("exact"));
    ax[0]->plot(pq.col(2), pq.col(1), "^", color(ORANGE), ms(9), label("PQ (codes only)")).plot(pq.col(4), pq.col(3), "v", color(RED), ms(9), label("PQ + exact re-score of its top 100"));
    for (i64 i = 0; i < pq.dim(0); ++i) ax[0]->text(pq(i, 2), pq(i, 1), f("m = {:.0f}", pq(i, 0)), offset(8, -3), fontsize(9.5), color("#b35900"));
    const i64 D = static_cast<i64>(r.number("dim"));
    ax[0]->set_xscale("log").set_ylim(0, 1.12).set_yticks({0, 0.2, 0.4, 0.6, 0.8, 1.0}).set_xlabel("milliseconds per query (one query at a time)").set_ylabel("recall@10 against exact search").legend(loc("lower right"));
    ax[0]->set_title(f("{:,.0f} vectors × {} numbers: speed against recall", r.number("n"), D));

    Vec bytes = {4.0 * static_cast<double>(D)};
    std::vector<std::string> names = {"float32"}, faces = {"#222222"}, notes = {f("{} bytes\nrecall 1.00", 4 * D)};
    for (i64 i = 0; i < pq.dim(0); ++i) {
        bytes.push_back(pq(i, 0)), names.push_back(f("PQ, m = {:.0f}", pq(i, 0))), faces.push_back(ORANGE);
        notes.push_back(f("{:.0f} bytes\nrecall {:.2f}\n(+ re-score {:.2f})", pq(i, 0), pq(i, 1), pq(i, 3)));
    }
    ax[1]->bar(names, bytes, 0.75, colors(faces)).set_yscale("log").set_ylim(4, 3000).set_ylabel("bytes per vector (log scale)");
    for (std::size_t i = 0; i < bytes.size(); ++i) ax[1]->text(static_cast<double>(i), bytes[i] * 1.12, notes[i], ha("center"), va("bottom"), fontsize(10));
    ax[1]->set_title(f("Memory: 100M vectors = {:.0f} GB in float32, {:.1f} GB as PQ with m = 16", 100e6 * 4 * static_cast<double>(D) / 1e9, 100e6 * 16 / 1e9), fontsize(12.5));
    save(fig, "ann_tradeoff");
}

// ---------------------------------------------------------------- 9. answers

void fig_end_to_end(const EvalSet& eval, const AnswerTable& rows) {
    Figure fig(16, 5.8);
    const auto ax = fig.subplots(1, 2, {.width_ratios = {1.5, 1}});
    const std::vector<std::pair<AnswerMetric, std::string>> metrics = {{&AnswerScores::evidence_hit, "evidence\nin answer"}, {&AnswerScores::gold_recall, "gold-answer\nrecall"}, {&AnswerScores::f1, "token F1"},
                                                                       {&AnswerScores::cite_precision, "citation\nprecision"}, {&AnswerScores::cite_recall, "citation\nrecall"}, {&AnswerScores::faithfulness, "faithfulness"}};
    const std::vector<std::string> faces = {BLUE, ORANGE, "#2ca02c"};
    std::vector<std::string> names;
    for (const auto& [metric, name] : metrics) names.push_back(name);
    for (std::size_t i = 0; i < TYPES.size(); ++i) {
        std::vector<Interval> v;
        for (const auto& [metric, name] : metrics) v.push_back(bootstrap_ci(known_values(rows, eval, metric, TYPES[i])));
        Vec x = positions(metrics.size());
        for (double& p : x) p += (static_cast<double>(i) - 1) * 0.27;
        bars_with_ci(*ax[0], x, v, 0.25, faces[i], f("{} ({} questions)", TYPES[i], std::count_if(eval.questions.begin(), eval.questions.end(), [&](const Question& q) { return q.type == TYPES[i]; })));
    }
    ax[0]->set_xticks(positions(names.size()), names, fontsize(10.5)).set_ylim(0, 1.3).set_yticks({0, 0.2, 0.4, 0.6, 0.8, 1.0}).set_ylabel("mean over the questions (95% interval)").legend(loc("upper left"), ncol(3));
    ax[0]->set_title("Extractive generator, end to end (answerable questions)");
    ax[0]->text(5, 1.04, "copying is faithful\nby construction", ha("center"), va("bottom"), fontsize(9.5), color(GREY));

    Vec t = linspace(0, 0.6, 121).vec(), un, an, crosses;
    for (const double x : t) {
        const SweepPoint s = abstained_at(x, rows, eval);
        un.push_back(s.unanswerable), an.push_back(s.answerable);
    }
    for (const Question& q : eval.questions)
        if (!q.answerable()) crosses.push_back(rows.at(q.id).confidence);
    const SweepPoint chosen = abstained_at(ABSTAIN_THRESHOLD, rows, eval);
    ax[1]->plot(t, un, color(RED), lw(2.4), label(f("{} unanswerable: refused (good)", crosses.size()))).plot(t, an, color(BLUE), lw(2.4), label(f("{} answerable: refused (bad)", answerable(eval.questions).size())));
    ax[1]->plot(crosses, Vec(crosses.size(), -0.045), "x", color(RED), ms(7), mew(1.8), no_clip());
    ax[1]->axvline(ABSTAIN_THRESHOLD, ls("--"), color("black"), lw(1.2));
    ax[1]->text(ABSTAIN_THRESHOLD - 0.012, 0.8, f("threshold {}:\nrefuses {:.0%} of the\nunanswerable, {:.0%}\nof the answerable", ABSTAIN_THRESHOLD, chosen.unanswerable, chosen.answerable), fontsize(10), ha("right"), va("center"));
    ax[1]->set_ylim(-0.09, 1.08).set_xlim(0, 0.6).set_xlabel("threshold on the best P(relevant)").set_ylabel("fraction of the questions refused").legend(loc("lower right"));
    ax[1]->set_title("Abstention is a trade-off\n(✕ = confidence of each unanswerable question)");
    save(fig, "end_to_end");
}

}  // namespace

int main(int argc, char** argv) {
    Args(argc, argv, "Draw every picture of rag/README.md.").done();
    if (!file_exists(benchmark::RESULTS_PATH)) {
        print("No {} yet, so measuring the vector indexes first (./run rag/index).\n", shown_path(benchmark::RESULTS_PATH));
        benchmark::run();
    }
    const Trained trained = get_embedder();
    RAG rag(Retriever(DEFAULT_CHUNKER, trained.enc));
    const std::map<std::string, Scores> res = run_all(rag.ret, rag.eval, rag.weights);
    const AnswerTable rows = evaluate(rag);

    fig_pipeline(rag.ret, summarize(rows, rag.eval));
    fig_chunking(rag.eval.questions);
    fig_bm25(rag.ret);
    fig_embeddings(rag.ret);
    fig_infonce(trained);
    fig_retrievers(rag.eval, res);
    fig_ablation(trained.enc);
    fig_ann(Archive::load(benchmark::RESULTS_PATH));
    fig_end_to_end(rag.eval, rows);
}
