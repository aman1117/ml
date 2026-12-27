/// The same bi-encoder on the autograd engine (../autograd/): first prove it is the same function as the
/// hand-written one, then train it the idiomatic way at a larger scale, with BM25-mined hard negatives.
///
/// 1. Equivalence. An EmbeddingBag with a weight per entry is exactly our weighted mean of rows of E (the
///    weights already sum to 1), Linear + tanh + a residual is our MLP, z / ‖z‖ is our L2 step, and
///    cross_entropy on Q Pᵀ / τ is InfoNCE. We copy the trained weights in (double) and check:
///      - identical embeddings for every chunk and every qa.jsonl question,
///      - identical gradients (autograd vs our hand-written backward) for every parameter, through the
///        full InfoNCE loss on a real batch.
/// 2. Idiomatic training: a sparse Adam for the embedding table (only the rows of the batch are updated),
///    AdamW for the dense layers, a cosine learning-rate schedule, a larger batch (256), twice as many
///    ict and drop pairs per epoch, and HARD NEGATIVES mined with BM25: for every query, the training
///    paragraph that BM25 ranks highest among the ones from OTHER sections. In-batch negatives are mostly
///    easy (a random paragraph about CNNs against a question about LSTMs); a hard negative shares the
///    query's words but is the wrong passage, which is exactly the confusion a dense retriever must learn
///    to resolve (DPR, Karpukhin et al. 2020). We train with and without hard negatives and report the
///    retrieval metrics on qa.jsonl, whatever they turn out to be.
///
///     ./run rag/rag_autograd
///     ./run rag/rag_autograd --steps 600 --skip-baseline
#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "common/args.hpp"
#include "rag/retrieval_eval.hpp"

namespace rag_autograd {

using namespace lab;

/// Parameters: bag.W (B, D), fc1.W (D, D), fc1.b (D), fc2.W (D, D): E, W1, b1 and W2 of rag::Encoder.
template <class T> class BiEncoder : public Module<T> {
  public:
    BiEncoder(i64 n_buckets, i64 dim) : bag(n_buckets, dim, false), fc1(dim, dim), fc2(dim, dim, false) {
        this->add_child("bag", &bag), this->add_child("fc1", &fc1), this->add_child("fc2", &fc2);
    }
    /// Unit vectors, one row per text.
    Tensor<T> operator()(const rag::Bags& bags) const {
        const std::vector<T> w(bags.w.begin(), bags.w.end());
        const Tensor<T> x = bag(bags.ids, {bags.offsets.begin(), bags.offsets.end() - 1}, &w);  // Σ_j w_j E[id_j]
        const Tensor<T> z = x + fc2(tanh(fc1(x)));
        return z / sqrt(sum(z * z, 1, true));
    }
    /// Copy the weights from a hand-written encoder, or back into one.
    template <class U> void copy_from(const rag::Encoder<U>& e) {
        bag.W.value() = e.E.template as<T>(), fc1.W.value() = e.W1.template as<T>(), fc1.b.value() = e.b1.template as<T>(), fc2.W.value() = e.W2.template as<T>();
    }
    void copy_to(rag::Encoder<T>& e) const { e.E = bag.W.value(), e.W1 = fc1.W.value(), e.b1 = fc1.b.value(), e.W2 = fc2.W.value(); }

    EmbeddingBag<T> bag;
    Linear<T> fc1, fc2;
};

/// Rows 0 .. N - 1 of e are queries, the rest their passages (then hard negatives, if any).
template <class T> Tensor<T> infonce(const Tensor<T>& e, i64 N, double tau, const Mask& mask) {
    const Tensor<T> S = matmul(e.slice(0, N), e.slice(N, e.dim(0)).t()) / static_cast<T>(tau);
    return cross_entropy(masked_fill(S, mask, -std::numeric_limits<T>::infinity()), arange(N));
}

/// Adam for an embedding table. The gradient is zero except in the rows that the batch used, so only
/// those rows are updated; one step count serves all rows (our hand-written version counts per row).
class SparseAdam {
  public:
    explicit SparseAdam(const Tensor<float>& table) : table_(table), m_(table.shape()), v_(table.shape()) {}
    void step(std::vector<i64> rows, double lr) {
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        ++t_;
        const double c1 = 1 - std::pow(0.9, t_), c2 = 1 - std::pow(0.999, t_);  // m and v start at 0: repair that
        const float step = static_cast<float>(lr * std::sqrt(c2) / c1);
        const i64 D = table_.dim(1);
        for (const i64 r : rows) {
            const float* g = table_.grad().data() + r * D;
            float *m = m_.data() + r * D, *v = v_.data() + r * D, *w = table_.value().data() + r * D;
            for (i64 d = 0; d < D; ++d) {
                m[d] += 0.1f * (g[d] - m[d]);
                v[d] += 0.001f * (g[d] * g[d] - v[d]);
                w[d] -= step * m[d] / (std::sqrt(v[d]) + 1e-8f);
            }
        }
    }

  private:
    Tensor<float> table_;
    ArrF m_, v_;  ///< running means of the gradient and of its square
    int t_ = 0;
};

/// BM25 over the training paragraphs. For a query it returns the best-scoring paragraph from a
/// DIFFERENT section (one from the same section would be a false negative).
class HardNegativeMiner {
  public:
    explicit HardNegativeMiner(const std::vector<rag::Unit>& units) : paragraphs_(unique_paragraphs(units)), bm25_(tokens_of(paragraphs_)) {}
    struct Paragraph {
        std::string group, text;
        friend auto operator<=>(const Paragraph&, const Paragraph&) = default;
    };
    const Paragraph& operator()(const std::string& query, const std::string& group) const {
        const ArrD s = bm25_.score(rag::tokenize(query));
        i64 best = -1;
        for (i64 i = 0; i < s.size(); ++i)
            if (paragraphs_[i].group != group && (best < 0 || s[i] > s[best])) best = i;
        return paragraphs_.at(static_cast<std::size_t>(best));
    }

  private:
    static std::vector<Paragraph> unique_paragraphs(const std::vector<rag::Unit>& units) {
        std::set<Paragraph> out;
        for (const rag::Unit& u : units) out.insert({u.group, u.text});
        return {out.begin(), out.end()};
    }
    static std::vector<rag::Tokens> tokens_of(const std::vector<Paragraph>& ps) {
        std::vector<rag::Tokens> out;
        for (const Paragraph& p : ps) out.push_back(rag::tokenize(p.text));
        return out;
    }
    std::vector<Paragraph> paragraphs_;
    rag::BM25 bm25_;
};

}  // namespace rag_autograd

namespace ag = rag_autograd;
using namespace rag;

namespace {

// ---------------------------------------------------------------- part 1

void check_against_hand_written(const Encoder<float>& trained) {
    print("1. autograd == our hand-written bi-encoder (double, trained weights from rag/embedder.bin)\n");
    Encoder<double> hand(trained.config, trained.idf);
    ag::BiEncoder<double> model(trained.config.n_buckets, trained.config.dim);
    model.copy_from(trained);
    model.copy_to(hand);

    std::vector<std::string> texts = texts_of(get_chunks());
    const std::size_t n_chunks = texts.size();
    for (const Question& q : load_qa()) texts.push_back(q.question);
    const Bags all = hand.bags(texts);
    const double diff = max_abs_diff(hand.forward(all), model(all).value());
    print("  embeddings of {} texts ({} chunks + {} questions): max |diff| = {:.1e}", texts.size(), n_chunks, texts.size() - n_chunks, diff);

    constexpr i64 N = 64;
    Generator rng(0);
    std::vector<Pair> pairs = make_pairs(corpus_units(), rng);
    pairs.resize(N);
    std::vector<std::string> inputs = column(pairs, &Pair::query);
    for (const Pair& p : pairs) inputs.push_back(p.passage);
    const std::vector<std::string> groups = column(pairs, &Pair::group);
    const Mask mask = group_mask(groups, groups);
    const Bags bags = hand.bags(inputs);

    Encoder<double>::Cache cache;
    const ArrD e = hand.forward(bags, &cache);
    const InfoNCE<double> l = info_nce(e.slice(0, N), e.slice(N, 2 * N), trained.config.tau, &mask);
    const Grads<double> g = hand.backward(concat<double>({l.dq, l.dd}), bags, cache);

    const Tensor<double> loss = ag::infonce(model(bags), N, trained.config.tau, mask);
    loss.backward();
    print("  InfoNCE on {} real pairs: by hand {:.10f}  autograd {:.10f}", N, l.loss, loss.item());
    bool same = diff < 1e-12 && std::abs(l.loss - loss.item()) < 1e-10;
    const std::vector<std::tuple<std::string, ArrD, ArrD>> grads = {
        {"E", model.bag.W.grad(), g.dense_E(trained.config.n_buckets)}, {"W1", model.fc1.W.grad(), g.W1}, {"b1", model.fc1.b.grad(), g.b1}, {"W2", model.fc2.W.grad(), g.W2}};
    for (const auto& [name, automatic, by_hand] : grads) {
        const double d = max_abs_diff(automatic, by_hand), rel = d / max(abs(by_hand));
        print("  autograd d{:2s} == hand-written backward: max |diff| = {:.1e} (relative {:.1e})", name, d, rel);
        same &= rel < 1e-9;
    }
    if (!same) throw std::logic_error("the two models disagree");
    print("  ✔ same function, same gradients\n");
}

// ---------------------------------------------------------------- part 2

struct Run {
    Encoder<float> enc;
    double seconds;
};
Run train(i64 steps, i64 batch, bool hard_negatives) {
    constexpr double LR = 3e-3, TAU = 0.05, FEAT_DROP = 0.5;
    Generator rng(0);
    const std::vector<Unit> units = corpus_units();
    const std::vector<Unit> train_units = split_groups(units, 0.1).train;  // the same held-out sections as rag/embed
    std::vector<std::string> texts;
    for (const Unit& u : units) texts.push_back(u.text);
    Encoder<float> enc({.tau = TAU}, feature_idf(texts, N_BUCKETS));  // the same initial weights as rag/embed
    ag::BiEncoder<float> model(enc.config.n_buckets, enc.config.dim);
    model.copy_from(enc);
    ag::SparseAdam opt_table(model.bag.W);
    AdamW<float> opt_layers({model.fc1.W, model.fc1.b, model.fc2.W}, LR, 0.01);
    const ag::HardNegativeMiner mine(train_units);

    struct Triple {
        Pair pair;
        ag::HardNegativeMiner::Paragraph negative;
    };
    const auto epoch = [&] {  // twice the ict and drop samples of rag/embed: more (noisier) pairs
        std::vector<Pair> pairs = make_pairs(train_units, rng);
        for (Pair& p : make_pairs(train_units, rng, {"ict", "drop"})) pairs.push_back(std::move(p));
        std::vector<Triple> out;
        for (const i64 i : rng.permutation(static_cast<i64>(pairs.size()))) {
            out.push_back({pairs[i], {}});
            if (hard_negatives) out.back().negative = mine(pairs[i].query, pairs[i].group);
        }
        return out;
    };
    const double t0 = now();
    std::vector<Triple> triples;
    std::size_t pos = 0;
    std::vector<double> losses;
    for (i64 step = 1; step <= steps; ++step) {
        if (pos + static_cast<std::size_t>(batch) > triples.size()) triples = epoch(), pos = 0;
        std::vector<std::string> queries, passages, negatives, groups_q, groups_d, groups_n;
        for (; static_cast<i64>(queries.size()) < batch && pos < triples.size(); ++pos) {
            const auto& [p, neg] = triples[pos];
            queries.push_back(p.query), passages.push_back(p.passage), groups_q.push_back(p.group);
            if (hard_negatives) negatives.push_back(neg.text), groups_n.push_back(neg.group);
        }
        const i64 N = static_cast<i64>(queries.size());
        std::vector<std::string> inputs = queries;
        inputs.insert(inputs.end(), passages.begin(), passages.end());
        inputs.insert(inputs.end(), negatives.begin(), negatives.end());
        groups_d = groups_q;
        groups_d.insert(groups_d.end(), groups_n.begin(), groups_n.end());

        const Bags bags = enc.bags(inputs, FEAT_DROP, &rng);
        const Tensor<float> loss = ag::infonce(model(bags), N, TAU, group_mask(groups_q, groups_d));
        model.zero_grad();
        loss.backward();
        const double lr = LR * std::max(0.05, 0.5 * (1 + std::cos(std::numbers::pi * static_cast<double>(step - 1) / static_cast<double>(steps))));
        opt_table.step(bags.ids, lr);
        opt_layers.set_lr(lr);
        opt_layers.step();
        losses.push_back(loss.item());
        if (step % 200 == 0 || step == steps)
            print("    step {:5d} | InfoNCE {:.3f} | {:5.1f} s", step, average(std::vector<double>(losses.end() - std::min<i64>(50, step), losses.end())), now() - t0);
    }
    model.copy_to(enc);
    return {enc, now() - t0};
}

void print_row(const std::string& name, const Encoder<float>& enc, const EvalSet& eval) {
    Retriever ret(DEFAULT_CHUNKER, enc);
    const Scores dense = run_method(ret, eval, "dense"), hybrid = run_method(ret, eval, "hybrid");
    print("  {:44s} {:9.3f} {:7.3f} {:8.3f} {:10.3f} {:11.3f}", name, mean_metric(dense, eval, &Metrics::recall5), mean_metric(dense, eval, &Metrics::mrr), mean_metric(dense, eval, &Metrics::ndcg10),
          mean_metric(dense, eval, &Metrics::recall5, "semantic"), mean_metric(hybrid, eval, &Metrics::recall5));
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "The bi-encoder with automatic gradients: check it, then train it on larger batches and hard negatives.");
    const i64 steps = args.integer("--steps", 1000), batch = args.integer("--batch", 256);
    const bool skip_baseline = args.flag("--skip-baseline", "don't train the model without hard negatives");
    args.done();
    set_num_threads(std::min(4, num_threads()));

    const Encoder<float> by_hand = get_embedder().enc;
    check_against_hand_written(by_hand);

    print("2. Idiomatic training: batch {}, 2x pairs per epoch, sparse Adam + AdamW, cosine LR, {} steps", batch, steps);
    std::vector<std::pair<std::string, Encoder<float>>> rows = {{"by hand, batch 128 (rag/embedder.bin)", by_hand}};
    if (!skip_baseline) {
        print("  (a) in-batch negatives only");
        const Run r = train(steps, batch, false);
        rows.push_back({f("autograd, batch {} ({:.0f} s)", batch, r.seconds), r.enc});
    }
    print("  (b) + one BM25-mined hard negative per query");
    const Run r = train(steps, batch, true);
    rows.push_back({f("autograd, batch {} + hard negatives ({:.0f} s)", batch, r.seconds), r.enc});

    const EvalSet eval = load_eval();
    print("\nRetrieval on qa.jsonl ({} answerable questions; questions never used in training):", answerable(eval.questions).size());
    print("  {:44s} {:>9s} {:>7s} {:>8s} {:>10s} {:>11s}", "dense model", "recall@5", "MRR", "nDCG@10", "semantic", "hybrid R@5");
    print("  {:44s} {:>9s} {:>7s} {:>8s} {:>10s} {:>11s}", "", "", "", "", "R@5", "(+BM25)");
    for (const auto& [name, enc] : rows) print_row(name, enc, eval);
    print("\n  With 57 questions a difference of 0.05 in recall@5 is ~3 questions: within the noise (see the bootstrap CIs in ./run rag/retrieval_eval).");
}
