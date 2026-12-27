/// Train the bi-encoder (embed.hpp) on the corpus and save it to rag/embedder.bin. Then the real test:
/// the hand-written questions of qa.jsonl, which were never seen in training.
///
///     ./run rag/embed
///     ./run rag/embed --feat-drop 0 --tau 0.1
///     ./run rag/embed --seeds 0 1 2 3          (how much do the results depend on the seed?)
#include "rag/embed.hpp"

#include "common/args.hpp"
#include "rag/retrieval_eval.hpp"

using namespace rag;

namespace {

/// One model per seed (initial weights, sampled pairs AND validation split). Nothing is saved.
void compare_seeds(const std::vector<i64>& seeds, TrainOptions o) {
    const EvalSet eval = load_eval();
    print("{:>4s} {:>9s} {:>9s} {:>9s} {:>10s}", "seed", "val top-1", "dense R@5", "dense MRR", "hybrid R@5");
    std::vector<std::vector<double>> columns(4);
    const auto row = [](const std::string& name, const std::vector<double>& v) { print("{:>4s} {:9.3f} {:9.3f} {:9.3f} {:10.3f}", name, v[0], v[1], v[2], v[3]); };
    o.verbose = false;
    for (const i64 seed : seeds) {
        o.seed = static_cast<u64>(seed);
        const Trained t = train(o);
        Retriever ret(DEFAULT_CHUNKER, t.enc);
        const Scores dense = run_method(ret, eval, "dense"), hybrid = run_method(ret, eval, "hybrid");
        const std::vector<double> v = {t.history.val_acc.back(), mean_metric(dense, eval, &Metrics::recall5), mean_metric(dense, eval, &Metrics::mrr), mean_metric(hybrid, eval, &Metrics::recall5)};
        for (std::size_t c = 0; c < v.size(); ++c) columns[c].push_back(v[c]);
        row(std::to_string(seed), v);
        std::fflush(stdout);
    }
    std::vector<double> means, spreads;
    for (const std::vector<double>& c : columns) means.push_back(average(c)), spreads.push_back(std_dev(c));
    row("mean", means);
    row("std", spreads);
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Train the dense bi-encoder with InfoNCE on pairs mined from the corpus.");
    TrainOptions o;
    o.steps = args.integer("--steps", o.steps);
    o.batch = args.integer("--batch", o.batch);
    o.lr = args.real("--lr", o.lr);
    o.tau = args.real("--tau", o.tau, "temperature of the softmax");
    o.dim = args.integer("--dim", o.dim);
    o.val_frac = args.real("--val-frac", o.val_frac, "share of the sections held out");
    o.feat_drop = args.real("--feat-drop", o.feat_drop, "feature dropout (0 = off)");
    o.trigram_weight = args.real("--trigram-weight", o.trigram_weight);
    const std::vector<std::string> kinds = split(args.str("--kinds", "heading,ict,drop", "which self-supervised pair types to train on"), ",");
    const std::string path = args.str("--out", EMBEDDER_PATH, "where the trained model goes");
    const std::vector<i64> seeds = args.integers("--seeds", {}, "train one model per seed and report the spread of the qa.jsonl metrics; nothing is saved");
    args.done();
    o.kinds = Kinds(kinds.begin(), kinds.end());
    for (const std::string& k : kinds)
        if (!ALL_KINDS.contains(k)) return print("unknown pair type {}; choose from heading, ict, drop", k), 2;
    set_num_threads(std::min(4, num_threads()));  // the matrices are small: more threads only wait for each other
    if (!seeds.empty()) return compare_seeds(seeds, o), 0;

    const double t0 = now();
    const Trained t = train(o);
    print("trained in {:.1f} s", now() - t0);
    save_embedder(t, path);
    print("saved {}", shown_path(path));

    const EvalSet eval = load_eval();
    const Encoder<float> untrained(t.enc.config, t.enc.idf);
    print("\nretrieval on qa.jsonl (markdown+ctx chunks, exact cosine search):");
    for (const auto& [name, enc] : {std::pair("random init (hashed bag of n-grams)", untrained), std::pair("trained bi-encoder", t.enc)}) {
        Retriever ret(DEFAULT_CHUNKER, enc);
        const Scores s = run_method(ret, eval, "dense");
        print("  {:36s} recall@5 {:.3f}  MRR {:.3f}  nDCG@10 {:.3f}", name, mean_metric(s, eval, &Metrics::recall5), mean_metric(s, eval, &Metrics::mrr), mean_metric(s, eval, &Metrics::ndcg10));
    }
}
