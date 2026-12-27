/// Train the key-value retrieval model of attention.hpp and see where it looks.
///
///     ./run attention/attention
///     ./run attention/attention --no-attention      (ablation: uniform weights)
///     ./run attention/attention --dim 4 --max-pairs 12
#include "attention/attention.hpp"

#include "common/args.hpp"

using namespace attention;

int main(int argc, char** argv) {
    Args args(argc, argv, "Train a tiny model that looks up a key in a set of (key, value) pairs, with a hand-written backward pass.");
    TrainOptions o;
    o.dim = args.integer("--dim", o.dim, "embedding / attention size d");
    o.steps = args.integer("--steps", o.steps);
    o.batch = args.integer("--batch", o.batch);
    o.lr = args.real("--lr", o.lr);
    o.max_pairs = args.integer("--max-pairs", o.max_pairs, "up to this many (key, value) pairs");
    o.no_attention = args.flag("--no-attention", "ablation: freeze q = 0, so attention is a plain average of the values");
    const std::string save = args.str("--save", repo_path("attention/kv_model.bin"));
    args.done();

    print("Key-value retrieval: {} pairs max, {} key symbols, {} value symbols, d = {}", o.max_pairs, N_KEYS, N_VALUES, o.dim);
    print("{:,} parameters. Random guessing: loss ln(10) = {:.3f}, acc 10%\n", KVModel(o.dim).n_params(), std::log(10.0));
    if (o.no_attention) print("ABLATION: q = 0, so every pair gets the same weight (a plain average).\n");
    const KVModel model = train(o).model;

    const Score score = evaluate(model, 2000, o.max_pairs);
    print("\nfinal test accuracy on 2000 new examples: {:.1%}  (average attention weight on the matching key: {:.3f})",
          score.accuracy, score.weight);
    print("\nWhat the model looks at (attention weights over the pairs):");
    show_examples(model, 3, o.max_pairs);

    if (o.no_attention) {
        print("\n(Ablation model not saved.)");
        return 0;
    }
    save_model(save, model);
    print("\nSaved model to {}.", shown_path(save));
}
