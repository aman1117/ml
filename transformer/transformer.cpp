/// Train the from-scratch GPT (transformer.hpp) on a short story and let it write.
///
///     ./run transformer/transformer
///     ./run transformer/transformer --n-layer 4 --d-model 128 --steps 3000
///     ./run transformer/transformer --file some_other_text.txt
#include "transformer/transformer.hpp"

#include "common/args.hpp"

using namespace transformer;

int main(int argc, char** argv) {
    Args args(argc, argv, "Train a mini-GPT on characters, with every backward pass written by hand.");
    const std::string file = args.str("--file", default_text(), "training text");
    Config c;
    c.n_layer = args.integer("--n-layer", c.n_layer);
    c.n_head = args.integer("--n-head", c.n_head);
    c.d_model = args.integer("--d-model", c.d_model);
    c.block_size = args.integer("--block-size", c.block_size, "context length T");
    c.tie_weights = args.flag("--tie-weights", "reuse wte as the output layer");
    TrainOptions o;
    o.batch_size = args.integer("--batch-size", o.batch_size);
    o.steps = args.integer("--steps", o.steps);
    o.lr = args.real("--lr", o.lr);
    o.warmup = args.integer("--warmup", o.warmup);
    const double temperature = args.real("--temperature", 0.8);
    const i64 top_k = args.integer("--top-k", 0, "sample from the k most likely characters only (0 = all)");
    const std::string save = args.str("--save", repo_path("transformer/model.bin"));
    args.done();
    // The matrices are small: more threads would mostly wait for each other.
    set_num_threads(std::min(4, num_threads()));

    const Corpus corpus = load_text(file);
    const i64 V = c.vocab_size = corpus.vocab.size();
    const double uniform = std::log(static_cast<double>(V));
    print("data: {} chars, vocab size V = {}, uniform guessing = ln({}) = {:.3f} per char (perplexity {})",
          corpus.data.size(), V, V, uniform, V);
    const i64 n = GPT<float>(c).n_params();
    if (n != param_count_formula(c)) throw std::logic_error("the parameter formula is wrong");
    print("model: n_layer={} n_head={} d_model={} block_size={} -> {:,} parameters (12·L·d² = {:,})\n", c.n_layer,
          c.n_head, c.d_model, c.block_size, n, 12 * c.n_layer * c.d_model * c.d_model);

    const double t0 = now();
    auto [model, history] = train(corpus.data, c, o, &corpus.vocab);
    print("\ntrained in {:.1f} s", now() - t0);

    const double final_loss = evaluate(model, corpus.data);
    print("loss over the whole text: {:.3f} per char = perplexity {:.2f} (uniform guessing: {:.3f}, perplexity {})",
          final_loss, std::exp(final_loss), uniform, V);

    Generator rng(0);
    const std::vector<i64> ids = model.generate({corpus.data[0]}, 400, temperature, top_k, rng);
    print("\n===== sample (temperature {}, top-k {}) =====", temperature, top_k ? std::to_string(top_k) : "off");
    print("{}", corpus.vocab.decode(ids));

    save_model(save, model, corpus.vocab, &history);
    print("\nSaved model to {}. Try: ./run transformer/generate", shown_path(save));
}
