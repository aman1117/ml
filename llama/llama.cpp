/// Train the from-scratch LLaMA (llama.hpp) on the same short story as the GPT of ../transformer/, with
/// the same settings, and let it write.
///
///     ./run llama/llama
///     ./run llama/llama --n-kv-head 4      # plain multi-head attention (MHA)
///     ./run llama/llama --n-kv-head 1      # multi-query attention (MQA)
///     ./run llama/llama --n-layer 4 --d-model 128 --steps 3000
#include "llama/llama.hpp"

#include "common/args.hpp"

using namespace llama;

int main(int argc, char** argv) {
    Args args(argc, argv, "Train a mini-LLaMA on characters, with every backward pass written by hand.");
    const std::string file = args.str("--file", transformer::default_text(), "training text");
    Config c;
    c.n_layer = args.integer("--n-layer", c.n_layer);
    c.n_head = args.integer("--n-head", c.n_head);
    c.n_kv_head = args.integer("--n-kv-head", c.n_kv_head, "key/value heads: = n-head for MHA, 1 for MQA, in between for GQA");
    c.d_model = args.integer("--d-model", c.d_model);
    c.block_size = args.integer("--block-size", c.block_size, "training context length T");
    c.ffn_hidden = args.integer("--ffn-hidden", 0, "SwiGLU hidden size (0 = 8/3·d rounded up to a multiple of 16)");
    c.rope_base = args.real("--rope-base", c.rope_base);
    c.tie_weights = args.flag("--tie-weights", "reuse tok_embeddings as the output layer");
    TrainOptions o;
    o.batch_size = args.integer("--batch-size", o.batch_size);
    o.steps = args.integer("--steps", o.steps);
    o.lr = args.real("--lr", o.lr);
    o.warmup = args.integer("--warmup", o.warmup);
    const double temperature = args.real("--temperature", 0.8);
    const i64 top_k = args.integer("--top-k", 0, "sample from the k most likely characters only (0 = all)");
    const std::string save = args.str("--save", repo_path("llama/model.bin"));
    args.done();
    set_num_threads(std::min(4, num_threads()));  // with more threads, a model this small only waits for them

    const Corpus corpus = load_text(file);
    const i64 V = c.vocab_size = corpus.vocab.size();
    const double uniform = std::log(static_cast<double>(V));
    print("data: {} chars, vocab size V = {}, uniform guessing = ln({}) = {:.3f} per char (perplexity {})", corpus.data.size(), V, V, uniform, V);
    LLaMA<float> untrained(c);
    c = untrained.config;  // with the hidden size filled in
    const i64 n = untrained.n_params();
    if (n != param_count_formula(c)) throw std::logic_error("the parameter formula is wrong");
    print("model: n_layer={} n_head={} n_kv_head={} ({}, {} query heads per KV head) d_model={} ffn_hidden={} block_size={}", c.n_layer, c.n_head, c.n_kv_head,
          c.n_kv_head == c.n_head ? "MHA" : c.n_kv_head == 1 ? "MQA" : "GQA", c.n_head / c.n_kv_head, c.d_model, c.ffn_hidden, c.block_size);
    print("       -> {:,} parameters (no biases, no position table)\n", n);

    const double t0 = now();
    auto [model, history] = train(corpus.data, c, o, &corpus.vocab);
    print("\ntrained in {:.1f} s", now() - t0);

    const double final_loss = evaluate(model, corpus.data);
    print("loss over the whole text: {:.3f} per char = perplexity {:.2f} (uniform guessing: {:.3f}, perplexity {})", final_loss, std::exp(final_loss), uniform, V);

    Generator rng(0);
    const std::vector<i64> ids = model.generate({corpus.data[0]}, 400, temperature, top_k, rng);
    print("\n===== sample (temperature {}, top-k {}) =====", temperature, top_k ? std::to_string(top_k) : "off");
    print("{}", corpus.vocab.decode(ids));

    save_model(save, model, corpus.vocab, &history);
    print("\nSaved model to {}. Try: ./run llama/generate", shown_path(save));
}
