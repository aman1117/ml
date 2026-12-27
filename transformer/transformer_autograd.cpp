/// The mini-GPT on the autograd engine.
///
/// 1. Copies the hand-written model's weights into the autograd version and checks that the logits
///    and the gradients of every single parameter are identical (separate and tied embeddings).
/// 2. Trains a mini-GPT the idiomatic way on the same text with a train/validation split: AdamW
///    (weight decay on matrices only), linear warmup + cosine learning-rate decay, gradient
///    clipping, dropout. Prints train and validation loss per character, then samples.
/// 3. Trains a char-RNN (embedding -> RNN -> linear, like ../rnn/rnn_autograd.cpp) on exactly the
///    same batches for the same number of steps, for comparison, and asks whether the difference
///    between the two is larger than its error bar.
///
///     ./run transformer/transformer_autograd
///     ./run transformer/transformer_autograd --steps 3000 --dropout 0.2 --no-rnn
#include "transformer/transformer_autograd.hpp"

#include "common/args.hpp"
#include "common/parallel.hpp"

namespace ag = transformer_autograd;
using namespace lab;

namespace {

// ---------------------------------------------------------------- part 1

void check_against_hand_written(bool tie) {
    const transformer::Config c{
        .vocab_size = 11, .n_layer = 2, .n_head = 4, .d_model = 16, .block_size = 8, .tie_weights = tie};
    Generator rng(0);
    transformer::GPT<double> by_hand(c);
    for (auto& p : by_hand.params())  // non-trivial values everywhere
        *p.value = randn(rng, p.value->shape()) * 0.3 + (p.name.ends_with("gamma") ? 1.0 : 0.0);
    const ArrI idx = randint(rng, 0, c.vocab_size, {3, c.block_size}),
               targets = randint(rng, 0, c.vocab_size, {3, c.block_size});
    const double loss = by_hand.loss(idx, targets);
    by_hand.backward();

    ag::GPT<double> automatic(c);
    ag::copy_weights(by_hand, automatic);
    const Tensor<double> l = automatic.loss(idx, targets);
    l.backward();

    const double d_logits = max_abs_diff(automatic(idx).value(), by_hand.forward(idx));
    double worst = 0;
    const auto params = by_hand.params();
    const auto named = automatic.named_parameters();
    for (std::size_t i = 0; i < params.size(); ++i)
        worst = std::max(worst, max_abs_diff(named[i].second.grad(), *params[i].grad));
    if (d_logits > 1e-10 || worst > 1e-10 || std::abs(l.item() - loss) > 1e-12)
        throw std::logic_error("the two models disagree");
    print(
        "  {:8s} embeddings: logits max |diff| = {:.1e}, loss {:.6f} vs {:.6f}, all {} gradient arrays max |diff| = "
        "{:.1e}",
        tie ? "tied" : "separate", d_logits, l.item(), loss, params.size(), worst);
}

// ---------------------------------------------------------------- part 2 and 3

struct Options {
    double lr = 3e-3, weight_decay = 0.1;
    i64 batch_size = 32, block_size = 32, steps = 1500, warmup = 100, eval_every = 250;
};
struct Result {
    double train, val, best;
    i64 best_step;
    double seconds;
};
template <class Model>
Result fit(Model& model, const std::vector<i64>& train_data, const std::vector<i64>& val_data, const Options& o,
           const std::string& label) {
    TorchRng g(0);  // the same batches for every model
    AdamW<float> opt = ag::make_optimizer(model, o.lr, o.weight_decay);
    const double t0 = now();
    Result r{0, 0, 1e9, 0, 0};
    for (i64 step = 0; step <= o.steps; ++step) {
        opt.set_lr(transformer::lr_at(step, o.lr, o.warmup, o.steps));  // warmup + cosine
        if (step % o.eval_every == 0) {
            r.train = ag::eval_loss(model, train_data, o.block_size),
            r.val = ag::eval_loss(model, val_data, o.block_size);
            if (r.val < r.best) r.best = r.val, r.best_step = step;
            print("  {} step {:5d} | train {:.3f} | val {:.3f} (ppl {:5.2f}) | lr {:.1e} | {:4.1f} s", label, step,
                  r.train, r.val, std::exp(r.val), opt.lr(), now() - t0);
        }
        if (step == o.steps) break;
        const transformer::Batch b = ag::random_batch(train_data, o.batch_size, o.block_size, g);
        const Tensor<float> loss = model.loss(b.x, b.y);
        opt.zero_grad();
        loss.backward();
        clip_grad_norm(model.parameters(), 1.0);
        opt.step();
    }
    r.seconds = now() - t0;
    return r;
}

/// The model of ../rnn/rnn_autograd.cpp: Embedding -> RNN(tanh) -> Linear.
class CharRNN : public Module<float> {
  public:
    explicit CharRNN(i64 V, i64 embed = 32, i64 hidden = 128)
        : embed_(V, embed), rnn_(embed, hidden), head_(hidden, V) {
        add_child("embed", &embed_), add_child("rnn", &rnn_), add_child("head", &head_);
    }
    Tensor<float> operator()(const ArrI& idx) const { return head_(rnn_(embed_(idx)).all); }
    Tensor<float> loss(const ArrI& idx, const ArrI& targets) const { return cross_entropy((*this)(idx), targets); }

  private:
    Embedding<float> embed_;
    RNN<float> rnn_;
    Linear<float> head_;
};

/// -log p of every single character, in the windows of eval_loss().
template <class Model> ArrD char_losses(Model& model, const std::vector<i64>& data, i64 T) {
    const NoGrad no_grad;
    model.eval();
    const transformer::Batch b = transformer::all_windows(data, T);
    return -gather_last(log_softmax(model(b.x)), b.y).value().template as<double>();
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Train the mini-GPT with automatic gradients and compare it with a char-RNN.");
    const std::string file = args.str("--file", transformer::default_text());
    transformer::Config c;
    c.n_layer = args.integer("--n-layer", 2), c.n_head = args.integer("--n-head", 4),
    c.d_model = args.integer("--d-model", 64);
    Options o;
    c.block_size = o.block_size = args.integer("--block-size", o.block_size);
    const double dropout = args.real("--dropout", 0.1);
    o.batch_size = args.integer("--batch-size", o.batch_size), o.steps = args.integer("--steps", o.steps),
    o.lr = args.real("--lr", o.lr);
    o.warmup = args.integer("--warmup", o.warmup), o.weight_decay = args.real("--weight-decay", o.weight_decay);
    o.eval_every = args.integer("--eval-every", o.eval_every);
    const double val_frac = args.real("--val-frac", 0.1), temperature = args.real("--temperature", 0.8);
    const i64 top_k = args.integer("--top-k", 10);
    const bool no_rnn = args.flag("--no-rnn", "skip the char-RNN comparison");
    args.done();
    // The matrices are small: more threads would mostly wait for each other.
    set_num_threads(std::min(4, num_threads()));

    print("Part 1: autograd == our hand-written backward pass (double, random weights)");
    check_against_hand_written(false);
    check_against_hand_written(true);
    print("Same logits and same gradients ✔\n");

    manual_seed(0);
    const transformer::Corpus corpus = transformer::load_text(file);
    const i64 V = c.vocab_size = corpus.vocab.size(), n = static_cast<i64>(corpus.data.size()),
              n_val = static_cast<i64>(static_cast<double>(n) * val_frac);
    const std::vector<i64> train_data(corpus.data.begin(), corpus.data.end() - n_val),
        val_data(corpus.data.end() - n_val, corpus.data.end());  // the END is held out
    const double uniform = std::log(static_cast<double>(V));
    print("Part 2: train on {} chars, validate on the last {} (never trained on). Uniform guessing: ln({}) = {:.3f}",
          train_data.size(), n_val, V, uniform);

    ag::GPT<float> gpt(c, dropout);
    print("mini-GPT: {} layers, {} heads, d_model {}, block {}, dropout {}: {:,} params", c.n_layer, c.n_head,
          c.d_model, c.block_size, dropout, gpt.n_params());
    const Result a = fit(gpt, train_data, val_data, o, "GPT");
    print("GPT final: train {:.3f}, val {:.3f} per char (val perplexity {:.2f}); best val {:.3f} at step {}; {:.1f} s",
          a.train, a.val, std::exp(a.val), a.best, a.best_step, a.seconds);

    gpt.eval();
    print("\n===== GPT sample (temperature {}, top-k {}) =====", temperature, top_k);
    print("{}\n", corpus.vocab.decode(gpt.generate({corpus.data[0]}, 400, temperature, top_k)));
    if (no_rnn) return 0;

    manual_seed(0);
    CharRNN rnn(V);
    print("char-RNN (the ../rnn/rnn_autograd.cpp model, hidden 128): {:,} params, same batches and schedule",
          rnn.n_params());
    const Result b = fit(rnn, train_data, val_data, o, "RNN");
    print(
        "RNN final: train {:.3f}, val {:.3f} per char (val perplexity {:.2f}); best val {:.3f} at step {}; {:.1f} s\n",
        b.train, b.val, std::exp(b.val), b.best, b.best_step, b.seconds);
    print("{:10s}{:>12s}{:>10s}{:>10s}{:>9s}", "", "train loss", "val loss", "best val", "val ppl");
    print("{:10s}{:12.3f}{:10.3f}{:10.3f}{:9.2f}", "mini-GPT", a.train, a.val, a.best, std::exp(a.val));
    print("{:10s}{:12.3f}{:10.3f}{:10.3f}{:9.2f}", "char-RNN", b.train, b.val, b.best, std::exp(b.val));
    print("{:10s}{:12.3f}{:10.3f}{:10s}{:9d}", "uniform", uniform, uniform, "", V);

    // Both models read the same characters, so compare them character by character. The average
    // difference of n characters is uncertain by about (their standard deviation) / √n.
    const ArrD gap = char_losses(rnn, val_data, o.block_size) - char_losses(gpt, val_data, o.block_size);
    print("\nchar-RNN minus mini-GPT on {} validation characters: {:.3f} ± {:.3f} (one standard error)", gap.size(),
          mean(gap), sample_stddev(gap) / std::sqrt(static_cast<double>(gap.size())));
}
