/// Two experiments (bpe_autograd.hpp explains both):
///   1. BPE training with whole-array operations learns exactly the merges of bpe.hpp.
///   2. The same mini-GPT on characters, BPE-512 and BPE-4096, compared in bits per byte, with a short
///      sample from each model.
///
/// The learning curves are saved to tokenizer/bpe_autograd.bin; make_figures.cpp draws them.
///
///     ./run tokenizer/bpe_autograd
///     ./run tokenizer/bpe_autograd --steps 1500 --vocabs 1024
#include "tokenizer/bpe_autograd.hpp"

#include "common/args.hpp"
#include "common/parallel.hpp"

using namespace tokenizer_autograd;

namespace {

void compare_trainers(const std::string& train) {
    print("Part 1: BPE training with whole-array operations == train_bpe (incremental counts)");
    const double t0 = now();
    const std::vector<Pair> incremental = tokenizer::train_bpe(train, 4096);
    const double t1 = now();
    const std::vector<Pair> arrays = train_bpe_arrays(train, 4096);
    const double t2 = now();
    if (arrays != incremental) throw std::logic_error("the two trainers disagree");
    print("  all {} merges identical on the {:,}-byte training text (incremental {:.2f} s, full recount per merge {:.1f} s) ✔", arrays.size(), train.size(), t1 - t0, t2 - t1);
    print("  The array version recounts every pair at every merge (simple, parallel, O(N) per");
    print("  merge); the incremental one only touches the chunks that changed. On a GPU with huge");
    print("  corpora you would combine both ideas; production trainers (HF tokenizers,");
    print("  SentencePiece) are incremental, in Rust/C++.\n");
}

void print_table(const std::vector<Result>& results, const Options& o) {
    print("\n{:10s}{:>6s}{:>11s}{:>10s}{:>10s}{:>10s}{:>13s}{:>10s}{:>9s}{:>9s}{:>9s}{:>7s}", "", "V", "params", "bytes/tok", "val b/tok", "ctx bytes", "val nats/tok", "train bpb", "val bpb", "best val",
          "uniform", "time");
    for (const Result& r : results)
        print("{:10s}{:6d}{:11,d}{:10.2f}{:10.3f}{:10.0f}{:13.3f}{:10.3f}{:9.3f}{:9.3f}{:9.3f}{:6.0f}s", r.label, r.V, r.n_params, r.train_bpt, r.val_bpt, static_cast<double>(o.block_size) * r.train_bpt,
              r.last().val_nats, r.last().train_bpb, r.last().val_bpb, r.best().val_bpb, r.uniform_bpb(), r.last().seconds);
    print("\n  nats/tok: the per-token loss each run reports. It ranks the models in the WRONG");
    print("  order of difficulty: a BPE token carries several bytes, so its loss is naturally");
    print("  larger. bits per byte (bpb) divides the total cost of the text by its size in bytes,");
    print("  which is the same for every tokenizer, so it is the number to compare:");
    print("  val bpb = (val nats/tok / ln 2) / (val b/tok).");
    print("  uniform: the bpb of a model that has learned nothing and gives each of its V tokens the");
    print("  same chance, log2(V) / (val b/tok). The tokenizer alone has already done a part of the");
    print("  compression: one byte at a time, a uniform guess costs log2(256) = 8.");
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Train the same mini-GPT on characters and on BPE tokens; compare in bits per byte.");
    const std::vector<i64> vocabs = args.integers("--vocabs", {512, 4096}, "BPE vocabulary sizes to compare with characters");
    Options o;
    o.n_layer = args.integer("--n-layer", o.n_layer), o.n_head = args.integer("--n-head", o.n_head), o.d_model = args.integer("--d-model", o.d_model);
    o.block_size = args.integer("--block-size", o.block_size, "context length in TOKENS");
    o.batch_size = args.integer("--batch-size", o.batch_size), o.steps = args.integer("--steps", o.steps);
    o.lr = args.real("--lr", o.lr), o.warmup = args.integer("--warmup", o.warmup);
    o.weight_decay = args.real("--weight-decay", o.weight_decay), o.dropout = args.real("--dropout", o.dropout);
    o.eval_every = args.integer("--eval-every", o.eval_every);
    const bool skip_part_1 = args.flag("--skip-part1", "go straight to the language models");
    args.done();
    set_num_threads(std::min(4, num_threads()));

    const Corpus text = tokenizer::load_corpus();
    if (!skip_part_1) compare_trainers(text.train);

    print("Part 2: the same mini-GPT on characters vs BPE tokens, compared in bits per byte");
    print("  model: GPT from ../transformer/transformer_autograd.hpp, {} layers, d_model {}, {} heads, context {} tokens, batch {}, {} steps, dropout {}", o.n_layer, o.d_model, o.n_head, o.block_size, o.batch_size,
          o.steps, o.dropout);
    print("  train {:,} bytes, held-out val {:,} bytes (the last 10% of the corpus)", text.train.size(), text.val.size());

    const Vocab chars(text.train + text.val);  // a real character model would need <unk> for unseen characters
    i64 largest = tokenizer::DEFAULT_VOCAB;
    for (const i64 V : vocabs) largest = std::max(largest, V);
    const Tokenizer full = tokenizer::get_tokenizer(largest);

    std::vector<Data> data = {as_characters(text, chars)};
    for (const i64 V : vocabs) data.push_back(as_tokens(text, full.truncated(V)));
    std::vector<std::unique_ptr<GPT>> models;
    std::vector<Result> results;
    for (const Data& d : data) {
        models.push_back(new_model(d, o));
        results.push_back(fit(*models.back(), d, o));
    }
    print_table(results, o);

    for (std::size_t k = 0; k < models.size(); ++k) {  // a short sample from each model, for the eyeball test
        models[k]->eval();
        manual_seed(0);
        const std::string prompt = "The keeper";
        std::string sample;
        if (k == 0) sample = chars.decode(models[k]->generate(chars.encode(prompt), 160, 0.8, 20));
        else sample = full.decode(models[k]->generate(full.truncated(vocabs[k - 1]).encode_ordinary(prompt), static_cast<i64>(160 / results[k].train_bpt), 0.8, 20));
        print("\n===== {} sample =====\n{}", results[k].label, utf8_prefix(sample, 220));
    }

    save_results(results_path(), results);
    print("\nsaved {}", shown_path(results_path()));
}
