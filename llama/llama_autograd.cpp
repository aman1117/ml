/// The mini-LLaMA on the autograd engine, then the experiments.
///
/// (a) Copies the hand-written model's weights into the autograd version (llama_autograd.hpp) and checks
///     that the logits and the gradients of every parameter are identical, for MHA, GQA and MQA.
/// (b) Training with a validation split: the GPT of ../transformer/transformer_autograd.hpp against this
///     LLaMA with the SAME parameter count (the SwiGLU hidden size is chosen to match), the same batches,
///     optimizer, schedule and dropout, 3 init/dropout seeds each. Prints a table of validation losses.
/// (c) Ablation, one change at a time:
///         GPT -> +RMSNorm -> +RoPE (no position table) -> +SwiGLU -> -biases -> +GQA
///     with the validation loss (mean ± standard deviation of 3 seeds), the parameter count, and how
///     likely a change of this size is by luck alone (a paired t-test). Row 0 is verified to be exactly
///     ../transformer/'s GPT (same logits).
/// The 24 training runs of (b) and (c) are independent, so they run in parallel worker processes with 1
/// thread each, the fastest setting for a model this small.
/// (d) bf16, the number format of mixed-precision training: what it does to the loss.
///
/// Results go to llama/llama_autograd.bin for make_figures.cpp.
///
///     ./run llama/llama_autograd
///     ./run llama/llama_autograd --skip-ablation --steps 3000
///     ./run llama/llama_autograd --workers 1      # everything in one process
#include "llama/llama_autograd.hpp"

#include <atomic>
#include <filesystem>
#include <thread>

#include "common/args.hpp"
#include "common/process.hpp"
#include "common/stats.hpp"
#include "transformer/transformer_autograd.hpp"

namespace gpt = transformer_autograd;
using namespace llama_autograd;
using transformer::Batch;

namespace {

// ---------------------------------------------------------------- (a) identical to the hand-written model

void check_against_hand_written(i64 n_kv_head, bool tie) {
    Config c;
    c.vocab_size = 11, c.n_kv_head = n_kv_head, c.d_model = 32, c.block_size = 8, c.tie_weights = tie;
    Generator rng(0);
    llama::LLaMA<double> by_hand(c);
    for (auto& p : by_hand.params())  // non-trivial values everywhere
        *p.value = randn(rng, p.value->shape()) * 0.3 + (p.value->ndim() == 1 ? 1.0 : 0.0);
    const ArrI idx = randint(rng, 0, c.vocab_size, {3, c.block_size}), targets = randint(rng, 0, c.vocab_size, {3, c.block_size});
    const double loss = by_hand.loss(idx, targets);
    by_hand.backward();

    LLaMA<double> automatic(c);
    copy_weights(by_hand, automatic);
    const Tensor<double> l = automatic.loss(idx, targets);
    l.backward();

    const double d_logits = max_abs_diff(automatic(idx).value(), by_hand.forward(idx));
    double worst = 0;
    const auto params = by_hand.params();
    const auto named = automatic.named_parameters();
    for (std::size_t i = 0; i < params.size(); ++i) worst = std::max(worst, max_abs_diff(named[i].second.grad(), *params[i].grad));
    if (d_logits > 1e-10 || worst > 1e-10 || std::abs(l.item() - loss) > 1e-12) throw std::logic_error("the two models disagree");
    print("  {} n_kv_head={} {}: logits max |diff| = {:.1e}, loss {:.6f} vs {:.6f}, all {} gradient arrays max |diff| = {:.1e}",
          n_kv_head == c.n_head ? "MHA" : n_kv_head == 1 ? "MQA" : "GQA", n_kv_head, tie ? "tied" : "untied", d_logits, l.item(), loss, params.size(), worst);
}

// ---------------------------------------------------------------- the training runs of (b) and (c)

struct Options {
    double dropout = 0.1, lr = 3e-3, weight_decay = 0.1;
    i64 batch_size = 32, block_size = 32, steps = 1500, ablation_steps = 1000, seeds = 3, workers = 1, warmup = 100, eval_every = 100;
};
struct Data {
    Vocab vocab;
    std::vector<i64> train, val;  ///< the END of the story is held out
};
Data split_data(const std::string& path, double val_frac) {
    const transformer::Corpus c = transformer::load_text(path);
    const i64 n_val = static_cast<i64>(static_cast<double>(c.data.size()) * val_frac);
    return {c.vocab, {c.data.begin(), c.data.end() - n_val}, {c.data.end() - n_val, c.data.end()}};
}

struct Job {
    std::optional<Config> llama;  ///< empty = the GPT of ../transformer/
    u64 seed = 0;                 ///< for the initial weights and the dropout masks; the batches are the same for all
    i64 steps = 0, eval_every = 0;
    bool keep = false;            ///< save the trained weights, too
};

transformer::Config gpt_config(i64 vocab, const Options& o) { return {.vocab_size = vocab, .block_size = o.block_size}; }
Config llama_config(i64 vocab, const Options& o) {
    Config c;
    c.vocab_size = vocab, c.block_size = o.block_size;
    return c;
}

/// The loop of ../transformer/transformer_autograd.cpp, recording the losses along the way.
template <class Model> Archive fit(Model& model, const Job& job, const Data& data, const Options& o) {
    TorchRng batches(0);
    AdamW<float> opt = gpt::make_optimizer(model, o.lr, o.weight_decay);
    std::vector<double> step, train, val, time;
    const double t0 = now();
    for (i64 s = 0; s <= job.steps; ++s) {
        if (s % job.eval_every == 0 || s == job.steps) {
            step.push_back(static_cast<double>(s)), train.push_back(gpt::eval_loss(model, data.train, o.block_size));
            val.push_back(gpt::eval_loss(model, data.val, o.block_size)), time.push_back(now() - t0);
        }
        if (s == job.steps) break;
        opt.set_lr(o.lr * transformer::lr_at(s, 1.0, o.warmup, job.steps));  // warmup + cosine
        const Batch b = gpt::random_batch(data.train, o.batch_size, o.block_size, batches);
        const Tensor<float> loss = model.loss(b.x, b.y);
        opt.zero_grad();
        loss.backward();
        clip_grad_norm(model.parameters(), 1.0);
        opt.step();
    }
    Archive a;
    a.put("step", step), a.put("train", train), a.put("val", val), a.put("time", time);
    a.put("n_params", static_cast<double>(model.n_params()));
    if (job.keep) model.save(a, "weights.");
    return a;
}
Archive run_job(const Job& job, const Data& data, const Options& o) {
    manual_seed(job.seed);  // right before building the model, as ../transformer/ does
    if (job.llama) {
        LLaMA<float> m(*job.llama, o.dropout);
        return fit(m, job, data, o);
    }
    gpt::GPT<float> m(gpt_config(data.vocab.size(), o), o.dropout);
    return fit(m, job, data, o);
}

std::string result_file(std::size_t job) { return repo_path(f("llama/out/run_{}.bin", job)); }

/// Results of jobs[first .. first + n), in order. The jobs are independent, so `workers` of them run at
/// the same time, each in another copy of this program. Processes, not threads: all threads of a program
/// would draw from one random stream (torch_rng()) and disturb each other. Every job sets its own seed,
/// so its result does not depend on what runs next to it.
std::vector<Archive> run_jobs(const std::vector<Job>& jobs, std::size_t first, std::size_t n, const Data& data, const Options& o, const std::vector<std::string>& options) {
    std::vector<Archive> results(n);
    if (o.workers <= 1) {
        for (std::size_t i = 0; i < n; ++i) results[i] = run_job(jobs[first + i], data, o);
        return results;
    }
    std::atomic<std::size_t> next = 0;
    std::atomic<bool> failed = false;
    const auto worker = [&] {  // a free worker takes the next job
        for (std::size_t i; !failed && (i = next++) < n;) {
            std::vector<std::string> command = {self_path()};
            command.insert(command.end(), options.begin(), options.end());
            command.insert(command.end(), {"--train-only", std::to_string(first + i)});
            const RunResult r = run_program(command);
            if (r.exit_code == 0) results[i] = Archive::load(result_file(first + i));
            else failed = true, eprint("training run {} failed: {}", first + i, r.output);
            std::filesystem::remove(result_file(first + i));
        }
    };
    std::vector<std::thread> workers;
    for (i64 w = 0; w < o.workers; ++w) workers.emplace_back(worker);
    for (std::thread& w : workers) w.join();
    if (failed) throw std::runtime_error("a training process failed");
    return results;
}

// ---------------------------------------------------------------- (b) the same number of parameters

/// The SwiGLU hidden size (a multiple of 8) that brings the parameter count closest to `target`.
i64 matched_ffn_hidden(i64 target, llama::Config c) {
    c.ffn_hidden = 0;
    const i64 rest = llama::param_count_formula(c);  // everything except the feed-forwards
    return round_even(static_cast<double>(target - rest) / static_cast<double>(3 * c.d_model * c.n_layer) / 8) * 8;
}

/// Standard deviation of a few runs, dividing by n - 1: with n it would come out too small, because the
/// runs are closer to their own mean than to the true one.
double spread(const std::vector<double>& v) { return v.size() > 1 ? std_dev(v, 1) : 0.0; }
std::string list(const std::vector<double>& v) {
    std::vector<std::string> s;
    for (const double x : v) s.push_back(f("{:.3f}", x));
    return join(s, " ");
}
std::vector<double> last(const std::vector<Archive>& runs, const std::string& curve) {
    std::vector<double> v;
    for (const Archive& r : runs) v.push_back(r.get<double>(curve)[-1 + r.get<double>(curve).size()]);
    return v;
}

void print_comparison(const std::string& name, const std::vector<Archive>& runs) {
    const std::vector<double> train = last(runs, "train"), val = last(runs, "val");
    std::vector<double> best;
    for (const Archive& r : runs) best.push_back(min(r.get<double>("val")));
    print("{:8s}{:9,d}{:12.3f}{:9.3f} ± {:.3f}{:9.3f} ± {:.3f}{:9.2f}   {}", name, static_cast<i64>(runs[0].number("n_params")), average(train), average(val), spread(val),
          average(best), spread(best), std::exp(average(val)), list(val));
}
/// All values of one curve as a (seeds, evaluations) array, for make_figures.cpp.
ArrD curves(const std::vector<Archive>& runs, const std::string& name) {
    std::vector<ArrD> rows;
    for (const Archive& r : runs) rows.push_back(r.get<double>(name));
    return stack(rows);
}

// ---------------------------------------------------------------- (c) ablation

struct Row {
    std::string name;
    Config config;
};
/// GPT-2, then one change after the other.
std::vector<Row> ablation(const Config& base) {
    Config c = base;
    c.rms_norm = c.rope = c.swiglu = false, c.bias = true, c.n_kv_head = c.n_head;
    std::vector<Row> rows = {{"GPT-2 (../transformer)", c}};
    c.rms_norm = true, rows.push_back({"+ RMSNorm", c});
    c.rope = true, rows.push_back({"+ RoPE (no wpe)", c});
    c.swiglu = true, rows.push_back({"+ SwiGLU (8/3·d)", c});
    c.bias = false, rows.push_back({"- biases", c});
    c.n_kv_head = 2, rows.push_back({"+ GQA (2 KV heads)", c});
    return rows;
}

/// Our configurable class with GPT-2's switches computes exactly ../transformer/'s GPT.
void check_row0_is_gpt(const Config& c, const transformer::Config& theirs) {
    manual_seed(0);
    const gpt::GPT<double> from(theirs);
    const LLaMA<double> to(c);
    const auto set = [](const Tensor<double>& p, const ArrD& value) { p.node()->value = value; };
    const auto linear = [&](const Linear<double>& p, const Linear<double>& q) { set(p.W, q.W.value()), set(p.b, q.b.value()); };
    const auto norm = [&](const Norm<double>& p, const LayerNorm<double>& q) { set(p.weight, q.gamma.value()), set(p.bias, q.beta.value()); };
    set(to.tok_embeddings.W, from.wte.W.value()), set(to.wpe->W, from.wpe.W.value());
    for (std::size_t i = 0; i < to.layers.size(); ++i) {
        const auto& a = to.layers[i];
        const auto& b = from.blocks[i];
        norm(a.attention_norm, b.ln_1), norm(a.ffn_norm, b.ln_2);
        const std::vector<const Linear<double>*> qkv = {&a.attention.wq, &a.attention.wk, &a.attention.wv};
        for (i64 j = 0; j < 3; ++j) {  // the GPT keeps the three matrices side by side in one
            set(qkv[j]->W, b.attn.c_attn.W.value().slice(j * c.d_model, (j + 1) * c.d_model, 1));
            set(qkv[j]->b, b.attn.c_attn.b.value().slice(j * c.d_model, (j + 1) * c.d_model));
        }
        linear(a.attention.wo, b.attn.c_proj), linear(a.feed_forward.w1, b.mlp.c_fc), linear(a.feed_forward.w2, b.mlp.c_proj);
    }
    norm(*to.norm, *from.ln_f), set(to.output->W, from.lm_head->W.value());
    const ArrI idx({2, c.block_size}, torch_rng().randint(0, c.vocab_size, static_cast<std::size_t>(2 * c.block_size)));
    const double diff = max_abs_diff(to(idx).value(), from(idx).value());
    if (diff > 1e-12 || to.n_params() != from.n_params()) throw std::logic_error("row 0 of the ablation is not the GPT");
    print("  row 0 check: our class with GPT-2's switches == ../transformer/'s GPT ({:,} params), logits max |diff| = {:.1e}", to.n_params(), diff);
}

/// Two-sided p-value of a paired t-test: the chance of a mean difference at least this large if the
/// change did nothing. a[s] and b[s] used the same seed s.
double paired_p(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> d;
    for (std::size_t i = 0; i < a.size(); ++i) d.push_back(a[i] - b[i]);
    const double n = static_cast<double>(d.size());
    return t_two_sided(average(d) / (std_dev(d, 1) / std::sqrt(n)), n - 1);
}

/// Prints the table and adds it to the saved results.
void print_ablation(const std::vector<Row>& rows, const std::vector<Archive>& runs, i64 seeds, Archive& save) {
    std::vector<std::string> names;
    std::vector<ArrD> all;
    std::vector<double> params, means, before, first;
    print("  {:24s}{:>9s}{:>24s}{:>9s}{:>7s}   per seed", "", "params", "val loss (mean ± std)", "change", "p");
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::vector<Archive> mine(runs.begin() + static_cast<i64>(r) * seeds, runs.begin() + static_cast<i64>(r + 1) * seeds);
        const std::vector<double> val = last(mine, "val");
        const std::string p = r > 0 && seeds > 1 ? f("{:.2f}", paired_p(val, before)) : "";
        print("  {:24s}{:9,d}{:15.3f} ± {:.3f}{:>9s}{:>7s}   {}", rows[r].name, static_cast<i64>(mine[0].number("n_params")), average(val), spread(val),
              r ? f("{:+.3f}", average(val) - average(before)) : "", p, list(val));
        names.push_back(rows[r].name), params.push_back(mine[0].number("n_params")), means.push_back(average(val)), all.push_back(ArrD::from(val));
        if (r == 0) first = val;
        before = val;
    }
    if (seeds > 1) print("  the last row against the first: {:+.3f}, p = {:.2f}", means.back() - means[0], paired_p(before, first));
    save.put_text("ablation.names", Json(names).dump());
    save.put("ablation.params", params), save.put("ablation.val", stack(all));  // (row, seed)
}

// ---------------------------------------------------------------- (d) bf16

/// The nearest number that bf16 can hold. It is a float with only the upper 16 of its 32 bits: the same
/// range, but 8 significant bits instead of 24. A tie goes to the even neighbour.
float to_bf16(float x) {
    const u32 bits = std::bit_cast<u32>(x);
    return std::bit_cast<float>((bits + 0x7FFFu + (bits >> 16 & 1u)) & 0xFFFF0000u);
}
/// Round a tensor on the way forward, and its gradient on the way back.
Tensor<float> bf16(const Tensor<float>& x) {
    const auto n = x.node();
    return Tensor<float>(x.value().map(to_bf16), "bf16", {x}, [n](const ArrF& g) { n->add_grad(g.map(to_bf16)); });
}
/// The forward pass of `m` with the output of every layer rounded to bf16. The weights, the residual
/// stream x and the loss stay in float: that is what makes it MIXED precision. (There are no fast bf16
/// products in this repo, so this shows what the rounding does to the numbers and says nothing about speed.)
Tensor<float> bf16_forward(const LLaMA<float>& m, const ArrI& idx) {
    Tensor<float> x = bf16(m.tok_embeddings(idx));
    for (const Block<float>& blk : m.layers) {
        x = x + bf16(blk.attention(bf16(blk.attention_norm(x)), m.freqs_cis));
        x = x + bf16(blk.feed_forward(bf16(blk.ffn_norm(x))));
    }
    return bf16((*m.output)(bf16((*m.norm)(x))));
}
/// The most significant bits that any number of `a` uses: up to 24 for float, up to 8 for bf16.
int significant_bits(const ArrF& a) {
    int most = 0;
    for (const float x : a) most = std::max(most, 24 - std::countr_zero(std::bit_cast<u32>(x) | 1u << 23));
    return most;
}

void bf16_demo(const Config& c, const Data& data, const Options& o, i64 steps = 150) {
    print("\nPart (d): bf16, imitated by rounding the output of every layer ({} steps, same init and same batches for both)", steps);
    std::vector<std::vector<double>> losses(2);  // of the last batch: [format][seed]
    for (const bool low : {false, true}) {
        int logit_bits = 0, weight_bits = 0;
        for (i64 seed = 0; seed < o.seeds; ++seed) {
            manual_seed(static_cast<u64>(seed));
            const LLaMA<float> m(c);
            TorchRng batches(0);
            AdamW<float> opt = gpt::make_optimizer(m, o.lr, o.weight_decay);
            Tensor<float> logits, loss;
            for (i64 s = 0; s < steps; ++s) {
                const Batch b = gpt::random_batch(data.train, o.batch_size, o.block_size, batches);
                logits = low ? bf16_forward(m, b.x) : m(b.x);
                loss = cross_entropy(logits, b.y);
                opt.zero_grad();
                loss.backward();
                opt.step();
            }
            losses[low].push_back(loss.item());
            logit_bits = significant_bits(logits.value()), weight_bits = significant_bits(m.output->W.value());
        }
        print("  {:6s} final train loss per seed: {}   significant bits: logits {}, weights {}", low ? "bf16" : "float", list(losses[low]), logit_bits, weight_bits);
    }
    std::vector<double> by_format, by_seed;  // sizes of the differences
    for (std::size_t i = 0; i < losses[0].size(); ++i) {
        by_format.push_back(std::abs(losses[1][i] - losses[0][i]));
        for (std::size_t j = 0; j < i; ++j) by_seed.push_back(std::abs(losses[0][i] - losses[0][j]));
    }
    print("  average difference between the two formats: {:.3f}, between two seeds: {}", average(by_format), by_seed.empty() ? "?" : f("{:.3f}", average(by_seed)));

    manual_seed(0);
    const LLaMA<float> m(c);
    TorchRng batches(1);
    const ArrI x = gpt::random_batch(data.train, 8, o.block_size, batches).x;
    const NoGrad no_grad;
    const ArrF exact = m(x).value(), rounded = bf16_forward(m, x).value();
    print("  same weights, one forward: relative logit error of bf16 = {:.1e} (8 significant bits: one rounding moves a number by at most 2^-8 = 3.9e-3 of its size)",
          norm(rounded - exact) / norm(exact));
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Compare the mini-LLaMA with the mini-GPT on the autograd engine, and measure every change alone.");
    Options o;
    const std::string file = args.str("--file", transformer::default_text());
    o.dropout = args.real("--dropout", o.dropout);
    o.batch_size = args.integer("--batch-size", o.batch_size), o.block_size = args.integer("--block-size", o.block_size);
    o.steps = args.integer("--steps", o.steps, "part (b)"), o.ablation_steps = args.integer("--ablation-steps", o.ablation_steps, "part (c)");
    o.seeds = args.integer("--seeds", o.seeds, "init/dropout seeds per model");
    o.workers = args.integer("--workers", std::min(9, num_threads()), "parallel training processes (1 = run everything in this process)");
    o.lr = args.real("--lr", o.lr), o.warmup = args.integer("--warmup", o.warmup), o.weight_decay = args.real("--weight-decay", o.weight_decay);
    o.eval_every = args.integer("--eval-every", o.eval_every, "part (b), validation curve");
    const double val_frac = args.real("--val-frac", 0.1);
    const bool skip_ablation = args.flag("--skip-ablation");
    const std::string path = args.str("--save", repo_path("llama/llama_autograd.bin"));
    const i64 train_only = args.integer("--train-only", -1, "used for the worker processes: only do this training run and save it");
    args.done();
    set_num_threads(1);  // the fastest setting for a model this small

    const Data data = split_data(file, val_frac);
    const i64 V = data.vocab.size();
    const Config base = llama_config(V, o);
    Config matched = base;
    matched.ffn_hidden = matched_ffn_hidden(transformer::param_count_formula(gpt_config(V, o)), base);
    const std::vector<Row> rows = ablation(base);

    std::vector<Job> jobs;
    const u64 seeds = static_cast<u64>(o.seeds);
    for (u64 s = 0; s < seeds; ++s) jobs.push_back({std::nullopt, s, o.steps, o.eval_every});
    for (u64 s = 0; s < seeds; ++s) jobs.push_back({matched, s, o.steps, o.eval_every, s == 0});
    for (const Row& r : rows)
        for (u64 s = 0; s < seeds; ++s) jobs.push_back({r.config, s, o.ablation_steps, o.ablation_steps});
    if (train_only >= 0) {
        const std::size_t i = static_cast<std::size_t>(train_only);
        run_job(jobs.at(i), data, o).save(result_file(i));
        return 0;
    }
    const std::vector<std::string> options(argv + 1, argv + argc);
    std::vector<i64> seed_list(seeds);
    std::iota(seed_list.begin(), seed_list.end(), 0);

    print("Part (a): autograd == our hand-written model (double, random weights)");
    check_against_hand_written(4, false);
    check_against_hand_written(2, false);
    check_against_hand_written(1, true);
    print("Same logits and same gradients as our hand-written forward and backward ✔\n");

    print("Part (b): train on {} chars, validate on the last {}. {} steps, batch {}, dropout {}, same batches,\n  init/dropout seeds {}, {} worker processes", data.train.size(),
          data.val.size(), o.steps, o.batch_size, o.dropout, seed_list, o.workers);
    double t0 = now();
    const std::vector<Archive> both = run_jobs(jobs, 0, 2 * seeds, data, o, options);
    const std::vector<Archive> gpts(both.begin(), both.begin() + o.seeds), llamas(both.begin() + o.seeds, both.end());
    print("  GPT   (../transformer): {:,} params", static_cast<i64>(gpts[0].number("n_params")));
    print("  LLaMA (GQA 4q/2kv, SwiGLU hidden {} to match): {:,} params   ({} runs in {:.0f} s)\n", matched.ffn_hidden, static_cast<i64>(llamas[0].number("n_params")), both.size(), now() - t0);
    print("{:8s}{:>9s}{:>12s}{:>16s}{:>16s}{:>9s}   val per seed", "", "params", "train loss", "val loss", "best val", "val ppl");
    print_comparison("GPT", gpts);
    print_comparison("LLaMA", llamas);
    const double uniform = std::log(static_cast<double>(V));
    print("{:8s}{:9s}{:12.3f}{:9.3f}{:23s}{:9d}", "uniform", "", uniform, uniform, "", V);

    LLaMA<float> trained(matched);
    trained.load(llamas[0], "weights.");
    trained.eval();
    manual_seed(0);
    print("\n===== LLaMA (seed 0) sample (temperature 0.8, top-k 10) =====");
    print("{}", data.vocab.decode(trained.generate({data.train[0]}, 300, 0.8, 10)));

    Archive save;
    for (const auto& [name, runs] : {std::pair("GPT", gpts), std::pair("LLaMA", llamas)})
        for (const char* curve : {"step", "train", "val", "time"}) save.put(f("{}.{}", name, curve), curves(runs, curve));
    save.put("n_params", std::vector<double>{gpts[0].number("n_params"), llamas[0].number("n_params")});
    if (!skip_ablation) {
        print("\nPart (c): ablation, one change at a time ({} steps, seeds {}, same batches, dropout {})", o.ablation_steps, seed_list, o.dropout);
        check_row0_is_gpt(rows[0].config, gpt_config(V, o));
        t0 = now();
        const std::vector<Archive> runs = run_jobs(jobs, 2 * seeds, rows.size() * seeds, data, o, options);
        print_ablation(rows, runs, o.seeds, save);
        save.put("ablation.steps", static_cast<double>(o.ablation_steps));
        print("  ({} runs in {:.0f} s)", runs.size(), now() - t0);
    }
    bf16_demo(base, data, o);
    save.save(path);
    print("\nSaved results to {} (used by make_figures.cpp)", shown_path(path));
}
