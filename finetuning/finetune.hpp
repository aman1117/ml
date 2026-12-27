#pragma once
/// @file
/// The fine-tuning experiment of README sections 7 to 11, on the lighthouse chats of domain_data.hpp. It
/// has no wrapper library: our own LoRA, masked loss, DPO loss and training loops, on our autograd engine.
///
///     base     pretrain a 4-layer GPT on ../rnn/input.txt (90% train / 10% held out), or load
///              finetuning/base_gpt.bin; evaluate it with a 1-shot prompt
///     SFT full every weight trains (masked loss on the assistant tokens only)
///     SFT LoRA the base is frozen; rank-8 adapters on q,k,v,o and both MLP matrices
///     DPO      on top of the SFT LoRA model (merged): a fresh LoRA is the policy, a frozen copy of
///              the SFT model is the reference
/// For each: exact-match accuracy and format adherence on held-out questions, the refusal rate on
/// unknown lighthouses, and CATASTROPHIC FORGETTING (loss on the story before/after), plus trainable
/// parameters and wall-clock time.
///
/// finetune.cpp runs it and prints the tables; make_figures.cpp draws them.

#include <memory>
#include <string>
#include <vector>

#include "common/linalg.hpp"
#include "common/parallel.hpp"
#include "finetuning/lora_autograd.hpp"

namespace finetuning_autograd {

using finetuning::Answer;
using finetuning::Chat;
using finetuning::Encoded;
using finetuning::EncodedPair;
using finetuning::PaddedBatch;
using finetuning::Score;
using finetuning::Scores;
using finetuning::TrainOptions;
using transformer::lr_at;
using GPT = transformer_autograd::GPT<float>;
using Model = FineTuned<GPT>;

inline const transformer::Config GPT_CONFIG{.vocab_size = 0, .n_layer = 4, .n_head = 4, .d_model = 128, .block_size = 128};
constexpr double DROPOUT = 0.1;
constexpr int THREADS = 4;
inline std::string gpt_path() { return repo_path("finetuning/base_gpt.bin"); }
inline std::string results_path() { return repo_path("finetuning/finetune_results.bin"); }

struct Settings {
    i64 rank = 8;
    double alpha = 16;
    std::vector<std::string> targets = ALL_TARGETS;
    i64 sft_steps = 500, batch_size = 16;
    double full_lr = 1e-3, lora_lr = 3e-3;
    i64 replay = 4;  ///< story windows mixed into every step of the replay run
    i64 dpo_steps = 150;
    double dpo_lr = 1e-3, beta = 0.5, nll = 1.0;
};

struct Environment {
    Vocab vocab;
    std::vector<i64> story_train, story_val;
    std::vector<Chat> train, test;
    std::vector<Encoded> sft;        ///< the training chats as ids
    std::vector<EncodedPair> pairs;  ///< the preference pairs as ids
};
inline Environment setup() {
    set_num_threads(THREADS);
    const std::string story = finetuning::load_story();
    const Vocab vocab = finetuning::build_vocab(story);
    const std::vector<i64> ids = vocab.encode(story);
    const auto cut = ids.end() - static_cast<i64>(ids.size()) / 10;  // the last 10% are held out
    finetuning::Dataset d = finetuning::load_data();
    Environment env{vocab, {ids.begin(), cut}, {cut, ids.end()}, std::move(d.train), std::move(d.test), {}, {}};
    env.sft = finetuning::encode_chats(env.train, vocab);
    env.pairs = finetuning::encode_pairs(d.prefs, vocab);
    return env;
}

// ---------------------------------------------------------------- the base model

inline void update(AdamW<float>& opt, const Tensor<float>& loss, const std::vector<Tensor<float>>& params, double lr) {
    opt.set_lr(lr);
    opt.zero_grad();
    loss.backward();
    clip_grad_norm(params, 1.0);
    opt.step();
}

inline std::unique_ptr<GPT> pretrain(const Environment& env, bool log, i64 steps = 1000, double lr = 2e-3, u64 seed = 0) {
    transformer::Config c = GPT_CONFIG;
    c.vocab_size = env.vocab.size();
    manual_seed(seed);
    auto model = std::make_unique<GPT>(c, DROPOUT);
    const std::vector<Tensor<float>> params = model->parameters();
    AdamW<float> opt(params, lr, 0.1, 0.9, 0.95);
    TorchRng g(seed);
    for (i64 step = 0; step < steps; ++step) {
        const transformer::Batch b = transformer_autograd::random_batch(env.story_train, 16, c.block_size, g);
        const Tensor<float> loss = model->loss(b.x, b.y);
        update(opt, loss, params, lr_at(step, lr, 100, steps));
        if (log && step % 250 == 0) print("  pretrain step {:4d} | loss {:.3f}", step, loss.item());
    }
    return model;
}

struct Base {
    std::unique_ptr<GPT> model;
    double seconds;  ///< how long the pretraining took
};
/// Load finetuning/base_gpt.bin, or pretrain the base model and save it.
inline Base get_base(const Environment& env, bool log = true) {
    const std::string chars = Json(env.vocab.chars).dump();
    transformer::Config c = GPT_CONFIG;
    c.vocab_size = env.vocab.size();
    const std::string config = transformer::to_json(c).dump();
    if (file_exists(gpt_path())) {
        const Archive a = Archive::load(gpt_path());
        if (a.text("chars") == chars && a.text("config") == config) {
            auto model = std::make_unique<GPT>(c, DROPOUT);
            model->load(a);
            return {std::move(model), a.number("seconds")};
        }
    }
    if (log) print("pretraining the base GPT on {} chars of ../rnn/input.txt (the last {} are held out)...", env.story_train.size(), env.story_val.size());
    const double t0 = now();
    Base base{pretrain(env, log), 0};
    base.seconds = now() - t0;
    Archive a;
    a.put_text("chars", chars), a.put_text("config", config), a.put("seconds", base.seconds);
    base.model->save(a);
    a.save(gpt_path());
    return base;
}

/// An independent copy. Building a model draws initial weights that the copy then replaces; the
/// generator is put back, so that making a copy does not change the random numbers that follow.
inline std::unique_ptr<GPT> clone(const GPT& m) {
    const TorchRng before = torch_rng();
    auto copy = std::make_unique<GPT>(m.config, DROPOUT);
    torch_rng() = before;
    copy->copy_from(m);
    return copy;
}

// ---------------------------------------------------------------- training loops

/// Shuffle every epoch and hand out batches of indices for ever; what is left at the end of an epoch
/// is dropped.
class Batches {
  public:
    Batches(std::size_t n, i64 batch_size, TorchRng& g) : n_(static_cast<i64>(n)), size_(batch_size), at_(n_), g_(g) {
        if (size_ > n_) throw std::invalid_argument("the batch is larger than the data");
    }
    std::vector<i64> next() {
        if (at_ + size_ > n_) perm_ = g_.randperm(n_), at_ = 0;
        at_ += size_;
        return {perm_.begin() + at_ - size_, perm_.begin() + at_};
    }

  private:
    i64 n_, size_, at_;
    TorchRng& g_;
    std::vector<i64> perm_;
};

/// Supervised fine-tuning on the masked loss. Trains whatever `m` lets train; returns the loss of
/// every step. Replay adds the plain next-character loss of some windows of PRETRAINING text to every
/// step: the simplest defence against forgetting.
inline std::vector<double> train_sft(Model& m, const std::vector<Encoded>& data, const TrainOptions& o, i64 replay = 0, const std::vector<i64>& story = {}) {
    const std::vector<Tensor<float>> params = m.trainable();
    AdamW<float> opt(params, o.lr, 0.0, 0.9, 0.95);
    TorchRng g(o.seed);
    Batches batches(data.size(), o.batch_size, g);
    std::vector<double> losses;
    m.model->train();
    for (i64 step = 0; step < o.steps; ++step) {
        std::vector<const Encoded*> rows;
        for (const i64 i : batches.next()) rows.push_back(&data[i]);
        const PaddedBatch b = finetuning::pad_batch(rows);
        Tensor<float> loss = masked_ce(m(b.x), b.y, b.mask);
        if (replay > 0) {
            const transformer::Batch s = transformer_autograd::random_batch(story, replay, m.model->config.block_size, g);
            loss = loss + cross_entropy(m(s.x), s.y);
        }
        update(opt, loss, params, lr_at(step, o.lr, o.steps / 10, o.steps));
        losses.push_back(loss.item());
        if (o.logs(step)) print("    step {:4d} | masked loss {:.4f}", step, loss.item());
    }
    return losses;
}

/// What one DPO step reports, averaged over its pairs.
struct DpoStep {
    double loss, margin, accuracy;
    double chosen, rejected;  ///< log π - log π_ref of the two answers
};

/// log π(answer) of every pair, without a graph: the chosen answers, then the rejected ones.
inline std::pair<ArrF, ArrF> pair_logprobs(const Model& m, const std::vector<EncodedPair>& pairs) {
    const NoGrad no_grad;
    m.model->eval();
    std::vector<ArrF> chosen, rejected;
    for (std::size_t lo = 0; lo < pairs.size(); lo += 64) {
        std::vector<i64> ix;
        for (std::size_t i = lo; i < std::min(pairs.size(), lo + 64); ++i) ix.push_back(static_cast<i64>(i));
        const PaddedBatch b = finetuning::pair_batch(pairs, ix);
        const ArrF lp = sequence_logprob(m(b.x), b.y, b.mask).value();
        const i64 n = static_cast<i64>(ix.size());
        chosen.push_back(lp.slice(0, n)), rejected.push_back(lp.slice(n, 2 * n));
    }
    return {concat(chosen), concat(rejected)};
}

/// DPO: the reference model is frozen; only what the policy lets train moves.
inline std::vector<DpoStep> train_dpo(Model& policy, const Model& reference, const std::vector<EncodedPair>& pairs, const TrainOptions& o) {
    const auto [ref_w, ref_l] = pair_logprobs(reference, pairs);  // the reference never changes: compute once
    const std::vector<Tensor<float>> params = policy.trainable();
    AdamW<float> opt(params, o.lr, 0.0, 0.9, 0.95);
    TorchRng g(o.seed);
    Batches batches(pairs.size(), o.batch_size, g);
    std::vector<DpoStep> history;
    // Dropout OFF: with dropout the policy and the reference would disagree even before the first
    // update, and the log-prob ratios would be noise.
    policy.model->eval();
    for (i64 step = 0; step < o.steps; ++step) {
        const std::vector<i64> ix = batches.next();
        const i64 n = static_cast<i64>(ix.size());
        const PaddedBatch b = finetuning::pair_batch(pairs, ix);
        const Tensor<float> trained = token_logprobs(policy(b.x), b.y) * b.mask.as<float>();  // log p of the answers' tokens
        const Tensor<float> lp = sum(trained, 1), pi_w = lp.slice(0, n), pi_l = lp.slice(n, 2 * n);
        const ArrF rw = ref_w.take(ix), rl = ref_l.take(ix);
        const DpoLoss<float> dpo = dpo_loss(pi_w, pi_l, rw, rl, o.beta);
        Tensor<float> total = dpo.loss;
        if (o.nll != 0)  // also keep the chosen answers likely (their loss per token)
            total = total - sum(trained.slice(0, n)) * static_cast<float>(o.nll / sum(b.mask.slice(0, n)));
        update(opt, total, params, lr_at(step, o.lr, o.steps / 10, o.steps));
        const DpoStep s{dpo.loss.item(), mean(dpo.z.value()), mean(dpo.z.value() > 0.0f), mean(pi_w.value() - rw), mean(pi_l.value() - rl)};
        history.push_back(s);
        if (o.logs(step))
            print("    step {:4d} | DPO loss {:.3f} | margin {:+6.2f} | Δlog π chosen {:+6.2f} rejected {:+7.2f} | pref. acc {:.2f}", step, s.loss, s.margin, s.chosen, s.rejected, s.accuracy);
    }
    return history;
}

// ---------------------------------------------------------------- evaluation

struct Row {
    Scores scores;
    std::vector<Answer> answers;  ///< to the test questions
    double story_train = 0, story_val = 0;
    i64 params = 0;
    double seconds = 0;
    std::vector<double> curve;
    std::vector<DpoStep> dpo;
};

/// Next-character loss over all windows of the text that don't overlap (the forgetting probe).
inline double story_loss(const Model& m, const std::vector<i64>& text) {
    const NoGrad no_grad;
    m.model->eval();
    const transformer::Batch b = transformer::all_windows(text, m.model->config.block_size);
    return cross_entropy(m(b.x), b.y).item();
}
/// finetuning::greedy_generate with a KV cache (../transformer/generate.hpp explains it for one sequence).
/// The prompts go through the model in one pass; after that, a step runs only the newest token of every row,
/// ~20 times less work here. Rows have different lengths, so each one has its own next position.
inline std::vector<std::vector<i64>> greedy_answers(const Model& m, const std::vector<std::vector<i64>>& prompts, i64 end, i64 max_new = 40) {
    const NoGrad no_grad;
    m.model->eval();
    if (m.lora) m.lora->attach();
    const GPT& gpt = *m.model;
    const i64 B = static_cast<i64>(prompts.size()), C = gpt.config.d_model, heads = gpt.config.n_head, hs = C / heads;
    std::vector<i64> length;  // tokens of every row so far
    for (const std::vector<i64>& p : prompts) length.push_back(static_cast<i64>(p.size()));
    const i64 longest = *std::max_element(length.begin(), length.end()), width = std::min(gpt.config.block_size, longest + max_new);
    if (longest > width) throw std::invalid_argument("greedy_answers: a prompt is longer than block_size");

    // K and V of the token at position p of a row live in place p: (B, heads, width, hs) per layer.
    std::vector<Tensor<float>> K, V;
    for (std::size_t l = 0; l < gpt.blocks.size(); ++l) K.emplace_back(ArrF({B, heads, width, hs})), V.emplace_back(ArrF({B, heads, width, hs}));
    // Run n new tokens per row, the first one at position start[row]. Returns their features (B * n, C).
    const auto run = [&](const ArrI& ids, const std::vector<i64>& start) {
        const i64 n = ids.dim(1);
        ArrI position({B, n});
        Mask visible({B, 1, n, width});  // a token sees its own row up to itself
        for (i64 b = 0; b < B; ++b)
            for (i64 t = 0; t < n; ++t) {
                position(b, t) = start[b] + t;
                for (i64 j = 0; j <= start[b] + t; ++j) visible(b, 0, t, j) = 1;
            }
        Tensor<float> x = gpt.wte(ids) + gpt.wpe(position);
        for (std::size_t l = 0; l < gpt.blocks.size(); ++l) {
            const auto& blk = gpt.blocks[l];
            const Tensor<float> qkv = blk.attn.c_attn(blk.ln_1(x));
            const auto part = [&](i64 i) { return qkv.slice(i * C, (i + 1) * C, 2).reshape({B, n, heads, hs}).swapaxes(1, 2); };
            const ArrF k = part(1).value(), v = part(2).value();
            for (i64 b = 0; b < B; ++b)
                for (i64 h = 0; h < heads; ++h) {
                    std::copy_n(&k(b, h, 0, 0), n * hs, &K[l].value()(b, h, start[b], 0));
                    std::copy_n(&v(b, h, 0, 0), n * hs, &V[l].value()(b, h, start[b], 0));
                }
            const Tensor<float> y = attention(part(0), K[l], V[l], {.mask = &visible});
            x = x + blk.attn.c_proj(y.swapaxes(1, 2).reshape({B, n, C}));
            x = x + blk.mlp(blk.ln_2(x));
        }
        return x.reshape({B * n, C});
    };

    ArrI ids({B, longest}, end);  // right-padded: what follows a prompt is never seen, and overwritten later
    std::vector<i64> last;        // the row of x with the newest token of every sequence
    for (i64 b = 0; b < B; ++b) std::copy(prompts[b].begin(), prompts[b].end(), &ids(b, 0)), last.push_back(b * longest + length[b] - 1);
    Tensor<float> newest = run(ids, std::vector<i64>(prompts.size(), 0)).take(last);

    std::vector<std::vector<i64>> out(prompts.size());
    std::vector<bool> done;
    for (const i64 n : length) done.push_back(n == width);  // no room for an answer
    for (i64 step = 0; step < max_new; ++step) {
        const ArrI next = argmax((*gpt.lm_head)((*gpt.ln_f)(newest)).value(), 1);
        std::vector<i64> at;
        for (i64 b = 0; b < B; ++b) {
            if (!done[b]) out[b].push_back(next[b]), done[b] = next[b] == end || ++length[b] == width;
            at.push_back(length[b] - 1);
        }
        if (std::all_of(done.begin(), done.end(), [](bool d) { return d; })) break;
        newest = run(next.reshape({B, 1}), at);  // finished rows run along; their tokens are not used
    }
    return out;
}

/// Greedy answers to all questions, stopped by `end`, scored; and the loss on the story.
inline Row evaluate(const Model& m, const Environment& env, const std::vector<std::vector<i64>>& prompts, i64 end) {
    std::vector<Chat> rows = env.train;
    rows.insert(rows.end(), env.test.begin(), env.test.end());
    const std::vector<Answer> answers = finetuning::answers_from(greedy_answers(m, prompts, end), end, env.vocab);
    Row r;
    r.scores = finetuning::score(rows, answers);
    r.answers.assign(answers.begin() + static_cast<i64>(env.train.size()), answers.end());
    r.story_train = story_loss(m, env.story_train), r.story_val = story_loss(m, env.story_val);
    return r;
}
inline Row evaluate(const Model& m, const Environment& env) {
    std::vector<std::vector<i64>> prompts;
    for (const std::vector<Chat>* rows : {&env.train, &env.test})
        for (const Chat& c : *rows) prompts.push_back(env.vocab.encode(finetuning::render({c.messages[0]}, true)));
    return evaluate(m, env, prompts, env.vocab.id(finetuning::END));
}
/// The base model has never seen a chat or our reserved tokens, so give it the task in the plain-text
/// form it knows (quoted dialogue, as in the story), with one solved example of the same kind (all that
/// fits in 128 characters).
inline Row few_shot_evaluate(const Model& m, const Environment& env) {
    std::vector<std::vector<i64>> prompts;
    for (const std::vector<Chat>* rows : {&env.train, &env.test})
        for (const Chat& c : *rows) {
            std::vector<const Chat*> shots;
            for (const Chat& s : env.train)
                if (s.attribute == c.attribute && s.entity != c.entity) shots.push_back(&s);
            const Chat& shot = *shots[prompts.size() % shots.size()];
            prompts.push_back(env.vocab.encode(f("\"{}\"\n\"{}\"\n\"{}\"\n\"", shot.question(), shot.answer(), c.question())));
        }
    return evaluate(m, env, prompts, env.vocab.id("\""));
}

// ---------------------------------------------------------------- one row of the results table

inline Row sft_row(const std::string& name, Model& m, const Environment& env, const Settings& s, double lr, i64 replay = 0, bool log = true) {
    if (log)
        print("\n{}: {:,} trainable params, {} steps x {} chats, lr {}{}", name, m.n_trainable(), s.sft_steps, s.batch_size, lr, replay > 0 ? f(", + {} story windows per step", replay) : "");
    const i64 n = m.n_trainable();
    const double t0 = now();
    std::vector<double> curve = train_sft(m, env.sft, {.steps = s.sft_steps, .lr = lr, .batch_size = s.batch_size, .log_every = log ? s.sft_steps / 2 : 0}, replay, env.story_train);
    Row r = evaluate(m, env);
    r.params = n, r.curve = std::move(curve), r.seconds = now() - t0;
    return r;
}
/// policy = SFT model + fresh LoRA; reference = the SFT model, frozen.
inline Row dpo_row(const std::string& name, const Model& sft, const Environment& env, const Settings& s, double nll, bool log = true) {
    Model policy{clone(*sft.model)};
    apply_lora(policy, s.rank, s.alpha, s.targets, 1);
    if (log)
        print("\n{}: {} pairs, beta {}, lr {}, {} steps, NLL weight {:g}; policy = SFT LoRA model (merged) + fresh LoRA ({:,} params), reference = frozen copy",
              name, env.pairs.size(), s.beta, s.dpo_lr, s.dpo_steps, nll, policy.n_trainable());
    const i64 n = policy.n_trainable();
    const double t0 = now();
    std::vector<DpoStep> history = train_dpo(policy, sft, env.pairs, {.steps = s.dpo_steps, .lr = s.dpo_lr, .batch_size = s.batch_size, .log_every = log ? s.dpo_steps / 3 : 0, .beta = s.beta, .nll = nll});
    Row r = evaluate(policy, env);
    r.params = n, r.dpo = std::move(history), r.seconds = now() - t0;
    return r;
}

// ---------------------------------------------------------------- the update of a full fine-tune

/// Singular values of ΔW = W_tuned - W_base for every matrix of the blocks.
inline Dict<std::string, ArrD> delta_spectra(const GPT& base, const GPT& tuned) {
    Dict<std::string, ArrD> out;
    const auto a = base.named_parameters(), b = tuned.named_parameters();
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].first.starts_with("h.") && a[i].first.ends_with(".W")) out[a[i].first] = svd(b[i].second.value().as<double>() - a[i].second.value().as<double>()).S;
    return out;
}
/// How many singular directions hold `fraction` of ‖ΔW‖² (the sum of the squared singular values).
inline i64 energy_rank(const ArrD& s, double fraction = 0.9) {
    const ArrD energy = cumsum(s * s) / sum(s * s);
    return std::lower_bound(energy.begin(), energy.end(), fraction) - energy.begin() + 1;
}

// ---------------------------------------------------------------- the experiment

struct Experiment {
    Environment env;
    Base base;
    std::unique_ptr<GPT> full;  ///< after full fine-tuning
    Model sft;                  ///< after LoRA SFT, merged
    Dict<std::string, Row> results;
};
/// All rows of the results table.
inline Experiment run_experiment(const Settings& s, bool log = true) {
    Environment env = setup();
    Base base = get_base(env, log);
    const i64 n_all = base.model->n_params();
    Dict<std::string, Row> results;
    const auto say = [&](const std::string& line) {
        if (log) print("{}", line);
    };

    const Model pretrained{clone(*base.model)};
    double t0 = now();
    Row r = few_shot_evaluate(pretrained, env);
    r.seconds = now() - t0;
    const transformer::Config& c = base.model->config;
    say(f("base model: {:,} params ({} layers, d_model {}, block {}), pretrained in {:.0f} s; story loss train {:.3f} / held-out {:.3f} (uniform: ln({}) = {:.3f})",
          n_all, c.n_layer, c.d_model, c.block_size, base.seconds, r.story_train, r.story_val, env.vocab.size(), std::log(static_cast<double>(env.vocab.size()))));
    for (std::size_t i = 0; i < 2; ++i) say(f("  1-shot: {} -> {}", repr(env.test[i].question()), repr(utf8_prefix(r.answers[i].text, 40))));
    results["base, 1-shot prompt"] = std::move(r);

    Model full{clone(*base.model)};
    manual_seed(0);
    results["SFT full"] = sft_row("(a) SFT, full fine-tuning", full, env, s, s.full_lr, 0, log);

    Model replay{clone(*base.model)};
    manual_seed(0);
    results["SFT full + replay"] = sft_row("(a') SFT, full fine-tuning + replay of pretraining text", replay, env, s, s.full_lr, s.replay, log);

    Model lora{clone(*base.model)};
    apply_lora(lora, s.rank, s.alpha, s.targets);
    manual_seed(0);
    results[f("SFT LoRA r={}", s.rank)] = sft_row(f("(b) SFT, LoRA r={} alpha={:g} on {} ({:.1%} of the weights)", s.rank, s.alpha, join(s.targets, ","), static_cast<double>(lora.n_trainable()) / static_cast<double>(n_all)), lora, env, s, s.lora_lr, 0, log);
    lora.merge();

    results["LoRA SFT + DPO"] = dpo_row("(c) DPO", lora, env, s, 0.0, log);
    results["LoRA SFT + DPO+NLL"] = dpo_row("(c') DPO + NLL on the chosen answers (RPO)", lora, env, s, s.nll, log);
    return {std::move(env), std::move(base), std::move(full.model), std::move(lora), std::move(results)};
}

// ---------------------------------------------------------------- saved results, for make_figures.cpp

/// What the figures need.
struct Results {
    Settings settings;
    Dict<std::string, Row> rows;             ///< without the answers
    Dict<std::string, ArrD> full, lora;      ///< singular values of ΔW per matrix
    ArrD random;                             ///< of a random matrix as large as the first one
};

inline void save_results(const Results& r) {
    Archive a;
    const Settings& s = r.settings;
    a.put_text("settings", Json::object({{"rank", s.rank}, {"alpha", s.alpha}, {"targets", Json(s.targets)}, {"sft_steps", s.sft_steps}, {"batch_size", s.batch_size},
                                         {"full_lr", s.full_lr}, {"lora_lr", s.lora_lr}, {"replay", s.replay}, {"dpo_steps", s.dpo_steps}, {"dpo_lr", s.dpo_lr}, {"beta", s.beta}, {"nll", s.nll}}).dump());
    Json rows = Json::object();
    for (const auto& [name, row] : r.rows) {
        Json scores = Json::object();
        for (const auto& [split, x] : row.scores) scores[split] = Json::object({{"n", x.n}, {"exact", x.exact}, {"format", x.format}});
        rows[name] = Json::object({{"scores", scores}, {"params", row.params}, {"seconds", row.seconds}, {"story_train", row.story_train}, {"story_val", row.story_val}});
        a.put("curve." + name, row.curve);
        ArrD dpo({static_cast<i64>(row.dpo.size()), 5});
        for (std::size_t i = 0; i < row.dpo.size(); ++i) {
            const DpoStep& d = row.dpo[i];
            dpo.set_row(static_cast<i64>(i), ArrD::of({d.loss, d.margin, d.accuracy, d.chosen, d.rejected}));
        }
        a.put("dpo." + name, dpo);
    }
    a.put_text("rows", rows.dump());
    for (const auto& [name, v] : r.full) a.put("full." + name, v);
    for (const auto& [name, v] : r.lora) a.put("lora." + name, v);
    a.put("random", r.random);
    a.save(results_path());
}
inline Results load_results() {
    const Archive a = Archive::load(results_path());
    const Json s = Json::parse(a.text("settings"));
    Results r;
    r.settings = {s["rank"].integer(), s["alpha"].number(), {}, s["sft_steps"].integer(), s["batch_size"].integer(), s["full_lr"].number(), s["lora_lr"].number(),
                  s["replay"].integer(), s["dpo_steps"].integer(), s["dpo_lr"].number(), s["beta"].number(), s["nll"].number()};
    for (const Json& t : s["targets"].items()) r.settings.targets.push_back(t.str());
    for (const auto& [name, j] : Json::parse(a.text("rows")).members()) {
        Row row;
        for (const auto& [split, x] : j["scores"].members()) row.scores[split] = {x["n"].integer(), x["exact"].number(), x["format"].number()};
        row.params = j["params"].integer(), row.seconds = j["seconds"].number(), row.story_train = j["story_train"].number(), row.story_val = j["story_val"].number();
        row.curve = a.get<double>("curve." + name).vec();
        const ArrD dpo = a.get<double>("dpo." + name);
        for (i64 i = 0; i < dpo.dim(0); ++i) row.dpo.push_back({dpo(i, 0), dpo(i, 1), dpo(i, 2), dpo(i, 3), dpo(i, 4)});
        r.rows[name] = std::move(row);
    }
    for (const std::string& name : a.names()) {
        if (name.starts_with("full.")) r.full[name.substr(5)] = a.get<double>(name);
        if (name.starts_with("lora.")) r.lora[name.substr(5)] = a.get<double>(name);
    }
    r.random = a.get<double>("random");
    return r;
}
/// The numbers for the figures: the spectra of both ΔW, and of a random matrix of the same shape.
inline Results summarize(const Experiment& e, const Settings& s) {
    Results r{s, e.results, delta_spectra(*e.base.model, *e.full), delta_spectra(*e.base.model, *e.sft.model), {}};
    TorchRng g(0);
    ArrD noise(e.base.model->blocks[0].attn.c_attn.W.t().shape());
    g.fill_normal(std::span<double>(noise.vec()));
    r.random = svd(noise).S;
    return r;
}

}  // namespace finetuning_autograd
