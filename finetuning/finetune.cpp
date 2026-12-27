/// Fine-tuning a GPT end to end on our autograd engine: SFT (full and LoRA) and DPO, with no wrapper
/// library: our own LoRA, our own masked loss, our own DPO loss, our own training loops.
///
/// 1. Equivalence: LoRA as a formula for the weight (lora_autograd.hpp) == the hand-written layer of
///    lora.hpp. The GPT of ../transformer/transformer.hpp and the one of transformer_autograd.hpp, both
///    with LoRA on q,k,v,o,fc,proj, get the same weights; we compare logits, the masked SFT loss, the DPO
///    loss and the gradients of every A and B (double), and the merged forward pass.
/// 2. The experiment of finetune.hpp (README sections 7-11): 1-shot prompt, SFT full, SFT + replay,
///    SFT LoRA, DPO, DPO + NLL. Results (curves, the singular values of the full fine-tune's ΔW, ...)
///    are saved to finetuning/finetune_results.bin for make_figures.cpp.
///
///     ./run finetuning/finetune
///     ./run finetuning/finetune --rank 2 --targets q,v --beta 0.1
#include "finetuning/finetune.hpp"

#include "common/args.hpp"
#include "common/stats.hpp"

using namespace finetuning_autograd;

namespace {

// ---------------------------------------------------------------- part 1

/// The largest difference between the gradients of the adapters of the two models.
double max_grad_diff(const LoRA<double>& automatic, const transformer::Params<double>& by_hand) {
    const auto a = automatic.named_parameters();
    double worst = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].first != by_hand[i].name) throw std::logic_error("the adapters are in another order: " + a[i].first + ", " + by_hand[i].name);
        worst = std::max(worst, max_abs_diff(a[i].second.grad(), *by_hand[i].grad));
    }
    return worst;
}

void check_against_by_hand() {
    const transformer::Config c{.vocab_size = 11, .n_layer = 2, .n_head = 4, .d_model = 16, .block_size = 9};
    const i64 V = c.vocab_size, B = 3, T = c.block_size;
    Generator rng(0);
    transformer::GPT<double> by_hand(c);
    for (const auto& p : by_hand.params()) *p.value = randn(rng, p.value->shape()) * 0.3 + (p.name.ends_with("gamma") ? 1.0 : 0.0);
    FineTuned<transformer_autograd::GPT<double>, double> automatic{std::make_unique<transformer_autograd::GPT<double>>(c)};
    transformer_autograd::copy_weights(by_hand, *automatic.model);  // base weights first, then adapt both
    finetuning::apply_lora(by_hand, 3, 6.0);
    apply_lora(automatic, 3, 6.0);
    const auto params = finetuning::lora_params(by_hand);
    for (const auto& p : params) *p.value = randn(rng, p.value->shape()) * 0.3;  // B = 0 at the start would hide bugs in dA
    const auto adapters = automatic.lora->named_parameters();
    for (std::size_t i = 0; i < params.size(); ++i) adapters[i].second.node()->value = *params[i].value;
    if (automatic.n_trainable() != finetuning::n_params(params)) throw std::logic_error("not the same number of adapter parameters");

    const ArrI idx = randint(rng, 0, V, {B, T}), y = randint(rng, 0, V, {B, T});
    ArrD m({B, T});
    for (double& x : m) x = rng.random() < 0.5;
    Dict<std::string, double> worst;

    // masked SFT loss
    const transformer::Loss<double> sft = finetuning::masked_cross_entropy(by_hand.forward(idx), y, m);
    by_hand.dlogits = sft.dlogits;
    by_hand.backward();
    const Tensor<double> logits = automatic(idx), loss = masked_ce(logits, y, m);
    loss.backward();
    worst["logits"] = max_abs_diff(logits.value(), by_hand.forward(idx));
    worst["SFT loss"] = std::fabs(loss.item() - sft.value);
    worst["SFT dA,dB"] = max_grad_diff(*automatic.lora, params);

    // DPO loss: rows 0..1 = "chosen", rows 1..2 = "rejected" (any sequences will do)
    const ArrD ref = randn(rng, {2, 2});
    const std::vector<i64> rows = {0, 1, 1, 2};
    const ArrI idx2 = idx.take(rows), y2 = y.take(rows);
    const ArrD m2 = m.take(rows);
    const finetuning::SequenceLogprob<double> lp = finetuning::sequence_logprob(by_hand.forward(idx2), y2, m2);
    const finetuning::DpoLoss dpo = finetuning::dpo_loss(lp.logp.slice(0, 2), lp.logp.slice(2, 4), ref.row(0), ref.row(1), 0.5);
    by_hand.dlogits = finetuning::sequence_logprob_backward(concat<double>({dpo.d_chosen, dpo.d_rejected}), lp.probs, y2, m2);
    by_hand.backward();
    for (auto [name, p] : adapters) p.zero_grad();
    const Tensor<double> pi = sequence_logprob(automatic(idx2), y2, m2);
    const Tensor<double> automatic_dpo = dpo_loss(pi.slice(0, 2), pi.slice(2, 4), ref.row(0), ref.row(1), 0.5).loss;
    automatic_dpo.backward();
    worst["DPO loss"] = std::fabs(automatic_dpo.item() - dpo.value);
    worst["DPO dA,dB"] = max_grad_diff(*automatic.lora, params);

    // merge: no adapters left, and still the function that the unmerged layers of lora.hpp compute
    automatic.merge();
    worst["merged logits"] = max_abs_diff(automatic(idx).value(), by_hand.forward(idx));
    for (const auto& [name, diff] : worst) {
        print("  {:14s} max |autograd - by hand| = {:.1e}", name, diff);
        if (diff > 1e-10) throw std::logic_error(name + ": the two versions disagree");
    }
    print("autograd LoRA + losses == lora.hpp (forward, SFT/DPO gradients, merge) ✔");
}

/// greedy_answers() uses a KV cache. It must give the same answers as running the whole model for every token.
void check_cache() {
    manual_seed(0);
    const transformer::Config c{.vocab_size = 11, .n_layer = 2, .n_head = 4, .d_model = 16, .block_size = 24};
    const Model m{std::make_unique<GPT>(c)};
    for (const Tensor<float>& p : m.model->parameters()) p.node()->value *= 10.0f;  // larger weights: more varied answers
    std::vector<std::vector<i64>> prompts;
    for (const i64 n : {1, 5, 9, 14, 20, 24}) prompts.push_back(torch_rng().randint(0, c.vocab_size, static_cast<std::size_t>(n)));
    const NoGrad no_grad;
    const auto simple = finetuning::greedy_generate([&](const ArrI& ids) { return m(ids).value(); }, prompts, 0, 12, c.block_size);
    if (greedy_answers(m, prompts, 0, 12) != simple) throw std::logic_error("the KV cache changes an answer");
    print("greedy decoding with the KV cache == without it, for prompts of 1 to {} tokens ✔\n", c.block_size);
}

// ---------------------------------------------------------------- part 2

std::string percent(double x) { return f("{:5.1f}%", 100 * x); }

void print_table(const Dict<std::string, Row>& results) {
    print("{:22s}{:>10s}{:>7s}{:>8s}{:>8s}{:>8s}{:>8s}{:>8s}{:>8s}{:>9s}{:>8s}{:>8s}", "", "trainable", "time", "train", "para.", "para.", "unseen", "unseen", "out of", "unknown", "story", "story");
    print("{:22s}{:>10s}{:>7s}{:>8s}{:>8s}{:>8s}{:>8s}{:>8s}{:>8s}{:>9s}{:>8s}{:>8s}", "", "params", "(s)", "exact", "exact", "format", "exact", "format", "scope", "place", "train", "val");
    for (const auto& [name, r] : results) {
        const Scores& s = r.scores;
        print("{:22s}{:>10,}{:7.1f}{:>8s}{:>8s}{:>8s}{:>8s}{:>8s}{:>8s}{:>9s}{:8.3f}{:8.3f}", name, r.params, r.seconds, percent(s.at("train").exact), percent(s.at("paraphrase").exact),
              percent(s.at("paraphrase").format), percent(s.at("unseen_fact").exact), percent(s.at("unseen_fact").format), percent(s.at("out_of_scope").exact),
              percent(s.at("unknown_place").exact), r.story_train, r.story_val);
    }
}

/// How often the answers to one split are a refusal, right or wrong.
double refusal_rate(const Row& r, const std::vector<Chat>& rows, const std::string& split) {
    double refused = 0, n = 0;
    for (std::size_t i = 0; i < rows.size(); ++i)
        if (rows[i].split == split) ++n, refused += r.answers[i].text == finetuning::REFUSAL || r.answers[i].text == finetuning::NOT_IN_HANDBOOK;
    return refused / n;
}

void print_spectrum(const Results& r) {
    const auto& [name, s] = r.full.front();
    std::vector<double> ranks;
    for (const auto& [key, v] : r.full) ranks.push_back(static_cast<double>(energy_rank(v)));
    std::string top;
    for (i64 i = 0; i < 6; ++i) top += f(" {:.3f}", s[i]);
    print("\nIs the full fine-tune's update low-rank? ΔW = W_after - W_before of {} {}:\n  top singular values{} ... smallest {:.4f}", name, shape_str({128, 384}), top, s[-1 + s.size()]);
    print("  {} of {} directions hold 90% of ‖ΔW‖² (a random Gaussian matrix of that shape needs {}); median over all {} block matrices: {}. "
          "LoRA r={}'s ΔW has rank <= {} by construction (one rank-{} adapter per q, k, v).",
          energy_rank(s), s.size(), energy_rank(r.random), ranks.size(), static_cast<i64>(median(ranks)), r.settings.rank, 3 * r.settings.rank, r.settings.rank);
}

/// The first question of every test split, and what each model answers.
void print_answers(const Experiment& e) {
    print("\nSome held-out answers:");
    std::vector<std::string> shown;
    for (std::size_t i = 0; i < e.env.test.size(); ++i) {
        const Chat& c = e.env.test[i];
        if (std::find(shown.begin(), shown.end(), c.split) != shown.end()) continue;
        shown.push_back(c.split);
        print("  [{}] {} (gold: {})", c.split, repr(c.question()), repr(c.answer()));
        for (const auto& [name, r] : e.results) print("      {:22s} -> {}{}", name, repr(utf8_prefix(r.answers[i].text, 44)), r.answers[i].stopped ? "" : " (no stop)");
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Full fine-tuning, LoRA, replay, DPO and DPO + NLL of a small GPT on the lighthouse chats.");
    Settings s;
    s.rank = args.integer("--rank", s.rank);
    s.alpha = args.real("--alpha", s.alpha);
    s.targets = finetuning::parse_targets(args.str("--targets", join(ALL_TARGETS, ","), "comma list from q,k,v,o,fc,proj"));
    s.sft_steps = args.integer("--sft-steps", s.sft_steps);
    s.batch_size = args.integer("--batch-size", s.batch_size);
    s.full_lr = args.real("--full-lr", s.full_lr);
    s.lora_lr = args.real("--lora-lr", s.lora_lr);
    s.replay = args.integer("--replay", s.replay, "story windows mixed into every SFT step of the replay row");
    s.dpo_steps = args.integer("--dpo-steps", s.dpo_steps);
    s.dpo_lr = args.real("--dpo-lr", s.dpo_lr);
    s.beta = args.real("--beta", s.beta);
    s.nll = args.real("--nll", s.nll, "weight of the NLL loss on the chosen answers in the DPO+NLL row");
    const bool no_check = args.flag("--no-check", "skip part 1");
    args.done();

    const double start = now();
    set_num_threads(THREADS);
    if (!no_check) {
        print("Part 1: LoRA on the autograd engine vs lora.hpp (double, random A and B)");
        check_against_by_hand();
        check_cache();
    }
    print("Part 2: fine-tuning on the lighthouse handbook (domain_data.hpp)\n");
    const Experiment e = run_experiment(s);

    print("\nResults on held-out questions (greedy decoding). exact = the whole answer is right; format = the right\n"
          "kind of answer, then <|end|>; out of scope / unknown place = gives the right refusal; story = loss\n"
          "per char on the pretraining text (train part / held-out part): the forgetting probe.\n");
    print_table(e.results);
    print("\nHow often each model refuses (any refusal), per test split:");
    for (const auto& [name, r] : e.results) {
        std::vector<std::string> rates;
        for (const std::string split : {"paraphrase", "unseen_fact", "out_of_scope", "unknown_place"}) rates.push_back(split + " " + percent(refusal_rate(r, e.env.test, split)));
        print("  {:22s} {}", name, join(rates, "  "));
    }
    const Results summary = summarize(e, s);
    print_spectrum(summary);
    print_answers(e);
    save_results(summary);
    print("\nsaved curves and spectra to {}; total {:.0f} s", shown_path(results_path()), now() - start);
}
