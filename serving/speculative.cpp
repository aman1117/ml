/// Speculative decoding (speculative.hpp) on the trained mini-GPT:
///
///   1. the accept/reject rule, checked numerically (and a naive rule that is biased);
///   2. greedy speculative decoding == greedy target decoding, token for token;
///   3. a statistical test: the 1st to 3rd generated characters after "The " over 20,000 runs match
///      the target's exact distribution;
///   4. acceptance rate and speed-up against γ, for a small GPT and for a table of 6-grams as draft.
///
///     ./run serving/speculative                    (~8 s, and a few more to train the draft once)
///     ./run serving/speculative --samples 5000
#include "serving/speculative.hpp"

#include "common/args.hpp"

using namespace serving;

namespace {

void print_model(const std::string& name, GPT<float>& model, const std::vector<i64>& held) {
    print("{:7s} {:,} params ({} layer{}, d={}) held-out loss {:.3f}", name, model.n_params(), model.config.n_layer,
          model.config.n_layer > 1 ? "s" : "", model.config.d_model, evaluate(model, held));
}

void check_rule() {
    print("\n== 1. The rule, numerically (V = 10, random p and q, 200,000 draws) ==");
    const RuleTest r = rule_test();
    print("  accept rate {:.4f} (theory Σ min(p, q) = {:.4f})", r.accept_rate, r.expected_accept_rate);
    for (const auto& [name, fit] : {std::pair{"exact rule", r.exact}, std::pair{"naive rule", r.naive}})
        print("  {}: TV(empirical, p) = {:.4f}, chi² = {:.1f} (dof {}, p=0.001 critical {:.1f}) -> {}", name, fit.tv,
              fit.chi2, fit.dof, fit.critical, fit.ok() ? "matches p" : "does NOT match p");
}

void check_greedy(const Vocab& vocab) {
    print("\n== 2. Greedy speculative == greedy target (double, 300 tokens, γ = 4) ==");
    GPT<double> target = get_model<double>(false).model, small = get_draft<double>(vocab, false);
    GPTDraft<double> draft(small);
    for (const std::string prompt : {"The keeper", "She cleaned"}) {
        const std::vector<i64> ids = vocab.encode(prompt);
        Generator a(0), b(0);
        const std::vector<i64> fast = speculative_generate(target, draft, ids, 300, a, {.temperature = 0});
        print("  {}: identical = {}  ({}...)", repr(prompt),
              fast == generate_ids(target, ids, 300, b, {.temperature = 0}), repr(vocab.decode(fast).substr(0, 50)));
    }
}

void check_distribution(GPT<float>& target, Draft& draft, const Vocab& vocab, i64 samples) {
    print("\n== 3. Distribution test: prompt 'The ', temperature 1, γ = 3, {:,} runs ==",
          samples);  // many next characters are likely: a demanding test
    const DistributionTest t = distribution_test(target, draft, vocab.encode("The "), samples);
    for (std::size_t i = 0; i < t.tokens.size(); ++i) {
        const Fit& fit = t.tokens[i];
        print("  token {}: TV = {:.4f}, chi² = {:.1f} (dof {}, critical {:.1f}) {}", i + 1, fit.tv, fit.chi2, fit.dof,
              fit.critical, fit.ok() ? "OK" : "MISMATCH");
    }
    print("  (token 1 comes from the prefill; tokens 2-3 went through accept/reject: {}/{} drafts accepted)",
          t.stats.accepted, t.stats.proposed);
}

void print_sweep(const std::string& name, double temperature, const Sweep& s) {
    print("  {} draft, temperature {} (plain target decoding: {:.4f} ms/token)", name, temperature,
          s.plain_s_per_token * 1e3);
    print("  {:>5s} {:>9s} {:>10s} {:>19s} {:>12s} {:>7s} {:>9s} {:>9s}", "γ", "accept α", "draft kept",
          "tokens/target pass", "tokens/round", "theory", "ms/token", "speed-up");
    for (const SweepRow& r : s.rows)
        print("  {:5d} {:9.3f} {:10.3f} {:19.2f} {:12.2f} {:7.2f} {:9.4f} {:8.2f}x", r.gamma, r.stats.alpha(),
              static_cast<double>(r.stats.accepted) / static_cast<double>(r.stats.proposed), r.tokens_per_pass,
              r.tokens_per_round(), expected_tokens(r.stats.alpha(), r.gamma), r.s_per_token * 1e3, r.speedup);
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Speculative decoding: exact, and faster if the draft is cheap.");
    const i64 samples = args.integer("--samples", 20000, "runs for the statistical test");
    args.done();
    auto [target, vocab, version] = get_model();
    GPT<float> small = get_draft(vocab);
    const std::vector<i64> held = heldout_ids(vocab);
    print();
    print_model("target:", target, held);
    print_model("draft:", small, held);

    check_rule();
    check_greedy(vocab);
    GPTDraft<float> gpt(small);
    NGramDraft ngram(train_ids(vocab), vocab.size());
    check_distribution(target, gpt, vocab, samples);

    print("\n== 4. Speed: 5 prompts x 150 tokens ==");
    const CallCosts c = call_costs(target, small, ngram);
    print("  one target decode step {:.4f} ms; one target pass over 5 tokens {:.4f} ms ({:.2f}x a single step)",
          c.target_step * 1e3, c.target_pass * 1e3, c.target_pass / c.target_step);
    print("  one GPT-draft step {:.4f} ms ({:.2f}x the target); one n-gram draft lookup {:.4f} ms ({:.2f}x)",
          c.draft_step * 1e3, c.draft_step / c.target_step, c.ngram_lookup * 1e3, c.ngram_lookup / c.target_step);
    for (const double temperature : {0.8, 0.0}) print_sweep("gpt", temperature, sweep(target, gpt, vocab, temperature));
    for (const double temperature : {0.8, 0.0})
        print_sweep("ngram", temperature, sweep(target, ngram, vocab, temperature));
    print(
        "  α = accepted / tested drafts; drafts after a rejection are thrown away untested, so the share\n"
        "  of the draft that is kept falls as γ grows. 'theory' = 1 + α + ... + α^γ assumes a full draft in\n"
        "  every round; our 32-token window cuts drafts short near its end.");
}
