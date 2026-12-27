#pragma once
/// @file
/// Speculative decoding from scratch: a small DRAFT model guesses γ tokens, the big TARGET model
/// checks all of them in ONE forward pass, and a rejection-sampling rule keeps the output
/// distribution EXACTLY the target's (Leviathan et al. 2023, Chen et al. 2023).
///
/// Why it works: a decode step of a big model is memory-bound (batching.cpp), so scoring γ+1 tokens
/// in one pass costs about the same as scoring 1. If the draft is often right, we get several tokens
/// per target pass.
///
/// The rule, for each drafted token x ~ q (draft) with target distribution p:
///     accept x with probability min(1, p(x) / q(x));
///     on the first rejection, sample from the residual  norm(max(0, p - q))  and stop;
///     if all γ are accepted, sample one bonus token from the target's next p.
/// Then P(output = x) = q(x)·min(1, p(x)/q(x)) + P(reject)·residual(x) = p(x).

#include "serving/batching.hpp"

namespace serving {

using Probs = std::vector<double>;

/// The draft: a 6 times smaller GPT (1 layer, d = 32) trained on the same text (a few seconds) and
/// kept in serving/draft_cache.bin (ignored by git).
template <class R = float>
GPT<R> get_draft(const Vocab& vocab, bool verbose = true) {
    const std::string path = repo_path("serving/draft_cache.bin");
    if (!file_exists(path) || !(transformer::load_model<R>(path).vocab == vocab)) {
        const double t0 = now();
        auto [model, history] = transformer::train(
            train_ids(vocab), {.vocab_size = vocab.size(), .n_layer = 1, .n_head = 2, .d_model = 32, .block_size = 32},
            {.steps = 1500, .verbose = false});
        transformer::save_model(path, model, vocab, &history);
        if (verbose) print("(trained the draft model in {:.1f} s -> {})", now() - t0, shown_path(path));
    }
    return transformer::load_model<R>(path).model;
}

/// The distribution that sample_next() samples from. Temperature 0 puts everything on the best token.
template <class R>
Probs probs(const Array<R>& logits, double temperature, i64 top_k = 0) {
    ArrD z = logits.template as<double>();
    if (temperature == 0) {
        Probs p(static_cast<std::size_t>(z.size()), 0.0);
        p[argmax(z)] = 1;
        return p;
    }
    z /= temperature;
    if (top_k > 0 && top_k < z.size()) {
        Probs sorted = z.vec();
        std::sort(sorted.begin(), sorted.end());
        for (double& v : z)
            if (v < sorted[sorted.size() - top_k]) v = -std::numeric_limits<double>::infinity();
    }
    return softmax(z).vec();
}

/// Feed several tokens at once on top of a KV cache: one forward pass. Token i sits at position
/// cache.length() + i and sees the cache and tokens 0..i. Returns one row of logits per token.
template <class R>
Array<R> extend(GPT<R>& model, const std::vector<i64>& tokens, KVCache<R>& cache) {
    const i64 before = cache.length(), n = static_cast<i64>(tokens.size());
    std::vector<i64> positions(tokens.size());
    std::iota(positions.begin(), positions.end(), before);
    Mask mask({1, n, before + n});
    for (i64 i = 0; i < n; ++i)
        for (i64 j = 0; j <= before + i; ++j) mask(0, i, j) = 1;
    Array<R> x = embed(model, tokens, positions).reshape({1, n, model.config.d_model});
    for (std::size_t l = 0; l < model.blocks.size(); ++l) {
        Block<R>& blk = model.blocks[l];
        CausalSelfAttention<R>& a = blk.attn;
        a.project(blk.ln_1.forward(x));  // (1, nh, n, hs)
        cache.k[l] = concat<R>({cache.k[l], a.k.row(0)}, 1);
        cache.v[l] = concat<R>({cache.v[l], a.v.row(0)}, 1);
        const Shape s = {1, a.n_head, before + n, a.hs};
        x += a.c_proj->forward(a.merge_heads(attend(a.q, cache.k[l].reshape(s), cache.v[l].reshape(s), mask, a.scale)));
        x += blk.mlp.forward(blk.ln_2.forward(x));
    }
    return model.unembed(model.ln_f.forward(x)).row(0);
}
/// Roll the cache back to its first n tokens (forget rejected drafts).
template <class R>
void truncate(KVCache<R>& cache, i64 n) {
    for (Array<R>& k : cache.k) k = k.slice(0, n, 1);
    for (Array<R>& v : cache.v) v = v.slice(0, n, 1);
}

struct Verdict {
    i64 accepted;  ///< how many drafts were kept
    i64 next;      ///< the token after them: from the residual, or the bonus token
};
/// The exact rule. ps: g+1 target distributions, qs: g draft distributions, drafts: g tokens with
/// drafts[i] ~ qs[i].
inline Verdict accept_reject(const std::vector<Probs>& ps, const std::vector<Probs>& qs, const std::vector<i64>& drafts,
                             Generator& rng) {
    for (std::size_t i = 0; i < drafts.size(); ++i) {
        const i64 x = drafts[i];
        if (rng.random() < std::min(1.0, ps[i][x] / qs[i][x])) continue;
        Probs residual(ps[i].size());
        for (std::size_t t = 0; t < residual.size(); ++t) residual[t] = std::max(ps[i][t] - qs[i][t], 0.0);
        const double sum = total(residual);
        for (double& r : residual) r /= sum;
        return {static_cast<i64>(i), rng.choice(sum > 0 ? residual : ps[i])};
    }
    return {static_cast<i64>(drafts.size()), rng.choice(ps.back())};
}

// ---------------------------------------------------------------- drafts

/// Something that guesses the next token. It remembers the text it has seen so far.
class Draft {
  public:
    virtual ~Draft() = default;
    /// Start again with this text.
    virtual void reset(const std::vector<i64>& ids) = 0;
    /// Append tokens and return the scores of the next one.
    virtual ArrD feed(const std::vector<i64>& tokens) = 0;
    /// Forget everything after the first n tokens.
    virtual void truncate(i64 n) = 0;
    virtual i64 length() const = 0;
};

/// A small GPT with its own KV cache.
template <class R>
class GPTDraft : public Draft {
  public:
    explicit GPTDraft(GPT<R>& model) : model_(model) {}
    void reset(const std::vector<i64>& ids) override { cache_ = prefill(model_, ids).cache; }
    ArrD feed(const std::vector<i64>& tokens) override {
        return extend(model_, tokens, cache_).row(-1).template as<double>();
    }
    void truncate(i64 n) override { serving::truncate(cache_, n); }
    i64 length() const override { return cache_.length(); }

  private:
    GPT<R>& model_;
    KVCache<R> cache_;
};

/// A draft without a neural network: how often each character followed the longest matching context
/// (up to n-1 characters) in the training text, lightly smoothed.
class NGramDraft : public Draft {
  public:
    NGramDraft(const std::vector<i64>& data, i64 V, i64 n = 6, double smooth = 0.01) : V_(V), n_(n), smooth_(smooth) {
        for (i64 k = 0; k < n; ++k)
            for (i64 i = k; i < static_cast<i64>(data.size()); ++i) {
                Probs& counts = table_[{data.begin() + i - k, data.begin() + i}];
                counts.resize(static_cast<std::size_t>(V));
                ++counts[data[i]];
            }
    }
    void reset(const std::vector<i64>& ids) override { seen_ = ids; }
    ArrD feed(const std::vector<i64>& tokens) override {
        seen_.insert(seen_.end(), tokens.begin(), tokens.end());
        for (i64 k = std::min(n_ - 1, length());; --k) {  // k = 0, the empty context, is always there
            const auto it = table_.find({seen_.end() - k, seen_.end()});
            if (it == table_.end()) continue;
            const double all = total(it->second) + smooth_ * static_cast<double>(V_);
            return ArrD::from(it->second).map([&](double count) { return std::log((count + smooth_) / all); });
        }
    }
    void truncate(i64 n) override { seen_.resize(static_cast<std::size_t>(n)); }
    i64 length() const override { return static_cast<i64>(seen_.size()); }

  private:
    i64 V_, n_;
    double smooth_;
    std::unordered_map<std::vector<i64>, Probs, KeyHash> table_;  ///< context -> counts of the next character
    std::vector<i64> seen_;
};

// ---------------------------------------------------------------- the loop

struct SpeculationStats {
    i64 target_passes = 0, rounds = 0;
    i64 proposed = 0;  ///< drafted tokens
    i64 tested = 0;    ///< drafts that met the accept/reject rule: those after a rejection are thrown away untested
    i64 accepted = 0;
    /// The chance that a tested draft is accepted.
    double alpha() const { return static_cast<double>(accepted) / static_cast<double>(std::max<i64>(1, tested)); }
};
struct SpeculationOptions {
    i64 gamma = 4;
    double temperature = 0.8;
    i64 top_k = 0;
};

/// n new tokens from the TARGET's distribution, with exactly the window rule of generate_ids()
/// (prefill the last T tokens; when the window is full, keep the last T/2).
///
/// Between rounds the target cache holds all tokens of the window except the newest one, which has
/// not been fed yet. One round: the draft reads what it has not seen and proposes g tokens; ONE
/// target pass over [newest, x_1 .. x_g] gives the g+1 distributions p_1 .. p_{g+1}; accept or
/// reject; roll the caches back to the accepted tokens.
template <class R>
std::vector<i64> speculative_generate(GPT<R>& target, Draft& draft, std::vector<i64> ids, i64 n, Generator& rng,
                                      const SpeculationOptions& o = {}, SpeculationStats* stats = nullptr) {
    SpeculationStats unused;
    SpeculationStats& st = stats ? *stats : unused;
    const i64 T = target.config.block_size, start = static_cast<i64>(ids.size());
    const auto newest = [&](i64 k, i64 without = 0) {
        return std::vector<i64>(ids.end() - std::min<i64>(k, static_cast<i64>(ids.size())), ids.end() - without);
    };

    transformer::Prefilled<R> first = prefill(target, newest(T));
    KVCache<R> cache = std::move(first.cache);
    draft.reset(newest(T));
    ++st.target_passes;
    ids.push_back(rng.choice(probs(first.logits, o.temperature, o.top_k)));
    std::vector<i64> unseen = {ids.back()};  // tokens the draft has not read yet
    while (static_cast<i64>(ids.size()) - start < n) {
        if (cache.length() == T) {  // the window is full: the same slide as generate_ids()
            cache = prefill(target, newest(T / 2, 1)).cache;
            draft.reset(newest(T / 2, 1));
            unseen = {ids.back()};
            ++st.target_passes;
        }
        const i64 c = cache.length(), made = static_cast<i64>(ids.size()) - start;
        const i64 g = std::min({o.gamma, T - c - 1, n - made});  // never draft across a window slide
        std::vector<i64> drafts;
        std::vector<Probs> qs, ps;
        ArrD scores = draft.feed(unseen);
        for (i64 i = 0; i < g; ++i) {
            qs.push_back(probs(scores, o.temperature, o.top_k));
            drafts.push_back(rng.choice(qs.back()));
            if (i + 1 < g) scores = draft.feed({drafts.back()});
        }
        std::vector<i64> fed = {ids.back()};
        fed.insert(fed.end(), drafts.begin(), drafts.end());
        const Array<R> logits = extend(target, fed, cache);  // ONE target pass, g+1 positions
        for (i64 i = 0; i <= g; ++i) ps.push_back(probs(logits.row(i), o.temperature, o.top_k));
        const Verdict v = accept_reject(ps, qs, drafts, rng);
        ++st.target_passes, ++st.rounds;
        st.proposed += g, st.accepted += v.accepted, st.tested += std::min(v.accepted + 1, g);

        ids.insert(ids.end(), drafts.begin(), drafts.begin() + v.accepted);
        ids.push_back(v.next);
        const i64 keep = c + 1 + v.accepted;  // the newest token and the accepted drafts
        truncate(cache, keep);
        const i64 draft_keep = std::min(draft.length(), keep);  // it never read its own last guess
        draft.truncate(draft_keep);
        unseen = newest(1 + keep - draft_keep);
    }
    return {ids.begin() + start, ids.begin() + start + n};
}

// ---------------------------------------------------------------- is it really the target's distribution?

/// The value that a chi-square variable exceeds with probability p (bisection on the tail).
inline double chi2_critical(i64 dof, double p = 0.001) {
    double lo = 0, hi = 1000;
    for (int i = 0; i < 100; ++i) {
        const double mid = (lo + hi) / 2;
        (chi2_sf(mid, static_cast<double>(dof)) > p ? lo : hi) = mid;
    }
    return lo;
}
struct Fit {
    double tv;        ///< total variation distance: half the sum of |seen share - p|
    double chi2;      ///< sum of (seen - expected)² / expected
    i64 dof;          ///< degrees of freedom: outcomes - 1
    double critical;  ///< a larger chi2 happens by luck once in 1,000 experiments
    bool ok() const { return chi2 < critical; }
};
/// Do these counts look like draws from p? Outcomes with fewer than 5 expected draws are merged.
inline Fit test_fit(const std::vector<double>& counts, const Probs& p) {
    const double N = total(counts);
    Fit fit{0, 0, -1, 0};
    double rare_seen = 0, rare_expected = 0;
    const auto add = [&](double seen, double expected) {
        fit.chi2 += (seen - expected) * (seen - expected) / expected, ++fit.dof;
    };
    for (std::size_t i = 0; i < p.size(); ++i) {
        fit.tv += std::fabs(counts[i] / N - p[i]) / 2;
        if (p[i] * N >= 5) add(counts[i], p[i] * N);
        else rare_seen += counts[i], rare_expected += p[i] * N;
    }
    if (rare_expected > 0) add(rare_seen, rare_expected);
    fit.critical = chi2_critical(fit.dof);
    return fit;
}

struct RuleTest {
    Fit exact, naive;
    double accept_rate, expected_accept_rate;  ///< the second one is Σ min(p, q) = 1 - TV(p, q)
};
/// Draft x ~ q, apply the rule, count the results and compare with p, for random p and q. The naive
/// rule (keep x if p(x) >= q(x), else sample from p) fails the same test.
inline RuleTest rule_test(i64 V = 10, i64 N = 200000, u64 seed = 0) {
    Generator rng(seed);
    const Probs half(static_cast<std::size_t>(V), 0.5), p = rng.dirichlet(half), q = rng.dirichlet(half);
    const std::vector<i64> x = rng.choice(V, N, true, q);
    const std::vector<double> u = rng.random(static_cast<std::size_t>(N));
    Probs residual(p.size());
    double overlap = 0;
    for (std::size_t i = 0; i < p.size(); ++i)
        residual[i] = std::max(p[i] - q[i], 0.0), overlap += std::min(p[i], q[i]);
    const double sum = total(residual);
    for (double& r : residual) r /= sum;
    const std::vector<i64> from_residual = rng.choice(V, N, true, residual), from_p = rng.choice(V, N, true, p);

    std::vector<double> exact(p.size()), naive(p.size());
    i64 accepted = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const bool accept = u[i] < std::min(1.0, p[x[i]] / q[x[i]]);
        accepted += accept;
        ++exact[accept ? x[i] : from_residual[i]];
        ++naive[p[x[i]] >= q[x[i]] ? x[i] : from_p[i]];
    }
    return {test_fit(exact, p), test_fit(naive, p), static_cast<double>(accepted) / static_cast<double>(N), overlap};
}

/// The exact distribution of the 1st, 2nd and 3rd generated token under the target alone, by going
/// through every possible beginning: P(x2) = Σ over x1 of P(x1) P(x2 | x1), and so on.
template <class R>
std::vector<Probs> exact_marginals(GPT<R>& model, const std::vector<i64>& prompt, double temperature, i64 depth = 3) {
    const i64 V = model.config.vocab_size, L = static_cast<i64>(prompt.size());
    if (L + depth - 1 > model.config.block_size) throw std::invalid_argument("keep the test inside one window");
    std::vector<Probs> out;
    Probs beginnings = {1.0};  // the probability of every sequence of d tokens, in order
    for (i64 d = 0; d < depth; ++d) {
        const i64 n = static_cast<i64>(beginnings.size());
        ArrI rows({n, L + d});  // each beginning is a number with d digits in base V
        for (i64 r = 0; r < n; ++r) {
            std::copy(prompt.begin(), prompt.end(), &rows(r, 0));
            for (i64 i = d - 1, rest = r; i >= 0; --i, rest /= V) rows(r, L + i) = rest % V;
        }
        const Array<R> logits = model.forward(rows);
        Probs marginal(static_cast<std::size_t>(V)), longer;
        for (i64 r = 0; r < n; ++r) {
            const Probs next = probs(logits.row(r).row(-1), temperature);
            for (i64 x = 0; x < V; ++x)
                marginal[x] += beginnings[r] * next[x], longer.push_back(beginnings[r] * next[x]);
        }
        out.push_back(marginal);
        beginnings = std::move(longer);
    }
    return out;
}

struct DistributionTest {
    std::vector<Fit> tokens;                  ///< one per generated token
    std::vector<std::vector<double>> counts;  ///< how often each character was the 1st, 2nd, 3rd token
    SpeculationStats stats;
};
/// N independent speculative runs of 3 tokens: compare how often each token appears at each place
/// with the exact target distribution.
template <class R>
DistributionTest distribution_test(GPT<R>& target, Draft& draft, const std::vector<i64>& prompt, i64 N, i64 gamma = 3,
                                   u64 seed = 0) {
    const std::vector<Probs> exact = exact_marginals(target, prompt, 1.0);
    Generator rng(seed);
    DistributionTest out;
    out.counts.assign(3, std::vector<double>(exact[0].size()));
    for (i64 run = 0; run < N; ++run) {
        const std::vector<i64> tokens =
            speculative_generate(target, draft, prompt, 3, rng, {.gamma = gamma, .temperature = 1}, &out.stats);
        for (std::size_t i = 0; i < 3; ++i) ++out.counts[i][tokens[i]];
    }
    for (std::size_t i = 0; i < 3; ++i) out.tokens.push_back(test_fit(out.counts[i], exact[i]));
    return out;
}

// ---------------------------------------------------------------- speed

/// Tokens per round if every tested draft is accepted independently with probability α: one token
/// for sure, a second with probability α, a third with α², ...  1 + α + ... + α^γ.
inline double expected_tokens(double alpha, i64 gamma) {
    double sum = 0, power = 1;
    for (i64 i = 0; i <= gamma; ++i) sum += power, power *= alpha;
    return sum;
}

inline const std::vector<std::string> SWEEP_PROMPTS = {"The keeper", "One morning", "The girl saw", "\"Good morning,\"",
                                                       "The sea was"};

struct SweepRow {
    i64 gamma;
    SpeculationStats stats;
    double s_per_token, speedup;
    double tokens_per_pass;  ///< prefills count as target passes too
    double tokens_per_round() const {
        return 1 + static_cast<double>(stats.accepted) / static_cast<double>(stats.rounds);
    }
};
struct Sweep {
    double plain_s_per_token;
    std::vector<SweepRow> rows;
};
/// Acceptance and speed against γ: n tokens for each prompt, on one core.
inline Sweep sweep(GPT<float>& target, Draft& draft, const Vocab& vocab, double temperature, i64 n = 150,
                   const std::vector<i64>& gammas = {1, 2, 3, 4, 5, 6, 8}) {
    const OneCore one_core;
    std::vector<std::vector<i64>> prompts;
    for (const std::string& p : SWEEP_PROMPTS) prompts.push_back(vocab.encode(p));
    const double tokens = static_cast<double>(n) * static_cast<double>(prompts.size());
    Sweep out{best_time(
                  [&] {
                      for (std::size_t i = 0; i < prompts.size(); ++i) {
                          Generator rng(i);
                          generate_ids(target, prompts[i], n, rng, {.temperature = temperature});
                      }
                  },
                  5, cpu_time) /
                  tokens,
              {}};
    for (const i64 gamma : gammas) {
        SpeculationStats st;
        const double t = best_time(
                             [&] {
                                 st = {};
                                 for (std::size_t i = 0; i < prompts.size(); ++i) {
                                     Generator rng(i);
                                     speculative_generate(target, draft, prompts[i], n, rng,
                                                          {.gamma = gamma, .temperature = temperature}, &st);
                                 }
                             },
                             5, cpu_time) /
                         tokens;
        out.rows.push_back({gamma, st, t, out.plain_s_per_token / t, tokens / static_cast<double>(st.target_passes)});
    }
    return out;
}

struct CallCosts {
    double target_step, target_pass, draft_step, ngram_lookup;  ///< seconds; the pass is over 5 tokens
};
inline CallCosts call_costs(GPT<float>& target, GPT<float>& draft, NGramDraft& ngram) {
    std::vector<i64> ten(10);
    std::iota(ten.begin(), ten.end(), 0);
    KVCache<float> tc = prefill(target, ten).cache, dc = prefill(draft, ten).cache;
    ngram.reset(ten);
    return {best_time([&] { decode_step(target, 1, tc), truncate(tc, 10); }, 300),
            best_time([&] { extend(target, {1, 2, 3, 4, 5}, tc), truncate(tc, 10); }, 300),
            best_time([&] { decode_step(draft, 1, dc), truncate(dc, 10); }, 300),
            best_time([&] { ngram.feed({1}), ngram.truncate(10); }, 300)};
}

}  // namespace serving
