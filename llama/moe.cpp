/// A tiny mixture-of-experts (MoE) LLaMA: top-2 routing over 8 SwiGLU experts, the load-balancing
/// auxiliary loss, and expert capacity.
///
/// The idea (Shazeer et al., 2017; Switch Transformer, Fedus et al., 2021; Mixtral, Jiang et al., 2024):
/// replace the feed-forward of each block by E expert feed-forwards and a ROUTER (one matrix, d -> E).
/// Each token goes to its top-k experts only, and their outputs are mixed with the router's weights:
///
///     logits = x W_router                      (N, E)        N = B·T tokens
///     top-k:  (g_1..g_k, e_1..e_k) = softmax over the k largest logits   (Mixtral)
///     y = Σ_j g_j · Expert_{e_j}(x)
///
/// So the model has E× the feed-forward parameters, but each token only pays for k experts: total
/// parameters >> active parameters per token.
///
/// The catch: nothing stops the router from sending everything to a few experts (the others then get no
/// gradient and never improve: the rich get richer). The Switch load-balancing loss fixes it:
///
///     aux = E · Σ_e f_e · P_e      f_e = fraction of token->expert assignments to e (a count)
///                                  P_e = mean router probability of e (differentiable)
///
/// It is 1 when every expert gets the same load, and rises to E/k when the same k experts are always
/// chosen (a token picks k DIFFERENT experts, so one expert can get at most 1/k of the assignments).
///
/// This program:
///   1. checks the sparse dispatch against a brute-force dense computation,
///   2. counts total and active parameters,
///   3. trains (same batches, same steps) a dense LLaMA, an MoE without the auxiliary loss, and an MoE
///      with it, then measures how evenly the experts are used, how many tokens a capacity limit would
///      drop, the validation loss, and which characters each expert gets.
///
///     ./run llama/moe
///     ./run llama/moe --experts 16 --top-k 1 --aux 0.02
#include "common/args.hpp"
#include "common/stats.hpp"
#include "llama/llama_autograd.hpp"
#include "transformer/transformer_autograd.hpp"

namespace gpt = transformer_autograd;
using namespace llama_autograd;
using transformer::Batch;

namespace {

// ---------------------------------------------------------------- the layer

/// A table of n rows of zeros, to which row i of parts[p] is added at place rows[p][i]. It is the mirror
/// image of take(), and its backward IS take(): each part gets the gradients of the rows it wrote.
template <class R> Tensor<R> put_rows(const std::vector<Tensor<R>>& parts, const std::vector<std::vector<i64>>& rows, i64 n) {
    const i64 C = parts.at(0).dim(1);
    Array<R> y({n, C});
    for (std::size_t p = 0; p < parts.size(); ++p)
        for (std::size_t i = 0; i < rows[p].size(); ++i) {
            const R* from = parts[p].value().data() + static_cast<i64>(i) * C;
            R* to = y.data() + rows[p][i] * C;
            for (i64 c = 0; c < C; ++c) to[c] += from[c];
        }
    return Tensor<R>(std::move(y), "put_rows", parts, [parts, rows](const Array<R>& g) {
        for (std::size_t p = 0; p < parts.size(); ++p) parts[p].node()->add_grad(g.take(rows[p]));
    });
}

/// What the router decided for N tokens.
template <class R> struct Routing {
    Tensor<R> logits;                      ///< (N, E)
    Tensor<R> gates;                       ///< (N, E): softmax over the k chosen experts, 0 for all others
    std::vector<std::vector<i64>> tokens;  ///< per expert: the tokens that chose it, in order
    std::vector<i64> first;                ///< per token: the expert with the largest logit
};

/// Top-k mixture of SwiGLU experts.  x: (B, T, C) -> (B, T, C).
template <class R> class MoE : public Module<R> {
  public:
    MoE(i64 d, i64 hidden, i64 n_experts, i64 top_k) : router(d, n_experts, false), E(n_experts), k(top_k) {
        if (k < 1 || k > E) throw std::invalid_argument("top-k must be between 1 and the number of experts");
        this->add_child("router", &router);
        for (i64 e = 0; e < E; ++e) this->add_child(f("experts.{}", e), &experts.emplace_back(d, hidden));
    }

    /// x: (N, C), one row per token.
    Routing<R> route(const Tensor<R>& x) const {
        Routing<R> r{router(x), {}, std::vector<std::vector<i64>>(static_cast<std::size_t>(E)), {}};
        const i64 N = x.dim(0);
        Mask rejected({N, E}, 1);
        std::vector<i64> order(static_cast<std::size_t>(E));
        for (i64 n = 0; n < N; ++n) {
            const R* z = r.logits.value().data() + n * E;
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + k, order.end(), [z](i64 a, i64 b) { return z[a] > z[b]; });
            for (i64 j = 0; j < k; ++j) r.tokens[order[j]].push_back(n), rejected(n, order[j]) = 0;
            r.first.push_back(order[0]);
        }
        r.gates = softmax(masked_fill(r.logits, rejected, -std::numeric_limits<R>::infinity()));  // e^-∞ = 0
        return r;
    }

    struct Output {
        Tensor<R> y;
        Tensor<R> aux;       ///< the load-balancing loss
        Routing<R> routing;
        i64 dropped = 0;     ///< assignments beyond the capacity
    };
    /// capacity_factor > 0: each expert processes at most ceil(capacity_factor · N · k / E) tokens; the
    /// rest are DROPPED for that expert (they contribute 0, and only the residual connection carries them
    /// through). 0 = no limit.
    Output operator()(const Tensor<R>& x, double capacity_factor = 0) const {
        const i64 C = x.dim(-1), N = x.size() / C;
        const Tensor<R> tokens = x.reshape({N, C});
        Output out;
        out.routing = route(tokens);
        const i64 capacity = capacity_factor > 0 ? static_cast<i64>(std::ceil(capacity_factor * static_cast<double>(N * k) / static_cast<double>(E))) : N;
        std::vector<Tensor<R>> parts;
        std::vector<std::vector<i64>> rows;
        Array<R> load({E});  // f_e
        for (i64 e = 0; e < E; ++e) {
            std::vector<i64> mine = out.routing.tokens[e];
            const i64 n = static_cast<i64>(mine.size());
            load[e] = static_cast<R>(n) / static_cast<R>(N * k);
            if (n > capacity) out.dropped += n - capacity, mine.resize(static_cast<std::size_t>(capacity));  // keep the first ones
            if (mine.empty()) continue;
            const Tensor<R> gate = out.routing.gates.slice(e, e + 1, 1).take(mine);  // (n, 1)
            parts.push_back(gate * experts[e](tokens.take(mine)));                   // the expert sees its own tokens only
            rows.push_back(std::move(mine));
        }
        out.y = put_rows(parts, rows, N).reshape(x.shape());
        // f is a count and has no gradient; P has one, so the gradient lowers the probability of the
        // experts that get too much.
        out.aux = sum(mean(softmax(out.routing.logits), 0) * load) * static_cast<R>(E);
        return out;
    }

    Linear<R> router;
    std::deque<FeedForward<R>> experts;
    i64 E, k;
};

/// Brute force: run EVERY expert on EVERY token and weight the outputs by the (mostly zero) gates.
ArrD dense_reference(const MoE<double>& moe, const Tensor<double>& x) {
    const i64 C = x.dim(-1), N = x.size() / C;
    const Tensor<double> tokens = x.reshape({N, C});
    const ArrD logits = moe.router(tokens).value();
    ArrD gates = exp(logits);
    for (i64 n = 0; n < N; ++n) {
        std::vector<double> sorted = logits.row(n).vec();
        std::sort(sorted.rbegin(), sorted.rend());
        for (i64 e = 0; e < moe.E; ++e)
            if (logits(n, e) < sorted[moe.k - 1]) gates(n, e) = 0;
    }
    gates /= sum(gates, 1, true);
    ArrD y({N, C});
    for (i64 e = 0; e < moe.E; ++e) y += moe.experts[e](tokens).value() * gates.slice(e, e + 1, 1);
    return y.reshape(x.shape());
}

// ---------------------------------------------------------------- the models

struct Options {
    i64 experts = 8, top_k = 2, expert_hidden = 88, dense_hidden = 176, steps = 1000, batch_size = 32;
    double aux = 0.01, lr = 3e-3, dropout = 0.1;
};

/// The mini-LLaMA with a mixture of experts in the place of every feed-forward.
class MoELLaMA : public Module<float> {
  public:
    MoELLaMA(const Config& c, const Options& o) : base_(c, o.dropout) {
        add_child("tok_embeddings", &base_.tok_embeddings);
        for (std::size_t i = 0; i < base_.layers.size(); ++i) {
            Block<float>& blk = base_.layers[i];
            MoE<float>& m = moe.emplace_back(c.d_model, o.expert_hidden, o.experts, o.top_k);
            for (auto& [name, p] : m.named_parameters())  // the init of the dense model
                p.node()->value = init_normal<float>({p.dim(1), p.dim(0)}, name.ends_with("w2.W") ? 0.02 / std::sqrt(2.0 * static_cast<double>(c.n_layer)) : 0.02).t();
            const std::string at = f("layers.{}.", i);
            add_child(at + "attention_norm", &blk.attention_norm), add_child(at + "attention", &blk.attention);
            add_child(at + "ffn_norm", &blk.ffn_norm), add_child(at + "moe", &m);
        }
        add_child("norm", &*base_.norm), add_child("output", &*base_.output), add_child("drop", &base_.drop);
    }
    /// idx (B, T) -> logits (B, T, V). What each layer's router did goes to `log`, if given.
    Tensor<float> operator()(const ArrI& idx, std::vector<MoE<float>::Output>* log = nullptr) const {
        Tensor<float> x = base_.drop(base_.tok_embeddings(idx));
        for (std::size_t i = 0; i < moe.size(); ++i) {
            const Block<float>& blk = base_.layers[i];
            x = x + blk.attention(blk.attention_norm(x), base_.freqs_cis);
            const MoE<float>::Output m = moe[i](blk.ffn_norm(x));  // the only change
            x = x + m.y;
            if (log) log->push_back(m);
        }
        return (*base_.output)((*base_.norm)(x));
    }
    Tensor<float> loss(const ArrI& idx, const ArrI& targets) const { return cross_entropy((*this)(idx), targets); }

    std::deque<MoE<float>> moe;

  private:
    LLaMA<float> base_;  // its own feed-forwards are not used
};

// The same training loop runs both kinds of model.
Tensor<float> forward(const LLaMA<float>& m, const ArrI& idx, std::vector<MoE<float>::Output>*) { return m(idx); }
Tensor<float> forward(const MoELLaMA& m, const ArrI& idx, std::vector<MoE<float>::Output>* log) { return m(idx, log); }

std::vector<double> shares(const Routing<float>& r) {  // of all assignments, per expert
    std::vector<double> n;
    for (const auto& t : r.tokens) n.push_back(static_cast<double>(t.size()));
    const double all = total(n);
    for (double& x : n) x /= all;
    return n;
}

struct Trained {
    double val = 0;
    std::vector<double> busiest;  ///< per step: the share of the busiest expert of layer 0
};
template <class Model> Trained train(Model& model, const std::string& name, const std::vector<i64>& train_data, const std::vector<i64>& val_data, const Options& o, double aux_coefficient) {
    TorchRng batches(0);  // identical batches for every model
    manual_seed(1);       // and identical dropout masks
    AdamW<float> opt = gpt::make_optimizer(model, o.lr, 0.1);
    Trained out;
    const double t0 = now();
    for (i64 step = 0; step < o.steps; ++step) {
        opt.set_lr(o.lr * transformer::lr_at(step, 1.0, 100, o.steps));
        const Batch b = gpt::random_batch(train_data, o.batch_size, 32, batches);
        std::vector<MoE<float>::Output> layers;
        Tensor<float> loss = cross_entropy(forward(model, b.x, &layers), b.y);
        if (aux_coefficient > 0)
            for (const auto& l : layers) loss = loss + l.aux * static_cast<float>(aux_coefficient);
        if (!layers.empty()) {
            const std::vector<double> s = shares(layers[0].routing);
            out.busiest.push_back(*std::max_element(s.begin(), s.end()));
        }
        opt.zero_grad();
        loss.backward();
        clip_grad_norm(model.parameters(), 1.0);
        opt.step();
    }
    out.val = gpt::eval_loss(model, val_data, 32);
    print("   {:18s} val loss {:.3f}   {:5.1f} s", name, out.val, now() - t0);
    return out;
}

// ---------------------------------------------------------------- who gets which tokens

const std::vector<double> CAPACITY_FACTORS = {1.0, 1.25, 2.0};

struct Usage {
    std::vector<std::vector<double>> share;  ///< per layer and expert
    std::vector<double> aux;                 ///< per layer
    std::vector<double> dropped;             ///< per capacity factor: the fraction of assignments that would not fit, mean over the layers
    std::vector<std::string> favourites;     ///< per expert of layer 0: the most frequent characters among the tokens that chose it first
    std::vector<double> first_share;         ///< and the fraction of all tokens that did
};
/// Over all 32-character windows of the text.
Usage usage(MoELLaMA& model, const std::vector<i64>& data, const Vocab& vocab) {
    const NoGrad no_grad;
    model.eval();
    const ArrI x = transformer::all_windows(data, 32).x;
    std::vector<MoE<float>::Output> layers;
    model(x, &layers);
    model.train();

    Usage u;
    u.dropped.resize(CAPACITY_FACTORS.size());
    const double N = static_cast<double>(x.size()), E = static_cast<double>(model.moe[0].E), k = static_cast<double>(model.moe[0].k);
    for (const auto& l : layers) {
        u.share.push_back(shares(l.routing)), u.aux.push_back(l.aux.item());
        for (std::size_t c = 0; c < CAPACITY_FACTORS.size(); ++c)
            for (const auto& t : l.routing.tokens)
                u.dropped[c] += std::max(0.0, static_cast<double>(t.size()) - std::ceil(CAPACITY_FACTORS[c] * N * k / E)) / (N * k) / static_cast<double>(layers.size());
    }
    for (i64 e = 0; e < model.moe[0].E; ++e) {
        std::vector<i64> count(static_cast<std::size_t>(vocab.size()));  // of each character, as a negative number: argsort puts the most frequent first
        for (i64 i = 0; i < x.size(); ++i) count[x[i]] -= layers[0].routing.first[i] == e;
        const std::vector<i64> order = argsort(count);
        std::string chars;
        for (std::size_t i = 0; i < 6 && count[order[i]] < 0; ++i) chars += vocab[order[i]] == " " ? "␣" : vocab[order[i]] == "\n" ? "↵" : vocab[order[i]];
        u.favourites.push_back(chars), u.first_share.push_back(-total(count) / N);
    }
    return u;
}

ArrD table(const std::vector<std::vector<double>>& rows) {
    std::vector<ArrD> r;
    for (const auto& row : rows) r.push_back(ArrD::from(row));
    return stack(r);
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Train a mixture-of-experts LLaMA with and without the load-balancing loss.");
    Options o;
    o.experts = args.integer("--experts", o.experts), o.top_k = args.integer("--top-k", o.top_k);
    o.expert_hidden = args.integer("--expert-hidden", o.expert_hidden, "SwiGLU hidden size of each expert (88 = half of the dense 176)");
    o.dense_hidden = args.integer("--dense-hidden", o.dense_hidden);
    o.aux = args.real("--aux", o.aux, "coefficient of the auxiliary loss (Switch: 0.01)");
    o.steps = args.integer("--steps", o.steps), o.batch_size = args.integer("--batch-size", o.batch_size);
    o.lr = args.real("--lr", o.lr), o.dropout = args.real("--dropout", o.dropout);
    const std::string path = args.str("--save", repo_path("llama/moe.bin"));
    args.done();
    set_num_threads(std::min(4, num_threads()));

    print("1. Sparse dispatch == brute-force dense mixture (double, random weights)");
    MoE<double> moe(16, 24, 8, 2);
    manual_seed(0);
    const MoE<float> weights(16, 24, 8, 2);
    const Tensor<double> x(init_normal<double>({3, 10, 16}));
    const auto from = weights.named_parameters();
    const auto to = moe.named_parameters();
    for (std::size_t i = 0; i < to.size(); ++i) to[i].second.node()->value = from[i].second.value().as<double>();
    const double diff = max_abs_diff(moe(x).y.value(), dense_reference(moe, x));
    print("   max |difference| = {:.1e}  {}", diff, diff < 1e-12 ? "OK" : "FAIL");
    if (diff >= 1e-12) return 1;
    print("   with capacity factor 1.0 (capacity = ceil(1.0·30·2/8) = 8 per expert): {} of 60 assignments dropped\n", moe(x, 1.0).dropped);

    const transformer::Corpus corpus = transformer::load_text();
    const i64 n_val = static_cast<i64>(corpus.data.size()) / 10;
    const std::vector<i64> train_data(corpus.data.begin(), corpus.data.end() - n_val), val_data(corpus.data.end() - n_val, corpus.data.end());
    Config c;
    c.vocab_size = corpus.vocab.size(), c.ffn_hidden = o.dense_hidden;
    const auto moe_llama = [&] {
        manual_seed(0);
        return std::make_unique<MoELLaMA>(c, o);
    };
    manual_seed(0);
    LLaMA<float> dense(c, o.dropout);
    const auto plain = moe_llama(), balanced = moe_llama();

    const i64 expert = 3 * c.d_model * o.expert_hidden, all = plain->n_params(), active = all - c.n_layer * (o.experts - o.top_k) * expert;
    print("2. Parameters (d={}, {} layers, {} experts of SwiGLU hidden {}, top-{}):", c.d_model, c.n_layer, o.experts, o.expert_hidden, o.top_k);
    print("   one expert: 3 × {} × {} = {:,}   router: {} × {} = {} per layer", c.d_model, o.expert_hidden, expert, c.d_model, o.experts, c.d_model * o.experts);
    print("   dense LLaMA (hidden {}):  {:9,d} params, all active", o.dense_hidden, dense.n_params());
    print("   MoE LLaMA:                 {:9,d} params total, {:,} active per token ({:.0%})", all, active, static_cast<double>(active) / static_cast<double>(all));
    print("   Mixtral 8x7B: 46.7B total, 12.9B active (2 of 8 experts; attention is shared)\n");

    print("3. Training on the same batches, {} steps each (aux coefficient {} when on):", o.steps, o.aux);
    const std::string without = "MoE, no aux loss", with = "MoE + aux loss";
    const Trained a = train(dense, "dense", train_data, val_data, o, 0), b = train(*plain, without, train_data, val_data, o, 0),
                  d = train(*balanced, with, train_data, val_data, o, o.aux);

    print("\n   Expert utilization over the training text (share of the top-{} assignments, uniform = {:.1%}):", o.top_k, 1.0 / static_cast<double>(o.experts));
    const Usage u0 = usage(*plain, train_data, corpus.vocab), u1 = usage(*balanced, train_data, corpus.vocab);
    for (const auto& [name, u] : {std::pair(without, &u0), std::pair(with, &u1)})
        for (std::size_t l = 0; l < u->share.size(); ++l) {
            const std::vector<double>& s = u->share[l];
            std::string cells;
            for (const double v : s) cells += f(" {:5.1%}", v);
            print("   {:18s} layer {}:{}   max {:.1%}, CV {:.2f}, aux {:.2f}", name, l, cells, *std::max_element(s.begin(), s.end()), std_dev(s) / average(s), u->aux[l]);
        }
    print("   (CV = standard deviation / mean of the shares. aux = E·Σ f_e·P_e: 1 for a uniform load, up to E/k = {:g})\n",
          static_cast<double>(o.experts) / static_cast<double>(o.top_k));

    print("   Assignments a capacity limit would DROP (capacity = ceil(cf · N · k / E)):");
    for (const auto& [name, u] : {std::pair(without, &u0), std::pair(with, &u1)}) {
        std::vector<std::string> cells;
        for (std::size_t i = 0; i < CAPACITY_FACTORS.size(); ++i) cells.push_back(f("cf {}: {:5.1%}", CAPACITY_FACTORS[i], u->dropped[i]));
        print("   {:18s} {}", name, join(cells, "   "));
    }
    print("\n   What layer 0's experts receive as FIRST choice ({}): most frequent input chars", with);
    for (std::size_t e = 0; e < u1.favourites.size(); ++e) print("     expert {}: {:5.1%} of tokens   {}", e, u1.first_share[e], u1.favourites[e]);

    Archive save;
    save.put("share_noaux", table(u0.share)), save.put("share_aux", table(u1.share));
    save.put("maxload_noaux", b.busiest), save.put("maxload_aux", d.busiest);
    save.put("val", std::vector<double>{a.val, b.val, d.val});
    save.put("params", std::vector<double>{static_cast<double>(dense.n_params()), static_cast<double>(all), static_cast<double>(active)});
    save.save(path);
    print("\nSaved results to {} (used by make_figures.cpp)", shown_path(path));
}
