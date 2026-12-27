/// Seq2seq with attention on the autograd engine, trained on dates.
///
/// Part 1 proves that the engine's built-in attention computes exactly our hand-written equations:
///     lab::attention(q, k, v)  ==  softmax(Q Kᵀ / √d + mask) V   (attention.hpp)
///     MultiheadAttention (identity projections)  ==  the same thing, once per head
///     autograd gradients  ==  our hand-written backward (scaled dot-product AND additive)
///
/// Part 2 trains the character-level encoder-decoder of seq2seq_autograd.hpp on date normalization
/// ("wednesday 3 march 2021" -> "2021-03-03"), then saves it for translate.cpp.
///
///     ./run attention/seq2seq_autograd                       (dot attention, saves date_model.bin)
///     ./run attention/seq2seq_autograd --attention none      (the bottleneck baseline)
///     ./run attention/seq2seq_autograd --attention additive  (Bahdanau scores)
///     ./run attention/seq2seq_autograd --check-only          (just Part 1)
#include "attention/seq2seq_autograd.hpp"

#include "attention/attention.hpp"
#include "common/args.hpp"

using namespace attention_autograd;

namespace {

// ---------------------------------------------------------------- part 1

void require_equal(const ArrD& automatic, const ArrD& by_hand, const std::string& what) {
    if (max_abs_diff(automatic, by_hand) > 1e-10) throw std::logic_error("autograd and the hand-written code disagree: " + what);
}

void check_scaled_dot_product(Generator& rng) {
    const i64 B = 2, n = 3, m = 5, d = 4, d_v = 6;
    const ArrD Q = randn(rng, {B, n, d}), K = randn(rng, {B, m, d}), V = randn(rng, {B, m, d_v});
    const Mask mask({B, 1, m}, {1, 1, 1, 0, 0,    // example 0 has 2 padded keys
                                1, 1, 1, 1, 1});  // 1 = keep
    const attention::Attended by_hand = attention::scaled_dot_product_attention(Q, K, V, mask);

    const Tensor<double> q(Q, true), k(K, true), v(V, true);
    ArrD A;
    const Tensor<double> out = lab::attention(q, k, v, {.mask = &mask}, &A);
    require_equal(out.value(), by_hand.out, "attention()");
    require_equal(A, by_hand.A, "attention weights");
    print("the engine's attention() == our hand-written softmax(Q Kᵀ/√d + mask) V ✔");
    print("  Q {}, K {}, V {} -> out {}, weights {}; padded keys got weight {:.0f}", shape_str(Q.shape()), shape_str(K.shape()),
          shape_str(V.shape()), shape_str(by_hand.out.shape()), shape_str(by_hand.A.shape()), max(by_hand.A.row(0).slice(3, m, 1)));

    // Multi-head attention = projections + the same attention. With identity projections it must give
    // the same output and weights. Note the OPPOSITE mask convention: 1 means "ignore this key".
    const Mask ignore = equal(mask, 0).reshape({B, m});
    const ArrD V4 = randn(rng, {B, m, d});  // the values must have size d here
    for (const i64 heads : {1, 2}) {
        MultiheadAttention<double> layer(d, heads, false);
        for (Tensor<double>& W : layer.parameters()) W.node()->value = eye(d);
        const auto r = layer(Tensor<double>(Q), Tensor<double>(K), Tensor<double>(V4), ignore);
        std::vector<ArrD> parts;  // head i sees only its own part of every vector
        ArrD weights({B, n, m});
        for (i64 lo = 0; lo < d; lo += d / heads) {
            const auto part = [&](const ArrD& x) { return x.slice(lo, lo + d / heads, 2); };
            const attention::Attended head = attention::scaled_dot_product_attention(part(Q), part(K), part(V4), mask);
            parts.push_back(head.out);
            weights += head.A / static_cast<double>(heads);
        }
        require_equal(r.out.value(), concat(parts, 2), f("MultiheadAttention with {} head(s)", heads));
        require_equal(r.weights, weights, f("the weights with {} head(s)", heads));
    }
    print("MultiheadAttention (1 and 2 heads, identity projections) == the same equations ✔");

    const ArrD R = randn(rng, by_hand.out.shape());  // loss L = Σ out ⊙ R, so dOut = R
    sum(out * R).backward();
    const attention::QKVGrads g = attention::scaled_dot_product_attention_backward(R, by_hand);
    require_equal(q.grad(), g.dQ, "dQ"), require_equal(k.grad(), g.dK, "dK"), require_equal(v.grad(), g.dV, "dV");
    print("autograd dQ, dK, dV == our hand-written backward (with the padding mask) ✔");
}

/// Additive (Bahdanau) attention: written once more with the engine's operations, autograd vs our backward.
void check_additive(Generator& rng) {
    const i64 B = 2, n = 3, m = 5, d_q = 5, d_k = 4, d_v = 6, d_a = 7;
    const ArrD Q = randn(rng, {B, n, d_q}), K = randn(rng, {B, m, d_k}), V = randn(rng, {B, m, d_v});
    const ArrD W_q = randn(rng, {d_q, d_a}), W_k = randn(rng, {d_k, d_a}), v = randn(rng, {d_a});
    const attention::AdditiveWeights w{W_q, W_k, v};
    const Mask mask({B, 1, m}, {1, 1, 1, 0, 0, 1, 1, 1, 1, 1});
    const attention::AdditiveAttended by_hand = attention::additive_attention(Q, K, V, w, mask);

    const Tensor<double> q(Q, true), k(K, true), val(V, true), wq(W_q, true), wk(W_k, true), vt(v, true);
    const Tensor<double> H = tanh(matmul(q, wq).reshape({B, n, 1, d_a}) + matmul(k, wk).reshape({B, 1, m, d_a}));
    const Tensor<double> S = masked_fill(sum(H * vt, 3), equal(mask, 0), -std::numeric_limits<double>::infinity());
    const Tensor<double> out = matmul(softmax(S), val);
    require_equal(out.value(), by_hand.out, "additive attention");

    const ArrD R = randn(rng, by_hand.out.shape());
    sum(out * R).backward();
    const attention::AdditiveGrads g = attention::additive_attention_backward(R, by_hand, w);
    require_equal(q.grad(), g.dq, "dq"), require_equal(k.grad(), g.dK, "dK"), require_equal(val.grad(), g.dV, "dV");
    require_equal(wq.grad(), g.dw.W_q, "dW_q"), require_equal(wk.grad(), g.dw.W_k, "dW_k"), require_equal(vt.grad(), g.dw.v, "dv");
    print("additive attention: forward and all 6 autograd gradients == our hand-written code ✔\n");
}

}  // namespace

// ---------------------------------------------------------------- part 2

int main(int argc, char** argv) {
    Args args(argc, argv, "Check the engine's attention against the hand-written one, then train a date translator.");
    Config c;
    c.attention = args.choice("--attention", c.attention, {"additive", "dot", "none"});
    c.steps = args.integer("--steps", c.steps);
    c.batch = args.integer("--batch", c.batch);
    c.lr = args.real("--lr", c.lr);
    c.hidden = args.integer("--hidden", c.hidden, "encoder GRU size per direction (decoder is 2x this)");
    c.seed = static_cast<u64>(args.integer("--seed", static_cast<i64>(c.seed)));
    const std::string save = args.str("--save", date_model_path());
    const bool check_only = args.flag("--check-only", "only run the equivalence checks");
    args.done();

    Generator rng(0);
    check_scaled_dot_product(rng);
    check_additive(rng);
    if (check_only) return 0;

    const std::vector<Example> test = date_test_set();
    print("Dates: {} test examples (days never seen in training). attention = {}, {:,} parameters\n",
          test.size(), c.attention, make_model(c)->n_params());
    const double t0 = now();
    const ModelPtr model = train(c, {.test = test}).model;
    const Evaluation r = exact_match(*model, test, task(c.task));
    print("\nfinal test exact match: {:.1%}  (trained in {:.0f} s)\n", r.accuracy, now() - t0);

    std::vector<std::string> mistakes;
    for (std::size_t i = 0; i < test.size(); ++i) {
        const auto& [input, target] = test[i];
        const bool ok = r.outputs[i] == target;
        if (i < 8) print("  {:<28} -> {}  {}", input, r.outputs[i], ok ? "✔" : "✘ (want " + target + ")");
        if (!ok) mistakes.push_back(f("  {:<28} -> {}  (want {})", input, r.outputs[i], target));
    }
    if (!mistakes.empty()) {
        print("\n{} mistake(s), for example:", mistakes.size());
        for (std::size_t i = 0; i < std::min<std::size_t>(5, mistakes.size()); ++i) print("{}", mistakes[i]);
    }

    if (c.attention == "none" && save == date_model_path()) {
        print("\n(No-attention model not saved, so date_model.bin keeps the attention model that translate.cpp needs.)");
        return 0;
    }
    save_model(save, *model, c);
    print("\nSaved model to {}. Try: ./run attention/translate", shown_path(save));
}
