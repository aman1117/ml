/// Check: the one-operation GRU of gru.hpp gives the same states and the same gradients as the
/// engine's GRU, which builds a graph step by step and gets its gradients from autograd.
///
/// Rows of different lengths, both reading directions, with and without a start state. The loss is
/// L = Σ all ⊙ R + Σ last ⊙ R' with random R and R', in double.
///
///     ./run attention/gru_check
#include "attention/gru.hpp"

#include "common/check.hpp"

using namespace lab;
using attention_autograd::PackedGRU;

int main() {
    Checks checks("GRU");
    Generator rng(0);
    const i64 B = 37, S = 9, E = 5, H = 6;  // 37 rows: two full shards and a small one
    PackedGRU<double> packed(E, H);
    GRU<double> stepwise(E, H);
    stepwise.copy_from(packed);
    for (const bool backwards : {false, true})
        for (const bool start : {false, true})
            for (const bool short_rows : {false, true}) {
                std::vector<i64> len(static_cast<std::size_t>(B), S);
                if (short_rows) len = rng.integers(1, S + 1, static_cast<std::size_t>(B));
                const ArrD x = randn(rng, {B, S, E}), h0 = randn(rng, {B, H}), R = randn(rng, {B, S, H}), R2 = randn(rng, {B, H});

                // Values, then dL/d(x, h0, every weight), of one of the two layers.
                const auto run = [&](auto& layer, const auto& call) {
                    layer.zero_grad();
                    const Tensor<double> xt(x, true), ht(h0, true);
                    const auto [all, last] = call(layer, xt, start ? ht : Tensor<double>());
                    (sum(all * R) + sum(last * R2)).backward();
                    std::vector<ArrD> v = {all.value(), last.value(), xt.grad()};
                    if (start) v.push_back(ht.grad());
                    for (const auto& p : layer.parameters()) v.push_back(p.grad());
                    return v;
                };
                using Pair = std::pair<Tensor<double>, Tensor<double>>;
                const auto a = run(packed, [&](auto& l, const auto& xt, const auto& ht) {
                    const auto r = l(xt, ht, len, backwards);
                    return Pair(r.all, r.last);
                });
                const auto b = run(stepwise, [&](auto& l, const auto& xt, const auto& ht) {
                    const auto r = l(xt, ht, {}, &len, backwards);
                    return Pair(r.all, r.h);
                });
                double worst = 0;
                for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, max_abs_diff(a[i], b[i]));
                const std::string name = f("{}, {}, {}", backwards ? "right to left" : "left to right", start ? "given start state" : "start state 0",
                                           short_rows ? "different lengths" : "equal lengths");
                checks.report(name, worst < 1e-12, f("states and {} gradients, max |diff| = {:.1e}", a.size() - 2, worst));
            }
    return checks.finish();
}
