/// Draw the pictures used in llama/README.md (saved to llama/images/).
///
/// Every number in every figure is computed here or by the programs of this folder:
///   - the trained mini-LLaMA (llama/model.bin, trained here first if it is missing, a few seconds),
///   - the mini-GPT of ../transformer/ trained with its default settings (loaded from
///     ../transformer/model.bin if it is there, else trained in memory),
///   - llama/llama_autograd.bin (validation curves and ablation) and llama/moe.bin (expert utilization):
///     if one is missing, the program that makes it runs first, which takes minutes,
///   - small timing runs of our own layers and of the sliding KV cache in generate.hpp.
///
///     ./run llama/make_figures
#include "common/plot.hpp"
#include "common/process.hpp"
#include "common/stats.hpp"
#include "llama/generate.hpp"

using namespace llama;
using namespace lab::plot;

namespace {

// The colours of ../transformer/'s figures, plus one for "what changed".
const std::string BLUE = "#1f77b4", ORANGE = "#ff7f0e", GREEN = "#2ca02c", PURPLE = "#9467bd", RED = "#d62728", GREY = "#7f7f7f";
const std::string F_EMB = "#dbe9f6", F_ATT = "#ffe8cc", F_MLP = "#e3f4e1", F_NORM = "#ece4f5", F_OUT = "#fbe3e3", F_RES = "#fdf1c7";
const std::string C_GPT = GREY, C_LLAMA = BLUE, C_NEW = RED;

void save(Figure& fig, const std::string& name) { fig.save("llama/images/" + name + ".svg"); }

// ---------------------------------------------------------------- data and measurements

/// The mini-GPT of ../transformer/ with its default settings, and its training curve.
transformer::Saved<float> trained_gpt(const Corpus& corpus) {
    const std::string path = repo_path("transformer/model.bin");
    transformer::Config want;
    want.vocab_size = corpus.vocab.size();
    TrainOptions o;
    if (file_exists(path)) {
        transformer::Saved<float> s = transformer::load_model<float>(path);
        if (s.model.config == want && s.history && static_cast<i64>(s.history->loss.size()) == o.steps) return s;
    }
    print("training the GPT of ../transformer/ with its default settings in memory...");
    o.verbose = false;
    auto [model, history] = transformer::train(corpus.data, want, o);
    return {std::move(model), corpus.vocab, std::move(history)};
}

/// The results that another program of this folder saved. If they are missing, it runs first.
Archive results(const std::string& program) {
    const std::string path = repo_path("llama/" + program + ".bin");
    if (!file_exists(path)) {
        print("no llama/{}.bin yet: running ./run llama/{} (this takes minutes)...", program, program);
#if defined(_WIN32)
        const std::vector<std::string> command = {"powershell", "-ExecutionPolicy", "Bypass", "-File", repo_path("run.ps1"), "llama/" + program};
#else
        const std::vector<std::string> command = {repo_path("run"), "llama/" + program};
#endif
        const RunResult r = run_program(command, repo_path());
        if (r.exit_code != 0) throw std::runtime_error(r.output);
    }
    return Archive::load(path);
}

/// Milliseconds of the fastest of `repeats` runs: other programs can only make a run slower.
template <class F> double fastest_ms(int repeats, const F& run) {
    double best = 1e300;
    for (int i = 0; i < repeats; ++i) {
        const double t0 = now();
        run();
        best = std::min(best, (now() - t0) * 1e3);
    }
    return best;
}
/// Milliseconds of one training step (forward, backward, clipping, AdamW) of either model.
template <class Model> double step_ms(Model model, const std::vector<i64>& data) {
    const auto params = model.params();
    AdamW<float> opt(params);
    Generator rng(0);
    return fastest_ms(60, [&] {
        const Batch b = transformer::get_batch(data, 16, model.config.block_size, rng);
        model.loss(b.x, b.y);
        model.backward();
        transformer::clip_grad_norm(params, 1.0);
        opt.step(1e-4);
    });
}

/// Mean of the last `window` values at every position.
Vec smooth(const Vec& x, std::size_t window) {
    Vec out;
    double s = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        s += x[i];
        if (i >= window) s -= x[i - window];
        out.push_back(s / static_cast<double>(std::min(i + 1, window)));
    }
    return out;
}
Vec counting(std::size_t n, double scale = 1) {  // 0, 1, 2, ... times scale
    Vec v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<double>(i) * scale;
    return v;
}
double silu(double x) { return x / (1 + std::exp(-x)); }
double gelu(double x) { return 0.5 * x * (1 + std::tanh(std::sqrt(2 / std::numbers::pi) * (x + 0.044715 * x * x * x))); }

// ---------------------------------------------------------------- 1. the two architectures

void fig_architecture(LLaMA<double>& llama, transformer::GPT<float>& gpt) {
    const Config& c = llama.config;
    const double left = 5, right = 15, w = 8.0;
    Figure fig(14, 12.6);
    Axes& ax = fig.axes();
    ax.set_xlim(0, 20).set_ylim(-1.0, 17.2).axis_off();

    const auto pair = [&](double y, double h, const std::string& a, const std::string& b, const std::string& face, const std::string& edge, bool changed) {
        ax.box(left, y, w, h, a, fc(face), ec(edge), lw(2), fontsize(13), rounding(0.15));
        ax.box(right, y, w, h, b, fc(face), ec(changed ? C_NEW : edge), lw(changed ? 3.2 : 2), fontsize(13), rounding(0.15));
    };
    const auto residual = [&](double y, const std::string& a, const std::string& b) {
        for (const auto& [x, t] : {std::pair(left, a), std::pair(right, b)}) ax.box(x, y, 4.6, 0.6, t, fc(F_RES), ec("#d4b106"), lw(1.5), fontsize(12.5), italic(), rounding(0.12));
    };
    for (const double x : {left, right}) {  // the frame of a block, and the arrows from part to part
        ax.rect(x - 4.7, 2.95, 9.4, 9.75, fc("#fafafa"), ec("#888888"), ls("--"), lw(1.5), rounding(0.3), zorder(0), no_clip());
        ax.text(x + 4.45, 12.2, f("× {} blocks", c.n_layer), ha("right"), va("center"), fontsize(12.5), bold(), color("#555555"));
        for (const auto& [from, to] : std::vector<std::pair<double, double>>{{0.65, 1.25}, {2.45, 3.6}, {4.3, 5.1}, {6.8, 7.3}, {7.9, 8.4}, {9.1, 9.65}, {11.0, 11.6}, {12.2, 13.15}, {13.85, 14.4}})
            ax.arrow({x, from}, {x, to}, color("black"), lw(1.8), shrink(0), ms(13));
    }
    pair(0.3, 0.7, "token ids (B, T)", "token ids (B, T)", "#f5f5f5", "#555555", false);
    pair(1.85, 1.2, f("wte[ids] + wpe[0..T−1]\ntoken table ({}×{}) + learned position table ({}×{})", c.vocab_size, c.d_model, gpt.config.block_size, c.d_model),
         f("tok_embeddings[ids]   ({}×{})\nno position table", c.vocab_size, c.d_model), F_EMB, BLUE, true);
    pair(3.95, 0.7, "LayerNorm:  γ ⊙ (x − μ) / σ + β", "RMSNorm:  γ ⊙ x / rms(x)", F_NORM, PURPLE, true);
    pair(5.95, 1.7, f("multi-head attention, {} heads\nq, k, v = x $W_{{qkv}}$ + $b_{{qkv}}$\nsoftmax(q kᵀ / √hs + mask) v → $W_o$ + $b_o$", gpt.config.n_head),
         f("grouped-query attention: {} query heads,\n{} key/value heads, no biases\nq and k ROTATED by RoPE (angle m·$θ_i$)", c.n_head, c.n_kv_head), F_ATT, ORANGE, true);
    residual(7.6, "x = x + Attn(LN(x))", "x = x + Attn(RMSNorm(x))");
    pair(8.75, 0.7, "LayerNorm:  γ, β", "RMSNorm:  γ", F_NORM, PURPLE, true);
    pair(10.32, 1.35, f("MLP:  GELU(x $W_1$ + $b_1$) $W_2$ + $b_2$\nhidden 4·d = {}, 2 matrices", 4 * c.d_model),
         f("SwiGLU:  (silu(x $w_1$) ⊙ x $w_3$) $w_2$\nhidden ≈ 8/3·d = {}, 3 matrices, no biases", c.ffn_hidden), F_MLP, GREEN, true);
    residual(11.9, "x = x + MLP(LN(x))", "x = x + SwiGLU(RMSNorm(x))");
    pair(13.5, 0.7, "final LayerNorm", "final RMSNorm", F_NORM, PURPLE, true);
    pair(14.75, 0.7, f("lm_head ({}×{}) → logits", c.d_model, c.vocab_size), f("output ({}×{}) → logits", c.d_model, c.vocab_size), F_OUT, "#555555", false);
    for (const auto& [x, name, color_, n] : {std::tuple(left, std::string("GPT-2  (../transformer/)"), C_GPT, gpt.n_params()), std::tuple(right, std::string("LLaMA  (this folder)"), C_LLAMA, llama.n_params())}) {
        ax.text(x, 16.35, name, ha("center"), va("center"), fontsize(17), bold(), color(color_));
        ax.text(x, 15.6, f("{:,} parameters", n), ha("center"), va("center"), fontsize(13));
    }
    ax.text(10, -0.75, "Red outline = changed. The skeleton (embeddings → pre-norm residual blocks → final norm → logits) is identical.", ha("center"), va("center"), fontsize(13), color(C_NEW));
    fig.suptitle("From GPT-2 to LLaMA: same skeleton, four component swaps (read from bottom to top)", bold(), fontsize(16));
    save(fig, "architecture_diff");
}

// ---------------------------------------------------------------- 2. RMSNorm

void fig_rmsnorm(LLaMA<double>& model, const std::vector<i64>& data) {
    Generator rng(0);
    Vec x, y, rx, ry;  // 300 inputs with C = 2 features, and what RMSNorm makes of them
    for (int i = 0; i < 300; ++i) {
        x.push_back(rng.standard_normal() + 1.5), y.push_back(rng.standard_normal() * 0.6 + 0.4);
        const double rms = std::sqrt((x.back() * x.back() + y.back() * y.back()) / 2);
        rx.push_back(x.back() / rms), ry.push_back(y.back() / rms);
    }

    // Measured: the inputs of every norm of the trained model, over the whole text.
    model.forward(transformer::all_windows(data, model.config.block_size).x);
    std::vector<std::string> names;
    std::vector<Vec> ratios, cosines;
    for (std::size_t l = 0; l < model.layers.size(); ++l)
        for (const auto& [name, layer] : {std::pair("attention_norm", &model.layers[l].attention_norm), std::pair("ffn_norm", &model.layers[l].ffn_norm)}) {
            const ArrD in = (layer->xhat / layer->rstd).reshape({-1, model.config.d_model});  // recover the input x
            names.push_back(f("layer {}\n{}", l, name)), ratios.emplace_back(), cosines.emplace_back();
            for (i64 t = 0; t < in.dim(0); ++t) {
                const ArrD v = in.row(t), centred = v - mean(v);
                ratios.back().push_back(std::abs(mean(v)) / std::sqrt(mean(v * v)));
                cosines.back().push_back(dot(v, centred) / (norm(v) * norm(centred)));
            }
        }

    // Time of our own layers, forward + backward.
    const i64 rows = 8192, C = 512;
    const ArrF in = randn<float>(rng, {rows, C}), dy = randn<float>(rng, {rows, C});
    transformer::LayerNorm<float> layer_norm(C);
    RMSNorm<float> rms_norm(C);
    const double t_layer = fastest_ms(20, [&] { layer_norm.forward(in), layer_norm.backward(dy); }), t_rms = fastest_ms(20, [&] { rms_norm.forward(in), rms_norm.backward(dy); });

    Figure fig(15.5, 6.2);
    const auto ax = fig.subplots(1, 3, {.width_ratios = {1.05, 1.25, 0.62}});
    ax[0]->axhline(0, color("#dddddd"), lw(0.8), zorder(0)).axvline(0, color("#dddddd"), lw(0.8), zorder(0));
    ax[0]->scatter(x, y, ms(3), color("#b5b5b5"), label("inputs x"));
    ax[0]->circle(0, 0, std::numbers::sqrt2, fc("none"), ec(BLUE), ls("--"), lw(1));
    ax[0]->scatter(rx, ry, ms(4), color(BLUE), label("RMSNorm(x): on the circle |y| = √C, direction kept"));
    ax[0]->scatter({1, -1}, {-1, 1}, marker("D"), ms(11), color(ORANGE), ec("white"), lw(1.2), zorder(5), label("LayerNorm(x): ALL inputs land on (1, −1) or (−1, 1)"));
    ax[0]->set_xlim(-2.6, 4.6).set_ylim(-2.3, 4.3).set_aspect_equal().legend(loc("upper center"), fontsize(10)).set_title("What each norm does (toy: C = 2 features)");

    double top = 0;
    for (std::size_t i = 0; i < ratios.size(); ++i) {  // box = middle half of the tokens, whiskers = 5% to 95%
        const double at = static_cast<double>(i);
        std::vector<double> q;
        for (const double p : {5, 25, 50, 75, 95}) q.push_back(percentile(ratios[i], p));
        ax[1]->vline(at, q[0], q[4], color("#444444"), lw(1.2)).hline(q[0], at - 0.12, at + 0.12, color("#444444"), lw(1.2)).hline(q[4], at - 0.12, at + 0.12, color("#444444"), lw(1.2));
        ax[1]->rect(at - 0.27, q[1], 0.54, q[3] - q[1], fc(F_NORM), ec(PURPLE), lw(1.5), zorder(3)).hline(q[2], at - 0.27, at + 0.27, color(RED), lw(2.2), zorder(4));
        top = std::max(top, q[4]);
    }
    for (std::size_t i = 0; i < ratios.size(); ++i)
        ax[1]->text(static_cast<double>(i), top * 1.17, f("median {:.2f}\ncosine {:.3f}", median(ratios[i]), median(cosines[i])), ha("center"), va("center"), fontsize(11));
    ax[1]->set_xlim(-0.6, 3.6).set_ylim(0, top * 1.28).set_xticks({0, 1, 2, 3}, names).set_ylabel("|mean(x)| / rms(x) of each token");
    ax[1]->set_title("Trained mini-LLaMA: the inputs of its RMSNorms\nhave a small mean (box 25–75%, whiskers 5–95%)");

    ax[2]->bar({"LayerNorm", "RMSNorm"}, Vec{t_layer, t_rms}, 0.7, colors({ORANGE, BLUE}));
    for (const auto& [at, t] : {std::pair(0.0, t_layer), std::pair(1.0, t_rms)}) ax[2]->text(at, t, f("{:.1f} ms", t), ha("center"), va("bottom"), fontsize(12), offset(0, 4));
    ax[2]->set_ylim(0, 1.15 * std::max(t_layer, t_rms)).set_ylabel("forward + backward, ms").set_title(f("Cost of our layers\n({:,} tokens × {})", rows, C));
    fig.suptitle("RMSNorm = LayerNorm without the mean: keep only the rescaling", bold());
    fig.text(0.5, -0.035, "cosine: between x and x − mean(x). Close to 1: re-centering would hardly change the direction of x.", ha("center"), fontsize(12));
    save(fig, "rmsnorm_vs_layernorm");

    std::string medians, cos;
    for (std::size_t i = 0; i < ratios.size(); ++i) medians += f(" {:.2f}", median(ratios[i])), cos += f(" {:.3f}", median(cosines[i]));
    print("  rmsnorm: median |mean|/rms{} | cos{} | LayerNorm {:.1f} ms RMSNorm {:.1f} ms", medians, cos, t_layer, t_rms);
}

// ---------------------------------------------------------------- 3. RoPE: the rotation

void fig_rope_rotation() {
    const i64 hs = 16, N = 32;
    Generator rng(3);
    const std::vector<double> theta = rope_freqs(hs);
    const ArrD q = randn(rng, {1, hs}), k = randn(rng, {1, hs});
    const auto at = [&](const ArrD& v, i64 m) { return rope_rotate(v, rope_angles<double>(m, 1, hs)); };

    Figure fig(15.5, 5.9);
    const auto ax = fig.subplots(1, 3, {.width_ratios = {1, 1, 1.12}});
    for (const auto& [panel, i] : {std::pair(0, 0), std::pair(1, 2)}) {
        const double r = std::hypot(q[2 * i], q[2 * i + 1]);
        ax[panel]->circle(0, 0, r, fc("none"), ec("#bbbbbb"), ls("--"), lw(1.2));
        for (i64 m = 0; m < 8; ++m) {
            const ArrD turned = at(q, m);
            const std::string shade = cmap_color("viridis", static_cast<double>(m) / 9);
            ax[panel]->arrow({0, 0}, {turned[2 * i], turned[2 * i + 1]}, color(shade), lw(2.4), shrink(0));
            if (i == 0 || m == 0 || m == 7)  // the slow arrows are too close together for 8 labels
                ax[panel]->text(turned[2 * i] * 1.16, turned[2 * i + 1] * 1.16, f("m = {}", m), ha("center"), va("center"), fontsize(11), color(shade), bold());
        }
        ax[panel]->set_xlim(-1.4 * r, 1.4 * r).set_ylim(-1.4 * r, 1.4 * r).set_aspect_equal();
        ax[panel]->set_xlabel(f("q[{}]", 2 * i)).set_ylabel(f("q[{}]", 2 * i + 1));
        ax[panel]->set_title(f("Pair {}: $θ_{}$ = {:.2f} rad = {:.1f}° per position\n(one turn every {:.0f} positions)", i, i, theta[i], theta[i] * 180 / std::numbers::pi, 2 * std::numbers::pi / theta[i]));
    }
    ArrD S({N, N});
    for (i64 m = 0; m < N; ++m)
        for (i64 n = 0; n < N; ++n) S(m, n) = dot(at(q, m), at(k, n));
    const double limit = max(abs(S));
    ax[2]->imshow(S, cmap("RdBu_r"), vmin(-limit), vmax(limit)).colorbar("score").set_xlabel("key position n").set_ylabel("query position m");
    ax[2]->set_title("Score ($R_m$ q) · ($R_n$ k) for the SAME q, k at every\n(m, n): constant along each diagonal m − n");
    fig.suptitle(f("RoPE: rotate each pair of dimensions by position × $θ_i$   (head size {}, $θ_i$ = 10000^(−2i/{}))", hs, hs), bold());
    save(fig, "rope_rotation");

    double change = 0;  // along the diagonal m - n = 3
    for (i64 n = 0; n + 4 < N; ++n) change = std::max(change, std::abs(S(n + 4, n + 1) - S(n + 3, n)));
    print("  rope_rotation: largest change along a diagonal {:.1e}", change);
}

// ---------------------------------------------------------------- 4. RoPE: frequencies

/// YaRN's "NTK-by-parts": how much longer the wavelength of every pair becomes. Pairs that turn more than
/// beta times within the training context keep θ; pairs that turn less than alpha times are interpolated
/// (θ/s); in between a linear ramp mixes the two.
Vec yarn_multiplier(const Vec& theta, double context, double s, double alpha_ = 1, double beta = 32) {
    Vec out;
    for (const double t : theta) {
        const double turns = context * t / (2 * std::numbers::pi), keep = std::clamp((turns - alpha_) / (beta - alpha_), 0.0, 1.0);
        out.push_back(t / ((1 - keep) * t / s + keep * t));
    }
    return out;
}

void fig_rope_frequencies() {
    const i64 hs = 128;
    const double small = 1e4, large = 5e5;
    const Vec pairs = counting(static_cast<std::size_t>(hs / 2));
    Figure fig(15.5, 5.6);
    const auto ax = fig.subplots(1, 3);
    for (const auto& [base, shade, name] : {std::tuple(small, BLUE, "base 10,000 (LLaMA 1/2)"), std::tuple(large, ORANGE, "base 500,000 (Llama 3)")}) {
        const std::vector<double> theta = rope_freqs(hs, base);
        Vec wavelength, distance, score;
        for (const double t : theta) wavelength.push_back(2 * std::numbers::pi / t);
        for (const double d : logspace(0, 5.3, 600)) {
            const double whole = std::round(d);
            if (!distance.empty() && whole == distance.back()) continue;
            double sum = 0;
            for (const double t : theta) sum += std::cos(whole * t);
            distance.push_back(whole), score.push_back(sum / static_cast<double>(theta.size()));
        }
        ax[0]->plot(pairs, wavelength, color(shade), lw(2.5), label(name));
        ax[1]->plot(distance, score, color(shade), lw(1.5), label(f("base {:,.0f}", base)));
    }
    ax[0]->axhline(4096, color(RED), ls("--"), lw(1.3)).axhline(8192, color(RED), ls(":"), lw(1.6));
    ax[0]->text(62, 4096, "4k context", ha("right"), va("top"), fontsize(11), color(RED), offset(0, -4)).text(1, 8192, "8k context", va("bottom"), fontsize(11), color(RED), offset(0, 3));
    ax[0]->set_yscale("log").set_xlabel("pair index i  (dimensions 2i, 2i+1)").set_ylabel("wavelength 2π/$θ_i$: positions per full turn").legend(loc("upper left"), fontsize(10.5));
    ax[0]->set_title(f("Speeds of the {} pairs (head size {})", hs / 2, hs));
    ax[1]->axhline(0, color("#999999"), lw(0.8)).set_xscale("log").set_xlabel("distance m − n (tokens)").set_ylabel("mean over the pairs of cos((m − n)·$θ_i$)").legend(loc("upper right"), fontsize(10.5));
    ax[1]->set_title("Long-range decay: score of q = k\nagainst the distance (1 at distance 0)");

    const double s = 4, context = 4096, d = static_cast<double>(hs);
    const std::vector<double> theta = rope_freqs(hs, small), ntk = rope_freqs(hs, small * std::pow(s, d / (d - 2)));
    Vec stretch;
    for (std::size_t i = 0; i < theta.size(); ++i) stretch.push_back(theta[i] / ntk[i]);
    ax[2]->axhline(1, color("#999999"), lw(0.8));
    ax[2]->plot(pairs, Vec(pairs.size(), s), color(ORANGE), lw(2.5), label("position interpolation: every $θ_i$ / 4"));
    ax[2]->plot(pairs, stretch, color(GREEN), lw(2.5), label("NTK-aware: base × s^(hs/(hs−2))"));
    ax[2]->plot(pairs, yarn_multiplier(theta, context, s), color(PURPLE), lw(2.5), label("YaRN (NTK-by-parts, α = 1, β = 32)"));
    ax[2]->set_ylim(0.9, 5.3).set_xlabel("pair index i  (fast → slow)").set_ylabel("wavelength, compared with training").legend(loc("upper left"), fontsize(10.5));
    ax[2]->set_title("Context extension 4k → 16k (s = 4):\nwhich pairs get stretched");
    fig.suptitle("RoPE frequencies: fast pairs separate neighbours, slow pairs span the context", bold());
    save(fig, "rope_frequencies");
}

// ---------------------------------------------------------------- 5. SwiGLU

void fig_swiglu(LLaMA<double>& model, const std::vector<i64>& data) {
    model.forward(transformer::all_windows(data, model.config.block_size).x);
    Figure fig(15.5, 5.7);
    const auto ax = fig.subplots(1, 3, {.width_ratios = {1, 1, 1.1}});

    const Vec x = linspace(-5, 4, 200).vec();
    Vec relu, g, s;
    for (const double v : x) relu.push_back(std::max(v, 0.0)), g.push_back(gelu(v)), s.push_back(silu(v));
    const double lowest = -1.2785;
    ax[0]->axhline(0, color("#dddddd"), lw(0.8)).plot(x, relu, color("#999999"), lw(2), label("ReLU"));
    ax[0]->plot(x, g, color(ORANGE), lw(2.5), label("GELU (GPT-2)")).plot(x, s, color(BLUE), lw(2.5), label("SiLU = x·σ(x) (LLaMA's gate)"));
    ax[0]->plot({lowest}, {silu(lowest)}, "o", color(BLUE), ms(7)).annotate(f("minimum {:.3f}\nat x = {:.2f}", silu(lowest), lowest), {lowest, silu(lowest)}, {-3.4, 1.15}, fontsize(11));
    ax[0]->set_xlabel("x").legend(loc("upper left"), fontsize(10.5)).set_title("The activations: smooth, slightly negative");

    const Vec axis = linspace(-4, 4, 61).vec();
    ArrD unit({61, 61});
    for (i64 r = 0; r < 61; ++r)
        for (i64 c = 0; c < 61; ++c) unit(r, c) = silu(axis[c]) * axis[r];
    ax[1]->contour(axis, axis, unit, levels({0.5, 2}), color("black"), lw(0.8)).contour(axis, axis, unit, levels({-2, -0.5}), color("black"), lw(0.8), ls("--"));
    ax[1]->contourf(axis, axis, unit, levels(linspace(-16, 16, 33).vec()), cmap("RdBu_r"), vmin(-16), vmax(16)).set_aspect_equal().colorbar("silu(a) · b");
    ax[1]->set_xlabel("gate  a = x·$w_1$").set_ylabel("value  b = x·$w_3$").set_title("One SwiGLU hidden unit: silu(a) · b\n(a ≪ 0 closes the gate, whatever b is)");

    double largest = 0;
    for (const Block<double>& blk : model.layers) largest = std::max(largest, max(blk.feed_forward.silu));
    std::vector<double> negative;
    for (std::size_t l = 0; l < model.layers.size(); ++l) {
        const ArrD& gate = model.layers[l].feed_forward.silu;
        const double n = static_cast<double>(gate.size()), neg = static_cast<double>(count_true(gate < 0.0)) / n, open = static_cast<double>(count_true(gate > 1.0)) / n, mid = median(gate);
        ax[2]->hist(gate, linspace(-0.3, largest + 0.05, 60).vec(), outline_only(), density(), lw(2), color(l ? ORANGE : BLUE), label(f("layer {}: median {:.2f}, {:.0%} below 0, {:.0%} above 1", l, mid, neg, open)));
        negative.push_back(neg);
        print("  swiglu layer {}: gate median {:.2f}, {:.0%} negative, {:.0%} > 1", l, mid, neg, open);
    }
    ax[2]->set_yscale("log").set_ylim(1e-5, 40).set_xlabel("gate value silu(x·$w_1$)").set_ylabel("density (log scale)").legend(loc("upper right"), fontsize(10.5));
    const auto [least, most] = std::minmax_element(negative.begin(), negative.end());
    ax[2]->set_title(f("Trained mini-LLaMA, whole text: most gates sit near 0\n({:.0f}–{:.0%} slightly negative), a few open wide", *least * 100, *most));
    fig.suptitle("SwiGLU: (silu(x $w_1$) ⊙ x $w_3$) $w_2$. A learned gate, set by the input, on every hidden unit", bold());
    fig.text(0.5, -0.04, f("Same budget: GPT's MLP has 2 matrices of d × 4d = 8d² numbers, SwiGLU has 3 of d × (8/3)d = 8d². So the hidden size shrinks to 8/3·d (ours: {} → {}).", model.config.d_model, model.config.ffn_hidden),
             ha("center"), fontsize(12));
    save(fig, "swiglu_vs_gelu");
}

// ---------------------------------------------------------------- 6. grouped-query attention

void fig_gqa() {
    Figure fig(15.5, 6.4);
    const auto ax = fig.subplots(1, 2, {.width_ratios = {1, 1.05}});
    Axes& heads = *ax[0];
    heads.set_xlim(-0.2, 12.6).set_ylim(-0.2, 10.4).axis_off();
    const std::vector<std::tuple<std::string, int>> kinds = {{"MHA (GPT-2, LLaMA-2-7B): 8 query heads, 8 K/V heads", 8}, {"GQA (LLaMA-2-70B, Llama 3, Mistral): 8 query heads, 2 K/V heads", 2}, {"MQA (PaLM, Falcon-7B): 8 query heads, 1 K/V head", 1}};
    for (std::size_t row = 0; row < kinds.size(); ++row) {
        const auto& [name, kv] = kinds[row];
        const double y = 8.8 - 3.5 * static_cast<double>(row), step = 1.25;
        const int g = 8 / kv;
        heads.text(0, y + 0.75, name, fontsize(12.5), bold());
        for (int h = 0; h < 8; ++h) {
            const double x = 0.6 + h * step, group = 0.6 + (h / g * g + (g - 1) / 2.0) * step;
            heads.plot({x, group}, {y - 0.3, y - 1.2}, color("#999999"), lw(1.2));
            heads.box(x, y, 1.0, 0.62, f("q{}", h), fc(F_EMB), ec(BLUE), fontsize(12));
        }
        for (int i = 0; i < kv; ++i) heads.box(0.6 + (i * g + (g - 1) / 2.0) * step, y - 1.5, g * step - 0.25, 0.62, g > 1 ? f("K, V head {}", i) : f("kv{}", i), fc(F_ATT), ec(ORANGE), fontsize(12));
        heads.text(10.35, y - 1.5, f("cache × {}/8", kv), va("center"), fontsize(12.5), color(RED), bold());
    }

    constexpr double GiB = 1024.0 * 1024 * 1024;
    std::vector<std::string> names;
    Vec at4, at32;
    for (const auto& [name, c, window] : REAL_MODELS) {
        const double bytes = static_cast<double>(kv_bytes_per_token(c));
        names.push_back(name[0] == '(' ? "70B as MHA\n(hypothetical)" : replace_all(name, " v0.1", ""));
        at4.push_back(bytes * 4096 / GiB), at32.push_back(bytes * (window ? std::min(32768.0, static_cast<double>(window)) : 32768.0) / GiB);
    }
    Axes& cache = *ax[1];
    const Vec x = counting(names.size());
    for (const auto& [shift, v, shade, text] : {std::tuple(-0.2, at4, BLUE, "4k tokens"), std::tuple(0.2, at32, ORANGE, "32k tokens")}) {
        Vec at;
        for (const double p : x) at.push_back(p + shift);
        cache.bar(at, v, 0.4, color(shade), label(text));
        for (std::size_t i = 0; i < v.size(); ++i) cache.text(at[i], v[i], v[i] < 1 && v[i] != 0.5 ? f("{:.2f}", v[i]) : f("{:g}", v[i]), ha("center"), va("bottom"), fontsize(11), offset(0, 3));
    }
    cache.set_yscale("log").set_ylim(0.1, 250).set_xticks(x, names).set_ylabel("KV cache per sequence, GiB (fp16, log scale)").legend(loc("upper left"), fontsize(11));
    cache.yformat([](double v) { return f("{:g}", v); });
    cache.text(3, 1.6, "rolling window of\n4,096 tokens:\nnever larger", ha("center"), va("center"), fontsize(10.5), color("#555555"));
    cache.set_title("2 · layers · K/V heads · head size · tokens · 2 bytes   (published configurations)", fontsize(12.5));
    fig.suptitle("Grouped-query attention: groups of query heads share one K/V head, so the KV cache shrinks", bold());
    save(fig, "gqa");
}

// ---------------------------------------------------------------- 7. ablation

void fig_ablation(const Archive& r) {
    std::vector<std::string> names;
    for (const Json& n : Json::parse(r.text("ablation.names")).items()) names.push_back(replace_all(n.str(), " (", "\n("));
    const ArrD val = r.get<double>("ablation.val"), params = r.get<double>("ablation.params");  // (row, seed)
    const i64 rows = val.dim(0), seeds = val.dim(1);
    Vec means;
    for (i64 i = 0; i < rows; ++i) means.push_back(average(val.row(i)));

    Figure fig(13.5, 6);
    Axes& ax = fig.axes();
    std::vector<std::string> shades(static_cast<std::size_t>(rows), "#8fbbdc");
    shades[0] = "#bdbdbd";
    ax.bar(names, means, 0.72, colors(shades));
    ax.axhline(means[0], color(GREY), ls("--"), lw(1.2), zorder(2));
    for (i64 i = 0; i < rows; ++i) {
        const double at = static_cast<double>(i);
        for (i64 s = 0; s < seeds; ++s) ax.plot({at + 0.17 * static_cast<double>(s - 1)}, {val(i, s)}, "o", color("#222222"), ms(6), zorder(4));
        ax.text(at, 0.843, f("{:.3f}", means[i]), ha("center"), va("center"), fontsize(14), bold());
        if (i) ax.text(at, 0.827, f("{:+.3f}", means[i] - means[i - 1]), ha("center"), va("center"), fontsize(12.5), bold(), color(means[i] < means[i - 1] ? "#1b7a1b" : "#b71c1c"));
        ax.text(at, 0.809, f("{:,} params", static_cast<i64>(params[i])), ha("center"), va("center"), fontsize(11), color("#333333"));
    }
    ax.set_ylim(0.8, max(val) + 0.015).tick_size(11.5).set_ylabel("validation loss per character (lower is better)");
    ax.set_title(f("Ablation, one change at a time ({} steps, same batches, dropout 0.1). Bar = mean, dots = the {} seeds", static_cast<i64>(r.number("ablation.steps")), seeds));
    fig.text(0.5, -0.085, "Green/red: change from the bar before. RoPE brings the largest gain. But the seeds differ by as much as most changes do,\nand three seeds are too few to call any single change significant.", ha("center"), fontsize(12));
    save(fig, "ablation");
}

// ---------------------------------------------------------------- 8. training curves

void fig_training(const History& gpt, const History& llama, double gpt_final, double llama_final, double gpt_ms, double llama_ms, const Archive& r) {
    Figure fig(15.5, 5.7);
    const auto ax = fig.subplots(1, 3);
    for (const auto& [h, ms_, shade, name] : {std::tuple(&gpt, gpt_ms, C_GPT, "mini-GPT (../transformer/)"), std::tuple(&llama, llama_ms, C_LLAMA, "mini-LLaMA (this folder)")}) {
        const Vec average50 = smooth(h->loss, 50);
        Vec steps, raw, smoothed;
        for (std::size_t i = 0; i < h->loss.size(); i += 4) steps.push_back(static_cast<double>(i)), raw.push_back(h->loss[i]), smoothed.push_back(average50[i]);
        for (const auto& [panel, scale] : {std::pair(0, 1.0), std::pair(1, ms_ / 1e3)}) {
            Vec x;
            for (const double s : steps) x.push_back(s * scale);
            ax[panel]->plot(x, raw, color(shade), lw(0.5), alpha(0.4)).plot(x, smoothed, color(shade), lw(2.5), label(name));
        }
    }
    for (const int panel : {0, 1}) ax[panel]->set_ylim(0, 3.9).set_ylabel("training loss per character").legend(loc("upper right"), fontsize(10.5));
    ax[0]->set_xlabel("training step (same batches for both)").set_title("Hand-written models: loss per step");
    ax[0]->text(0.96, 0.6, f("loss over the whole text after 2,000 steps:\nGPT {:.3f}    LLaMA {:.3f}", gpt_final, llama_final), axes_coords(), ha("right"), va("center"), fontsize(11), bbox("white", "#bbbbbb", 0.4));
    ax[1]->set_xlabel("seconds = steps × measured time per step").set_title("The same curves over time");
    ax[1]->text(0.96, 0.6, f("measured time per step:\nGPT {:.1f} ms    LLaMA {:.1f} ms", gpt_ms, llama_ms), axes_coords(), ha("right"), va("center"), fontsize(11), bbox("white", "#bbbbbb", 0.4));

    for (const auto& [name, shade] : {std::pair("GPT", C_GPT), std::pair("LLaMA", C_LLAMA)}) {
        const ArrD val = r.get<double>(f("{}.val", name)), train = r.get<double>(f("{}.train", name)), step = r.get<double>(f("{}.step", name)).row(0);
        ax[2]->fill_between(step, min(val, 0), max(val, 0), color(shade), alpha(0.2));
        ax[2]->plot(step, mean(val, 0), color(shade), lw(2.5), label(f("{} validation", name))).plot(step, mean(train, 0), color(shade), lw(1.5), ls("--"), label(f("{} training", name)));
    }
    ax[2]->set_ylim(0, 2.6).set_xlabel("training step").set_ylabel("loss per character").legend(loc("upper right"), ncol(2), fontsize(10.5));
    ax[2]->set_title("Autograd models, ~107k parameters each:\nheld-out last 10%, mean and range of 3 seeds");
    fig.suptitle("mini-GPT and mini-LLaMA on the same text and the same batches", bold());
    save(fig, "training_curves");
}

// ---------------------------------------------------------------- 9. mixture of experts

void fig_moe(const Archive& r) {
    const std::vector<std::pair<std::string, ArrD>> share = {{"no auxiliary loss", r.get<double>("share_noaux")}, {"with auxiliary loss (0.01)", r.get<double>("share_aux")}};
    const std::vector<std::string> shades = {RED, GREEN};
    const i64 E = share[0].second.dim(1);
    const double even = 100.0 / static_cast<double>(E);
    Figure fig(13.5, 9.6);
    const auto ax = fig.subplots(2, 2);
    for (i64 l = 0; l < 2; ++l) {
        std::vector<double> cv;
        for (std::size_t k = 0; k < 2; ++k) {
            const ArrD s = share[k].second.row(l) * 100.0;
            Vec at;
            for (i64 e = 0; e < E; ++e) at.push_back(static_cast<double>(e) + (k ? 0.2 : -0.2));
            ax[l]->bar(at, s, 0.4, color(shades[k]), label(share[k].first));
            cv.push_back(std_dev(s) / average(s));
        }
        ax[l]->axhline(even, color("black"), ls("--"), lw(1.2)).text(-0.55, even, "even load", va("bottom"), fontsize(10.5), offset(0, 2));
        ax[l]->set_xlim(-0.65, static_cast<double>(E) - 0.35).set_ylim(0, 40).set_xticks(counting(static_cast<std::size_t>(E))).set_xlabel("expert").set_ylabel("% of the top-2 assignments").legend(loc("upper left"), fontsize(11));
        ax[l]->set_title(f("Layer {}: who gets the tokens\n(CV {:.2f} without the auxiliary loss, {:.2f} with it)", l, cv[0], cv[1]));
    }
    for (const auto& [key, shade, name] : {std::tuple("maxload_noaux", RED, share[0].first), std::tuple("maxload_aux", GREEN, share[1].first)}) {
        const Vec v = smooth((r.get<double>(key) * 100.0).vec(), 25);
        ax[2]->plot(counting(v.size()), v, color(shade), lw(2.2), label(name));
    }
    ax[2]->axhline(even, color("black"), ls("--"), lw(1.2)).text(1000, even, "even load", ha("right"), va("bottom"), fontsize(10.5), offset(0, 2));
    ax[2]->set_ylim(11, 28).set_xlabel("training step").set_ylabel("share of the busiest expert, %").legend(loc("upper right"), fontsize(11)).set_title("Busiest expert of layer 0 during training\n(per batch, mean of the last 25)");
    const Vec params = r.get<double>("params").vec(), val = r.get<double>("val").vec();
    ax[3]->bar({f("dense LLaMA\nval loss {:.3f}", val[0]), f("MoE, all\nval loss {:.3f} without,\n{:.3f} with auxiliary loss", val[1], val[2]), "MoE, active\nper token"}, params, 0.65, colors({C_GPT, ORANGE, BLUE}));
    for (std::size_t i = 0; i < 3; ++i) ax[3]->text(static_cast<double>(i), params[i], f("{:,}", static_cast<i64>(params[i])), ha("center"), va("bottom"), fontsize(12), offset(0, 3));
    ax[3]->set_ylim(0, 1.12 * params[1]).yformat([](double v) { return v == 0 ? "0" : f("{:.0f}k", v / 1e3); }).set_title("Parameters");
    fig.suptitle(f("Mixture of experts: {} SwiGLU experts, top-2 routing.\nWithout the load-balancing loss the router has favourites", E), bold());
    save(fig, "moe_routing");
}

// ---------------------------------------------------------------- 10. the sliding cache

void fig_sliding(LLaMA<double>& model, const std::vector<i64>& data) {
    const std::vector<Strategy> strategies = context_strategies(model, data, model.config.block_size);

    // Time per token of a model with random weights and a longer window: the fastest of 8 runs at every position.
    const i64 last = 768, window = 256;
    Config c;
    c.vocab_size = model.config.vocab_size, c.d_model = 128, c.block_size = window;
    LLaMA<float> big(c);
    Generator rng(0);
    std::vector<i64> ids;
    for (i64 i = 0; i < last; ++i) ids.push_back(rng.integers(0, c.vocab_size));
    Vec position, cached(static_cast<std::size_t>(last - 1), 1e300), at, full;
    for (int run = 0; run < 8; ++run) {
        KVCache<float> cache = prefill(big, {ids[0]}).cache;
        for (i64 p = 1; p < last; ++p) cached[p - 1] = std::min(cached[p - 1], fastest_ms(1, [&] { decode_step(big, ids[p], cache); }));
    }
    for (i64 p = 1; p < last; ++p) position.push_back(static_cast<double>(p));
    for (i64 p = 8; p < last; p += 24) {
        const std::vector<i64> context(ids.begin() + std::max<i64>(0, p + 1 - window), ids.begin() + p + 1);
        at.push_back(static_cast<double>(p)), full.push_back(fastest_ms(20, [&] { big.forward(ArrI({1, static_cast<i64>(context.size())}, context)); }));
    }

    Figure fig(15.5, 6);
    const auto ax = fig.subplots(1, 3, {.width_ratios = {1, 1.05, 1.15}});
    const i64 T = 20, W = 8;
    ArrD mask({T, T});
    for (i64 q = 0; q < T; ++q)
        for (i64 k = 0; k <= q; ++k) mask(q, k) = q - k < W ? 2 : 1;
    add_cmap("mask", {"#ffffff", "#dcdcdc", BLUE}, true);
    ax[0]->imshow(mask, cmap("mask"), vmin(0), vmax(2)).set_xticks({0, 5, 10, 15}).set_yticks({0, 5, 10, 15});
    for (i64 k = T - W; k < T; ++k) ax[0]->text(static_cast<double>(k), static_cast<double>(T - 1), f("{}", k % W), ha("center"), va("center"), fontsize(11), color("white"), bold());
    ax[0]->text(12.6, 3, "blue: attended\ngrey: too old,\nalready overwritten", fontsize(11), va("center"), ha("center"));
    ax[0]->set_xlabel(f("key position p\n(white numbers: its slot p mod {} in the buffer)", W)).set_ylabel("query position").set_title(f("Sliding-window attention, window {}", W));

    std::vector<std::string> names;
    Vec loss, y;
    for (const Strategy& s : strategies) names.push_back(replace_all(s.name, " (", "\n(")), loss.push_back(s.loss), y.push_back(3.0 - static_cast<double>(y.size()));
    ax[1]->barh(y, loss, 0.68, colors({BLUE, GREY, ORANGE, RED})).set_yticks(y, names).set_xscale("log").set_xlim(0.005, 30);
    for (std::size_t i = 0; i < loss.size(); ++i) ax[1]->text(loss[i], y[i], f("{:.3f}", loss[i]), va("center"), fontsize(12), bold(), offset(5, 0));
    ax[1]->vline(std::log(44.0), -0.5, 3.9, color(RED), ls("--"), lw(1.2)).text(std::log(44.0), 3.75, "guessing: ln 44", ha("right"), va("center"), fontsize(10.5), color(RED), offset(-5, 0));
    ax[1]->set_xlabel("loss per character, targets at position ≥ 32 (log scale)").set_title("Trained mini-LLaMA (window 32) reading\nthe whole 3.9k-character text, 4 ways");

    ax[2]->plot(at, full, "o-", color(RED), lw(2), ms(4.5), label("no cache: run the last ≤ 256 tokens again")).plot(position, cached, color(BLUE), lw(2.5), label("sliding KV cache"));
    const double top = *std::max_element(full.begin(), full.end());
    ax[2]->axvline(static_cast<double>(window), color("#999999"), ls("--"), lw(1.2)).text(static_cast<double>(window), 0.45 * top, "window full:\nslide, never\nprefill again", fontsize(11), offset(6, 0));
    ax[2]->set_ylim(0, 1.32 * top).set_xlabel("position of the new token").set_ylabel("measured ms per token").legend(loc("upper left"), fontsize(10.5)).set_title("Random weights, window 256, d = 128:\nwith the cache the cost stays flat");
    fig.suptitle("RoPE lets the KV cache slide: keys keep their rotation, the newest token overwrites the oldest slot", bold());
    save(fig, "sliding_window_cache");

    std::string list;
    for (const Strategy& s : strategies) list += f("{}{}: {:.3f}", list.empty() ? "" : ", ", s.name, s.loss);
    print("  sliding: {}", list);
    print("  sliding: decode {:.3f} ms (positions 100-255) and {:.3f} ms (300+); no cache at position {:.0f}: {:.2f} ms", median(Vec(cached.begin() + 100, cached.begin() + 255)),
          median(Vec(cached.begin() + 300, cached.end())), at.back(), full.back());
}

}  // namespace

int main() {
    set_num_threads(std::min(4, num_threads()));
    const double t0 = now();
    const Corpus corpus = load_text();
    Saved<double> ours = trained_model<double>();
    transformer::Saved<float> gpt = trained_gpt(corpus);
    const double llama_final = evaluate(ours.model, corpus.data), gpt_final = transformer::evaluate(gpt.model, corpus.data);
    const double gpt_ms = step_ms(gpt.model, corpus.data), llama_ms = step_ms(trained_model<float>().model, corpus.data);
    print("  whole-text loss: GPT {:.3f}, LLaMA {:.3f}; one training step: GPT {:.2f} ms, LLaMA {:.2f} ms", gpt_final, llama_final, gpt_ms, llama_ms);
    const Archive runs = results("llama_autograd"), moe = results("moe");

    fig_architecture(ours.model, gpt.model);
    fig_rmsnorm(ours.model, corpus.data);
    fig_rope_rotation();
    fig_rope_frequencies();
    fig_swiglu(ours.model, corpus.data);
    fig_gqa();
    fig_ablation(runs);
    fig_training(*gpt.history, *ours.history, gpt_final, llama_final, gpt_ms, llama_ms, runs);
    fig_moe(moe);
    fig_sliding(ours.model, corpus.data);
    print("total time {:.1f} s", now() - t0);
}
