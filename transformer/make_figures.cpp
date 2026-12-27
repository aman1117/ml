/// Draw the pictures used in transformer/README.md (saved to transformer/images/).
///
/// Every number in every figure is computed here:
///   - the trained mini-GPT: loaded from transformer/model.bin if it was trained with the default
///     settings, otherwise trained now with the same settings and seed (~10 s);
///   - the char-RNN of ../rnn/, trained on the same text (~10 s);
///   - the results of why_transformers.hpp (loaded from why_transformers.bin, or computed now, ~45 s);
///   - small timing runs of a training step and of the KV cache in generate.hpp.
///
///     ./run transformer/make_figures
#include "common/plot.hpp"
#include "rnn/rnn.hpp"
#include "transformer/generate.hpp"
#include "transformer/why_transformers.hpp"

using namespace transformer;
using namespace lab::plot;
namespace why = transformer_autograd::why;

namespace {

// One colour per component in every diagram: its line and its fill.
const std::string C_EMB = "#1f77b4", C_ATT = "#ff7f0e", C_MLP = "#2ca02c", C_LN = "#9467bd", C_OUT = "#d62728",
                  C_STREAM = "#d4b106";
const std::string F_EMB = "#dbe9f6", F_ATT = "#ffe8cc", F_MLP = "#e3f4e1", F_LN = "#ece4f5", F_OUT = "#fbe3e3",
                  F_STREAM = "#fdf1c7";
const std::string PLAIN = "#f5f5f5", NOTE = "#fffbe6", GREY = "#7f7f7f", GOLD = "#8a6d00";
const std::string PROMPT = "The keeper";

void save(Figure& fig, const std::string& name) { fig.save("transformer/images/" + name + ".svg"); }
/// The explanation under the panels.
void caption(Figure& fig, const std::string& s) { fig.text(0.5, -0.015, s, ha("center"), va("top"), fontsize(11.5)); }
void canvas(Axes& ax, double width, double height) { ax.set_xlim(0, width).set_ylim(0, height).axis_off(); }
void plus(Axes& ax, double x, double y, double r = 0.17) {
    ax.circle(x, y, r, fc("white"), ec("black"), lw(1.6), zorder(2.2));
    ax.text(x, y, "+", ha("center"), va("center"), fontsize(16));
}
/// Make spaces and line breaks visible.
std::string visible(const std::string& c) { return c == " " ? "␣" : c == "\n" ? "↵" : c; }
std::vector<std::string> letters(const std::string& text) {
    std::vector<std::string> out;
    for (const std::string& c : utf8_chars(text)) out.push_back(visible(c));
    return out;
}
Vec positions(std::size_t n) { return to_vec(arange(static_cast<i64>(n))); }

// ---------------------------------------------------------------- the models behind the figures

/// The mini-GPT with the default settings, in double precision.
Saved<double> get_model(const Corpus& corpus) {
    const std::string path = repo_path("transformer/model.bin");
    const Config defaults{.vocab_size = corpus.vocab.size()};
    if (file_exists(path)) {
        Saved<double> s = load_model<double>(path);
        if (s.model.config == defaults && s.history &&
            static_cast<i64>(s.history->loss.size()) == TrainOptions{}.steps) {
            print("loaded {} (default settings)", shown_path(path));
            return s;
        }
    }
    print("training the mini-GPT with the default settings (~10 s) ...");
    auto [model, history] = train(corpus.data, defaults, {.verbose = false});
    return {to_double(model), corpus.vocab, history};
}
/// While alive, everything runs on one core: that gives steady timings.
struct OneCore {
    int before = num_threads();
    OneCore() { set_num_threads(1); }
    ~OneCore() { set_num_threads(before); }
};
/// The logits (T, V) for one sequence. Afterwards the layers still hold their q, k, v and weights.
ArrD read(GPT<double>& model, const std::vector<i64>& ids) {
    return model.forward(ArrI({1, static_cast<i64>(ids.size())}, ids)).row(0);
}

/// A (T, T) matrix without the part that the causal mask hides (NaN cells are drawn grey).
ArrD unmasked(ArrD m) {
    for (i64 i = 0; i < m.dim(0); ++i)
        for (i64 j = i + 1; j < m.dim(1); ++j) m(i, j) = NAN;
    return m;
}

Dict<std::string, i64> parameters_by_part(GPT<double>& model) {
    Dict<std::string, i64> n = {{"token embedding", 0}, {"position embedding", 0}, {"attention", 0}, {"MLP", 0},
                                {"LayerNorms", 0},      {"output head", 0}};
    for (const Param<double>& p : model.params()) {
        const auto has = [&](const char* part) { return contains(p.name, part); };
        n[has("wte")    ? "token embedding"
          : has("wpe")  ? "position embedding"
          : has("attn") ? "attention"
          : has("mlp")  ? "MLP"
          : has("ln_")  ? "LayerNorms"
                        : "output head"] += p.value->size();
    }
    return n;
}

// ---------------------------------------------------------------- 1. the whole model

void fig_architecture(GPT<double>& model, const Vocab& vocab) {
    const auto [V, L, nh, C, T, tied] = model.config;
    const i64 B = TrainOptions{}.batch_size, hs = C / nh;
    const std::vector<i64> ids = vocab.encode(PROMPT);
    const ArrD p = softmax(read(model, ids).row(-1));
    const Dict<std::string, i64> part = parameters_by_part(model);

    Figure fig(13, 11.4);
    Axes& ax = fig.axes();
    canvas(ax, 13, 11.4);
    const double sx = 1.75, bx = 5.25;  // where the residual stream and the branches are
    const auto up = [&](double x, double from, double to) { ax.arrow({x, from}, {x, to}, color("black"), shrink(0)); };
    const auto box = [&](double x, double y, double w, double h, const std::string& text, const std::string& face,
                         const std::string& edge) {
        ax.box(x, y, w, h, text, fc(face), ec(edge), lw(2), fontsize(11), rounding(0.09));
    };

    std::string first;
    for (std::size_t i = 0; i < 6; ++i) first += std::to_string(ids[i]) + " ";
    box(3.8, 0.3, 7.4, 0.5, f("input text \"{}\"  →  token ids  {}…     shape (B, T)", PROMPT, first), PLAIN, "black");
    box(sx, 1.4, 3.3, 0.75, f("token embedding  $wte$\n({}, {}) = {:,} parameters", V, C, part.at("token embedding")),
        F_EMB, C_EMB);
    box(bx + 0.45, 1.4, 3.6, 0.75,
        f("position embedding  $wpe$\n({}, {}) = {:,} parameters", T, C, part.at("position embedding")), F_EMB, C_EMB);
    up(sx, 0.55, 1.02), up(bx + 0.45, 0.55, 1.02), up(sx, 1.78, 2.15);
    plus(ax, sx, 2.33);
    ax.arrow({bx + 0.45, 1.78}, {sx + 0.18, 2.36}, color("black"), shrink(0));
    ax.text(sx + 0.3, 2.5, "x = wte[ids] + wpe[0..T−1]", fontsize(11));

    // One block, and the residual stream that runs through it.
    ax.rect(0.25, 2.85, 7.75, 5.75, fc("#fafafa"), ec("grey"), ls("--"), lw(1.4), rounding(0.15), zorder(0.1));
    ax.text(7.85, 8.45, f("× {} blocks\n(n_layer = {})", L, L), ha("right"), va("top"), fontsize(12.5), bold(),
            color("#555555"));
    ax.rect(sx - 0.08, 2.5, 0.16, 6.55, fc(F_STREAM), ec(C_STREAM), lw(1.2), zorder(0.5));
    ax.text(1.0, 5.7, f("residual stream  x   (B, T, C) = (B, T, {})", C), rotation(90), ha("center"), va("center"),
            fontsize(12), color(GOLD), bold());
    const auto branch = [&](double y, const std::string& norm_name, double h, const std::string& text,
                            const std::string& face, const std::string& edge, const std::string& rule) {
        ax.arrow({sx + 0.08, y}, {bx - 1.05, y}, color("black"), lw(1.4), shrink(0));
        box(bx, y, 2.1, 0.42, norm_name, F_LN, C_LN);
        up(bx, y + 0.21, y + 0.5);
        box(bx, y + 0.5 + h / 2, 5.0, h, text, face, edge);
        const double top = y + 0.5 + h, join = top + 0.32;
        ax.plot({bx, bx}, {top, join}, color("black"), lw(1.6));
        ax.arrow({bx, join}, {sx + 0.18, join}, color("black"), shrink(0));
        ax.text(3.6, join + 0.08, rule, ha("center"), fontsize(11));
        plus(ax, sx, join);
    };
    branch(3.25, "LayerNorm 1", 1.25,
           f("masked multi-head self-attention\n{} heads × {} dims     $q,\\, k,\\, v = x\\,W_q,\\, x\\,W_k,\\, "
             "x\\,W_v$\nsoftmax($q\\,k^T\\,/\\,\\sqrt{{{}}}$ + mask) $v$  →  concat  →  $W_o$\n{:,} parameters",
             nh, hs, hs, part.at("attention") / L),
           F_ATT, C_ATT, "x = x + Attn(LN(x))");
    branch(6.1, "LayerNorm 2", 0.8,
           f("MLP:  Linear {} → {}  →  GELU  →  Linear {} → {}\n(each token on its own)   {:,} parameters", C, 4 * C,
             4 * C, C, part.at("MLP") / L),
           F_MLP, C_MLP, "x = x + MLP(LN(x))");

    up(sx, 9.0, 9.1);
    box(sx, 9.32, 2.1, 0.42, "final LayerNorm", F_LN, C_LN);
    up(sx, 9.53, 9.78);
    box(sx + 1.1, 10.11, 4.6, 0.65,
        f("output head (unembedding)\nlogits = $x\\,W_{{head}}$   ({}, {}) = {:,} parameters", C, V,
          part.at("output head")),
        F_OUT, C_OUT);
    up(sx + 1.1, 10.44, 10.7);
    box(sx + 1.1, 10.93, 5.4, 0.45, f("softmax → next-character probabilities   (B, T, V) = (B, T, {})", V), PLAIN,
        "black");
    std::string guess;
    for (const i64 i : {argsort(p)[V - 1], argsort(p)[V - 2], argsort(p)[V - 3]})
        guess += f("\n'{}'  {:.0%}", visible(vocab[i]), p[i]);
    ax.text(6.95, 10.55, "after \"" + PROMPT + "\":" + guess, ha("center"), va("center"), fontsize(11.5),
            bbox(NOTE, C_STREAM, 0.5));

    // Two tables on the right.
    const double left = 8.6, right = 12.95;
    const std::vector<std::array<std::string, 3>> shapes = {
        {"tensor", "shape", f("B={}, T={}", B, T)},
        {"ids", "(B, T)", f("({}, {})", B, T)},
        {"x (residual stream)", "(B, T, C)", f("({}, {}, {})", B, T, C)},
        {"q, k, v per head", "(B, nh, T, hs)", f("({}, {}, {}, {})", B, nh, T, hs)},
        {"scores, weights A", "(B, nh, T, T)", f("({}, {}, {}, {})", B, nh, T, T)},
        {"MLP hidden", "(B, T, 4C)", f("({}, {}, {})", B, T, 4 * C)},
        {"logits", "(B, T, V)", f("({}, {}, {})", B, T, V)}};
    ax.text((left + right) / 2, 10.9, "Shapes (training batch)", ha("center"), va("center"), fontsize(13), bold());
    for (std::size_t r = 0; r < shapes.size(); ++r) {
        const double y = 10.45 - 0.36 * static_cast<double>(r);
        const Opt head = [r](Style& s) { s.bold = r == 0; };
        ax.text(left, y, shapes[r][0], va("center"), fontsize(10.5), head);
        ax.text(left + 1.75, y, shapes[r][1], va("center"), fontsize(10), mono(), head);
        ax.text(right, y, shapes[r][2], ha("right"), va("center"), fontsize(10), mono(), head);
    }
    ax.text((left + right) / 2, 7.1, "Parameters", ha("center"), va("center"), fontsize(13), bold());
    const i64 total = model.n_params();
    double y = 6.65;
    for (const auto& [name, n] : part) {
        ax.text(left, y, name, va("center"), fontsize(10.5));
        ax.text(right, y, f("{:,}  {:>5s}", n, f("({:.0%})", static_cast<double>(n) / static_cast<double>(total))),
                ha("right"), va("center"), fontsize(10.5), mono());
        y -= 0.36;
    }
    ax.plot({left, right}, {y + 0.17, y + 0.17}, color("black"), lw(1));
    ax.text(left, y - 0.05, "total", va("center"), fontsize(10.5), bold());
    ax.text(right, y - 0.05, f("{:,}       ", total), ha("right"), va("center"), fontsize(10.5), mono(), bold());
    ax.text(left, y - 0.45,
            f("formula: L·(12d² + 13d) + (V + T)·d + 2d + V·d\n= {:,} ✔   (12·L·d² alone = {:,})",
              param_count_formula(model.config), 12 * L * C * C),
            va("top"), fontsize(10.5), color("#444444"), linespacing(1.5));
    fig.suptitle("A decoder-only Transformer (mini-GPT): the real model in this folder");
    save(fig, "architecture");
}

// ---------------------------------------------------------------- 2. attention with real numbers

void fig_self_attention(GPT<double>& model, const Vocab& vocab) {
    const std::vector<std::string> text = letters(PROMPT);
    const auto T = static_cast<i64>(text.size()), last = T - 1;
    read(model, vocab.encode(PROMPT));
    const CausalSelfAttention<double>& a = model.blocks[0].attn;
    // The head that attention_step_visual shows too: the one that looks most at the previous token.
    ArrD previous({a.n_head});
    for (i64 h = 0; h < a.n_head; ++h)
        for (i64 t = 1; t < T; ++t) previous[h] += a.att(0, h, t, t - 1) / static_cast<double>(T - 1);
    const i64 head = argmax(previous);
    const ArrD S = matmul(a.q.row(0).row(head), a.k.row(0).row(head).t()) * a.scale, A = a.att.row(0).row(head);
    const double top = max(abs(S));

    Figure fig(14.5, 5.6);
    const auto axes = fig.subplots(1, 3);
    axes[0]
        ->imshow(S, cmap("RdBu_r"), vmin(-top), vmax(top), cell_text(1), fontsize(9))
        .set_title("1) scores = $q\\,k^T\\,/\\,\\sqrt{hs}$\n(every query with every key)");
    axes[1]
        ->imshow(unmasked(S), cmap("RdBu_r"), vmin(-top), vmax(top), cell_text(1), fontsize(9))
        .set_title("2) + causal mask\n(−∞ above the diagonal)");
    axes[2]
        ->imshow(unmasked(A), cmap("Oranges"), vmin(0), vmax(1))
        .set_title("3) softmax along each row\n= attention weights");
    for (i64 i = 0; i < T; ++i)
        for (i64 j = 0; j < T; ++j) {
            const auto cell = [&](Axes& ax, const std::string& s, const std::string& c) {
                ax.text(static_cast<double>(j), static_cast<double>(i), s, ha("center"), va("center"), fontsize(9),
                        color(c));
            };
            if (j > i) cell(*axes[1], "−∞", "#888888");
            else cell(*axes[2], A(i, j) < 0.005 ? "0" : f("{:.0%}", A(i, j)), A(i, j) > 0.5 ? "white" : "#111111");
        }
    std::vector<std::string> rows;
    for (i64 t = 0; t < T; ++t) rows.push_back(f("{} (t={})", text[t], t));
    for (Axes* ax : axes) {
        ax->set_xticks(positions(text.size()), text, mono(), fontsize(12))
            .set_yticks(positions(text.size()), rows, mono(), fontsize(10));
        ax->xticks_on_top().set_xlabel("key (the token being looked at)");
    }
    axes[0]->set_ylabel("query (the token that is looking)");
    double uniform = 0;
    for (i64 t = 1; t < T; ++t) uniform += 1.0 / static_cast<double>((t + 1) * (T - 1));
    const i64 j = argmax(A.row(last));
    caption(fig, f("Layer 0, head {} of the trained model reading \"{}\". Row = query, column = key. Each row of panel "
                   "3 sums to 100%.\nLast row: '{}' takes {:.0%} of its output from '{}' (t={}). On average this head "
                   "puts {:.0%} on the previous token (uniform would be {:.0%}).",
                   head, PROMPT, text[last], A(last, j), text[j], j, previous[head], uniform));
    fig.suptitle("Causal self-attention with real numbers: scores → mask → softmax");
    save(fig, "self_attention");
    print("    layer 0 head {}: {:.0%} on the previous token (uniform {:.0%}), last row {:.0%} on '{}'", head,
          previous[head], uniform, A(last, j), text[j]);
}

// ---------------------------------------------------------------- 3. all heads

/// Averages over the whole text, for every query that has at least 8 characters before it.
struct HeadStats {
    ArrD previous;  // (layers, heads): the weight on the previous character
    ArrD distance;  // (layers, heads): how far back the head looks, Σ weight · distance
};
HeadStats head_stats(GPT<double>& model, const std::vector<i64>& data) {
    const i64 T = model.config.block_size, L = model.config.n_layer, nh = model.config.n_head;
    const Batch b = all_windows(data, T);
    model.forward(b.x);
    HeadStats s{ArrD({L, nh}), ArrD({L, nh})};
    const double each = 1 / static_cast<double>(b.x.dim(0) * (T - 8));
    for (i64 l = 0; l < L; ++l)
        for (i64 w = 0; w < b.x.dim(0); ++w)
            for (i64 h = 0; h < nh; ++h)
                for (i64 t = 8; t < T; ++t) {
                    const ArrD& A = model.blocks[l].attn.att;
                    s.previous(l, h) += A(w, h, t, t - 1) * each;
                    for (i64 j = 0; j < t; ++j) s.distance(l, h) += A(w, h, t, j) * static_cast<double>(t - j) * each;
                }
    return s;
}

void fig_attention_heads(GPT<double>& model, const Corpus& corpus) {
    const std::string sentence = "The light turned and turned.";
    const HeadStats s = head_stats(model, corpus.data);
    const i64 L = model.config.n_layer, nh = model.config.n_head, nearest = argmax(s.previous),
              furthest = argmax(s.distance);
    read(model, corpus.vocab.encode(sentence));

    const std::vector<std::string> text = letters(sentence);
    Figure fig(14.5, 8.6);
    const auto axes = fig.subplots(static_cast<int>(L), static_cast<int>(nh));
    for (i64 l = 0; l < L; ++l)
        for (i64 h = 0; h < nh; ++h) {
            const i64 k = l * nh + h;
            Axes& ax = *axes[k];
            const std::string mark = k == nearest    ? "  ← most 'previous-token'"
                                     : k == furthest ? "  ← looks furthest back"
                                                     : "";
            ax.imshow(unmasked(model.blocks[l].attn.att.row(0).row(h)), cmap("Oranges"), vmin(0), vmax(1));
            ax.set_xticks(positions(text.size()), text, mono(), fontsize(7.5))
                .set_yticks(positions(text.size()), text, mono(), fontsize(7.5));
            ax.set_title(f("layer {}, head {}{}\nprevious {:.0%} · looks back {:.1f} characters", l, h, mark,
                           s.previous(l, h), s.distance(l, h)),
                         fontsize(11), color(mark.empty() ? "black" : "#b30000"));
            if (mark.empty()) ax.spines("top right bottom left", false);
            else ax.spine_color("#b30000");
        }
    const ArrD d0 = s.distance.row(0), d1 = s.distance.row(1);
    caption(fig, f("Numbers above each panel: averages over the WHOLE training text: the share of attention on the "
                   "previous character, and the average distance looked back (Σ weight × distance).\n"
                   "Layer 0 heads attend to the last few characters (a soft local window, {:.1f}–{:.1f} characters "
                   "back; the most previous-token head reaches {:.0%}). Layer 1 heads look further back\n"
                   "({:.1f}–{:.1f} characters), picking positions by what they contain rather than by a fixed offset. "
                   "On 4 KB of text no crisp previous-token or induction head forms.",
                   min(d0), max(d0), s.previous[nearest], min(d1), max(d1)));
    fig.suptitle("Every head of the trained mini-GPT reading \"" + sentence +
                     "\"  (row = query, column = key; darker = more attention)",
                 fontsize(14));
    save(fig, "attention_heads");
    std::string prev, back;
    for (i64 k = 0; k < L * nh; ++k) prev += f(" {:.0%}", s.previous[k]), back += f(" {:.1f}", s.distance[k]);
    print("    on the previous token:{} | look-back:{}", prev, back);
}

// ---------------------------------------------------------------- 4. positions

/// cos(angle) between every two rows: 1 = same direction, 0 = right angle, -1 = opposite.
ArrD cosine_similarity(const ArrD& rows) {
    const ArrD unit = rows / norm(rows, 1, true);
    return matmul(unit, unit.t());
}
/// PE[t, 2n] = sin(t / 10000^(2n/C)),  PE[t, 2n + 1] = cos(the same angle)
ArrD sinusoidal(i64 T, i64 C) {
    ArrD pe({T, C});
    for (i64 t = 0; t < T; ++t)
        for (i64 n = 0; n < C / 2; ++n) {
            const double angle =
                static_cast<double>(t) / std::pow(10000.0, static_cast<double>(2 * n) / static_cast<double>(C));
            pe(t, 2 * n) = std::sin(angle), pe(t, 2 * n + 1) = std::cos(angle);
        }
    return pe;
}

void fig_positions(const GPT<double>& model) {
    const ArrD& W = model.wpe.weight;
    const i64 T = W.dim(0), C = W.dim(1);
    const ArrD learned = cosine_similarity(W), pe = sinusoidal(T, C);
    std::vector<double> near, far;
    for (i64 i = 0; i < T; ++i)
        for (i64 j = 0; j < T; ++j) {
            if (j == i + 1) near.push_back(learned(i, j));
            if (std::abs(i - j) > 8) far.push_back(learned(i, j));
        }
    Figure fig(14.5, 4.95);
    const auto ax = fig.subplots(1, 3);
    ax[0]
        ->imshow(learned, cmap("RdBu_r"), vmin(-1), vmax(1))
        .set_title("LEARNED $wpe$ of our trained model:\ncosine similarity of position vectors", fontsize(12));
    ax[1]
        ->imshow(pe.t(), cmap("RdBu_r"), vmin(-1), vmax(1), auto_aspect())
        .set_title(
            "SINUSOIDAL encoding (Vaswani et al. 2017)\n$PE[t, 2n] = \\sin(t / 10000^{2n/C})$,  $PE[t, 2n+1] = "
            "\\cos(…)$",
            fontsize(12));
    ax[2]
        ->imshow(cosine_similarity(pe), cmap("RdBu_r"), vmin(-1), vmax(1))
        .set_title("SINUSOIDAL: cosine similarity\n(depends only on the distance |i − j|)", fontsize(12));
    ax[1]->set_xlabel("position t").set_ylabel(f("dimension (C = {})", C));
    for (Axes* a : {ax[0], ax[2]}) a->set_xlabel("position j").set_ylabel("position i");
    for (Axes* a : ax) a->colorbar();
    caption(fig,
            f("Left: learned from scratch, neighbouring positions ended up similar (cosine {:+.2f} on average for |i − "
              "j| = 1) and far-apart positions tend to point in opposite directions ({:+.2f} for |i − j| > 8).\n"
              "Middle: fixed, no parameters: each pair of dimensions is a sine/cosine of a different wavelength (fast "
              "at the top, slow at the bottom), like the hands of a clock.\n"
              "Right: so similarity is a function of distance alone. RoPE (used in LLaMA) rotates q and k by such "
              "angles instead of adding a vector to x.",
              average(near), average(far)));
    fig.suptitle("Position embeddings: how the model knows WHERE a token is");
    save(fig, "positional_embeddings");
    print("    learned cosine: {:+.2f} for |i-j| = 1, {:+.2f} for |i-j| > 8", average(near), average(far));
}

// ---------------------------------------------------------------- 5. the causal mask

void fig_causal_mask(GPT<double>& model, const Vocab& vocab) {
    const std::vector<i64> ids = vocab.encode(PROMPT);
    const std::vector<std::string> text = letters(PROMPT);
    const auto T = static_cast<i64>(ids.size());
    const ArrD full = read(model, ids);  // (T, V): one parallel pass

    Figure fig(13.5, 5.9);
    const auto axes = fig.subplots(1, 2, {.width_ratios = {1, 1.75}});
    Axes& ax = *axes[0];
    add_cmap("mask", {"#e6e6e6", "#a1d99b"}, true);
    ax.imshow(tril(ones({T, T})), cmap("mask"), vmin(0), vmax(1));
    for (i64 i = 0; i < T; ++i)
        for (i64 j = 0; j < T; ++j)
            ax.text(static_cast<double>(j), static_cast<double>(i), j <= i ? "✓" : "·", ha("center"), va("center"),
                    fontsize(12), color(j <= i ? "#145214" : "#999999"));
    ax.set_xticks(positions(text.size()), text, mono(), fontsize(12))
        .set_yticks(positions(text.size()), text, mono(), fontsize(12));
    ax.xticks_on_top()
        .set_xlabel("may attend to (key)")
        .set_ylabel("query token (row t)")
        .set_title("the causal mask: row t sees only 0..t", fontsize(12.5));

    Axes& table = *axes[1];
    canvas(table, 10, 12.4);
    table.text(0, 11.9, "row t of ONE forward pass on the whole text", va("center"), fontsize(12), bold());
    table.text(6.05, 11.9, "= a separate run on the prefix 0..t", va("center"), fontsize(12), bold());
    double worst = 0;
    std::string prefix;
    for (i64 t = 0; t < T; ++t) {
        prefix += vocab[ids[t]];
        const double diff =
            max_abs_diff(read(model, {ids.begin(), ids.begin() + t + 1}).row(t), full.row(t));  // a separate run
        worst = std::max(worst, diff);
        const ArrD p = softmax(full.row(t));
        const i64 guess = argmax(p);
        const double y = 11.0 - 0.8 * static_cast<double>(t);
        table.text(0, y, f("t={}", t), va("center"), fontsize(11), mono(), color("#666666"));
        table.text(0.8, y, "\"" + prefix + "\"", va("center"), fontsize(11.5), mono());
        table.text(3.6, y, f("→ '{}' {:4.0%}", visible(vocab[guess]), p[guess]), va("center"), fontsize(11.5), mono(),
                   color(t + 1 < T && guess == ids[t + 1] ? "#145214" : "#333333"));
        table.text(6.05, y, f("max |logit difference| = {:.0e}", diff), va("center"), fontsize(11), mono(),
                   color("#555555"));
    }
    table.text(0.15, 1.35,
               "Training: ONE pass over T tokens gives T next-token predictions (and T losses) at once,\neach one "
               "exactly what autoregressive generation would compute after that prefix.\n"
               "Without the mask, row t could peek at token t+1, the very thing it must predict.",
               va("center"), fontsize(11.5), bbox(NOTE, C_STREAM, 0.5));
    fig.suptitle(
        "Why the causal mask makes parallel training = autoregressive generation (real model, \"" + PROMPT + "\")",
        fontsize(14));
    save(fig, "causal_mask");
    print("    max |full pass - separate prefix run| = {:.1e}", worst);
}

// ---------------------------------------------------------------- 6. why divide by √d_k

void fig_sqrt_dk() {
    const i64 n_keys = 32, trials = 2000;
    struct Curve {
        Vec spread, top, slope;  // std of the scores, largest weight, size of the softmax gradient
        void measure(const std::vector<ArrD>& scores) {
            double sum = 0, squares = 0, largest = 0, flow = 0;
            for (const ArrD& s : scores) {
                const ArrD p = softmax(s);
                for (const double x : s) sum += x, squares += x * x;
                largest += max(p), flow += norm(p * (1.0 - p));  // the diagonal of the Jacobian diag(p) - p pᵀ
            }
            const double n = static_cast<double>(scores.size()), m = sum / (n * static_cast<double>(scores[0].size()));
            spread.push_back(std::sqrt(squares / (n * static_cast<double>(scores[0].size())) - m * m)),
                top.push_back(largest / n), slope.push_back(flow / n);
        }
    } raw, scaled;
    Generator rng(0);
    Vec dims, root;
    for (i64 d = 2; d <= 1024; d *= 2) {
        const ArrD queries = randn(rng, {trials, d});
        std::vector<ArrD> a, b;
        for (i64 k = 0; k < trials; ++k) {
            a.push_back(matmul(randn(rng, {n_keys, d}), queries.row(k)));  // q · k for 32 random keys
            b.push_back(a.back() / std::sqrt(static_cast<double>(d)));
        }
        raw.measure(a), scaled.measure(b);
        dims.push_back(static_cast<double>(d)), root.push_back(std::sqrt(static_cast<double>(d)));
    }
    Figure fig(14, 4.7);
    const auto ax = fig.subplots(1, 3);
    const auto both = [&](Axes& x, const Vec& r, const Vec& s) {
        x.plot(dims, r, "o-", color(C_OUT), lw(2.5), label("no scaling: $q \\cdot k$"))
            .plot(dims, s, "o-", color(C_EMB), lw(2.5), label("$q \\cdot k$ / √$d_k$"));
        x.set_xscale("log", 2).set_xticks({2, 8, 32, 128, 512}).set_xlabel("head dimension $d_k$").grid();
    };
    both(*ax[0], raw.spread, scaled.spread);
    ax[0]
        ->plot(dims, root, ":", color("black"), lw(1.5), label("√$d_k$"))
        .set_yscale("log")
        .set_ylabel("std of the attention score")
        .set_title("1) the spread of $q \\cdot k$ grows like √$d_k$", fontsize(12.5))
        .legend(loc("upper left"));
    both(*ax[1], raw.top, scaled.top);
    ax[1]
        ->axhline(1.0 / n_keys, color("grey"), ls(":"))
        .text(2, 1.0 / n_keys + 0.02, "uniform = 1/32", color("grey"), fontsize(10));
    ax[1]
        ->set_ylim(0, 1.05)
        .set_ylabel("largest softmax weight (over 32 keys)")
        .set_title("2) unscaled softmax turns one-hot", fontsize(12.5))
        .legend(loc("center right"));
    both(*ax[2], raw.slope, scaled.slope);
    ax[2]
        ->set_yscale("log")
        .set_yticks({0.05, 0.1, 0.2, 0.3})
        .set_ylabel("size of the softmax gradient")
        .set_title("3) … so its gradient vanishes", fontsize(12.5))
        .legend(loc("lower left"));
    const std::size_t at = 5;  // d_k = 64
    caption(fig, f("At $d_k$ = 64 the raw scores have std {:.1f} (scaled: {:.2f}); the top key gets {:.0%} of the "
                   "weight (scaled: {:.0%}), and the softmax gradient is {:.1f}× smaller than with scaling.\n"
                   "Dividing by √$d_k$ keeps the scores' variance at 1 for every head size, so attention starts soft "
                   "and trainable.",
                   raw.spread[at], scaled.spread[at], raw.top[at], scaled.top[at], scaled.slope[at] / raw.slope[at]));
    fig.suptitle("Why divide by √$d_k$?  Independent random entries in q and k, with mean 0 and variance 1");
    save(fig, "why_sqrt_dk");
    print("    d_k = 64: raw std {:.1f}, largest weight {:.0%} raw, {:.0%} scaled", raw.spread[at], raw.top[at],
          scaled.top[at]);
}

// ---------------------------------------------------------------- 7. the training curve, next to the RNN

/// Averages of the last `window` values, at every step.
Vec smooth(const Vec& v, std::size_t window) {
    Vec out;
    double sum = 0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        sum += v[i] - (i >= window ? v[i - window] : 0);
        out.push_back(sum / static_cast<double>(std::min(i + 1, window)));
    }
    return out;
}
/// Seconds per step from the moments when the steps ended: the fastest stretch of `n` steps, because
/// that is the one which other programs on this computer disturbed least.
double seconds_per_step(const Vec& moments, std::size_t n) {
    double best = 1e300;
    for (std::size_t i = n; i < moments.size(); ++i) best = std::min(best, moments[i] - moments[i - n]);
    return best / static_cast<double>(n);
}

void fig_training(const Config& c, const History& gpt, const Corpus& corpus) {
    const double per_step = static_cast<double>(TrainOptions{}.batch_size * c.block_size), chunk = 25;  // characters
    // The RNN with its own settings, but until it has seen as many characters as the GPT. Both on one core.
    const OneCore one_core;
    rnn::TrainOptions o{.verbose = false};
    const i64 usual = o.iters;
    o.iters = static_cast<i64>(per_step * static_cast<double>(gpt.loss.size()) / chunk);
    print("training the char-RNN of ../rnn on {:,} chunks (~10 s) ...", o.iters);
    Vec loss, moments;
    o.watch = [&](i64, const rnn::RNN&, double l) { loss.push_back(l / chunk), moments.push_back(now()); };
    rnn::train(corpus.text, o);
    const double rnn_time = seconds_per_step(moments, 20),
                 gpt_time = seconds_per_step(train(corpus.data, c, {.steps = 200, .verbose = false}).second.time, 2);

    const double window = 10000;  // average both over the same number of characters
    const Vec g = smooth(gpt.loss, static_cast<std::size_t>(window / per_step)),
              r = smooth(loss, static_cast<std::size_t>(window / chunk));
    const auto axis = [](std::size_t n, double step) {
        Vec x;
        for (std::size_t i = 1; i <= n; ++i) x.push_back(static_cast<double>(i) * step);
        return x;
    };
    const auto band = [](Axes& a, const Vec& v, double step, std::size_t width,
                         const std::string& face) {  // from the smallest to the largest single step
        Vec x, lo, hi;
        for (auto from = v.begin(); v.end() - from >= static_cast<i64>(width); from += static_cast<i64>(width)) {
            const auto [l, h] = std::minmax_element(from, from + static_cast<i64>(width));
            x.push_back((static_cast<double>(from - v.begin()) + static_cast<double>(width) / 2) * step),
                lo.push_back(*l), hi.push_back(*h);
        }
        a.fill_between(x, lo, hi, color(face), alpha(0.35));
    };
    Figure fig(14, 5.4);
    const auto ax = fig.subplots(1, 2);
    const auto draw = [&](Axes& a, double rnn_step, double gpt_step) {
        band(a, loss, rnn_step, 100, "#f2c9a0"), band(a, gpt.loss, gpt_step, 10, "#b9cfe5");
        a.plot(axis(r.size(), rnn_step), r, color(C_ATT), lw(2.5),
               label(f("char-RNN ({:g} characters per step, one after another)", chunk)));
        a.plot(axis(g.size(), gpt_step), g, color(C_EMB), lw(2.5),
               label(f("mini-GPT ({}×{} = {:g} characters per step, all at once)", TrainOptions{}.batch_size,
                       c.block_size, per_step)));
        const double uniform = std::log(static_cast<double>(c.vocab_size));
        a.axhline(uniform, color(C_OUT), ls("--"), lw(1.4))
            .set_ylim(0, 4.3)
            .set_ylabel("training loss per character (nats)")
            .grid();
        a.text(0.98, uniform + 0.06, f("uniform guessing: ln({}) = {:.2f}", c.vocab_size, uniform), xaxes_ydata(),
               ha("right"), color(C_OUT), fontsize(10.5));
    };
    draw(*ax[0], chunk, per_step), draw(*ax[1], rnn_time, gpt_time);
    ax[0]
        ->set_xscale("log")
        .set_xlim(1000, 1.2e6)
        .set_xlabel("characters processed (predictions trained on)")
        .set_title("per character seen: similar early on")
        .legend(loc("lower left"));
    ax[1]
        ->set_xlabel("seconds (C++, one core of this computer)")
        .set_title("per second: the small RNN leads first, the GPT ends lower");
    // Multiply-adds per character: forward + 2 × backward, for every weight that takes part in a
    // matrix product, plus the T × T scores of the GPT. The RNN has 100 hidden units.
    const double V = static_cast<double>(c.vocab_size), d = static_cast<double>(c.d_model),
                 L = static_cast<double>(c.n_layer), H = static_cast<double>(o.hidden);
    const double work = (12 * L * d * d + V * d + 2 * L * static_cast<double>(c.block_size) * d) / (H * H + V * H),
                 time = (gpt_time / per_step) / (rnn_time / chunk);
    caption(fig, f("Thick lines: averages over the last 10,000 characters. Shaded: the range of the single steps. A "
                   "character costs the GPT {:.1f}× more arithmetic than the RNN, but only {:.1f}× more time:\n"
                   "a few big matrix products use a processor far better than many small ones. Both memorize this tiny "
                   "4 KB story; on held-out text the gap is small (README section 9).",
                   work, time));
    fig.suptitle("Same text, same units: the mini-GPT and the char-RNN (training loss per character)");
    save(fig, "training_curve");
    const auto last200 = [&](i64 until) { return average(Vec(loss.begin() + until - 199, loss.begin() + until + 1)); };
    print(
        "    RNN: {:.3f} per character after {:,} chunks (perplexity {:.2f}), {:.3f} after {:,}; GPT (smoothed) {:.3f}",
        last200(usual), usual, std::exp(last200(usual)), last200(o.iters), o.iters, g.back());
    print("    on one core: RNN {:.1f} s, GPT {:.1f} s; arithmetic per character {:.1f}x, time {:.1f}x",
          rnn_time * static_cast<double>(o.iters), gpt_time * static_cast<double>(g.size()), work, time);
}

// ---------------------------------------------------------------- 8. where the parameters are

void fig_params(GPT<double>& model) {
    const Config gpt2{
        .vocab_size = 50257, .n_layer = 12, .n_head = 12, .d_model = 768, .block_size = 1024, .tie_weights = true};
    const i64 L = gpt2.n_layer, d = gpt2.d_model, total2 = param_count_formula(gpt2);
    const Dict<std::string, i64> ours = parameters_by_part(model);
    const Dict<std::string, i64> theirs = {
        {"token embedding", gpt2.vocab_size * d}, {"position embedding", gpt2.block_size * d},
        {"attention", L * (4 * d * d + 4 * d)},   {"MLP", L * (8 * d * d + 5 * d)},
        {"LayerNorms", L * 4 * d + 2 * d},        {"output head", 0}};
    if (total(theirs.values()) != static_cast<double>(total2))
        throw std::logic_error("the parts of GPT-2 don't add up");

    const Config& c = model.config;
    Figure fig(14, 4.8);
    const auto ax = fig.subplots(1, 2);
    const auto draw = [&](Axes& a, const Dict<std::string, i64>& part, i64 all, const std::string& name) {
        const Vec y = {5, 4, 3, 2, 1, 0}, n = to_vec(part.values());
        a.barh(y, n, 0.78, colors({C_EMB, "#7fb2de", C_ATT, C_MLP, C_LN, C_OUT}))
            .set_yticks(y, part.keys(), fontsize(11));
        for (std::size_t i = 0; i < n.size(); ++i)
            a.text(n[i] + static_cast<double>(all) * 0.01, y[i],
                   n[i] > 0 ? f("{:,}  ({:.1%})", static_cast<i64>(n[i]), n[i] / static_cast<double>(all))
                            : "0 (shares the token embedding)",
                   va("center"), fontsize(10.5));
        a.set_xlim(0, *std::max_element(n.begin(), n.end()) * 1.45)
            .set_xlabel("parameters")
            .set_title(f("{}\ntotal {:,} parameters", name, all), fontsize(12));
        a.xformat([all](double v) { return all > 1000000 ? f("{:.0f}M", v / 1e6) : f("{:.0f}k", v / 1e3); });
    };
    draw(*ax[0], ours, model.n_params(),
         f("our mini-GPT: L={}, d={}, V={}, T={}", c.n_layer, c.d_model, c.vocab_size, c.block_size));
    draw(*ax[1], theirs, total2,
         f("GPT-2 small: L={}, d={}, V={:,}, T={:,} (tied head)", L, d, gpt2.vocab_size, gpt2.block_size));
    const i64 core = 12 * c.n_layer * c.d_model * c.d_model, core2 = 12 * L * d * d;
    const auto share = [](i64 a, i64 b) { return static_cast<double>(a) / static_cast<double>(b); };
    caption(fig, f("Ours: 12·L·d² = {:,} = {:.0%} of all parameters.   GPT-2 small: 12·L·d² = {:.1f}M = {:.0%}, the "
                   "token embedding {:.1f}M = {:.0%} (a 50k-token vocabulary is big).\n"
                   "In both, the MLPs hold about twice as many weights as attention. In very large models (d ≥ 4096) "
                   "the 12·L·d² term is almost everything.",
                   core, share(core, model.n_params()), share(core2, 1000000), share(core2, total2),
                   share(theirs.at("token embedding"), 1000000), share(theirs.at("token embedding"), total2)));
    fig.suptitle("Where the parameters live:  12·d² per layer (attention 4d², MLP 8d²) + embeddings");
    save(fig, "param_breakdown");
    print("    ours {:,}; GPT-2 small {:,}", model.n_params(), total2);
}

// ---------------------------------------------------------------- 9. the KV cache

void fig_kv_cache(const Config& ours) {
    // How long does the token at position t take, with and without the cache?
    const OneCore one_core;
    Config big = ours;
    big.d_model = 128, big.block_size = 256;
    GPT<float> model(big);
    Generator rng(0);
    const std::vector<i64> ids = rng.integers(0, big.vocab_size, 256);
    const std::vector<i64> at = {8, 16, 32, 64, 96, 128, 160, 192, 224, 255};
    Vec no_cache, cached;
    for (const i64 t : at) {
        const ArrI all({1, t + 1}, {ids.begin(), ids.begin() + t + 1});
        no_cache.push_back(1e3 * why::fastest([&] { model.forward(all); }, 10));
        const KVCache<float> before = prefill(model, {ids.begin(), ids.begin() + t}).cache;
        double best = 1e300;
        for (int k = 0; k < 20; ++k) {
            KVCache<float> cache = before;  // a fresh copy each time, because decode_step() makes it longer
            const double t0 = now();
            decode_step(model, ids[t], cache);
            best = std::min(best, now() - t0);
        }
        cached.push_back(1e3 * best);
    }

    Figure fig(15, 5.6);
    const auto axes = fig.subplots(1, 3, {.width_ratios = {1.1, 1, 1}});
    Axes& ax = *axes[0];
    canvas(ax, 10, 10.4);
    const auto cell = [&](double x, double y, double w, const std::string& s, const std::string& face,
                          const std::string& edge) {
        ax.box(x, y, w, 0.62, s, fc(face), ec(edge), lw(1.6), fontsize(11), rounding(0.12));
    };
    const std::vector<std::string> text = letters(PROMPT);
    const std::size_t newest = text.size() - 1;
    for (std::size_t i = 0; i <= newest; ++i) {
        const double y = i < newest ? 9.1 - 0.8 * static_cast<double>(i) : 1.1;
        cell(0.8, y, 1.1, "'" + text[i] + "'", i < newest ? PLAIN : F_STREAM, "black");
        cell(2.9, y, 1.4, f("$k_{}$", i), F_ATT, C_ATT), cell(4.6, y, 1.4, f("$v_{}$", i), F_MLP, C_MLP);
    }
    cell(8.2, 1.1, 1.4, f("$q_{}$", newest), "white", C_OUT);
    ax.rect(1.95, 2.28, 3.6, 7.25, fc("none"), ec(C_STREAM), lw(2.2), ls("--"), rounding(0.1));
    ax.text(3.75, 9.85, "KV cache (kept from earlier steps)", ha("center"), va("center"), fontsize(12), color(GOLD),
            bold());
    ax.text(3.75, 1.78, "new token: append", ha("center"), va("center"), fontsize(10.5), color("#555555"));
    ax.arrow({8.2, 1.45}, {5.65, 5.4}, color(C_OUT), lw(2));
    ax.text(7.35, 4.0, f("$q_{}$ attends over\nALL cached k, v\n(t + 1 dot products)", newest), fontsize(11),
            color(C_OUT));
    ax.text(4.7, 0.3, "only the newest token goes through the layers", ha("center"), va("center"), fontsize(11),
            italic());

    axes[1]
        ->plot(to_vec(at), no_cache, "o-", color(C_OUT), lw(2.5), label("no cache: re-run all t tokens"))
        .plot(to_vec(at), cached, "o-", color(C_EMB), lw(2.5), label("KV cache: 1 token"));
    axes[1]
        ->set_xlabel("position t of the new token")
        .set_ylabel("ms to get its logits (measured, one core)")
        .set_title("time per generated token\n(2 layers, d = 128, random weights)", fontsize(12))
        .legend(loc("upper left"))
        .grid();
    axes[1]->text(255, no_cache.back() * 0.42, f("at t = 255:\n{:.0f}× faster", no_cache.back() / cached.back()),
                  ha("right"), va("center"), fontsize(11));

    // Memory: 2 (K and V) × layers × KV heads × head size × 2 bytes (fp16), for every token.
    struct Llm {
        std::string name;
        i64 layers, kv_heads, head_dim;
        std::string color;
    };
    const Vec context = {1024, 2048, 4096, 8192, 16384, 32768};
    std::vector<std::string> names;
    for (const double c : context) names.push_back(f("{:g}k", c / 1024));
    for (const Llm& m : {Llm{"GPT-2 small (12 layers, d = 768)", 12, 12, 64, GREY},
                         Llm{"LLaMA-2-7B (32 layers, 32 KV heads × 128)", 32, 32, 128, C_ATT},
                         Llm{"LLaMA-2-70B (80 layers, 8 KV heads × 128)", 80, 8, 128, C_MLP}}) {
        Vec gib;
        for (const double c : context)
            gib.push_back(c * static_cast<double>(2 * m.layers * m.kv_heads * m.head_dim * 2) / (1 << 30));
        axes[2]->plot(context, gib, "o-", color(m.color), lw(2.5), label(m.name));
    }
    axes[2]
        ->set_xscale("log", 2)
        .set_xticks(context, names)
        .set_xlabel("context length (tokens)")
        .set_ylabel("KV cache per sequence (GiB, fp16)")
        .set_ylim(0, 19)
        .grid();
    axes[2]
        ->set_title("memory = 2 · layers · KV heads\n· head size · T · bytes", fontsize(12))
        .legend(loc("upper left"), fontsize(9.5));
    caption(
        fig,
        f("Our model's whole cache: 2 × {} layers × {} tokens × {} × 4 bytes = {:,} bytes. LLaMA-2-7B needs 0.5 MB PER "
          "TOKEN (2 GiB at 4k context),\nwhich is why serving is memory-bound and why GQA/MQA share K, V across heads.",
          ours.n_layer, ours.block_size, ours.d_model, 2 * ours.n_layer * ours.block_size * ours.d_model * 4));
    fig.suptitle("The KV cache: keep every layer's keys and values, so each new token only computes its own");
    save(fig, "kv_cache");
    print("    at t = 255: {:.2f} ms without, {:.3f} ms with the cache ({:.0f}x)", no_cache.back(), cached.back(),
          no_cache.back() / cached.back());
}

// ---------------------------------------------------------------- 10. why Transformers

void fig_why_transformers(const why::Results& r) {
    const std::vector<std::string> palette = {C_EMB, C_ATT, GREY};
    const auto percent = [](Vec v) {
        for (double& x : v) x *= 100;
        return v;
    };
    Figure fig(14, 10.4);
    const auto ax = fig.subplots(2, 2);
    Vec sizes, bins;
    std::vector<std::string> bin_names;
    for (i64 n = 1; n <= why::N_MAX; ++n) sizes.push_back(static_cast<double>(n));
    for (i64 lo = 1; lo <= why::SEQ_LEN; lo += why::BIN)
        bins.push_back(static_cast<double>(lo)), bin_names.push_back(f("{}–{}", lo, lo + why::BIN - 1));
    for (std::size_t i = 0; i < r.models.size(); ++i) {
        const why::ModelResult& m = r.models[i];
        ax[0]->plot(sizes, percent(m.accuracy.by_size), "o-", lw(2.5), color(palette[i]),
                    label(f("{} ({:,} parameters): {:.0%}", m.name, m.params, m.accuracy.all)));
        ax[1]->plot(bins, percent(m.accuracy.by_distance), "o-", lw(2.5), color(palette[i]), label(m.name));
    }
    for (Axes* a : {ax[0], ax[1]})
        a->axhline(100.0 / why::N_VALS, color("grey"), ls(":")).set_ylim(0, 105).set_ylabel("test accuracy (%)").grid();
    ax[0]->text(16, 17, "chance (1/8)", ha("right"), color("grey"), fontsize(10.5));
    ax[0]
        ->set_xlabel("number of entries N stored before the questions")
        .set_title("1) the more there is to remember, the more the RNNs forget", fontsize(12.5))
        .legend(loc("lower left"), anchor(0.03, 0.2), fontsize(10.5));
    ax[1]
        ->set_xticks(bins, bin_names)
        .set_xlabel("distance from the question back to its entry (tokens)")
        .set_title("2) attention: distance is free (one lookup)", fontsize(12.5))
        .legend(loc("center"), anchor(0.5, 0.36), fontsize(10.5));

    const auto [layer, h] = r.lookup.best();
    const i64 entries = why::Lookup::ENTRIES, shown = 12, columns = entries + shown;
    std::vector<std::string> keys, questions;
    for (i64 t = 0; t < columns; ++t)
        keys.push_back(why::token_name(r.lookup.tokens[t])), t >= entries ? questions.push_back(keys.back()) : void();
    ax[2]->imshow(r.lookup.weights.row(layer).row(h).slice(entries, columns).slice(0, columns, 1), cmap("Oranges"),
                  vmin(0), vmax(1), auto_aspect());
    ax[2]
        ->set_xticks(positions(keys.size()), keys, rotation(90), mono(), fontsize(9.5))
        .set_yticks(positions(questions.size()), questions, mono(), fontsize(10));
    ax[2]
        ->axvline(static_cast<double>(entries) - 0.5, color("black"), lw(1.5))
        .set_xlabel(f("key position ({} entries, then the questions)", entries))
        .set_ylabel("query (a question)");
    ax[2]->set_title(
        f("3) inside the Transformer: layer {}, head {} looks up\nthe matching entry ({:.0%} of its attention on it)",
          layer, h, r.lookup.on_target(layer, h)),
        fontsize(12.5));

    Vec T, one, all, gpt;
    double least = 1e300, most = 0;
    for (const why::Timing& t : r.speed) {
        T.push_back(static_cast<double>(t.T)), one.push_back(t.one_by_one * 1e3), all.push_back(t.at_once * 1e3),
            gpt.push_back(t.gpt * 1e3);
        least = std::min(least, t.one_by_one / t.at_once), most = std::max(most, t.one_by_one / t.at_once);
    }
    ax[3]
        ->plot(T, one, "o-", color(C_ATT), lw(2.5), label("token by token (RNN-style): T small matmuls"))
        .plot(T, all, "o-", color(C_EMB), lw(2.5), label("all tokens at once (Transformer-style): 1 matmul"));
    ax[3]->plot(T, gpt, "s--", color("#444444"), lw(1.8), label("2-layer GPT forward (incl. T×T attention)"));
    ax[3]
        ->set_xscale("log", 2)
        .set_xticks(T)
        .set_yscale("log")
        .set_ylim(all.front() * 0.2, gpt.back() * 12)
        .set_xlabel("sequence length T")
        .set_ylabel("time (ms, CPU)")
        .grid()
        .legend(loc("upper left"), fontsize(10.5));
    ax[3]->annotate(f("{:.1f}–{:.1f}× faster", least, most), {T[3], all[3]}, {T[3] * 1.5, all[3] * 0.35},
                    fontsize(10.5), color(C_EMB));
    ax[3]->text(0.98, 0.03,
                f("GPT: attention is {:.0%} of the arithmetic at T = {:g},\n{:.0%} at T = {:g} (the T² term)",
                  r.speed.front().attention_share, T.front(), r.speed.back().attention_share, T.back()),
                axes_coords(), ha("right"), va("bottom"), fontsize(10.5), color("#444444"));
    ax[3]->set_title("4) same arithmetic, parallel is faster;\nattention's T² shows at long T", fontsize(12.5));
    fig.suptitle(
        "Why Transformers: attention looks things up directly, and trains in parallel  (why_transformers.cpp)");
    save(fig, "why_transformers");
    print("    all at once is {:.1f} to {:.1f}x faster than one by one", least, most);
}

// ---------------------------------------------------------------- 11. the residual stream

void fig_residual_stream(GPT<double>& model, const std::vector<i64>& data) {
    const Batch b = all_windows(data, model.config.block_size);
    const auto size = [](const ArrD& z) { return mean(norm(z, -1)); };  // the average length of a token's vector
    // Forward: what does each sublayer write, and how long is the stream afterwards?
    std::vector<std::string> names = {"embed"};
    ArrD x = model.wte.forward(b.x) + model.wpe.forward(arange(model.config.block_size));
    Vec update = {size(x)}, stream = {size(x)};
    const auto add = [&](const std::string& name, const ArrD& u) {
        x += u, names.push_back(name), update.push_back(size(u)), stream.push_back(size(x));
    };
    for (std::size_t l = 0; l < model.blocks.size(); ++l) {
        Block<double>& blk = model.blocks[l];
        add(f("attn {}", l), blk.attn.forward(blk.ln_1.forward(x)));
        add(f("MLP {}", l), blk.mlp.forward(blk.ln_2.forward(x)));
    }
    // Backward: the gradient at the same places, from the top down.
    model.loss(b.x, b.y);
    ArrD dx = model.ln_f.backward(model.lm_head->backward(model.dlogits));
    std::vector<std::string> places = {f("after MLP {}", model.blocks.size() - 1)};
    Vec gradient = {1};
    const double top = size(dx);
    const auto below = [&](const std::string& place, const ArrD& through_branch) {
        dx += through_branch, places.push_back(place), gradient.push_back(size(dx) / top);
    };
    for (std::size_t l = model.blocks.size(); l-- > 0;) {
        Block<double>& blk = model.blocks[l];
        below(f("before MLP {}", l), blk.ln_2.backward(blk.mlp.backward(dx)));
        below(f("before attn {}", l), blk.ln_1.backward(blk.attn.backward(dx)));
    }

    Figure fig(14, 9);
    fig.grid(2, 2, {.height_ratios = {1.05, 1}});
    Axes& ax = fig.cell(0, 0, 1, 2);
    canvas(ax, 14, 4.6);
    ax.text(7, 4.4,
            "Every sublayer READS the stream (through a LayerNorm) and ADDS its result back:   x ← x + f(LN(x))",
            ha("center"), va("center"), fontsize(12.5));
    ax.polygon({{0.3, 0.95}, {13.3, 0.95}, {13.3, 0.8}, {13.75, 1.1}, {13.3, 1.4}, {13.3, 1.25}, {0.3, 1.25}},
               fc(F_STREAM), ec(C_STREAM), lw(1.5));
    ax.text(7, 0.4, "the residual stream x  (one vector of C numbers per token, flowing up the network)", ha("center"),
            va("center"), fontsize(12.5), color(GOLD), bold());
    ax.box(1.1, 3.05, 1.5, 0.9, "embed\nwte + wpe", fc(F_EMB), ec(C_EMB), lw(2), fontsize(11));
    ax.arrow({1.1, 2.6}, {1.1, 1.27}, color(C_EMB), lw(2), shrink(0));
    const std::vector<std::string> text = {"LN → attention 0\n(talk to other tokens)", "LN → MLP 0\n(think per token)",
                                           "LN → attention 1", "LN → MLP 1"};
    for (std::size_t i = 0; i < text.size(); ++i) {
        const double c = 3.35 + 2.45 * static_cast<double>(i), in = c - 0.7, out = c + 0.7;
        const std::string edge = i % 2 ? C_MLP : C_ATT;
        ax.box(c, 3.05, 2.2, 1.0, text[i], fc(i % 2 ? F_MLP : F_ATT), ec(edge), lw(2), fontsize(11));
        ax.arrow({in, 1.27}, {in, 2.55}, color("#555555"), shrink(0))
            .arrow({out, 2.55}, {out, 1.29}, color(edge), lw(2), shrink(0));
        plus(ax, out, 1.1, 0.19);
        if (i == 0)
            ax.text(in - 0.1, 1.9, "read", ha("right"), va("center"), fontsize(10.5), color("#555555"))
                .text(out + 0.1, 1.9, "write\n(add)", va("center"), fontsize(10.5), color(edge));
    }
    ax.box(12.85, 3.05, 1.6, 0.9, "LN → head\n→ logits", fc(F_OUT), ec(C_OUT), lw(2), fontsize(11));
    ax.arrow({12.85, 1.27}, {12.85, 2.6}, color(C_OUT), lw(2), shrink(0));

    Axes& forward = fig.cell(1, 0);
    Vec left, right;
    for (const double p : positions(names.size())) left.push_back(p - 0.2), right.push_back(p + 0.2);
    forward.bar(left, update, 0.4, colors({C_EMB, C_ATT, C_MLP, C_ATT, C_MLP}))
        .bar(right, stream, 0.4, fc(F_STREAM), ec(C_STREAM));
    forward.legend({patch_handle("size of the update it writes ‖f(LN(x))‖", fc(C_ATT)),
                    patch_handle("size of the stream after it ‖x‖", fc(F_STREAM), ec(C_STREAM))},
                   loc("upper left"));
    forward.set_xticks(positions(names.size()), names)
        .set_ylabel("mean length per token")
        .set_ylim(0, *std::max_element(stream.begin(), stream.end()) * 1.3);
    forward.set_title("forward: each sublayer adds an update to x\n(trained model, averaged over the whole text)",
                      fontsize(12));
    Axes& backward = fig.cell(1, 1);
    backward.bar(places, gradient, 0.75, fc("#c6dbef"), ec(C_EMB))
        .set_ylabel("‖dL/dx‖ relative to the top")
        .set_ylim(0, *std::max_element(gradient.begin(), gradient.end()) * 1.15);
    for (std::size_t i = 0; i < gradient.size(); ++i)
        backward.text(static_cast<double>(i), gradient[i], f("{:.2f}", gradient[i]), ha("center"), offset(0, 4),
                      fontsize(10.5));
    backward.set_title(
        "backward: each '+' passes the gradient on unchanged and adds the\nbranch's share: one path from the top never "
        "shrinks (unlike BPTT in ../rnn/)",
        fontsize(12));
    fig.suptitle("The residual stream view of a Transformer");
    save(fig, "residual_stream");
    std::string updates, gradients;
    for (std::size_t i = 0; i < names.size(); ++i)
        updates += f(" {}={:.2f}", names[i], update[i]), gradients += f(" {:.2f}", gradient[i]);
    print("    updates:{} | gradient:{}", updates, gradients);
}

}  // namespace

int main() {
    set_num_threads(std::min(4, num_threads()));
    const Corpus corpus = load_text();
    Saved<double> gpt = get_model(corpus);
    const double loss = evaluate(gpt.model, corpus.data);
    print("  mini-GPT: {:,} parameters, loss over the whole text {:.3f} (perplexity {:.2f})", gpt.model.n_params(),
          loss, std::exp(loss));
    const std::string path = why::default_path();
    if (!file_exists(path)) {
        print("running the experiments of why_transformers.hpp (~45 s) ...");
        why::save(path, why::run());
    }

    fig_architecture(gpt.model, gpt.vocab);
    fig_self_attention(gpt.model, gpt.vocab);
    fig_attention_heads(gpt.model, corpus);
    fig_positions(gpt.model);
    fig_causal_mask(gpt.model, gpt.vocab);
    fig_sqrt_dk();
    fig_training(gpt.model.config, *gpt.history, corpus);
    fig_params(gpt.model);
    fig_kv_cache(gpt.model.config);
    fig_why_transformers(why::load(path));
    fig_residual_stream(gpt.model, corpus.data);
}
