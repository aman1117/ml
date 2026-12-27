/// Draw the pictures used in attention/README.md (saved to attention/images/).
///
/// Every number in every figure is computed: hand-made example vectors go through the real attention
/// code (attention.hpp), the key-value model is trained here (same settings and seed as
/// attention.cpp), and the seq2seq models are the ones saved by seq2seq_autograd.cpp (date_model.bin)
/// and bottleneck.cpp (bottleneck.bin). If those files don't exist yet, they are trained first with
/// the same settings.
///
///     ./run attention/make_figures
///     ./run attention/make_figures --retrain      (train the saved models again first)
#include <filesystem>

#include "attention/attention.hpp"
#include "attention/attention_visual.hpp"
#include "attention/bottleneck.hpp"
#include "common/args.hpp"
#include "common/plot.hpp"
#include "common/stats.hpp"

using namespace lab;
using namespace lab::plot;
using namespace attention::by_hand;
namespace ag = attention_autograd;
using attention::scaled_dot_product_attention;

namespace {

// One colour per role, used in every figure: a strong one for lines and text, a light one to fill boxes.
const std::string QUERY = "#1f77b4", KEY = "#b85c00", VALUE = "#7d4fa8", WEIGHT = "#1e7b1e";
const std::string QUERY_FILL = "#dbe9f6", KEY_FILL = "#ffe8cc", VALUE_FILL = "#ece2f4", WEIGHT_FILL = "#e3f4e1";
const std::string WITHOUT = "#d62728", WITH = "#1f77b4";  // without / with attention
const std::string NOTE = "#fffbe6", NOTE_EDGE = "#d4b106", GREY = "#666666";

void save(Figure& fig, const std::string& name) { fig.save("attention/images/" + name + ".svg"); }

std::string percent(double v) { return f("{:.0%}", std::abs(v) < 1e-9 ? 0.0 : v); }  // never "-0%"

/// "[0.14  2.75  0.45  0.05]"
std::string vec(const ArrD& v, const std::string& number = "g") {
    std::vector<std::string> words;
    for (const double x : v) words.push_back(format_one(x, number));
    return "[" + join(words, "  ") + "]";
}
/// One tick label per character; a space is drawn as ␣.
std::vector<std::string> letters(const std::string& s) { return utf8_chars(replace_all(s, " ", "␣")); }

/// A panel without axes, in the coordinates given.
void blank(Axes& ax, Point x, Point y) { ax.set_xlim(x.first, x.second).set_ylim(y.first, y.second).axis_off(); }

/// Attention weights as a heatmap: rows = output characters (and <eos>), columns = input characters.
void draw_alignment(Axes& ax, const std::string& input, const std::string& output, const ArrF& alpha, double size) {
    std::vector<std::string> rows = letters(output);
    rows.push_back("<eos>");
    ax.imshow(alpha, cmap("Blues"), vmin(0), vmax(1), auto_aspect());
    ax.set_xticks(to_vec(arange(static_cast<i64>(input.size()))), letters(input), mono(), fontsize(size));
    ax.set_yticks(to_vec(arange(static_cast<i64>(rows.size()))), rows, mono(), fontsize(size));
}

// ---------------------------------------------------------------- the saved models

ag::ModelPtr get_date_model(bool retrain) {
    if (retrain) std::filesystem::remove(ag::date_model_path());
    return ag::load_or_train_date_model();
}
ag::Experiment get_bottleneck(bool retrain) {
    if (retrain || !file_exists(ag::bottleneck_path())) {
        print("running the bottleneck experiment (same settings as bottleneck.cpp)...");
        ag::save_bottleneck(ag::run_bottleneck(800, 64, "dot", 200, false));
    }
    return ag::load_bottleneck();
}

struct Reversed {
    std::string out;
    ArrF alpha;    ///< (characters written + 1, S); empty without attention
    ArrF summary;  ///< the vector c
};
Reversed run_reverse(const ag::Seq2Seq& model, const std::string& s) {
    const NoGrad no_grad;
    const attention::Example one[] = {{s, ""}};
    const attention::Batch b = attention::make_batch(one, attention::DIGIT_VOCAB);
    const auto [ids, alpha] = model.greedy(b.src, b.src_len, 41);
    const std::string out = attention::read_ids(attention::DIGIT_VOCAB, ids.vec());
    return {out, alpha.empty() ? alpha : alpha.row(0).slice(0, static_cast<i64>(out.size()) + 1), model.encode(b.src, b.src_len).c.value().row(0)};
}
std::string random_digits(i64 length, u64 seed) {
    Generator rng(seed);
    return attention::sample_reverse(1, rng, length, length)[0].input;
}

// ---------------------------------------------------------------- 1. the bottleneck

void fig_bottleneck_diagram(const ag::Experiment& x) {
    const std::string s = random_digits(10, 11), target(s.rbegin(), s.rend());
    const Reversed r = run_reverse(*x.none_model, s);
    const int n = static_cast<int>(s.size());

    Figure fig(15, 7.6);
    Axes& ax = fig.axes();
    const double left = -0.6, right = 21.4, bottom = -3.0, top = 6.0;
    blank(ax, {left, right}, {bottom, top});
    ax.set_title("Seq2seq WITHOUT attention: the whole input must squeeze through ONE fixed-size vector c", bold(), fontsize(15));

    // Encoder
    const auto ex = [](int i) { return 0.5 + 0.8 * i; };
    for (int i = 0; i < n; ++i) {
        ax.box(ex(i), 0.4, 0.6, 0.6, s.substr(static_cast<std::size_t>(i), 1), fc(QUERY_FILL), fontsize(13));
        ax.box(ex(i), 2.2, 0.62, 0.75, f("$h_{{{}}}$", i + 1), fc("#fdf1c7"), fontsize(12));
        ax.arrow({ex(i), 0.7}, {ex(i), 1.82}, lw(1.3), ms(10), shrink(1));
        if (i) ax.arrow({ex(i - 1) + 0.31, 2.2}, {ex(i) - 0.31, 2.2}, lw(1.2), ms(7), arrowstyle("<|-|>"), shrink(0));  // both reading directions
    }
    ax.text(ex(0) - 0.42, 0.4, "input", ha("right"), va("center"), fontsize(11), color(GREY));
    ax.text((ex(0) + ex(n - 1)) / 2, 3.0, "ENCODER (bidirectional GRU) reads the input", ha("center"), fontsize(13), bold());

    // The bottleneck vector c, drawn with its real 128 values
    const double c0 = 8.75, c1 = 10.35, low = 0.95, high = 4.45, mid = (c0 + c1) / 2;
    ax.rect(c0 - 0.05, low - 0.045, c1 - c0 + 0.1, high - low + 0.09, fc(WITHOUT), no_clip());
    ax.inset((c0 - left) / (right - left), (low - bottom) / (top - bottom), (c1 - c0) / (right - left), (high - low) / (top - bottom))
        .imshow(r.summary.reshape({16, 8}), cmap("RdBu_r"), vmin(-1), vmax(1), auto_aspect())
        .axis_off();
    ax.arrow({ex(n - 1) + 0.33, 2.2}, {c0 - 0.07, 2.2}, color(WITHOUT), lw(3), ms(18), shrink(0));
    ax.text(mid, high + 0.15, f("c: {} numbers\n(real values)", r.summary.size()), ha("center"), va("bottom"), fontsize(12.5), color(WITHOUT), bold());
    ax.text(mid, low - 0.15, "the ONLY thing\nthe decoder\never sees", ha("center"), va("top"), fontsize(11.5), color(WITHOUT));

    // Decoder: greedy decoding, so each input is the model's own previous output
    const auto dx = [](int t) { return 11.5 + 0.86 * t; };
    int wrong = 0;
    ax.plot({c1 + 0.05, dx(n)}, {3.2, 3.2}, color(WITHOUT), lw(1.6), ls("--"), zorder(0.5));  // the same c for every step
    ax.arrow({c1 + 0.07, 2.2}, {dx(0) - 0.35, 2.2}, color(WITHOUT), lw(3), ms(18), shrink(0));
    for (int t = 0; t <= n; ++t) {
        const auto at = static_cast<std::size_t>(t);
        const auto letter = [](const std::string& text, std::size_t i) {  // what stands at step i of an output
            return i < text.size() ? text.substr(i, 1) : i == text.size() ? "<e>" : "";
        };
        const std::string in = t == 0 ? "<s>" : letter(r.out, at - 1), got = letter(r.out, at), want = letter(target, at);
        const bool ok = got == want;
        wrong += !ok && t < n;
        ax.box(dx(t), 0.4, 0.68, 0.6, in, fc("#f2f2f2"), fontsize(in.size() > 1 ? 10 : 12));
        ax.box(dx(t), 2.2, 0.66, 0.75, f("$s_{{{}}}$", t + 1), fc(WEIGHT_FILL), fontsize(12));
        ax.arrow({dx(t), 0.7}, {dx(t), 1.82}, lw(1.3), ms(10), shrink(1));
        if (t) ax.arrow({dx(t - 1) + 0.33, 2.2}, {dx(t) - 0.33, 2.2}, lw(1.2), ms(8), shrink(0));
        ax.arrow({dx(t), 2.58}, {dx(t), 3.8}, lw(1.3), ms(10), shrink(1));
        ax.plot({dx(t)}, {3.2}, "o", color(WITHOUT), ms(6), zorder(2.4));
        ax.box(dx(t), 4.1, 0.68, 0.6, got, fc(ok ? WEIGHT_FILL : "#fde0dd"), ec(ok ? WEIGHT : WITHOUT), lw(1.8),
               fontsize(got.size() > 1 ? 10 : 12));
        ax.text(dx(t), 4.55, want, ha("center"), va("bottom"), fontsize(11), color(GREY));
    }
    ax.text(dx(n) + 0.45, 4.1, "output", va("center"), fontsize(11), color(GREY));
    ax.text(dx(n) + 0.45, 4.66, "target", va("center"), fontsize(11), color(GREY));
    const double middle = (dx(0) + dx(n)) / 2;
    ax.text(middle, -0.05, "decoder input = its own previous output (greedy decoding; <s> = start, <e> = end)", ha("center"), va("top"),
            fontsize(11), color(GREY));
    ax.text(middle, 5.7, "DECODER writes the reversed digits", ha("center"), fontsize(13), bold());
    ax.text(middle, 5.3, "c sets the start state and joins every step's output (red dots): the SAME vector at every step", ha("center"),
            va("center"), fontsize(11), color(WITHOUT));

    // The result, for every length
    ax.rect(2.4, -2.95, 16.2, 2.25, fc(NOTE), ec(NOTE_EDGE), lw(1.2), rounding(0.12), no_clip());
    ax.text(10.5, -1.08, f("Real trained model, NO attention, reversing a length-{} input: {} of {} digits wrong (red).", n, wrong, n),
            ha("center"), va("center"), fontsize(12.5));
    const auto row = [&](double y, const std::string& name, const std::vector<std::string>& cells, const std::string& ink) {
        ax.text(2.9, y, name, va("center"), fontsize(12), color(ink));
        for (std::size_t i = 0; i < cells.size(); ++i)
            ax.text(8.7 + 1.28 * static_cast<double>(i), y, cells[i], ha("center"), va("center"), fontsize(12), color(ink));
    };
    std::vector<std::string> lengths, none, attn;
    for (std::size_t i = 0; i < ag::LENGTHS.size(); ++i) {
        lengths.push_back(std::to_string(ag::LENGTHS[i]));
        none.push_back(percent(x.none.exact[i])), attn.push_back(percent(x.attn.exact[i]));
    }
    row(-1.65, "exact match by input length", lengths, "#1a1a1a");
    row(-2.12, "without attention", none, WITHOUT);
    row(-2.59, "same model WITH attention", attn, WITH);
    save(fig, "bottleneck_diagram");
    print("    {} -> {} (want {}), {} wrong", s, r.out, target, wrong);
}

// ---------------------------------------------------------------- 2. one lookup with real numbers

void fig_attention_mechanism() {
    const ArrD q = Q.row(MONTH), raw = matmul(K, q), scaled = raw / 2.0;
    const attention::Attended r = scaled_dot_product_attention(Q.slice(MONTH, MONTH + 1), K, V);
    const ArrD &w = r.A, &context = r.out;
    const i64 best = argmax(w);

    Figure fig(14.5, 7.6);
    Axes& ax = fig.axes();
    blank(ax, {0, 21.8}, {1.1, 9.6});
    ax.set_title("Attention with real numbers: one query, four keys and values ($d_k$ = 4, hand-made readable features)", bold(), fontsize(14.5));
    ax.box(3.5, 8.95, 5.4, 1.15, f("query  q = {}\n\"I need a MONTH\"", vec(q)), fc(QUERY_FILL), ec(QUERY), lw(2.2), fontsize(13));
    ax.text(13.9, 8.95, "$score_j$ = q · $k_j$   →   ÷ √$d_k$   →   softmax   →   context = $Σ_j$ $α_j$ $v_j$", ha("center"), va("center"),
            fontsize(15));

    const double token = 0.8, key = 3.6, dot = 6.6, root = 8.1, bar = 9.2, value = 15.8, product = 19.6, head = 7.35;
    const auto header = [&](double x, const std::string& name, const std::string& under, const std::string& ink) {
        ax.text(x, head, name, ha("center"), fontsize(12), bold(), color(ink));
        ax.text(x, head - 0.3, under, ha("center"), fontsize(10), color(GREY));
    };
    header(token, "token", "", "#1a1a1a"), header(key, "key $k_j$", "(weekday?  day?  month?  year?)", KEY);
    header(dot, "q · $k_j$", "", KEY), header(root, "÷ √4", "", "#1a1a1a");
    header(bar + 1.6, "weight $α_j$ = softmax", "", WEIGHT);
    header(value, "value $v_j$", "(day  month  year  weekday)", VALUE), header(product, "$α_j$ · $v_j$", "", "#1a1a1a");
    for (i64 j = 0; j < 4; ++j) {
        const double y = 6.45 - 1.1 * static_cast<double>(j);
        const auto number = [&](double x, const std::string& text, const std::string& ink) {  // the winner in bold
            if (j == best) ax.text(x, y, text, ha("center"), va("center"), fontsize(14), color(ink), bold());
            else ax.text(x, y, text, ha("center"), va("center"), fontsize(14), color(ink));
        };
        number(token, TOKENS[j], "#1a1a1a"), number(dot, f("{:g}", raw[j]), KEY), number(root, f("{:g}", scaled[j]), "#1a1a1a");
        ax.box(key, y, 4.0, 0.72, vec(K.row(j)), fc(KEY_FILL), ec(KEY), lw(1.6), fontsize(12.5));
        ax.rect(bar, y - 0.26, 3.2, 0.52, fc("white"), ec("#bbbbbb"), no_clip());
        ax.rect(bar, y - 0.26, 3.2 * w[j], 0.52, fc("#2ca02c"), no_clip());
        number(bar + 3.85, f("{:.3f}", w[j]), WEIGHT);
        ax.box(value, y, 3.4, 0.72, vec(V.row(j)), fc(VALUE_FILL), ec(VALUE), lw(1.6), fontsize(12.5));
        ax.text(product, y, vec(V.row(j) * w[j], ".2f"), ha("center"), va("center"), fontsize(12));
    }
    ax.plot({product - 2.0, product + 2.0}, {2.55, 2.55}, color("black"), lw(1.5));
    ax.text(product - 2.35, 1.85, "Σ", ha("center"), va("center"), fontsize(18));
    ax.box(product, 1.75, 4.0, 1.1, "context\n" + vec(context, ".2f"), fc(WEIGHT_FILL), ec(WEIGHT), lw(2.2), fontsize(13));
    ax.text(0.3, 1.65,
            f("exp, then divide by the total: $e^{{{:g}}}$ = {:.1f} of {:.1f}   →   α = {:.3f}\nThe context is MOSTLY march's value {}: a soft dictionary lookup.\n"
              "Every key gets SOME weight (never exactly 0), so the whole thing is differentiable.",
              scaled[best], std::exp(scaled[best]), sum(exp(scaled)), w[best], vec(V.row(best))),
            va("center"), fontsize(12), bbox(NOTE, NOTE_EDGE, 0.6));
    save(fig, "attention_mechanism");
    print("    weights {}, context {}", vec(w, ".3f"), vec(context, ".2f"));
}

// ---------------------------------------------------------------- 3. alignments of the date model

void fig_date_alignments(const ag::Seq2Seq& model) {
    const attention::Date date = attention::make_date(std::chrono::November / 24 / 1987);
    std::vector<std::string> inputs;
    for (const std::size_t format : {3, 2, 1}) inputs.push_back(attention::DATE_FORMATS[format](date));
    Figure fig(14.5, 6.4);
    const auto ax = fig.subplots(1, 3, {.width_ratios = {24, 11, 10}});
    std::vector<std::string> done;
    for (std::size_t k = 0; k < 3; ++k) {
        const auto [out, alpha] = ag::translate_date(model, inputs[k]);
        draw_alignment(*ax[k], inputs[k], out, alpha, 12);
        ax[k]->set_title(f("\"{}\"\n→ {}", inputs[k], out), fontsize(13)).set_xlabel("input char", fontsize(12));
        done.push_back(repr(inputs[k]) + " -> " + out);
    }
    ax[0]->set_ylabel("output char (written top → bottom)", fontsize(12));
    ax[2]->colorbar("attention weight α (each row sums to 1)", fontsize(12));
    fig.suptitle("Real alignments from the trained date model: the same date in three formats", bold(), fontsize(15));
    fig.text(0.5, -0.03,
             "Each ROW is one decoder step: where it looked while writing that output char. Year digits look at the year, month digits at the month\n"
             "(\"11\" or the letters of \"nov\"), day digits at the day. Nobody told the model about alignment: it learned it from (input, output) pairs.",
             ha("center"), va("top"), fontsize(12));
    save(fig, "date_alignments");
    print("    {}", join(done, ", "));
}

// ---------------------------------------------------------------- 4. accuracy against length

void fig_accuracy_vs_length(const ag::Experiment& x) {
    const std::string s = random_digits(20, 4);
    const Reversed r = run_reverse(*x.attn_model, s);
    Figure fig(15, 5.6);
    const auto axes = fig.subplots(1, 3, {.width_ratios = {1, 1, 0.95}});
    const Vec L = to_vec(ag::LENGTHS);
    for (int k = 0; k < 2; ++k) {
        Axes& ax = *axes[k];
        const Vec &attn = k ? x.attn.per_digit : x.attn.exact, &none = k ? x.none.per_digit : x.none.exact;
        ax.plot(L, attn, "o-", color(WITH), lw(2.8), ms(8), label("with attention"));
        ax.plot(L, none, "s-", color(WITHOUT), lw(2.8), ms(8), label("without attention"));
        for (const std::size_t i : {0, 1, 2, 7})
            ax.text(L[i], none[i], percent(none[i]), offset(i == 7 ? -8 : i ? 9 : 14, i ? 8 : -13), ha(i == 7 ? "right" : "left"), fontsize(11),
                    color(WITHOUT));
        ax.set_ylim(-0.03, 1.08).set_xticks(L).yformat(percent).grid();
        ax.set_xlabel("input length (digits)", fontsize(12)).set_title(k ? "per-digit accuracy" : "exact match (ALL digits right)");
    }
    axes[0]->set_ylabel("accuracy on 200 new strings per length", fontsize(12)).legend(loc("center right"), fontsize(11));
    axes[1]->axhline(0.1, color("grey"), ls(":"), lw(1.5)).text(5, 0.045, "random guessing (10%)", fontsize(10.5), color(GREY));
    draw_alignment(*axes[2], s, r.out, r.alpha, 9.5);
    axes[2]->set_xlabel("input digit", fontsize(12)).set_ylabel("output digit", fontsize(12));
    axes[2]->set_title("WITH attention: where each output\ndigit looks (length 20)");
    fig.suptitle("Reversing digit strings: same model, same data, same 800 steps. Only difference: attention.", bold(), fontsize(15));
    fig.text(0.5, -0.03,
             "Without attention, accuracy collapses as the input grows: everything must fit in one 128-number vector. With attention, output step t\n"
             "simply looks at input position S − 1 − t (the anti-diagonal on the right), so length barely matters.",
             ha("center"), va("top"), fontsize(12));
    save(fig, "accuracy_vs_length");
    print("    without {}, with {}; example {} -> {}", vec(ArrD::from(x.none.exact), ".3f"), vec(ArrD::from(x.attn.exact), ".3f"), s,
          r.out);
}

// ---------------------------------------------------------------- 5. why √d_k

/// Softmax over the scores of 10 keys, averaged over many random queries.
struct Spread {
    double largest = 0;   ///< average largest weight
    double jacobian = 0;  ///< average size of the softmax Jacobian: how much gradient gets through
    double score_std = 0;
};
Spread measure(const ArrD& scores) {
    const ArrD A = softmax(scores);
    const i64 n = A.dim(0), m = A.dim(1);
    Spread r;
    for (i64 i = 0; i < n; ++i) {
        double squares = 0;  // J = diag(a) - a aᵀ
        for (i64 p = 0; p < m; ++p)
            for (i64 q = 0; q < m; ++q) {
                const double J = (p == q ? A(i, p) : 0.0) - A(i, p) * A(i, q);
                squares += J * J;
            }
        r.largest += max(A.row(i)) / static_cast<double>(n), r.jacobian += std::sqrt(squares) / static_cast<double>(n);
    }
    r.score_std = stddev(scores);
    return r;
}

void fig_why_sqrt_dk() {
    Generator rng(0);
    const std::vector<i64> sizes = {4, 8, 16, 32, 64, 128, 256, 512, 1024};
    const i64 keys = 10, queries = 2000;
    Figure fig(15, 5.4);
    const auto ax = fig.subplots(1, 3);
    std::vector<Spread> raw, scaled;
    Vec at;
    std::vector<std::string> names, stds;
    for (const i64 d : sizes) {
        const ArrD q = randn(rng, {queries, d});  // independent entries, mean 0 and variance 1
        ArrD scores({queries, keys});
        for (i64 i = 0; i < queries; ++i)
            for (i64 j = 0; j < keys; ++j)
                for (i64 k = 0; k < d; ++k) scores(i, j) += q(i, k) * rng.standard_normal();  // q · a random key
        raw.push_back(measure(scores)), scaled.push_back(measure(scores / std::sqrt(static_cast<double>(d))));
        at.push_back(static_cast<double>(d)), names.push_back(std::to_string(d));
        if (d != 4 && d != 64 && d != 512) continue;
        const std::string ink = d == 4 ? "#2ca02c" : d == 64 ? "#ff7f0e" : WITHOUT;
        const Spread &r = raw.back(), &s = scaled.back();
        ax[0]->hist(scores, linspace(-80, 80, 81).vec(), density(), alpha(0.45), color(ink), label(f("d = {}: std {:.1f}", d, r.score_std)));
        stds.push_back(f("{:.2f}", s.score_std));
        print("    d = {}: raw std {:.1f}, max w raw {:.2f} vs scaled {:.2f}, |J| raw {:.2g} vs scaled {:.2g}", d, r.score_std, r.largest,
              s.largest, r.jacobian, s.jacobian);
    }
    ax[0]->set_xlim(-80, 80).set_xticks({-80, -40, 0, 40, 80}).set_xlabel("dot product q · k  (independent entries: mean 0, variance 1)");
    ax[0]->set_ylabel("density").set_title("raw scores spread out like √d").legend(loc("upper left"), fontsize(10.5));
    ax[0]->text(0.98, 0.55, "after ÷ √d the std is\n" + join(stds, ", ") + "\nfor all three", axes_coords(), ha("right"), va("center"),
                fontsize(10.5), bbox("white", "#bbbbbb", 0.5));

    for (int k = 1; k <= 2; ++k) {
        Vec a, b;
        for (const Spread& s : raw) a.push_back(k == 1 ? s.largest : s.jacobian);
        for (const Spread& s : scaled) b.push_back(k == 1 ? s.largest : s.jacobian);
        ax[k]->plot(at, a, "s-", color(WITHOUT), lw(2.5), ms(7), label("softmax(q·k)"));
        ax[k]->plot(at, b, "o-", color(WITH), lw(2.5), ms(7), label("softmax(q·k / √d)"));
        ax[k]->set_xscale("log", 2).set_xticks(at, names).set_xlabel("vector size d").grid();
        for (const std::size_t i : {0, 4, 7}) {  // numbers next to three points, clear of the lines
            const std::string digits = k == 1 ? ".2f" : ".2g";
            const Point a_at = k == 1 ? (i ? Point{0, 9} : Point{20, -10}) : i ? Point{-20, -15} : Point{0, 9};
            ax[k]->text(at[i], a[i], format_one(a[i], digits), offset(a_at.first, a_at.second), ha("center"), fontsize(10.5), color(WITHOUT));
            ax[k]->text(at[i], b[i], format_one(b[i], digits), offset(0, k == 2 && i ? 8 : -18), ha("center"), fontsize(10.5), color(WITH));
        }
    }
    ax[1]->axhline(0.1, color("grey"), ls(":"), lw(1.5)).text(1024, 0.12, "uniform = 0.1", ha("right"), fontsize(10.5), color(GREY));
    ax[1]->set_ylim(0, 1.05).set_ylabel("average largest weight (of 10)").set_title("softmax saturates without scaling");
    ax[1]->legend(loc("center right"), fontsize(10.5));
    ax[2]->set_yscale("log").set_ylim(0.04, 0.5).set_yticks({0.05, 0.1, 0.2, 0.4}, {"0.05", "0.1", "0.2", "0.4"});
    ax[2]->set_ylabel("average size of the softmax Jacobian (log)").set_title("...and then its gradient vanishes");
    fig.suptitle("Why divide by √$d_k$: dot products of random vectors grow with the size d", bold(), fontsize(15));
    fig.text(0.5, -0.03,
             "Without scaling, big d gives huge scores, softmax becomes ~one-hot and almost no gradient flows back to Q and K. Dividing by √d keeps the\n"
             "scores' spread at ≈ 1 for every d, so attention starts soft and trainable (10 keys, 2000 random queries per d).",
             ha("center"), va("top"), fontsize(12));
    save(fig, "why_sqrt_dk");
}

// ---------------------------------------------------------------- 6. the matrix form

/// Matrix M with its top left corner at (x, y), names around it and its shape below.
struct Look {
    std::string title, ink, fill;
    std::vector<std::string> rows, cols;
    int decimals = 0;
    bool shaded = false;  ///< darker cells for larger numbers (between 0 and 1)
};
void draw_matrix(Axes& ax, const ArrD& M, double x, double y, const Look& l) {
    const i64 n = M.dim(0), m = M.dim(1);
    for (i64 i = 0; i < n; ++i)
        for (i64 j = 0; j < m; ++j) {
            const double cx = x + static_cast<double>(j), cy = y - static_cast<double>(i);
            ax.rect(cx, cy - 1, 1, 1, fc(l.shaded ? cmap_color("Greens", 0.08 + 0.75 * M(i, j)) : l.fill), ec("black"), lw(1), no_clip());
            const std::string number = l.decimals ? f("{:.{}f}", M(i, j), l.decimals) : f("{:g}", M(i, j));
            ax.text(cx + 0.5, cy - 0.5, number, ha("center"), va("center"), fontsize(12), color(l.shaded && M(i, j) > 0.6 ? "white" : "black"));
        }
    for (std::size_t i = 0; i < l.rows.size(); ++i)
        ax.text(x - 0.15, y - static_cast<double>(i) - 0.5, l.rows[i], ha("right"), va("center"), fontsize(11));
    for (std::size_t j = 0; j < l.cols.size(); ++j)
        ax.text(x + static_cast<double>(j) + 0.5, y + 0.12, l.cols[j], ha("center"), va("bottom"), fontsize(10.5));
    const double middle = x + static_cast<double>(m) / 2, below = y - static_cast<double>(n) - 0.15;
    ax.text(middle, y + 0.62, l.title, ha("center"), va("bottom"), fontsize(13.5), bold(), color(l.ink));
    ax.text(middle, below, "shape " + shape_str(M.shape()), ha("center"), va("top"), fontsize(11), color(GREY));
}

void fig_qkv_matrices() {
    const attention::Attended r = scaled_dot_product_attention(Q, K, V);
    const ArrD S = matmul(Q, K.t()) / 2.0;
    const std::vector<std::string> asks = {"DAY?", "MONTH?", "YEAR?"}, labels = {"weekday", "day", "month", "year"};
    Figure fig(15.5, 9.6);
    Axes& ax = fig.axes();
    blank(ax, {-0.2, 27}, {-0.9, 13.0});
    ax.set_title("Attention(Q, K, V) = softmax(Q Kᵀ / √$d_k$) V  as matrices, with the same hand-made numbers", bold(), fontsize(15));
    const auto sign = [&](double x, double y, const std::string& text, double size) { ax.text(x, y, text, ha("center"), va("center"), fontsize(size)); };

    // Row 1: S = Q Kᵀ / √d, then A = softmax(S) row by row
    const double y1 = 11.6, y2 = 5.6;
    draw_matrix(ax, Q, 1.6, y1, {"Q  (queries)", QUERY, QUERY_FILL, asks, labels});
    sign(6.0, y1 - 1.5, "·", 34);
    draw_matrix(ax, K.t(), 8.0, y1, {"Kᵀ  (keys, transposed)", KEY, KEY_FILL, labels, TOKENS});
    sign(13.1, y1 - 1.5, "÷ √4  =", 19);
    draw_matrix(ax, S, 16.1, y1, {"S = Q Kᵀ / √d  (scores)", "black", "#fff3d6", asks, TOKENS, 2});
    ax.arrow({20.3, y1 - 1.5}, {22.5, y1 - 1.5}, color("black"), lw(2.2));
    ax.text(21.4, y1 - 1.3, "softmax\neach row", ha("center"), va("bottom"), fontsize(12));
    draw_matrix(ax, r.A, 22.8, y1, {"A  (weights)", WEIGHT, "", {}, TOKENS, 2, true});
    ax.text(24.8, y1 - 3.7, "same rows as S;\neach row sums to 1", ha("center"), va("top"), fontsize(11), color(GREY));
    // Row 2: Out = A V
    draw_matrix(ax, r.A, 1.6, y2, {"A  (weights)", WEIGHT, "", asks, TOKENS, 2, true});
    sign(6.0, y2 - 1.5, "·", 34);
    draw_matrix(ax, V, 8.0, y2, {"V  (values)", VALUE, VALUE_FILL, TOKENS, VALUE_FEATURES});
    sign(12.6, y2 - 1.5, "=", 28);
    draw_matrix(ax, r.out, 14.8, y2, {"Out = A V  (one context per query)", WEIGHT, WEIGHT_FILL, asks, VALUE_FEATURES, 2});

    struct Line {
        std::string what, letters;
        Shape here;
    };
    const std::vector<Line> shapes = {{"Q", "(n, d_k)", Q.shape()},           {"K", "(m, d_k)", K.shape()},        {"V", "(m, d_v)", V.shape()},
                                      {"S = Q Kᵀ / √d_k", "(n, m)", S.shape()}, {"A = softmax(S)", "(n, m)", r.A.shape()}, {"Out = A V", "(n, d_v)", r.out.shape()}};
    ax.text(20.3, 5.7, "shapes  (n queries, m keys)", fontsize(13), bold());
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        const double y = 4.95 - 0.7 * static_cast<double>(i);
        ax.text(20.3, y, shapes[i].what, fontsize(12), mono()).text(24.0, y, shapes[i].letters, fontsize(12), mono());
        ax.text(26.0, y, shape_str(shapes[i].here), fontsize(12), color(GREY));
    }
    ax.text(13.4, -0.35,
            "Row i of S compares query i with every key. Softmax turns each row into weights. Row i of Out is query i's blend of the value rows.\n"
            "The inner sizes must match: Q and K share $d_k$ (to dot them), A's m columns match V's m rows (one weight per value). Batches just add a leading B.",
            ha("center"), va("center"), fontsize(12), bbox("#f5f5f5", "#bbbbbb", 0.6));
    save(fig, "qkv_matrices");
    print("    max weight per query {}", vec(max(r.A, 1), ".3f"));
}

// ---------------------------------------------------------------- 7. masks

void fig_masking() {
    const ArrD q = Q.slice(MONTH, MONTH + 1);
    const attention::Attended open = scaled_dot_product_attention(q, PADDED_K, PADDED_V);
    const attention::Attended masked = scaled_dot_product_attention(q, PADDED_K, PADDED_V, PADDING_MASK);
    Figure fig(15, 5.8);
    const auto axes = fig.subplots(1, 3, {.width_ratios = {1.4, 0.95, 1.1}});

    const std::vector<std::string> batch = {"3 mar 21", "march 3, 2021", "03/03/2021"};
    const std::size_t S = 13;  // the longest one
    Axes& left = *axes[0];
    blank(left, {-2.6, 13.1}, {-1.7, 4.3});
    for (std::size_t b = 0; b < 3; ++b) {
        const double y = 2.0 - static_cast<double>(b);
        left.text(-0.2, y + 0.5, f("example {}\nlength {}", b + 1, batch[b].size()), ha("right"), va("center"), fontsize(11));
        for (std::size_t j = 0; j < S; ++j) {
            const bool real = j < batch[b].size();
            left.rect(static_cast<double>(j), y + 0.05, 0.94, 0.9, fc(real ? QUERY_FILL : "#d9d9d9"), no_clip());
            left.text(static_cast<double>(j) + 0.47, y + 0.5, real ? letters(batch[b])[j] : "pad", ha("center"), va("center"),
                      fontsize(real ? 13 : 9), color(real ? "black" : GREY), mono());
        }
    }
    left.text(6.5, 3.45, "a padded batch (B, S) = (3, 13)", ha("center"), fontsize(13));
    left.text(6.5, -0.35, "padding mask: mask[b, j] = j < length[b]\nblue = attend, grey = score set to −∞ (weight exactly 0)",
              ha("center"), va("top"), fontsize(12));

    Axes& middle = *axes[1];
    const std::vector<std::string> words = {"the", "cat", "sat", "on", "a", "mat"};
    const i64 n = static_cast<i64>(words.size());
    const ArrD causal = tril(ones({n, n}));
    middle.imshow(causal, cmap("Greens"), vmin(-0.45), vmax(2.4));
    for (i64 i = 0; i < n; ++i)
        for (i64 j = 0; j < n; ++j) {
            const bool see = j <= i;
            middle.text(static_cast<double>(j), static_cast<double>(i), see ? "✓" : "−∞", ha("center"), va("center"), fontsize(see ? 13 : 11),
                        color(see ? "black" : GREY));
        }
    middle.set_xticks(to_vec(arange(n)), words, fontsize(11.5)).set_yticks(to_vec(arange(n)), words, fontsize(11.5)).xticks_on_top();
    middle.set_xlabel("key (the token looked AT)").set_ylabel("query (the token looking)");
    middle.set_title("preview: causal mask (GPT)\nquery i may only see keys ≤ i");

    Axes& right = *axes[2];
    const Vec x = to_vec(arange(5));
    Vec x0, x1;
    for (const double v : x) x0.push_back(v - 0.2), x1.push_back(v + 0.2);
    right.bar(x0, open.A, 0.4, color(WITHOUT), alpha(0.8), label("no mask"));
    right.bar(x1, masked.A, 0.4, color("#2ca02c"), label("with padding mask"));
    for (std::size_t j = 0; j < 5; ++j) {
        const double a = open.A[static_cast<i64>(j)], b = masked.A[static_cast<i64>(j)];
        right.text(x0[j] - 0.03, a + 0.015, f("{:.2f}", a), ha("center"), fontsize(10), color(WITHOUT));
        right.text(x1[j] + 0.05, b + 0.015, f("{:.2f}", b), ha("center"), fontsize(10), color(WEIGHT));
    }
    right.set_xticks(x, PADDED_TOKENS, fontsize(12)).set_ylim(0, 1.12).set_ylabel("attention weight").legend(loc("upper left"), fontsize(10.5));
    right.set_title("the \"write the MONTH\" query\nwith a junk <pad>");
    fig.suptitle("Masking: set forbidden scores to −∞ before the softmax", bold(), fontsize(15));
    fig.text(0.5, -0.03,
             f("Right panel, context = $Σ_j$ $α_j$ $v_j$:  without the mask {}  (the junk 9s of <pad> leak into every feature);\n"
               "with the mask {}  (≈ march's value {}).",
               vec(open.out, ".2f"), vec(masked.out, ".2f"), vec(V.row(2))),
             ha("center"), va("top"), fontsize(12));
    save(fig, "masking");
    print("    pad weight {:.3f} -> {:.3f}; context {} -> {}", open.A[4], masked.A[4], vec(open.out, ".2f"), vec(masked.out, ".2f"));
}

// ---------------------------------------------------------------- 8. key-value retrieval

void fig_kv_retrieval() {
    const attention::Trained trained = attention::train({.verbose = false});
    const attention::Trained ablation = attention::train({.no_attention = true, .verbose = false});
    const attention::Score score = attention::evaluate(trained.model), blind = attention::evaluate(ablation.model);
    Generator rng(7);
    const attention::KVBatch batch = attention::make_kv_batch(5, rng, 3);
    const attention::KVModel::Pass r = trained.model.forward(batch);
    const i64 B = batch.size(), P = batch.keys.dim(1);

    Figure fig(15, 5.8);
    const auto axes = fig.subplots(1, 2, {.width_ratios = {1, 1.35}});
    Axes& ax = *axes[0];
    Vec steps, with, weight, without;
    for (std::size_t i = 0; i < trained.history.size(); ++i) {
        const attention::Progress &a = trained.history[i], &b = ablation.history[i];
        steps.push_back(static_cast<double>(a.step));
        with.push_back(a.score.accuracy), weight.push_back(a.score.weight), without.push_back(b.score.accuracy);
    }
    ax.plot(steps, with, "o-", color(WITH), lw(2.5), ms(5), label("accuracy, with attention"));
    ax.plot(steps, weight, "--", color("#2ca02c"), lw(2.5), label("avg weight on the matching key"));
    ax.plot(steps, without, "s-", color(WITHOUT), lw(2.5), ms(5), label("accuracy, q = 0 (uniform average)"));
    ax.axhline(0.1, color("grey"), ls(":"), lw(1.5));
    ax.text(steps.back(), 0.12, "random guess 10%", ha("right"), fontsize(10.5), color(GREY));
    ax.set_ylim(0, 1.05).yformat(percent).grid().legend(loc("center right"), anchor(1.0, 0.66), fontsize(10.5));
    ax.set_xlabel("training step (batch of 64)").set_ylabel("on 500 new examples");
    ax.set_title("training the model, backprop written by hand");

    Axes& map = *axes[1];
    ArrD shown = r.A;
    for (i64 i = 0; i < shown.size(); ++i)
        if (!batch.mask[i]) shown[i] = std::numeric_limits<double>::quiet_NaN();  // drawn grey
    map.imshow(shown, cmap("Blues"), vmin(0), vmax(1), auto_aspect());
    std::vector<std::string> rows, cols;
    for (i64 b = 0; b < B; ++b) {
        rows.push_back(f("query '{}'\n→ says {}", attention::KEYS[batch.query[b]], attention::VALUES[argmax(r.logits.row(b))]));
        for (i64 j = 0; j < P; ++j) {
            const double cx = static_cast<double>(j), cy = static_cast<double>(b);
            if (!batch.mask(b, j)) {
                map.text(cx, cy, "pad", ha("center"), va("center"), fontsize(10), color("#888888"));
                continue;
            }
            const bool match = j == batch.target[b];
            const std::string pair = f("{} → {}", attention::KEYS[batch.keys(b, j)], attention::VALUES[batch.vals(b, j)]);
            if (match) map.text(cx, cy - 0.13, pair, ha("center"), va("center"), fontsize(13), color("white"), bold());
            else map.text(cx, cy - 0.13, pair, ha("center"), va("center"), fontsize(13));
            map.text(cx, cy + 0.25, f("{:.2f}", r.A(b, j)), ha("center"), va("center"), fontsize(10), color(match ? "white" : GREY));
        }
    }
    for (i64 j = 0; j < P; ++j) cols.push_back(f("pair {}", j + 1));
    map.set_xticks(to_vec(arange(P)), cols, fontsize(10.5)).set_yticks(to_vec(arange(B)), rows, fontsize(11));
    map.set_title("learned attention over the (key → value) pairs on new examples");
    fig.suptitle("Key-value retrieval: attention IS the solution (look up the query's key, copy its value)", bold(), fontsize(15));
    fig.text(0.5, -0.03,
             f("Final test accuracy on 2000 new examples: {:.1%} with attention (average weight on the matching key {:.3f}) vs {:.1%} when the query is\n"
               "zeroed, so that the model can only average the pairs. Padded slots get weight exactly 0 thanks to the mask.",
               score.accuracy, score.weight, blind.accuracy),
             ha("center"), va("top"), fontsize(12));
    save(fig, "kv_retrieval");
    print("    acc {:.1%}, weight on match {:.3f}, ablation acc {:.1%}", score.accuracy, score.weight, blind.accuracy);
}

// ---------------------------------------------------------------- 9. training curves

void fig_training_curves(const ag::Experiment& x) {
    Figure fig(14, 5.4);
    const auto ax = fig.subplots(1, 2);
    const std::size_t window = 25;
    for (const auto& [r, name, ink] : {std::tuple(&x.none, "without attention", WITHOUT), std::tuple(&x.attn, "with attention", WITH)}) {
        Vec steps, late, smooth;
        for (std::size_t i = 0; i < r->loss.size(); ++i) {
            steps.push_back(static_cast<double>(i + 1));
            if (i + 1 < window) continue;
            const auto now = r->loss.begin() + static_cast<i64>(i) + 1;
            late.push_back(steps.back()), smooth.push_back(average(Vec(now - static_cast<i64>(window), now)));
        }
        ax[0]->plot(steps, r->loss, color(ink), alpha(0.25), lw(0.8)).plot(late, smooth, color(ink), lw(2.5), label(name));
        ax[1]->plot(r->eval_steps, r->eval_accuracy, "o-", color(ink), lw(2.5), ms(7), label(name));
        ax[1]->text(r->eval_steps.back(), r->eval_accuracy.back(), f("{:.1%}", r->eval_accuracy.back()), offset(0, 9), ha("center"),
                    fontsize(11.5), color(ink));
    }
    const double guess = std::log(10.0);
    ax[0]->axhline(guess, color("grey"), ls(":"), lw(1.5));
    ax[0]->text(800, guess * 1.18, f("random guessing: ln(10) = {:.2f}", guess), ha("right"), fontsize(10.5), color(GREY));
    ax[0]->set_yscale("log").set_ylim(3e-4, 6).grid().legend(loc("lower left"), fontsize(11));
    ax[0]->set_xlabel("training step (batch of 64 random strings, length 5..40)").set_ylabel("cross-entropy per output digit (log)");
    ax[0]->set_title("training loss (light = every step, dark = 25-step average)");
    ax[1]->set_ylim(-0.03, 1.1).yformat(percent).grid().legend(loc("center right"), fontsize(11));
    ax[1]->set_xlabel("training step").set_ylabel("exact match, 300 test strings of length 5..40");
    ax[1]->set_title("test accuracy during training");
    fig.suptitle("Training the two reverse models (same data, same seed, same 800 steps)", bold(), fontsize(15));
    save(fig, "training_curves");
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Draw the pictures of attention/README.md.");
    const bool retrain = args.flag("--retrain", "train the date model and the bottleneck models again first");
    args.done();
    const double t0 = now();
    const ag::ModelPtr dates = get_date_model(retrain);
    const ag::Experiment bottleneck = get_bottleneck(retrain);
    print("models ready ({:.1f} s)", now() - t0);

    fig_bottleneck_diagram(bottleneck);
    fig_attention_mechanism();
    fig_date_alignments(*dates);
    fig_accuracy_vs_length(bottleneck);
    fig_why_sqrt_dk();
    fig_qkv_matrices();
    fig_masking();
    fig_kv_retrieval();
    fig_training_curves(bottleneck);
    print("total time {:.1f} s", now() - t0);
}
