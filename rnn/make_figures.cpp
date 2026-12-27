/// Draw the pictures used in rnn/README.md (saved to rnn/images/).
///
/// Every number shown in a figure is computed here: the program trains the same char-RNN as rnn.cpp
/// (same settings, same seed, so the weights are identical to what ./run rnn/rnn saves) and then
/// looks inside it.
///
///     ./run rnn/make_figures        (a few seconds)
#include <map>
#include <set>

#include "common/check.hpp"
#include "common/plot.hpp"
#include "rnn/rnn.hpp"
#include "rnn/vanishing_gradients.hpp"

using namespace rnn;
using namespace lab::plot;

// One colour per weight matrix, used in every diagram.
const std::string C_XH = "#1f77b4", C_HH = "#ff7f0e", C_HY = "#2ca02c";
const std::string C_H = "#fdf1c7", C_X = "#dbe9f6", C_P = "#e3f4e1";
const std::string RED = "#d62728", GREY = "#555555", NOTE = "#f5f5f5", NOTE_EDGE = "#bbbbbb";

void save(Figure& fig, const std::string& name) { fig.save("rnn/images/" + name + ".svg"); }

/// Make spaces and newlines visible.
std::string visible(const std::string& c) { return c == " " ? "␣" : c == "\n" ? "\\n" : c; }
std::string quoted(const std::string& c) { return "'" + visible(c) + "'"; }

// ---------------------------------------------------------------- the model

struct Trained {
    RNN model;
    Vocab vocab;
    Vec loss;                            ///< per character, for every chunk
    std::map<i64, std::string> samples;  ///< iteration -> what the model wrote at that moment
};
/// rnn::train, but it keeps the loss of every chunk and a few samples.
Trained train_with_history(const std::string& text) {
    const std::set<i64> moments = {0, 500, 2500, 10000};
    const Vocab vocab(text);
    Vec losses;
    std::map<i64, std::string> samples;
    TrainOptions o;
    o.verbose = false;
    o.watch = [&](i64 it, const RNN& model, double loss) {
        losses.push_back(loss / static_cast<double>(o.seq_len));
        if (!moments.count(it)) return;
        RNN writer = model;
        writer.rng = Generator(static_cast<u64>(it));
        samples[it] = "T" + vocab.decode(writer.sample(ArrD({model.H}), vocab.id("T"), 40, 0.5));
    };
    RNN model = train(text, o).first;
    return {std::move(model), vocab, losses, samples};
}

/// The memory and the prediction after each character of a text.
struct Reading {
    std::vector<ArrD> h, p;
};
Reading read_text(const Trained& m, const std::string& text, ArrD h) {
    Reading r;
    for (const i64 ix : m.vocab.encode(text)) {
        h = m.model.step(ix, h);
        r.h.push_back(h);
        r.p.push_back(softmax(m.model.scores(h)));
    }
    return r;
}
/// Start with an empty memory.
Reading read_text(const Trained& m, const std::string& text) { return read_text(m, text, ArrD({m.model.H})); }

/// Positions of the n largest values, largest first.
std::vector<i64> largest(const ArrD& v, std::size_t n) {
    std::vector<i64> order = argsort(v);
    std::reverse(order.begin(), order.end());
    order.resize(n);
    return order;
}

// ---------------------------------------------------------------- drawing helpers

void blank(Axes& ax, Point x, Point y) {
    ax.set_xlim(x.first, x.second);
    ax.set_ylim(y.first, y.second);
    ax.set_aspect_equal();
    ax.axis_off();
}
void connect(Axes& ax, Point from, Point to, const std::string& c = "black", double width = 2) {
    ax.arrow(from, to, color(c), lw(width), ms(18), shrink(0));
}
/// 0.00000255 -> 3 × 10⁻⁶
std::string power_of_ten(double v) {
    const int e = static_cast<int>(std::floor(std::log10(v)));
    return f("${:.0f} \\times 10^{{{}}}$", v / std::pow(10, e), e);
}

// ---------------------------------------------------------------- 1. one time step

void fig_rnn_cell(const Trained& m) {
    // A real example: the memory after reading "said the ", then the cell reads 'k'.
    const ArrD p = read_text(m, "said the k").p.back();
    const std::string H = std::to_string(m.model.H), V = std::to_string(m.model.V);

    Figure fig(13, 7.2);
    Axes& ax = fig.axes();
    const Point xs = {-0.2, 17.8}, ys = {-0.1, 9.0};
    blank(ax, xs, ys);
    ax.rect(2.8, 1.25, 8.0, 4.15, fc("#f7f7f7"), ec("#888888"), ls("--"), lw(1.5), rounding(0.3), no_clip());
    ax.text(3.0, 5.0, "the RNN cell (one time step)", fontsize(12), color(GREY), italic());

    const auto box = [&](Point at, double w, double h, const std::string& text, const Opt& look, double line = 1.8) {
        ax.box(at.first, at.second, w, h, text, look, lw(line), fontsize(12));
    };
    box({1.25, 3.5}, 2.5, 1.5, "$h_{t-1}$\nmemory so far\n(H, 1) = (" + H + ", 1)", fc(C_H));
    box({7.2, 0.5}, 3.4, 1.0, "$x_t$ = one-hot of 'k'\n(V, 1) = (" + V + ", 1)", fc(C_X));
    box({4.55, 3.5}, 2.7, 1.2, "$W_{hh} \\cdot h_{t-1}$\n(H, H)·(H, 1)", ec(C_HH), 3);
    box({7.2, 2.0}, 2.7, 1.05, "$W_{xh} \\cdot x_t$\n(H, V)·(V, 1)", ec(C_XH), 3);
    box({7.2, 4.8}, 1.6, 0.62, "$b_h$  (H, 1)", fc("white"), 1.4);
    ax.circle(7.2, 3.5, 0.36, fc("white"), ec("black"), lw(1.8), zorder(2.2), no_clip());
    ax.text(7.2, 3.5, "+", fontsize(21), ha("center"), va("center"));
    box({9.6, 3.5}, 1.9, 1.35, "tanh\nsquash to\n(-1, 1)", fc("white"));
    box({12.7, 3.5}, 2.1, 1.4, "$h_t$\nnew memory\n(H, 1)", fc(C_H));
    box({12.7, 6.0}, 3.5, 1.1, "$y_t = W_{hy} \\cdot h_t + b_y$\n(V, H)·(H, 1) → (V, 1)", ec(C_HY), 3);
    box({12.7, 7.8}, 3.5, 1.1, "$p_t$ = softmax($y_t$)\nnext-char probabilities (V, 1)", fc(C_P));

    connect(ax, {2.5, 3.5}, {3.2, 3.5});
    connect(ax, {5.9, 3.5}, {6.84, 3.5}, C_HH, 3);
    connect(ax, {7.2, 1.0}, {7.2, 1.475});
    connect(ax, {7.2, 2.525}, {7.2, 3.14}, C_XH, 3);
    connect(ax, {7.2, 4.49}, {7.2, 3.86});
    connect(ax, {7.56, 3.5}, {8.65, 3.5});
    connect(ax, {10.55, 3.5}, {11.65, 3.5});
    connect(ax, {12.7, 4.2}, {12.7, 5.45});
    connect(ax, {12.7, 6.55}, {12.7, 7.25});
    connect(ax, {13.75, 3.5}, {17.3, 3.5}, "black", 3);
    ax.text(15.45, 3.72, "memory", ha("center"), fontsize(12.5), bold());
    ax.text(15.45, 3.25, "$h_t$ is passed to the next\nstep (it becomes its $h_{t-1}$)", ha("center"), va("top"),
            fontsize(11.5));
    ax.text(5.6, 7.75, "$h_t = \\tanh(W_{xh} x_t + W_{hh} h_{t-1} + b_h)$", ha("center"), fontsize(18));
    ax.text(5.6, 7.0, "new memory = squash(what I just read + what I remembered)", ha("center"), fontsize(12.5),
            color("#444444"));

    // A small bar chart with the trained model's real prediction for this step.
    const auto fx = [&](double x) { return (x - xs.first) / (xs.second - xs.first); };
    const auto fy = [&](double y) { return (y - ys.first) / (ys.second - ys.first); };
    Axes& real = ax.inset(fx(15.6), fy(6.0), fx(17.6) - fx(15.6), fy(8.05) - fy(6.0));
    Vec at, chance;
    std::vector<std::string> names;
    for (const i64 i : largest(p, 4)) {
        at.push_back(static_cast<double>(at.size())), chance.push_back(p[i]), names.push_back(quoted(m.vocab[i]));
        real.text(p[i] + 0.03, at.back(), f("{:.0%}", p[i]), va("center"), fontsize(10.5));
    }
    real.barh(at, chance, 0.7, color(C_HY)).invert_y().set_yticks(at, names, mono());
    real.set_xlim(0, 1).set_xticks(Vec{0, 1}).set_title("real model, after\nreading \"said the k\"", fontsize(11));
    connect(ax, {14.45, 7.8}, {15.0, 7.8}, "#888888", 1.5);
    ax.set_title("ONE time step of an RNN: read one character, update the memory, predict the next character", bold(),
                 fontsize(14));
    save(fig, "rnn_cell");
}

// ---------------------------------------------------------------- 2. unrolled in time

void fig_unrolled(const Trained& m) {
    const std::vector<std::string> in = utf8_chars("keepe"), target = utf8_chars("eeper");
    const ArrD h_start = read_text(m, "said the ").h.back();
    const Reading r = read_text(m, "keepe", h_start), empty = read_text(m, "keepe");
    const double with_memory = r.p[1][m.vocab.id("e")], without = empty.p[1][m.vocab.id("e")];

    Figure fig(13.5, 8.2);
    Axes& ax = fig.axes();
    blank(ax, {-1.0, 16.4}, {-1.9, 8.5});
    ax.box(0.2, 3.7, 2.0, 1.9, "$h_{-1}$\nmemory after\nreading\n\"said the \"", fc(C_H), lw(1.8), fontsize(11.5));
    ax.text(-0.75, 7.0, "predict\nthe next\nchar", va("center"), fontsize(12), color(GREY));
    ax.text(-0.75, 0.4, "read", va("center"), fontsize(12), color(GREY));
    double total = 0, right = 1.2;  // right: the edge of the box where the next orange arrow starts
    for (std::size_t t = 0; t < in.size(); ++t) {
        const double x = 3.0 + 2.9 * static_cast<double>(t), p = r.p[t][m.vocab.id(target[t])], loss = -std::log(p);
        total += loss;
        ax.text(x, 8.2, f("t = {}", t), ha("center"), fontsize(13), bold());
        ax.box(x, 0.4, 1.7, 0.8, f("$x_{}$ = '{}'", t, in[t]), fc(C_X), lw(1.8), fontsize(13));
        ax.box(x, 1.85, 1.3, 0.75, "$W_{xh}$", fc("#eef4fb"), ec(C_XH), lw(3), fontsize(13.5));
        ax.box(x, 3.7, 1.3, 1.1, f("$h_{}$", t), fc(C_H), lw(1.8), fontsize(16));
        ax.box(x, 5.45, 1.3, 0.75, "$W_{hy}$", fc("#eef8ec"), ec(C_HY), lw(3), fontsize(13.5));
        ax.box(x, 7.0, 2.1, 1.35, f("target '{}'\nP = {:.2f}\nloss = {:.2f}", target[t], p, loss), fc(C_P), lw(1.8),
               fontsize(12));
        connect(ax, {x, 0.8}, {x, 1.475});
        connect(ax, {x, 2.225}, {x, 3.15}, C_XH, 2.5);
        connect(ax, {x, 4.25}, {x, 5.075});
        connect(ax, {x, 5.825}, {x, 6.325}, C_HY, 2.5);
        connect(ax, {right, 3.7}, {x - 0.65, 3.7}, C_HH, 3);
        ax.text((right + x - 0.65) / 2, 3.88, "$W_{hh}$", ha("center"), fontsize(13.5), color("#c25e00"), bold());
        right = x + 0.65;
    }
    connect(ax, {right, 3.7}, {right + 1.0, 3.7}, C_HH, 3);
    ax.text(right + 0.5, 3.9, "…", ha("center"), fontsize(15));
    const std::string note =
        "Same colour = the SAME matrix. $W_{xh}$ (blue), $W_{hh}$ (orange) and $W_{hy}$ (green) are reused at every step;\n" +
        f("only the memory $h_t$ changes. Total loss of this chunk = sum of the {} losses = {:.2f}.\n", in.size(), total) +
        "Memory matters: from an empty memory ($h_{-1}$ = 0) the same model gives 'e' after \"ke\" only " +
        f("P = {:.2f} (above: {:.2f}).", without, with_memory);
    ax.text(7.7, -1.25, note, ha("center"), va("center"), fontsize(12.5), linespacing(1.45),
            bbox("#fffbe6", "#d4b106", 0.6));
    ax.set_title("The RNN \"unrolled\" in time: reading 'keepe' and learning to predict 'eeper' (the next char each time)",
                 bold(), fontsize(14));
    save(fig, "unrolled");
    print("  unrolled: P('e' after \"ke\") = {:.1%} with the memory of \"said the \", {:.1%} from an empty memory; "
          "sum of the losses {:.2f}", with_memory, without, total);
}

// ---------------------------------------------------------------- 3. inside the memory

/// How much one unit reacts to spaces, over the whole story.
struct SpaceDetector {
    i64 unit = 0;
    double after_space = 0, otherwise = 0;  ///< its average value
};
/// The unit whose value follows "I just read a space" best. story: (H, T), one column per character.
SpaceDetector find_space_detector(const ArrD& story, const std::string& text) {
    Vec is_space;
    for (const std::string& c : utf8_chars(text)) is_space.push_back(c == " ");
    SpaceDetector d;
    double best = -1;
    for (i64 u = 0; u < story.dim(0); ++u)
        if (const double c = std::abs(correlation(story.row(u), is_space)); c > best) best = c, d.unit = u;
    for (std::size_t t = 0; t < is_space.size(); ++t)
        (is_space[t] ? d.after_space : d.otherwise) += story(d.unit, static_cast<i64>(t));
    const double spaces = total(is_space);
    d.after_space /= spaces, d.otherwise /= static_cast<double>(is_space.size()) - spaces;
    return d;
}

void fig_hidden_state(const Trained& m, const std::string& text) {
    const std::string sentence = "The light turned and turned.";
    const std::vector<std::string> chars = utf8_chars(sentence);
    const ArrD memory = stack(read_text(m, sentence).h, 1);  // (H, T): one column per character
    const ArrD story = stack(read_text(m, text).h, 1);
    const SpaceDetector d = find_space_detector(story, text);
    const double saturated = mean(abs(story) > 0.9);

    // Show that unit and the 29 others that change most in this sentence, in their own order.
    std::vector<i64> units = {d.unit};
    for (const i64 u : largest(var(memory, 1), static_cast<std::size_t>(m.model.H)))
        if (u != d.unit && units.size() < 30) units.push_back(u);
    std::sort(units.begin(), units.end());
    const double row = static_cast<double>(std::find(units.begin(), units.end(), d.unit) - units.begin());
    std::vector<std::string> columns, rows;
    for (const std::string& c : chars) columns.push_back(visible(c));
    for (const i64 u : units) rows.push_back(u == d.unit ? "" : f("unit {}", u));

    Figure fig(13, 8);
    Axes& ax = fig.axes();
    ax.imshow(memory.take(units), cmap("RdBu_r"), vmin(-1), vmax(1), auto_aspect());
    ax.set_xticks(arange(0, static_cast<double>(columns.size())).vec(), columns, fontsize(14), mono()).xticks_on_top();
    ax.set_yticks(arange(0, static_cast<double>(rows.size())).vec(), rows, fontsize(9.5));
    ax.rect(-0.5, row - 0.5, static_cast<double>(columns.size()), 1, ec("#ffd400"), lw(3), zorder(2.4), no_clip());
    ax.text(0, row, f("unit {}", d.unit), xaxes_ydata(), offset(-6.5, 0), ha("right"), va("center"), fontsize(10),
            color(RED), bold());
    ax.set_ylabel(f("30 of the {} hidden units (the ones that change most)", m.model.H), fontsize(12));
    ax.colorbar("value of the unit (tanh keeps it between -1 and +1)", fontsize(12));
    const std::string note =
        "Each COLUMN is the whole memory $h_t$ right after reading that character (read left → right). It is all the RNN "
        "knows about the past.\n" +
        f("Yellow row: unit {} is a \"just saw a space\" detector. Over the whole story it averages {:+.2f} right after a "
          "space and {:+.2f} otherwise.\n", d.unit, d.after_space, d.otherwise) +
        f("Nobody programmed that: it was learned. Also note: {:.0%} of all values are near ±1 (dark) = saturated tanh "
          "(see section 5).", saturated);
    ax.text(0.5, -0.03, note, axes_coords(), ha("center"), va("top"), fontsize(12), linespacing(1.4));
    ax.set_title("Inside a trained RNN: the hidden state while reading \"" + sentence + "\"", bold(), fontsize(14));
    save(fig, "hidden_state");
    print("  hidden_state: unit {} after space {:+.2f} vs {:+.2f}; {:.0%} saturated", d.unit, d.after_space, d.otherwise,
          saturated);
}

// ---------------------------------------------------------------- 4. temperature

void fig_next_char_probs(const Trained& m) {
    const std::string prompt = "The keepe";
    const ArrD y = m.model.scores(read_text(m, prompt).h.back());
    const std::vector<i64> top = largest(y, 10);
    std::vector<std::string> names;
    for (const i64 i : top) names.push_back(quoted(m.vocab[i]));
    const std::vector<std::pair<double, std::string>> panels = {{0.5, "low T: sharper, safer,\nmore repetitive"},
                                                                {1.0, "T = 1: the model's\nreal probabilities"},
                                                                {2.0, "high T: flatter, more\nrandom, more mistakes"}};
    Figure fig(14, 5.2);
    const auto axes = fig.subplots(1, 3);
    std::string summary;
    for (std::size_t k = 0; k < panels.size(); ++k) {
        const auto& [T, note] = panels[k];
        const Vec p = softmax(y / T).take(top).vec();
        std::vector<std::string> shades(p.size(), "#7f7f7f");
        shades[0] = RED;
        Axes& ax = *axes[k];
        ax.bar(names, p, 0.8, colors(shades)).set_ylim(0, 1.08);
        ax.set_xticks(arange(0, 10).vec(), names, fontsize(12), mono());
        for (int i = 0; i < 3; ++i) ax.text(i, p[i] + 0.015, f("{:.0%}", p[i]), ha("center"), fontsize(11.5));
        ax.text(9.4, 1.02, f("{}\n\ntop-1: {:.0%}\nother {} chars: {:.1%}", note, p[0], m.model.V - 10, 1 - total(p)),
                ha("right"), va("top"), fontsize(11.5), linespacing(1.3), bbox(NOTE, NOTE_EDGE, 0.5));
        ax.set_title(f("temperature T = {}", T), bold(), fontsize(13));
        summary += f("{} T={}: {:.1%}", k ? "," : "", T, p[0]);
    }
    axes[0]->set_ylabel("probability of the next char", fontsize(12));
    fig.suptitle("After reading \"" + prompt + "\", what comes next?   p = softmax(y / T)   (top 10 chars, ␣ = space)",
                 bold(), fontsize(14));
    fig.text(0.5, -0.035, "Same logits y every time. Dividing by T < 1 stretches the gaps (the favourite wins more often); "
             "T > 1 shrinks them (rare chars get picked more).", ha("center"), fontsize(12));
    save(fig, "next_char_probs");
    print("  next_char_probs: top char {}:{}", repr(m.vocab[top[0]]), summary);
}

// ---------------------------------------------------------------- 5. backpropagation through time

void fig_bptt(const Trained& m, const std::string& text) {
    const std::string chunk = text.substr(text.find("The light turned and turned"), 26);
    const std::string in = chunk.substr(0, 25), target = chunk.substr(25);
    const Reading r = read_text(m, in);
    const int T = static_cast<int>(in.size());

    // The gradient of ONLY the last step's loss, sent backwards by hand (README section 3).
    ArrD dy = r.p.back();
    dy[m.vocab.id(target)] -= 1.0;
    ArrD dh = matmul(dy, m.model.w.W_hy);  // W_hyᵀ dy
    Vec size(in.size());
    for (int k = T - 1; k >= 0; --k) {
        size[k] = norm(dh);
        dh = matmul((1.0 - r.h[k] * r.h[k]) * dh, m.model.w.W_hh);  // W_hhᵀ da
    }
    const double last = size[T - 1], ten_back = last / size[T - 11], at_start = last / size[0];
    const double low = min(ArrD::from(size)), high = max(ArrD::from(size));

    Figure fig(13, 6.2);
    Axes& ax = fig.axes();
    std::vector<std::string> shades, names;
    for (int k = 0; k < T; ++k) {
        shades.push_back(cmap_color("Reds", 0.35 + 0.65 * k / (T - 1)));
        names.push_back(visible(std::string(1, in[k])));
    }
    ax.bar(names, size, 0.8, colors(shades), ec("#7a0000"));
    ax.set_xticks(arange(0, T).vec(), names, fontsize(14), mono()).set_yscale("log").set_ylim(low / 5, high * 400);
    for (const int k : {0, T - 11, T - 6, T - 1})
        ax.text(k, size[k] * 1.25, f("{:.2g}", size[k]), ha("center"), fontsize(11.5));
    ax.arrow({T - 1.0, high * 130}, {0, high * 130}, color(RED), lw(3), ms(22));
    ax.text((T - 1) / 2.0, high * 170, "backward pass: the learning signal flows right → left and fades as it goes",
            ha("center"), fontsize(12.5), color(RED), bold());
    const std::string note =
        f("The last prediction is: after \"…{}\" the next char should be '{}'.\n", in.substr(in.size() - 6), target) +
        f("Its signal is {:.0f}× weaker 10 steps back and {:.0f}× weaker at the start of the chunk.\n", ten_back, at_start) +
        "Each step back multiplies by the tanh slope (≤ 1) and by $W_{hh}$ (transposed): that is the vanishing gradient.";
    ax.text(-0.3, high * 60, note, va("top"), fontsize(12), linespacing(1.4), bbox("white", NOTE_EDGE, 0.6));
    ax.set_xlabel("input character at step k  (the chunk reads \"" + in + "\")", fontsize(12));
    ax.set_ylabel("length of  $\\partial L_{last}$ / $\\partial h_k$  (log scale)", fontsize(12));
    ax.set_title("Backprop through time: how far back can the LAST prediction send learning signal?", bold(), fontsize(14));
    save(fig, "bptt");
    print("  bptt: last {:.2e}, 10 back {:.2e} ({:.0f}x), first {:.2e} ({:.0f}x)", last, size[T - 11], ten_back, size[0],
          at_start);
}

// ---------------------------------------------------------------- 6. vanishing and exploding

void fig_vanishing() {
    const std::vector<std::pair<double, std::string>> curves = {
        {0.5, "#2166ac"}, {0.9, "#67a9cf"}, {1.0, "#333333"}, {1.1, "#ef8a62"}, {1.5, "#b2182b"}};
    const std::string up = "#b2182b", down = "#2166ac";
    const RandomRNN net;
    Figure fig(13.5, 5.8);
    const auto axes = fig.subplots(1, 2);
    std::map<std::pair<std::string, double>, Vec> norms;
    for (const std::string activation : {"linear", "tanh"}) {
        Axes& ax = *axes[activation == "tanh"];
        ax.set_yscale("log").set_xlim(0, 60).set_ylim(1e-20, 1e12);
        ax.axhspan(1, 1e12, color("#fde0dd"), alpha(0.5)).axhspan(1e-20, 1, color("#deebf7"), alpha(0.5));
        ax.axhline(1, color("#888888"), ls(":"), lw(1.5));
        for (const auto& [radius, shade] : curves) {
            Vec& v = norms[{activation, radius}];
            v = net.jacobian_norms(radius, activation);
            ax.plot(arange(1, static_cast<double>(v.size())).vec(), Vec(v.begin() + 1, v.end()), color(shade), lw(2.5),
                    label(f("radius {}", radius)));
        }
        ax.set_xlabel("distance back in time  (t − k steps)", fontsize(12));
        ax.text(3, 1e-18, "VANISHING (< 1)", fontsize(13), color(down), bold());
    }
    axes[0]->text(3, 1e10, "EXPLODING (> 1)", fontsize(13), color(up), bold());
    axes[1]->text(58, 1e10, "EXPLODING (> 1)", ha("right"), fontsize(13), color(up), bold());
    axes[0]->set_title("linear activation  (just $W_{hh}$, no squashing)", fontsize(13));
    axes[1]->set_title("tanh activation  (what a real RNN uses)", fontsize(13));
    axes[0]->set_ylabel("size of  $\\partial h_t$ / $\\partial h_k$  (log scale)", fontsize(12));
    axes[1]->legend(title("spectral radius of $W_{hh}$"), loc("upper left"), fontsize(11));
    fig.suptitle("The gradient from d steps back is a product of d matrices. Without squashing it shrinks or grows like "
                 "$radius^d$.", bold(), fontsize(14));
    const std::string faded = power_of_ten(norms[{"linear", 0.5}][20]), grown = power_of_ten(norms[{"linear", 1.5}][20]);
    fig.text(0.5, -0.035, "linear, radius 0.5: " + faded + " after 20 steps;   radius 1.5: " + grown +
             ".   With tanh, even radius 1.5 ends at " + power_of_ten(norms[{"tanh", 1.5}][59]) +
             " after 59 steps: saturated units have slope ≈ 0.", ha("center"), fontsize(12));
    save(fig, "vanishing_gradients");
}

// ---------------------------------------------------------------- 7. training

/// The average of the last `window` values, at every position.
Vec moving_average(const Vec& v, std::size_t window) {
    Vec out;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const auto end = v.begin() + static_cast<i64>(i) + 1;
        out.push_back(average(Vec(end - static_cast<i64>(std::min(window, i + 1)), end)));
    }
    return out;
}

void fig_training(const Trained& m) {
    const Vec smooth = moving_average(m.loss, 200);
    const double n = static_cast<double>(m.loss.size()), guess = std::log(static_cast<double>(m.model.V)), top = 4.6;
    std::size_t high = 0;  // how many chunks until the loss stays inside the picture
    for (std::size_t i = 0; i < m.loss.size(); ++i)
        if (m.loss[i] > top) high = i + 1;

    Figure fig(13, 8.2);
    const auto axes = fig.subplots(2, 1, {.height_ratios = {5, 2.4}});
    Axes &ax = *axes[0], &below = *axes[1];
    ax.plot(arange(0, n).vec(), m.loss, color("#c7c7c7"), lw(0.6), label("loss of each 25-char chunk"));
    ax.plot(arange(0, n).vec(), smooth, color(C_XH), lw(2.5), label("average of the last 200 chunks"));
    ax.axhline(guess, color(RED), ls("--"), lw(1.5));
    ax.text(n * 0.99, guess + 0.08, f("random guessing: ln({}) = {:.2f}", m.model.V, guess), ha("right"), fontsize(12),
            color(RED));
    ax.text(n * 0.03, 4.3, f("(off the top: the first {} chunks jump up to {:.1f} while the first big Adagrad steps settle)",
                             high, max(ArrD::from(m.loss))), fontsize(11), color("#666666"));
    ax.set_xlabel("training iteration (one 25-char chunk each)", fontsize(12));
    ax.set_ylabel("loss per character (nats)", fontsize(12));
    ax.set_xlim(-150, n + 150).set_ylim(0, top).legend(loc("upper right"), anchor(1.0, 0.76), fontsize(11.5));
    ax.set_title("Training the char-RNN: the loss goes down, the samples go from gibberish to words", bold(), fontsize(14));

    below.set_xlim(0, 1).set_ylim(0, 1).axis_off();
    below.text(0, 0.9, "Samples from the model at those moments (start with 'T', 40 chars, temperature 0.5):",
               fontsize(12.5), bold());
    double y = 0.68;
    char letter = 'A';
    for (const auto& [it, sample] : m.samples) {
        const double x = static_cast<double>(it), loss = smooth[static_cast<std::size_t>(it)];
        const std::string line = replace_all(sample, "\n", "\\n");
        ax.plot(Vec{x}, Vec{loss}, "o", ms(16), color("black"), zorder(5), no_clip());
        ax.text(x, loss, std::string(1, letter), ha("center"), va("center"), fontsize(10), color("white"), bold(), zorder(6));
        below.text(0, y, f("{}  iter {:>5}  loss {:.2f}", letter, it, loss), fontsize(12), mono());
        below.text(0.29, y, "\"" + line + "\"", fontsize(12), mono(), bbox(NOTE, "#dddddd", 0.35));
        print("  sample @ {:>5} (loss {:.2f}): {}", it, loss, line);
        y -= 0.2, ++letter;
    }
    save(fig, "training_progress");
}

int main() {
    const double start = now();
    const std::string text = read_file(repo_path("rnn/input.txt"));
    print("training the char-RNN (same settings as rnn.cpp)...");
    const Trained m = train_with_history(text);
    print("  done in {:.1f} s, final average loss/char {:.3f}", now() - start, average(Vec(m.loss.end() - 200, m.loss.end())));

    fig_rnn_cell(m);
    fig_unrolled(m);
    fig_hidden_state(m, text);
    fig_next_char_probs(m);
    fig_bptt(m, text);
    fig_vanishing();
    fig_training(m);
    print("total time {:.1f} s", now() - start);
}
