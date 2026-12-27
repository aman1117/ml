/// Draw the pictures used in lstm/README.md (saved to lstm/images/).
///
/// Every number shown in a figure is computed here, from the real models:
///   - the char-level LSTM and GRU of lstm.hpp (default settings, seed 0),
///   - the vanilla RNN of ../rnn/rnn.hpp trained the same way on the same text,
///   - the experiment of long_memory.hpp.
///
/// To stay fast it REUSES results you already have: lstm/model.bin and lstm/model_gru.bin (if they
/// were trained with the default settings), lstm/long_memory.bin, and the RNN baselines
/// lstm/rnn_baseline_h*.bin. Anything missing is computed first (same seeds, so the same results).
///
///     ./run lstm/make_figures        (~40 s from scratch, about a second when everything is there)
#include "common/check.hpp"
#include "common/plot.hpp"
#include "common/stats.hpp"
#include "lstm/long_memory.hpp"
#include "lstm/lstm.hpp"
#include "rnn/rnn.hpp"

namespace lstm {

using namespace lab::plot;
using lstm_autograd::Results;

namespace {

// One colour per weight matrix (as in ../rnn), per state and per gate.
const std::string C_XH = "#1f77b4", C_HH = "#ff7f0e", C_HY = "#2ca02c";
const std::string C_H = "#fdf1c7", C_X = "#dbe9f6", C_C = "#fde0dd";
const std::string C_F = "#d62728", C_I = "#1f77b4", C_G = "#9467bd", C_O = "#2ca02c";
const std::string BELT = "#b2182b", GREY = "#555555", NOTE_EDGE = "#bbbbbb";
const std::string RNN_COLOR = "#7f7f7f", LSTM_COLOR = "#d62728", GRU_COLOR = "#1f77b4";
const std::vector<std::string> TASK_COLORS = {RNN_COLOR, "#ff9896", LSTM_COLOR,
                                              GRU_COLOR};  // in the order of lstm_autograd::KINDS

void save(Figure& fig, const std::string& name) { fig.save("lstm/images/" + name + ".svg"); }

/// Make invisible characters visible.
std::string visible(const std::string& c) { return c == " " ? "␣" : c == "\n" ? "↵" : c; }

double sigma(double z) { return 1 / (1 + std::exp(-z)); }

// ---------------------------------------------------------------- the models

/// The default-settings LSTM or GRU: the saved one if it was trained with these settings.
template <class Cell>
Trained<Cell> get_char_model(const std::string& text) {
    const std::string path = default_path(Cell::name), config = run_config(Cell::name, {}, text);
    if (file_exists(path) && saved_cell(path) == Cell::name) {
        Trained<Cell> t = load_model<Cell>(path);
        if (t.config == config) {
            print("  reusing {} ({})", shown_path(path), config);
            return t;
        }
    }
    print("  training the {} (same as ./run lstm/lstm --cell {})...", upper(Cell::name), Cell::name);
    Trained<Cell> t = train<Cell>(text, {.verbose = false});
    if (!file_exists(path)) save_model(path, t);  // never overwrite a model trained with other settings
    return t;
}

struct Baseline {
    rnn::RNN model;
    std::vector<double> losses;  ///< per character, for every chunk
};
/// The vanilla RNN of ../rnn, trained with its own loop on the same text.
Baseline get_rnn_baseline(const std::string& text, i64 hidden, double lr) {
    const std::string path = repo_path(f("lstm/rnn_baseline_h{}.bin", hidden));
    const std::string config = run_config("rnn", {.hidden = hidden, .lr = lr}, text);
    if (file_exists(path)) {
        const Archive a = Archive::load(path);
        if (a.text("config") == config) {
            print("  reusing {} ({})", shown_path(path), config);
            Baseline b{rnn::RNN(Vocab(text).size(), hidden), a.get<double>("losses").vec()};
            for (std::size_t k = 0; k < rnn::Weights::names.size(); ++k)
                *b.model.w.all()[k] = a.get<double>(rnn::Weights::names[k]);
            return b;
        }
    }
    print("  training the vanilla RNN, H={}, lr={}...", hidden, lr);
    rnn::TrainOptions o;
    o.hidden = hidden, o.lr = lr, o.verbose = false;
    std::vector<double> losses;
    o.watch = [&](i64, const rnn::RNN&, double loss) { losses.push_back(loss / static_cast<double>(o.seq_len)); };
    Baseline b{rnn::train(text, o).first, {}};
    b.losses = losses;
    Archive a;
    a.put_text("config", config), a.put("losses", b.losses);
    for (std::size_t k = 0; k < rnn::Weights::names.size(); ++k) a.put(rnn::Weights::names[k], *b.model.w.all()[k]);
    a.save(path);
    return b;
}

/// The experiment of ./run lstm/long_memory: the saved results if it ran with the default settings.
Results get_long_memory() {
    const std::string path = repo_path("lstm/long_memory.bin");
    if (file_exists(path)) {
        const Results r = Results::load(path);
        if (r.options == lstm_autograd::Options{}) {
            print("  reusing {}", shown_path(path));
            return r;
        }
    }
    print("  running the long-memory experiment first (same as ./run lstm/long_memory)...");
    const Results r = lstm_autograd::run({});
    if (!file_exists(path)) r.save(path);  // never overwrite results made with other settings
    return r;
}

/// Everything the cell computes while it reads a text, starting from an empty memory.
template <class Cell>
Cache<Cell> read_text(const Trained<Cell>& t, const std::string& text) {
    const std::vector<i64> ids = t.vocab.encode(text);
    return forward(t.model, ids, ids, t.model.start()).cache;
}
/// One row per character, one column per unit: pick(t) is the vector to show for step t.
template <class F>
ArrD table_of(std::size_t steps, F pick) {
    std::vector<ArrD> rows;
    for (std::size_t t = 0; t < steps; ++t) rows.push_back(pick(t));
    return stack(rows);
}
struct Gates3 {
    ArrD f, i, o;  ///< (characters, units)
};
Gates3 gate_tables(const Cache<LSTM>& c) {
    const std::size_t T = c.gates.size();
    return {table_of(T, [&](std::size_t t) { return c.gates[t].f; }),
            table_of(T, [&](std::size_t t) { return c.gates[t].i; }),
            table_of(T, [&](std::size_t t) { return c.gates[t].o; })};
}
/// Positions of the values, largest first.
std::vector<i64> descending(const ArrD& v) {
    std::vector<i64> order = argsort(v);
    std::reverse(order.begin(), order.end());
    return order;
}

// ---------------------------------------------------------------- drawing the two cells

void blank(Axes& ax, Point x, Point y) { ax.set_xlim(x.first, x.second).set_ylim(y.first, y.second).axis_off(); }
void connect(Axes& ax, Point a, Point b, const std::string& c = "black", double width = 2.0) {
    ax.arrow(a, b, color(c), lw(width), ms(17), shrink(0));
}
/// A small circle with an operator inside.
void op(Axes& ax, double x, double y, const std::string& symbol) {
    ax.circle(x, y, 0.36, fc("white"), ec("black"), lw(1.8), zorder(2.2), no_clip());
    ax.text(x, y, symbol, fontsize(20), ha("center"), va("center"), zorder(3));
}
/// The frame of the cell and the belt along its top, from the old state to the new one.
void draw_belt(Axes& ax, const std::string& caption, const std::string& note, const std::vector<double>& ops) {
    ax.rect(2.1, 0.8, 10.4, 8.05, fc("#f7f7f7"), ec("grey"), ls("--"), lw(1.5), rounding(0.3), zorder(0), no_clip());
    ax.text(12.35, 1.0, caption, fontsize(12), color("grey"), italic(), ha("right"));
    ax.plot({1.8, 13.8}, {7.6, 7.6}, color(BELT), lw(7), alpha(0.35), zorder(0.5), no_clip());
    double from = 1.8;
    for (const double x : ops) connect(ax, {from, 7.6}, {x - 0.36, 7.6}, "black", 3), from = x + 0.36;
    connect(ax, {from, 7.6}, {13.8, 7.6}, "black", 3);
    ax.text(7.3, 8.5, note, fontsize(12), color(BELT), ha("center"), va("center"));
}
/// The four most likely next characters as a small bar chart in the lower right corner.
void draw_prediction(Axes& ax, const Vocab& vocab, const ArrD& p, const std::string& title) {
    std::vector<i64> top = descending(p);
    top.resize(4);
    Axes& in = ax.inset(0.795, 0.03, 0.15, 0.135);
    Vec at, size;
    std::vector<std::string> names;
    for (int k = 0; k < 4; ++k)
        at.push_back(3 - k), size.push_back(p[top[k]]), names.push_back("'" + visible(vocab[top[k]]) + "'");
    in.barh(at, size, 0.75, color(C_HY));
    for (int k = 0; k < 4; ++k) in.text(size[k] + 0.04, at[k], f("{:.0%}", size[k]), va("center"), fontsize(10.5));
    in.set_yticks(at, names, fontsize(11.5)).set_xlim(0, 1).set_xticks({0, 0.5, 1});
    in.set_title(title, fontsize(11));
}

struct CellStats {
    double f, i, o, g, kept, written;
    std::string top;
    double p;
};
CellStats fig_lstm_cell(const Trained<LSTM>& lstm) {
    // Real example: the LSTM has read "said the " and now reads 'k'.
    const Cache<LSTM> c = read_text(lstm, "said the k");
    const auto& [i, f_gate, g, o, tanh_c] = c.gates.back();
    const LSTM::State &now = c.states.back(), &before = c.states[c.states.size() - 2];
    const ArrD& p = c.p.back();
    const CellStats s{mean(f_gate),          mean(i), mean(o), mean(abs(g)), norm(f_gate * before.c), norm(i * g),
                      lstm.vocab[argmax(p)], max(p)};

    Figure fig(14.5, 9.6);
    Axes& ax = fig.axes();
    blank(ax, {-0.4, 17.4}, {-1.5, 10.6});
    draw_belt(ax, "the LSTM cell (one time step)",
              "the cell-state \"conveyor belt\": only × f and + i⊙g, no matrix, no squashing", {3.9, 7.0});
    const double belt = 7.6, bus = 1.9, gy = 4.0;
    ax.box(0.8, belt, 2.0, 1.5, "$c_{t-1}$\ncell state\n(H, 1)", fc(C_C), lw(1.8), fontsize(12.5));
    ax.box(15.2, belt, 2.8, 1.5, "$c_t$\nnew cell state\n(H, 1)", fc(C_C), lw(1.8), fontsize(12.5));
    op(ax, 3.9, belt, "×");
    op(ax, 7.0, belt, "+");
    ax.text(3.9, belt + 0.46, "erase", fontsize(12), ha("center"), color(C_F), bold());
    ax.text(7.0, belt + 0.46, "write", fontsize(12), ha("center"), color(C_I), bold());
    ax.text(5.45, belt - 0.62, f("kept\n‖f⊙c‖ = {:.1f}", s.kept), fontsize(11), color(GREY), ha("center"),
            va("center"));
    ax.text(8.65, belt - 0.62, f("written\n‖i⊙g‖ = {:.1f}", s.written), fontsize(11), color(GREY), ha("center"),
            va("center"));

    // The input bus: h_{t-1} and x_t feed all four gates.
    ax.plot({1.8, 9.6}, {bus, bus}, color("black"), lw(2.2), zorder(1), no_clip());
    ax.box(0.8, bus, 2.0, 1.5, "$h_{t-1}$\nhidden state\n(H, 1)", fc(C_H), lw(1.8), fontsize(12.5));
    ax.box(2.95, -0.25, 4.1, 0.75, "$x_t$ = one-hot of 'k'  (V, 1)", fc(C_X), lw(1.8), fontsize(12.5));
    connect(ax, {2.95, 0.13}, {2.95, bus - 0.03}, "black", 2.2);
    ax.text(
        6.6, -1.05,
        "every gate reads the same input:  $a = W_{xh} x_t + W_{hh} h_{t-1} + b_h$   (4H, 1), split into 4 blocks of H",
        fontsize(12.5), ha("center"), va("top"));

    struct Gate {
        double x;
        std::string text, edge;
    };
    const std::vector<Gate> gates = {{3.9, f("$f_t$\nσ  forget\nmean {:.2f}", s.f), C_F},
                                     {5.8, f("$i_t$\nσ  input\nmean {:.2f}", s.i), C_I},
                                     {7.7, f("$g_t$\ntanh  cand.\nmean |g| {:.2f}", s.g), C_G},
                                     {9.6, f("$o_t$\nσ  output\nmean {:.2f}", s.o), C_O}};
    for (const Gate& q : gates) {
        ax.box(q.x, gy, 1.72, 1.5, q.text, ec(q.edge), lw(3), fontsize(11.5));
        connect(ax, {q.x, bus}, {q.x, gy - 0.77}, q.edge);
    }
    connect(ax, {3.9, gy + 0.77}, {3.9, belt - 0.38}, C_F);  // f -> × on the belt
    op(ax, 7.0, 5.85, "×");                                  // i, g -> × -> + on the belt
    connect(ax, {5.8, gy + 0.77}, {6.71, 5.62}, C_I);
    connect(ax, {7.7, gy + 0.77}, {7.2, 5.53}, C_G);
    connect(ax, {7.0, 6.21}, {7.0, belt - 0.38});
    ax.box(11.5, 5.95, 1.2, 0.65, "tanh", lw(1.8), fontsize(12.5));  // c_t -> tanh -> × o -> h_t
    connect(ax, {11.5, belt}, {11.5, 6.29});
    op(ax, 11.5, gy, "×");
    connect(ax, {11.5, 5.62}, {11.5, gy + 0.38});
    connect(ax, {10.47, gy}, {11.12, gy}, C_O);
    ax.text(11.7, 4.95, "read", fontsize(12), color(C_O), bold());
    connect(ax, {11.87, gy}, {13.35, gy}, "black", 2.6);
    ax.box(15.2, gy, 3.65, 1.5,
           f("$h_t = o_t \\,\\odot\\, \\tanh(c_t)$\nnew hidden state (H, 1)\nin (−1, 1): max |h| = {:.2f}",
             max(abs(now.h))),
           fc(C_H), lw(1.8), fontsize(12));
    connect(ax, {15.2, gy - 0.77}, {15.2, 2.72}, C_HY);
    ax.text(15.2, 2.6, "prediction  $p_t = \\mathrm{softmax}(W_{hy} h_t + b_y)$\nand the next step's $h_{t-1}$",
            ha("center"), va("top"), fontsize(11.5));
    ax.text(15.2, belt - 0.95, f("max |c| = {:.2f}: not squashed", max(abs(now.c))), ha("center"), va("top"),
            fontsize(11.5), color(GREY));

    ax.text(7.3, 9.95,
            "$c_t = f_t \\,\\odot\\, c_{t-1} + i_t \\,\\odot\\, g_t$          $h_t = o_t \\,\\odot\\, \\tanh(c_t)$",
            fontsize(17), ha("center"));
    ax.text(7.3, 9.3, "new memory = (keep some old memory) + (write some new content);  then show part of it",
            fontsize(12.5), ha("center"), color("#444444"));
    draw_prediction(ax, lstm.vocab, p, "real model, after \"said the k\"");
    ax.set_title(
        "ONE time step of an LSTM: four gates decide what to erase, write and show (real values for reading 'k')",
        fontsize(15), bold());
    save(fig, "lstm_cell");
    return s;
}

struct GruStats {
    double r, z;
    std::string top;
    double p;
};
GruStats fig_gru_cell(const Trained<GRU>& gru) {
    const Cache<GRU> c = read_text(gru, "said the k");
    const auto& [r, z, n, from_h] = c.gates.back();
    const ArrD& p = c.p.back();
    const GruStats s{mean(r), mean(z), gru.vocab[argmax(p)], max(p)};

    Figure fig(14.5, 9.6);
    Axes& ax = fig.axes();
    blank(ax, {-0.4, 17.4}, {-1.5, 10.6});
    draw_belt(ax, "the GRU cell (one time step)",
              "the highway is h itself: keep z of the old h, fill the rest (1 − z) with new content", {5.0, 9.0});
    const double belt = 7.6, bus = 1.9, gy = 4.0;
    ax.box(0.8, belt, 2.0, 1.5, "$h_{t-1}$\nhidden state\n(H, 1)", fc(C_H), lw(1.8), fontsize(12.5));
    ax.box(15.2, belt, 2.8, 1.5, "$h_t$\nnew hidden state\n(H, 1)", fc(C_H), lw(1.8), fontsize(12.5));
    op(ax, 5.0, belt, "×");
    op(ax, 9.0, belt, "+");
    ax.text(5.0, belt + 0.46, "keep", fontsize(12), ha("center"), color(C_I), bold());
    ax.text(9.0, belt + 0.46, "blend in", fontsize(12), ha("center"), color(C_G), bold());

    // h_{t-1} also feeds the gates: it drops from the belt to the bus.
    ax.plot({2.4, 2.4, 9.0}, {belt, bus, bus}, color("black"), lw(2.2), zorder(1), no_clip());
    ax.box(4.6, -0.25, 4.1, 0.75, "$x_t$ = one-hot of 'k'  (V, 1)", fc(C_X), lw(1.8), fontsize(12.5));
    connect(ax, {4.6, 0.13}, {4.6, bus - 0.03}, "black", 2.2);
    ax.text(6.6, -1.05,
            "the gates read $x_t$ and $h_{t-1}$:   $W_{xh} x_t + b_{xh}$  and  $W_{hh} h_{t-1} + b_{hh}$   (3H, 1) "
            "each, split into 3 blocks: r, z, n",
            fontsize(12.5), ha("center"), va("top"));

    ax.box(3.55, gy, 1.7, 1.5, f("$r_t$\nσ  reset\nmean {:.2f}", s.r), ec(C_F), lw(3), fontsize(11.5));
    ax.box(5.6, gy, 1.7, 1.5, f("$z_t$\nσ  update\nmean {:.2f}", s.z), ec(C_I), lw(3), fontsize(11.5));
    ax.box(9.0, gy, 3.6, 1.9,
           f("$n_t$   candidate\n$\\tanh(W_{{xn}} x_t + b_{{xn}}$\n$+\\; r_t \\,\\odot\\, (W_{{hn}} h_{{t-1}} + "
             "b_{{hn}}))$\nmean |n| {:.2f}",
             mean(abs(n))),
           ec(C_G), lw(3), fontsize(11.5));
    connect(ax, {3.55, bus}, {3.55, gy - 0.77}, C_F);
    connect(ax, {5.6, bus}, {5.6, gy - 0.77}, C_I);
    connect(ax, {9.0, bus}, {9.0, gy - 0.97}, C_G);
    ax.arrow({3.95, gy - 0.77}, {7.55, gy - 0.97}, color(C_F), lw(2), ms(16), curve(0.22),
             shrink(0));  // r scales the memory's vote inside n
    ax.text(7.3, 2.32, "r: how much of the old memory\nthe candidate may look at", fontsize(10.5), color(C_F),
            ha("center"), va("center"));
    connect(ax, {5.45, gy + 0.77}, {5.0, belt - 0.38}, C_I);  // z -> × on the belt; 1 - z -> × with n -> + on the belt
    ax.box(7.05, 5.95, 1.1, 0.62, "1 − z", ec(C_I), lw(1.8), fontsize(12));
    connect(ax, {5.95, gy + 0.77}, {6.65, 5.62}, C_I);
    op(ax, 9.0, 5.95, "×");
    connect(ax, {7.61, 5.95}, {8.62, 5.95}, C_I);
    connect(ax, {9.0, gy + 0.97}, {9.0, 5.57}, C_G);
    connect(ax, {9.0, 6.31}, {9.0, belt - 0.38});
    connect(ax, {15.2, belt - 0.77}, {15.2, 5.35}, C_HY);
    ax.text(15.2, 5.2,
            "prediction  $p_t = \\mathrm{softmax}(W_{hy} h_t + b_y)$\nand the next step's $h_{t-1}$\n\nno separate "
            "cell state c,\nno output gate: h IS the memory",
            ha("center"), va("top"), fontsize(11.5));

    ax.text(7.3, 9.95, "$h_t = (1 - z_t) \\,\\odot\\, n_t + z_t \\,\\odot\\, h_{t-1}$", fontsize(17), ha("center"));
    ax.text(7.3, 9.3, "new memory = blend of (new candidate) and (old memory); z decides the mix per unit",
            fontsize(12.5), ha("center"), color("#444444"));
    draw_prediction(ax, gru.vocab, p, "real GRU, after \"said the k\"");
    ax.set_title("ONE time step of a GRU: two gates (reset r, update z), one state h (real values for reading 'k')",
                 fontsize(15), bold());
    save(fig, "gru_cell");
    return s;
}

// ---------------------------------------------------------------- inside the trained LSTM

void fig_gate_heatmap(const Trained<LSTM>& lstm, const std::string& text) {
    const std::string sentence = "The light turned and turned.";
    const i64 start = static_cast<i64>(text.find(sentence)), length = static_cast<i64>(sentence.size()),
              H = lstm.model.H;
    const Gates3 story = gate_tables(read_text(lstm, text));  // the memory is in context when the sentence begins
    // 20 units spread over the ranking of their average forget gate on the whole story, from the
    // most "long-term" unit (f ≈ 1 always) down to the most "short-term" one.
    const ArrD f_mean = mean(story.f, 0), o_mean = mean(story.o, 0);
    const std::vector<i64> order = descending(f_mean);
    std::vector<i64> units;
    for (const double k : linspace(0, static_cast<double>(H - 1), 20)) units.push_back(order[round_even(k)]);

    std::vector<std::string> rows, letters;
    Vec row_at, letter_at;
    for (const i64 u : units)
        row_at.push_back(static_cast<double>(rows.size())), rows.push_back(f("unit {}  (avg f {:.2f})", u, f_mean[u]));
    for (const char c : sentence)
        letter_at.push_back(static_cast<double>(letters.size())), letters.push_back(visible(std::string(1, c)));

    struct Panel {
        std::string name;
        const ArrD& gate;
        std::string colors, words;
    };
    const std::vector<Panel> panels = {
        {"f", story.f, "Reds", "FORGET gate f: 1 = keep the old memory, 0 = erase it"},
        {"i", story.i, "Blues", "INPUT gate i: 1 = write the candidate g, 0 = write nothing"},
        {"o", story.o, "Greens", "OUTPUT gate o: 1 = show this memory unit in h, 0 = hide it"}};
    Figure fig(13, 13.4);
    const auto axes = fig.subplots(3, 1);
    for (std::size_t k = 0; k < 3; ++k) {
        const Panel& p = panels[k];
        const double m = mean(p.gate), high = mean(p.gate > 0.9), low = mean(p.gate < 0.1);
        print("  gate_heatmap: {} mean {:.2f}, >0.9 {:.0%}, <0.1 {:.0%}", p.name, m, high, low);
        Axes& ax = *axes[k];
        ax.imshow(p.gate.slice(start, start + length).t().take(units), cmap(p.colors), vmin(0), vmax(1), auto_aspect())
            .colorbar();
        ax.set_yticks(row_at, rows, fontsize(9.5)).set_xticks(letter_at, letters, fontsize(14), mono());
        ax.set_title(
            f("{}     (whole story: mean {:.2f}, {:.0%} of values > 0.9, {:.0%} < 0.1)", p.words, m, high, low),
            fontsize(12.5), loc("left"));
    }
    const double link = correlation(f_mean, o_mean);
    print("  gate_heatmap: per-unit average f from {:.2f} to {:.2f}; {} units above 0.9; corr(avg f, avg o) {:+.2f}",
          max(f_mean), min(f_mean), count_true(f_mean > 0.9), link);
    axes[2]->set_xlabel(
        f("character just read (the model has read the story up to this sentence)\n"
          "Across all {} units, the more a unit remembers (avg f) the less it shows (avg o): correlation {:+.2f}",
          H, link),
        fontsize(12.5));
    fig.suptitle(f("Inside the trained LSTM: gate values while reading \"{}\"\n20 of the {} units, sorted from "
                   "long-term memory (top: f ≈ 1 almost always) to short-term (bottom)",
                   sentence, H),
                 fontsize(15), bold());
    save(fig, "gate_heatmap");
}

/// The unit whose cell state follows "characters since the last . ! ?" best, over a real passage.
void fig_cell_vs_hidden(const Trained<LSTM>& lstm, const std::string& text) {
    const Cache<LSTM> story = read_text(lstm, text);
    const std::size_t T = story.gates.size();
    const ArrD c = table_of(T, [&](std::size_t t) { return story.states[t + 1].c; }),
               h = table_of(T, [&](std::size_t t) { return story.states[t + 1].h; });
    const ArrD o = table_of(T, [&](std::size_t t) { return story.gates[t].o; });
    const i64 H = lstm.model.H;
    const auto ends = [](char ch) { return ch == '.' || ch == '!' || ch == '?'; };
    Vec since;
    for (const char ch : text) since.push_back(ends(ch) ? 0 : since.empty() ? 1 : since.back() + 1);
    Vec link;
    for (i64 u = 0; u < H; ++u) link.push_back(correlation(c.col(u), since));
    const i64 u = argmax(abs(ArrD::from(link)));
    const ArrD c_u = c.col(u), h_u = h.col(u), o_u = o.col(u), biggest = max(abs(c), 0);
    const double c_max = max(biggest), h_max = max(abs(h));
    const i64 beyond = count_true(biggest > 5);
    print("  cell_vs_hidden: unit {} corr {:+.2f}; max|c| {:.1f}, max|h| {:.3f}, {} units beyond ±5", u, link[u], c_max,
          h_max, beyond);

    const i64 start = static_cast<i64>(text.find("At night I light the lamp")), length = 120;
    const auto passage = [&](const ArrD& v) { return v.slice(start, start + length).vec(); };
    const Vec at = arange(0, static_cast<double>(length)).vec(), c_now = passage(c_u);
    std::vector<std::string> letters;
    for (i64 k = 0; k < length; ++k) letters.push_back(visible(std::string(1, text[start + k])));

    Figure fig(15, 9);
    const auto axes = fig.subplots(2, 1, {.height_ratios = {1.25, 1}});
    Axes &top = *axes[0], &low = *axes[1];
    for (Axes* ax : {&top, &low}) {
        for (i64 k = 0; k < length; ++k)
            if (ends(text[start + k]))
                ax->axvline(static_cast<double>(k), color("#999999"), ls(":"), lw(1.3), zorder(1));
        ax->set_xticks(at, letters, fontsize(11), mono()).set_xlim(-1, static_cast<double>(length));
    }
    const bool falls = link[u] < 0;
    top.plot(at, c_now, "o-", color(BELT), lw(2.5), ms(4));
    top.set_ylabel(f("cell state $c_t$ (unit {})", u));
    top.set_title(f("Unit {}'s cell state drifts {} during a sentence and jumps back after . ! ?  (correlation with "
                    "\"characters since the last . ! ?\": {:+.2f} over the whole story)",
                    u, falls ? "down" : "up", link[u]),
                  fontsize(12.5), loc("left"));
    top.text(0.99, 0.95,
             f("c is never squashed: over the story this unit reaches |c| = {:.1f};\nthe largest |c| of any unit is "
               "{:.1f} ({} of {} units go beyond ±5)",
               max(abs(c_u)), c_max, beyond, H),
             axes_coords(), ha("right"), va("top"), fontsize(11.5), bbox("white", NOTE_EDGE, 0.4));
    low.axhspan(-1, 1, color(C_H), alpha(0.5));
    low.plot(at, passage(o_u), color(C_O), lw(1.8), alpha(0.8), label(f("output gate $o_t$ (unit {})", u)));
    low.plot(at, passage(h_u), "o-", color("#d4a017"), lw(2.5), ms(4), label("$h_t = o_t \\,\\odot\\, \\tanh(c_t)$"));
    low.legend(loc("upper right"), ncol(2), fontsize(11.5)).set_ylim(-1.15, 1.6).set_ylabel("hidden state $h_t$");
    low.set_title(f("The same unit's hidden state is squashed into (−1, 1) (max |h| of any unit: {:.3f}), and its "
                    "output gate decides when it is visible (avg o = {:.2f})",
                    h_max, mean(o_u)),
                  fontsize(12.5), loc("left"));
    low.set_xlabel("characters read (dotted lines: . ! ?)", fontsize(12.5));
    fig.suptitle(
        "Cell state vs hidden state: c is the long-term store (any size), h is the bounded view the rest of the "
        "network sees",
        fontsize(15), bold());
    save(fig, "cell_vs_hidden");
}

// ---------------------------------------------------------------- how far gradients travel

struct CharFlow {
    Vec rnn, lstm;  ///< gradient at distance d back, relative to the last step
    std::string read;
};
/// ‖dL_last/dh_k‖ (RNN) and ‖dL_last/dc_k‖ (LSTM) over a real chunk of T characters. Only the loss of
/// the LAST character counts, so this is the backward pass of rnn.hpp and lstm.hpp with one dy.
CharFlow char_grad_flow(const rnn::RNN& rnn, const Trained<LSTM>& lstm, const std::string& text, std::size_t T = 100) {
    const std::size_t end = text.find("The light turned and turned") + 27;
    const std::string chunk = text.substr(end - T, T);
    const std::vector<i64> ids = lstm.vocab.encode(chunk);
    const i64 target = lstm.vocab.id(text.substr(end, 1));
    CharFlow out{{}, {}, chunk};

    const auto r = rnn.forward(ids, ids, ArrD({rnn.H})).cache;
    ArrD dy = r.p.back();
    dy[target] -= 1;
    ArrD dh = matmul(dy, rnn.w.W_hy);
    for (std::size_t k = T; k-- > 0;) {
        out.rnn.push_back(norm(dh));
        dh = matmul((1.0 - r.h[k + 1] * r.h[k + 1]) * dh, rnn.w.W_hh);
    }

    const LSTM& m = lstm.model;
    const Cache<LSTM> c = read_text(lstm, chunk);
    dy = c.p.back();
    dy[target] -= 1;
    dh = matmul(dy, m.w.W_hy);
    ArrD dc_next({m.H});
    for (std::size_t k = T; k-- > 0;) {
        const auto& [i, f_gate, g, o, tanh_c] = c.gates[k];
        const ArrD dc = dh * o * (1.0 - tanh_c * tanh_c) + dc_next;
        out.lstm.push_back(norm(dc));
        const ArrD da = concat<double>({dc * g * i * (1.0 - i), dc * c.states[k].c * f_gate * (1.0 - f_gate),
                                        dc * i * (1.0 - g * g), dh * tanh_c * o * (1.0 - o)});
        dh = matmul(da, m.w.W_hh), dc_next = dc * f_gate;
    }
    for (Vec* flow : {&out.rnn, &out.lstm}) {
        const double last = flow->front();
        for (double& v : *flow) v /= last;
    }
    return out;
}

void fig_gradient_flow(const Results& lm, const rnn::RNN& rnn, const Trained<LSTM>& lstm, const std::string& text) {
    using lstm_autograd::Kind;
    const std::size_t D = static_cast<std::size_t>(lm.options.longest());
    const auto at = [](const std::vector<std::vector<double>>& flows, Kind k) {
        return flows[static_cast<std::size_t>(k)];
    };
    const double task_rnn = at(lm.trained, Kind::Rnn)[D + 1], task_lstm = at(lm.trained, Kind::LstmChrono)[D + 1];
    Figure fig(15, 6.8);
    const auto axes = fig.subplots(1, 2);
    Axes &left = *axes[0], &right = *axes[1];
    const Vec steps = arange(0, static_cast<double>(D + 2)).vec();
    for (std::size_t k = 0; k < TASK_COLORS.size(); ++k) {
        const bool lstm_kind = lstm_autograd::is_lstm(lstm_autograd::KINDS[k]);
        left.plot(steps, lm.trained[k], color(TASK_COLORS[k]), lw(2.8),
                  label(lstm_autograd::NAMES[k] + (lstm_kind ? ", $‖dL/dc_k‖$" : ", $‖dL/dh_k‖$")));
        left.plot(steps, lm.init[k], color(TASK_COLORS[k]), lw(1.6), ls("--"), alpha(0.85));
    }
    left.plot(steps, lm.belt, color(TASK_COLORS[1]), lw(1.8), ls(":"),
              label("LSTM (b_f=1) at the start, along c only"));
    left.set_yscale("log")
        .set_ylim(1e-23, 5)
        .set_xlim(0, static_cast<double>(D + 1))
        .axhline(1, color("grey"), ls(":"), lw(1));
    left.set_xlabel("distance back from the last step (d steps)")
        .set_ylabel("gradient reaching step k, relative to the last step");
    left.set_title(
            f("\"Remember the first token\" task, delay D = {}\nsolid = after training, dashed = at the start", D),
            fontsize(13))
        .legend(loc("lower left"), fontsize(11));
    left.text(static_cast<double>(D) - 0.5, 6e-2,
              f("{} steps back,\nafter training:\nLSTM (chrono) {:.1e}\nRNN {:.1e}", D + 1, task_lstm, task_rnn),
              ha("right"), va("top"), fontsize(11), bbox("white", NOTE_EDGE, 0.4));

    const CharFlow flow = char_grad_flow(rnn, lstm, text);
    const std::size_t last = flow.rnn.size() - 1;
    const Vec back = arange(static_cast<i64>(last + 1)).as<double>().vec();
    right.plot(back, flow.rnn, color(RNN_COLOR), lw(2.8), label("vanilla RNN, $‖dL/dh_k‖$"))
        .plot(back, flow.lstm, color(LSTM_COLOR), lw(2.8), label("LSTM, $‖dL/dc_k‖$"));
    right.set_yscale("log").set_xlim(0, static_cast<double>(last)).axhline(1, color("grey"), ls(":"), lw(1));
    right.set_xlabel("distance back from the last character (d steps)");
    right
        .set_title(f("Char models trained on input.txt: the last character's loss,\nsent back over a real {}-character "
                     "chunk (\"…{}\")",
                     last + 1, flow.read.substr(flow.read.size() - 24)),
                   fontsize(13))
        .legend(loc("lower left"), fontsize(11.5));
    right.text(static_cast<double>(last) - 2, 0.55,
               f("25 steps back: RNN {:.1e}, LSTM {:.1e}\n{} steps back: RNN {:.1e}, LSTM {:.1e}", flow.rnn[25],
                 flow.lstm[25], last, flow.rnn[last], flow.lstm[last]),
               ha("right"), va("top"), fontsize(11), bbox("white", NOTE_EDGE, 0.4));
    fig.suptitle(
        "The key insight: through the cell state the gradient is multiplied by f (≈ 1), not by $W_{hh}$·tanh′ (< 1)",
        fontsize(15), bold());
    save(fig, "gradient_flow");
    print(
        "  gradient_flow: task first token RNN {:.1e} vs LSTM(chrono) {:.1e}; char 25 back RNN {:.1e} LSTM {:.1e}; {} "
        "back RNN {:.1e} LSTM {:.1e}",
        task_rnn, task_lstm, flow.rnn[25], flow.lstm[25], last, flow.rnn[last], flow.lstm[last]);
}

void fig_long_memory(const Results& lm) {
    Figure fig(12, 6.6);
    Axes& ax = fig.axes();
    const Vec delays = to_vec(lm.options.delays);
    std::vector<std::string> names;
    for (const i64 D : lm.options.delays) names.push_back(std::to_string(D));
    ax.axhline(1.0 / lstm_autograd::SIGNALS, color("black"), ls(":"), lw(1.5));
    for (std::size_t k = 0; k < TASK_COLORS.size(); ++k) {
        const ArrD acc = lm.accuracy.row(static_cast<i64>(k));  // (delay, seed)
        const bool wide = k == 2;                               // drawn wide so that it shows under the GRU's line
        ax.plot(delays, mean(acc, 1), "o", ls(k == 1 ? "--" : "-"), color(TASK_COLORS[k]), lw(wide ? 8 : 2.8),
                ms(wide ? 14 : 8), alpha(wide ? 0.6 : 0.95), zorder(wide ? 1.5 : 2.2), label(lstm_autograd::NAMES[k]));
        Vec x, y;
        for (i64 j = 0; j < acc.dim(0); ++j)
            for (i64 s = 0; s < acc.dim(1); ++s)
                x.push_back(delays[j] * (1.06 + 0.03 * static_cast<double>(k))), y.push_back(acc(j, s));
        ax.scatter(x, y, color(TASK_COLORS[k]), ms(5), alpha(0.75), zorder(2.4));
    }
    ax.text(delays[0], 0.27, "chance (1 of 4 signals) = 25%", fontsize(12));
    ax.set_xscale("log", 2)
        .set_xticks(delays, names)
        .set_ylim(0, 1.08)
        .yformat([](double v) { return f("{:.0%}", v + 0.0); })
        .grid(true, "y");
    ax.set_xlabel("delay D = number of random distractor tokens between the signal and the question", fontsize(12.5))
        .set_ylabel("test accuracy (2000 new sequences)", fontsize(12.5));
    ax.legend(loc("center left"), fontsize(12));
    ax.set_title(f("\"Remember the first token\": who can carry information across D steps?\nline = mean of {} seed{}, "
                   "small dots = each seed; H = 32, Adam, at most {} steps",
                   lm.options.seeds.size(), lm.options.seeds.size() > 1 ? "s" : "", lm.options.steps),
                 fontsize(14), bold());
    save(fig, "long_memory");
}

// ---------------------------------------------------------------- training

struct Curve {
    std::string name, color, style;
    const std::vector<double>& losses;
    i64 params;
};
double average_of(const std::vector<double>& v, i64 lo, i64 hi) {
    return average(std::vector<double>(v.begin() + lo, v.begin() + hi));
}

void fig_training(const std::vector<Curve>& curves, i64 V) {
    const i64 window = 200, bin = 25;
    Figure fig(13, 7);
    Axes& ax = fig.axes();
    const i64 n = static_cast<i64>(curves[0].losses.size());
    for (const Curve& c : curves) {  // the spread of single chunks: lowest and highest loss of every 25 in a row
        Vec x, low, high;
        for (i64 k = 0; k + bin <= n; k += bin) {
            const auto [a, b] = std::minmax_element(c.losses.begin() + k, c.losses.begin() + k + bin);
            x.push_back(static_cast<double>(k) + bin / 2.0), low.push_back(*a), high.push_back(*b);
        }
        ax.fill_between(x, low, high, color(c.color), alpha(0.16), zorder(1));
    }
    for (const Curve& c : curves) {
        Vec x, y;
        for (i64 k = 0; k < n; k += 10)
            x.push_back(static_cast<double>(k)),
                y.push_back(average_of(c.losses, std::max<i64>(0, k - window + 1), k + 1));
        ax.plot(x, y, color(c.color), lw(2.6), ls(c.style),
                label(f("{}: {:,} params, final {:.3f}", c.name, c.params, average_of(c.losses, n - window, n))));
    }
    const double uniform = std::log(static_cast<double>(V));
    ax.axhline(uniform, color("black"), ls(":"), lw(1.5));
    ax.text(static_cast<double>(n) * 0.99, uniform * 1.1, f("random guessing: ln({}) = {:.2f}", V, uniform),
            ha("right"), fontsize(12));
    ax.set_yscale("log").set_ylim(0.01, 8).set_xlim(0, static_cast<double>(n - 1));
    ax.set_xlabel("training iteration (one 25-character chunk each, same text, same Adagrad loop)", fontsize(12.5))
        .set_ylabel("loss per character (nats, log scale)", fontsize(12.5));
    ax.legend(loc("lower left"), fontsize(12),
              title(f("line = average of the last {} chunks,\nband = lowest to highest of {} chunks", window, bin)));
    ax.set_title("Same text, same training loop, 10,000 iterations: the gated models learn faster and go much lower",
                 fontsize(14), bold());
    save(fig, "training_curves");
    for (const Curve& c : curves)
        print("  training: {:<12} {:>6,} params, avg loss/char of the last 200 chunks {:.3f}, at iter 2000 {:.3f}",
              c.name, c.params, average_of(c.losses, n - window, n), average_of(c.losses, 1801, 2001));
}

void fig_forget_decay(const Results& lm) {
    Figure fig(15, 6.4);
    const auto axes = fig.subplots(1, 2, {.width_ratios = {1, 1.3}});
    Axes &left = *axes[0], &right = *axes[1];
    const ArrD z = linspace(-6, 6, 300);
    left.axhline(0, color("grey"), lw(0.8)).axhline(1, color("grey"), lw(0.8), ls(":"));
    left.plot(z, z.map(sigma), color(C_F), lw(3), label("sigmoid σ(z) ∈ (0, 1): a GATE"))
        .plot(z, tanh(z), color(C_G), lw(3), label("tanh(z) ∈ (−1, 1): CONTENT"));
    left.plot({1}, {sigma(1)}, "o", color("black"), ms(9), zorder(3));
    left.annotate(f("forget bias $b_f$ = 1:\nf starts at σ(1) = {:.2f}", sigma(1)), {1, sigma(1)}, {-3.9, 0.66},
                  fontsize(12));
    left.set_xlabel("z (the gate's weighted sum)").set_ylim(-1.15, 1.15).legend(loc("lower right"), fontsize(11.5));
    left.set_title(
        "Gates multiply, so they live in (0, 1): 0 = closed, 1 = open.\nContent can be + or −, so it uses tanh.",
        fontsize(13));

    const std::size_t D = static_cast<std::size_t>(lm.options.longest());
    const double per_step =
        std::pow(lm.init[0][D + 1], 1 / static_cast<double>(D + 1));  // average shrink factor per step
    const Vec k = arange(0, 101).vec();
    const auto powers = [&](double f_gate) {
        Vec y;
        for (const double step : k) y.push_back(std::pow(f_gate, step));
        return y;
    };
    const std::vector<std::pair<double, std::string>> lines = {
        {0.5, "#2166ac"}, {sigma(1), "#ff9896"}, {0.9, "#ef8a62"}, {0.99, "#d62728"}, {1.0, "black"}};
    for (const auto& [f_gate, c] : lines) {
        right.plot(k, powers(f_gate), color(c), lw(2.8),
                   label(f("f = {:.2f}{}", f_gate, f_gate == sigma(1) ? "  (= σ(1), our start)" : "")));
        const double nudge = f_gate == 1      ? 5
                             : f_gate == 0.99 ? 0.2
                                              : 1,
                     left_over = std::pow(f_gate, 100);  // keep the two top labels apart
        right.text(101, left_over * nudge, f_gate == 1 ? "1" : f("{:.0e}", left_over), va("center"), fontsize(11.5),
                   color(c));
    }
    right.plot(k, powers(per_step), color(RNN_COLOR), lw(2.2), ls("--"),
               label(f("vanilla RNN at the start, measured: ×{:.2f} per step", per_step)));
    right.set_yscale("log").set_ylim(1e-33, 20).set_xlim(0, 112).legend(loc("lower left"), fontsize(11.5));
    right.set_xlabel("steps k later").set_ylabel("$f^k$ = how much of $c_0$ (and of its gradient) survives");
    right.set_title(
        "Along the cell state, memory AND gradient are multiplied by f each step:\n$c_0$'s share of $c_k$ is $f^k "
        "c_0$,   $\\partial L/\\partial c_0 = f^k \\, \\partial L/\\partial c_k$   (constant f, along c only)",
        fontsize(13));
    save(fig, "forget_decay");
    print("  forget_decay: RNN at init shrinks ×{:.2f}/step; 0.73^80 = {:.1e}", per_step, std::pow(sigma(1), 80));
}

void fig_param_counts(i64 V, i64 H) {
    const rnn::Weights r(V, H);
    const GRU::Weights g(V, H);
    const LSTM::Weights l(V, H);
    struct Row {
        std::string name, blocks;
        Vec parts;  ///< input to gates, memory to gates, gate biases, output layer
    };
    const auto n = [](std::initializer_list<const ArrD*> arrays) {
        i64 s = 0;
        for (const ArrD* a : arrays) s += a->size();
        return static_cast<double>(s);
    };
    const std::vector<Row> rows = {
        {"RNN", "1 block", {n({&r.W_xh}), n({&r.W_hh}), n({&r.b_h}), n({&r.W_hy, &r.b_y})}},
        {"GRU", "3 gate blocks (r, z, n)", {n({&g.W_xh}), n({&g.W_hh}), n({&g.b_xh, &g.b_hh}), n({&g.W_hy, &g.b_y})}},
        {"LSTM", "4 gate blocks (i, f, g, o)", {n({&l.W_xh}), n({&l.W_hh}), n({&l.b_h}), n({&l.W_hy, &l.b_y})}}};
    const std::vector<std::string> what = {"$W_{xh}$ (input → gates)", "$W_{hh}$ (memory → gates)", "gate biases",
                                           "$W_{hy}$, $b_y$ (output layer)"},
                                   colors_of = {C_XH, C_HH, "#9467bd", C_HY};
    Figure fig(13, 5.6);
    Axes& ax = fig.axes();
    Vec at, left(rows.size(), 0);
    std::vector<std::string> names;
    for (const Row& row : rows) at.push_back(static_cast<double>(names.size())), names.push_back(row.name);
    for (std::size_t part = 0; part < what.size(); ++part) {
        Vec length;
        for (const Row& row : rows) length.push_back(row.parts[part]);
        ax.barh(at, length, 0.72, base(left), color(colors_of[part]), ec("white"), label(what[part]));
        for (std::size_t k = 0; k < rows.size(); ++k) {
            if (length[k] > 4000)
                ax.text(left[k] + length[k] / 2, at[k], f("{:,.0f}", length[k]), ha("center"), va("center"),
                        color("white"), fontsize(11.5), bold());
            left[k] += length[k];
        }
    }
    std::vector<std::string> totals;
    for (std::size_t k = 0; k < rows.size(); ++k) {
        ax.text(left[k] + 900, at[k], f("{:,.0f}   ({}: ×{:.1f})", left[k], rows[k].blocks, left[k] / left[0]),
                va("center"), fontsize(12.5));
        totals.push_back(f("{} {:,.0f}", names[k], left[k]));
    }
    ax.set_yticks(at, names, fontsize(14)).set_xlim(0, left[2] * 1.48).xformat([](double v) {
        return f("{:,.0f}", v + 0.0);
    });
    ax.set_xlabel("number of parameters", fontsize(12.5))
        .legend(loc("upper center"), anchor(0.5, -0.15), ncol(4), fontsize(12));
    ax.set_title(
        f("Parameter count for our char models (V = {}, H = {}): the recurrent part is ×3 (GRU) and ×4 (LSTM)", V, H),
        fontsize(14), bold());
    save(fig, "param_counts");
    print("  param_counts: {}", join(totals, ", "));
}

void draw_all() {
    const double t0 = now();
    theme().font = 12, theme().label = 12, theme().tick = 11;
    const std::string text = read_file(repo_path("rnn/input.txt"));

    print("getting the trained models...");
    const Trained<LSTM> lstm = get_char_model<LSTM>(text);
    const Trained<GRU> gru = get_char_model<GRU>(text);
    const Baseline rnn = get_rnn_baseline(text, 100, 0.1), rnn210 = get_rnn_baseline(text, 210, 0.05);
    const Results lm = get_long_memory();
    print("  ready after {:.1f} s", now() - t0);

    const CellStats s = fig_lstm_cell(lstm);
    print("  lstm_cell: f {:.2f} i {:.2f} o {:.2f} |g| {:.2f}; kept {:.2f} written {:.2f}; next {} {:.1%}", s.f, s.i,
          s.o, s.g, s.kept, s.written, repr(s.top), s.p);
    const GruStats g = fig_gru_cell(gru);
    print("  gru_cell: r {:.2f} z {:.2f}; next {} {:.1%}", g.r, g.z, repr(g.top), g.p);
    fig_gate_heatmap(lstm, text);
    fig_cell_vs_hidden(lstm, text);
    fig_gradient_flow(lm, rnn.model, lstm, text);
    fig_long_memory(lm);
    const auto count = [](const rnn::RNN& m) {
        i64 n = 0;
        for (const ArrD* a : m.w.all()) n += a->size();
        return n;
    };
    fig_training({{"RNN", RNN_COLOR, "-", rnn.losses, count(rnn.model)},
                  {"RNN (H=210)", "#bcbd22", "--", rnn210.losses, count(rnn210.model)},
                  {"GRU", GRU_COLOR, "-", gru.losses, n_params(gru.model)},
                  {"LSTM", LSTM_COLOR, "-", lstm.losses, n_params(lstm.model)}},
                 lstm.model.V);
    fig_forget_decay(lm);
    fig_param_counts(lstm.model.V, lstm.model.H);
    print("total time {:.1f} s", now() - t0);
}

}  // namespace
}  // namespace lstm

int main() { lstm::draw_all(); }
