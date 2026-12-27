/// Draw the pictures used in autograd/README.md (saved to autograd/images/).
///
/// Every figure teaches ONE idea, and every number in them is computed here by the engine (nothing
/// is made up). The figures `cost` and `memory` show measurements of this machine.
///
///     ./run autograd/make_figures        (a few seconds)
#include "autograd/cost_of_gradients.hpp"
#include "common/plot.hpp"
#include "common/text.hpp"

using namespace autograd;
using namespace lab::plot;
using T = Tensor<double>;

const std::string BLUE = "#1f5fbf", RED = "#c62828", BROWN = "#b35900", GREEN = "#267326", GREY = "#555555";
const std::string INPUT = "#d8ecff", PARAM = "#fff3d6", LOSS = "#ffd6d6", NOTE = "#f4f4f4", NOTE_EDGE = "#bbbbbb";

void save(Figure& fig, const std::string& name) { fig.save("autograd/images/" + name + ".svg"); }

void blank(Axes& ax, Point x, Point y) {
    ax.set_xlim(x.first, x.second);
    ax.set_ylim(y.first, y.second);
    ax.set_aspect_equal();
    ax.axis_off();
}
void note(Axes& ax, double x, double y, const std::string& text, double size = 12.5) {
    ax.text(x, y, text, ha("center"), va("center"), fontsize(size), bbox(NOTE, NOTE_EDGE, 0.5));
}

/// The example of the README, a = w * x, c = a + b, L = a * c, one pullback at a time.
struct Example {
    double w, x, b, a, c, L;                    // forward
    double dc, a_direct, a_through_c, da, db, dw;  // backward
    double dw_too_early;                        // if the pullback of a runs before the one of c
};
Example example() {
    const auto walk = [](bool patient) {
        const T w(ArrD::of({2}), true), x(ArrD::of({3})), b(ArrD::of({1}), true);
        const T a = w * x, c = a + b, L = a * c;
        const auto run = [](const T& t) { t.node()->pullback(t.grad()); };
        L.node()->add_grad(ArrD::of({1}));
        run(L);
        const double direct = a.grad()[0];
        run(patient ? c : a);
        run(patient ? a : c);
        return Example{w.item(), x.item(), b.item(), a.item(), c.item(), L.item(), c.grad()[0], direct, a.grad()[0] - direct, a.grad()[0], b.grad()[0], w.grad()[0], 0};
    };
    Example e = walk(true);
    e.dw_too_early = walk(false).dw;
    return e;
}

// ---------------------------------------------------------------- 1. the graph, forwards and backwards

void fig_graph() {
    const Example e = example();
    const Point w{0, 3.3}, x{0, 0.9}, b{4.6, -1.7}, a{4.6, 2.1}, c{9.2, 0.2}, L{13.6, 2.1};
    Figure fig(13, 10.4);
    const auto panels = fig.subplots(2, 1);
    for (int k = 0; k < 2; ++k) {
        Axes& ax = *panels[k];
        blank(ax, {-1.3, 15.2}, {-2.9, 4.4});
        const bool back = k == 1;
        const auto place = [&](Point p, const std::string& name, double v, const std::string& gradient, const std::string& face) {
            ax.box(p.first, p.second, 2.1, 1.05, f("{}\n= {:g}", name, v), fc(face), ec("black"), lw(1.8), fontsize(13), rounding(0.08));
            if (back) ax.text(p.first, p.second - 0.66, gradient, ha("center"), va("top"), fontsize(12.5), color(RED), bold());
        };
        // Arrows end at the borders of the boxes; the backward ones run a little beside them.
        const auto edge = [&](Point from, Point to, const std::string& label, Point at) {
            if (!back) {
                ax.arrow(from, to, color("black"), lw(1.8), shrink(0), ms(16));
            } else {
                ax.arrow(to, from, color(RED), lw(2.4), shrink(0), ms(18));
                ax.text(at.first, at.second, label, ha("center"), va("center"), fontsize(12.5), color(RED), bbox("white", "none", 0.12));
            }
        };
        edge({1.05, 3.2}, {3.5, 2.4}, f("{:g} × x = {:g}", e.da, e.dw), {2.75, 3.3});
        edge({5.65, 2.25}, {12.5, 2.25}, f("1 × c = {:g}", e.a_direct), {9.1, 2.62});
        edge({5.65, 1.75}, {8.1, 0.55}, f("{:g}", e.a_through_c), {7.05, 1.4});
        edge({5.65, -1.4}, {8.1, -0.15}, f("{:g}", e.db), {7.1, -0.95});
        edge({10.25, 0.55}, {12.5, 1.75}, f("1 × a = {:g}", e.dc), {11.75, 0.8});
        if (!back) edge({1.05, 1.0}, {3.5, 1.8}, "", {});
        else ax.text(2.35, 1.0, "x is data:\nno gradient", ha("center"), va("center"), fontsize(11), color(GREY));
        place(w, "w", e.w, f("∂L/∂w = {:g}", e.dw), PARAM);
        place(x, "x", e.x, "", INPUT);
        place(b, "b", e.b, f("∂L/∂b = {:g}", e.db), PARAM);
        place(a, "a = w · x", e.a, f("∂L/∂a = {:g} + {:g} = {:g}", e.a_direct, e.a_through_c, e.da), "white");
        place(c, "c = a + b", e.c, f("∂L/∂c = {:g}", e.dc), "white");
        place(L, "L = a · c", e.L, "∂L/∂L = 1", LOSS);
        ax.set_title(back ? "2. BACKWARD: every operation sends gradients to its inputs, from right to left" : "1. FORWARD: every operation computes its value and remembers where it came from", bold(), fontsize(14), color(back ? RED : BLUE));
    }
    fig.suptitle("A computation graph: the calculation draws it, the gradients walk back through it", bold(), fontsize(16));
    save(fig, "graph");
}

// ---------------------------------------------------------------- 2. a value used twice

void fig_used_twice() {
    const Example e = example();
    Figure fig(13.5, 6);
    const auto panels = fig.subplots(1, 2, {.width_ratios = {1.05, 1}});

    Axes& ax = *panels[0];
    blank(ax, {-0.4, 9.2}, {-2.5, 5.3});
    const auto box = [&](double x, double y, const std::string& s, const std::string& face) { ax.box(x, y, 1.9, 1.0, s, fc(face), ec("black"), lw(1.8), fontsize(13), rounding(0.08)); };
    ax.arrow({1.75, 2.75}, {7.05, 2.75}, color(BLUE), lw(3.2), shrink(0), ms(20));
    ax.arrow({1.75, 2.15}, {3.55, 0.6}, color(BROWN), lw(3.2), shrink(0), ms(20));
    ax.arrow({5.45, 0.6}, {7.1, 2.15}, color(BROWN), lw(3.2), shrink(0), ms(20));
    box(0.8, 2.5, f("a = {:g}", e.a), "white");
    box(4.5, 0.2, f("c = a + b\n= {:g}", e.c), "white");
    box(8.0, 2.5, f("L = a · c\n= {:g}", e.L), LOSS);
    ax.text(4.4, 3.05, f("directly: times c = {:g}", e.c), ha("center"), va("bottom"), fontsize(12.5), color(BLUE), bold());
    ax.text(4.5, -0.6, f("through c: times 1, then times a = {:g}", e.a), ha("center"), va("top"), fontsize(12.5), color(BROWN), bold());
    note(ax, 4.4, -1.95, f("∂L/∂a = {:g} + {:g} = {:g}", e.a_direct, e.a_through_c, e.da), 14);
    ax.set_title("a reaches L along two ways", bold(), fontsize(14));

    Axes& r = *panels[1];
    const double d = 0.8;  // the nudge, drawn large
    blank(r, {-1.6, 9.6}, {-1.7, 9.3});
    r.rect(0, 0, e.a, e.c, fc("#f7f7f7"), ec("black"), lw(1.8));
    r.rect(e.a, 0, d, e.c, fc("#cfe0f7"), ec(BLUE), lw(1.8));
    r.rect(0, e.c, e.a, d, fc("#ffe0c2"), ec(BROWN), lw(1.8));
    r.rect(e.a, e.c, d, d, fc("#eeeeee"), ec("#999999"), lw(1.2), ls("--"));
    r.text(e.a / 2, e.c / 2, f("area L = a · c = {:g}", e.L), ha("center"), va("center"), fontsize(13.5));
    r.text(e.a / 2, -0.25, f("a = {:g}", e.a), ha("center"), va("top"), fontsize(12.5));
    r.text(-0.25, e.c / 2, f("c = {:g}", e.c), ha("right"), va("center"), fontsize(12.5));
    r.text(e.a + d / 2, -0.25, "+δ", ha("center"), va("top"), fontsize(12.5), color(BLUE));
    r.text(-0.25, e.c + d / 2, "+δ", ha("right"), va("center"), fontsize(12.5), color(BROWN));
    r.text(e.a + d + 0.2, e.c / 2, f("c · δ\n= {:g}δ", e.c), ha("left"), va("center"), fontsize(13), color(BLUE), bold());
    r.text(e.a / 2, e.c + d + 0.15, f("a · δ = {:g}δ", e.a), ha("center"), va("bottom"), fontsize(13), color(BROWN), bold());
    r.text(e.a + d + 0.2, e.c + d / 2, "δ·δ: tiny", ha("left"), va("center"), fontsize(11.5), color(GREY));
    r.text(3.7, -1.35, f("δ = 0.01:  {:g} × {:g} = {:.4f},  up by {:.4f} ≈ {:g} × 0.01", e.a + 0.01, e.c + 0.01, (e.a + 0.01) * (e.c + 0.01), (e.a + 0.01) * (e.c + 0.01) - e.L, e.da), ha("center"), va("center"), fontsize(12));
    r.set_title("Nudge a by δ: both sides of the rectangle grow", bold(), fontsize(14));
    fig.suptitle("A value used twice: a nudge acts along both ways at once, so the gradients add up", bold(), fontsize(15.5));
    save(fig, "used_twice");
}

// ---------------------------------------------------------------- 3. why the reverse order works

void fig_order() {
    const Example e = example();
    const std::vector<std::string> names = {"w", "x", "b", "a", "c", "L"};
    const std::vector<std::pair<int, int>> uses = {{0, 3}, {1, 3}, {2, 4}, {3, 4}, {3, 5}, {4, 5}};  // input -> operation
    Figure fig(13, 8.2);
    Axes& ax = fig.axes();
    blank(ax, {-0.6, 15.6}, {-7.2, 3.6});
    const auto at = [](int i) { return 1.0 + 2.6 * i; };
    for (const auto& [from, to] : uses) {
        const bool from_a = from == 3;
        ax.arrow({at(from) + 0.12, 0.62}, {at(to) - 0.12, 0.62}, color(from_a ? BROWN : "#888888"), lw(from_a ? 2.8 : 1.8), shrink(0), curve(-0.42), ms(16));
    }
    for (int i = 0; i < 6; ++i) {
        ax.circle(at(i), 0, 0.58, fc(i == 1 ? INPUT : i < 3 ? PARAM : i == 5 ? LOSS : "white"), ec("black"), lw(1.8), zorder(3), no_clip());
        ax.text(at(i), 0, names[i], ha("center"), va("center"), fontsize(15), zorder(4));
        ax.text(at(i), -0.82, f("id {}", i + 1), ha("center"), va("top"), fontsize(11.5), color(GREY));
    }
    ax.arrow({14.4, -1.75}, {8.2, -1.75}, color(RED), lw(3), ms(22), shrink(0));
    ax.text(11.3, -1.95, "backward: L, then c, then a", ha("center"), va("top"), fontsize(13), color(RED), bold());
    ax.text(3.9, -1.75, "Creation order = topological order:\nevery arrow points to the right.", ha("center"), va("center"), fontsize(12.5));

    const auto card = [&](double x, const std::string& title, const std::string& edge, const std::string& face, const std::vector<std::string>& lines, const std::string& result) {
        ax.rect(x, -7.0, 7.3, 4.0, fc(face), ec(edge), lw(1.8), rounding(0.12), no_clip());
        ax.text(x + 3.65, -3.4, title, ha("center"), va("center"), fontsize(13.5), color(edge), bold());
        for (std::size_t i = 0; i < lines.size(); ++i) ax.text(x + 0.35, -4.15 - 0.62 * static_cast<double>(i), lines[i], ha("left"), va("center"), fontsize(12.5));
        ax.text(x + 3.65, -6.5, result, ha("center"), va("center"), fontsize(13.5), color(edge), bold());
    };
    card(0, "Right: L, c, a", GREEN, "#f3faf3", {f("L sends {:g} to a and {:g} to c", e.a_direct, e.dc), f("c sends {:g} to a: now {:g} + {:g} = {:g}", e.a_through_c, e.a_direct, e.a_through_c, e.da), f("a is complete and sends {:g} × {:g} to w", e.da, e.x)}, f("∂L/∂w = {:g}", e.dw));
    card(7.9, "Wrong: L, a, c", RED, "#fff6f6", {f("L sends {:g} to a and {:g} to c", e.a_direct, e.dc), f("a does not wait: it sends {:g} × {:g} to w", e.a_direct, e.x), f("c sends {:g} to a: too late, it stays there", e.a_through_c)}, f("∂L/∂w = {:g}, and no error message", e.dw_too_early));
    ax.set_title("Why going back in reverse order of creation is safe: a waits until everything that uses it has answered", bold(), fontsize(14.5));
    save(fig, "order");
}

// ---------------------------------------------------------------- 4. forward mode and reverse mode

/// A table of derivatives as a grid of cells, one row per output and one column per input.
const double CELL = 0.36;
void cells(Axes& ax, double x, double y, int rows, int cols, const std::string& face) {
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) ax.rect(x + c * CELL, y + (rows / 2.0 - r - 1) * CELL, CELL, CELL, fc(face), ec("#444444"), lw(1), no_clip());
}

void fig_modes() {
    const int n = 3, P = 8;  // the chain: 8 parameters -> 3 numbers h -> 3 numbers z -> 1 loss
    const std::string ROW = "#d3efd3", TABLE = "#f7d9d9";
    Figure fig(13, 8.6);
    Axes& ax = fig.axes();
    blank(ax, {-0.4, 17.4}, {-9.4, 2.3});
    const auto sign = [&](double x, double y, const std::string& t) { ax.text(x, y, t, ha("center"), va("center"), fontsize(18)); };
    /// A table with its left edge at x, a text under it; returns its right edge.
    const auto put = [&](double x, double y, int rows, int cols, const std::string& face, const std::string& under) {
        cells(ax, x, y, rows, cols, face);
        ax.text(x + cols * CELL / 2, y - rows * CELL / 2 - 0.22, under, ha("center"), va("top"), fontsize(11.5), color(GREY));
        return x + cols * CELL;
    };
    ax.text(8.5, 1.75, "The chain rule multiplies tables of derivatives. The result is the same from both ends:", ha("center"), va("center"), fontsize(13.5));
    put(1.7, 0, 1, n, LOSS, "how L changes\nwith z (1 × 3)");
    sign(3.65, 0, "·");
    put(4.5, 0, n, n, "#eeeeee", "how z changes\nwith h (3 × 3)");
    sign(6.45, 0, "·");
    put(7.3, 0, n, P, PARAM, f("how h changes with\n{} parameters (3 × {})", P, P));
    sign(11.0, 0, "=");
    put(12.0, 0, 1, P, ROW, f("how L changes with\neach parameter (1 × {})", P));

    const auto frame = [&](double y, const std::string& title, const std::string& c, const std::string& text) {
        ax.rect(-0.2, y - 1.55, 17.4, 3.2, fc("white"), ec(c), lw(1.8), rounding(0.12), no_clip());
        ax.text(0.15, y + 1.2, title, ha("left"), va("center"), fontsize(13.5), color(c), bold());
        ax.text(11.6, y - 0.1, text, ha("left"), va("center"), fontsize(12.5), linespacing(1.35));
    };
    frame(-3.9, "REVERSE MODE: start at the loss", GREEN, f("There is ONE loss, so there is ONE row\nto carry: one run back, for any number\nof parameters.\n{}·{} + {}·{} = {} multiplications here.", n, n, n, P, n * n + n * P));
    put(0.7, -3.9, 1, n, LOSS, "one row");
    sign(2.45, -3.9, "→");
    put(3.1, -3.9, 1, n, ROW, "one row");
    sign(4.85, -3.9, "→");
    put(5.5, -3.9, 1, P, ROW, "one row: done");
    frame(-7.7, "FORWARD MODE: start at the parameters", RED, f("One column per parameter: {} columns,\n{} runs. A million parameters are\na million runs.\n{}·{}·{} + {}·{} = {} multiplications here.", P, P, n, n, P, n, P, n * n * P + n * P));
    put(0.7, -7.7, n, P, PARAM, f("{} columns", P));
    sign(4.05, -7.7, "→");
    put(4.5, -7.7, n, P, TABLE, f("still {} columns", P));
    sign(7.85, -7.7, "→");
    put(8.3, -7.7, 1, P, ROW, "the same row");
    ax.set_title("Reverse mode carries one row back. Forward mode carries one column per parameter.", bold(), fontsize(15));
    save(fig, "modes");
}

// ---------------------------------------------------------------- 5. the measured cost of all derivatives

void fig_cost() {
    Vec P, one, reverse, forward;
    for (const i64 width : {4, 8, 16, 32, 64, 128, 256, 512, 1024}) {
        const ModeCost c = cost_of_modes(width);
        P.push_back(static_cast<double>(c.n_params));
        one.push_back(c.one_forward_run), reverse.push_back(c.reverse), forward.push_back(c.forward_mode);
    }
    Figure fig(11, 6.6);
    Axes& ax = fig.axes();
    for (const auto& [s, name] : std::vector<std::pair<double, std::string>>{{1, "1 second"}, {60, "1 minute"}, {3600, "1 hour"}}) {
        ax.axhline(s, color("#bbbbbb"), ls("--"), lw(1), zorder(1));
        ax.text(P[0] * 0.75, s * 1.25, name, ha("left"), va("bottom"), fontsize(10.5), color(GREY));
    }
    ax.plot(P, forward, "o-", color(RED), lw(3), ms(7), label("forward mode: one run per parameter"));
    ax.plot(P, reverse, "o-", color(GREEN), lw(3), ms(7), label("reverse mode: one run forward, one back"));
    ax.plot(P, one, "o--", color("#888888"), lw(2), ms(5), label("one forward run, no derivatives"));
    const auto last = P.size() - 1;
    ax.annotate(f("{:.1f} hours", forward[last] / 3600), {P[last], forward[last]}, {P[last] * 0.12, forward[last] * 2.2}, fontsize(12.5), color(RED));
    ax.annotate(f("{:.0f} ms = {:.1f} forward runs", reverse[last] * 1e3, reverse[last] / one[last]), {P[last], reverse[last]}, {P[last] * 0.035, reverse[last] * 22}, fontsize(12.5), color(GREEN));
    ax.set_xscale("log").set_yscale("log").set_xlim(P[0] * 0.7, P[last] * 1.7).set_ylim(3e-6, 2e5);
    ax.set_xlabel("number of parameters P").set_ylabel("time for all P derivatives (seconds)");
    ax.set_title("All derivatives of one loss: reverse mode costs a few runs, forward mode costs P runs", bold(), fontsize(14));
    ax.legend(loc("upper left"), fontsize(11), anchor(0.16, 0.99)).grid();
    save(fig, "cost");
}

// ---------------------------------------------------------------- 6 and 7. broadcasting, matmul

struct Highlight {
    int row = -1, col = -1;
    std::string face = "#ffe08a";
};
/// A matrix with its numbers; row and col together mark one cell, one of them a whole row or column.
void matrix(Axes& ax, const ArrD& M, double x, double y, const std::string& name, const Highlight& hl = {}, const std::string& face = "white") {
    const auto R = static_cast<int>(M.dim(0)), C = static_cast<int>(M.dim(1));
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < C; ++j) {
            const bool cell = hl.row >= 0 && hl.col >= 0;
            const bool on = cell ? i == hl.row && j == hl.col : i == hl.row || j == hl.col;
            ax.rect(x + j, y - i - 1, 1, 1, fc(on ? hl.face : face), ec("black"), lw(1.2), no_clip());
            ax.text(x + j + 0.5, y - i - 0.5, f("{:g}", M(i, j)), ha("center"), va("center"), fontsize(13.5));
        }
    ax.text(x + C / 2.0, y + 0.18, name, ha("center"), va("bottom"), fontsize(12), bold());
}

void fig_broadcasting() {
    const ArrD rows = ArrD::of({{1, 1}, {2, 2}, {3, 3}}), G = ArrD::of({{1, 2}, {3, 4}, {5, 6}});
    const T b(ArrD::of({10, 20}), true);
    const T Z = T(rows) + b;
    Z.backward(G);
    const ArrD copies = broadcast_to(b.value(), {3, 2}), b_row = b.value().reshape({1, 2}), db = b.grad().reshape({1, 2});
    Figure fig(13.5, 9);
    const auto panels = fig.subplots(2, 1);
    const auto sign = [](Axes& ax, double x, double y, const std::string& t) { ax.text(x, y, t, ha("center"), va("center"), fontsize(22)); };

    Axes& top = *panels[0];
    blank(top, {-0.4, 16.4}, {-1.3, 4.5});
    matrix(top, rows, 0.2, 3, "X W (3 examples)");
    sign(top, 3.0, 1.5, "+");
    matrix(top, b_row, 4.0, 2, "b (one row)", {}, PARAM);
    sign(top, 7.0, 1.5, "→");
    top.text(7.0, 2.1, "copy", ha("center"), va("bottom"), fontsize(13), color(BLUE), bold());
    matrix(top, copies, 8.0, 3, "b, used 3 times", {}, PARAM);
    sign(top, 11.0, 1.5, "=");
    matrix(top, Z.value(), 12.0, 3, "Z");
    top.text(8.2, -0.75, "The computer does not really copy b. It reads the same row three times.", ha("center"), va("center"), fontsize(12.5), color(GREY));
    top.set_title("FORWARD: b is one row, and every example uses it", bold(), fontsize(14), color(BLUE));

    Axes& low = *panels[1];
    blank(low, {-0.4, 16.4}, {-1.3, 4.5});
    matrix(low, G, 0.2, 3, "∂L/∂Z (arrives)", {-1, 0, "#ffd59e"});
    sign(low, 3.6, 1.5, "→");
    low.text(3.6, 2.1, "sum", ha("center"), va("bottom"), fontsize(13), color(RED), bold());
    matrix(low, db, 5.0, 2, "∂L/∂b (one row)", {0, 0, "#ffd59e"}, "#fff6f6");
    low.text(8.4, 1.5, f("three uses, three gradients, added up:\n{:g} + {:g} + {:g} = {:g}   and   {:g} + {:g} + {:g} = {:g}", G(0, 0), G(1, 0), G(2, 0), db(0, 0), G(0, 1), G(1, 1), G(2, 1), db(0, 1)), ha("left"), va("center"), fontsize(13.5), linespacing(1.5));
    low.text(8.2, -0.75, "The gradient always has the shape of the value: b is (2), so ∂L/∂b is (2), not (3, 2).", ha("center"), va("center"), fontsize(12.5), color(GREY));
    low.set_title("BACKWARD: the gradients of all copies are summed", bold(), fontsize(14), color(RED));
    fig.suptitle("Broadcasting: copied on the way forward, summed on the way back", bold(), fontsize(16));
    save(fig, "broadcasting");
}

void fig_matmul() {
    const T X(ArrD::of({{1, 2}, {3, 4}, {0, 1}}), true), W(ArrD::of({{1, 0}, {2, 1}}), true);
    const ArrD G = ArrD::of({{1, 0}, {0, 2}, {1, 1}});
    const T Y = matmul(X, W);
    Y.backward(G);
    const ArrD Xt = X.value().t(), Wt = W.value().t();
    Figure fig(13.5, 10.6);
    const auto panels = fig.subplots(3, 1);
    const auto sign = [](Axes& ax, double x, double y, const std::string& t) { ax.text(x, y, t, ha("center"), va("center"), fontsize(20)); };

    Axes& top = *panels[0];
    blank(top, {-0.4, 17}, {-1.0, 4.1});
    matrix(top, X.value(), 0.4, 3, "X (3, 2)");
    sign(top, 3.0, 1.5, "@");
    matrix(top, W.value(), 3.6, 2.5, "W (2, 2)", {0, 1, "#ffe08a"}, PARAM);
    sign(top, 6.2, 1.5, "=");
    matrix(top, Y.value(), 6.9, 3, "Y (3, 2)", {-1, 1, "#ffe08a"});
    top.text(9.8, 1.5, "One weight, W[0, 1], is used once per example:\nit changes the whole yellow column of Y,\neach time multiplied by X[n, 0].\nSo its gradient is a sum over the examples.", ha("left"), va("center"), fontsize(12.5), linespacing(1.4));
    top.set_title("FORWARD: Y = X W", bold(), fontsize(14), color(BLUE));

    Axes& mid = *panels[1];
    blank(mid, {-0.4, 17}, {-1.0, 4.1});
    matrix(mid, Xt, 0.4, 2.5, "Xᵀ (2, 3)", {0, -1, "#bfe3ff"});
    sign(mid, 4.0, 1.5, "@");
    matrix(mid, G, 4.6, 3, "G = ∂L/∂Y (3, 2)", {-1, 1, "#ffd59e"});
    sign(mid, 7.2, 1.5, "=");
    matrix(mid, W.grad(), 7.9, 2.5, "∂L/∂W (2, 2)", {0, 1, "#9be29b"});
    mid.text(10.9, 1.5, f("green = blue row · orange column\n{:g}·{:g} + {:g}·{:g} + {:g}·{:g} = {:g}", Xt(0, 0), G(0, 1), Xt(0, 1), G(1, 1), Xt(0, 2), G(2, 1), W.grad()(0, 1)), ha("left"), va("center"), fontsize(13), linespacing(1.5));
    mid.set_title("BACKWARD to W:  ∂L/∂W = Xᵀ G", bold(), fontsize(14), color(RED));

    Axes& low = *panels[2];
    blank(low, {-0.4, 17}, {-1.0, 4.1});
    matrix(low, G, 0.4, 3, "G (3, 2)", {2, -1, "#bfe3ff"});
    sign(low, 3.0, 1.5, "@");
    matrix(low, Wt, 3.6, 2.5, "Wᵀ (2, 2)", {-1, 1, "#ffd59e"});
    sign(low, 6.2, 1.5, "=");
    matrix(low, X.grad(), 6.9, 3, "∂L/∂X (3, 2)", {2, 1, "#9be29b"});
    low.text(9.9, 1.5, f("green = blue row · orange column\n{:g}·{:g} + {:g}·{:g} = {:g}", G(2, 0), Wt(0, 1), G(2, 1), Wt(1, 1), X.grad()(2, 1)), ha("left"), va("center"), fontsize(13), linespacing(1.5));
    low.set_title("BACKWARD to X:  ∂L/∂X = G Wᵀ", bold(), fontsize(14), color(RED));
    fig.suptitle("The pullback of a matrix product: two more matrix products", bold(), fontsize(16));
    save(fig, "matmul");
}

// ---------------------------------------------------------------- 8. memory during one training step

void fig_memory() {
    const DeepNet net;
    const StepCost graph = step_cost(net, 0), pieces = step_cost(net, 4), nothing = step_cost(net, 0, false);
    Figure fig(12, 6.4);
    Axes& ax = fig.axes();
    /// Draw one curve as steps; returns the moment of its highest point.
    const auto draw = [&](const StepCost& c, const std::string& colour, const std::string& name) {
        Vec x = {0}, y = {0};
        for (const auto& [seconds, mb] : c.curve) {
            x.push_back(seconds * 1e3), y.push_back(y.back());
            x.push_back(seconds * 1e3), y.push_back(mb);
        }
        ax.fill_between(x, y, 0.0, color(colour), alpha(0.12));
        ax.plot(x, y, color(colour), lw(2.4), label(f("{}: at most {:.0f} MB", name, c.peak)));
        return x[static_cast<std::size_t>(std::max_element(y.begin(), y.end()) - y.begin())];
    };
    const double turn = draw(graph, RED, "remember everything");
    draw(pieces, BLUE, "checkpoint in 4 pieces");
    draw(nothing, GREEN, "NoGrad, forward only");
    const double end = pieces.curve.back().first * 1e3, back = graph.curve.back().first * 1e3 - turn;
    ax.annotate("forward: every layer\nleaves its values behind", {turn * 0.62, graph.peak * 0.62}, {turn * 0.42, graph.peak * 1.1}, fontsize(11.5), color(RED));
    ax.annotate("backward: every pullback\nfrees what it has used", {turn + back * 0.36, graph.peak * 0.66}, {turn + back * 0.62, graph.peak * 0.93}, fontsize(11.5), color(RED));
    ax.annotate("compute one piece again,\nthen go back through it", {turn + (end - turn) * 0.86, pieces.peak * 0.82}, {turn + (end - turn) * 0.84, graph.peak * 0.6}, fontsize(11.5), color(BLUE));
    ax.set_xlabel("time in the training step (ms, one thread)").set_ylabel("memory in use (MB)");
    ax.set_xlim(0, end * 1.02).set_ylim(0, graph.peak * 1.28);
    ax.legend(loc("upper right"), fontsize(11.5)).grid();
    ax.set_title("What the graph keeps in memory: 16 layers, 256 wide, 1024 examples", bold(), fontsize(14));
    save(fig, "memory");
}

int main() {
    set_num_threads(1);  // see cost_of_gradients.hpp
    fig_graph();
    fig_used_twice();
    fig_order();
    fig_modes();
    fig_cost();
    fig_broadcasting();
    fig_matmul();
    fig_memory();
}
