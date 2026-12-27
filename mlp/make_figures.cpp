/// Draw the pictures used in mlp/README.md (saved to mlp/images/).
///
/// Every figure teaches ONE idea, and every number in them is computed here (nothing is made up).
///
///     ./run mlp/make_figures        (about 20 s)
#include <cmath>

#include "common/plot.hpp"
#include "mlp/mlp.hpp"

using namespace mlp;
using namespace lab::plot;

const std::vector<std::string> CLASS_COLORS = {"#1f77b4", "#ff7f0e", "#2ca02c"};
const std::string BLUE = "#1f5fbf", RED = "#c62828", BROWN = "#b35900";
const std::string INPUT = "#d8ecff", PARAM = "#fff3d6", OUTPUT = "#e7f7e7", NOTE = "#f4f4f4", NOTE_EDGE = "#bbbbbb";

void save(Figure& fig, const std::string& name) { fig.save("mlp/images/" + name + ".svg"); }

void blank(Axes& ax, Point x, Point y) {
    ax.set_xlim(x.first, x.second);
    ax.set_ylim(y.first, y.second);
    ax.set_aspect_equal();
    ax.axis_off();
}
void node(Axes& ax, Point at, const std::string& text, double r = 0.32, const std::string& face = "white", double size = 12) {
    ax.circle(at.first, at.second, r, fc(face), ec("black"), lw(1.8), zorder(2.2), no_clip());
    ax.text(at.first, at.second, text, ha("center"), va("center"), fontsize(size), zorder(4));
}

// ---------------------------------------------------------------- 1. one neuron

void fig_neuron() {
    const ArrD x = ArrD::of({1, 2, 3}), w = ArrD::of({0.5, 0.5, 0.5});
    const double b = 1.0, z = dot(x, w) + b, a = std::max(0.0, z);
    Figure fig(11, 5);
    Axes& ax = fig.axes();
    blank(ax, {-1.6, 10.2}, {-1.5, 3.3});
    const std::vector<std::string> names = {"sing", "dance", "act"};
    std::vector<std::string> terms;
    for (int k = 0; k < 3; ++k) {
        const double y = 2.4 - 1.4 * k;
        ax.arrow({0.32, y}, {3.65, 1 + (y - 1) * 0.25}, color("black"), shrink(0));
        node(ax, {0, y}, f("{:g}", x[k]), 0.32, INPUT);
        ax.text(-0.5, y, "x (" + names[k] + ")", ha("right"), va("center"), fontsize(11));
        ax.text(2.0, 1 + (y - 1) * 0.63, f("× w = {:g}", w[k]), ha("center"), va("center"), fontsize(11), color(BROWN), bbox("white", "none", 0.15));
        terms.push_back(f("{:g}·{:g}", x[k], w[k]));
    }
    node(ax, {4.2, 1}, "Σ + b", 0.55, PARAM);
    ax.text(4.2, 2.1, f("bias b = {:g}", b), ha("center"), fontsize(11), color(BROWN));
    ax.arrow({4.2, 1.95}, {4.2, 1.57}, color("black"), shrink(0));
    ax.arrow({4.75, 1}, {6.22, 1}, color("black"), shrink(0));
    ax.text(5.45, 1.15, f("z = {:g}", z), ha("center"), fontsize(12));
    ax.box(6.95, 1, 1.4, 0.9, "ReLU\nmax(0, z)", fc(OUTPUT), lw(1.8), fontsize(12));
    ax.arrow({7.65, 1}, {8.95, 1}, color("black"), shrink(0));
    node(ax, {9.3, 1}, f("{:g}", a), 0.32, OUTPUT);
    ax.text(9.3, 0.35, "output a", ha("center"), fontsize(11));
    ax.text(4.5, -1.2, f("z = {} + {:g} = {:g}        a = ReLU({:g}) = {:g}", join(terms, " + "), b, z, z, a), ha("center"), fontsize(12), bbox(NOTE, NOTE_EDGE, 0.5));
    ax.set_title("One neuron: multiply each input by its weight, add them up, add the bias, apply an activation", bold(), fontsize(13));
    save(fig, "neuron");
}

// ---------------------------------------------------------------- 2. a layer = matrix multiplication

struct Highlight {
    int row = -1, col = -1;
    std::string face = "#ffe08a";
};
void draw_matrix(Axes& ax, const ArrD& M, double x0, double y0, const std::vector<std::string>& rows, const std::vector<std::string>& cols, const std::string& name, const Highlight& hl) {
    const auto R = static_cast<int>(M.dim(0)), C = static_cast<int>(M.dim(1));
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < C; ++j) {
            const bool cell = hl.row >= 0 && hl.col >= 0;
            const bool on = cell ? i == hl.row && j == hl.col : i == hl.row || j == hl.col;
            ax.rect(x0 + j, y0 - i - 1, 1, 1, fc(on ? hl.face : "white"), ec("black"), lw(1.2), no_clip());
            ax.text(x0 + j + 0.5, y0 - i - 0.5, f("{:g}", M(i, j)), ha("center"), va("center"), fontsize(13));
        }
    for (int i = 0; i < R; ++i) ax.text(x0 - 0.12, y0 - i - 0.5, rows[i], ha("right"), va("center"), fontsize(11));
    for (int j = 0; j < C; ++j) ax.text(x0 + j + 0.5, y0 + 0.12, cols[j], ha("center"), va("bottom"), fontsize(10));
    ax.text(x0 + C / 2.0, y0 + 1.0, name, ha("center"), va("bottom"), fontsize(12.5), bold());
    ax.text(x0 + C / 2.0, y0 - R - 0.2, "shape " + shape_str(M.shape()), ha("center"), va("top"), fontsize(11), color("#555555"));
}

void fig_layer_matmul() {
    const ArrD X = ArrD::of({{1, 2, 3}, {4, 5, 6}}), W = ArrD::of({{1, 0.5}, {0, 0.5}, {-1, 0.5}}), b = ArrD::of({{0, 1}});
    const ArrD Z = matmul(X, W) + b;
    Figure fig(13, 6);
    Axes& ax = fig.axes();
    blank(ax, {-1.4, 15.2}, {-5.6, 2.6});
    draw_matrix(ax, X, 0, 0, {"Riya", "Arjun"}, {"sing", "dance", "act"}, "X  (inputs)\none ROW per example", {0, -1, "#bfe3ff"});
    ax.text(3.75, -1, "@", fontsize(24), ha("center"), va("center"));
    draw_matrix(ax, W, 5.4, 0.5, {"sing", "dance", "act"}, {"Judge\nA", "Judge\nB"}, "W  (weights)\none COLUMN per neuron", {-1, 1, "#ffd59e"});
    ax.text(8.0, -1, "+", fontsize(24), ha("center"), va("center"));
    draw_matrix(ax, b, 8.7, -0.5, {""}, {"A", "B"}, "b (bias)", {-1, 1, "#ffd59e"});
    ax.text(11.2, -1, "=", fontsize(24), ha("center"), va("center"));
    draw_matrix(ax, Z, 12.7, 0, {"Riya", "Arjun"}, {"Judge\nA", "Judge\nB"}, "Z  (outputs)\nexample × neuron", {0, 1, "#9be29b"});
    std::vector<std::string> terms;
    for (int k = 0; k < 3; ++k) terms.push_back(f("{:g}·{:g}", X(0, k), W(k, 1)));
    ax.text(7.0, -4.2, f("Green cell = blue ROW of X  ·  orange COLUMN of W  +  bias\n{} + {:g} = {:g}", join(terms, " + "), b(0, 1), Z(0, 1)), ha("center"), va("center"), fontsize(13), bbox(NOTE, NOTE_EDGE, 0.5));
    ax.text(7.0, -5.4, "(N, D_in) @ (D_in, D_out) → (N, D_out):   (2, 3) @ (3, 2) → (2, 2)   the inner sizes must match", ha("center"), va("center"), fontsize(12), color("#444444"));
    ax.set_title("A layer of neurons = one matrix multiplication (every example × every neuron at once)", bold(), fontsize(14));
    save(fig, "layer_matmul");
}

// ---------------------------------------------------------------- 3. forward and backward pass

void fig_network() {
    const std::vector<int> sizes = {2, 4, 3};
    const std::vector<double> xs = {0, 4, 8};
    Figure fig(12, 7);
    Axes& ax = fig.axes();
    blank(ax, {-1.4, 11.4}, {-4.7, 4.4});
    std::vector<std::vector<Point>> at;
    for (int l = 0; l < 3; ++l) {
        at.emplace_back();
        for (int i = 0; i < sizes[l]; ++i) at.back().push_back({xs[l], 0.7 * (sizes[l] - 1) - 1.4 * i});
    }
    for (int l = 0; l < 2; ++l)
        for (const Point& p : at[l])
            for (const Point& q : at[l + 1]) ax.plot({p.first, q.first}, {p.second, q.second}, color("#c8c8c8"), lw(1), zorder(1));
    const std::vector<std::string> fills = {INPUT, PARAM, OUTPUT}, under = {"input X\n(N, 2)", "hidden A1 = ReLU(Z1)\n(N, 4)", "logits Z2 → softmax\n(N, 3)"};
    const std::vector<std::vector<std::string>> names = {{"x1", "x2"}, {"h1", "h2", "h3", "h4"}, {"class 0", "class 1", "class 2"}};
    for (int l = 0; l < 3; ++l) {
        for (int i = 0; i < sizes[l]; ++i) node(ax, at[l][i], names[l][i], 0.46, fills[l], 9.5);
        ax.text(xs[l], -2.75, under[l], ha("center"), va("top"), fontsize(11));
    }
    ax.text(2, 2.65, "W1 (2, 4), b1 (4,)", ha("center"), fontsize(11), color(BROWN));
    ax.text(6, 2.65, "W2 (4, 3), b2 (3,)", ha("center"), fontsize(11), color(BROWN));
    ax.text(10.7, 0, "loss\nL", ha("center"), va("center"), fontsize(12), bold());
    ax.arrow({8.55, 0}, {10.2, 0}, color("black"));
    ax.arrow({-0.5, 3.5}, {10.8, 3.5}, color(BLUE), lw(3), ms(22));
    ax.text(5.1, 3.72, "FORWARD PASS: compute the prediction   X → Z1 = X·W1 + b1 → A1 = ReLU(Z1) → Z2 = A1·W2 + b2", ha("center"), va("bottom"), fontsize(10.5), color(BLUE), bold());
    ax.arrow({10.8, -3.95}, {-0.5, -3.95}, color(RED), lw(3), ms(22));
    ax.text(5.1, -4.15, "BACKWARD PASS (backprop): send the error back   dZ2 = p − y → dW2, dA1 → dZ1 → dW1", ha("center"), va("top"), fontsize(10.5), color(RED), bold());
    ax.set_title("A 2 → 4 → 3 network: data flows forward, gradients flow backward", bold(), fontsize(14));
    save(fig, "network");
}

// ---------------------------------------------------------------- 4. activations and their slopes

void fig_activations() {
    const Vec z = linspace(-6, 6, 400).vec();
    Figure fig(13, 7);
    const auto ax = fig.subplots(2, 3);
    const std::vector<std::string> names = {"sigmoid", "tanh", "relu"};
    for (int c = 0; c < 3; ++c) {
        const Activation& act = activation(names[c]);
        Vec a, d;
        for (const double v : z) a.push_back(act.value(v)), d.push_back(act.slope(v, a.back()));
        Axes &top = *ax[c], &low = *ax[3 + c];
        for (Axes* x : {&top, &low}) x->axhline(0, color("#999999"), lw(0.8), zorder(1)).axvline(0, color("#999999"), lw(0.8), zorder(1)).grid();
        top.plot(z, a, lw(3), color(BLUE)).set_title(names[c], bold());
        low.plot(z, d, lw(3), color(RED)).set_ylim(-0.1, 1.2).set_xlabel("z (weighted sum)");
        if (names[c] != "relu") {
            const double peak = names[c] == "sigmoid" ? 0.25 : 1.0;
            low.axvspan(3.5, 6, color("#ffcdd2"), alpha(0.5)).axvspan(-6, -3.5, color("#ffcdd2"), alpha(0.5));
            low.text(-4.75, 0.6, "slope ≈ 0\n(saturated:\nlearning\nstalls)", ha("center"), va("center"), fontsize(9), color("#8e0000"));
            low.text(4.75, 0.6, "slope ≈ 0", ha("center"), va("center"), fontsize(9), color("#8e0000"));
            low.annotate(f("max slope {:g}", peak), {0, peak}, {1.9, peak < 1 ? 0.5 : 1.12}, fontsize(10));
        } else {
            low.axvspan(-6, 0, color("#ffcdd2"), alpha(0.5));
            low.text(-3, 0.5, "slope = 0\n(neuron 'dead'\nif stuck here)", ha("center"), va("center"), fontsize(9), color("#8e0000"));
            low.text(3, 0.72, "slope = 1\n(gradient passes\nthrough fully)", ha("center"), va("center"), fontsize(9));
        }
    }
    ax[0]->set_ylabel("activation f(z)", color(BLUE));
    ax[3]->set_ylabel("slope f'(z)\n(used in backprop)", color(RED));
    fig.suptitle("Activation functions (top) and their slopes (bottom). Slope ≈ 0 means almost no gradient flows back.", bold(), fontsize(14));
    save(fig, "activations");
}

// ---------------------------------------------------------------- 5. hidden layers + non-linearity

/// The class the model predicts at every point of the square, with the data on top.
void boundary(Axes& ax, const MLP& model, const Data& d, const std::string& name) {
    const int G = 230;
    const ArrD g = linspace(-1.15, 1.15, G);
    ArrD points({G * G, 2});
    for (int r = 0; r < G; ++r)
        for (int c = 0; c < G; ++c) points(r * G + c, 0) = g[c], points(r * G + c, 1) = g[G - 1 - r];
    add_cmap("regions", {"#cfe3f5", "#ffe0c2", "#d3efd3"}, true);
    ax.imshow(model.predict(points).as<double>().reshape({G, G}), cmap("regions"), vmin(0), vmax(2), extent(-1.15, 1.15, -1.15, 1.15));
    for (int c = 0; c < 3; ++c) {
        Vec x, y;
        for (i64 i = 0; i < d.y.size(); ++i)
            if (d.y[i] == c) x.push_back(d.X(i, 0)), y.push_back(d.X(i, 1));
        ax.scatter(x, y, ms(4.5), color(CLASS_COLORS[c]), ec("black"), lw(0.4));
    }
    ax.set_title(name, fontsize(12));
    ax.set_xticks({}).set_yticks({});
}

void fig_why_nonlinearity() {
    const Data d = make_spiral();
    const auto [tr, val] = train_val_split(d);
    struct Case {
        std::string title;
        std::vector<i64> sizes;
        std::string act;
    };
    const std::vector<Case> cases = {{"No hidden layer (linear model)", {2, 3}, "relu"}, {"Hidden layer, NO activation\n(linear layers stacked)", {2, 64, 3}, "linear"}, {"Hidden layer + ReLU (MLP)", {2, 64, 3}, "relu"}};
    Figure fig(14, 5.4);
    const auto ax = fig.subplots(1, 3);
    for (int k = 0; k < 3; ++k) {
        MLP m(cases[k].sizes, cases[k].act);
        train(m, tr, val, {.lr = cases[k].act == "relu" ? 0.5 : 0.1, .verbose = false});
        boundary(*ax[k], m, d, f("{}\nvalidation accuracy {:.0%}", cases[k].title, accuracy(m, val)));
    }
    fig.suptitle("Spirals can't be split by straight lines. Only the non-linearity (ReLU) lets the network bend its boundaries.", bold(), fontsize(14));
    save(fig, "why_nonlinearity");
}

// ---------------------------------------------------------------- 6. gradient descent

void fig_gradient_descent() {
    // A simple bowl-shaped loss: steep in w2, shallow in w1.
    const auto loss = [](double w1, double w2) { return 0.5 * (w1 * w1 + 10 * w2 * w2); };
    const ArrD g1 = linspace(-5, 5, 120), g2 = linspace(-3, 3, 100);
    ArrD z({100, 120});
    for (int r = 0; r < 100; ++r)
        for (int c = 0; c < 120; ++c) z(r, c) = loss(g1[c], g2[r]);
    const std::vector<std::pair<double, std::string>> settings = {{0.02, "lr = 0.02: too small\n(barely moves)"}, {0.15, "lr = 0.15: good\n(reaches the bottom)"}, {0.205, "lr = 0.205: too big\n(bounces and blows up)"}};
    Figure fig(15, 5.2);
    const auto axes = fig.subplots(1, 3);
    for (int k = 0; k < 3; ++k) {
        Axes& ax = *axes[k];
        const double rate = settings[k].first;
        ax.contour(g1.vec(), g2.vec(), z, levels(geomspace(0.05, 60, 14).vec()), cmap("viridis"), vmin(0), vmax(60), lw(1));
        double w1 = -4.5, w2 = 1.2;
        Vec x = {w1}, y = {w2};
        for (int i = 0; i < 25; ++i) {
            w1 -= rate * w1, w2 -= rate * 10 * w2;
            x.push_back(w1), y.push_back(w2);
        }
        ax.plot(x, y, "o-", color(RED), ms(4), lw(1.5));
        ax.plot({x[0]}, {y[0]}, "s", color("black"), ms(8));
        ax.plot({0}, {0}, "*", color("gold"), mec("black"), ms(16));
        ax.set_xlim(-5, 5).set_ylim(-3, 3).set_xlabel("weight w1").set_ylabel("weight w2");
        ax.set_title(f("{}\nloss after 25 steps: {:.3g}", settings[k].second, loss(w1, w2)), fontsize(12));
    }
    fig.suptitle("Gradient descent: each step moves the weights downhill (w = w − lr·gradient). ■ = start, ★ = lowest loss", bold(), fontsize(14));
    save(fig, "gradient_descent");
}

// ---------------------------------------------------------------- 7. backprop on a graph

/// Same numbers as backprop_by_hand.cpp.
void fig_backprop_graph() {
    const double x1 = 1, x2 = -2, y = 0.5, w1 = 0.3, w2 = -0.1, b1 = 0, w3 = 0.8, b2 = 0.1;
    const double z1 = w1 * x1 + w2 * x2 + b1, h = std::tanh(z1), yhat = w3 * h + b2, L = 0.5 * (yhat - y) * (yhat - y);
    const double d_yhat = yhat - y, d_h = d_yhat * w3, d_z1 = d_h * (1 - h * h);
    const Dict<std::string, double> value = {{"w1", w1}, {"w2", w2}, {"b1", b1}, {"w3", w3}, {"b2", b2}};
    const Dict<std::string, double> grad = {{"w1", d_z1 * x1}, {"w2", d_z1 * x2}, {"b1", d_z1}, {"w3", d_yhat * h}, {"b2", d_yhat}};

    Figure fig(16, 19);
    const auto axes = fig.subplots(3, 1, {.height_ratios = {8, 7.2, 5}});
    fig.suptitle("Backpropagation by hand: follow the values, then the gradients", bold(), fontsize(21));

    Axes& ax = *axes[0];
    blank(ax, {-1.2, 15.2}, {-5.0, 4.9});
    const auto place = [&](Point at, const std::string& name, double v, std::optional<double> g, const std::string& face, double w) {
        ax.box(at.first, at.second, w, 1.0, f("{}\n= {:.4g}", name, v), fc(face), ec("black"), lw(1.8), fontsize(12), rounding(0.08));
        if (g) ax.text(at.first, at.second - 0.62, f("∂L/∂{} = {:.4f}", split(name)[0], *g), ha("center"), va("top"), fontsize(11), color(RED), bold());
    };
    const std::vector<std::tuple<std::string, double, double>> left = {{"w1", 4.2, w1}, {"x1", 2.4, x1}, {"w2", 0.6, w2}, {"x2", -1.2, x2}, {"b1", -3.0, b1}};
    for (const auto& [name, at, v] : left) ax.arrow({0.75, at}, {2.95, 0.6 + (at - 0.6) * 0.1}, color("black"), lw(1.5), shrink(0));
    for (const auto& [name, at, v] : left) place({0, at}, name, v, grad.contains(name) ? std::optional(grad.at(name)) : std::nullopt, name[0] == 'x' ? INPUT : PARAM, 1.5);
    const std::vector<std::pair<Point, Point>> arrows = {{{5.95, 0.6}, {6.8, 0.6}}, {{9.0, 0.6}, {9.95, 0.6}}, {{8.65, 3.0}, {10.3, 1.1}}, {{8.65, -2.0}, {10.3, 0.1}}, {{12.25, 0.6}, {12.95, 0.6}}};
    for (const auto& [a, b] : arrows) ax.arrow(a, b, color("black"), lw(1.5), shrink(0));
    place({4.45, 0.6}, "z1 = w1·x1 + w2·x2 + b1", z1, d_z1, "white", 3.0);
    place({7.9, 0.6}, "h = tanh(z1)", h, d_h, "white", 2.2);
    place({7.9, 3.0}, "w3", w3, grad.at("w3"), PARAM, 1.5);
    place({7.9, -2.0}, "b2", b2, grad.at("b2"), PARAM, 1.5);
    place({11.1, 0.6}, "ŷ = w3·h + b2", yhat, d_yhat, "white", 2.3);
    place({14.0, 0.6}, "L = ½(ŷ − y)²", L, std::nullopt, "#ffd6d6", 2.1);
    ax.text(14.0, -0.05, f("target y = {:g}", y), ha("center"), va("top"), fontsize(11));
    ax.text(7.0, -4.5, "Black: forward calculations.  Red: dL/d(value), the sensitivity of the loss to that value.\nBlue boxes: fixed inputs.  Yellow boxes: learnable parameters.  White boxes: calculated values.", ha("center"),
            va("center"), fontsize(12), bbox(NOTE, NOTE_EDGE, 0.5));
    ax.set_title("1. FORWARD: compute left to right, using the current weights and biases", bold(), fontsize(14), color("#1565c0"));

    Axes& back = *axes[1];
    back.set_xlim(0, 1).set_ylim(0, 1).axis_off();
    back.set_title("2. BACKWARD: start at the loss on the RIGHT, then follow the red arrows LEFT", bold(), fontsize(14), color(RED));
    const std::vector<std::pair<std::string, std::string>> cards = {
        {"D. Reach the input weights", f("z1 = w1*x1 + w2*x2 + b1\n\nLocal derivatives:\ndz1/dw1 = x1 = {:g}\ndz1/dw2 = x2 = {:g}\ndz1/db1 = 1\n\nIncoming gradient: dL/dz1\n= {:.6f}\n\ndL/dw1 = dL/dz1 * {:g}\n       = {:.6f}\n"
                                         "dL/dw2 = dL/dz1 * ({:g})\n       = {:.6f}\ndL/db1 = {:.6f}", x1, x2, d_z1, x1, grad.at("w1"), x2, grad.at("w2"), grad.at("b1"))},
        {"C. Pass through tanh", f("h = tanh(z1)\n\nLocal derivative:\ndh/dz1 = 1 - h*h\n       = {:.6f}\n\nIncoming gradient: dL/dh\n= {:.6f}\n\ndL/dz1 = dL/dh * dh/dz1\n       = {:.6f}\n         * {:.6f}\n       = {:.6f}\n\nPass this to w1, w2, b1.", 1 - h * h,
                                   d_h, d_h, 1 - h * h, d_z1)},
        {"B. Split at the output", f("yhat = w3*h + b2\n\nLocal derivatives:\ndyhat/dw3 = h = {:.6f}\ndyhat/db2 = 1\ndyhat/dh  = w3 = {:g}\n\nIncoming gradient: dL/dyhat\n= {:.6f}\n\ndL/dw3 = dL/dyhat * h\n       = {:.6f}\ndL/db2 = {:.6f}\n"
                                     "dL/dh  = dL/dyhat * w3\n       = {:.6f}", h, w3, d_yhat, grad.at("w3"), grad.at("b2"), d_h)},
        {"A. Start at the loss", f("L = 0.5 * (yhat - y)^2\n\nStart with dL/dL = 1.\n\nLocal derivative:\ndL/dyhat = yhat - y\n         = {:.6f}\n           - {:g}\n         = {:.6f}\n\nNegative: raising yhat\nslightly lowers the loss.\n\nSend this gradient to\nthe output calculation.",
                                   yhat, y, d_yhat)}};
    for (int k = 0; k < 4; ++k) {
        const double c = 0.1325 + 0.245 * k;
        back.rect(c - 0.117, 0.07, 0.234, 0.79, fc("#fff8f8"), ec(RED), lw(1.5), rounding(0.006), no_clip());
        back.text(c, 0.91, cards[k].first, ha("center"), va("center"), fontsize(13), color(RED), bold());
        back.text(c - 0.104, 0.83, cards[k].second, va("top"), fontsize(11.5), mono(), linespacing(1.62));
        if (k < 3) back.arrow({c + 0.19, 0.975}, {c + 0.055, 0.975}, color(RED), lw(2.5), ms(18));
    }
    back.text(0.5, 0, "CHAIN RULE: gradient arriving from the loss  ×  local derivative  =  gradient passed to an earlier value", ha("center"), va("center"), fontsize(12.5), bold());

    const double rate = 0.5;
    Axes& up = *axes[2];
    up.set_xlim(0, 1).set_ylim(0, 1).axis_off();
    up.set_title(f("3. OPTIMIZER: only now update parameters, using learning rate {:g}", rate), bold(), fontsize(14), color("#267326"));
    up.text(0.5, 0.96, "new parameter = old parameter - learning rate * gradient", ha("center"), va("center"), fontsize(13), mono());
    std::vector<std::vector<std::string>> rows = {{"Parameter", "Old value", "dL/d(parameter)", "New value", "Direction"}};
    Dict<std::string, double> updated;
    for (const auto& [name, v] : value) {
        updated[name] = v - rate * grad.at(name);
        rows.push_back({name, f("{:.6f}", v), f("{:+.6f}", grad.at(name)), f("{:.6f}", updated[name]), grad.at(name) < 0 ? "increase" : "decrease"});
    }
    for (std::size_t r = 0; r < rows.size(); ++r)
        for (int c = 0; c < 5; ++c) {
            const double x = 0.06 + 0.176 * c, t = 0.89 - 0.0867 * static_cast<double>(r);
            up.rect(x, t - 0.0867, 0.176, 0.0867, fc(r == 0 ? OUTPUT : "#fafafa"), ec("#cccccc"), lw(1), no_clip());
            if (r == 0) up.text(x + 0.088, t - 0.0433, rows[r][c], ha("center"), va("center"), fontsize(12), bold());
            else up.text(x + 0.088, t - 0.0433, rows[r][c], ha("center"), va("center"), fontsize(12));
        }
    const double new_z1 = updated["w1"] * x1 + updated["w2"] * x2 + updated["b1"], new_yhat = updated["w3"] * std::tanh(new_z1) + updated["b2"];
    up.text(0.5, 0.25, "Do NOT update h or z1 directly: they are computed values, not learnable parameters.\nTheir gradients carry the chain rule backward to the weights and biases that produced them.", ha("center"), va("center"), fontsize(13));
    up.text(0.5, 0.08, f("Next forward pass: prediction {:.6f} -> {:.6f} (target {:g})\nLoss {:.7f} -> {:.7f}: smaller is better.", yhat, new_yhat, y, L, 0.5 * (new_yhat - y) * (new_yhat - y)), ha("center"), va("center"), fontsize(13), color("#267326"),
            bold());
    save(fig, "backprop_graph");
}

// ---------------------------------------------------------------- 8. overfitting

void fig_overfitting() {
    const Data d = make_spiral(200, 3, 0.6, 1);
    const std::vector<i64> perm = Generator(0).permutation(d.y.size());
    const Data tr = pick_rows(d, {perm.begin(), perm.begin() + 60}), val = pick_rows(d, {perm.end() - 300, perm.end()});
    MLP plain({2, 256, 256, 3}), decayed({2, 256, 256, 3});
    const auto h = train(plain, tr, val, {.lr = 0.1, .epochs = 2000, .batch_size = 60, .reg = 0.0, .verbose = false});
    const auto h2 = train(decayed, tr, val, {.lr = 0.1, .epochs = 2000, .batch_size = 60, .reg = 1e-2, .verbose = false});

    Figure fig(16, 5.6);
    const auto axes = fig.subplots(1, 3);
    Axes& ax = *axes[0];
    Vec ep, a, b;
    for (const Epoch& e : h) ep.push_back(e.epoch), a.push_back(e.train_loss), b.push_back(e.val_loss);
    const Epoch& best = *std::min_element(h.begin(), h.end(), [](const Epoch& p, const Epoch& q) { return p.val_loss < q.val_loss; });
    ax.plot(ep, a, lw(2.5), label("training loss")).plot(ep, b, lw(2.5), label("validation loss (new data)"));
    ax.axvline(best.epoch, color("black"), ls("--"), lw(1));
    ax.annotate(f("best val loss {:.2f}\n(epoch {}):\nstop here", best.val_loss, best.epoch), {static_cast<double>(best.epoch), best.val_loss}, {700, 0.27}, fontsize(10));
    ax.annotate(f("memorizing:\nval loss climbs to {:.2f}", h.back().val_loss), {2000, h.back().val_loss}, {1250, 1.08}, fontsize(10));
    ax.set_xlabel("epoch").set_ylabel("loss").set_ylim(0, 1.2).legend(loc("center right")).grid();
    ax.set_title("No regularization: train ↓ but val ↑", fontsize(12));
    boundary(*axes[1], plain, tr, f("No regularization\ntrain acc {:.0%}, val loss {:.2f}", h.back().train_acc, h.back().val_loss));
    boundary(*axes[2], decayed, tr, f("L2 regularization (reg = 0.01)\ntrain acc {:.0%}, val loss {:.2f}", h2.back().train_acc, h2.back().val_loss));
    axes[1]->set_xlabel("boundary twists around individual\nnoisy points = memorized noise", color("#8e0000"), fontsize(10));
    axes[2]->set_xlabel("simpler, smoother boundary\n= better on new data", color("#1b5e20"), fontsize(10));
    fig.suptitle("Overfitting: 60 noisy training points, a 67k-parameter network (dots = the training points)", bold(), fontsize(14));
    save(fig, "overfitting");
}

int main() {
    fig_neuron();
    fig_layer_matmul();
    fig_network();
    fig_activations();
    fig_why_nonlinearity();
    fig_gradient_descent();
    fig_backprop_graph();
    fig_overfitting();
}
