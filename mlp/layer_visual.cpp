/// See one layer of neurons computed step by step, as pictures in your terminal.
///
/// Story (the "talent show" analogy):
///   - EXAMPLES (rows of X) = contestants. Each has 3 FEATURES: sing, dance, act.
///   - NEURONS (columns of W) = judges. Each judge has their own opinion of how much each skill
///     matters (weights) and a mood (bias).
///   - Z = the scoreboard: one score per contestant (row) per judge (column).
///
///     ./run mlp/layer_visual        (press Enter to go to the next step)
#include "common/nd.hpp"
#include "common/term.hpp"
#include "common/text.hpp"

using namespace lab;

const std::vector<std::string> FEATURES = {"sing", "dance", "act"}, EXAMPLES = {"Riya", "Arjun"}, NEURONS = {"Judge A", "Judge B"};

std::string row_color(std::string_view s) { return ansi("36;1", s); }     // examples / rows
std::string column_color(std::string_view s) { return ansi("33;1", s); }  // neurons / columns
std::string result_color(std::string_view s) { return ansi("32;1", s); }

std::string n(double v) { return f("{:g}", v); }
/// Number for use inside a sum: negatives go in parentheses.
std::string p(double v) { return v < 0 ? "(" + n(v) + ")" : n(v); }

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 70) + "\n");
}

/// Print a labelled matrix, highlighting one row (cyan) and one column (yellow).
void show(const ArrD& M, const std::vector<std::string>& rows, const std::vector<std::string>& cols, int hl_row = -1, int hl_col = -1) {
    out("{}", repeat(" ", 10));
    for (std::size_t j = 0; j < cols.size(); ++j) {
        const std::string c = f("{:>8}", cols[j]);
        out("{}", static_cast<int>(j) == hl_col ? column_color(c) : c);
    }
    print();
    for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
        const std::string name = f("{:>8}", rows[i]);
        out("{}  ", i == hl_row ? row_color(name) : name);
        for (int j = 0; j < static_cast<int>(cols.size()); ++j) {
            const std::string s = f("{:>8}", n(M(i, j)));
            out("{}", i == hl_row && j == hl_col ? result_color(s) : i == hl_row ? row_color(s) : j == hl_col ? column_color(s) : s);
        }
        print();
    }
}

int main() {
    const ArrD X = ArrD::of({{1, 2, 3},         // Riya's skills
                             {4, 5, 6}});       // Arjun's skills
    const ArrD W = ArrD::of({{1.0, 0.5},        // how much each judge values "sing"
                             {0.0, 0.5},        // ... "dance"
                             {-1.0, 0.5}});     // ... "act"
    const ArrD b = ArrD::of({0.0, 1.0});        // Judge A is neutral, Judge B is generous (+1)

    print("STEP 1: the inputs X. One ROW per example (contestant), one COLUMN per feature.\n");
    show(X, EXAMPLES, FEATURES);
    print("\n  X has shape (N, D_in) = {}: {} examples, {} features each.", shape_str(X.shape()), X.dim(0), X.dim(1));
    next_step();

    print("STEP 2: ONE neuron = one judge. It multiplies each feature by its own weight,");
    print("adds them up, then adds its bias.\n");
    const ArrD x = X.row(0), w = W.col(0);
    const double z = dot(x, w) + b[0];
    print("  {}'s skills       {}'s weights", row_color("Riya"), column_color("Judge A"));
    const std::vector<std::string> ends = {"──┐", f("──┼──▶ sum + bias({}) ──▶ {}", n(b[0]), result_color(n(z))), "──┘"};
    std::vector<std::string> products;
    for (int k = 0; k < 3; ++k) {
        print("   {:>5} = {}  ──── × {} ──{}", FEATURES[k], row_color(f("{:>3}", n(x[k]))), column_color(f("{:>4}", n(w[k]))), ends[k]);
        products.push_back(n(x[k]) + "·" + p(w[k]));
    }
    print("\n  {} + {} = {}", join(products, " + "), n(b[0]), result_color(n(z)));
    print("\n  Judge A likes singing (+1), ignores dancing (0), dislikes acting (-1).");
    next_step();

    print("STEP 3: a LAYER = several judges. Stand each judge's weights up as a COLUMN,");
    print("put the columns side by side, and that grid is the weight matrix W.\n");
    print("   {}   {}            W  (one column per neuron)", column_color("Judge A"), column_color("Judge B"));
    for (int i = 0; i < 3; ++i) {
        const std::string a = n(W(i, 0)), c = n(W(i, 1));
        print("    [{:>4} ]    [{:>4} ]    {}    {:>5} │ {:>4}  {:>4} │", a, c, i == 1 ? "──▶" : "   ", FEATURES[i], a, c);
    }
    print("\n  W has shape (D_in, D_out) = {}: one ROW per feature, one COLUMN per neuron.", shape_str(W.shape()));
    print("  b = {}: one bias per neuron.", b);
    next_step();

    print("STEP 4: fill the scoreboard. Every cell = (a ROW of X) · (a COLUMN of W) + bias.\n");
    ArrD Z({2, 2});
    const auto cells = [](const ArrD& v) {
        std::vector<std::string> s;
        for (const double e : v) s.push_back(f("{:>3}", n(e)));
        return "[" + join(s, "  ") + " ]";
    };
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            Z(i, j) = dot(X.row(i), W.col(j)) + b[j];
            print("  {} × {}:\n", row_color(EXAMPLES[i]), column_color(NEURONS[j]));
            print("     row of X    {}", row_color(cells(X.row(i))));
            print("     column of W {}", column_color(cells(W.col(j))));
            print("{}↓    ↓    ↓   multiply pairs, add up, add bias", repeat(" ", 20));
            std::vector<std::string> terms;
            for (int k = 0; k < 3; ++k) terms.push_back(p(X(i, k) * W(k, j)));
            print("     {} + {} = {}\n", join(terms, " + "), n(b[j]), result_color(n(Z(i, j))));
            print("  scoreboard Z so far:");
            show(Z, EXAMPLES, NEURONS, i, j);
            next_step();
        }

    print("STEP 5: the whole scoreboard in ONE line of code:  Z = matmul(X, W) + b\n");
    const ArrD Z_all = matmul(X, W) + b;
    if (!allclose(Z, Z_all)) return 1;
    print("   X {}        @      W {}      +  b {}   =   Z {}", shape_str(X.shape()), shape_str(W.shape()), shape_str(b.shape()), shape_str(Z_all.shape()));
    print("   {} × features     features × {}              {} × {}", row_color("examples"), column_color("neurons"), row_color("examples"), column_color("neurons"));
    print("\n   The two inner numbers must match: X has {} features per example, W has {} weights", X.dim(1), W.dim(0));
    print("   per neuron (every judge needs exactly one weight per skill).\n");
    show(Z_all, EXAMPLES, NEURONS);
    print("\n  {}. matmul() does the same sums, only in an order that is much faster.", result_color("Same numbers as the cell-by-cell loop"));
    next_step();

    print("STEP 6: activation. Apply relu = max(0, z) to EVERY cell separately.\n");
    const ArrD A = maximum(Z_all, 0.0);
    print("        Z                         A = relu(Z)");
    for (int i = 0; i < 2; ++i) {
        std::string z_row, a_row;
        for (int j = 0; j < 2; ++j) z_row += f("{:>6}", n(Z_all(i, j))), a_row += f("{:>6}", n(A(i, j)));
        print("  {:>6} {}     ──▶     {:>6} {}", EXAMPLES[i], z_row, EXAMPLES[i], a_row);
    }
    print("\n  A has the same shape {}. A becomes the input X of the NEXT layer:", shape_str(A.shape()));
    print("  its 2 columns (Judge A, Judge B) are the next layer's 2 features.");
    print("\nThat's a whole layer: matrix multiply, add bias, apply activation. Stack these = an MLP.");
}
