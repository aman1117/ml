/// See a computation graph being built, then watch the gradients walk back through it, one
/// pullback at a time. Everything on the screen is read from the engine's own nodes.
///
///     a = w * x        w = 2 and b = 1 are parameters, x = 3 is data
///     c = a + b
///     L = a * c        a is used twice: by c and by L
///
/// What to watch: gradients flow against the arrows, the two gradients that reach a add up, and
/// a passes its gradient on only after both have arrived.
///
///     ./run autograd/graph_visual        (press Enter to go to the next step)
#include "autograd/tensor.hpp"
#include "common/term.hpp"
#include "common/text.hpp"

using namespace lab;
using T = Tensor<double>;

std::string n(double v) { return f("{:g}", v); }
std::string value(double v) { return ansi("36;1", n(v)); }  // cyan: computed forwards
std::string grad(double v) { return ansi("31;1", n(v)); }   // red: computed backwards

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 78) + "\n");
}

/// The tensors of the example under the names we show, in the order of creation.
struct Named {
    std::string name;
    T t;
};
using Graph = std::vector<Named>;

Graph build() {
    const T w(ArrD::of({2}), true);  // true: we want dL/dw
    const T x(ArrD::of({3}));        // data: no gradient needed
    const T b(ArrD::of({1}), true);
    const T a = w * x;
    const T c = a + b;
    const T L = a * c;
    return {{"w", w}, {"x", x}, {"b", b}, {"a", a}, {"c", c}, {"L", L}};
}
const T& at(const Graph& g, const std::string& name) {
    for (const Named& v : g) if (v.name == name) return v.t;
    throw std::out_of_range(name);
}
std::string name_of(const Graph& g, const Node<double>* node) {
    for (const Named& v : g) if (v.t.node().get() == node) return v.name;
    return "?";
}

/// One line per node: what the engine knows about it right now.
void table(const Graph& g, std::size_t rows = 99) {
    print("   id  name  operation  parents  value  gradient so far");
    for (std::size_t i = 0; i < std::min(rows, g.size()); ++i) {
        const T& t = g[i].t;
        std::vector<std::string> parents;
        for (const auto& p : t.node()->parents) parents.push_back(name_of(g, p.get()));
        const std::string so_far = !t.needs_grad() ? "(data: not needed)" : t.has_grad() ? grad(t.grad()[0]) : "-";
        print("  {:>3}  {:4}  {:9}  {:7}  {:>5}  {}", t.node()->id, g[i].name, t.node()->op, join(parents, ", "), n(t.item()), so_far);
    }
}

void picture(const Graph& g) {
    const auto v = [&](const char* name) { return n(at(g, name).item()); };
    print("   w = {} ──┐", v("w"));
    print("           ├─( * )── a = {} ──┬───────────────────┐", v("a"));
    print("   x = {} ──┘                 │                   ├─( * )── L = {}", v("x"), v("L"));
    print("                             └─┐                 │");
    print("                               ├─( + )── c = {} ──┘", v("c"));
    print("   b = {} ──────────────────────┘", v("b"));
}

/// Call the pullback of one node and tell what each of its parents receives.
void run_pullback(const Graph& g, const std::string& name) {
    const auto node = at(g, name).node();
    const double arriving = node->grad[0];
    const bool times = std::string_view(node->op) == "*";
    std::vector<double> before;
    for (const auto& p : node->parents) before.push_back(p->grad.empty() ? 0 : p->grad[0]);

    node->pullback(node->grad);  // this one line is the engine; the rest is printing

    print("  dL/d{} = {} is complete. The rule for {}: {}.\n", name, grad(arriving), node->op, times ? "each input gets it times the OTHER input" : "each input gets it unchanged");
    for (std::size_t i = 0; i < node->parents.size(); ++i) {
        const auto& p = node->parents[i];
        const std::string to = name_of(g, p.get());
        if (!p->needs_grad) {
            print("     to {}:  nothing. {} is data, nobody asked for its gradient", to, to);
            continue;
        }
        const double sent = p->grad[0] - before[i];
        const auto& other = node->parents[1 - i];
        out("     to {}:  {}", to, times ? f("{} × {} = {} × {} = {}", n(arriving), name_of(g, other.get()), n(arriving), value(other->value[0]), grad(sent)) : grad(sent));
        if (before[i] != 0) out("      {} already had {}, so now {} + {} = {}", to, grad(before[i]), n(before[i]), n(sent), grad(p->grad[0]));
        print();
    }
    print();
    table(g);
}

int main() {
    const Graph g = build();
    const auto v = [&](const char* name) { return at(g, name).item(); };
    const auto dL = [&](const char* name) { return at(g, name).grad()[0]; };

    print("STEP 1: three numbers go in. w and b are parameters: we want to know how the result");
    print("changes when they change. x is data.\n");
    table(g, 3);
    next_step();

    print("STEP 2: one operation, a = w * x. It does three things at once:\n");
    print("   1. computes its value:       {} × {} = {}", n(v("w")), n(v("x")), value(v("a")));
    print("   2. remembers its parents:    w and x");
    print("   3. stores a pullback:        a small function for later. It will turn dL/da into dL/dw.\n");
    table(g, 4);
    next_step();

    print("STEP 3: the rest of the forward pass, c = a + b and L = a * c.");
    print("The parents are arrows, so the program has drawn a graph while it was computing:\n");
    picture(g);
    print();
    table(g);
    print("\n  Look at a: two arrows leave it. L uses a directly, and once more through c.");
    next_step();

    print("STEP 4: in which order do we go back? Look at the ids: they are the order of creation.\n");
    std::string forwards, backwards;
    for (const Named& node : g) {
        const std::string s = f("  {}({})", node.name, node.t.node()->id);
        forwards += s;
        if (node.t.node()->pullback) backwards = s + backwards;
    }
    print("   created:          {}", forwards);
    print("   run the pullbacks:{}\n", backwards);
    print("  An operation can only use values that already exist, so every arrow goes from a smaller");
    print("  id to a larger one. Going down from the largest id, we meet a only after c and L: at that");
    print("  moment everything that uses a has already sent its gradient.");
    next_step();

    print("STEP 5: start with dL/dL = 1 (nudge L by 1 and L changes by 1). Run the pullback of L.\n");
    at(g, "L").node()->add_grad(ArrD::of({1}));
    run_pullback(g, "L");
    const double direct = dL("a");
    print("\n  a has {} for now. That is only the direct arrow: c has not answered yet.", grad(direct));
    next_step();

    print("STEP 6: the pullback of c = a + b.\n");
    run_pullback(g, "c");
    const double through_c = dL("a") - direct;
    print("\n  a was used twice, so two gradients arrived, and they ADD UP: {} for the direct arrow, {} for", n(direct), n(through_c));
    print("  the way through c. (A nudge of a moves L along both ways at the same time.)");
    next_step();

    print("STEP 7: now a is complete. The pullback of a = w * x.\n");
    run_pullback(g, "a");
    print("\n  Done: three pullbacks, and every parameter has its gradient.");
    next_step();

    print("STEP 8: is it true? Nudge each parameter by 0.001 and compute L again.\n");
    for (const char* name : {"w", "b"}) {
        const double nudge = 0.001;
        const double w = v("w") + (name[0] == 'w' ? nudge : 0), b = v("b") + (name[0] == 'b' ? nudge : 0);
        const double a = w * v("x"), L = a * (a + b);
        print("   {}: {} -> {}    L: {} -> {:.6f}    change / {} = {:<6.3f}    dL/d{} = {}", name, n(v(name)), n(v(name) + nudge), n(v("L")), L, n(nudge), (L - v("L")) / nudge, name, grad(dL(name)));
    }
    next_step();

    print("STEP 9: what if we are impatient and run the pullback of a BEFORE the one of c?\n");
    const Graph wrong = build();
    at(wrong, "L").node()->add_grad(ArrD::of({1}));
    for (const char* name : {"L", "a", "c"}) {
        const auto node = at(wrong, name).node();
        node->pullback(node->grad);
        const auto show = [&](const char* leaf) { return at(wrong, leaf).has_grad() ? n(at(wrong, leaf).grad()[0]) : std::string("-"); };
        print("   after the pullback of {}:   a has {:>2}   w has {:>2}", name, show("a"), show("w"));
    }
    const double got = at(wrong, "w").grad()[0];
    print("\n  w ends with {} instead of {}. a passed on {} × {} when only the {} had arrived; the {} came too", grad(got), grad(dL("w")), n(direct), n(v("x")), n(direct), n(through_c));
    print("  late and got stuck in a. Missing: {} × {} = {}. No error message, just a wrong gradient.", n(through_c), n(v("x")), n(dL("w") - got));
    next_step();

    print("STEP 10: the engine does all of this in one call, L.backward().\n");
    const Graph again = build();
    at(again, "L").backward();
    table(again);
    print("\n  The same {} and {}. Two things are different from our walk by hand:", n(dL("w")), n(dL("b")));
    print("   - the operations have no parents any more: backward() releases the graph as it goes;");
    print("   - a, c and L keep no gradient: only leaves (parameters, inputs) do.");
    try {
        at(again, "L").backward();
    } catch (const std::logic_error& e) {
        print("\n  So a second L.backward() is an error:");
        for (const std::string& line : wrap(e.what(), 90)) print("     {}", line);
    }
    next_step();

    print("STEP 11: the same rule explains the gradient of a bias. b is ONE row, added to THREE rows:\n");
    const T bias(ArrD::of({10, 20}), true), rows(ArrD::of({{1, 1}, {2, 2}, {3, 3}}));
    const ArrD G = ArrD::of({{1, 2}, {3, 4}, {5, 6}});
    const T Z = rows + bias;
    Z.backward(G);
    print("      rows        b            Z = rows + b      gradient that arrives at Z");
    for (int i = 0; i < 3; ++i)
        print("     {:>2} {:>2}   +   {:>2} {:>2}    =     {:>2} {:>2}              {}", n(rows.value()(i, 0)), n(rows.value()(i, 1)), n(bias.value()[0]), n(bias.value()[1]), n(Z.value()(i, 0)), n(Z.value()(i, 1)), ansi("31;1", f("{:g} {:g}", G(i, 0), G(i, 1))));
    print("\n  b was used three times, so three gradients arrive and add up, column by column:");
    print("     dL/db = (1 + 3 + 5, 2 + 4 + 6) = ({}, {})", grad(bias.grad()[0]), grad(bias.grad()[1]));
    print("\n  Copied on the way forward, summed on the way back. That is all there is to broadcasting.");
}
