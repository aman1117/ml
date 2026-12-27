/// What does a gradient cost? Three measurements with the engine:
///
/// 1. TIME. All P derivatives of one loss, three ways: reverse mode (one run forward, one back),
///    forward mode (one run per parameter) and nudging (two runs per parameter). The derivatives
///    are the same, the bill is not. This is why every deep-learning library uses reverse mode.
/// 2. MEMORY. The price of reverse mode: the values of the forward pass must wait for the backward
///    pass. NoGrad keeps nothing (no training possible), checkpoint() keeps little and computes
///    more.
/// 3. WHERE the time goes: the engine's profiler during one training step.
///
///     ./run autograd/cost_of_gradients        (about 10 s; the times change a little from run to run)
#include "autograd/cost_of_gradients.hpp"

using namespace autograd;

std::string duration(double s) {
    if (s < 1) return f("{:.3g} ms", s * 1e3);
    if (s < 120) return f("{:.3g} s", s);
    if (s < 7200) return f("{:.3g} minutes", s / 60);
    if (s < 48 * 3600) return f("{:.3g} hours", s / 3600);
    return f("{:.3g} days", s / 86400);
}

int main() {
    set_num_threads(1);  // so that nothing else on this computer changes the numbers much
    print("Everything on one thread, in CPU time.\n");
    print("1. TIME: every derivative of one loss (a network 2 -> H -> H -> 3, 64 examples)\n");
    print("              one forward  REVERSE MODE:           FORWARD MODE:   nudging:");
    print("  parameters  run          1 run and 1 back        1 run per       2 runs per");
    print("                                                   parameter       parameter");
    double worst = 0;
    for (const i64 width : {4, 16, 64, 256, 1024}) {
        const ModeCost c = cost_of_modes(width);
        print("  {:>10,}  {:<11}  {:<9} = {:.1f} runs   {:<14}  {}", c.n_params, duration(c.one_forward_run), duration(c.reverse), c.reverse / c.one_forward_run, duration(c.forward_mode), duration(c.nudging));
        worst = std::max(worst, c.difference);
    }
    print("\n  (Forward mode and nudging: one run measured, times the number of runs.) Reverse and forward");
    print("  mode give the same derivatives, to {:.0e}. Only the bill is different.", worst);

    const DeepNet net;
    print("\n2. MEMORY: a training step of {} layers, {} wide, {:,} examples", net.LAYERS, net.WIDTH, net.EXAMPLES);
    print("   (one array of activations = {:.2f} MB)\n", static_cast<double>(net.X.size()) * 4 / 1e6);
    print("                          kept after    at the worst");
    print("                          the forward   moment         time");
    const auto line = [&](const std::string& name, const StepCost& c) { print("  {:22}  {:>7.1f} MB    {:>7.1f} MB   {:>7.0f} ms", name, c.kept, c.peak, c.seconds * 1e3); };
    line("NoGrad (forward only)", step_cost(net, 0, false));
    line("the whole graph", step_cost(net, 0));
    for (const i64 pieces : {2, 4, 8, 16}) line(f("checkpoint, {} pieces", pieces), step_cost(net, pieces));

    print("\n3. WHERE the time goes: the engine's profiler, on the same step\n");
    for (const i64 pieces : {0, 4}) {
        std::vector<Profiler::Row> best;
        double least = INFINITY;
        for (int step = 0; step < 10; ++step) {
            const Profiler p;
            net.loss(pieces).backward();
            const auto rows = p.table(4);
            double total = 0;
            for (const Profiler::Row& r : rows) total += r.forward + r.backward;
            if (total < least) least = total, best = rows;
        }
        print("  {:14} {:>5}  {:>10}  {:>11}", pieces ? f("{} checkpoints", pieces) : "whole graph", "calls", "forward ms", "backward ms");
        for (const Profiler::Row& r : best) print("  {:14} {:>5}  {:>10.2f}  {:>11.2f}", r.op, r.calls, r.forward * 1e3, r.backward * 1e3);
        print();
    }
    print("  The pullback of linear computes two matrix products (one for x, one for W); its forward");
    print("  run needs one. That is why a training step costs about three forward runs.");
}
