/// Which recurrent cell can remember one token across a long gap? The experiment of long_memory.hpp:
/// train an RNN, an LSTM and a GRU on "remember the first token", print a table of test accuracy, then
/// measure how much gradient reaches the far-back steps.
///
/// The results are saved to lstm/long_memory.bin for make_figures.
///
///     ./run lstm/long_memory
///     ./run lstm/long_memory --delays 5 10 20 40 80 160 --seeds 0
#include "lstm/long_memory.hpp"

#include "common/args.hpp"
#include "common/check.hpp"

using namespace lstm_autograd;

int main(int argc, char** argv) {
    Args args(argc, argv, "Remember the first token: RNN, LSTM and GRU over longer and longer delays.");
    Options o;
    o.delays = args.integers("--delays", o.delays, "distractor tokens between the signal and the question");
    o.seeds = args.integers("--seeds", o.seeds);
    o.steps = args.integer("--steps", o.steps, "max training steps per run");
    const std::string save =
        args.str("--save", repo_path("lstm/long_memory.bin"), "where the results go (used by make_figures)");
    args.done();

    const double t0 = now();
    const Results r = run(o);

    print("\nTakeaways:");
    print(" * The vanilla RNN solves short delays but drops to chance once D is large:");
    print("   its gradient shrinks by a constant factor per step (a product of Jacobians).");
    print(" * The LSTM's cell path multiplies the gradient by f, not by W_hh·tanh'.");
    print("   With the usual b_f = 1, f ≈ 0.73 and 0.73^80 ≈ 1e-11: along c almost nothing arrives.");
    print("   Most of the gradient that does arrive leaks through h and the gates: still too small.");
    print("   Chrono init puts some f's near 1, the gradient survives, the task is solved.");
    print(" * Gating makes long memory POSSIBLE; initialization makes it FINDABLE.");

    r.save(save);
    print("\nSaved results to {}. Total time {:.1f} s.", shown_path(save), now() - t0);
}
