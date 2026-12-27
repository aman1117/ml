/// Find the held-out examples that are copies of training text, and score them apart
/// (contamination.hpp).
///
///     ./run evals/contamination
///     ./run evals/contamination --model rnn
#include "evals/contamination.hpp"

#include "common/args.hpp"

using namespace evals;

int main(int argc, char** argv) {
    Args args(argc, argv, "How much of the held-out split is in the training text, and what does it do to the score?");
    const std::string model = args.str("--model", "gpt", "model spec (see models.hpp)");
    args.done();
    report(analyze(model), model);
}
