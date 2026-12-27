/// Print how fast the gradient signal of a random RNN fades or grows with the distance
/// (the maths is in vanishing_gradients.hpp).
///
///     ./run rnn/vanishing_gradients
#include "rnn/vanishing_gradients.hpp"

#include "common/text.hpp"

using namespace rnn;

int main() {
    const std::vector<int> distances = {1, 5, 10, 20, 40, 59};
    std::string header = "radius  activation |";
    for (const int d : distances) header += f(" d={:<8d}", d);
    print("||dh_T / dh_(T-d)||  (spectral norm of the Jacobian product)\n");
    print("{}\n{}", header, repeat("-", static_cast<i64>(header.size())));

    const RandomRNN net;
    for (const char* activation : {"linear", "tanh"}) {
        for (const double radius : {0.5, 0.9, 1.0, 1.1, 1.5}) {
            const std::vector<double> norms = net.jacobian_norms(radius, activation);
            out("{:<6} {:<10} |", radius, activation);
            for (const int d : distances) out(" {:<10.2e}", norms[d]);
            print();
        }
        print();
    }

    print("Takeaways:");
    print(" * The gradient signal from d steps back scales roughly like radius^d.");
    print(" * radius < 1: it vanishes, so the RNN can't learn long-range dependencies.");
    print(" * radius > 1 (linear): it explodes, so gradient clipping is needed.");
    print(" * tanh saturation shrinks gradients further. LSTMs/GRUs fix this with");
    print("   additive, gated memory paths.");
}
