/// Ask the trained MLP about any point you like.
///
/// Type two numbers (x and y, roughly between -1 and 1) and the model tells you which spiral
/// (class 0, 1 or 2) it thinks the point belongs to, and how sure it is. Compare with the picture
/// printed by mlp.cpp.
///
/// Run it after training with ./run mlp/mlp:
///     ./run mlp/predict
#include <iostream>

#include "mlp/mlp.hpp"

using namespace mlp;

int main() {
    const std::string path = repo_path("mlp/model.bin");
    if (!file_exists(path)) {
        print("No model at {}. Train first: ./run mlp/mlp", shown_path(path));
        return 1;
    }
    const MLP model = load_model(path);
    print("Enter a point as two numbers, e.g.  0.2 -0.5   (empty line or Ctrl+C to quit)\n");
    std::string line;
    while (out("x y> "), std::fflush(stdout), std::getline(std::cin, line)) {
        const auto words = split(replace_all(line, ",", " "));
        if (words.empty()) return 0;
        char *e1 = nullptr, *e2 = nullptr;
        const double x = words.size() == 2 ? std::strtod(words[0].c_str(), &e1) : 0, y = words.size() == 2 ? std::strtod(words[1].c_str(), &e2) : 0;
        if (words.size() != 2 || *e1 || *e2) {
            print("  please type exactly two numbers, like: 0.2 -0.5");
            continue;
        }
        const ArrD p = model.predict_proba(ArrD::of({{x, y}}));
        for (i64 c = 0; c < p.size(); ++c) print("  class {}: {:6.1%} {}", c, p[c], repeat("#", round_even(p[c] * 30)));
        print("  -> prediction: class {}\n", argmax(p));
    }
    print();
}
