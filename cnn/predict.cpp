/// Ask the trained CNN about any image you like.
///
/// Pick a shape and (optionally) where to put it, or draw your own 16x16 image with '#' and '.', and the
/// model shows its class probabilities. It also shows a SALIENCY map: |d score / d pixel|, computed with
/// the same backward pass we use for training (the dX that gradient_check.cpp verifies). Bright =
/// "changing this pixel would change my answer the most" = where the network is looking.
///
/// Uses cnn/model.bin if it exists (train it with ./run cnn/cnn), otherwise trains a quick model first.
///
///     ./run cnn/predict                          (interactive)
///     ./run cnn/predict --shape plus --pos 2 9   (one-shot: a plus with its top-left at row 2, column 9)
///     ./run cnn/predict --shape square --size 7 --thick 2
#include <iostream>
#include <random>

#include "cnn/cnn.hpp"
#include "common/args.hpp"
#include "common/parallel.hpp"
#include "common/term.hpp"

using namespace cnn;

namespace {

constexpr i64 SIZE = 16;
const Dict<std::string, i64> NAMES = {
    {"horizontal", HORIZONTAL}, {"h", HORIZONTAL}, {"-", HORIZONTAL}, {"vertical", VERTICAL}, {"v", VERTICAL}, {"|", VERTICAL},
    {"diag \\", DIAG_DOWN}, {"diag\\", DIAG_DOWN}, {"\\", DIAG_DOWN}, {"diag /", DIAG_UP}, {"diag/", DIAG_UP}, {"/", DIAG_UP},
    {"plus", PLUS}, {"+", PLUS}, {"square", SQUARE}, {"[]", SQUARE}, {"o", SQUARE}};

/// A 16x16 image with one shape and light noise. pos: {row, column} of the shape's top-left corner, or
/// empty for a random place.
ArrD make_image(i64 cls, std::vector<i64> pos, i64 s, i64 t, Generator& rng) {
    if (s < 1 || s > SIZE) throw std::invalid_argument(f("size must be between 1 and {}", SIZE));
    if (pos.empty()) pos = rng.integers(0, SIZE - s + 1, 2);
    if (std::min(pos[0], pos[1]) < 0 || std::max(pos[0], pos[1]) > SIZE - s)
        throw std::invalid_argument(f("position must be between 0 and {} for size {}", SIZE - s, s));
    ArrD img({SIZE, SIZE});
    draw_shape(img, cls, pos[0], pos[1], s, t);
    for (double& x : img) x = std::clamp(x + rng.normal(0, 0.05), 0.0, 1.0);
    return img;
}

void explain(CNN& model, const ArrD& img) {
    const ArrD logits = model.forward(img.reshape({1, 1, SIZE, SIZE}));
    const ArrD p = softmax(logits).row(0);
    const i64 guess = argmax(p);
    // Saliency: backprop d(score of the guess)/dx, so the backward pass starts from a one-hot.
    ArrD d(logits.shape());
    d(0, guess) = 1.0;
    const ArrD saliency = abs(model.backward(d).row(0).row(0));
    side_by_side({ascii_image(img), ascii_image(saliency, 0, max(saliency))}, {"your image", "saliency for '" + CLASSES[guess] + "'"});
    print();
    for (i64 c = 0; c < p.size(); ++c) print("  {:>10s}  {}  {:6.1%}{}", CLASSES[c], bar(p[c], 1.0, 30, "█", "·"), p[c], c == guess ? "   ← prediction" : "");
    print();
}

/// Show a question and read one line. False at the end of the input (Ctrl+D).
bool ask(const std::string& question, std::string& line) {
    write_out(question);
    std::fflush(stdout);
    return static_cast<bool>(std::getline(std::cin, line));
}

/// '.' or ' ' = dark, anything else = bright. Missing cells are dark.
ArrD read_drawing() {
    print("  Type up to {} rows of up to {} characters ('#' = bright, '.' = dark).", SIZE, SIZE);
    print("  An empty line finishes the drawing.");
    ArrD img({SIZE, SIZE});
    std::string line;
    for (i64 i = 0; i < SIZE && ask(f("  row {:2d}> ", i), line) && !strip(line).empty(); ++i)
        for (i64 j = 0; j < std::min(SIZE, static_cast<i64>(line.size())); ++j) img(i, j) = line[j] == '.' || line[j] == ' ' ? 0.0 : 1.0;
    return img;
}

/// "plus 3 9" → the words "plus" and the position {3, 9}; without two numbers the position is empty.
std::pair<std::string, std::vector<i64>> parse(const std::string& command) {
    std::vector<std::string> words = split(command);
    const auto number = [](const std::string& w) { return w.size() < 5 && w.find_first_not_of("0123456789") == std::string::npos; };
    std::vector<i64> pos;
    if (const std::size_t n = words.size(); n >= 3 && number(words[n - 1]) && number(words[n - 2])) {
        pos = {std::stoll(words[n - 2]), std::stoll(words[n - 1])};
        words.resize(n - 2);
    }
    return {lower(join(words, " ")), pos};
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Ask the trained CNN what it sees in an image, and which pixels matter most.");
    const std::string shape = lower(args.str("--shape", "", "one of: " + join(CLASSES, ", ") + " (or -, |, \\, /, +, []); leave it out for interactive mode"));
    const std::vector<i64> pos = args.integers("--pos", {}, "row and column of the shape's top-left corner (none = random)");
    const i64 size = args.integer("--size", 6, "shape size in pixels (5-7 were trained)");
    const i64 thick = std::stoll(args.choice("--thick", "1", {"1", "2"}, "line thickness"));
    const i64 seed = args.integer("--seed", -1, "for a reproducible image (-1 = a new one each time)");
    args.done();
    if (!pos.empty() && pos.size() != 2) {
        eprint("--pos needs a row and a column");
        return 2;
    }
    if (!shape.empty() && !NAMES.contains(shape)) {
        eprint("unknown shape {}; try one of {}", repr(shape), CLASSES);
        return 1;
    }

    set_num_threads(1);  // if get_model() has to train: small matrices are fastest on one thread
    CNN model = get_model();
    Generator rng(seed >= 0 ? static_cast<u64>(seed) : std::random_device{}());
    if (!shape.empty()) {
        try {
            explain(model, make_image(NAMES.at(shape), pos, size, thick, rng));
        } catch (const std::invalid_argument& e) {
            eprint("{}", e.what());
            return 1;
        }
        return 0;
    }

    print("Commands:");
    print("  plus | square | horizontal | vertical | / | \\   a shape at a random position");
    print("  plus 3 9                                        a shape with its top-left at row 3, col 9");
    print("  draw                                            draw your own image");
    print("  q, empty line or Ctrl+C                         quit\n");
    for (std::string line; ask("shape> ", line);) {
        const std::string command = strip(line);
        if (command.empty() || command == "q" || command == "quit") return 0;
        if (command == "draw") {
            explain(model, read_drawing());
            continue;
        }
        const auto [name, at] = parse(command);
        if (!NAMES.contains(name)) {
            print("  unknown shape {}; try: {}\n", repr(name), join(CLASSES, ", "));
            continue;
        }
        try {
            explain(model, make_image(NAMES.at(name), at, size, thick, rng));
        } catch (const std::invalid_argument& e) {
            print("  ({})\n", e.what());
        }
    }
    print();
}
