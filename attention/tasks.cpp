/// Print some examples of the two toy tasks (tasks.hpp).
///
///     ./run attention/tasks
#include "attention/tasks.hpp"

using namespace attention;

int main() {
    Generator rng(0);
    std::string characters;
    for (i64 id = EOS + 1; id < DATE_VOCAB.size(); ++id) characters += DATE_VOCAB[id];
    print("date vocab ({}): {}\n", DATE_VOCAB.size(), repr(characters));
    for (const Example& e : sample_dates(10, rng)) print("  {:<28} -> {}", e.input, e.target);
    print("\ndigit vocab ({})\n", DIGIT_VOCAB.size());
    for (const Example& e : sample_reverse(4, rng)) print("  {:<40} -> {}", e.input, e.target);
}
