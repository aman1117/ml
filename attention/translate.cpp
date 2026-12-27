/// Type a date in (almost) any format, get it back as YYYY-MM-DD, and SEE where the model looked: an
/// attention heatmap with one row per output char and one column per input char. Darker = more
/// attention weight (each row sums to 1).
///
/// Supported input formats (lowercase is added for you):
///     march 3, 2021        3 mar 21           03/03/2021 (month/day/year)
///     wednesday 3 march 2021                  3rd of march 2021
///     wed, mar 3, 21       03-mar-2021
/// Years 1950..2049 (2-digit years: 50..99 -> 19xx, 00..49 -> 20xx).
/// Formats it never saw (e.g. "2021/03/03") show you what a model does off its training
/// distribution: it still answers, often wrongly, and the heatmap shows why.
///
/// Loads attention/date_model.bin (train it with ./run attention/seq2seq_autograd); if it doesn't
/// exist yet, trains and saves one first.
///
///     ./run attention/translate                                (interactive)
///     ./run attention/translate --date "wednesday 3 march 2021"
#include <iostream>

#include "attention/attention.hpp"
#include "attention/seq2seq_autograd.hpp"
#include "common/args.hpp"
#include "common/term.hpp"

using namespace lab;
using attention::SHADES;

namespace {

/// Rows = output chars (+ <eos>), columns = input chars.
void print_heatmap(const std::string& input, const std::string& output, const ArrF& alpha) {
    print("          {}", join(utf8_chars(replace_all(input, " ", "␣")), " "));
    for (i64 t = 0; t < alpha.dim(0); ++t) {
        const ArrF row = alpha.row(t);
        std::vector<std::string> cells;
        for (const float w : row) cells.push_back(attention::shade(w));
        const i64 j = argmax(row);
        const std::string written = t < static_cast<i64>(output.size()) ? output.substr(static_cast<std::size_t>(t), 1) : "<eos>";
        print("  {:>5}   {}  max {:.2f} on {} (#{})", written, join(cells, " "), row[j], repr(input[j]), j);
    }
}

void show(const attention_autograd::Seq2Seq& model, const std::string& typed) {
    const std::string text = attention::clean_date_text(typed);
    if (text != typed) print("(read as {})", repr(text));
    if (text.empty()) {
        print("(nothing left to translate)");
        return;
    }
    const auto [out, alpha] = attention_autograd::translate_date(model, text);
    print("\n  {}  ->  {}\n", text, green(out));
    print_heatmap(text, out, alpha);
    print("\n  shading: '{}' < 0.2 < '{}' < 0.4 < '{}' < 0.6 < '{}' < 0.8 < '{}'   (each row sums to 1)\n",
          SHADES[1], SHADES[2], SHADES[3], SHADES[4], SHADES[5]);
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Translate dates to YYYY-MM-DD and show the attention of the model.");
    const std::string date = args.str("--date", "", "one date to translate; omit for interactive mode");
    const bool once = args.given("--date");
    args.done();

    const auto model = attention_autograd::load_or_train_date_model();
    if (once) {
        show(*model, date);
        return 0;
    }
    print("Type a date and press Enter (e.g. 'wednesday 3 march 2021', '3 mar 21', '03/03/2021'). Empty line or Ctrl+C to quit.\n");
    std::string line;
    while (out("date> "), std::fflush(stdout), std::getline(std::cin, line)) {
        if (strip(line).empty()) return 0;
        show(*model, line);
    }
    print();
}
