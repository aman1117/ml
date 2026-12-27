#pragma once
/// @file
/// The two toy seq2seq tasks used in this folder. All data is generated in code.
///
/// 1. DATES (character level): many human formats -> one machine format.
///        "march 3, 2021"           -> "2021-03-03"
///        "3 mar 21"                -> "2021-03-03"
///        "03/03/2021"              -> "2021-03-03"   (US order: month/day/year)
///        "wednesday 3 march 2021"  -> "2021-03-03"
///        "3rd of march 2021"       -> "2021-03-03"
///        "wed, mar 3, 21"          -> "2021-03-03"
///        "03-mar-2021"             -> "2021-03-03"
///    Years are 1950..2049, so a 2-digit year is unambiguous: 50..99 -> 19xx, 00..49 -> 20xx.
///    Every 10th day is held out of training (test set only), so test accuracy measures
///    generalization to dates never seen.
///
/// 2. REVERSE (the bottleneck experiment): a digit string -> the same digits reversed, e.g.
///    "48213" -> "31284". Lengths vary (5..40), which is what makes the fixed-size bottleneck
///    vector hurt.
///
/// Both tasks use a small vocabulary that starts with three special tokens:
///     <pad> = 0 (fills short sequences up to the batch length)
///     <sos> = 1 (start of sequence: the decoder's first input)
///     <eos> = 2 (end of sequence: the decoder says "I'm done")
///
/// tasks.cpp prints some examples.

#include <chrono>
#include <span>
#include <string>
#include <vector>

#include "common/nd.hpp"
#include "common/text.hpp"
#include "common/vocab.hpp"

namespace attention {

using namespace lab;

inline constexpr i64 PAD = 0, SOS = 1, EOS = 2;

/// The special tokens, then one token per character.
inline Vocab with_specials(const std::string& chars) {
    std::vector<std::string> tokens = {"<pad>", "<sos>", "<eos>"};
    for (const char c : chars) tokens.push_back(std::string(1, c));
    return Vocab(tokens);
}
inline const Vocab DATE_VOCAB = with_specials(" ,-/0123456789abcdefghijklmnopqrstuvwxyz");
inline const Vocab DIGIT_VOCAB = with_specials("0123456789");

/// ids -> text, stopping at <eos> and skipping <pad> and <sos>.
inline std::string read_ids(const Vocab& vocab, std::span<const i64> ids) {
    std::string text;
    for (const i64 id : ids) {
        if (id == EOS) break;
        if (id > EOS) text += vocab[id];
    }
    return text;
}

/// One training pair: what goes in and what must come out.
struct Example {
    std::string input, target;
};
enum class Split { train, test };

// ---------------------------------------------------------------- dates

struct Date {
    int year, month, day;
    std::string month_name, weekday;  ///< "march", "wednesday"
};

inline constexpr std::chrono::sys_days FIRST = std::chrono::January / 1 / 1950, LAST = std::chrono::December / 31 / 2049;
inline constexpr i64 N_DAYS = (LAST - FIRST).count() + 1;

inline Date make_date(std::chrono::sys_days day) {
    static const std::vector<std::string> months = {"january", "february", "march",     "april",   "may",      "june",
                                                    "july",    "august",   "september", "october", "november", "december"};
    static const std::vector<std::string> weekdays = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"};
    const std::chrono::year_month_day d(day);
    const unsigned month = static_cast<unsigned>(d.month());
    return {static_cast<int>(d.year()), static_cast<int>(month), static_cast<int>(static_cast<unsigned>(d.day())),
            months[month - 1], weekdays[std::chrono::weekday(day).iso_encoding() - 1]};
}

/// 1st, 2nd, 3rd, 4th, ..., 31st.
inline std::string ordinal(int d) {
    const char* end = d == 1 || d == 21 || d == 31 ? "st" : d == 2 || d == 22 ? "nd" : d == 3 || d == 23 ? "rd" : "th";
    return std::to_string(d) + end;
}

/// The human formats. Add one here and retrain: the model learns it too.
inline const std::vector<std::string (*)(const Date&)> DATE_FORMATS = {
    [](const Date& d) { return f("{} {}, {}", d.month_name, d.day, d.year); },
    [](const Date& d) { return f("{} {} {:02d}", d.day, d.month_name.substr(0, 3), d.year % 100); },
    [](const Date& d) { return f("{:02d}/{:02d}/{}", d.month, d.day, d.year); },
    [](const Date& d) { return f("{} {} {} {}", d.weekday, d.day, d.month_name, d.year); },
    [](const Date& d) { return f("{} of {} {}", ordinal(d.day), d.month_name, d.year); },
    [](const Date& d) { return f("{}, {} {}, {:02d}", d.weekday.substr(0, 3), d.month_name.substr(0, 3), d.day, d.year % 100); },
    [](const Date& d) { return f("{:02d}-{}-{}", d.day, d.month_name.substr(0, 3), d.year); },
};
/// The machine format: YYYY-MM-DD.
inline std::string target_date(const Date& d) { return f("{}-{:02d}-{:02d}", d.year, d.month, d.day); }

/// Every 10th day (counted from 1950-01-01) is only ever used for testing.
inline bool is_test_day(i64 k) { return k % 10 == 0; }

/// n random dates of the given split, each in a random format.
inline std::vector<Example> sample_dates(i64 n, Generator& rng, Split split = Split::train) {
    std::vector<Example> out;
    while (static_cast<i64>(out.size()) < n) {
        const i64 k = rng.integers(N_DAYS);
        if (is_test_day(k) != (split == Split::test)) continue;
        const Date date = make_date(FIRST + std::chrono::days(k));
        const auto format = DATE_FORMATS[static_cast<std::size_t>(rng.integers(static_cast<i64>(DATE_FORMATS.size())))];
        out.push_back({format(date), target_date(date)});
    }
    return out;
}

/// What a user typed, as the model knows it: lower case, single spaces, known characters only.
inline std::string clean_date_text(const std::string& typed) {
    std::string out;
    for (const char c : join(split(lower(typed)), " "))
        if (DATE_VOCAB.contains(std::string(1, c))) out += c;
    return out;
}

// ---------------------------------------------------------------- reverse

/// n random digit strings and their reverse. The length is uniform in [min_len, max_len].
inline std::vector<Example> sample_reverse(i64 n, Generator& rng, i64 min_len = 5, i64 max_len = 40) {
    std::vector<Example> out;
    for (i64 i = 0; i < n; ++i) {
        const i64 length = rng.integers(min_len, max_len + 1);
        std::string s;
        for (const i64 digit : rng.integers(0, 10, static_cast<std::size_t>(length))) s += std::to_string(digit);
        out.push_back({s, std::string(s.rbegin(), s.rend())});
    }
    return out;
}

// ---------------------------------------------------------------- batching

/// B examples as id arrays, short ones filled up with <pad>.
struct Batch {
    ArrI src;                  ///< (B, S) input ids
    std::vector<i64> src_len;  ///< (B) real input lengths
    ArrI dec_in;               ///< (B, T) <sos> y_1 ... y_{T-1}: teacher forcing, the TRUE previous character
    ArrI dec_out;              ///< (B, T) y_1 ... y_{T-1} <eos>: what the decoder must predict
};
inline Batch make_batch(std::span<const Example> examples, const Vocab& vocab) {
    const i64 B = static_cast<i64>(examples.size());
    std::size_t S = 0, T = 0;
    for (const Example& e : examples) S = std::max(S, e.input.size()), T = std::max(T, e.target.size() + 1);
    Batch b{ArrI({B, static_cast<i64>(S)}, PAD), {}, ArrI({B, static_cast<i64>(T)}, PAD), ArrI({B, static_cast<i64>(T)}, PAD)};
    for (i64 i = 0; i < B; ++i) {
        const std::vector<i64> in = vocab.encode(examples[i].input), out = vocab.encode(examples[i].target);
        const i64 length = static_cast<i64>(in.size()), last = static_cast<i64>(out.size());
        for (i64 j = 0; j < length; ++j) b.src(i, j) = in[j];
        b.src_len.push_back(length);
        b.dec_in(i, 0) = SOS;
        for (i64 t = 0; t < last; ++t) b.dec_in(i, t + 1) = b.dec_out(i, t) = out[t];
        b.dec_out(i, last) = EOS;
    }
    return b;
}

}  // namespace attention
