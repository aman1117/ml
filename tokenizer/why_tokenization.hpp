#pragma once
/// @file
/// Why tokenization matters: the trade-offs and failure modes of BPE, measured.
///
/// 1. UNITS. Words vs characters vs raw bytes vs BPE at several vocabulary sizes, on the same corpus
///    (train = first 90%, held-out val = last 10%):
///      - compression: bytes per token (more = shorter sequences = cheaper attention, more text in a
///        fixed context window),
///      - open vocabulary: how much held-out text a closed vocabulary can't represent (words and
///        characters need <unk>; bytes and byte-level BPE never do),
///      - cost: the embedding table + output head grow like 2·V·d parameters,
///      - data per token: how many training occurrences each vocabulary entry gets,
///      - and what the pre-tokenization regex buys (the same BPE trained on whole lines).
/// 2. ZIPF. Token frequencies follow a power law: a few tokens are everywhere, most are rare, and
///    some never appear as themselves at all (they only exist as stepping stones to longer merges).
///    Their embeddings barely get trained: "glitch tokens".
/// 3. FAILURE MODES, shown with our own tokenizer:
///      - counting letters (the model sees ids, not characters),
///      - numbers split inconsistently (GPT-2 regex) vs 3-digit groups (GPT-4 regex),
///      - " the" vs "the" vs " The": different tokens for the same word,
///      - other languages and emoji cost several times more tokens than English,
///      - a prompt with a trailing space ends in a token that almost never precedes a word.
///
/// why_tokenization.cpp prints the numbers; make_figures.cpp draws them.

#include <cmath>
#include <set>

#include "common/stats.hpp"
#include "tokenizer/bpe.hpp"

namespace tokenizer {

// ---------------------------------------------------------------- 1. units

/// One way to cut the text into tokens, and what it costs.
struct Scheme {
    std::string name;
    i64 V;                          ///< vocabulary size
    std::size_t train_tokens, val_tokens;
    std::size_t unk_bytes;          ///< held-out bytes that this vocabulary cannot represent
    std::size_t train_bytes, val_bytes;

    static double ratio(std::size_t a, std::size_t b) { return static_cast<double>(a) / static_cast<double>(b); }
    double train_bpt() const { return ratio(train_bytes, train_tokens); }  ///< bytes per token
    double val_bpt() const { return ratio(val_bytes, val_tokens); }
    double unk_share() const { return ratio(unk_bytes, val_bytes); }
    double per_entry() const { return static_cast<double>(train_tokens) / static_cast<double>(V); }
    /// Parameters of the token embedding + the output head for vectors of d numbers.
    double table_params(i64 d) const { return static_cast<double>(2 * V * d); }
};

/// Parameters of n Transformer blocks for vectors of d numbers: attention 4d² + 4d, MLP 8d² + 5d and two
/// LayerNorms 4d (../transformer/ README, section 6).
inline i64 block_params(i64 d, i64 n) { return n * (12 * d * d + 13 * d); }

/// Words, characters, bytes and BPE. `full` is a BPE trained until no pair is left.
inline std::vector<Scheme> compression_table(const Tokenizer& full, const Corpus& text) {
    const std::string &train = text.train, &val = text.val;
    std::vector<Scheme> rows;
    const auto add = [&](const std::string& name, i64 V, std::size_t train_tokens, std::size_t val_tokens, std::size_t unk_bytes) {
        rows.push_back({name, V, train_tokens, val_tokens, unk_bytes, train.size(), val.size()});
    };
    const auto unknown = [](const std::vector<std::string>& units, const std::set<std::string>& known) {
        std::size_t bytes = 0;
        for (const std::string& u : units) bytes += known.count(u) ? 0 : u.size();
        return bytes;
    };

    // Words: the 4,095 most frequent chunks of the training text + <unk>.
    const std::vector<std::string> train_words = split_text(train), val_words = split_text(val);
    std::set<std::string> top;
    for (const auto& [word, n] : most_common(tally(train_words), 4095)) top.insert(word);
    add("words (4095 + <unk>)", 4096, train_words.size(), val_words.size(), unknown(val_words, top));

    const std::vector<std::string> train_chars = utf8_chars(train), val_chars = utf8_chars(val);
    const std::set<std::string> alphabet(train_chars.begin(), train_chars.end());
    add("characters (+ <unk>)", static_cast<i64>(alphabet.size()) + 1, train_chars.size(), val_chars.size(), unknown(val_chars, alphabet));

    for (const i64 V : {i64{256}, i64{512}, i64{1024}, i64{2048}, i64{4096}, full.first_special()}) {
        const Tokenizer tok = full.truncated(V);
        const std::string name = V == 256 ? "bytes (BPE, 0 merges)" : f("BPE {}{}", V, V == full.first_special() ? " (every chunk merged)" : "");
        add(name, V, tok.encode_ordinary(train).size(), tok.encode_ordinary(val).size(), 0);
    }
    return rows;
}

/// Does this token hold a word, or a part of it, together with the space AFTER it ("the␣", ",␣")?
inline bool glues_words(std::string_view token) {
    Kind before = Kind::space;
    for (std::size_t i = 0; i < token.size();) {
        const Glyph g = glyph(token, i);
        if (g.code == ' ' && before != Kind::space) return true;
        before = g.kind, i = g.next;
    }
    return false;
}

/// The learned tokens (not bytes, not special) for which `test(bytes)` is true.
template <class F> Ids learned_where(const Tokenizer& tok, F test) {
    Ids out;
    for (i64 id = 256; id < tok.first_special(); ++id)
        if (test(tok.vocab[id])) out.push_back(id);
    return out;
}

// ---------------------------------------------------------------- 2. Zipf

struct Zipf {
    Ids ids;                          ///< the encoded training text
    std::vector<i64> counts;          ///< how often each token occurs in it, by id
    std::vector<i64> sorted;          ///< the counts that are not zero, largest first
    double slope;                     ///< of ln(count) against ln(rank), ranks 10 to 1000
    Ids zero;                         ///< learned tokens that never occur as themselves
    i64 rare;                         ///< learned tokens that occur at most 5 times
    std::vector<i64> top;             ///< the ids of the 10 most frequent tokens
};
inline Zipf zipf_stats(const Tokenizer& tok, const std::string& train) {
    Zipf z{tok.encode_ordinary(train), std::vector<i64>(static_cast<std::size_t>(tok.first_special())), {}, 0, {}, 0, {}};
    for (const i64 id : z.ids) ++z.counts[id];
    for (i64 id = 0; id < tok.first_special(); ++id) {
        if (z.counts[id] > 0) z.sorted.push_back(z.counts[id]);
        if (id >= 256 && z.counts[id] == 0) z.zero.push_back(id);
        z.rare += id >= 256 && z.counts[id] <= 5;
        z.top.push_back(id);
    }
    std::sort(z.sorted.rbegin(), z.sorted.rend());
    std::stable_sort(z.top.begin(), z.top.end(), [&](i64 a, i64 b) { return z.counts[a] > z.counts[b]; });
    z.top.resize(10);

    // Least squares: the slope of the best straight line is covariance(x, y) / variance(x).
    std::vector<double> x, y;
    for (std::size_t rank = 10; rank <= std::min<std::size_t>(1000, z.sorted.size()); ++rank)
        x.push_back(std::log(static_cast<double>(rank))), y.push_back(std::log(static_cast<double>(z.sorted[rank - 1])));
    z.slope = covariance(x, y) / variance(x);
    return z;
}

// ---------------------------------------------------------------- 3. failure modes

/// How a tokenizer cuts the numbers 1000 to 9999: "2+1+1" for 10|2|3.
struct DigitSplits {
    Dict<std::string, i64> shapes;             ///< shape -> how many numbers
    Dict<std::string, std::string> examples;   ///< shape -> the first such number
};
inline DigitSplits digit_splits(const Tokenizer& tok) {
    DigitSplits out;
    for (int n = 1000; n < 10000; ++n) {
        const std::vector<std::string> parts = tok.token_strs(tok.encode_ordinary(std::to_string(n)));
        std::vector<std::string> sizes;
        for (const std::string& p : parts) sizes.push_back(std::to_string(p.size()));
        const std::string shape = join(sizes, "+");
        if (++out.shapes[shape] == 1) out.examples[shape] = join(parts, "|");
    }
    return out;
}

/// The same sentence in ten languages (simple and literal translations). * = not a translation.
inline const std::vector<std::pair<std::string, std::string>> SENTENCES = {
    {"English", "The weather is nice today, so I am going for a walk in the park."},
    {"French", "Il fait beau aujourd'hui, alors je vais me promener dans le parc."},
    {"Spanish", "Hoy hace buen tiempo, así que voy a dar un paseo por el parque."},
    {"German", "Das Wetter ist heute schön, also gehe ich im Park spazieren."},
    {"Russian", "Сегодня хорошая погода, поэтому я иду гулять в парк."},
    {"Arabic", "الطقس جميل اليوم، لذلك سأذهب للتنزه في الحديقة."},
    {"Hindi", "आज मौसम अच्छा है, इसलिए मैं पार्क में टहलने जा रहा हूँ।"},
    {"Chinese", "今天天气很好，所以我要去公园散步。"},
    {"Japanese", "今日は天気がいいので、公園に散歩に行きます。"},
    {"Korean", "오늘 날씨가 좋아서 공원에 산책하러 갑니다."},
    {"C++ *", "if (weather.is_nice(today))\n    me.walk(park);"},
    {"Emoji *", "☀\uFE0F😎 → 🚶\u200D♂\uFE0F🌳"},
};
struct LanguageCost {
    std::string language;
    std::size_t chars, bytes, tokens;
    double ratio;  ///< tokens compared with English
};
inline std::vector<LanguageCost> language_costs(const Tokenizer& tok) {
    std::vector<LanguageCost> rows;
    for (const auto& [language, text] : SENTENCES) {
        const std::size_t n = tok.encode_ordinary(text).size(), english = rows.empty() ? n : rows[0].tokens;
        rows.push_back({language, utf8_len(text), text.size(), n, static_cast<double>(n) / static_cast<double>(english)});
    }
    return rows;
}

/// What follows a lone space token in the training text? Kind of character -> how often.
inline Dict<std::string, i64> after_lone_space(const Tokenizer& tok, const Ids& train_ids) {
    Dict<std::string, i64> after;
    for (std::size_t i = 0; i + 1 < train_ids.size(); ++i) {
        if (train_ids[i] != ' ') continue;
        const Kind next = glyph(tok.vocab[train_ids[i + 1]].substr(0, 1), 0).kind;
        ++after[next == Kind::letter ? "letter" : next == Kind::digit ? "digit" : next == Kind::space ? "space/newline" : "other"];
    }
    return after;
}

}  // namespace tokenizer
