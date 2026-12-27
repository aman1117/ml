#pragma once
/// @file
/// Byte-level BPE (byte-pair encoding) from scratch: the tokenizer family of GPT-2/3/4, LLaMA-3 and
/// most modern LLMs.
///
/// What it teaches, top to bottom:
///   1. Pre-tokenization: a rule cuts the text into chunks (words with their leading space, numbers,
///      punctuation runs, whitespace). Merges never cross a chunk boundary, so "dog." and "dog!"
///      share the token " dog" instead of learning "dog." and "dog!" separately. The rules of GPT-2
///      and GPT-4 are regular expressions; here each one is a small scanner.
///   2. Two building blocks: count the pairs, merge a pair.
///   3. Training: start from the 256 byte values; count every adjacent pair in the corpus; merge the
///      most frequent pair into a new token; repeat until the vocabulary is big enough. train_bpe()
///      updates the pair counts incrementally (only the chunks that contain the merged pair are
///      touched), with a heap to find the next best pair.
///   4. The tokenizer. Encoding: inside each chunk, repeatedly apply the learned merge with the lowest
///      rank (= learned earliest), like tiktoken and minbpe. encode_chunk() does that with a heap over
///      a linked list, plus a cache of the chunks it has seen. Decoding: concatenate the bytes of the
///      tokens. Special tokens (<|endoftext|>, <|im_start|>, <|im_end|>) are added after training,
///      searched BEFORE the text is cut into chunks, never split, and only allowed when the caller
///      says so. Save and load as JSON.
///   5. The corpus: ../rnn/input.txt plus the READMEs of the six earlier modules, read at run time
///      (~234 KB of English Markdown with equations and code). The first 90% is the training split;
///      the last 10% (the end of transformer/README.md) is held out.
///
/// bpe.cpp trains and saves the tokenizer; bpe_check.cpp compares everything here with slow, simple
/// reference versions.

#include <climits>
#include <functional>
#include <map>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/check.hpp"
#include "common/dict.hpp"
#include "common/hash.hpp"
#include "common/json.hpp"
#include "common/text.hpp"
#include "tokenizer/unicode.hpp"

namespace tokenizer {

using namespace lab;

using Ids = std::vector<i64>;      ///< a text as token ids
using Pair = std::pair<i64, i64>;  ///< two neighbouring ids

// ---------------------------------------------------------------- 1. pre-tokenization
//
// Every function below answers one question: a chunk starts at byte i of s; where does it end? One
// piece of a pattern that does not match returns i itself, so the pieces are tried in order, as in a
// regular expression a|b|c.

namespace scan {

/// The end of a run of characters of one kind, `at_most` characters long.
inline std::size_t run(std::string_view s, std::size_t i, Kind kind, int at_most = INT_MAX) {
    for (Glyph g = glyph(s, i); g.kind == kind && at_most > 0; g = glyph(s, i), --at_most) i = g.next;
    return i;
}
/// " ?X+": one optional space, then a run of kind X.
inline std::size_t spaced_run(std::string_view s, std::size_t i, Kind kind) {
    const std::size_t start = s[i] == ' ' ? i + 1 : i, end = run(s, start, kind);
    return end > start ? end : i;
}
/// "'s|'t|'re|'ve|'m|'ll|'d": the endings of it's, don't, we're, ...
inline std::size_t contraction(std::string_view s, std::size_t i, bool any_case) {
    if (s[i] != '\'') return i;
    const std::string_view rest = s.substr(i + 1);
    for (const std::string_view ending : {"s", "d", "m", "t", "ll", "ve", "re"}) {
        const std::string_view next = rest.substr(0, ending.size());
        if (next == ending || (any_case && lower(next) == ending)) return i + 1 + ending.size();
    }
    // ſ is an old form of s: the same letter when case does not matter.
    return any_case && rest.starts_with("ſ") ? i + 3 : i;
}
/// "\s+(?!\S)|\s+": all the whitespace from here, except that its last character is left for the
/// word that follows. A single one stays a chunk of its own.
inline std::size_t whitespace(std::string_view s, std::size_t i) {
    const std::size_t end = run(s, i, Kind::space);
    std::size_t last = i;
    while (last < end && glyph(s, last).next < end) last = glyph(s, last).next;
    return end < s.size() && last > i ? last : end;
}

/// The pattern of GPT-2, piece by piece.
inline std::size_t gpt2(std::string_view s, std::size_t i) {
    std::size_t end = contraction(s, i, false);          // 's|'t|'re|'ve|'m|'ll|'d
    if (end == i) end = spaced_run(s, i, Kind::letter);  // " ?\p{L}+": a word with its leading space
    if (end == i) end = spaced_run(s, i, Kind::digit);   // " ?\p{N}+": a number
    if (end == i) end = spaced_run(s, i, Kind::other);   // " ?[^\s\p{L}\p{N}]+": punctuation
    if (end == i) end = whitespace(s, i);                // "\s+(?!\S)|\s+"
    return end;
}

inline bool newline(std::string_view s, std::size_t i) { return i < s.size() && (s[i] == '\n' || s[i] == '\r'); }

/// "[^\r\n\p{L}\p{N}]?\p{L}+": a word, with ONE character before it that may be a space, a tab, a "(",
/// a "_", ... but not a line break.
inline std::size_t prefixed_word(std::string_view s, std::size_t i) {
    const Glyph g = glyph(s, i);
    const bool prefix = g.kind == Kind::other || (g.kind == Kind::space && !newline(s, i));
    const std::size_t start = prefix ? g.next : i, end = run(s, start, Kind::letter);
    return end > start ? end : i;
}
/// " ?[^\s\p{L}\p{N}]+[\r\n]*": punctuation, together with the line breaks right after it.
inline std::size_t punctuation(std::string_view s, std::size_t i) {
    std::size_t end = spaced_run(s, i, Kind::other);
    while (end > i && newline(s, end)) ++end;
    return end;
}
/// "\s*[\r\n]": whitespace up to its last line break.
inline std::size_t line_breaks(std::string_view s, std::size_t i) {
    std::size_t end = run(s, i, Kind::space);
    while (end > i && !newline(s, end - 1)) --end;
    return end;
}

/// The pattern of GPT-4, piece by piece.
inline std::size_t gpt4(std::string_view s, std::size_t i) {
    std::size_t end = contraction(s, i, true);      // the same endings, now in any case: WE'LL
    if (end == i) end = prefixed_word(s, i);        // new: not only a space can stay with the word
    if (end == i) end = run(s, i, Kind::digit, 3);  // "\p{N}{1,3}": new: at most 3 digits
    if (end == i) end = punctuation(s, i);          // new: keeps the line breaks that follow
    if (end == i) end = line_breaks(s, i);
    if (end == i) end = whitespace(s, i);
    return end;
}

/// Whole lines: what BPE would work on without a pre-tokenizer (why_tokenization.hpp measures it).
inline std::size_t line(std::string_view s, std::size_t i) {
    const std::size_t at = s.find('\n', i);
    return at == std::string_view::npos ? s.size() : at + 1;
}

}  // namespace scan

/// A rule for cutting text into chunks, twice: as the published regular expression, for people, and
/// as the function that applies it. (std::regex knows nothing about Unicode.)
struct Pattern {
    std::string name, regex;
    std::size_t (*chunk_end)(std::string_view text, std::size_t start);
};
inline const Pattern GPT2 = {"gpt2", R"re('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)re", scan::gpt2};
/// The pattern of GPT-4 (cl100k_base), also used by LLaMA-3.
inline const Pattern GPT4 = {"gpt4", R"re('(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+)re", scan::gpt4};
inline const Pattern LINES = {"lines", R"re([^\n]*\n|[^\n]+)re", scan::line};

inline const Pattern& pattern_named(const std::string& name) {
    for (const Pattern* p : {&GPT2, &GPT4, &LINES})
        if (p->name == name) return *p;
    throw std::invalid_argument("unknown pattern " + name);
}

/// Pre-tokenize. Every byte lands in exactly one chunk, so the chunks joined together are the text.
inline std::vector<std::string> split_text(std::string_view text, const Pattern& pattern = GPT4) {
    std::vector<std::string> chunks;
    for (std::size_t i = 0; i < text.size();) {
        const std::size_t end = pattern.chunk_end(text, i);
        chunks.emplace_back(text.substr(i, end - i));
        i = end;
    }
    return chunks;
}

// ---------------------------------------------------------------- 2. count pairs, merge a pair

/// The bytes of a text as token ids: the first 256 tokens are the byte values.
inline Ids to_ids(std::string_view bytes) {
    Ids ids;
    for (const char c : bytes) ids.push_back(static_cast<unsigned char>(c));
    return ids;
}

/// Call visit({a, b}) for every pair of neighbours.
template <class F> void each_pair(const Ids& ids, F visit) {
    for (std::size_t i = 0; i + 1 < ids.size(); ++i) visit(Pair{ids[i], ids[i + 1]});
}

using Counts = std::map<Pair, i64>;  ///< sorted by pair
/// How often each adjacent pair occurs. Sequence i counts weights[i] times (once without weights).
inline Counts get_stats(const std::vector<Ids>& seqs, const std::vector<i64>& weights = {}) {
    Counts stats;
    for (std::size_t i = 0; i < seqs.size(); ++i)
        each_pair(seqs[i], [&](const Pair& p) { stats[p] += weights.empty() ? 1 : weights[i]; });
    return stats;
}

/// Replace every occurrence of `pair` by the new token `id`, left to right (so "a a a" with the pair
/// (a, a) becomes "aa a", never "a aa").
inline Ids merge(const Ids& ids, const Pair& pair, i64 id) {
    Ids out;
    out.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const bool here = i + 1 < ids.size() && ids[i] == pair.first && ids[i + 1] == pair.second;
        out.push_back(here ? id : ids[i]);
        if (here) ++i;  // two tokens became one
    }
    return out;
}

/// The most frequent pair. Ties go to the smallest (a, b), so training is deterministic.
inline Pair best_pair(const Counts& stats) {
    auto best = stats.begin();
    for (auto it = stats.begin(); it != stats.end(); ++it)
        if (it->second > best->second) best = it;  // ">" keeps the first of several equals: the smallest
    return best->first;
}

/// Readable form of a token's bytes: '␣' for a space, '↵' for a newline, \xNN for bytes that are not
/// a complete UTF-8 character on their own.
inline std::string show(std::string_view bytes) {
    std::string s = repair_utf8(bytes, [](std::string_view bad) {
        std::string codes;
        for (const char c : bad) codes += f("\\x{:02x}", static_cast<unsigned char>(c));
        return codes;
    });
    return replace_all(replace_all(replace_all(std::move(s), " ", "␣"), "\n", "↵"), "\t", "⇥");
}

// ---------------------------------------------------------------- 3. training with incremental counts

/// Learn vocab_size - 256 merges. Returns them in order; merge k creates token 256 + k.
///
/// Same result as the naive loop "recount all pairs, merge the best, repeat" (bpe_check.cpp verifies
/// it), but each step only touches the chunks that contain the merged pair:
///   - identical chunks are counted once, with a frequency (" the" is one entry),
///   - count[pair] = sum of the frequencies over all its occurrences, where[pair] = the chunks that
///     contain it,
///   - after a merge only those chunks are counted again, and the changed counts are pushed on a heap
///     (old heap entries are skipped when they come up).
inline std::vector<Pair> train_bpe(std::string_view text, i64 vocab_size, const Pattern& pattern = GPT4, bool verbose = false) {
    if (vocab_size < 256) throw std::invalid_argument("a byte-level vocabulary has at least 256 tokens");
    std::vector<Ids> words;  // each distinct chunk once,
    std::vector<i64> freqs;  // and how often it occurs
    for (const auto& [chunk, n] : tally(split_text(text, pattern))) words.push_back(to_ids(chunk)), freqs.push_back(n);

    std::unordered_map<Pair, i64, KeyHash> count;
    std::unordered_map<Pair, std::unordered_set<std::size_t>, KeyHash> where;
    for (std::size_t w = 0; w < words.size(); ++w)
        each_pair(words[w], [&](const Pair& p) { count[p] += freqs[w], where[p].insert(w); });

    struct Candidate {
        i64 count;
        Pair pair;
        // A priority_queue serves its largest element first: the highest count, then the smallest pair.
        bool operator<(const Candidate& o) const { return count != o.count ? count < o.count : pair > o.pair; }
    };
    std::priority_queue<Candidate> heap;
    for (const auto& [p, n] : count) heap.push({n, p});

    std::vector<Pair> merges;
    std::vector<std::string> vocab;
    for (int b = 0; b < 256; ++b) vocab.emplace_back(1, static_cast<char>(b));
    const double t0 = now();
    for (i64 k = 0; k < vocab_size - 256; ++k) {
        while (!heap.empty() && heap.top().count != count[heap.top().pair]) heap.pop();  // stale: the count changed later
        if (heap.empty()) {
            if (verbose) print("  stopped early: no pair left to merge after {} merges", k);
            break;
        }
        const auto [n, pair] = heap.top();
        const i64 id = 256 + k;
        merges.push_back(pair);
        vocab.push_back(vocab[pair.first] + vocab[pair.second]);

        std::unordered_map<Pair, i64, KeyHash> delta;  // how much each count changes
        const auto touched = std::move(where[pair]);
        where.erase(pair);
        for (const std::size_t w : touched) {  // only the chunks that contain the pair
            const Ids old = std::exchange(words[w], merge(words[w], pair, id));
            each_pair(old, [&](const Pair& p) { delta[p] -= freqs[w], where[p].erase(w); });
            each_pair(words[w], [&](const Pair& p) { delta[p] += freqs[w], where[p].insert(w); });
        }
        for (const auto& [p, change] : delta) {
            if (change == 0) continue;
            count[p] += change;
            if (count[p] > 0) heap.push({count[p], p});
        }

        if (verbose && (k < 8 || (k + 1) % 500 == 0))
            print("  merge {:5d}/{}: {:12s} -> {:5d} {!r:20s} count {:6d}  ({:.0f} ms)", k + 1, vocab_size - 256, repr(pair), id, show(vocab.back()), n, 1000 * (now() - t0));
    }
    return merges;
}

// ---------------------------------------------------------------- 4. the tokenizer

inline const std::vector<std::string> SPECIAL_TOKENS = {"<|endoftext|>", "<|im_start|>", "<|im_end|>"};

/// What to do with the text of a special token inside the input of encode().
enum class Special {
    refuse,  ///< throw: user input cannot smuggle in an <|im_end|> (the default, like tiktoken)
    none,    ///< encode it like any other text
    all      ///< turn it into the special token
};

/// Where a trained tokenizer comes from.
struct Origin {
    std::string corpus_sha1;
    i64 train_chars = 0;
    double train_seconds = 0;
};

class Tokenizer {
  public:
    explicit Tokenizer(std::vector<Pair> merges, const Pattern& pattern = GPT4, std::vector<std::string> special_tokens = SPECIAL_TOKENS, Origin origin = {})
        : merges(std::move(merges)), pattern(pattern), special_tokens(std::move(special_tokens)), origin(std::move(origin)) {
        for (int b = 0; b < 256; ++b) vocab.emplace_back(1, static_cast<char>(b));
        for (const auto& [a, b] : this->merges) {
            merged_id_[{a, b}] = static_cast<i64>(vocab.size());  // ids grow in training order, so the id IS the rank
            vocab.push_back(vocab.at(a) + vocab.at(b));
        }
        vocab.insert(vocab.end(), this->special_tokens.begin(), this->special_tokens.end());
    }

    /// Total ids: 256 bytes + merges + special tokens (GPT-2: 256 + 50,000 + 1 = 50,257).
    i64 n_vocab() const { return static_cast<i64>(vocab.size()); }
    /// The first id after the bytes and the merges.
    i64 first_special() const { return 256 + static_cast<i64>(merges.size()); }
    bool is_special(i64 id) const { return id >= first_special(); }
    i64 special_id(const std::string& name) const {
        const auto at = std::find(special_tokens.begin(), special_tokens.end(), name);
        if (at == special_tokens.end()) throw std::out_of_range("no special token " + name);
        return first_special() + (at - special_tokens.begin());
    }
    /// The token that the pair (a, b) merges into, if it was learned.
    std::optional<i64> merged_id(const Pair& p) const {
        const auto it = merged_id_.find(p);
        return it == merged_id_.end() ? std::nullopt : std::optional(it->second);
    }
    /// The tokenizer with only the first vocab_size - 256 merges. Training is greedy, so this is
    /// EXACTLY what training with the smaller vocab_size would have produced.
    Tokenizer truncated(i64 vocab_size) const {
        const i64 keep = std::clamp<i64>(vocab_size - 256, 0, static_cast<i64>(merges.size()));
        return Tokenizer({merges.begin(), merges.begin() + keep}, pattern, special_tokens, origin);
    }

    // ---- encoding

    /// Apply the merges by rank inside one chunk: always merge the adjacent pair whose merge was
    /// learned earliest (the leftmost first among equal ranks).
    ///
    /// Heap of (new id, left position) over a doubly linked list: O(n log n) per chunk instead of the
    /// naive O(n²) loop "recount the pairs after every merge". Remembers its results, so one
    /// Tokenizer must not be used by two threads at once.
    const Ids& encode_chunk(const std::string& chunk) const {
        if (const auto hit = cache_.find(chunk); hit != cache_.end()) return hit->second;
        Ids ids = to_ids(chunk);
        const int n = static_cast<int>(ids.size());
        std::vector<int> next(ids.size()), prev(ids.size());
        for (int i = 0; i < n; ++i) next[i] = i + 1, prev[i] = i - 1;

        using Candidate = std::pair<i64, int>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> heap;  // the smallest comes first
        const auto push = [&](int left) {
            if (left < 0 || next[left] >= n) return;
            if (const auto id = merged_id({ids[left], ids[next[left]]})) heap.push({*id, left});
        };
        for (int i = 0; i < n; ++i) push(i);
        while (!heap.empty()) {
            const auto [id, i] = heap.top();
            heap.pop();
            const int j = next[i];
            if (ids[i] == GONE || j >= n || merged_id({ids[i], ids[j]}) != id) continue;  // stale: a neighbour took one of the two
            ids[i] = id, ids[j] = GONE;  // the left node becomes the new token
            next[i] = next[j];
            if (next[j] < n) prev[next[j]] = i;
            push(prev[i]), push(i);  // the two new pairs of neighbours
        }
        std::erase(ids, GONE);
        if (cache_.size() > 200'000) cache_.clear();
        return cache_[chunk] = std::move(ids);
    }
    void clear_cache() { cache_.clear(); }

    /// Encode, treating the text of special tokens like any other text.
    Ids encode_ordinary(std::string_view text) const {
        Ids ids;
        for (const std::string& chunk : split_text(text, pattern)) {
            const Ids& part = encode_chunk(chunk);
            ids.insert(ids.end(), part.begin(), part.end());
        }
        return ids;
    }

    Ids encode(std::string_view text, Special special = Special::refuse) const {
        if (special == Special::none) return encode_ordinary(text);
        if (special == Special::all) return encode(text, special_tokens);
        std::vector<std::string> found;
        for (const std::string& s : special_tokens)
            if (contains(text, s)) found.push_back(s);
        if (!found.empty()) throw std::invalid_argument(f("text contains special token(s) {}; pass Special::all or Special::none to choose explicitly", found));
        return encode_ordinary(text);
    }
    /// Allow only some of the special tokens; the text of the others stays ordinary text.
    Ids encode(std::string_view text, const std::vector<std::string>& allowed) const {
        Ids ids;
        for (;;) {
            // Find the next special token FIRST, so that it is never broken up. If two start at the same
            // place, take the longer one.
            std::size_t at = std::string_view::npos;
            const std::string* found = nullptr;
            for (const std::string& s : allowed) {
                const std::size_t p = text.find(s);
                if (p < at || (found && p == at && s.size() > found->size())) at = p, found = &s;
            }
            const Ids before = encode_ordinary(text.substr(0, at));
            ids.insert(ids.end(), before.begin(), before.end());
            if (!found) return ids;
            ids.push_back(special_id(*found));
            text.remove_prefix(at + found->size());
        }
    }

    // ---- decoding

    std::string decode_bytes(const Ids& ids) const {
        std::string bytes;
        for (const i64 id : ids) bytes += vocab.at(id);
        return bytes;
    }
    /// The text of the ids. A token can hold part of a multi-byte character (2 of the 3 bytes of '世',
    /// say), and a model can sample an invalid sequence: such bytes become U+FFFD, the character �.
    std::string decode(const Ids& ids) const {
        return repair_utf8(decode_bytes(ids), [](std::string_view) { return "\uFFFD"; });
    }
    /// One token, for people.
    std::string token_str(i64 id) const { return is_special(id) ? vocab.at(id) : show(vocab.at(id)); }
    std::vector<std::string> token_strs(const Ids& ids) const {
        std::vector<std::string> out;
        for (const i64 id : ids) out.push_back(token_str(id));
        return out;
    }

    // ---- save and load

    void save(const std::string& path) const {
        Json list = Json::array();
        for (const auto& [a, b] : merges) list.push_back(Json::array({a, b}));
        const Json from = Json::object({{"corpus_sha1", origin.corpus_sha1}, {"train_chars", origin.train_chars}, {"train_seconds", origin.train_seconds}});
        write_file(path, Json::object({{"type", "byte-level BPE"}, {"pattern_name", pattern.name}, {"pattern", pattern.regex}, {"meta", from}, {"special_tokens", special_tokens}, {"merges", list}}).dump());
    }
    static Tokenizer load(const std::string& path) {
        const Json j = Json::parse(read_file(path));
        std::vector<Pair> merges;
        for (const Json& p : j["merges"].items()) merges.push_back({p[0].integer(), p[1].integer()});
        std::vector<std::string> special;
        for (const Json& s : j["special_tokens"].items()) special.push_back(s.str());
        const Json& from = j["meta"];
        return Tokenizer(std::move(merges), pattern_named(j["pattern_name"].str()), std::move(special), {from["corpus_sha1"].str(), from["train_chars"].integer(), from["train_seconds"].number()});
    }

    std::vector<Pair> merges;        ///< the result of training, in the order learned
    Pattern pattern;
    std::vector<std::string> vocab;  ///< the bytes of every token
    std::vector<std::string> special_tokens;
    Origin origin;

  private:
    static constexpr i64 GONE = -1;  // a list node whose token was merged into its left neighbour
    std::unordered_map<Pair, i64, KeyHash> merged_id_;
    mutable std::unordered_map<std::string, Ids> cache_;
};

struct Message {
    std::string role, content;
};
/// ChatML, the chat template of GPT-3.5/4 and many open models (Qwen, ...). The model only ever sees
/// ONE token stream; roles and turn ends are marked with special tokens.
inline std::string render_chat(const std::vector<Message>& messages) {
    std::string out;
    for (const Message& m : messages) out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    return out + "<|im_start|>assistant\n";  // the model continues from here
}

// ---------------------------------------------------------------- 5. the corpus and the default tokenizer

inline const std::vector<std::string> CORPUS_FILES = {"rnn/input.txt",  "mlp/README.md",       "cnn/README.md",        "rnn/README.md",
                                                      "lstm/README.md", "attention/README.md", "transformer/README.md"};
inline constexpr i64 DEFAULT_VOCAB = 4096;

struct Corpus {
    std::string train, val;
};
/// All the files, one after the other: the first 90% of the characters to train, the rest held out.
inline Corpus load_corpus() {
    std::vector<std::string> docs;
    for (const std::string& file : CORPUS_FILES) docs.push_back(read_file(repo_path(file)));
    const std::string text = join(docs, "\n\n");
    std::string train = utf8_prefix(text, static_cast<std::size_t>(static_cast<double>(utf8_len(text)) * 0.9));
    std::string val = text.substr(train.size());
    return {std::move(train), std::move(val)};
}
/// Changes whenever the training text changes, so an outdated tokenizer is noticed.
inline std::string fingerprint(const std::string& text) { return hex(sha1(text)).substr(0, 12); }

/// The tiny corpus of bpe_visual.cpp and of the README's worked example.
inline const std::string TOY = "the cat sat on the mat. the hat! that cat ate the rat; the rats sat. cats hate hats.";

inline std::string default_path() { return repo_path("tokenizer/tokenizer.json"); }

/// The GPT-4-style tokenizer for this corpus. Loads tokenizer.json if it was trained on the current
/// text and has at least vocab_size tokens; otherwise trains it and saves it.
inline Tokenizer get_tokenizer(i64 vocab_size = DEFAULT_VOCAB) {
    const std::string text = load_corpus().train, path = default_path(), sha = fingerprint(text);
    const auto fits = [&](const Tokenizer& t) { return t.origin.corpus_sha1 == sha && t.pattern.name == GPT4.name && t.first_special() >= vocab_size; };
    if (file_exists(path))
        if (const Tokenizer saved = Tokenizer::load(path); fits(saved)) return saved.truncated(vocab_size);
    const i64 train_size = std::max(vocab_size, DEFAULT_VOCAB), chars = static_cast<i64>(utf8_len(text));
    print("(training the BPE tokenizer, V = {}, on {:,} chars; saving {})", train_size, chars, shown_path(path));
    const double t0 = now();
    std::vector<Pair> merges = train_bpe(text, train_size);
    const Tokenizer tok(std::move(merges), GPT4, SPECIAL_TOKENS, {sha, chars, round_to(now() - t0, 3)});
    tok.save(path);
    return tok.truncated(vocab_size);
}

}  // namespace tokenizer
