/// Watch byte-level BPE learn and apply merges, step by step, in your terminal.
///
/// You will see:
///   - text -> Unicode code points -> UTF-8 bytes (1 to 4 bytes per character),
///   - the pre-tokenization regex cutting the text into chunks (merges never cross them),
///   - the training loop on a tiny corpus, one merge at a time: the table of pair counts, the winning
///     pair, the new token, and the sequence shrinking,
///   - the learned merge table, and how a NEW word is encoded with it (always apply the
///     earliest-learned merge that is present),
///   - the real tokenizer (V = 4096, trained on ~178 KB by bpe.cpp) on a few sentences, with coloured
///     token boundaries: English, numbers, code, other languages, emoji.
///
/// Uses tokenizer/tokenizer.json if it matches the corpus, otherwise trains it first (< 1 s).
///
///     ./run tokenizer/bpe_visual                 (press Enter for the next step)
///     ./run tokenizer/bpe_visual --word " unhatted" --merges 12
///     ./run tokenizer/bpe_visual --no-pause
#include <set>

#include "common/args.hpp"
#include "common/term.hpp"
#include "tokenizer/bpe.hpp"

using namespace tokenizer;

namespace {

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 78) + "\n");
}

/// Tokens with visible boundaries: background colours that alternate on a terminal, "|" between them
/// otherwise. The tokens at the places in `fresh` are new.
std::string boxes(const std::vector<std::string>& pieces, const std::set<std::size_t>& fresh = {}) {
    static const std::vector<std::string> background = {"153", "223", "194", "225", "230", "189"};  // pastel colours
    static const bool colored = !ansi("1", "").empty();
    std::string out;
    for (std::size_t k = 0; k < pieces.size(); ++k) {
        const bool is_new = fresh.count(k) != 0;
        if (colored) out += ansi(is_new ? "30;48;5;120;1" : "30;48;5;" + background[k % background.size()], pieces[k]);
        else out += (k ? "|" : "") + (is_new ? "[" + pieces[k] + "]" : pieces[k]);
    }
    return out;
}

std::string count_bar(i64 n, i64 top) {
    const int width = 20, full = std::max(1, static_cast<int>(round_even(static_cast<double>(n) / static_cast<double>(top) * width)));
    return repeat("█", full) + repeat("·", width - full);
}

/// The places where a sequence holds the token `id`.
std::set<std::size_t> places(const Ids& ids, i64 id) {
    std::set<std::size_t> at;
    for (std::size_t k = 0; k < ids.size(); ++k)
        if (ids[k] == id) at.insert(k);
    return at;
}

void step_1_bytes() {
    print("STEP 1: text is Unicode characters; computers store it as UTF-8 BYTES\n");
    print("   Every character has a code point (an integer up to 0x10FFFF). UTF-8 writes it");
    print("   with 1 byte (ASCII), 2 (accents, Greek, Cyrillic), 3 (most CJK) or 4 (emoji).\n");
    for (const std::string& c : utf8_chars("aé世🙂")) {
        std::vector<std::string> codes;
        for (const i64 b : to_ids(c)) codes.push_back(f("{:02X}", b));
        print("   {!r:5s} U+{:05X}  ->  {}   ({} byte{}: ids {})", c, static_cast<u32>(utf8_decode(c)[0]), cyan(join(codes, " ")), c.size(), c.size() > 1 ? "s" : "", to_ids(c));
    }
    print(dim("\n   Byte-level BPE starts from these 256 possible byte values: every string in"));
    print(dim("   every language (and any binary junk) can be encoded, with no <unk> token."));
    next_step();
}

/// Steps 2 to 4: learn merges from a tiny text. Returns a tokenizer that knows just these merges.
Tokenizer learn(const std::string& text, i64 n_merges) {
    const std::vector<std::string> chunks = split_text(text);
    const auto freq = tally(chunks);
    std::vector<std::string> shown, counts;
    for (const std::string& c : chunks) shown.push_back(show(c));
    for (const auto& [c, n] : most_common(freq)) counts.push_back(f("{!r}×{}", show(c), n));
    print("STEP 2: pre-tokenize with the GPT-4 regex: words (with their leading space),");
    print("        numbers (1-3 digits), punctuation runs, whitespace\n");
    print("   {}\n", repr(text));
    print("   {}", boxes(shown));
    print("\n   {} chunks, {} unique. Count each unique chunk once:\n", chunks.size(), freq.size());
    print("   {}", join(counts, "  "));
    print(dim("\n   Merges happen INSIDE chunks only, so 'cat.' can never become one token:"));
    print(dim("   ' cat' is learned once and reused before '.', '!', ' sat', ..."));
    next_step();

    std::vector<Ids> words;
    for (const auto& [c, n] : freq) words.push_back(to_ids(c));
    const std::vector<i64> weights = freq.values();
    Tokenizer tok({});
    std::size_t n_tokens = text.size();
    print("STEP 3: start from bytes. The whole text is a sequence of byte ids:\n");
    print("   {}", boxes(tok.token_strs(to_ids(text))));
    print("\n   {} tokens (= {} bytes). Vocabulary: 256 byte values. Now repeat:", cyan(std::to_string(n_tokens)), text.size());
    print("     1. count every adjacent pair (inside chunks, × chunk frequency)");
    print("     2. merge the most frequent pair into a NEW token id 256, 257, ...");
    next_step();

    for (i64 k = 0; k < n_merges; ++k) {
        const Counts stats = get_stats(words, weights);
        if (stats.empty()) {
            print("   (no pairs left: every chunk is a single token)");
            break;
        }
        const Pair pair = best_pair(stats);
        const i64 id = 256 + k, count = stats.at(pair);
        std::vector<std::pair<Pair, i64>> top(stats.begin(), stats.end());
        std::stable_sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        top.resize(std::min<std::size_t>(top.size(), 6));
        print("MERGE {}: pair counts (top {} of {} distinct pairs)\n", k + 1, top.size(), stats.size());
        for (const auto& [p, n] : top) {
            const std::string line = f("   {:16s} ({:3d},{:3d})  {} {:3d}", repr(tok.token_str(p.first)) + " + " + repr(tok.token_str(p.second)), p.first, p.second, count_bar(n, count), n);
            print(p == pair ? yellow(line) : line);
        }

        std::vector<Pair> merges = tok.merges;
        merges.push_back(pair);
        tok = Tokenizer(std::move(merges));
        for (Ids& w : words) w = merge(w, pair, id);
        const Ids now_ids = tok.encode_ordinary(text);
        const std::size_t removed = n_tokens - now_ids.size();
        print("\n   new token {} = {} + {} = {}\n", green(std::to_string(id)), repr(tok.token_str(pair.first)), repr(tok.token_str(pair.second)), green(repr(tok.token_str(id))));
        print("   {}", boxes(tok.token_strs(now_ids), places(now_ids, id)));
        // Two equal tokens overlap in a run: 'aaa' holds the pair (a, a) twice, but only one merge fits.
        const std::string why = static_cast<i64>(removed) == count ? "the count of the pair" : f("less than the count {}: in a run like 'aaa' the pairs overlap", count);
        print("\n   tokens: {} -> {}   (-{}, {}; vocabulary: {})", n_tokens, green(std::to_string(now_ids.size())), removed, why, 257 + k);
        n_tokens = now_ids.size();
        if (k < 4 || k == n_merges - 1) next_step();
        else print();
    }

    print("STEP 4: the result of training is just this ordered list of merges\n");
    print("   rank  new id   merge                   token");
    for (std::size_t k = 0; k < tok.merges.size(); ++k) {
        const auto [a, b] = tok.merges[k];
        print("   {:4d}  {:6d}   ({:3d},{:3d}) {!r:>7s} + {!r:<7s}  {}", k, 256 + k, a, b, tok.token_str(a), tok.token_str(b), green(repr(tok.token_str(256 + static_cast<i64>(k)))));
    }
    print("\n   {} bytes -> {} tokens: {:.2f} bytes per token. Real tokenizers learn 50k-200k merges", text.size(), n_tokens, static_cast<double>(text.size()) / static_cast<double>(n_tokens));
    print("   on terabytes of text.");
    print(dim("\n   Note 'the' at the very start is still th|e: without a leading space it is a"));
    print(dim("   different chunk from ' the', so it needs its own merges (and its own token)."));
    next_step();
    return tok;
}

void step_5_new_word(const Tokenizer& tok, const std::string& word) {
    print("STEP 5: encode a NEW chunk, {}, with the learned merges\n", repr(word));
    print("   Rule (tiktoken, minbpe): among the adjacent pairs present, apply the merge with");
    print("   the LOWEST rank (learned first), because that's the order training applied them.\n");
    Ids ids = to_ids(word);
    print("   bytes:  {}   {}", boxes(tok.token_strs(ids)), cyan(repr(ids)));
    for (;;) {
        std::set<i64> present;  // the tokens that some pair could merge into, lowest rank first
        each_pair(ids, [&](const Pair& p) {
            if (const auto id = tok.merged_id(p)) present.insert(*id);
        });
        if (present.empty()) break;
        std::vector<std::string> options;
        for (const i64 id : present) options.push_back(f("{!r}:{}", tok.token_str(id), id - 256));
        const i64 id = *present.begin();
        ids = merge(ids, tok.merges[id - 256], id);
        print("   rank {:2d}: {}   {}", id - 256, boxes(tok.token_strs(ids), places(ids, id)), dim("(present merges, by rank: " + join(options, ", ") + ")"));
    }
    print("\n   {} -> {} tokens {} = {}", repr(word), ids.size(), green(repr(ids)), tok.token_strs(ids));
    print(dim("   It never appeared in the training text, yet it is encoded from known pieces."));
    print(dim("   Worst case it falls back to single bytes, so nothing is ever 'unknown'."));
    next_step();
}

void step_6_real_tokenizer() {
    const Tokenizer tok = get_tokenizer(4096);
    print("STEP 6: the real tokenizer from bpe.cpp: {} merges learned from {:,} characters of", tok.merges.size(), tok.origin.train_chars);
    print("        ../rnn/input.txt and the earlier modules' READMEs (English Markdown)\n");
    const std::vector<std::string> samples = {"The keeper lit the lamp and watched the ships.",
                                              "Backpropagation computes the gradient of the loss.",
                                              "Tokenization? Untokenizable!",
                                              "12345 + 678 = 13023",
                                              "for (int i = 0; i < n; ++i)\n    sum += x[i];",
                                              "Le gardien alluma la lampe.",
                                              "灯塔看守人点亮了灯。",
                                              "🙂👍\U0001F3FD"};
    for (const std::string& s : samples) {
        const Ids ids = tok.encode(s);
        print("   {:3d} tokens / {:3d} bytes  {}", ids.size(), s.size(), boxes(tok.token_strs(ids)));
    }
    print(dim("\n   Frequent English words are one token (with their leading space). Rare words,"));
    print(dim("   numbers and other languages split into pieces, down to raw bytes (\\xNN = one"));
    print(dim("   byte of a multi-byte character): the same meaning costs more tokens."));
    const Ids ids = tok.encode(samples[0]);
    print("\n   ids {}\n   decode -> {}", cyan(repr(ids)), repr(tok.decode(ids)));
    next_step();
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Watch byte-level BPE learn and apply merges, one step at a time.");
    const std::string text = args.str("--text", TOY, "the tiny training corpus for steps 2-4");
    const i64 n_merges = args.integer("--merges", 10, "how many merges to learn");
    const std::string word = args.str("--word", " thats", "a new word to encode in step 5");
    if (args.flag("--no-pause", "do not wait for Enter between the steps")) no_pause();
    args.done();
    if (text.empty()) return 0;

    step_1_bytes();
    const Tokenizer tok = learn(text, n_merges);
    step_5_new_word(tok, word);
    step_6_real_tokenizer();

    print("RECAP\n");
    print("  * Tokens = byte sequences. Start with the 256 bytes, so any text can be encoded.");
    print("  * Training: count adjacent pairs, merge the most frequent, repeat V - 256 times.");
    print("  * The regex splits text first: no token spans a word + punctuation boundary.");
    print("  * Encoding: apply the learned merges in rank order. Decoding: concatenate bytes;");
    print("    bytes that are not a complete character are shown as U+FFFD.");
    print("  * The model only ever sees the ids: it never sees letters, digits or spaces.");
    print("\nNext: README sections 3-5, then ./run tokenizer/bpe_check and ./run tokenizer/why_tokenization");
}
