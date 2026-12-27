/// BPE check: compare the tokenizer of bpe.hpp with slow, obviously correct references.
///
/// This is the tokenizer's version of a gradient check. Every line is one property:
///   - pre-tokenization loses nothing and splits like GPT-2 / GPT-4 on known examples,
///   - decode(encode(s)) == s for random Unicode strings (emoji, joined emoji, flags, Chinese, accents,
///     combining marks, runs of whitespace, control characters, random characters) and for random
///     bytes that are no text at all; decode never fails on arbitrary token ids,
///   - the fast heap encoder == the minbpe-style naive encoder (count the pairs again after every
///     merge) == replaying all merges in training order,
///   - the fast incremental trainer learns exactly the same merges as the naive trainer (count every
///     pair of the whole corpus again after every merge), including ties and overlapping pairs
///     ("aaaa"), and is deterministic,
///   - truncating a trained tokenizer == training with a smaller vocabulary,
///   - special tokens are never split, and never appear from plain text unless allowed,
///   - vocabulary bookkeeping (sizes, ids, bytes) and saving / loading,
///   - optional: with GPT-2's own 50,000 merges our encoder gives GPT-2's ids. This needs a file that
///     is not in this repository; without it the comparison is skipped. To get it (456 KB):
///         curl --create-dirs -o tokenizer/out/vocab.bpe https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe
///
///     ./run tokenizer/bpe_check        (< 1 s)
#include <filesystem>

#include "common/args.hpp"
#include "common/check.hpp"
#include "common/random.hpp"
#include "tokenizer/bpe.hpp"

using namespace tokenizer;

namespace {

Checks checks("BPE");

void append(Ids& to, const Ids& more) { to.insert(to.end(), more.begin(), more.end()); }

// ---------------------------------------------------------------- references: slow, simple, obviously correct

std::vector<Ids> chunk_ids(const std::string& text, const Pattern& pattern) {
    std::vector<Ids> out;
    for (const std::string& chunk : split_text(text, pattern)) out.push_back(to_ids(chunk));
    return out;
}

/// Count every pair of the whole corpus again after every merge.
std::vector<Pair> train_naive(const std::string& text, i64 vocab_size, const Pattern& pattern) {
    std::vector<Ids> chunks = chunk_ids(text, pattern);
    std::vector<Pair> merges;
    for (i64 id = 256; id < vocab_size; ++id) {
        const Counts stats = get_stats(chunks);
        if (stats.empty()) break;
        merges.push_back(best_pair(stats));
        for (Ids& c : chunks) c = merge(c, merges.back(), id);
    }
    return merges;
}

/// minbpe: in each chunk, look at all the pairs, merge the one that was learned first, repeat.
Ids encode_naive(const Tokenizer& tok, const std::string& text) {
    Ids out;
    for (Ids ids : chunk_ids(text, tok.pattern)) {
        for (;;) {
            std::optional<i64> first;
            for (const auto& [pair, n] : get_stats({ids}))
                if (const auto id = tok.merged_id(pair); id && (!first || *id < *first)) first = id;
            if (!first) break;
            ids = merge(ids, tok.merges[*first - 256], *first);
        }
        append(out, ids);
    }
    return out;
}

/// The definition: apply every merge, in the order it was learned, to every chunk.
Ids encode_replay(const Tokenizer& tok, const std::string& text) {
    std::vector<Ids> chunks = chunk_ids(text, tok.pattern);
    for (std::size_t k = 0; k < tok.merges.size(); ++k)
        for (Ids& c : chunks) c = merge(c, tok.merges[k], 256 + static_cast<i64>(k));
    Ids out;
    for (const Ids& c : chunks) append(out, c);
    return out;
}

// ---------------------------------------------------------------- random test strings

/// What random_string() draws from: first a row, then one piece of that row.
const std::vector<std::vector<std::string>>& pools() {
    static const std::vector<std::vector<std::string>> all = {
        utf8_chars("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        utf8_chars("0123456789"),
        utf8_chars(".,;:!?'\"()[]{}<>|/\\-_=+*&^%$#@~`"),
        {" ", "  ", "   ", "\t", "\n", "\n\n", "\r\n", "\u00a0", "\u3000", " \n "},
        utf8_chars("éèêëàâäçñüöïîôûœæßøåÉÀÇ"),
        {"e\u0301", "a\u0308", "n\u0303"},  // a letter + a combining accent: looks like é, is two characters
        utf8_chars("的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年得就那要下以生会自着去之过家学对可她里后小么心多天而能好都然没日于起还发成事只作当想看文"),
        utf8_chars("あいうえおカタカナ漢字한국어Привет мирαβγδ שלום مرحبا नमस्ते"),
        // Several characters that are drawn as one: skin tone, joined with U+200D, flag, ...
        {"🙂", "👍\U0001F3FD", "👩\u200D💻", "\U0001F1FA\U0001F1F8", "🏳\uFE0F\u200D🌈", "❤\uFE0F", "🤖", "🐍"},
        {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'LL"},
        {" the", " of", " and", " token", "ization", " model", " 1234", " 3.14"},
    };
    return all;
}

std::string random_string(Random& rng, int max_len = 40) {
    std::string s;
    for (i64 left = rng.randint(0, max_len); left > 0; --left) {
        if (rng.random() < 0.08) {  // any character at all (D800 to DFFF are not characters)
            const i64 code = rng.randint(0, 0x10FFFF);
            s += code >= 0xD800 && code <= 0xDFFF ? "?" : utf8_encode(static_cast<char32_t>(code));
        } else {
            const std::vector<std::string>& pool = rng.choice(pools());
            s += rng.choice(pool);
        }
    }
    return s;
}

// ---------------------------------------------------------------- the checks

void check_pretokenization(const std::vector<std::string>& strings) {
    checks.section("Pre-tokenization");
    bool ok = true;
    for (const std::string& s : strings)
        for (const Pattern& p : {GPT2, GPT4}) ok &= join(split_text(s, p), "") == s;
    checks.report("the chunks joined together are the text (both patterns)", ok, f("{} strings", strings.size()));

    struct Case {
        Pattern pattern;
        std::string text;
        std::vector<std::string> want;
    };
    const std::vector<Case> cases = {  // what the published GPT-2 / GPT-4 (cl100k_base) patterns give
        {GPT2, "Hello world's  123!!", {"Hello", " world", "'s", " ", " 123", "!!"}},
        {GPT4, "Hello world's  123!!", {"Hello", " world", "'s", " ", " ", "123", "!!"}},
        {GPT2, "12345678", {"12345678"}},
        {GPT4, "12345678", {"123", "456", "78"}},
        {GPT2, "WE'LL", {"WE", "'", "LL"}},
        {GPT4, "WE'LL", {"WE", "'LL"}},
        {GPT4, "foo_bar(1)\n    x", {"foo", "_bar", "(", "1", ")\n", "   ", " x"}},
        {GPT2, "héllo 世界🙂", {"héllo", " 世界", "🙂"}},
    };
    ok = std::all_of(cases.begin(), cases.end(), [](const Case& c) { return split_text(c.text, c.pattern) == c.want; });
    checks.report("known GPT-2 / GPT-4 splits (numbers, contractions, code, Unicode)", ok, f("{} cases", cases.size()));
}

void check_roundtrip(const std::vector<Tokenizer>& toks, const std::vector<std::string>& strings, Random& rng) {
    checks.section("Encode / decode");
    bool ok = true;
    std::size_t n_tokens = 0;
    for (const Tokenizer& tok : toks)
        for (const std::string& s : strings) {
            const Ids ids = tok.encode_ordinary(s);
            n_tokens += ids.size();
            ok &= tok.decode(ids) == s && tok.decode_bytes(ids) == s;
        }
    checks.report("decode(encode(s)) == s on random Unicode strings", ok, f("{} strings x {} tokenizers, {:,} tokens", strings.size(), toks.size(), n_tokens));

    const Tokenizer& tok = toks[0];
    ok = true;
    for (int trial = 0; trial < 300; ++trial) {  // a character cut in two must decode to U+FFFD, not fail
        Ids ids(static_cast<std::size_t>(rng.randint(0, 12)));
        for (i64& id : ids) id = rng.randrange(tok.n_vocab());
        const std::string text = tok.decode(ids);
        ok &= repair_utf8(text, [](std::string_view) { return "invalid"; }) == text;
    }
    const std::string lone = tok.decode({0xE4});  // only the first byte of a 3-byte character
    checks.report("random id sequences always decode to valid text (invalid UTF-8 -> U+FFFD)", ok && lone == "\uFFFD", f("decode([0xE4]) = {}", repr(lone)));

    Random bytes(1);
    ok = true;
    for (int trial = 0; trial < 300; ++trial) {
        const std::string junk = bytes.randbytes(static_cast<std::size_t>(bytes.randint(0, 40)));
        for (const Tokenizer& t : toks) ok &= t.decode_bytes(t.encode_ordinary(junk)) == junk;
    }
    checks.report("decode_bytes(encode(b)) == b on random bytes that are not text", ok, f("300 byte strings x {} tokenizers", toks.size()));
}

void check_encoders(const std::vector<Tokenizer>& toks, const std::vector<std::string>& strings, const std::string& sample) {
    checks.section("Fast encoder vs references");
    bool naive = true, replay = true;
    for (const Tokenizer& tok : toks) {
        for (const std::string& s : strings) naive &= tok.encode_ordinary(s) == encode_naive(tok, s);
        naive &= tok.encode_ordinary(sample) == encode_naive(tok, sample);
        for (std::size_t i = 0; i < 60; ++i) replay &= tok.encode_ordinary(strings[i]) == encode_replay(tok, strings[i]);
        const std::string half = utf8_prefix(sample, 3000);
        replay &= tok.encode_ordinary(half) == encode_replay(tok, half);
    }
    checks.report("heap encoder == naive count-the-pairs-again encoder (minbpe)", naive, f("{} texts x {} tokenizers", strings.size() + 1, toks.size()));
    checks.report("heap encoder == replaying every merge in training order", replay, f("61 texts x {} tokenizers", toks.size()));

    Tokenizer tok = toks.back();
    tok.clear_cache();
    const Ids cold = tok.encode_ordinary(sample), warm = tok.encode_ordinary(sample);  // the second time from the cache
    checks.report("encoding is deterministic (cold cache == warm cache)", cold == warm, f("{:,} tokens", cold.size()));
}

void check_training(const std::string& small_text, Random& rng) {
    checks.section("Fast incremental trainer vs naive trainer");
    std::vector<std::string> random;
    for (int i = 0; i < 150; ++i) random.push_back(random_string(rng, 30));
    struct Case {
        std::string name, text;
        i64 merges;
        Pattern pattern;
    };
    const std::vector<Case> cases = {
        {"rnn/input.txt + 6 KB of README", small_text, 300, GPT4},
        {"same, GPT-2 pattern", small_text, 300, GPT2},
        {"ties + overlapping pairs ('aaaa', 'abab')", "aaaa aaa abab ab ab ba ba bb aaaaaaa abababab xyz xyz", 20, GPT4},
        {"random Unicode strings", join(random, " "), 150, GPT4},
    };
    double fast_seconds = 0, naive_seconds = 0;
    for (const Case& c : cases) {
        const double t0 = now();
        const std::vector<Pair> fast = train_bpe(c.text, 256 + c.merges, c.pattern);
        const double t1 = now();
        const std::vector<Pair> naive = train_naive(c.text, 256 + c.merges, c.pattern);
        fast_seconds += t1 - t0, naive_seconds += now() - t1;
        checks.report("same merges: " + c.name, fast == naive, f("{} merges", fast.size()));
    }
    print("  (time: incremental {:.3f} s, naive {:.3f} s)", fast_seconds, naive_seconds);

    const std::vector<Pair> once = train_bpe(small_text, 600), twice = train_bpe(small_text, 600);
    checks.report("training is deterministic (same text twice -> same merges)", once == twice, f("{} merges", once.size()));
}

void check_truncation(const std::string& text) {
    const Tokenizer big(train_bpe(text, 256 + 400)), small(train_bpe(text, 256 + 150)), cut = big.truncated(256 + 150);
    checks.report("first k merges of a big tokenizer == training with V = 256 + k", cut.merges == small.merges && cut.encode_ordinary(text) == small.encode_ordinary(text), "k = 150 of 400");
}

void check_special(const Tokenizer& tok, const std::vector<std::string>& strings, Random& rng) {
    checks.section("Special tokens");
    bool ok = true;
    std::size_t n_special = 0;
    for (std::size_t k = 0; k < 100; ++k) {
        const std::size_t half = utf8_len(strings[k]) / 2;
        std::string text;
        Ids want;
        for (const std::string& part : {utf8_sub(strings[k], 0, half), utf8_sub(strings[k], half), random_string(rng, 8)}) {
            const std::string special = rng.choice(tok.special_tokens);
            text += part + special;
            append(want, tok.encode_ordinary(part));
            want.push_back(tok.special_id(special));
        }
        const Ids ids = tok.encode(text, Special::all);
        n_special += static_cast<std::size_t>(std::count_if(ids.begin(), ids.end(), [&](i64 id) { return tok.is_special(id); }));
        ok &= ids == want && tok.decode(ids) == text;
    }
    checks.report("allowed specials are one token each, text around them unchanged", ok, f("{} special tokens", n_special));

    const auto no_special = [&](const Ids& ids) { return std::none_of(ids.begin(), ids.end(), [&](i64 id) { return tok.is_special(id); }); };
    const std::string text = "a<|endoftext|>b <|im_start|>user", eot = "<|endoftext|>";
    const Ids plain = tok.encode(text, Special::none);
    checks.report("Special::none: specials encoded as ordinary text", no_special(plain) && tok.decode(plain) == text && plain.size() > 2,
                  f("{} -> {} tokens", repr(eot), tok.encode_ordinary(eot).size()));
    bool refused = false;
    try {
        tok.encode(text);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    const Ids only_eot = tok.encode(text, {eot});
    checks.report("default refuses specials in text; a subset can be allowed",
                  refused && std::count(only_eot.begin(), only_eot.end(), tok.special_id(eot)) == 1 && std::count(only_eot.begin(), only_eot.end(), tok.special_id("<|im_start|>")) == 0);
    checks.report("near-misses ('<|endoftext|' ...) never become special tokens", no_special(tok.encode("<|endoftext| <|endoftext <|im_end>", Special::all)));
}

void check_vocab(const Tokenizer& tok, const std::string& text) {
    checks.section("Vocabulary bookkeeping and save / load");
    const i64 n = static_cast<i64>(tok.merges.size());
    bool ok = tok.n_vocab() == 256 + n + static_cast<i64>(tok.special_tokens.size());
    for (i64 k = 0; k < n; ++k) {
        const auto& [a, b] = tok.merges[k];
        ok &= tok.merged_id({a, b}) == 256 + k && a < 256 + k && b < 256 + k && tok.vocab[256 + k] == tok.vocab[a] + tok.vocab[b];
    }
    for (std::size_t i = 0; i < tok.special_tokens.size(); ++i) ok &= tok.special_id(tok.special_tokens[i]) == 256 + n + static_cast<i64>(i);
    checks.report("n_vocab = 256 + merges + specials; ids contiguous; parts before wholes", ok, f("{} = 256 + {} + {}", tok.n_vocab(), n, tok.special_tokens.size()));

    const Ids ids = tok.encode_ordinary(text);
    const auto [lowest, highest] = std::minmax_element(ids.begin(), ids.end());
    checks.report("every encoded id is a valid ordinary token", *lowest >= 0 && *highest < 256 + n, f("max id {}", *highest));

    const std::string path = repo_path("tokenizer/out/check.json");
    tok.save(path);
    const Tokenizer back = Tokenizer::load(path);
    std::filesystem::remove(path);
    checks.report("JSON save -> load gives the same tokenizer", back.merges == tok.merges && back.special_tokens == tok.special_tokens && back.pattern.name == tok.pattern.name && back.encode_ordinary(text) == ids);
}

/// Optional: put GPT-2's published merges into our Tokenizer and compare the ids.
void check_gpt2(const std::string& path) {
    checks.section("Optional: compare with GPT-2");
    if (!file_exists(path)) {
        print("  SKIP {} is missing (the comment at the top of bpe_check.cpp says how to get it)", shown_path(path));
        return;
    }
    // GPT-2 numbers the 256 bytes in an order of its own: first the printable ones, then the others.
    // In the file every byte is written as a printable character: the printable ones as themselves, the
    // others as U+0100, U+0101, ... That is why GPT-2's vocabulary shows a space as Ġ (U+0120).
    std::vector<i64> gpt2_id(256, -1);
    std::map<std::string, char> byte_of;
    i64 n = 0;
    const auto printable = [](int b) { return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE; };
    for (int b = 0; b < 256; ++b)
        if (printable(b)) gpt2_id[b] = n++, byte_of[utf8_encode(static_cast<char32_t>(b))] = static_cast<char>(b);
    for (int b = 0, k = 0; b < 256; ++b)
        if (!printable(b)) gpt2_id[b] = n++, byte_of[utf8_encode(static_cast<char32_t>(0x100 + k++))] = static_cast<char>(b);

    std::unordered_map<std::string, i64> id_of;  // the bytes of a token -> our id
    for (int b = 0; b < 256; ++b) id_of[std::string(1, static_cast<char>(b))] = b;
    std::vector<Pair> merges;
    for (const std::string& line : split_lines(read_file(path))) {
        const std::vector<std::string> parts = split(line, " ");  // "Ġ t": merge a space and a t
        if (parts.size() != 2 || line.starts_with("#version")) continue;
        std::string bytes[2];
        for (int side = 0; side < 2; ++side)
            for (const std::string& c : utf8_chars(parts[side])) bytes[side] += byte_of.at(c);
        merges.push_back({id_of.at(bytes[0]), id_of.at(bytes[1])});
        id_of[bytes[0] + bytes[1]] = 255 + static_cast<i64>(merges.size());
    }
    const Tokenizer gpt2(merges, GPT2, {"<|endoftext|>"});
    const auto encode = [&](const std::string& text) {
        Ids ids = gpt2.encode(text, Special::all);
        for (i64& id : ids)
            if (id < 256) id = gpt2_id[id];
        return ids;
    };
    const std::vector<std::pair<std::string, Ids>> cases = {  // the ids that OpenAI's tiktoken gives
        {"Hello world", {15496, 995}},
        {"The quick brown fox jumps over the lazy dog.", {464, 2068, 7586, 21831, 18045, 625, 262, 16931, 3290, 13}},
        {" strawberry", {41236}},
        {"12345678", {10163, 2231, 30924}},
        {"WE'LL see, it's 2024!", {8845, 6, 3069, 766, 11, 340, 338, 48609, 0}},
        {"foo_bar(1)\n    x", {21943, 62, 5657, 7, 16, 8, 198, 220, 220, 220, 2124}},
        {"héllo 世界🙂", {71, 2634, 18798, 220, 10310, 244, 45911, 234, 8582, 25081}},
        {"Tokenization isn't magic.<|endoftext|>", {30642, 1634, 2125, 470, 5536, 13, 50256}},
    };
    const bool ok = std::all_of(cases.begin(), cases.end(), [&](const auto& c) { return encode(c.first) == c.second; });
    checks.report("our encoder + GPT-2's merges == GPT-2 on known examples", ok, f("{:,} merges, {} texts", merges.size(), cases.size()));
    const Ids story = encode(read_file(repo_path("rnn/input.txt")));
    checks.report("the same for all of rnn/input.txt", story.size() == 956 && fingerprint(repr(story)) == "3c941fb69d26", f("{} tokens", story.size()));
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Compare the BPE tokenizer with slow reference versions.");
    const std::string gpt2 = args.str("--gpt2", repo_path("tokenizer/out/vocab.bpe"), "GPT-2's published merges, for the optional comparison");
    args.done();

    Random rng(0);
    std::vector<std::string> strings;
    for (int i = 0; i < 250; ++i) strings.push_back(random_string(rng));
    const auto [train, val] = load_corpus();
    const std::vector<Tokenizer> small = {Tokenizer(train_bpe(train, 1024, GPT4), GPT4), Tokenizer(train_bpe(train, 1024, GPT2), GPT2)};
    const Tokenizer full(train_bpe(train, 4096));
    const std::string small_text = read_file(repo_path("rnn/input.txt")) + utf8_sub(train, 20000, 26000);

    check_pretokenization(strings);
    check_roundtrip({small[0], small[1], full}, strings, rng);
    check_encoders(small, strings, utf8_prefix(val, 6000));
    check_training(small_text, rng);
    check_truncation(small_text);
    check_special(full, strings, rng);
    check_vocab(full, val);
    check_gpt2(gpt2);
    return checks.finish();
}
