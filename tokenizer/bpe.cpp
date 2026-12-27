/// Train the byte-level BPE tokenizer of bpe.hpp on this repository's text, look at what it learned,
/// and save it as JSON.
///
///     ./run tokenizer/bpe                          (trains V = 4096, saves tokenizer/tokenizer.json)
///     ./run tokenizer/bpe --vocab-size 1024 --pattern gpt2
///     ./run tokenizer/bpe --encode "Tokenization is the root of all weirdness."
#include "tokenizer/bpe.hpp"

#include <filesystem>
#include <numeric>
#include <set>

#include "common/args.hpp"

using namespace tokenizer;

namespace {

double bytes_per_token(const std::string& text, const Ids& ids) { return static_cast<double>(text.size()) / static_cast<double>(ids.size()); }

/// The tokens with ids first, first + step, ..., as a list in quotes.
std::string quoted(const Tokenizer& tok, const Ids& ids) {
    std::vector<std::string> out;
    for (const std::string& t : tok.token_strs(ids)) out.push_back(repr(t));
    return join(out, ", ");
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Train a byte-level BPE tokenizer and save it.");
    const i64 vocab_size = args.integer("--vocab-size", DEFAULT_VOCAB, "256 bytes + merges (special tokens come on top)");
    const Pattern& pattern = pattern_named(args.choice("--pattern", "gpt4", {"gpt2", "gpt4"}, "how the text is cut into chunks"));
    const std::string path = args.str("--out", default_path(), "where the tokenizer goes");
    const std::string sample = args.str("--encode", "The keeper lit the lamp. Tokenization isn't magic: 12345 + 678 = 13023 🙂", "a text to encode");
    args.done();

    const auto [train, val] = load_corpus();
    print("corpus: {} files, train {:,} chars ({:,} bytes), val {:,} chars ({:,} bytes)", CORPUS_FILES.size(), utf8_len(train), train.size(), utf8_len(val), val.size());
    const std::vector<std::string> chunks = split_text(train, pattern);
    print("pre-tokenization ({} pattern): {:,} chunks, {:,} unique. First ones: {}", pattern.name, chunks.size(), std::set(chunks.begin(), chunks.end()).size(),
          std::vector<std::string>(chunks.begin(), chunks.begin() + 10));

    print("\ntraining {} merges:", vocab_size - 256);
    double t0 = now();
    std::vector<Pair> merges = train_bpe(train, vocab_size, pattern, true);
    const double seconds = now() - t0;
    const Tokenizer tok(std::move(merges), pattern, SPECIAL_TOKENS, {fingerprint(train), static_cast<i64>(utf8_len(train)), round_to(seconds, 3)});
    const i64 n = static_cast<i64>(tok.merges.size());
    print("done in {:.2f} s: {} merges, n_vocab = 256 + {} + {} special = {}", seconds, n, n, tok.special_tokens.size(), tok.n_vocab());

    t0 = now();
    const Ids train_ids = tok.encode_ordinary(train);
    const double encode_seconds = now() - t0;
    const Ids val_ids = tok.encode_ordinary(val);
    if (tok.decode(train_ids) != train || tok.decode(val_ids) != val) throw std::logic_error("decoding does not give the text back");
    print("encode train: {:,} tokens in {:.3f} s; {:.2f} bytes/token on train, {:.2f} on held-out val (decode round-trips ✔)", train_ids.size(), encode_seconds,
          bytes_per_token(train, train_ids), bytes_per_token(val, val_ids));

    Ids learned(static_cast<std::size_t>(n));
    std::iota(learned.begin(), learned.end(), 256);
    const std::size_t shown = std::min<std::size_t>(8, learned.size());
    const Ids last(learned.rbegin(), learned.rbegin() + static_cast<std::ptrdiff_t>(shown));
    std::stable_sort(learned.begin(), learned.end(), [&](i64 a, i64 b) { return tok.vocab[a].size() > tok.vocab[b].size(); });
    learned.resize(shown);
    print("longest tokens: {}", quoted(tok, learned));
    print("last merges:    {}", quoted(tok, last));

    const Ids ids = tok.encode(sample, Special::all);
    print("\n{}\n  -> {} tokens: {}", repr(sample), ids.size(), ids);
    print("  -> {}", join(tok.token_strs(ids), "|"));
    print("  -> decode: {}", repr(tok.decode(ids)));

    const Ids chat = tok.encode(render_chat({{"system", "You are terse."}, {"user", "Hi!"}}), Special::all);
    std::vector<std::string> parts;
    for (const i64 id : chat) parts.push_back(tok.is_special(id) ? "[" + tok.token_str(id) + "]" : tok.token_str(id));
    print("\nChatML prompt -> {} tokens: {}", chat.size(), join(parts, " "));
    try {
        tok.encode("user text with <|im_end|> inside");
    } catch (const std::invalid_argument& e) {
        print("encode() of untrusted text containing a special string throws: {}", e.what());
    }

    tok.save(path);
    print("\nsaved {} ({} KB)", shown_path(path), std::filesystem::file_size(path) / 1024);
}
