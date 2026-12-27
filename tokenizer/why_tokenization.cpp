/// Print the numbers of why_tokenization.hpp: what each kind of token costs, Zipf's law, and five ways
/// in which tokenization makes a language model fail.
///
///     ./run tokenizer/why_tokenization        (~1 s)
#include "tokenizer/why_tokenization.hpp"

using namespace tokenizer;

namespace {

std::string pieces(const Tokenizer& tok, const std::string& text) { return join(tok.token_strs(tok.encode_ordinary(text)), "|"); }

/// The first n tokens of a list, in quotes.
std::string examples(const Tokenizer& tok, const Ids& ids, std::size_t n) {
    std::vector<std::string> out;
    for (const i64 id : Ids(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(std::min(n, ids.size())))) out.push_back(repr(tok.token_str(id)));
    return join(out, ", ");
}

std::string params(double n) { return n >= 1e6 ? f("{:.1f}M", n / 1e6) : f("{:.0f}k", n / 1e3); }

void units(const Tokenizer& full, const Tokenizer& tok, const Corpus& text) {
    print("1. UNITS: compression, open vocabulary, and the cost of a big vocabulary\n");
    const std::vector<Scheme> rows = compression_table(full, text);
    print("  {:30s}{:>6s}{:>10s}{:>10s}{:>10s}{:>10s}{:>10s}{:>11s}{:>8s}{:>10s}", "scheme", "V", "train tok", "bytes/tok", "val b/tok", "val <unk>", "256 tok =", "2·V·d d=64", "d=768", "tok/entry");
    for (const Scheme& r : rows)
        print("  {:30s}{:6d}{:10,d}{:10.2f}{:10.2f}{:10.1%}{:8.0f} B{:>11s}{:>8s}{:10.0f}", r.name, r.V, r.train_tokens, r.train_bpt(), r.val_bpt(), r.unk_share(), 256 * r.val_bpt(),
              params(r.table_params(64)), params(r.table_params(768)), r.per_entry());
    print("\n  bytes/tok: compression (higher = shorter sequences). val <unk>: share of held-out");
    print("  bytes a closed vocabulary must replace by <unk>. 256 tok =: how many bytes of text");
    print("  a 256-token context window holds. 2·V·d: embedding + output-head parameters");
    print("  (our mini-GPT's 2 blocks at d=64 have {}; GPT-2 small's 12 blocks have {:.0f}M).", params(static_cast<double>(block_params(64, 2))), static_cast<double>(block_params(768, 12)) / 1e6);
    print("  tok/entry: training tokens per vocabulary entry (how much data each embedding gets).");
    const Scheme &big = rows[rows.size() - 2], &all = rows.back();
    print("  Held-out compression grows slower than train compression ({:.2f} vs {:.2f} at V={},", big.train_bpt(), big.val_bpt(), big.V);
    print("  {:.2f} vs {:.2f} at V={}): late merges memorize rare strings of the training text.", all.train_bpt(), all.val_bpt(), all.V);

    print("\n  Why pre-tokenize? The same V=4096 BPE trained on whole lines (no regex):");
    const Tokenizer lines(train_bpe(text.train, 4096, LINES), LINES);
    const auto bpt = [](const Tokenizer& t, const std::string& s) { return Scheme::ratio(s.size(), t.encode_ordinary(s).size()); };
    const Ids glued = learned_where(lines, glues_words);
    print("     bytes/token train {:.2f}, val {:.2f}   (GPT-4 regex: train {:.2f}, val {:.2f})", bpt(lines, text.train), bpt(lines, text.val), bpt(tok, text.train), bpt(tok, text.val));
    print("     {:,} of {:,} learned tokens glue a word to the next one (GPT-4 regex: {}), e.g. {}", glued.size(), lines.merges.size(), learned_where(tok, glues_words).size(), examples(lines, glued, 8));
    for (const std::string w : {" keeper.", " keeper's"}) print("     {!r:12s} lines: {:18s} regex: {}", w, pieces(lines, w), pieces(tok, w));
    print("     Without the regex, BPE compresses this text better but spends half its vocabulary on");
    print("     word+space+punctuation combinations: 'the␣', '.␣', ',␣' instead of reusable words.");
}

void zipf(const Tokenizer& tok, const Zipf& z) {
    print("\n2. ZIPF: a few tokens are everywhere, most are rare\n");
    std::vector<std::string> top;
    for (std::size_t k = 0; k < 8; ++k) top.push_back(f("{!r} {}", tok.token_str(z.top[k]), z.counts[z.top[k]]));
    print("  V = 4096 on the training text: {:,} tokens. Most frequent: {}", z.ids.size(), join(top, ", "));
    print("  log-log slope of count vs rank (ranks 10-1000): {:.2f} (Zipf's law: about -1)", z.slope);
    print("  {:,} of the {:,} learned tokens occur <= 5 times; {} occur ZERO times as themselves, e.g. {}", z.rare, tok.merges.size(), z.zero.size(), examples(tok, z.zero, 6));
    print("  A zero-count token was a stepping stone: it existed only to build a longer token");
    print("  that always swallows it. Its input embedding row never gets a gradient (only weight");
    print("  decay), so if a user ever sends it, the model sees an untrained vector ('glitch token').");
}

void failure_modes(const Tokenizer& tok, const std::string& train, const Zipf& z) {
    print("\n3. FAILURE MODES\n");
    print("  a) Counting letters: the model sees ids, not characters");
    for (const std::string w : {" strawberry", " lighthouse", " backpropagation", " Mississippi"}) print("     {!r:20s} -> {:28s} {}", w, pieces(tok, w), tok.encode_ordinary(w));
    print("     'How many r in strawberry?' needs the spelling of each token, which is stored");
    print("     (if at all) somewhere in its embedding, not in the input.");

    print("\n  b) Numbers (all 4-digit numbers 1000-9999, our V=4096 tokenizers)");
    const Tokenizer gpt2(train_bpe(train, 4096, GPT2), GPT2);
    for (const auto& [name, t] : {std::pair{"GPT-2 regex", &gpt2}, {"GPT-4 regex", &tok}}) {
        const DigitSplits d = digit_splits(*t);
        std::vector<std::string> top;
        for (const auto& [shape, n] : most_common(d.shapes, 4)) top.push_back(f("{} digits {}x (e.g. {})", shape, n, d.examples.at(shape)));
        print("     {}: {} different split shapes. Most common: {}", name, d.shapes.size(), join(top, ", "));
    }
    for (const std::string n : {"1999", "2023", "2024", "3.14159", "1000000"}) print("     {:>8s}: GPT-2 regex {:14s} GPT-4 regex {}", n, pieces(gpt2, n), pieces(tok, n));
    print("     Column addition needs aligned digits; with inconsistent chunks the same digit");
    print("     position lands in a different token every time. GPT-4 caps chunks at 3 digits;");
    print("     LLaMA-1/2 split every digit; some models even split right-to-left.");

    print("\n  c) Same word, different tokens");
    std::vector<std::string> variants;
    for (const std::string v : {"the", " the", "The", " The", " THE", "the."}) variants.push_back(f("{!r} -> {}", v, tok.token_strs(tok.encode_ordinary(v))));
    print("     {}", join(variants, "   "));
    const std::set<std::string> known(tok.vocab.begin() + 256, tok.vocab.begin() + tok.first_special());
    std::vector<std::string> both;
    for (const std::string& w : known)  // a set is sorted
        if (scan::run(w, 0, Kind::letter) == w.size() && known.count(" " + w)) both.push_back(repr(w));
    print("     {} words exist as both 'w' and ' w' tokens (e.g. {}): unrelated ids, so the", both.size(), join({both.begin(), both.begin() + 6}, ", "));
    print("     model must learn separately that they mean the same thing.");

    print("\n  d) The same sentence in other languages (English-trained V=4096 tokenizer)");
    print("     {:10s}{:>6s}{:>6s}{:>7s}{:>11s}", "", "chars", "bytes", "tokens", "vs English");
    for (const LanguageCost& r : language_costs(tok)) print("     {:10s}{:6d}{:6d}{:7d}{:10.1f}x", r.language, r.chars, r.bytes, r.tokens, r.ratio);
    print("     (* not translations: code and emoji for comparison.)");
    print("     Same meaning, up to several times the tokens: more cost per request, less text per");
    print("     context window, and fewer training tokens per idea (Petrov et al. 2023).");

    print("\n  e) Trailing whitespace");
    for (const std::string p : {"The answer is", "The answer is "}) print("     {!r:18s} -> {}", p, pieces(tok, p));
    const Dict<std::string, i64> after = after_lone_space(tok, z.ids);
    i64 total = 0;
    std::vector<std::string> list;
    for (const auto& [kind, n] : most_common(after)) total += n, list.push_back(f("{} {:,}", kind, n));
    print("     In training, the lone ' ' token (id 32) appears {:,} times. Next token starts with: {}", total, join(list, ", "));
    print("     A letter almost never follows it (the regex glues the space to the word: ' answer'),");
    print("     so a prompt ending in a space asks the model to continue from a state it has");
    print("     barely seen. Strip trailing spaces from prompts (or use 'token healing').");
}

}  // namespace

int main() {
    const Corpus text = load_corpus();
    const Tokenizer full(train_bpe(text.train, 100'000));  // merge until every chunk is one token
    const Tokenizer tok = get_tokenizer(4096);
    if (tok.merges != full.truncated(4096).merges) throw std::logic_error("a truncated tokenizer differs from a small one");
    print("corpus: train {:,} bytes, held-out val {:,} bytes (GPT-4 regex; merging ran out of pairs after {:,} merges)\n", text.train.size(), text.val.size(), full.merges.size());
    units(full, tok, text);
    const Zipf z = zipf_stats(tok, text.train);
    zipf(tok, z);
    failure_modes(tok, text.train, z);
}
