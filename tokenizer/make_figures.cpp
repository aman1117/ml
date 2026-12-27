/// Draw the pictures used in tokenizer/README.md (saved to tokenizer/images/).
///
/// Every number in every figure is computed here, with the code of this folder:
///   - utf8_bytes        characters -> code points -> UTF-8 bytes -> bits
///   - bpe_merges        the training loop on the toy corpus of bpe_visual.cpp
///   - token_boundaries  the same text cut by bytes, BPE-512 and BPE-4096
///   - compression       bytes/token, embedding cost and data per token vs vocabulary size
///   - zipf              token frequencies of the V = 4096 tokenizer on its training text
///   - failure_modes     letters, digits, other languages, leading and trailing spaces
///   - bpb_curves        characters vs BPE mini-GPTs in bits per byte (from bpe_autograd.bin; if that
///                       file is missing, the three models are trained first, which takes a few minutes)
///
///     ./run tokenizer/make_figures        (< 1 s once bpe_autograd.bin exists)
#include <set>

#include "common/parallel.hpp"
#include "common/plot.hpp"
#include "tokenizer/bpe_autograd.hpp"
#include "tokenizer/why_tokenization.hpp"

using namespace tokenizer;
using namespace lab::plot;

namespace {

const std::vector<std::string> PALETTE = {"#cfe2f3", "#fde2c4", "#d5ecd0", "#f6d5e5", "#fff2b3", "#e1d8f0"};
const std::string NEW = "#7bd389", BLUE = "#1f77b4", ORANGE = "#ff7f0e", RED = "#d62728", GREEN = "#2ca02c", PURPLE = "#9467bd", GREY = "#555555", EDGE = "#777777";

void save(Figure& fig, const std::string& name) { fig.save("tokenizer/images/" + name + ".svg"); }

/// Text to draw as it is: "$" would start a formula.
std::string plain(const std::string& s) { return replace_all(s, "$", "\\$"); }

/// A panel without axes, `width` x `height` units large. With the panel as wide as a figure of
/// (width + 12) / 72 inches, one unit is one point, so boxes can be made to fit their text.
void blank(Axes& ax, double width, double height) { ax.set_xlim(0, width).set_ylim(0, height).axis_off(); }

/// Draw tokens as coloured boxes side by side, as wide as their text. Returns the right end.
double token_row(Axes& ax, double x, double y, const std::vector<std::string>& tokens, double size = 11, const std::set<std::size_t>& fresh = {}) {
    for (std::size_t k = 0; k < tokens.size(); ++k) {
        const double w = 0.602 * size * static_cast<double>(utf8_len(tokens[k])) + 0.6 * size;
        ax.rect(x, y - size, w, 2 * size, fc(fresh.count(k) ? NEW : PALETTE[k % PALETTE.size()]), ec(EDGE), lw(0.7), rounding(3), no_clip());
        ax.text(x + w / 2, y, plain(tokens[k]), ha("center"), va("center"), fontsize(size), mono());
        x += w + 1.8;
    }
    return x;
}

// ---------------------------------------------------------------- 1. UTF-8

void fig_utf8() {
    const std::string text = "héllo 世界 🙂";
    const std::vector<std::string> by_length = {"", PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]};
    const double cell = 42, left = 92, width = 936;
    Figure fig((width + 12) / 72, 4.2);
    Axes& ax = fig.axes();
    blank(ax, width, 264);
    ax.set_ylim(18, 264);
    double x = left;
    for (const std::string& c : utf8_chars(text)) {
        const double w = cell * static_cast<double>(c.size()) - 3;
        ax.rect(x, 200, w, 58, fc("white"), ec("#333333"), lw(1.3), rounding(5), no_clip());
        ax.text(x + w / 2, 236, c == " " ? "␣" : c, ha("center"), va("center"), fontsize(20));
        ax.text(x + w / 2, 211, f("U+{:X}", static_cast<u32>(utf8_decode(c)[0])), ha("center"), va("center"), fontsize(9.5), color(GREY));
        for (std::size_t k = 0; k < c.size(); ++k) {
            const auto byte = static_cast<unsigned char>(c[k]);
            const double at = x + cell * static_cast<double>(k), mid = at + (cell - 3) / 2;
            ax.rect(at, 144, cell - 3, 44, fc(by_length[c.size()]), ec(EDGE), lw(0.8), rounding(4), no_clip());
            ax.text(mid, 174, f("{:02X}", byte), ha("center"), va("center"), fontsize(14), mono());
            ax.text(mid, 154, std::to_string(byte), ha("center"), va("center"), fontsize(10), color(GREY));
            // The bits that say what kind of byte this is: everything up to the first 0.
            const std::string bits = f("{:08b}", byte);
            const std::size_t marker = bits.find('0') + 1;
            for (std::size_t b = 0; b < 8; ++b) {
                const double bx = mid + (static_cast<double>(b % 4) - 1.5) * 7.2, by = b < 4 ? 128 : 114;
                if (b < marker) ax.text(bx, by, bits.substr(b, 1), ha("center"), va("center"), fontsize(11), mono(), bold(), color(RED));
                else ax.text(bx, by, bits.substr(b, 1), ha("center"), va("center"), fontsize(11), mono(), color("#888888"));
            }
        }
        x += w + 3 + 10;
    }
    ax.text(left - 8, 229, "characters\n(code points)", ha("right"), va("center"), fontsize(11));
    ax.text(left - 8, 166, "UTF-8 bytes\n(hex, decimal)", ha("right"), va("center"), fontsize(11));
    ax.text(left - 8, 121, "the same byte\nin 8 bits", ha("right"), va("center"), fontsize(11));
    ax.text(width / 2, 82, "Red: what kind of byte it is.   0: a character of 1 byte   110: the first of 2   1110: the first of 3   11110: the first of 4   10: a following byte", ha("center"), va("center"),
            fontsize(11), color(RED));
    ax.text(width / 2, 56, f("{} characters → {} bytes.   1 byte: ASCII   2: accents, Greek, Cyrillic, Arabic   3: most CJK, Devanagari   4: emoji", utf8_len(text), text.size()), ha("center"), va("center"), fontsize(11.5));
    ax.text(width / 2, 30, "Byte-level BPE starts from the 256 byte values: any string can be encoded, nothing is ever <unk>.", ha("center"), va("center"), fontsize(11.5), italic());
    fig.suptitle("Unicode text is stored as UTF-8 bytes (1 to 4 per character)");
    save(fig, "utf8_bytes");
}

// ---------------------------------------------------------------- 2. the training loop

void fig_merges() {
    const int n_merges = 6;
    const std::vector<std::string> chunks = split_text(TOY);
    const std::vector<Pair> merges = train_bpe(TOY, 256 + n_merges);
    const Tokenizer tok(merges);
    std::vector<Ids> words;
    for (const std::string& c : chunks) words.push_back(to_ids(c));
    const std::string shown = TOY.substr(0, 44);  // draw the start of the text, but learn from all of it

    const double left = 188, width = 940, step = 42, top = step * (n_merges + 1);
    Figure fig((width + 12) / 72, (top + 78) / 72);
    Axes& ax = fig.axes();
    blank(ax, width, top + 34);
    ax.text(0, top + 14, f("Training text ({} bytes, {} regex chunks): {}", TOY.size(), chunks.size(), repr(TOY)), va("center"), fontsize(11.5), mono());
    for (int k = 0; k <= n_merges; ++k) {
        const double y = top - 22 - step * k;
        const Ids ids = tok.truncated(256 + k).encode_ordinary(shown);
        std::set<std::size_t> fresh;
        for (std::size_t i = 0; i < ids.size(); ++i)
            if (k > 0 && ids[i] == 255 + k) fresh.insert(i);
        if (k > 0) {
            const Pair pair = merges[k - 1];
            const i64 count = get_stats(words).at(pair);
            for (Ids& w : words) w = merge(w, pair, 255 + k);
            ax.text(left - 10, y, f("merge {}: {!r} + {!r}\n→ {} = {!r}, count {}", k, tok.token_str(pair.first), tok.token_str(pair.second), 255 + k, tok.token_str(255 + k), count), ha("right"), va("center"), fontsize(10.5), mono());
        } else {
            ax.text(left - 10, y, "the bytes", ha("right"), va("center"), fontsize(11.5));
        }
        const double end = token_row(ax, left, y, tok.token_strs(ids), 11, fresh);
        ax.text(end + 8, y, f("{} tokens", ids.size()), va("center"), fontsize(11), color(GREY));
    }
    fig.suptitle("BPE training: merge the most frequent pair of neighbours, repeat (green = the new token; first 44 characters shown)", fontsize(14));
    save(fig, "bpe_merges");
}

// ---------------------------------------------------------------- 3. token boundaries

void fig_boundaries(const Tokenizer& tok) {
    const std::vector<std::string> lines = {"The keeper lit the lamp. Backpropagation computes", "the gradient: dW = x.T @ dy  (12345 tokens!)", "Le gardien alluma la lampe. 灯塔"};
    const std::vector<std::pair<std::string, Tokenizer>> setups = {{"bytes (V = 256)", tok.truncated(256)}, {"BPE-512", tok.truncated(512)}, {"BPE-4096", tok}};
    const double width = 770, block = 122;
    Figure fig((width + 12) / 72, (3 * block + 46) / 72);
    Axes& ax = fig.axes();
    blank(ax, width, 3 * block);
    double y = 3 * block;
    for (const auto& [name, t] : setups) {
        std::size_t n_tokens = 0, n_bytes = 0;
        std::vector<Ids> ids;
        for (const std::string& line : lines) ids.push_back(t.encode_ordinary(line)), n_tokens += ids.back().size(), n_bytes += line.size();
        ax.text(0, y - 14, f("{}: {} tokens for {} bytes ({:.2f} bytes/token)", name, n_tokens, n_bytes, static_cast<double>(n_bytes) / static_cast<double>(n_tokens)), va("center"), fontsize(12.5), bold());
        for (std::size_t k = 0; k < ids.size(); ++k) token_row(ax, 0, y - 40 - 28 * static_cast<double>(k), t.token_strs(ids[k]));
        y -= block;
    }
    fig.suptitle("Token boundaries (each box is one token; ␣ = space, \\xNN = one byte of a multi-byte character)", fontsize(13));
    save(fig, "token_boundaries");
}

// ---------------------------------------------------------------- 4. vocabulary size

void fig_compression(const std::vector<Scheme>& rows) {
    const Scheme &words = rows[0], &chars = rows[1];
    Vec V, train, val, per_entry;
    for (std::size_t k = 2; k < rows.size(); ++k)
        V.push_back(static_cast<double>(rows[k].V)), train.push_back(rows[k].train_bpt()), val.push_back(rows[k].val_bpt()), per_entry.push_back(rows[k].per_entry());
    Figure fig(14, 4.9);
    const auto ax = fig.subplots(1, 3);
    ax[0]->plot(V, train, "o-", color(BLUE), lw(2), label("BPE, training text")).plot(V, val, "s-", color(RED), lw(2), label("BPE, held-out text"));
    ax[0]->scatter({static_cast<double>(words.V)}, {words.val_bpt()}, marker("*"), ms(15), color(PURPLE), zorder(3), label(f("words: {:.2f}, but {:.0%} of\nthe held-out bytes are <unk>", words.val_bpt(), words.unk_share())));
    ax[0]->scatter({static_cast<double>(chars.V)}, {chars.val_bpt()}, marker("D"), ms(8), color("#7f7f7f"), zorder(3), label(f("characters (V = {})", chars.V)));
    for (std::size_t k = 0; k < V.size(); ++k) ax[0]->text(V[k], val[k], f("{:.2f}", val[k]), offset(6, -13), fontsize(10), color(RED));
    ax[0]->set_xscale("log", 2).set_xlim(90, 13000).set_ylim(0.7, 4.75).set_xlabel("vocabulary size V").set_ylabel("bytes per token (compression)");
    ax[0]->set_title("Bigger V → fewer, longer tokens").legend(loc("upper left"));

    const Vec sizes = {128, 256, 512, 1024, 2048, 4096, 8192, 32768, 50257, 100277, 200000};
    const auto share = [&](i64 d, i64 blocks) {  // of all parameters, in %
        Vec out;
        for (const double v : sizes) out.push_back(100 * 2 * v * static_cast<double>(d) / (2 * v * static_cast<double>(d) + static_cast<double>(block_params(d, blocks))));
        return out;
    };
    ax[1]->plot(sizes, share(64, 2), "o-", color(GREEN), lw(2), ms(4.5)).plot(sizes, share(768, 12), "o-", color(ORANGE), lw(2), ms(4.5));
    ax[1]->text(150, 86, f("d = 64\n(our mini-GPT,\n2 blocks: {:.0f}k)", static_cast<double>(block_params(64, 2)) / 1e3), va("center"), fontsize(10.5), color(GREEN));
    ax[1]->text(9000, 42, f("d = 768\n(GPT-2 small,\n12 blocks: {:.0f}M)", static_cast<double>(block_params(768, 12)) / 1e6), ha("right"), va("center"), fontsize(10.5), color("#c25e00"));
    for (const auto& [v, name] : {std::pair{50257.0, "GPT-2"}, {100277.0, "GPT-4"}, {200000.0, "GPT-4o"}}) {
        ax[1]->axvline(v, color("#bbbbbb"), lw(1), ls(":"));
        ax[1]->text(v, 3, name, rotation(90), fontsize(10), color("#777777"), ha("right"), va("bottom"));
    }
    ax[1]->set_xscale("log", 2).set_xticks({128, 512, 2048, 8192, 32768, 131072}, {"128", "512", "2k", "8k", "33k", "131k"}).set_ylim(0, 104).set_xlabel("vocabulary size V").set_ylabel("% of parameters in wte + lm_head (2·V·d)").set_title("…but the embedding tables grow like V·d");

    ax[2]->plot(V, per_entry, "o-", color("#8c564b"), lw(2));
    for (std::size_t k = 0; k < V.size(); ++k) ax[2]->text(V[k], per_entry[k], f("{:.0f}", per_entry[k]), offset(6, 5), fontsize(10));
    ax[2]->set_xscale("log", 2).set_yscale("log").set_xlim(200, 12000).set_ylim(4, 1200).set_xlabel("vocabulary size V").set_ylabel("training tokens per vocabulary entry").set_title("…and each token gets less training data");
    fig.suptitle(f("Vocabulary size trade-offs, measured on our {:.0f} KB corpus (why_tokenization)", static_cast<double>(rows[0].train_bytes) / 1e3));
    save(fig, "compression");
}

// ---------------------------------------------------------------- 5. Zipf

void fig_zipf(const Tokenizer& tok, const Zipf& z) {
    Figure fig(13.5, 5);
    const auto ax = fig.subplots(1, 2);
    Vec rank, count;  // every rank up to 100, then 60 per factor of 10: more dots would only overlap
    const double n = static_cast<double>(z.sorted.size());
    for (double r = 1; r <= n; r = std::max(r + 1, std::floor(r * std::pow(10, 1.0 / 60)))) rank.push_back(r), count.push_back(static_cast<double>(z.sorted[static_cast<std::size_t>(r) - 1]));
    ax[0]->plot(rank, count, "o", ms(3.2), color(BLUE), label("token count (V = 4096, training text)"));
    const double c = static_cast<double>(z.sorted[9]) * 10;  // a line of slope -1 through rank 10
    ax[0]->plot({1, n}, {c, c / n}, "--", color("#888888"), lw(1.5), label("Zipf's law: count = C / rank"));
    ax[0]->set_xscale("log").set_yscale("log").set_xlabel("rank (1 = the most frequent token)").set_ylabel("occurrences in the training text");
    ax[0]->set_title(f("Zipf's law: fitted slope {} (ranks 10-1000)", replace_all(f("{:.2f}", z.slope), "-", "−"))).legend(loc("upper right"), fontsize(10.5));
    std::string top = "most frequent:";
    for (int k = 0; k < 6; ++k) top += f("\n{}. {:8s} {:5d}", k + 1, repr(tok.token_str(z.top[k])), z.counts[z.top[k]]);
    ax[0]->text(0.03, 0.04, plain(top), axes_coords(), va("bottom"), fontsize(10), mono(), bbox("white", "#bbbbbb", 0.5));

    const std::vector<i64> upto = {0, 1, 2, 5, 10, 20, 50, 100};  // the last count in each bar
    const std::vector<std::string> names = {"0", "1", "2", "3-5", "6-10", "11-20", "21-50", "51-100", ">100"};
    Vec bars(names.size());
    for (i64 id = 256; id < tok.first_special(); ++id) ++bars[static_cast<std::size_t>(std::lower_bound(upto.begin(), upto.end(), z.counts[id]) - upto.begin())];
    std::vector<std::string> fills(names.size(), BLUE);
    fills[0] = RED;
    ax[1]->bar(names, bars, 0.8, colors(fills));
    for (std::size_t k = 0; k < bars.size(); ++k) ax[1]->text(static_cast<double>(k), bars[k], f("{:.0f}", bars[k]), ha("center"), offset(0, 4), fontsize(10.5));
    ax[1]->set_ylim(0, 1.5 * *std::max_element(bars.begin(), bars.end())).set_xlabel("occurrences of a learned token in the encoded training text").set_ylabel(f("number of learned tokens (of {:,})", tok.merges.size()));
    ax[1]->set_title(f("{} learned tokens never appear as themselves", z.zero.size()));
    std::vector<std::string> some;
    for (std::size_t k = 0; k < 4; ++k) some.push_back(repr(tok.token_str(z.zero[k])));
    ax[1]->text(0.985, 0.97, plain("zero-count examples: " + join(some, ", ")) + "\nThey were stepping stones to longer tokens. Their input\nembeddings never get a gradient: a risk of glitch tokens.", axes_coords(), ha("right"), va("top"), fontsize(10.5),
                bbox("#fbe3e3", RED, 0.5));
    save(fig, "zipf");
}

// ---------------------------------------------------------------- 6. failure modes

void fig_failures(const Tokenizer& tok, const std::string& train) {
    Figure fig(14, 9.6);
    fig.grid(2, 2, {.height_ratios = {1, 1.05}, .hspace = 0.2});

    Axes& a = fig.cell(0, 0);
    const double width = 470;
    blank(a, width, 268);
    const std::vector<std::string> words = {" strawberry", " Mississippi", "the", " the", " The", " THE", "The answer is", "The answer is "};
    for (std::size_t k = 0; k < words.size(); ++k) {
        const double y = 248 - 32 * static_cast<double>(k);
        const Ids ids = tok.encode_ordinary(words[k]);
        a.text(128, y, repr(words[k]), ha("right"), va("center"), fontsize(11), mono());
        const double end = token_row(a, 138, y, tok.token_strs(ids), 11);
        std::string list = repr(ids);
        for (Ids some = ids; end + 6 + 0.602 * 10.5 * static_cast<double>(utf8_len(list)) > width; list = replace_all(repr(some), "]", ", …]")) some.pop_back();
        a.text(end + 6, y, list, va("center"), fontsize(10.5), color(GREY), mono());
    }
    a.set_title("a) The model sees ids, not letters (or case, or spaces)", loc("left"));

    Axes& b = fig.cell(0, 1);
    const DigitSplits gpt2 = digit_splits(Tokenizer(train_bpe(train, 4096, GPT2), GPT2)), gpt4 = digit_splits(tok);
    Dict<std::string, i64> both = gpt2.shapes;
    for (const auto& [shape, n] : gpt4.shapes) both[shape] += n;
    std::vector<std::string> shapes;
    Vec left, right, x2, x4;
    for (const auto& [shape, n] : most_common(both)) {
        const double x = static_cast<double>(shapes.size());
        shapes.push_back(shape), x2.push_back(x - 0.2), x4.push_back(x + 0.2);
        left.push_back(static_cast<double>(gpt2.shapes.get(shape))), right.push_back(static_cast<double>(gpt4.shapes.get(shape)));
    }
    b.bar(x2, left, 0.4, color(ORANGE), label(f("GPT-2 regex: {} different shapes", gpt2.shapes.size()))).bar(x4, right, 0.4, color(BLUE), label(f("GPT-4 regex: {} different shapes", gpt4.shapes.size())));
    Vec at;
    for (std::size_t k = 0; k < shapes.size(); ++k) at.push_back(static_cast<double>(k));
    b.set_xticks(at, shapes).set_xlabel("how a 4-digit number is split (digits per token)").set_ylabel("numbers (of 9,000)").legend(loc("upper right"), fontsize(10.5));
    b.set_title("b) 1000-9999 with our V = 4096 tokenizers: inconsistent digit chunks", loc("left"));

    Axes& c = fig.cell(1, 0, 1, 2);
    std::vector<std::string> names, fills;
    Vec tokens;
    const std::vector<LanguageCost> costs = language_costs(tok);
    for (const LanguageCost& r : costs) {
        names.push_back(r.language), tokens.push_back(static_cast<double>(r.tokens));
        fills.push_back(r.language == "English" ? GREEN : r.language.ends_with("*") ? PURPLE : BLUE);
    }
    c.bar(names, tokens, 0.75, colors(fills));
    for (std::size_t k = 0; k < costs.size(); ++k) c.text(static_cast<double>(k), tokens[k], f("{} ({:.1f}×)", costs[k].tokens, costs[k].ratio), ha("center"), offset(0, 5), fontsize(11));
    c.set_ylim(0, 1.12 * *std::max_element(tokens.begin(), tokens.end())).set_ylabel("tokens").tick_size(11);
    c.set_title("c) One sentence, \"The weather is nice today, so I am going for a walk in the park.\", in ten languages: tokens with our English-trained\nV = 4096 tokenizer (× = compared with English; * = not a translation, for comparison)", loc("left"));
    fig.suptitle("Tokenization failure modes, measured (why_tokenization)");
    save(fig, "failure_modes");
}

// ---------------------------------------------------------------- 7. bits per byte

std::vector<tokenizer_autograd::Result> learning_curves(const Corpus& text, const Tokenizer& tok) {
    namespace ag = tokenizer_autograd;
    if (!file_exists(ag::results_path())) {
        print("no {} yet: training the three models (a few minutes)...", shown_path(ag::results_path()));
        set_num_threads(std::min(4, num_threads()));
        const ag::Options o;
        std::vector<ag::Result> results;
        for (const ag::Data& d : {ag::as_characters(text, Vocab(text.train + text.val)), ag::as_tokens(text, tok.truncated(512)), ag::as_tokens(text, tok)}) results.push_back(ag::fit(*ag::new_model(d, o), d, o, false));
        ag::save_results(ag::results_path(), results);
    }
    return ag::load_results(ag::results_path());
}

void fig_bpb(const std::vector<tokenizer_autograd::Result>& results) {
    const std::map<std::string, std::string> run_colors = {{"chars", "#7f7f7f"}, {"BPE-512", BLUE}, {"BPE-4096", RED}};
    Figure fig(14, 5);
    const auto ax = fig.subplots(1, 3);
    std::vector<Handle> legend;
    std::vector<std::pair<double, std::string>> finals;  // the last held-out value of every model, and its colour
    std::size_t next = 1;
    for (const tokenizer_autograd::Result& r : results) {
        const std::string col = run_colors.count(r.label) ? run_colors.at(r.label) : "C" + std::to_string(++next);
        Vec step, mb, train, val, nats;
        for (const auto& p : r.history) step.push_back(static_cast<double>(p.step)), mb.push_back(p.bytes_seen / 1e6), train.push_back(p.train_bpb), val.push_back(p.val_bpb), nats.push_back(p.val_nats);
        ax[0]->plot(step, nats, "o-", ms(4), color(col), lw(2), label(r.label));
        ax[1]->plot(step, val, "o-", ms(4), color(col), lw(2)).plot(step, train, "--", color(col), lw(1.4));
        finals.push_back({val.back(), col});
        if (r.best().step != r.last().step)
            ax[1]->text(static_cast<double>(r.best().step), r.best().val_bpb, f("best {:.2f}", r.best().val_bpb), offset(-8, -9), va("top"), fontsize(10.5), color(col));
        ax[2]->plot(mb, val, "o-", ms(4), color(col), lw(2), label(r.label));
        legend.push_back(line_handle(r.label, color(col), lw(2)));
    }
    const double last = static_cast<double>(results[0].last().step);
    std::sort(finals.begin(), finals.end());
    double above = 0;
    for (const auto& [v, col] : finals) {  // close values: move the upper number up a little
        above = std::max(v, above + 0.31);
        ax[1]->text(last, above, f("{:.2f}", v), offset(6, 0), va("center"), fontsize(10.5), color(col));
    }
    ax[0]->set_title("Loss per token: NOT comparable").set_ylabel("held-out loss (nats per token)").set_ylim(0, 9.5).legend(loc("lower left"), fontsize(10.5));
    legend.push_back(line_handle("held-out text", color("#333333"), lw(2))), legend.push_back(line_handle("training text", color("#333333"), lw(1.4), ls("--")));
    ax[1]->set_title("Bits per byte: comparable (lower = better)").set_ylabel("bits per byte").set_ylim(0, 7.4).set_xlim(-0.03 * last, 1.12 * last).legend(legend, loc("upper right"), fontsize(10.5));
    ax[2]->set_title("Held-out bits per byte vs text seen").set_ylabel("held-out bits per byte").set_xlabel("MB of training text seen").set_ylim(2.2, 7.4).legend(loc("upper right"), fontsize(10.5));
    for (const int k : {0, 1}) ax[k]->set_xlabel("training step (same model, batch, context in tokens)");
    for (Axes* p : ax) p->grid(true, "y");
    fig.suptitle("The same mini-GPT on characters vs BPE tokens (bpe_autograd)");
    save(fig, "bpb_curves");
}

}  // namespace

int main() {
    const Corpus text = load_corpus();
    const Tokenizer tok = get_tokenizer(4096), full(train_bpe(text.train, 100'000));
    fig_utf8();
    fig_merges();
    fig_boundaries(tok);
    fig_compression(compression_table(full, text));
    fig_zipf(tok, zipf_stats(tok, text.train));
    fig_failures(tok, text.train);
    fig_bpb(learning_curves(text, tok));
}
