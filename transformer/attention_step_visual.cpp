/// Watch the trained mini-GPT read a prompt, step by step, in your terminal.
///
/// You will see, with the real numbers of the trained model:
///   - characters → token ids → token embedding + position embedding,
///   - ONE attention head of layer 0: the query, key and value of every token, the score matrix
///     q·k/√hs with the causal mask (· = masked, -inf), the softmax weights as a heatmap, and the
///     last token's output as a weighted mix of the value vectors,
///   - all heads side by side → W_o → residual add, then LayerNorm → MLP → add,
///   - what the heads of the next layer look at,
///   - the final top-5 next-character predictions,
///   - and how ONE parallel forward pass gives a prediction after EVERY prefix.
///
/// Uses transformer/model.bin if it exists (train it with ./run transformer/transformer), otherwise
/// trains one first (~10 s).
///
///     ./run transformer/attention_step_visual            (press Enter for the next step)
///     ./run transformer/attention_step_visual --prompt "said the girl" --head 2
#include "transformer/transformer.hpp"

#include "common/args.hpp"
#include "common/stats.hpp"
#include "common/term.hpp"

using namespace transformer;

namespace {

// ---------------------------------------------------------------- the model, written out
//
// The same calculation as GPT::forward() for ONE sequence, but every intermediate result is kept.
// main() checks that both give the same logits.

ArrD layer_norm(const ArrD& x, const LayerNorm<double>& ln) {
    return ln.gamma * (x - mean(x, -1, true)) / sqrt(var(x, -1, true) + ln.eps) + ln.beta;
}
ArrD gelu(const ArrD& x) { return 0.5 * x * (1.0 + tanh(GELU<double>::C * (x + 0.044715 * x * x * x))); }
ArrD linear(const ArrD& x, const Linear<double>& l) { return matmul(x, l.W) + l.b; }

struct Attention {
    ArrD q, k, v;          // (heads, T, hs)
    ArrD scores, weights;  // (heads, T, T)
    ArrD out;              // (T, C)
};
Attention attend(const ArrD& x, const CausalSelfAttention<double>& a) {
    const i64 T = x.dim(0), C = x.dim(1);
    const ArrD qkv = linear(x, *a.c_attn);  // (T, 3C)
    const auto part = [&](i64 i) {
        return qkv.slice(i * C, (i + 1) * C, 1).reshape({T, a.n_head, a.hs}).swapaxes(0, 1);
    };
    Attention r{part(0), part(1), part(2), {}, {}, {}};
    r.scores = matmul(r.q, r.k.swapaxes(1, 2)) / std::sqrt(static_cast<double>(a.hs));
    for (i64 h = 0; h < a.n_head; ++h)
        for (i64 i = 0; i < T; ++i)
            for (i64 j = i + 1; j < T; ++j)
                r.scores(h, i, j) = -std::numeric_limits<double>::infinity();  // the causal mask
    r.weights = softmax(r.scores);
    r.out =
        linear(matmul(r.weights, r.v).swapaxes(0, 1).reshape({T, C}), *a.c_proj);  // the heads side by side, then W_o
    return r;
}

/// The residual stream on its way through one block, (T, C) each.
struct Trace {
    ArrD in;
    Attention att;
    ArrD middle;  // in + attention
    ArrD hidden;  // the MLP's units after GELU, (T, 4C)
    ArrD out;     // middle + MLP
};
Trace trace(const ArrD& x, const Block<double>& b) {
    Trace t{x, attend(layer_norm(x, b.ln_1), b.attn), {}, {}, {}};
    t.middle = x + t.att.out;
    t.hidden = gelu(linear(layer_norm(t.middle, b.ln_2), *b.mlp.c_fc));
    t.out = t.middle + linear(t.hidden, *b.mlp.c_proj);
    return t;
}

// ---------------------------------------------------------------- printing

const i64 SHOW = 4;         // how many numbers of a vector to print
const i64 SPARK_DIMS = 24;  // how many numbers of an embedding to draw as bars
using Text = std::vector<std::string>;  // one string per character

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 78) + "\n");
}
/// Make spaces and line breaks visible.
std::string visible(const std::string& c) { return c == " " ? "␣" : c == "\n" ? "↵" : c; }
/// "[+0.12 -1.30 +0.05 +0.77 …]"
std::string numbers(const ArrD& v) {
    std::vector<std::string> s;
    for (const double x : v.slice(0, SHOW)) s.push_back(f("{:+5.2f}", x));
    return "[" + join(s, " ") + (v.size() > SHOW ? " …]" : "]");
}
/// All numbers of v as tiny bars: ▁ = -scale, █ = +scale.
std::string spark(const ArrD& v, double scale) { return sparkline(v.vec(), -scale, scale); }
std::string spark(const ArrD& v) { return spark(v, max(abs(v)) + 1e-12); }
/// One attention weight as a shade and a percentage, 6 characters wide.
std::string cell(double w) {
    static const Text shades = {" ", "░", "▒", "▓", "█"};
    return " " + shades[static_cast<std::size_t>(std::min(4.0, w * 5))] + f("{:3.0f}%", w * 100);
}
/// "       T     h     e": the characters as the header of a table of cells.
std::string header(const Text& text) {
    std::string s;
    for (const std::string& c : text) s += f("{:>6s}", visible(c));
    return s;
}
const std::string MASKED = "     ·";

std::vector<i64> most_likely(const ArrD& p, i64 n) {
    std::vector<i64> order = argsort(p);
    std::reverse(order.begin(), order.end());
    order.resize(static_cast<std::size_t>(std::min(n, p.size())));
    return order;
}
/// The average weight that one head (T, T) gives to the previous token.
double on_previous_token(const ArrD& A) {
    std::vector<double> w;
    for (i64 t = 1; t < A.dim(0); ++t) w.push_back(A(t, t - 1));
    return average(w);
}

// ---------------------------------------------------------------- the steps

void show_setup(GPT<double>& model, const Text& text) {
    const auto [V, L, nh, C, block, tied] = model.config;
    print("STEP 0: the setup. A decoder-only Transformer (a mini-GPT):\n");
    print("   {}  token table wte ({}, {}) + position table wpe ({}, {})", cyan("embeddings"), V, C, block, C);
    for (i64 l = 0; l < L; ++l) {
        print("   block {}     x = x + {}(LN(x))   {} heads × {} dims = {}", l, yellow("Attention"), nh, C / nh, C);
        print("               x = x + MLP(LN(x))         {} → {} → {}", C, 4 * C, C);
    }
    print("   {}      logits = LN(x) @ W_head  ({}, {})", green("output"), C, V);
    print("\n   {:,} parameters. Vocabulary: V = {} characters. Context: up to {} characters.", model.n_params(), V,
          block);
    print("\n   We will read {}: all {} characters AT ONCE (no loop over time, unlike the RNN).",
          cyan(repr(join(text, ""))), text.size());
}

void show_ids(const Text& text, const std::vector<i64>& ids) {
    std::string chars, numbers, positions;
    for (std::size_t t = 0; t < text.size(); ++t)
        chars += f("{:>5s}", visible(text[t])), numbers += f("{:>5d}", ids[t]), positions += f("{:>5d}", t);
    print("STEP 1: characters → token ids (one id per character, its index in the vocabulary)\n");
    print("   char  {}\n   id    {}\n   pos   {}", chars, cyan(numbers), positions);
    print(dim("\n   Real LLMs use sub-word tokens (BPE, ~50k-200k of them); the idea is the same."));
}

void show_embeddings(const Text& text, const ArrD& token, const ArrD& position) {
    const ArrD tok = token.slice(0, SPARK_DIMS, 1), pos = position.slice(0, SPARK_DIMS, 1), x = tok + pos;
    const double scale = max(abs(x));
    print("STEP 2: look up two vectors of {} numbers per token and ADD them\n", token.dim(1));
    print("   x_t = wte[id_t] (WHAT the token is) + wpe[t] (WHERE it is)\n");
    print("   {:6s} {:<{}s}   {:<{}s}   x", "", "token vector wte[id]", SPARK_DIMS, "position wpe[t]", SPARK_DIMS);
    const i64 T = token.dim(0);
    for (i64 t = 0; t < T; ++t)
        print("   {} t={:<2d} {} + {} = {}", cyan(f("{:>2s}", visible(text[t]))), t, spark(tok.row(t), scale),
              spark(pos.row(t), scale), green(spark(x.row(t), scale)));
    for (auto a = text.begin(); a != text.end(); ++a)
        if (const auto b = std::find(a + 1, text.end(), *a); b != text.end()) {
            print(dim(f("\n   '{}' at t={} and t={}: SAME token vector, different position vector, so x differs.",
                        visible(*a), a - text.begin(), b - text.begin())));
            break;
        }
    print(dim(f("   Bars: the first {} of the {} numbers, ▁ = most negative … █ = most positive.", tok.dim(1),
                token.dim(1))));
    print(dim("   Without wpe, attention would see a bag of characters with no order."));
}

void show_layer_norm(const Text& text, const ArrD& x, double eps) {
    print("STEP 3: LayerNorm. Each token's vector is rescaled to mean 0, std 1 (then × γ + β, learned)\n");
    for (i64 t = 0; t < std::min<i64>(x.dim(0), 4); ++t) {
        const ArrD before = x.row(t), after = (before - mean(before)) / std::sqrt(var(before) + eps);
        print("   {:>2s}  before: mean {:+.3f} std {:.3f}   normalized: mean {:+.3f} std {:.3f}", visible(text[t]),
              mean(before), std_dev(before), mean(after), std_dev(after));
    }
    print(dim("   (… same for every token.) Keeps the numbers in a healthy range before the attention matmuls."));
}

void show_qkv(const Text& text, const ArrD& q, const ArrD& k, const ArrD& v, i64 head, i64 n_head) {
    const i64 T = q.dim(0), hs = q.dim(1), C = hs * n_head;
    print("STEP 4: self-attention, layer 0, head {} (of {}). Q, K and V all come from the SAME tokens:\n", head,
          n_head);
    print("   q = x W_q   \"what am I looking for?\"     ({}, {}) @ ({}, {}) → ({}, {})", T, C, C, hs, T, hs);
    print("   k = x W_k   \"what do I contain?\"");
    print("   v = x W_v   \"what do I hand over if you pick me?\"\n");
    const std::size_t width = utf8_len(numbers(q.row(0))) + 2;
    print("   {:7s}{}{}v", "", ljust(f("q (first {} of {})", std::min(SHOW, hs), hs), width), ljust("k", width));
    for (i64 t = 0; t < T; ++t)
        print("   {:>2s} t={:<2d} {}  {}  {}", visible(text[t]), t, yellow(numbers(q.row(t))),
              yellow(numbers(k.row(t))), numbers(v.row(t)));
    print(dim(
        f("\n   All {} heads do this in parallel with their own W_q, W_k, W_v (one ({}, {}) matmul computes them all).",
          n_head, C, 3 * C)));
}

void show_scores(const Text& text, const ArrD& S, i64 hs) {
    print("STEP 5: scores = q · k / √{} for every (query, key) pair, plus the CAUSAL MASK\n", hs);
    print("        keys →  {}", header(text));
    for (i64 i = 0; i < S.dim(0); ++i) {
        std::string row;
        for (i64 j = 0; j < S.dim(1); ++j) row += j > i ? dim(MASKED) : f("{:+6.1f}", S(i, j));
        print("  query {:>2s} (t={:<2d}){}", visible(text[i]), i, row);
    }
    print(dim("\n   · = -inf: a token may NOT look at later tokens (they don't exist yet when generating)."));
    print(dim(f("   Dividing by √{} keeps the scores' spread ~1 however big the head is (README section 3).", hs)));
}

void show_weights(const Text& text, const ArrD& A, i64 n_head) {
    const i64 T = A.dim(0);
    print("STEP 6: softmax along each row → attention weights (each row sums to 100%)\n");
    print("        keys →  {}", header(text));
    for (i64 i = 0; i < T; ++i) {
        const double top = max(A.row(i));
        std::string row;
        for (i64 j = 0; j < T; ++j) row += j > i ? dim(MASKED) : A(i, j) == top ? yellow(cell(A(i, j))) : cell(A(i, j));
        print("  query {:>2s} (t={:<2d}){}", visible(text[i]), i, row);
    }
    print(dim("\n   Read a ROW: where that token looks. Brightest cell per row in yellow. exp(-inf) = 0, so the"));
    print(dim("   future gets exactly 0%. Row 0 can only look at itself."));
    if (T == 1) return;
    double uniform = 0;  // row t sees t + 1 tokens, so an indifferent head gives 1/(t + 1) to each
    for (i64 t = 1; t < T; ++t) uniform += 1.0 / static_cast<double>(t + 1) / static_cast<double>(T - 1);
    print(
        "\n   This head puts on average {:.0%} of its attention on the PREVIOUS token (uniform over the visible\n   "
        "tokens would give {:.0%}). Try --head 0..{} to see the others.",
        on_previous_token(A), uniform, n_head - 1);
}

void show_mix(const Text& text, const ArrD& A, const ArrD& v, i64 head) {
    const i64 last = A.dim(0) - 1;
    print("STEP 7: the output of the LAST token {} = weighted mix of the value vectors\n", cyan(repr(text[last])));
    for (i64 j = 0; j <= last; ++j)
        print("   {:5.1%} × v[{}] {}  {}", A(last, j), visible(text[j]), numbers(v.row(j)),
              yellow(bar(A(last, j), 1, 16, "█", "·")));
    print("   {:>13s} {}", "= y", green(numbers(matmul(A.row(last), v))));
    print(dim(f("\n   y is {} numbers: what head {} brings to '{}' from the tokens it attended to.", v.dim(1), head,
                visible(text[last]))));
}

void show_rest_of_block(const Trace& t, i64 n_head) {
    const i64 last = t.in.dim(0) - 1, C = t.in.dim(1);
    const ArrD hidden = t.hidden.row(last);
    print("STEP 8: finish block 0 (shown for the last token)\n");
    print("   concat the {} heads' y → ({},), then × W_o ({}, {}) = attn_out:", n_head, C, C, C);
    print("       {}", spark(t.att.out.row(last)));
    print("   residual add:  x = x + attn_out         ‖x‖ {:.2f} → {:.2f}", norm(t.in.row(last)),
          norm(t.middle.row(last)));
    print("   LayerNorm, then MLP: {} → {} (GELU) → {}", C, 4 * C, C);
    print("     hidden GELU units ({}), {:.0%} clearly active:", 4 * C,
          static_cast<double>(count_true(hidden > 0.05)) / static_cast<double>(4 * C));
    for (i64 r = 0; r < 4 * C; r += 64) print("       {}", spark(hidden.slice(r, r + 64), max(abs(hidden))));
    print("   residual add:  x = x + mlp_out          ‖x‖ {:.2f} → {:.2f}", norm(t.middle.row(last)),
          norm(t.out.row(last)));
    print(dim("\n   Attention MOVES information between tokens; the MLP then processes each token on its own."));
    print(dim("   The '+' (residual stream) means each sublayer only ADDS an update to x."));
}

void show_later_block(const Text& text, const ArrD& weights, std::size_t block) {
    const i64 last = weights.dim(1) - 1;
    print("STEP 9: block {} does the same. Where do its {} heads look from the last token {}?\n", block, weights.dim(0),
          cyan(repr(text[last])));
    print("          {}", header(text));
    for (i64 h = 0; h < weights.dim(0); ++h) {
        const ArrD w = weights.row(h).row(last);
        std::string row;
        for (const double x : w) row += cell(x);
        const i64 top = argmax(w);
        print("   head {}  {}   → mostly '{}' (t={}, {:.0%})", h, row, visible(text[top]), top, w[top]);
    }
    print(dim("\n   Later layers read a residual stream that already mixes in earlier tokens, so their"));
    print(dim("   patterns are about what those tokens now CONTAIN, not just where they are."));
}

void show_prediction(const Text& text, const ArrD& logits, const Vocab& vocab, i64 C) {
    const ArrD p = softmax(logits.row(-1));
    print("STEP 10: final LayerNorm, then logits = x @ W_head ({}, {}), softmax → next-char probabilities\n", C,
          vocab.size());
    print("   After {} the model predicts:\n", cyan(repr(join(text, ""))));
    for (const i64 i : most_likely(p, 5))
        print("     '{}'  {}  {:6.1%}", visible(vocab[i]), green(bar(p[i], 1, 30, "█", "·")), p[i]);
    print(dim("\n   (These logits match model.forward() exactly: the steps above ARE the model.)"));
}

void show_every_prefix(const Text& text, const ArrD& logits, const Vocab& vocab) {
    print("STEP 11: one forward pass gave a prediction after EVERY prefix, not just the last\n");
    print("   Because of the causal mask, row t only saw characters 0..t, so it is exactly what");
    print("   the model would predict if the text stopped there. Training scores all of them at");
    print("   once (T predictions per sequence, in parallel); generation uses only the last.\n");
    std::string prefix;
    for (std::size_t t = 0; t < text.size(); ++t) {
        prefix += text[t];
        const std::string next = t + 1 < text.size() ? text[t + 1] : "";
        const ArrD p = softmax(logits.row(static_cast<i64>(t)));
        std::vector<std::string> guesses;
        for (const i64 i : most_likely(p, 3)) {
            const std::string g = f("'{}' {:4.0%}", visible(vocab[i]), p[i]);
            guesses.push_back(vocab[i] == next ? green(g) : g);
        }
        print("   {:>{}s} → {}   {}", repr(prefix), text.size() + 3, join(guesses, "  "),
              dim(next.empty() ? "(next: generate.cpp samples here)" : "actual: '" + visible(next) + "'"));
    }
}

void recap(std::size_t T) {
    print("RECAP\n");
    print("  * The {} tokens were processed TOGETHER: every step above is a matmul over all tokens.", T);
    print("  * Each token = token embedding + position embedding.");
    print("  * Attention: q·k scores say who looks at whom, the causal mask hides the future,");
    print("    softmax turns scores into weights, and the output is a weighted mix of the v's.");
    print("  * Many heads look for different things; W_o mixes their results back into x.");
    print("  * The residual stream x only gets UPDATES added (attention, then MLP), block by block.");
    print("  * The last row's logits give the next-character probabilities; generate.cpp samples");
    print("    one, appends it, and repeats (with a KV cache so old tokens aren't recomputed).");
    print("\nNext: README sections 3-5, and the heatmaps in images/ (./run transformer/make_figures redraws them).");
}

/// The trained model, in double precision.
Saved<double> get_model() {
    const std::string path = repo_path("transformer/model.bin");
    if (file_exists(path)) {
        print(dim(f("(loaded the trained model from {})\n", shown_path(path))));
        return load_model<double>(path);
    }
    print("No {} yet, so training one first (~10 s).\nTo keep it, run: ./run transformer/transformer\n",
          shown_path(path));
    const Corpus corpus = load_text();
    GPT<float> trained = train(corpus.data, {.vocab_size = corpus.vocab.size()}, {.verbose = false}).first;
    return {to_double(trained), corpus.vocab, {}};
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Watch the trained mini-GPT read a prompt, step by step.");
    std::string prompt = args.str("--prompt", "", "text to read (default \"The keeper\")");
    const i64 head_option =
        args.integer("--head", -1, "which head of layer 0 to show; -1 = the one that looks most at the previous token");
    const std::vector<std::string> words = args.positional("text", "same as --prompt");
    args.done();
    if (prompt.empty()) prompt = words.empty() ? "The keeper" : words[0];

    auto [model, vocab, history] = get_model();
    std::vector<std::string> unknown;
    std::vector<i64> ids = vocab.encode(prompt, &unknown);
    if (!unknown.empty()) print("(skipping characters never seen in training: {})\n", unknown);
    if (ids.empty()) {
        eprint("The prompt has no characters the model knows.");
        return 1;
    }
    const i64 T = std::min<i64>(static_cast<i64>(ids.size()), model.config.block_size), nh = model.config.n_head;
    ids.erase(ids.begin(), ids.end() - T);  // the model sees the last block_size characters
    const Text text = utf8_chars(vocab.decode(ids));

    // Everything the steps below show.
    const ArrD token = model.wte.weight.take(ids), position = model.wpe.weight.slice(0, T);
    std::vector<Trace> blocks;
    ArrD x = token + position;
    for (const Block<double>& b : model.blocks) x = blocks.emplace_back(trace(x, b)).out;
    const ArrD logits = model.unembed(layer_norm(x, model.ln_f));  // (T, V)
    if (!allclose(logits, model.forward(ArrI({1, T}, ids)).row(0)))
        throw std::logic_error("the steps differ from model.forward()");

    const Attention& att = blocks[0].att;
    i64 head = std::max<i64>(head_option, 0) % nh;
    if (head_option < 0)
        for (i64 h = 1; h < nh; ++h)
            if (on_previous_token(att.weights.row(h)) > on_previous_token(att.weights.row(head))) head = h;

    show_setup(model, text), next_step();
    show_ids(text, ids), next_step();
    show_embeddings(text, token, position), next_step();
    show_layer_norm(text, blocks[0].in, model.blocks[0].ln_1.eps), next_step();
    show_qkv(text, att.q.row(head), att.k.row(head), att.v.row(head), head, nh), next_step();
    show_scores(text, att.scores.row(head), model.config.d_model / nh), next_step();
    show_weights(text, att.weights.row(head), nh), next_step();
    show_mix(text, att.weights.row(head), att.v.row(head), head), next_step();
    show_rest_of_block(blocks[0], nh), next_step();
    for (std::size_t l = 1; l < blocks.size(); ++l) show_later_block(text, blocks[l].att.weights, l), next_step();
    show_prediction(text, logits, vocab, model.config.d_model), next_step();
    show_every_prefix(text, logits, vocab), next_step();
    recap(text.size());
}
