/// Attention, step by step, in your terminal, with numbers small enough to check by hand.
///
/// Part A (steps 1-7): ONE attention lookup with 4-number vectors you can read (attention_visual.hpp).
///   The decoder of a date translator has read "wed 3 march 2021" and is about to write the MONTH:
///
///       scores  = q · k_j             how well does token j match what I need?
///       scaled  = scores / √d_k       keep the numbers in a range softmax likes
///       weights = softmax(scaled)     turn them into percentages that sum to 1
///       context = Σ_j weights_j v_j   blend the values by those percentages
///
///   Then the same thing for several queries at once as matrices, softmax(Q Kᵀ / √d_k) V, and what a
///   padding mask does.
///
/// Part B (steps 8+): the REAL trained date model (attention/date_model.bin, trained by
///   seq2seq_autograd.cpp, or trained here first) writes its answer one character at a time; you see
///   where it looks for every character.
///
///     ./run attention/attention_visual                      (press Enter to go on)
///     ./run attention/attention_visual --date "3rd of july 1999"
///     ./run attention/attention_visual --part a             (only the hand-made part)
#include "attention/attention_visual.hpp"

#include "attention/attention.hpp"
#include "attention/seq2seq_autograd.hpp"
#include "common/args.hpp"
#include "common/stats.hpp"
#include "common/term.hpp"

using namespace lab;
using namespace attention::by_hand;
using attention::Attended, attention::scaled_dot_product_attention, attention::shade, attention::weight_bar;

namespace {

// Colours: cyan = queries, yellow = keys and scores, magenta = values, green = results.

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 72) + "\n");
}

/// "[ 0.0  1.0  4.0  0.0]"
std::string vec(const ArrD& v, const std::string& number = "5.2f") {
    std::vector<std::string> words;
    for (const double x : v) words.push_back(format_one(x, number));
    return "[" + join(words, " ") + "]";
}

/// A matrix with names for its rows and columns.
void show(const ArrD& M, const std::vector<std::string>& rows, const std::vector<std::string>& cols, int decimals = 2) {
    std::string head = repeat(" ", 18);
    for (const std::string& c : cols) head += f("{:>8}", c);
    print("{}", head);
    for (i64 i = 0; i < M.dim(0); ++i) {
        std::string line = f("  {:>15} ", rows[i]);
        for (const double x : M.row(i).vec()) line += f("{:8.{}f}", x, decimals);
        print("{}", line);
    }
}

// ---------------------------------------------------------------- part A

void part_a() {
    const ArrD q = Q.row(MONTH);
    const i64 d = q.size(), n = K.dim(0);
    const double root = std::sqrt(static_cast<double>(d));

    print("STEP 1: the setup. A soft dictionary lookup with three kinds of vectors.\n");
    print("  The decoder has read {} and must now {}.\n", cyan(repr(join(TOKENS, " "))), cyan(QUERIES[MONTH]));
    print("  {}   what am I looking for?          (from the decoder, 1 vector)", cyan("query  q"));
    print("  {} what kind of thing is token j?  (from the encoder, 1 per token)", yellow("keys   k_j"));
    print("  {} what does token j hand over?    (from the encoder, 1 per token)\n", magenta("values v_j"));
    print("  Here d_k = {} and every number has a meaning (real models learn theirs):\n", d);
    print("     key features   = [{}]", join(KEY_FEATURES, ", "));
    print("     value features = [{}]\n", join(VALUE_FEATURES, ", "));
    print("  {} = {}   \"I need a month. A day would be a weak second choice.\"\n", cyan("q"), cyan(vec(q, "4.1f")));
    print("  {:>8}   {:<22} {}", "token", "key k_j", "value v_j");
    for (i64 j = 0; j < n; ++j) print("  {:>8}   {}  {}", TOKENS[j], yellow(vec(K.row(j), "4.1f")), magenta(vec(V.row(j), "4.1f")));
    print("{}", dim("\n  Like a std::map, but the lookup is SOFT: instead of 'exact key match or"));
    print("{}", dim("  not found', every key matches a bit, and we blend all values by how well."));
    next_step();

    print("STEP 2: scores. Dot product of the query with EVERY key: q · k_j.\n");
    const ArrD raw = matmul(K, q);
    for (i64 j = 0; j < n; ++j) {
        std::vector<std::string> terms;
        for (i64 i = 0; i < d; ++i) terms.push_back(f("{:g}·{:g}", q[i], K(j, i)));
        print("  {:>6}:  {:<34} = {}", TOKENS[j], join(terms, " + "), yellow(f("{:5.2f}", raw[j])));
    }
    print("\n  Big score = the key points the same way as the query. {} wins clearly ({:g}).", yellow("march"), raw[2]);
    print("  The dot product is a similarity measure: it's how attention compares CONTENT.");
    next_step();

    print("STEP 3: scale by √d_k = √{} = {:g}.\n", d, root);
    const ArrD scaled = raw / root;
    for (i64 j = 0; j < n; ++j) print("  {:>6}:  {:5.2f} / {:g} = {}", TOKENS[j], raw[j], root, yellow(f("{:5.2f}", scaled[j])));
    print("\n  Why? A dot product sums d_k terms, so for random vectors it grows like √d_k:");
    Generator rng(0);
    for (const i64 size : {4, 64, 512}) {
        ArrD dots({20000});
        const ArrD a = randn(rng, {dots.size(), size});
        for (i64 i = 0; i < a.size(); ++i) dots[i / size] += a[i] * rng.standard_normal();
        print("     d_k = {:>3}: std of q·k = {:5.1f}   (√d_k = {:5.1f})", size, std_dev(dots), std::sqrt(static_cast<double>(size)));
    }
    print("  Huge scores make softmax put ~100% on one key and its gradient ≈ 0 (no learning).");
    print("  Dividing by √d_k keeps the scores' spread ≈ 1 whatever the size. (README section 5.)");
    next_step();

    print("STEP 4: softmax turns the scores into weights: positive, summing to 1.\n");
    const ArrD e = exp(scaled), w = e / sum(e);
    print("  {:>6}   scaled   exp(scaled)   / {:.2f} = weight", "token", sum(e));
    for (i64 j = 0; j < n; ++j)
        print("  {:>6}   {:6.2f}   {:9.2f}       {}  {}", TOKENS[j], scaled[j], e[j], green(f("{:6.3f}", w[j])), green(weight_bar(w[j])));
    print("\n  {} of the attention goes to {}. Nothing gets exactly 0: the lookup is soft,", green(f("{:.0%}", w[2])), yellow("march"));
    print("  which is what makes it differentiable (gradients reach every key and value).");
    next_step();

    print("STEP 5: the context = weighted sum of the VALUES.\n");
    print("  {:>6}   weight × value{}features: {}", "", repeat(" ", 20), VALUE_FEATURES);
    for (i64 j = 0; j < n; ++j)
        print("  {:>6}   {:5.3f} × {}  = {}", TOKENS[j], w[j], magenta(vec(V.row(j), "4.1f")), vec(V.row(j) * w[j]));
    const ArrD context = matmul(w, V);
    print("  {:>6}   {}", "", repeat("─", 50));
    print("  {:>6}   context = {}", "sum", green(vec(context)));
    print("\n  Compare with march's value {}: the context is MOSTLY", magenta(vec(V.row(2), "4.1f")));
    print("  the value of the top-weighted token (month ≈ {:.2f}), plus a little of the", context[1]);
    print("  others (the year's 21 leaks in as {:.2f}). The decoder reads 'month 3' from it.", context[2]);
    next_step();

    print("STEP 6: all queries at once = matrices.  Out = softmax(Q Kᵀ / √d_k) V\n");
    print("  Q {}: one ROW per query (3 output steps)     K {}, V {}: one ROW per token\n",
          shape_str(Q.shape()), shape_str(K.shape()), shape_str(V.shape()));
    print("  {}  (3, 4): row i = query i's scores for every token", yellow("Q Kᵀ / √d_k"));
    show(matmul(Q, K.t()) / root, QUERIES, TOKENS);
    const Attended all = scaled_dot_product_attention(Q, K, V);
    print("\n  {} row by row  (3, 4): every row sums to 1", green("A = softmax(...)"));
    show(all.A, QUERIES, TOKENS, 3);
    print("\n  as a heatmap (darker = more weight):");
    std::string head = repeat(" ", 18);
    for (const std::string& t : TOKENS) head += f("{:>8}", t);
    print("{}", head);
    for (i64 i = 0; i < all.A.dim(0); ++i) {
        std::string line = f("  {:>15} ", QUERIES[i]);
        for (const double x : all.A.row(i).vec()) line += rjust(repeat(shade(x), 3), 8);
        print("{}", line);
    }
    print("\n  {}  (3, 4) = one context vector per query", green("Out = A V"));
    show(all.out, QUERIES, VALUE_FEATURES);
    print("\n  Each query picked its own token: day → '3', month → 'march', year → '2021'.");
    print("  One matrix multiply does all lookups in parallel. A Transformer does exactly this");
    print("  with thousands of queries (one per token) at once.");
    next_step();

    print("STEP 7: masking. Batches pad short inputs with <pad>, and <pad> must be ignored.\n");
    print("  Add a <pad> token. Its key {} and value {} are junk.\n", yellow(vec(PAD_KEY, "4.1f")), magenta(vec(PAD_VALUE, "4.1f")));
    const ArrD one_query = q.reshape({1, d});
    const Attended open = scaled_dot_product_attention(one_query, PADDED_K, PADDED_V);
    const Attended masked = scaled_dot_product_attention(one_query, PADDED_K, PADDED_V, PADDING_MASK);
    print("  {:>6}   no mask{}with mask (score of <pad> := -∞)", "token", repeat(" ", 27));
    for (i64 j = 0; j < n + 1; ++j)
        print("  {:>6}   {:5.3f} {}     {} {}", PADDED_TOKENS[j], open.A[j], weight_bar(open.A[j], 20),
              green(f("{:5.3f}", masked.A[j])), green(weight_bar(masked.A[j], 20)));
    print("\n  context without mask: {}   ← <pad>'s 9s pollute every feature", vec(open.out));
    print("  context with mask:    {}   ← back to ≈ march's value", green(vec(masked.out)));
    print("\n  A mask sets forbidden scores to -∞ BEFORE the softmax, so exp(-∞) = 0: exactly zero");
    print("  weight and zero gradient. Preview: a CAUSAL mask (query i may only see keys ≤ i) is");
    print("  how GPT stops a token from peeking at the future (../transformer/).");
    next_step();
}

// ---------------------------------------------------------------- part B

void part_b(const std::string& typed) {
    const std::string text = attention::clean_date_text(typed);
    if (text.empty()) {
        print("(nothing left to translate in {})\n", repr(typed));
        return;
    }
    const auto model = attention_autograd::load_or_train_date_model();
    const auto [out, alpha] = attention_autograd::translate_date(*model, text);
    std::vector<std::string> steps = utf8_chars(out);
    steps.push_back("<eos>");
    const i64 n = alpha.dim(0);

    print("STEP 8: now a REAL trained model: the date translator from seq2seq_autograd.cpp.\n");
    print("  input:  {}   ({} chars)", cyan(text), text.size());
    print("  The encoder turns each input char into a 128-number vector h_j (keys AND values).");
    print("  The decoder writes ONE char per step. At each step its state s_t is the query:");
    print("     α_t = softmax((s_t W_q) · (h_j W_k) / √64)   then   c_t = Σ_j α_tj h_j");
    print("  We'll watch all {} steps. Each row of shades is one α_t (it sums to 1).", n);
    print("{}", dim("  (h_j comes from a bidirectional GRU, so it also knows its neighbours: looking at"));
    print("{}", dim("  any letter of 'march' can be enough to read the month.)"));
    next_step();

    const std::string header = repeat(" ", 14) + replace_all(text, " ", "␣");
    const auto shades = [&, &alpha = alpha](i64 t) {
        std::string line;
        for (const float w : alpha.row(t).vec()) line += shade(w);
        return line;
    };
    for (i64 t = 0; t < n; ++t) {
        const ArrF row = alpha.row(t);
        print("STEP {}: output step t = {} of {}, written so far: {}\n", 9 + t, t + 1, n,
              green(repr(out.substr(0, static_cast<std::size_t>(t)))));
        print("{}", header);
        print("  α_{:<2} {:>6}  {}\n", t + 1, steps[t], shades(t));
        const std::vector<i64> best = argsort(-row);
        for (std::size_t k = 0; k < std::min<std::size_t>(3, best.size()); ++k) {
            const i64 j = best[k];
            print("     {:5.1%} on {:5} (position {:2d})  {}", row[j], repr(text[j]), j, weight_bar(row[j], 25));
        }
        print("\n  → writes {}", green(repr(steps[t])));
        next_step();
    }

    print("The whole alignment at once (rows = output chars, columns = input chars):\n");
    print("{}", header);
    for (i64 t = 0; t < n; ++t) print("       {:>6}  {}", steps[t], shades(t));
    print("\n  result: {}  →  {}", cyan(text), green(out));
    next_step();
}

void recap() {
    print("RECAP\n");
    print("  * Attention = a soft, differentiable dictionary lookup:");
    print("      scores = q·k_j / √d_k → weights = softmax(scores) → context = Σ weights_j · v_j");
    print("  * Many queries at once: Out = softmax(Q Kᵀ / √d_k) V. Shapes (n,d)(d,m)→(n,m), (n,m)(m,d_v)→(n,d_v).");
    print("  * √d_k stops the scores from growing with the vector size (softmax would saturate).");
    print("  * Masks put -∞ on forbidden scores (padding now, the future in GPT) → weight exactly 0.");
    print("  * In seq2seq, the decoder state is the query and the encoder states are keys and values,");
    print("    so the decoder re-reads the input at every step instead of relying on ONE vector.");
    print("\nNext: README sections 5-7 (√d_k, masking, the backward pass), then `./run attention/gradient_check`.");
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Attention step by step: first with hand-made numbers, then inside a trained date translator.");
    const std::string date = args.str("--date", "wednesday 3 march 2021", "input for Part B (the trained date model)");
    const std::string part = args.choice("--part", "all", {"a", "b", "all"});
    args.done();
    if (part != "b") part_a();
    if (part != "a") part_b(date);
    recap();
}
