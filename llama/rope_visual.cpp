/// RoPE and grouped-query attention, step by step in your terminal.
///
/// You will see:
///   1. the frequencies θ_i = 10000^(-2i/hs): one per PAIR of dimensions,
///   2. each pair of a query vector drawn as a 2D "clock hand" that turns by θ_i per position (fast hands
///      for the first pairs, slow ones for the last),
///   3. the rotation in numbers: (a, b) -> (a cos - b sin, a sin + b cos), length kept,
///   4. the key property: the SAME q and k placed at different absolute positions but at the same offset
///      give the SAME score, so the score matrix is constant along its diagonals; and on the trained
///      model, shifting a whole prompt by +1000 positions leaves every attention weight unchanged,
///   5. long-range decay: how the score of identical q and k falls with the distance,
///   6. grouped-query attention: which query heads share which K/V head, what that does to the KV cache,
///      and that heads sharing K/V still attend differently.
///
/// Uses llama/model.bin (trains it first if it is missing, a few seconds).
///
///     ./run llama/rope_visual               (press Enter for the next step)
///     ./run llama/rope_visual --no-pause
#include "common/args.hpp"
#include "common/stats.hpp"
#include "common/term.hpp"
#include "llama/llama.hpp"

using namespace llama;

namespace {

// Colours: cyan = inputs and positions, yellow = angles and rotations, green = results.

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 78) + "\n");
}
void title(const std::string& s) { print(cyan(s) + "\n"); }

/// The vector v (hs numbers) placed at position m: every pair rotated by m·θ_i.
ArrD at(const ArrD& v, i64 m) { return rope_rotate(v.reshape({1, v.size()}), rope_angles<double>(m, 1, v.size())); }

/// A 2D vector (x, y) as a clock hand made of characters. A character cell is about twice as tall as
/// wide, so the horizontal axis is stretched by 2.
std::vector<std::string> clock(double x, double y) {
    const int rows = 7, cols = 13, cy = rows / 2, cx = cols / 2, R = rows / 2;
    std::vector<std::vector<std::string>> grid(rows, std::vector<std::string>(cols, " "));
    const auto put = [&](double radius, double angle, const std::string& mark) {
        grid[cy - round_even(radius * std::sin(angle))][cx + round_even(2 * radius * std::cos(angle))] = mark;
    };
    for (int k = 0; k < 48; ++k) put(R, 2 * std::numbers::pi * k / 48, "·");  // the dial
    const double angle = std::atan2(y, x);
    for (int k = 1; k < 12; ++k) put(R * k / 11.0, angle, "*");
    put(R, angle, "O");
    grid[cy][cx] = "+";
    std::vector<std::string> lines;
    for (const auto& row : grid) lines.push_back(join(row, ""));
    return lines;
}

void step_frequencies(i64 hs = 16) {
    title(f("Step 1. One rotation speed per PAIR of dimensions (head size {} -> {} pairs)", hs, hs / 2));
    print("GPT added a learned position vector to each token. RoPE adds nothing: it ROTATES\n"
          "each pair of dimensions (q[2i], q[2i+1]) of every query and key by the angle\n"
          "position · θ_i, with   θ_i = 10000^(-2i/hs)   (Su et al. 2021).\n");
    print("  {:>7s}  {:>7s}  {:>19s}  {:>20s}", "pair i", "dims", "θ_i (rad/position)", "one full turn every");
    const std::vector<double> theta = rope_freqs(hs);
    for (std::size_t i = 0; i < theta.size(); ++i)
        print("  {:7d}  {:>7s}  {}  {:14.1f} positions", i, f("{},{}", 2 * i, 2 * i + 1), yellow(f("{:19.5f}", theta[i])), 2 * std::numbers::pi / theta[i]);
    print("\nThe first pairs spin fast (they tell neighbours apart), the last ones barely move\n"
          "(they still differ between positions thousands apart). Like the hands of a clock:\n"
          "seconds, minutes, hours.");
    next_step();
}

void step_clocks(Generator& rng, i64 hs = 8) {
    title(f("Step 2. A query vector of size {} = {} clock hands, at positions 0..5", hs, hs / 2));
    const ArrD q = randn(rng, {hs});
    const std::vector<double> theta = rope_freqs(hs);
    std::vector<std::string> numbers;
    for (const double x : q) numbers.push_back(f("{:5.2f}", x));
    print("q = [{}]  (the same content at every position)\n", join(numbers, " "));
    std::string header = repeat(" ", 10);
    for (int m = 0; m < 6; ++m) header += cyan(center(f("m = {}", m), 15));
    print("{}", header);
    for (i64 i = 0; i < hs / 2; ++i) {
        std::vector<std::vector<std::string>> clocks;
        for (i64 m = 0; m < 6; ++m) clocks.push_back(clock(at(q, m)[2 * i], at(q, m)[2 * i + 1]));
        for (std::size_t r = 0; r < clocks[0].size(); ++r) {
            std::string line = f("{:>9s} ", r == 2 ? f("pair {}", i) : r == 4 ? f("θ={:.3f}", theta[i]) : "");
            for (const auto& c : clocks) line += " " + c[r] + " ";
            print("{}", line);
        }
        print();
    }
    print("Pair 0 turns 1 radian (57°) per position; pair 3 turns 0.001 rad: it looks frozen\n"
          "here but has moved 57° by position 1000. Every hand keeps its length: RoPE never\n"
          "changes how big q is, only which way its pairs point.");
    next_step();
}

void step_numbers(Generator& rng) {
    title("Step 3. The rotation in numbers (pair 0, θ_0 = 1 rad/position)");
    const double a = rng.standard_normal(), b = rng.standard_normal();
    print("In complex numbers: z = a + j·b  becomes  z · e^{j·m·θ}. As a 2×2 matrix:\n"
          "   [a']   [cos mθ  -sin mθ] [a]\n"
          "   [b'] = [sin mθ   cos mθ] [b]\n");
    print("  {:>3s} {:>8s} {:>8s} {:>8s} {:>8s}", "m", "angle", "a′", "b′", "length");
    for (int m = 0; m < 5; ++m) {
        const double c = std::cos(m), s = std::sin(m), a2 = a * c - b * s, b2 = a * s + b * c;
        print("  {:3d} {} {:8.3f} {:8.3f} {}", m, yellow(f("{:7.1f}°", m * 57.3)), a2, b2, green(f("{:8.3f}", std::hypot(a2, b2))));
    }
    print("\nBackward pass: the transpose of a rotation is the rotation by -mθ, so\n"
          "RoPE::backward(dy) = rotate dy by -m·θ_i. No parameters, nothing to learn.");
    next_step();
}

void step_relative(LLaMA<double>& model, const Vocab& vocab, Generator& rng, i64 hs = 16) {
    title("Step 4. Why rotate? Scores only depend on the OFFSET m - n");
    const ArrD q = randn(rng, {hs}), k = randn(rng, {hs});
    print("Rotations compose: R(mθ)ᵀ R(nθ) = R((n-m)θ). So for every pair\n"
          "   (R_m q)·(R_n k) = q·R_(n-m) k     ->  the score sees only m - n.\n");
    print("  same q and k (size {}), placed at query position m and key position n:\n", hs);
    print("  {:>6s} {:>6s} {:>6s} {:>15s}", "m", "n", "m - n", "score q_m·k_n");
    const std::vector<std::pair<i64, i64>> places = {{5, 3}, {105, 103}, {5005, 5003}, {3, 5}, {1003, 1005}, {9, 3}, {909, 903}};
    for (const auto& [m, n] : places) print("  {:6d} {:6d} {} {}", m, n, yellow(f("{:+6d}", m - n)), green(f("{:15.6f}", dot(at(q, m), at(k, n)))));
    print("\nSame offset -> same score, to 1e-14 (gradient_check.cpp checks this). Note +2 and\n"
          "-2 differ: RoPE knows which token came first.\n");
    print("Score matrix S[m, n] for the same q, k at positions 0..7 (constant along diagonals):");
    std::string header = "        n →";
    for (int n = 0; n < 8; ++n) header += f("{:7d}", n);
    print("{}", header);
    for (i64 m = 0; m < 8; ++m) {
        std::string line = f("    m = {}  ", m);
        for (i64 n = 0; n < 8; ++n) {
            const std::string cell = f("{:7.2f}", dot(at(q, m), at(k, n)));
            line += (m - n) % 3 == 0 ? yellow(cell) : cell;
        }
        print("{}", line);
    }

    // The real model: read the same prompt at positions 0.. and 1000.. .
    const std::string prompt = "The keeper";
    const std::vector<i64> ids = vocab.encode(prompt);
    const i64 T = static_cast<i64>(ids.size());
    Attention<double>& a = model.layers[0].attention;
    const ArrD h = model.layers[0].attention_norm.forward(model.tok_embeddings.forward(ArrI({1, T}, ids)));
    const ArrD qs = a.split_heads(a.wq.forward(h), a.n_head), ks = a.split_heads(a.wk.forward(h), a.n_kv_head);  // before RoPE
    const auto weights = [&](i64 first) {
        const Angles<double> angles = rope_angles<double>(first, T, a.hs, model.config.rope_base);
        ArrD scores = matmul(rope_rotate(qs, angles).reshape({1, a.n_kv_head, a.groups, T, a.hs}), a.for_group(rope_rotate(ks, angles)).swapaxes(-1, -2)) * a.scale;
        for (i64 i = 0; i < scores.size(); ++i)
            if (i % T > i / T % T) scores[i] = -std::numeric_limits<double>::infinity();
        return softmax(scores);
    };
    print("\nThe trained model, layer 0, reading '{}' at positions 0..{} and again at 1000..{}:\n  max |attention weight difference| over all {} heads = {}. GPT's learned table has no position 1000 at all.",
          prompt, T - 1, 999 + T, a.n_head, green(f("{:.1e}", max_abs_diff(weights(0), weights(1000)))));
    next_step();
}

void step_decay(i64 hs = 64) {
    title(f("Step 5. Long-range decay (head size {}, base 10000)", hs));
    const std::vector<double> theta = rope_freqs(hs);
    print("Take q = k (a token looking for itself). The score at distance Δ is\n"
          "   Σ_i |q_i|² cos(Δ·θ_i):  all terms agree at Δ = 0, then the fast pairs fall out\n"
          "   of phase, and the average over the pairs shrinks (not monotonically) as Δ grows:\n");
    for (const int distance : {0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
        double sum = 0;
        for (const double t : theta) sum += std::cos(distance * t);
        const double score = sum / static_cast<double>(theta.size());
        print("  Δ = {:5d}  {:+.3f}  {}{}", distance, score, green(repeat("█", round_even(std::max(score, 0.0) * 40))), score < 0 ? red(" (negative)") : "");
    }
    print("\nNearby tokens get a head start, far ones are not forbidden (unlike a hard window).\n"
          "Context extension (README section 3.4) changes θ_i so that long distances look like\n"
          "the ones seen in training: position interpolation divides every angle by s,\n"
          "NTK/YaRN raise the base so only the slow pairs are stretched.");
    next_step();
}

void step_gqa(LLaMA<double>& model) {
    title("Step 6. Grouped-query attention: query heads share K/V heads");
    const Config& c = model.config;
    const i64 g = c.n_head / c.n_kv_head, hs = c.d_model / c.n_head, T = c.block_size;
    print("Every query head still has its own W_q. But K and V are computed for only\n"
          "n_kv_head heads; query head h reads K/V head h / (n_head / n_kv_head), rounded down.\n");
    for (const i64 kv : {8, 2, 1}) {
        std::string queries, keys;
        for (int h = 0; h < 8; ++h) queries += cyan(ljust(f("q{}", h), 4));
        for (int i = 0; i < kv; ++i) keys += yellow(center(f("kv{}", i), static_cast<std::size_t>(4 * 8 / kv)));
        print("  {} n_head=8 n_kv_head={}   (cache = {}/8 of MHA)\n     query heads  {}\n     K/V heads    {}\n", kv == 8 ? "MHA" : kv == 1 ? "MQA" : "GQA", kv, kv, queries, keys);
    }
    print("Our model: {} query heads, {} K/V heads ({} query heads each).\n  KV cache = 2 × {} layers × {} × {} × {} tokens × 4 B = {} (MHA: {} KiB).", c.n_head, c.n_kv_head, g,
          c.n_layer, c.n_kv_head, hs, T, green(f("{} KiB", 2 * c.n_layer * c.n_kv_head * hs * T * 4 / 1024)), 2 * c.n_layer * c.n_head * hs * T * 4 / 1024);
    print("LLaMA-2-70B: 64 query heads, 8 K/V heads, 80 layers, head size 128, fp16, 4k tokens:\n"
          "  MHA would need 2 × 80 × 64 × 128 × 4096 × 2 B = 10 GiB per sequence; GQA needs {}.\n", green("1.25 GiB"));

    // Do heads that share K/V attend in the same way? (No: their queries differ.)
    model.forward(transformer::all_windows(load_text().data, T).x);
    const ArrD A = model.attention_maps()[0];  // (B, nh, T, T), layer 0
    print("Trained model, layer 0, whole text: total variation between two heads (half of Σ |A_h1 - A_h2|, mean over the rows)");
    for (i64 h1 = 0; h1 < c.n_head; ++h1) {
        std::string line;
        for (i64 h2 = 0; h2 < c.n_head; ++h2) {
            const double tv = 0.5 * mean(sum(abs(A.slice(h1, h1 + 1, 1) - A.slice(h2, h2 + 1, 1)), -1));
            const bool share = h1 / g == h2 / g && h1 != h2;
            line += (h2 ? "  " : "") + (share ? yellow(f("{:5.2f}*", tv)) : f("{:5.2f} ", tv));
        }
        print("    q{} (kv{}): {}", h1, h1 / g, line);
    }
    print("\n* = two heads that read the SAME K and V. Their attention patterns still differ\n"
          "(0 = identical, 1 = no overlap), only a little less than unrelated heads, because\n"
          "each has its own queries. GQA shares the memory of the past, not the question\n"
          "asked of it.");
    next_step();
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "RoPE and grouped-query attention, step by step.");
    if (args.flag("--no-pause", "don't wait for Enter")) no_pause();
    args.done();
    set_num_threads(std::min(4, num_threads()));
    auto [model, vocab, history] = trained_model<double>();
    Generator rng(0);
    step_frequencies();
    step_clocks(rng);
    step_numbers(rng);
    step_relative(model, vocab, rng);
    step_decay();
    step_gqa(model);
    print("{} Next: ./run llama/gradient_check, then ./run llama/generate", green("Done."));
}
