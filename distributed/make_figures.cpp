/// Draw the pictures used in distributed/README.md (saved to distributed/images/).
///
/// Every number in every figure is computed, not typed in:
///   - float formats and gradient histogram: precision.hpp. The training curves and the gradient census
///     come from out/precision.bin; if the file is missing, all recipes are trained here (about a minute)
///   - memory bars: the formulas of memory.hpp
///   - ring all-reduce, ZeRO, tensor and pipeline parallelism: parallel_training.hpp, run here
///   - DDP scaling: out/ddp_scaling.json, written by ddp.cpp
///   - checkpointing, memory against time: out/efficient.json, written by train_efficient.cpp
///     (both programs are started from here if their file is missing)
///
///     ./run distributed/make_figures        (about 1 s with the files in out/, 2 min without)
#include <filesystem>
#include <numbers>

#include "common/json.hpp"
#include "common/plot.hpp"
#include "common/process.hpp"
#include "distributed/parallel_training.hpp"
#include "distributed/precision.hpp"

using namespace distributed;
using namespace lab::plot;

namespace {

const std::string BLUE = "#1f77b4", ORANGE = "#ff7f0e", GREEN = "#2ca02c", RED = "#d62728", PURPLE = "#9467bd", BROWN = "#8c564b", GREY = "#eeeeee";
const std::vector<std::string> RANK_COLORS = {BLUE, ORANGE, GREEN, RED};

void save(Figure& fig, const std::string& name) { fig.save("distributed/images/" + name + ".svg"); }

/// The result file of another program of this folder; run the program first if the file is not there.
Json result_of(const std::string& program, const std::vector<std::string>& options, const std::string& file) {
    const std::string path = repo_path("distributed/out/" + file);
    if (!file_exists(path)) {
        print("out/{} is missing: running distributed/{}", file, program);
        const std::filesystem::path self = self_path(), build = self.parent_path().parent_path();
        run_program({"cmake", "--build", build.string(), "--target", "distributed." + program});
        std::vector<std::string> command = {(self.parent_path() / (program + self.extension().string())).string()};
        command.insert(command.end(), options.begin(), options.end());
        const RunResult r = run_program(command, repo_path());
        if (r.exit_code != 0) throw std::runtime_error("distributed/" + program + " failed:\n" + r.output);
    }
    return Json::parse(read_file(path));
}

// ---------------------------------------------------------------- 1. float formats

void fig_float_formats() {
    Figure fig(14, 5.2);
    Axes& ax = fig.axes();
    ax.set_xlim(-2.6, 21.6), ax.set_ylim(-1.2, 6.3), ax.axis_off();
    constexpr double cell = 0.38;
    const std::vector<std::pair<double, std::string>> columns = {{13.6, "largest"}, {15.6, "smallest normal"}, {17.8, "eps (1 → next)"}, {20.0, "π becomes"}};
    for (const auto& [x, head] : columns) ax.text(x, 5.65, head, ha("center"), fontsize(11), color("#555555"));
    ax.text(0, 5.65, "π in each format, bit by bit", fontsize(11), color("#555555"));
    for (std::size_t row = 0; row < FORMATS.size(); ++row) {
        const Format& fmt = FORMATS[row];
        const double y = (4 - static_cast<double>(row)) * 1.12;
        const Bits b = encode_bits(std::numbers::pi, fmt);
        double x = 0;
        for (const auto& [bits, face] : {std::pair{b.sign, RED}, {b.exponent, BLUE}, {b.mantissa, GREEN}})
            for (const char bit : bits) {
                ax.rect(x, y, cell * 0.92, 0.62, fc(face), ec("none"), alpha(0.88));
                ax.text(x + cell * 0.46, y + 0.31, std::string(1, bit), ha("center"), va("center"), color("white"), fontsize(10), bold());
                x += cell;
            }
        ax.text(-0.3, y + 0.31, replace_all(fmt.name, "_", " "), ha("right"), va("center"), fontsize(13), bold());
        const std::vector<std::string> values = {f("{:.3g}", fmt.max()), f("{:.2g}", fmt.min_normal()), f("{:.2g}", fmt.eps()),
                                                 f("{:.7g}", round_to_format(std::numbers::pi, fmt))};
        for (std::size_t k = 0; k < columns.size(); ++k) ax.text(columns[k].first, y + 0.31, values[k], ha("center"), va("center"), fontsize(11.5), mono());
    }
    double x = 0;
    for (const auto& [face, text, width] : {std::tuple{RED, "sign", 1.7}, {BLUE, "exponent (range)", 4.0}, {GREEN, "mantissa (precision)", 5.4}}) {
        ax.rect(x, -0.92, 0.32, 0.4, fc(face), ec("none"));
        ax.text(x + 0.45, -0.72, text, va("center"), fontsize(12));
        x += width;
    }
    ax.text(12.6, -0.72, "value = (−1)$^{sign}$ · 1.mantissa · 2$^{exponent − bias}$", va("center"), fontsize(12.5));
    ax.set_title("bf16 keeps fp32's 8 exponent bits (range); fp16 keeps more mantissa bits (precision)", fontsize(14));
    save(fig, "float_formats");
}

// ---------------------------------------------------------------- 2. fp16 underflow, 3. training curves

void fig_fp16_underflow(const PrecisionResults& runs) {
    const double accum = static_cast<double>(runs.accum);
    Figure fig(14, 4.8);
    const auto ax = fig.subplots(1, 2);
    Vec edges;
    for (int e = -50; e <= 5; ++e) edges.push_back(e);
    double shares[2] = {};
    for (int k = 0; k < 2; ++k) {
        const double scale = (k == 0 ? 1.0 : 0x1p16) / accum;
        Vec sizes;
        for (const float g : runs.census.activations)
            if (g != 0) sizes.push_back(std::log2(std::fabs(static_cast<double>(g)) * scale));
        const Fp16Fate fate = fp16_fate(runs.census.activations, scale);
        shares[k] = fate.zero;
        Axes& a = *ax[k];
        a.axvspan(-50, -25, color(RED), alpha(0.12), lw(0));
        a.axvspan(-25, -14, color(ORANGE), alpha(0.14), lw(0));
        a.axvspan(-14, 5, color(GREEN), alpha(0.10), lw(0));
        a.hist(sizes, edges, color(BLUE), alpha(0.85));
        a.set_xlim(-50, 5).set_ylim(0, 162000);
        const auto zone = [&](double x, const std::string& name, double share, const std::string& c) {
            a.text(x, 157000, f("{}\n{:.0%}", name, share), ha("center"), va("top"), fontsize(12), bold(), color(c));
        };
        zone(-37.5, "becomes 0 in fp16", fate.zero, RED);
        zone(-19.5, "subnormal", fate.subnormal, "#c55a00");
        zone(-4.5, "normal fp16", 1 - fate.zero - fate.subnormal, "#1b7a1b");
        a.set_xlabel("log2 |activation gradient|");
        a.yformat([](double v) { return f("{:,.0f}", v); });
        a.set_title(k == 0 ? "no loss scaling" : "loss × 2$^{16}$: every gradient moves 16 bins to the right");
    }
    ax[0]->set_ylabel("count");
    fig.suptitle(f("Real activation gradients of the trained mini-GPT, in a batch of 0.5M tokens (÷ {:.0f}): fp16 turns {:.0%} of them into 0", accum, shares[0]),
                 fontsize(14));
    save(fig, "fp16_underflow");
}

void fig_precision_training(const PrecisionResults& runs) {
    const std::map<std::string, std::pair<std::string, std::string>> styles = {  // recipe -> colour, dashes
        {"fp32", {"black", "-"}}, {"fp16", {RED, "-"}}, {"fp16-static", {ORANGE, "--"}}, {"fp16-dynamic", {GREEN, ":"}},
        {"bf16", {BLUE, "-"}}, {"bf16-nomaster", {PURPLE, "-"}}, {"bf16-nomaster-sr", {BROWN, "--"}}};
    Figure fig(14, 5);
    const auto ax = fig.subplots(1, 2, {.width_ratios = {1.5, 1}});
    constexpr i64 window = 25;
    for (const RecipeResult& r : runs.runs) {
        const std::vector<double>& loss = r.history.loss;
        Vec x, y;
        for (i64 i = window; i <= std::ssize(loss); i += 3) {
            x.push_back(static_cast<double>(i - 1));
            y.push_back(average(Vec(loss.begin() + i - window, loss.begin() + i)));
        }
        const auto& [c, dash] = styles.at(r.recipe.key);
        ax[0]->plot(x, y, color(c), ls(dash), lw(2), label(f("{}  ({:.3f})", r.recipe.label, r.whole_text)));
        if (r.recipe.key != "fp16-dynamic") continue;
        Vec step, scale, bad_step, bad_scale;
        for (std::size_t i = 0; i < loss.size(); ++i) {
            const double s = std::log2(r.history.scale[i]);
            step.push_back(static_cast<double>(i)), scale.push_back(s);
            if (r.history.skipped[i] != 0) bad_step.push_back(static_cast<double>(i)), bad_scale.push_back(s);
        }
        ax[1]->step(step, scale, color(GREEN), lw(2), where("post"));
        ax[1]->scatter(bad_step, bad_scale, color(RED), ms(7), zorder(4), label(f("overflow → step skipped ({})", bad_step.size())));
    }
    ax[0]->set_yscale("log").set_ylim(0.35, 7.5);
    ax[0]->set_yticks({0.4, 0.6, 1, 2, 3}, {"0.4", "0.6", "1", "2", "3"});
    ax[0]->set_xlabel("step").set_ylabel("training loss per character (log scale)");
    ax[0]->set_title("Same initial weights and batches (0.5M-token batch emulated)", fontsize(12.5));
    ax[0]->legend(loc("upper right"), ncol(2), fontsize(10), title("recipe  (final loss on the whole text)"));
    ax[1]->set_xlabel("step").set_ylabel("log2 of the loss scale S");
    ax[1]->set_title("fp16 + dynamic scale: S halves on overflow,\ndoubles after 200 clean steps", fontsize(12.5));
    ax[1]->legend(loc("upper right"), fontsize(10.5));
    save(fig, "precision_training");
}

// ---------------------------------------------------------------- 4. memory per GPU, 5. ZeRO stages

const std::vector<std::string> STAGES = {"DP", "ZeRO-1", "ZeRO-2", "ZeRO-3"};

void fig_memory_breakdown() {
    constexpr double n = 64;
    Figure fig(15, 5);
    const auto ax = fig.subplots(1, 4);
    for (std::size_t k = 0; k < MODELS.size(); ++k) {
        const ModelShape& m = MODELS[k];
        const double N = static_cast<double>(n_params(m)), activations = activation_bytes(m, 1, 0, 1, Recompute::Selective) / GB;
        Vec weights, grads, optimizer, bottom_grads, bottom_optimizer, bottom_activations, top;
        for (int stage = 0; stage < 4; ++stage) {
            const ZeroBytes b = zero_bytes_per_gpu(N, n, stage);
            weights.push_back(b.weights / GB), grads.push_back(b.grads / GB), optimizer.push_back(b.optimizer / GB);
            bottom_grads.push_back(b.weights / GB), bottom_optimizer.push_back((b.weights + b.grads) / GB), bottom_activations.push_back(b.total() / GB);
            top.push_back(b.total() / GB + activations);
        }
        Axes& a = *ax[k];
        a.bar(STAGES, weights, 0.8, color(BLUE), label("bf16 parameters"));
        a.bar(STAGES, grads, 0.8, color(ORANGE), base(bottom_grads), label("bf16 gradients"));
        a.bar(STAGES, optimizer, 0.8, color(GREEN), base(bottom_optimizer), label("fp32 master copy + Adam m, v"));
        a.bar(STAGES, Vec(4, activations), 0.8, color(PURPLE), base(bottom_activations), label("activations (1 sequence)"));
        const double high = top[0] * 1.16;
        a.set_ylim(0, high);
        for (int s = 0; s < 4; ++s)
            a.text(s, top[s] + high * 0.012, f(top[s] >= 10 ? "{:.0f}" : "{:.1f}", top[s]), ha("center"), va("bottom"), fontsize(10.5), bold());
        if (high > 80) {
            a.axhline(80, color("black"), ls("--"), lw(1.3));
            a.set_xlim(-0.6, 4.5);
            a.text(4.5, 80 + high * 0.012, "one GPU:\n80 GB", ha("right"), va("bottom"), fontsize(10));
        }
        a.set_title(m.name + (N >= 1e9 ? f(" ({:.2f}B parameters)", N / 1e9) : " parameters"), fontsize(12.5));
        a.tick_size(9.5);
    }
    ax[0]->set_ylabel(f("GB per GPU ({:.0f} GPUs)", n));
    ax[1]->legend(ax[0]->handles(), loc("upper right"), fontsize(9.5));
    fig.suptitle("Training memory per GPU: ZeRO shards the 16 bytes/parameter of model states, but not the activations", fontsize(14.5));
    save(fig, "memory_breakdown");
}

/// Who holds what: 4 ranks x {weights, gradients, optimizer} for each stage.
void fig_zero_stages() {
    constexpr int W = 4;
    struct Part {
        std::string name, color;
        double width;  // bytes per parameter
        int sharded_from;
    };
    const std::vector<Part> parts = {{"W", BLUE, 2, 3}, {"G", ORANGE, 2, 2}, {"optimizer", GREEN, 12, 1}};
    const std::vector<std::string> titles = {"plain DP", "ZeRO-1: shard the optimizer", "ZeRO-2: + gradients", "ZeRO-3 / FSDP: + weights"};
    Figure fig(15, 3.9);
    const auto ax = fig.subplots(1, 4);
    for (int stage = 0; stage < 4; ++stage) {
        Axes& a = *ax[stage];
        a.set_xlim(-2.4, 17.4), a.set_ylim(-0.2, W * 1.2 + 0.7), a.axis_off();
        double x = 0;
        for (const Part& p : parts) {
            a.text(x + p.width / 2, W * 1.2 + 0.05, p.name, ha("center"), va("bottom"), fontsize(11), bold(), color(p.color));
            for (int r = 0; r < W; ++r)
                for (int c = 0; c < W; ++c) {
                    const bool held = stage < p.sharded_from || c == r;
                    a.rect(x + c * p.width / W, (W - 1 - r) * 1.2, p.width / W * 0.94, 0.9, fc(held ? p.color : "white"), ec(p.color), lw(0.9),
                           alpha(held ? 0.9 : 0.45));
                }
            x += p.width + 0.6;
        }
        for (int r = 0; r < W; ++r) a.text(-0.35, (W - 1 - r) * 1.2 + 0.45, f("rank {}", r), ha("right"), va("center"), fontsize(11));
        a.set_title(f("{}\n{:g} bytes/parameter per rank", titles[stage], zero_bytes_per_gpu(1, W, stage).total()), fontsize(12.5));
    }
    fig.suptitle("ZeRO with 4 ranks. Each block is the whole model in 4 parts; filled = this rank stores that part.\n"
                 "W = bf16 weights (2 bytes/parameter), G = bf16 gradients (2), optimizer = fp32 master copy + Adam m, v (12)", fontsize(13));
    save(fig, "zero_stages");
}

// ---------------------------------------------------------------- 6. ring all-reduce

void fig_ring_allreduce() {
    constexpr i64 W = 4;
    // Follow who is in each copy: sums of powers of 2 tell which workers' numbers are in a chunk.
    std::vector<ArrD> start;
    for (i64 r = 0; r < W; ++r) start.push_back(ArrD({W}, std::ldexp(1.0, static_cast<int>(r))));
    Chunks<double> chunks = chunk_all(start);
    struct State {
        std::string title;
        ArrD contributors;
        std::vector<Send> sends;
    };
    std::vector<State> states;
    const auto record = [&](const std::string& title, const std::vector<Send>& sends) {
        ArrD n({W, W});
        for (i64 r = 0; r < W; ++r)
            for (i64 c = 0; c < W; ++c) n(r, c) = std::popcount(static_cast<u32>(chunks[r][c][0]));
        states.push_back({title, n, sends});
    };
    record("start", {});
    ring_reduce_scatter(chunks, nullptr, [&](i64 s, const std::vector<Send>& sends) { record(f("reduce-scatter {}", s + 1), sends); });
    ring_all_gather(chunks, nullptr, [&](i64 s, const std::vector<Send>& sends) { record(f("all-gather {}", s + 1), sends); });

    Figure fig(15, 6.6);
    fig.grid(2, 7, {.height_ratios = {1, 1.25}});
    for (std::size_t k = 0; k < states.size(); ++k) {
        const auto& [title, n, sends] = states[k];
        Axes& a = fig.cell(0, static_cast<int>(k));
        a.imshow(n, cmap("Greens"), vmin(0), vmax(W + 0.6));
        for (i64 r = 0; r < W; ++r)
            for (i64 c = 0; c < W; ++c) {
                const std::string ink = n(r, c) == W ? "white" : "black";
                a.text(static_cast<double>(c), static_cast<double>(r), f("{:.0f}", n(r, c)), ha("center"), va("center"), fontsize(12), color(ink));
            }
        for (const Send& s : sends)
            a.rect(static_cast<double>(s.chunk) - 0.46, static_cast<double>(s.dst) - 0.46, 0.92, 0.92, fc("none"), ec(RED), lw(2.2), no_clip());
        a.set_xticks({0, 1, 2, 3}, {"c0", "c1", "c2", "c3"});
        a.set_yticks({0, 1, 2, 3}, k == 0 ? std::vector<std::string>{"W0", "W1", "W2", "W3"} : std::vector<std::string>{"", "", "", ""});
        a.set_title(title, fontsize(11.5));
        a.spines("top right bottom left", false);
    }

    Axes& ring = fig.cell(1, 0, 1, 4);
    ring.set_xlim(-2.1, 2.1), ring.set_ylim(-1.75, 1.45), ring.set_aspect_equal().axis_off();
    std::vector<Point> at;
    for (i64 r = 0; r < W; ++r) {
        const double angle = std::numbers::pi / 2 - 2 * std::numbers::pi * static_cast<double>(r) / W;
        at.push_back({std::cos(angle), std::sin(angle)});
    }
    for (i64 r = 0; r < W; ++r) {
        const Point p = at[r], q = at[(r + 1) % W];
        const double d = std::hypot(q.first - p.first, q.second - p.second), ux = (q.first - p.first) / d, uy = (q.second - p.second) / d;
        ring.arrow({p.first + 0.3 * ux, p.second + 0.3 * uy}, {q.first - 0.3 * ux, q.second - 0.3 * uy}, color("black"), lw(2.2), curve(-0.3), shrink(0));
        ring.circle(p.first, p.second, 0.25, fc(RANK_COLORS[r]), ec("black"), zorder(3));
        ring.text(p.first, p.second, f("W{}", r), ha("center"), va("center"), color("white"), fontsize(13), bold(), zorder(4));
        ring.text((p.first + q.first) / 2 * 1.65, (p.second + q.second) / 2 * 1.5, "n/W", ha("center"), va("center"), fontsize(11), color("#555555"));
    }
    ring.text(0, -1.58, "in each step every worker sends one chunk to the right", ha("center"), va("center"), fontsize(11.5));
    ring.set_title("2(W−1) steps; every link is busy in every step", fontsize(13));

    Axes& traffic = fig.cell(1, 4, 1, 3);
    const Vec workers = {2, 4, 8, 16, 32, 64};
    constexpr i64 n = 1024;
    Vec ring_load, naive_load;
    for (const double w : workers) {
        const std::vector<ArrD> arrays(static_cast<std::size_t>(w), ArrD({n}, 1.0));
        CommLog a(static_cast<i64>(w)), b(static_cast<i64>(w));
        ring_all_reduce(arrays, &a), naive_all_reduce(arrays, &b);
        const double all = total(b.sent);  // rank 0 sends its part of this and receives all the rest
        ring_load.push_back(2 * static_cast<double>(a.busiest()) / 8 / n), naive_load.push_back(all / 8 / n);  // each worker receives as much as it sends
    }
    traffic.plot(workers, naive_load, "s-", color(RED), lw(2.2), ms(7), label("naive, rank 0: 2(W−1) · n"));
    traffic.plot(workers, ring_load, "o-", color(GREEN), lw(2.2), ms(7), label("ring, every worker: 4(W−1)/W · n → 4n"));
    traffic.set_xscale("log", 2).set_yscale("log", 2);
    traffic.set_xticks(workers, {"2", "4", "8", "16", "32", "64"}).set_yticks({2, 4, 16, 64, 126}, {"2", "4", "16", "64", "126"});
    traffic.set_xlabel("workers W").set_ylabel("numbers sent + received\nby the busiest worker (× n)");
    traffic.grid().legend(loc("upper left"), fontsize(11));
    traffic.set_title("Traffic, counted by the simulation", fontsize(13));
    fig.suptitle("Ring all-reduce, 4 workers × 4 chunks. Number in a cell = how many workers' gradients are summed in that copy; red = just received",
                 fontsize(13.5));
    save(fig, "ring_allreduce");
}

// ---------------------------------------------------------------- 7. tensor parallelism

void fig_tensor_parallel() {
    Generator rng(0);
    constexpr i64 C = 16, t = 2;
    transformer::MLP<double> mlp(C, rng);
    for (transformer::Linear<double>* layer : {&*mlp.c_fc, &*mlp.c_proj})
        for (const auto& p : layer->params()) *p.value = 0.3 * randn(rng, p.value->shape());
    const ArrD x = randn(rng, {2, 8, C}), dy = randn(rng, {2, 8, C}), y = mlp.forward(x), dx = mlp.backward(dy);
    const TensorParallelResult r = tp_mlp(mlp, x, dy, t);
    const double err = worse(max_abs_diff(r.y, y), max_abs_diff(r.dx, dx));

    Figure fig(15, 5.5);
    Axes& ax = fig.axes();
    ax.set_xlim(0, 16), ax.set_ylim(-0.35, 6.45), ax.axis_off();
    const auto link = [&](double x0, double x1, double y0) { ax.arrow({x0, y0}, {x1, y0}, color("black"), lw(1.8), shrink(0)); };
    for (int g = 0; g < 2; ++g) {
        const double mid = g == 0 ? 4.45 : 1.5;
        const std::string c = RANK_COLORS[g], half = g == 0 ? "first half" : "second half", i = std::to_string(g);
        ax.text(0.2, mid + 1.02, f("GPU {}", g), fontsize(14), bold(), color(c));
        ax.box(1.0, mid, 1.6, 1.7, "$X$\n(n, C)\non both GPUs", fc(GREY), fontsize(11));
        ax.box(3.25, mid, 1.6, 1.7, "$W_{1," + i + "}$\n" + half + "\nof the columns\n(C, 4C/t)", fc(c), color("white"), fontsize(10.5));
        ax.box(5.75, mid, 2.0, 1.25, "$H_" + i + "$ = GELU($X W_{1," + i + "}$)\n(n, 4C/t)", fc("white"), ec(c), lw(2), fontsize(11));
        ax.box(8.2, mid, 1.6, 1.7, "$W_{2," + i + "}$\n" + half + "\nof the rows\n(4C/t, C)", fc(c), color("white"), fontsize(10.5));
        ax.box(10.6, mid, 1.9, 1.25, "$Y_" + i + "$ = $H_" + i + " W_{2," + i + "}$\n(n, C), partial", fc("white"), ec(c), lw(2), fontsize(11));
        link(1.85, 2.4, mid), link(4.1, 4.7, mid), link(6.8, 7.35, mid), link(9.05, 9.6, mid);
        ax.arrow({11.6, mid}, {12.35, g == 0 ? 3.35 : 2.6}, color(c), lw(2.4), shrink(0));
    }
    ax.box(13.25, 2.97, 1.7, 1.25, "all-reduce\n$Y_0 + Y_1$, then $+ b_2$", fc("#fdf1c7"), fontsize(11));
    link(14.15, 14.65, 2.97);
    ax.box(15.25, 2.97, 1.1, 1.0, "$Y$\n(n, C)", fc(GREY), fontsize(11.5));
    ax.text(4.5, 5.6, "column-parallel $W_1$: each GPU computes half of the\nhidden units (GELU works on each number alone)",
            ha("center"), va("bottom"), fontsize(11.5));
    ax.text(9.4, 5.6, "row-parallel $W_2$: each GPU's\noutput is a partial sum of $Y$", ha("center"), va("bottom"), fontsize(11.5));
    const std::string note = f("Simulated with t = {}: largest difference from the whole layer {:.0e}.", t, err);
    ax.text(8, -0.2, "Forward: one all-reduce. Backward: one more, for dX. " + note + " Attention: the same idea, split by heads.", ha("center"), fontsize(11));
    ax.set_title("Megatron tensor parallelism for the MLP: $Y$ = GELU($X W_1$) $W_2$ on 2 GPUs", fontsize(14.5));
    save(fig, "tensor_parallel");
}

// ---------------------------------------------------------------- 8. pipeline schedules

void fig_pipeline_schedule() {
    constexpr i64 p = 4, m = 8;
    Figure fig(15, 9.6);
    const auto ax = fig.subplots(3, 1, {.height_ratios = {1, 1, 1.05}});
    const std::vector<std::pair<std::string, Schedule (*)(i64, i64)>> schedules = {{"GPipe", schedule_gpipe}, {"1F1B", schedule_1f1b}};
    const std::vector<std::string> colors = {BLUE, ORANGE, GREEN, RED, PURPLE, BROWN, "#e377c2", "#7f7f7f"};
    for (int k = 0; k < 2; ++k) {
        const Timeline t = simulate_schedule(schedules[k].second(p, m));
        Axes& a = *ax[k];
        a.rect(0, -0.5, t.makespan, p, fc("#f0f0f0"), ec("#c8c8c8"), hatch("///"), lw(0), zorder(0.5));
        for (const auto& [s, op, start, end] : t.ops) {
            const bool forward = op.kind == 'F';
            const double y = static_cast<double>(s);
            a.rect(start + 0.03, y - 0.41, end - start - 0.06, 0.82, fc("white"), ec("none"), zorder(1));
            a.rect(start + 0.03, y - 0.41, end - start - 0.06, 0.82, fc(colors[op.mb]), ec("black"), lw(0.8), alpha(forward ? 0.45 : 0.95), zorder(2));
            a.text((start + end) / 2, y, f("{}{}", op.kind, op.mb), ha("center"), va("center"), fontsize(10.5), bold(), color(forward ? "black" : "white"), zorder(3));
        }
        a.set_xlim(0, t.makespan), a.set_ylim(-0.5, p - 0.5), a.invert_y();
        std::vector<std::string> names;
        for (i64 s = 0; s < p; ++s) names.push_back(f("stage {}\n(stash ≤ {})", s, t.stash[s]));
        a.set_yticks({0, 1, 2, 3}, names);
        a.set_xlabel("time (forward pass F = 1 unit, backward pass B = 2)");
        a.set_title(f("{}, p = {} stages, m = {} micro-batches: idle {:.1%} of the time (hatched); micro-batches stashed per stage: {}",
                      schedules[k].first, p, m, t.bubble, t.stash), fontsize(13));
    }
    Axes& a = *ax[2];
    const std::vector<std::pair<i64, std::string>> stages = {{16, RED}, {8, GREEN}, {4, ORANGE}, {2, BLUE}};
    for (const auto& [stage_count, c] : stages) {
        Vec x, y, dots, bubbles;
        for (i64 i = 1; i <= 64; ++i) {
            x.push_back(static_cast<double>(i));
            y.push_back(static_cast<double>(stage_count - 1) / static_cast<double>(i + stage_count - 1));
        }
        for (const i64 i : {4, 8, 16, 32, 64}) {
            dots.push_back(static_cast<double>(i));
            bubbles.push_back(simulate_schedule(schedule_1f1b(stage_count, i)).bubble);
        }
        a.plot(x, y, color(c), lw(2.2), label(f("p = {}", stage_count)));
        a.scatter(dots, bubbles, color(c), ms(7), zorder(3));
    }
    a.set_xscale("log", 2).set_xlim(0.95, 68).set_ylim(0, 1);
    a.set_xticks({1, 2, 4, 8, 16, 32, 64}, {"1", "2", "4", "8", "16", "32", "64"});
    a.yformat([](double v) { return f("{:.0%}", v); }).grid();
    a.set_xlabel("micro-batches m").set_ylabel("idle fraction");
    a.legend(loc("upper right"), ncol(4), fontsize(11));
    a.set_title("More micro-batches per step shrink the bubble. Lines: (p−1)/(m+p−1); dots: simulated 1F1B", fontsize(13));
    save(fig, "pipeline_schedule");
}

// ---------------------------------------------------------------- 9. DDP scaling, 10. checkpointing

void fig_ddp_scaling() {
    const Json d = result_of("ddp", {"--parts", "d"}, "ddp_scaling.json");
    Vec W, x, ideal, alone, ddp, alone_ms, ddp_ms, reduce_ms;
    std::vector<std::string> names;
    for (const Json& r : d["rows"].items()) {
        W.push_back(r["W"].number()), x.push_back(static_cast<double>(x.size())), names.push_back(f("W = {}", r["W"].integer()));
        alone.push_back(r["alone_tokens_per_s"].number() / 1e3), ddp.push_back(r["tokens_per_s"].number() / 1e3);
        ideal.push_back(alone[0] * W.back() / W[0]);
        alone_ms.push_back(r["alone_step_ms"].number()), ddp_ms.push_back(r["step_ms"].number()), reduce_ms.push_back(r["allreduce_ms"].number());
    }
    Figure fig(14, 4.8);
    const auto ax = fig.subplots(1, 2);
    ax[0]->plot(W, ideal, "--", color("black"), lw(1.6), label("ideal: W × one process"));
    ax[0]->plot(W, alone, "o-", color(BLUE), lw(2.2), ms(7), label("W processes, no communication"));
    ax[0]->plot(W, ddp, "s-", color(RED), lw(2.2), ms(7), label("DDP (ring all-reduce over TCP)"));
    ax[0]->set_xticks(W).set_ylim(0, std::nullopt);
    ax[0]->set_xlabel("processes W").set_ylabel("tokens per second (thousands)");
    ax[0]->grid().legend(loc("upper left"), fontsize(11));
    ax[0]->set_title(f("Weak scaling on this CPU ({} threads per process)", d["threads"].integer()));
    Vec left = x, right = x, sends, sends_ms;
    for (std::size_t i = 0; i < x.size(); ++i) {
        left[i] -= 0.2, right[i] += 0.2;
        if (W[i] > 1) sends.push_back(right[i]), sends_ms.push_back(reduce_ms[i]);  // one process has nobody to talk to
    }
    ax[1]->bar(left, alone_ms, 0.4, color(BLUE), label("step without communication"));
    ax[1]->bar(right, ddp_ms, 0.4, color(RED), label("step with DDP"));
    ax[1]->plot(sends, sends_ms, "D", color("black"), ms(7), label(f("one all-reduce of {:.1f} MB", d["rows"][0]["grad_mb"].number())));
    ax[1]->set_xticks(x, names).set_ylabel("ms").legend(loc("upper left"), fontsize(11));
    ax[1]->set_title("Where the time goes in a step");
    save(fig, "ddp_scaling");
}

void fig_checkpointing() {
    const Json d = result_of("train_efficient", {}, "efficient.json");
    Figure fig(11, 5.6);
    Axes& ax = fig.axes();
    double fastest = 1e9, slowest = 0;
    const auto curve_of = [&](const char* key, const std::string& style, const std::string& c, const std::string& name) {
        Vec x, y;
        for (const Json& r : d[key].items()) x.push_back(r["time"].number() * 1e3), y.push_back(r["peak"].number() / 1e6);
        fastest = std::min(fastest, *std::min_element(x.begin(), x.end())), slowest = std::max(slowest, *std::max_element(x.begin(), x.end()));
        ax.plot(x, y, style, color(c), lw(2.2), ms(9), label(name));
        return std::pair{x, y};
    };
    const auto [t1, mb1] = curve_of("checkpointing", "o-", PURPLE, "activation checkpointing (batch of 8)");
    const auto [t2, mb2] = curve_of("accumulation", "s--", ORANGE, "gradient accumulation (the same 8 sequences)");
    const Opt behind = bbox("white", "none", 0.1, 0.75);
    for (std::size_t i = 0; i < t1.size(); ++i) {
        const std::string blocks = d["checkpointing"][static_cast<i64>(i)]["label"].str();
        ax.text(t1[i], mb1[i], blocks, offset(10, 5), fontsize(10.5), color("#5d3f85"), behind);
    }
    for (std::size_t i = 0; i < t2.size(); ++i) {
        const i64 k = d["accumulation"][static_cast<i64>(i)]["accum"].integer();
        ax.text(t2[i], mb2[i], f("{} × {}", 8 / k, k), offset(-9, -14), ha("right"), fontsize(10.5), color("#b35900"), behind);
    }
    ax.set_xlim(fastest * 0.95, slowest * 1.08).set_ylim(0, std::nullopt);
    ax.set_xlabel("time per training step (ms)").set_ylabel("peak memory of the step (MB)");
    ax.grid().legend(loc("upper right"), fontsize(11));
    ax.set_title("Trading time for memory (6-layer GPT, 8 × 256 tokens, CPU)", fontsize(13.5));
    save(fig, "checkpointing");
}

}  // namespace

int main() {
    if (!file_exists(PrecisionResults::default_path())) {
        print("out/precision.bin is missing: training all recipes");
        run_recipes(RECIPES, transformer::load_text()).save();
    }
    const PrecisionResults runs = PrecisionResults::load();
    fig_float_formats();
    fig_fp16_underflow(runs);
    fig_precision_training(runs);
    fig_memory_breakdown();
    fig_zero_stages();
    fig_ring_allreduce();
    fig_tensor_parallel();
    fig_pipeline_schedule();
    fig_ddp_scaling();
    fig_checkpointing();
}
