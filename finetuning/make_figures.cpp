/// Draw the pictures used in finetuning/README.md (saved to finetuning/images/).
///
/// Every number in every figure is computed here or by the programs behind it:
///   - finetune_results.bin from finetune.cpp (SFT and DPO curves, accuracy, forgetting, the singular
///     values of ΔW): loaded, or produced by running that experiment now;
///   - a LoRA rank sweep (r = 1, 2, 4, 16; r = 8 comes from the experiment);
///   - the base and SFT models of lora.hpp for the loss-mask picture (loaded, or trained now).
///
///     ./run finetuning/make_figures
#include "common/plot.hpp"
#include "finetuning/finetune.hpp"

using namespace finetuning_autograd;
using namespace lab::plot;

namespace {

const std::string FROZEN = "#1f77b4", LORA = "#ff7f0e", FULL = "#2ca02c", DPO = "#9467bd", BAD = "#d62728", GREY = "#444444";
const std::vector<std::pair<std::string, std::string>> MODEL_COLORS = {{"base, 1-shot prompt", "#7f7f7f"}, {"SFT full", FULL}, {"SFT full + replay", "#98df8a"},
                                                                       {"SFT LoRA r=8", LORA}, {"LoRA SFT + DPO", BAD}, {"LoRA SFT + DPO+NLL", DPO}};
std::string model_color(const std::string& name) {
    for (const auto& [n, c] : MODEL_COLORS)
        if (n == name) return c;
    return "#333333";
}

void save(Figure& fig, const std::string& name) { fig.save("finetuning/images/" + name + ".svg"); }

/// Moving average of k values (the first ones as they are).
Vec smooth(const Vec& y, std::size_t k = 10) {
    if (y.size() < k) return y;
    Vec out(y.begin(), y.begin() + static_cast<i64>(k) - 1);
    double window = std::accumulate(out.begin(), out.end(), 0.0);
    for (std::size_t i = k - 1; i < y.size(); ++i) {
        window += y[i];
        out.push_back(window / static_cast<double>(k));
        window -= y[i + 1 - k];
    }
    return out;
}
Vec steps(std::size_t n) { return arange(0, static_cast<double>(n)).vec(); }

// ---------------------------------------------------------------- data sources

Results get_results() {
    if (!file_exists(results_path())) {
        print("no finetune_results.bin yet: running the experiment of finetune.cpp...");
        const Settings s;
        save_results(summarize(run_experiment(s, false), s));
    }
    return load_results();
}
/// SFT with LoRA at other ranks: the same data, steps and learning rate as finetune.cpp.
Dict<i64, Row> rank_sweep(const Settings& s, const std::vector<i64>& ranks = {1, 2, 4, 16}) {
    const Environment env = setup();
    const Base base = get_base(env, false);
    Dict<i64, Row> out;
    for (const i64 r : ranks) {
        const double t0 = now();
        Model m{clone(*base.model)};
        apply_lora(m, r, 2.0 * static_cast<double>(r), s.targets);
        manual_seed(0);
        out[r] = sft_row(f("r={}", r), m, env, s, s.lora_lr, 0, false);
        const Row& row = out[r];
        print("  rank sweep r={:2d}: {:,} params | exact train {:.1%}, paraphrase {:.1%} | out-of-scope refusal {:.1%} | story loss {:.2f} ({:.0f} s)",
              r, row.params, row.scores.at("train").exact, row.scores.at("paraphrase").exact, row.scores.at("out_of_scope").exact, row.story_train, now() - t0);
    }
    return out;
}

// ---------------------------------------------------------------- 1. the LoRA layer

void fig_lora_diagram() {
    const std::string frozen = "#dbe9f6", adapter = "#ffe8cc";
    Figure fig(12, 5.4);
    Axes& ax = fig.axes();
    ax.set_xlim(0, 12).set_ylim(0, 6).axis_off();
    const auto part = [&](double x, double y, double w, double h, const std::string& text, const std::string& face, const std::string& edge, double size) {
        ax.box(x, y, w, h, text, fc(face), ec(edge), lw(2), fontsize(size), rounding(0.12), zorder(2));
    };
    part(1.0, 3.0, 1.5, 0.95, "x\n(N, d_in)", "white", "black", 13);
    part(4.9, 4.5, 4.2, 1.5, "W0  (d_in × d_out)\nFROZEN\nno gradient, no optimizer state", frozen, FROZEN, 12);
    part(3.8, 1.5, 1.7, 1.4, "A\n(d_in × r)\nrandom init", adapter, LORA, 12);
    part(6.4, 1.5, 1.7, 1.4, "B\n(r × d_out)\nzero init", adapter, LORA, 12);
    part(11.0, 3.0, 1.5, 0.95, "y\n(N, d_out)", "white", "black", 13);
    ax.text(5.1, 1.62, "h = xA\n(N, r)", ha("center"), va("bottom"), fontsize(11), color(LORA));
    ax.text(7.95, 1.5, "× α/r", ha("center"), va("center"), fontsize(14), color(LORA), bold());
    ax.circle(9.1, 3.0, 0.34, fc("white"), ec("black"), lw(2), zorder(2)).text(9.1, 3.0, "+", fontsize(22), ha("center"), va("center"), zorder(3));
    const auto flow = [&](Point a, Point b, const std::string& c) { ax.arrow(a, b, color(c), lw(2), shrink(0), zorder(1)); };
    flow({1.75, 3.2}, {2.8, 4.3}, "black"), flow({1.75, 2.8}, {2.95, 1.75}, LORA), flow({4.65, 1.5}, {5.55, 1.5}, LORA);
    flow({7.0, 4.3}, {8.8, 3.25}, "black"), flow({7.25, 1.5}, {7.5, 1.5}, LORA), flow({8.4, 1.6}, {8.95, 2.68}, LORA), flow({9.46, 3.0}, {10.25, 3.0}, "black");
    ax.text(6.0, 5.75, "y = x W0 + (α/r) · (x A) B          ΔW = (α/r) A B has rank ≤ r", ha("center"), fontsize(15), bold());
    ax.text(10.6, 4.4, "trainable per matrix:\nr·(d_in + d_out)\ninstead of d_in·d_out", ha("center"), va("center"), fontsize(11), color(LORA));
    ax.text(6.0, 0.15, "B = 0 at init → ΔW = 0: the model starts exactly at the pretrained one.   After training: merge W0 ← W0 + (α/r)AB, zero extra inference cost.", ha("center"),
            fontsize(10.5), color(GREY));
    save(fig, "lora_diagram");
}

// ---------------------------------------------------------------- 2. parameters

void fig_params_vs_rank(const Results& r) {
    const transformer::Config& c = GPT_CONFIG;
    const i64 d = c.d_model, D = 4096, n_all = r.rows.at("SFT full").params;
    const Vec ranks = {1, 2, 4, 8, 16, 32, 64};
    std::vector<std::string> names;
    Vec ours, big;
    for (const double rank : ranks) {
        const i64 k = static_cast<i64>(rank);
        // q, k, v and o are d x d, fc is d x 4d and proj is 4d x d
        ours.push_back(static_cast<double>(c.n_layer * (4 * finetuning::lora_param_count(d, d, k) + 2 * finetuning::lora_param_count(d, 4 * d, k))));
        big.push_back(static_cast<double>(finetuning::lora_param_count(D, D, k)));
        names.push_back(f("{}", k));
    }
    Figure fig(13, 4.8);
    const auto axes = fig.subplots(1, 2);
    const auto panel = [&](Axes& ax, const Vec& n, i64 full, const std::string& lora_label, const std::string& full_label, const std::vector<std::size_t>& marked, int decimals) {
        ax.axhline(static_cast<double>(full), color(FULL), ls("--"), lw(2), label(full_label));
        ax.plot(ranks, n, "o-", color(LORA), lw(2), label(lora_label));
        ax.set_xscale("log", 2).set_yscale("log").set_xlim(0.8, 260).set_ylim(n[0] / 3, static_cast<double>(full) * 2);
        ax.set_xticks(ranks, names).set_xlabel("rank r").grid(true, "y");
        for (const std::size_t i : marked)
            ax.text(ranks[i], n[i], f("{:,} ({:.{}%})", static_cast<i64>(n[i]), n[i] / static_cast<double>(full), decimals), offset(8, -4), ha("left"), va("top"), fontsize(10));
        ax.legend(loc("lower right"), fontsize(10));
    };
    panel(*axes[0], ours, n_all, "LoRA on q,k,v,o,fc,proj", f("full fine-tuning ({:,})", n_all), {0, 3, 6}, 1);
    axes[0]->set_title(f("Our 4-layer GPT (d = {}, V = 47)", d)).set_ylabel("trainable parameters");
    panel(*axes[1], big, D * D, "LoRA: r·(d + d)", f("full: d² = {:,}", D * D), {3, 6}, 2);
    axes[1]->set_title(f("One {}×{} matrix (a 7B model's q_proj)", D, D));
    fig.suptitle("LoRA trains r·(d_in + d_out) numbers per matrix instead of d_in·d_out");
    save(fig, "params_vs_rank");
}

// ---------------------------------------------------------------- 3. the loss mask

void fig_loss_mask() {
    finetuning::Pipeline p = finetuning::load_pipeline();
    const Chat chat = finetuning::load_data().train[0];
    const finetuning::MaskedText m = finetuning::render_with_mask(chat.messages);
    const std::vector<i64> ids = p.vocab.encode(m.text);
    const i64 T = static_cast<i64>(ids.size()) - 1;
    const auto losses = [&](transformer::GPT<float>& model) {  // -log p of every character but the first
        const ArrD probs = softmax(model.forward(ArrI({1, T}, {ids.begin(), ids.end() - 1})).as<double>());
        Vec out;
        for (i64 t = 0; t < T; ++t) out.push_back(-std::log(probs(0, t, ids[t + 1])));
        return out;
    };
    const Vec base = losses(p.base), sft = losses(p.sft);
    const std::vector<std::string> chars = utf8_chars(m.text);
    std::vector<std::string> names, base_colors, sft_colors;
    double sum_base = 0, sum_sft = 0, n = 0;
    i64 first = T;  // the first trained target
    for (i64 t = 0; t < T; ++t) {
        const std::string& ch = chars[t + 1];
        names.push_back(ch == finetuning::ASSISTANT ? "<a>" : ch == finetuning::END ? "<e>" : ch == " " ? "␣" : ch);
        const bool trained = m.mask[t + 1] > 0;
        base_colors.push_back(trained ? "#7f7f7f" : "#d4d4d4"), sft_colors.push_back(trained ? FULL : "#c0e6b9");
        if (trained) sum_base += base[t], sum_sft += sft[t], ++n, first = std::min(first, t);
    }

    Figure fig(15, 6.6);
    const auto axes = fig.subplots(2, 1, {.height_ratios = {1, 2.6}});
    Axes& top = *axes[0];
    top.set_xlim(-0.5, static_cast<double>(T) - 0.5).set_ylim(0, 1).axis_off();
    for (i64 t = 0; t < T; ++t) {
        const bool trained = t >= first;
        top.rect(static_cast<double>(t) - 0.46, 0.1, 0.92, 0.5, fc(trained ? "#c7e9c0" : "#eeeeee"), ec(trained ? FULL : "#bbbbbb"), lw(1));
        const double size = names[t].size() > 2 && names[t][0] == '<' ? 8.5 : 11;
        if (trained) top.text(static_cast<double>(t), 0.35, names[t], ha("center"), va("center"), fontsize(size), bold());
        else top.text(static_cast<double>(t), 0.35, names[t], ha("center"), va("center"), fontsize(size), color("#777777"));
    }
    top.text(-0.46, 0.74, "Each box is a TARGET: the character predicted from everything before it (<a> = <|assistant|>, <e> = <|end|>).\n"
                          "Green = mask 1: trained.  Grey = mask 0: context only.", fontsize(11), va("bottom"));

    Axes& ax = *axes[1];
    Vec left, right;
    for (i64 t = 0; t < T; ++t) left.push_back(static_cast<double>(t) - 0.2), right.push_back(static_cast<double>(t) + 0.2);
    ax.axvspan(-0.5, static_cast<double>(first) - 0.5, color("#f6f6f6"), zorder(0));
    ax.bar(left, base, 0.4, colors(base_colors)).bar(right, sft, 0.4, colors(sft_colors));
    ax.set_xlim(-0.5, static_cast<double>(T) - 0.5).set_ylim(0, *std::max_element(base.begin(), base.end()) * 1.2);
    ax.set_xticks(steps(static_cast<std::size_t>(T)), names, fontsize(8.5)).set_ylabel("loss on this target (nats)");
    ax.set_title(f("Loss of every character. Masked SFT loss = mean over the {} green targets: base {:.2f} → SFT {:.3f}", static_cast<i64>(n), sum_base / n, sum_sft / n));
    ax.text(0.01, 0.95, "prompt: computed, then multiplied by 0", axes_coords(), va("top"), fontsize(11), color("#666666"));
    ax.annotate(f("<|end|>: {:.1f} → {:.2f}\n(the base never saw it)", base.back(), sft.back()), {static_cast<double>(T) - 1.2, base.back()}, {static_cast<double>(T) - 9.5, base.back() * 1.08}, fontsize(10));
    ax.legend({patch_handle("base model", color("#7f7f7f")), patch_handle("after LoRA SFT", color(FULL))}, loc("upper center"), fontsize(10));
    save(fig, "loss_mask");
}

// ---------------------------------------------------------------- 4. SFT curves and the rank sweep

void fig_sft_curves(const Results& r, Dict<i64, Row> sweep) {
    sweep[8] = r.rows.at("SFT LoRA r=8");
    std::vector<i64> ranks = sweep.keys();
    std::sort(ranks.begin(), ranks.end());
    const Row& full = r.rows.at("SFT full");
    Figure fig(16, 5);
    const auto axes = fig.subplots(1, 3, {.width_ratios = {1.35, 1, 1}});

    Axes& curves = *axes[0];
    curves.plot(steps(full.curve.size()), smooth(full.curve), color(FULL), lw(2.2), label(f("full FT ({:,} params)", full.params)));
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        const Row& row = sweep[ranks[i]];
        const double shade = 0.35 + 0.6 * static_cast<double>(i) / static_cast<double>(ranks.size() - 1);
        curves.plot(steps(row.curve.size()), smooth(row.curve), color(cmap_color("Oranges", shade)), lw(1.8), label(f("LoRA r={} ({:,})", ranks[i], row.params)));
    }
    curves.set_yscale("log").set_xlabel("SFT step (16 chats each)").set_ylabel("masked training loss (smoothed)").set_title("SFT training curves").legend();

    Vec x, train, paraphrase, refusal, story;
    std::vector<std::string> names;
    for (const i64 k : ranks) {
        const Row& row = sweep[k];
        x.push_back(static_cast<double>(k)), names.push_back(f("{}", k));
        train.push_back(100 * row.scores.at("train").exact), paraphrase.push_back(100 * row.scores.at("paraphrase").exact);
        refusal.push_back(100 * row.scores.at("out_of_scope").exact), story.push_back(row.story_train);
    }
    Axes& ax = *axes[1];
    ax.axhline(100 * full.scores.at("paraphrase").exact, color(FULL), ls(":"), lw(2), label("full FT, paraphrase"));
    ax.plot(x, train, "o-", color("#555555"), lw(2), label("train exact"));
    ax.plot(x, paraphrase, "o-", color(LORA), lw(2), label("paraphrase exact"));
    ax.plot(x, refusal, "s--", color(DPO), lw(2), label("out-of-scope refusal"));
    ax.set_xscale("log", 2).set_xticks(x, names).set_ylim(-3, 105).set_xlabel("LoRA rank r (alpha = 2r)").set_ylabel("% of questions").set_title("Accuracy vs rank").legend(loc("lower right"));

    Axes& forgetting = *axes[2];
    forgetting.axhline(full.story_train, color(FULL), ls(":"), lw(2), label("full FT"));
    forgetting.plot(x, story, "^-", color(BAD), lw(2), label("LoRA"));
    forgetting.axhline(std::log(47.0), color(GREY), ls("--"), lw(1), label("uniform guessing"));
    forgetting.set_xscale("log", 2).set_xticks(x, names).set_ylim(0, std::max(full.story_train, *std::max_element(story.begin(), story.end())) * 1.12);
    forgetting.set_xlabel("LoRA rank r (alpha = 2r)").set_ylabel("story loss after SFT").set_title("Forgetting vs rank").legend(loc("lower right"));
    save(fig, "sft_curves");
}

// ---------------------------------------------------------------- 5. all results

void fig_results(const Results& r) {
    struct Group {
        std::string split;
        double Score::* value;
        std::string name;
    };
    const std::vector<Group> groups = {{"train", &Score::exact, "train\nexact"}, {"paraphrase", &Score::exact, "paraphrase\nexact"}, {"paraphrase", &Score::format, "paraphrase\nformat"},
                                       {"unseen_fact", &Score::exact, "unseen fact\nexact"}, {"unseen_fact", &Score::format, "unseen fact\nformat"},
                                       {"out_of_scope", &Score::exact, "out of scope\nrefusal"}, {"unknown_place", &Score::exact, "unknown place\nrefusal"}};
    Figure fig(16, 5.8);
    const auto axes = fig.subplots(1, 2, {.width_ratios = {2.6, 1}});
    Axes& ax = *axes[0];
    const double models = static_cast<double>(r.rows.size()), w = 0.8 / models;
    std::vector<std::string> group_names;
    for (const Group& g : groups) group_names.push_back(g.name);
    for (std::size_t i = 0; const auto& [name, row] : r.rows) {
        Vec x, h;
        for (std::size_t g = 0; g < groups.size(); ++g) x.push_back(static_cast<double>(g) + (static_cast<double>(i) - (models - 1) / 2) * w), h.push_back(100 * row.scores.at(groups[g].split).*groups[g].value);
        ax.bar(x, h, w, color(model_color(name)), label(name));
        ++i;
    }
    ax.set_xticks(steps(groups.size()), group_names, fontsize(10)).set_ylim(0, 128).set_yticks({0, 20, 40, 60, 80, 100}).set_ylabel("% of questions").grid(true, "y");
    ax.set_title("Held-out evaluation (greedy decoding; the base model scores 0 everywhere)").legend(loc("upper center"), ncol(3), fontsize(10));

    Axes& story = *axes[1];
    Vec left, right, train, val;
    std::vector<std::string> names, tints;
    for (std::size_t i = 0; const auto& [name, row] : r.rows) {
        const double x = static_cast<double>(i++);
        left.push_back(x - 0.2), right.push_back(x + 0.2), train.push_back(row.story_train), val.push_back(row.story_val);
        tints.push_back(model_color(name));
        names.push_back(replace_all(replace_all(replace_all(name, ", 1-shot prompt", ""), "LoRA SFT + ", "+ "), "SFT ", ""));
    }
    story.bar(left, train, 0.4, colors(tints)).bar(right, val, 0.4, colors(tints), alpha(0.5), hatch("//"));
    story.axhline(std::log(47.0), color(GREY), ls("--"), lw(1));
    story.set_xticks(steps(names.size()), names, rotation(30), ha("right"), fontsize(10)).set_ylim(0, 8.8).set_ylabel("loss per char on the pretraining text");
    story.set_title("Catastrophic forgetting").legend({patch_handle("story, train part", color("#7f7f7f")), patch_handle("story, held-out part", color("#7f7f7f"), alpha(0.5), hatch("//")),
                                                                 line_handle("uniform guessing, ln 47", color(GREY), ls("--"), lw(1))}, loc("upper right"), fontsize(9.5));
    save(fig, "results");
}

// ---------------------------------------------------------------- 6. DPO

void fig_dpo(const Results& r) {
    Figure fig(16, 4.8);
    const auto axes = fig.subplots(1, 3);
    const std::vector<std::tuple<std::string, std::string, std::string>> runs = {{"LoRA SFT + DPO", "DPO", BAD}, {"LoRA SFT + DPO+NLL", "DPO + NLL", DPO}};
    for (const auto& [name, text, c] : runs) {
        const std::vector<DpoStep>& h = r.rows.at(name).dpo;
        const auto curve = [&](double DpoStep::* value) {
            Vec v;
            for (const DpoStep& s : h) v.push_back(s.*value);
            return smooth(v);
        };
        const Vec x = steps(h.size());
        axes[0]->plot(x, curve(&DpoStep::margin), color(c), lw(2), label(text));
        axes[1]->plot(x, curve(&DpoStep::chosen), color(c), lw(2), label(text + ": chosen"));
        axes[1]->plot(x, curve(&DpoStep::rejected), color(c), lw(2), ls("--"), label(text + ": rejected"));
        axes[2]->plot(x, curve(&DpoStep::loss), color(c), lw(2), label(text));
    }
    axes[0]->set_title("Margin z = β[(Δ chosen) − (Δ rejected)]").set_ylabel("mean over the batch (smoothed)");
    axes[1]->axhline(0, color(GREY), lw(1)).set_title("Δ log π = log π − log π_ref of each answer");
    axes[2]->axhline(std::log(2.0), color(GREY), ls(":"), lw(1.2)).set_ylim(-0.02, 0.76).set_title("DPO loss −log σ(z)");
    axes[2]->text(static_cast<double>(r.settings.dpo_steps) * 0.98, std::log(2.0) + 0.012, "log 2 (start)", ha("right"), va("bottom"), fontsize(9.5));
    axes[1]->legend(loc("lower left"));
    axes[0]->legend(loc("lower right"));
    axes[2]->legend(loc("center right"));
    for (Axes* ax : axes) ax->set_xlabel(f("DPO step ({} pairs each)", r.settings.batch_size));
    save(fig, "dpo_curves");
}

// ---------------------------------------------------------------- 7. the spectrum of ΔW

void fig_spectrum(const Results& r) {
    Figure fig(14, 5);
    const auto axes = fig.subplots(1, 2);
    Axes& ax = *axes[0];
    const auto index = [](const ArrD& s) { return arange(1, static_cast<double>(s.size()) + 1).vec(); };
    const std::vector<std::tuple<std::string, std::string, std::string>> kinds = {{"attn.c_attn", "q,k,v (c_attn)", FROZEN}, {"attn.c_proj", "o (attn c_proj)", DPO}, {"mlp.c_fc", "MLP in (c_fc)", FULL}, {"mlp.c_proj", "MLP out (c_proj)", BAD}};
    ax.axvline(static_cast<double>(r.settings.rank), color(LORA), ls(":"), lw(2));
    ax.text(static_cast<double>(r.settings.rank) + 1.5, 1.02, f("r = {}", r.settings.rank), color(LORA), fontsize(11), va("center"));
    for (const auto& [kind, text, c] : kinds)
        for (bool first = true; const auto& [name, s] : r.full)
            if (contains(name, kind)) {
                if (first) ax.plot(index(s), s / s[0], color(c), lw(1.5), alpha(0.8), label(text));
                else ax.plot(index(s), s / s[0], color(c), lw(1.5), alpha(0.8));
                first = false;
            }
    ax.plot(index(r.random), r.random / r.random[0], color(GREY), ls("--"), lw(2), label("random Gaussian matrix"));
    ax.set_xlabel("singular value index i").set_ylabel("σ_i / σ_1").set_title(f("Full fine-tuning: singular values of ΔW (all {} matrices)", r.full.size())).legend(loc("upper right"));

    Axes& energy = *axes[1];
    const std::string k0 = "h.0.attn.c_attn.W";
    energy.axhline(0.9, color("#999999"), ls(":"), lw(1));
    const std::vector<std::tuple<std::string, const ArrD*, std::string, std::string>> curves = {{"full fine-tuning", &r.full.at(k0), FULL, "-"}, {f("LoRA r={}", r.settings.rank), &r.lora.at(k0), LORA, "-"}, {"random Gaussian", &r.random, GREY, "--"}};
    for (const auto& [text, s, c, style] : curves) {
        const double k90 = static_cast<double>(energy_rank(*s));
        energy.plot(index(*s), cumsum(*s * *s) / sum(*s * *s), color(c), ls(style), lw(2.2), label(text));
        energy.plot({k90}, {0.9}, "o", color(c)).text(k90, 0.9, f("{:g}", k90), offset(5, -4), ha("left"), va("top"), color(c), fontsize(11), bold());
    }
    energy.set_xlabel("number of singular directions k").set_ylabel("fraction of ‖ΔW‖² in the top k").set_title("Cumulative energy, h.0.attn.c_attn (128×384)").legend(loc("lower right"), fontsize(10));
    save(fig, "delta_spectrum");
}

}  // namespace

int main() {
    const double t0 = now();
    set_num_threads(THREADS);
    const Results r = get_results();
    print("rank sweep (LoRA SFT at r = 1, 2, 4, 16)...");
    const Dict<i64, Row> sweep = rank_sweep(r.settings);
    fig_lora_diagram();
    fig_params_vs_rank(r);
    fig_loss_mask();
    fig_sft_curves(r, sweep);
    fig_results(r);
    fig_dpo(r);
    fig_spectrum(r);
    print("done in {:.0f} s", now() - t0);
}
