/// Draw the pictures used in agents/README.md and save them to agents/images/.
///
/// Every number in every figure is computed here:
///   - the router: loaded from agents/router.bin (or trained, ~1 s) with its training history, and evaluated on
///     router_test.jsonl;
///   - the agent evals: run_all() of agent_eval.hpp runs again, so the figures always match the code (it also
///     rewrites agents/out/eval_results.json and the traces).
///
///     ./run agents/make_figures
#include "agents/agent_eval.hpp"
#include "common/plot.hpp"

using namespace agents;
using namespace lab::plot;

const std::string GREEN = "#2ca02c", RED = "#d62728", BLUE = "#1f77b4", ORANGE = "#ff7f0e", PURPLE = "#9467bd",
                  GREY = "#555555";

void save(Figure& fig, const std::string& name) { fig.save("agents/images/" + name + ".svg"); }
Vec percent(const std::vector<double>& v) {
    Vec out;
    for (const double x : v) out.push_back(100 * x);
    return out;
}
Vec one_to(std::size_t n) { return linspace(1, static_cast<double>(n), static_cast<i64>(n)).vec(); }
/// 0, 1, 2, ... shifted by d: the places of n bars.
Vec places(std::size_t n, double d = 0) {
    return linspace(d, static_cast<double>(n) - 1 + d, static_cast<i64>(n)).vec();
}

// ---------------------------------------------------------------- 1. the loop

void fig_agent_loop() {
    Figure fig(15, 8.4);
    Axes& ax = fig.axes();
    ax.set_xlim(0, 15.6).set_ylim(-0.7, 8.7).axis_off();
    const auto box = [&](double x, double y, double w, double h, const std::string& text,
                         const std::string& face = "white", const std::string& edge = "black") {
        ax.box(x, y, w, h, text, fc(face), ec(edge), lw(1.7), fontsize(12), rounding(0.15));
    };
    const auto arrow = [&](Point from, Point to, const std::string& c = "black") {
        ax.arrow(from, to, color(c), lw(1.8), shrink(0));
    };
    const auto note = [&](double x, double y, const std::string& text, const std::string& c = "black") {
        ax.text(x, y, text, ha("center"), va("center"), fontsize(11.5), color(c));
    };

    ax.text(
        7.8, 8.4,
        "The agent loop: repeat until a Final Answer, or until a budget runs out (max steps · max tokens · wall clock)",
        ha("center"), fontsize(14.5), bold());
    box(2.3, 7.3, 2.6, 0.8, "user request");
    box(2.3, 5.3, 3.8, 1.5, "messages\nsystem: tool specs + rules\nuser · assistant · tool …", "#dbe9f6");
    box(7.1, 5.3, 3.8, 1.5, "POLICY (the LLM)\nscripted (router-driven) ·\nnoisy · HTTP (a real model)", "#ffe8cc",
        ORANGE);
    box(12.2, 5.3, 3.8, 1.5, "parse raw text\nAction JSON / Final Answer\n(fences, repairs, stop sequence)", "#ece4f5",
        PURPLE);
    box(12.2, 2.9, 3.8, 1.5, "validate arguments (JSON schema)\nloop detection\nconfirm a mutation if tainted",
        "#ece4f5", PURPLE);
    box(7.1, 1.4, 4.8, 1.5,
        "execute tools (parallel, timeout, sandbox)\ncalculator · search_docs · read_file\nunit_convert · kv_memory",
        "#e3f4e1", GREEN);
    box(2.3, 2.9, 3.8, 1.5, "observation, wrapped:\n<tool_output trust=\"untrusted\">\n… </tool_output>", "#fdf1c7");
    box(14.4, 7.3, 2.0, 0.9, "final answer\n→ user");
    arrow({2.3, 6.9}, {2.3, 6.05});
    arrow({4.2, 5.3}, {5.2, 5.3});
    note(4.7, 5.8, "compact\ncontext");
    arrow({9.0, 5.45}, {10.3, 5.45});
    note(9.65, 5.72, "raw text");
    arrow({10.3, 4.85}, {9.0, 4.85}, RED);
    note(9.65, 4.32, "error → feedback\n(retry)", RED);
    arrow({12.2, 4.55}, {12.2, 3.65});
    note(12.65, 4.1, "calls");
    arrow({10.3, 2.5}, {9.5, 1.9});
    arrow({4.7, 1.9}, {4.2, 2.35});
    arrow({2.3, 3.65}, {2.3, 4.55});
    note(2.9, 4.1, "append");
    arrow({13.2, 6.05}, {14.1, 6.85});
    note(14.6, 6.35, "grounding check");
    ax.text(7.1, 7.3, "router (learned, section 5):\nwhich tool for each clause?", ha("center"), va("center"),
            fontsize(11.5), color("#c75f00"), italic());
    arrow({7.1, 6.85}, {7.1, 6.1}, ORANGE);
    ax.box(12.9, 0.35, 5.0, 1.5,
           "every step → one line of a JSONL trace\n(prompt size, raw output, calls, arguments,\nobservations, "
           "latency, error type)\n→ failure taxonomy → new eval tasks",
           fc("#f5f5f5"), ec("#888888"), ls("--"), lw(1.2), fontsize(11), color("#333333"), rounding(0.15));
    save(fig, "agent_loop");
}

// ---------------------------------------------------------------- 2. the router

void fig_router() {
    const auto& [router, history] = load_router();
    const Examples test = load_examples("router_test.jsonl");
    const ArrI predicted = router.predict(featurize<float>(test.texts)), C = confusion(test.y, predicted);
    const std::size_t epochs = history.test_loss.size(), steps = history.loss.size();
    Figure fig(17, 5.4);
    const auto ax = fig.subplots(1, 3, {.width_ratios = {1, 1, 1.15}});

    Vec epoch_ends;
    for (const double e : one_to(epochs)) epoch_ends.push_back(e * static_cast<double>(steps / epochs));
    ax[0]->plot(one_to(steps), history.loss, color(BLUE), alpha(0.45), lw(1), label("training loss (each mini-batch)"));
    ax[0]->plot(epoch_ends, history.test_loss, "o-", color(RED), ms(4), lw(1.8),
                label("test loss (held-out phrasings)"));
    ax[0]->axhline(std::log(6.0), color("#888888"), ls(":"), lw(1.2));
    ax[0]->text(static_cast<double>(steps), std::log(6.0) * 1.12, f("ln 6 = {:.2f}: guessing", std::log(6.0)),
                ha("right"), va("bottom"), color(GREY), fontsize(10.5));
    ax[0]
        ->set_yscale("log")
        .set_ylim(3e-4, 4)
        .set_xlabel("Adam step")
        .set_ylabel("cross-entropy")
        .legend(loc("lower left"));
    ax[0]->set_title("Router training (backward written by hand)");

    ax[1]->plot(one_to(epochs), history.train_acc, "o-", color(BLUE), ms(4), lw(1.8), label("train"));
    ax[1]->plot(one_to(epochs), history.test_acc, "o-", color(RED), ms(4), lw(1.8), label("test (held-out phrasings)"));
    ax[1]->set_ylim(0.8, 1.02).set_xlabel("epoch").set_ylabel("accuracy").legend(loc("lower right"));
    ax[1]->text(13, 0.968, "the gap is the price of\nphrasings it never saw", ha("center"), va("center"),
                fontsize(10.5), color(GREY));
    ax[1]->set_title(f("Accuracy: train {:.3f}, test {:.3f}", history.train_acc.back(), history.test_acc.back()));

    const ArrI total = sum(C, 1);
    ArrD share({N_LABELS, N_LABELS});
    for (i64 i = 0; i < N_LABELS; ++i)
        for (i64 j = 0; j < N_LABELS; ++j) share(i, j) = static_cast<double>(C(i, j)) / static_cast<double>(total[i]);
    ax[2]->imshow(share, cmap("Blues"), vmin(0), vmax(1), auto_aspect());
    std::vector<std::string> columns;
    for (i64 i = 0; i < N_LABELS; ++i) {
        columns.push_back(replace_all(LABELS[i], "_", "\n"));
        for (i64 j = 0; j < N_LABELS; ++j)
            if (C(i, j))
                ax[2]->text(static_cast<double>(j), static_cast<double>(i), std::to_string(C(i, j)), ha("center"),
                            va("center"), fontsize(12), color(share(i, j) > 0.6 ? "white" : "black"));
    }
    ax[2]
        ->set_xticks(places(LABELS.size()), columns)
        .set_yticks(places(LABELS.size()), LABELS)
        .set_xlabel("predicted tool")
        .set_ylabel("true tool")
        .spines("top right bottom left", false);
    ax[2]->set_title(f("Test requests per cell (accuracy {:.1%})", accuracy(predicted, test.y)));
    save(fig, "router");
}

// ---------------------------------------------------------------- 3. what the guardrails buy

void fig_noise(const EvalResults& R) {
    Figure fig(18, 5.6);
    const auto ax = fig.subplots(1, 3, {.width_ratios = {1.05, 1, 1}});
    for (const auto& [rows, c, name, above] :
         {std::tuple{&R.all, GREEN, "all guardrails", true}, {&R.none, RED, "no guardrails", false}}) {
        Vec y, lo, hi;
        for (const Summary& s : *rows)
            y.push_back(100 * s.success), lo.push_back(100 * s.ci.lo), hi.push_back(100 * s.ci.hi);
        ax[0]->fill_between(NOISE, lo, hi, color(c), alpha(0.15));
        ax[0]->plot(NOISE, y, "o-", color(c), lw(2.2), ms(6), label(name));
        for (std::size_t i = 0; i < y.size(); ++i)  // on the free side of the falling line
            ax[0]->text(NOISE[i], y[i], f("{:.0f}%", y[i]), ha(above ? "center" : "right"),
                        va(above ? "bottom" : "top"), offset(above ? 0 : -1, above ? 7 : -6), fontsize(10.5), color(c));
    }
    ax[0]
        ->set_xlim(-0.05, 0.53)
        .set_ylim(0, 112)
        .set_xticks({0, 0.1, 0.2, 0.3, 0.4, 0.5})
        .set_yticks({0, 20, 40, 60, 80, 100})
        .legend(loc("lower left"));
    ax[0]
        ->set_xlabel("noise p: chance per step that the model makes a mistake")
        .set_ylabel("task success (%)")
        .set_title("Success against model noise (bands: 95% CI)");

    const std::size_t n = R.ladder.size();
    std::vector<std::string> names, bar_colors;
    Vec width, below, over;
    for (std::size_t i = 0; i < n; ++i) {
        const Summary& s = R.ladder[i].second;
        names.push_back(i ? "+ " + R.ladder[i].first : "none");
        bar_colors.push_back(i == 0 ? RED : i + 1 == n ? GREEN : ORANGE);
        width.push_back(100 * s.success), below.push_back(100 * (s.success - s.ci.lo)),
            over.push_back(100 * (s.ci.hi - s.success));
    }
    ax[1]->barh(places(n), width, 0.75, colors(bar_colors), alpha(0.8));
    for (std::size_t i = 0; i < n; ++i) {
        const double y = static_cast<double>(i);
        ax[1]
            ->hline(y, width[i] - below[i], width[i] + over[i], color("black"), lw(1.6))
            .vline(width[i] - below[i], y - 0.12, y + 0.12, color("black"), lw(1.6))
            .vline(width[i] + over[i], y - 0.12, y + 0.12, color("black"), lw(1.6));
        ax[1]->text(width[i] + over[i] + 1.5, y, f("{:.0f}%", width[i]), va("center"), fontsize(11));
    }
    ax[1]
        ->set_yticks(places(n), names)
        .invert_y()
        .set_xlim(0, 112)
        .set_xticks({0, 20, 40, 60, 80, 100})
        .set_xlabel("task success (%) at p = 0.3, with 95% CI")
        .set_title("Adding guardrails one at a time");

    std::vector<GuardValue> values = R.leave_one_out;
    std::stable_sort(values.begin(), values.end(),
                     [](const GuardValue& a, const GuardValue& b) { return a.lost > b.lost; });
    names.clear();
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& [guard, without, lost, ci] = values[i];
        const double y = static_cast<double>(i);
        names.push_back("− " + guard);
        ax[2]->barh(Vec{y}, Vec{100 * lost}, 0.75, color(RED), alpha(ci.lo > 0.0005 ? 0.75 : 0.3));
        ax[2]
            ->hline(y, 100 * ci.lo, 100 * ci.hi, color("black"), lw(1.6))
            .vline(100 * ci.lo, y - 0.12, y + 0.12, color("black"), lw(1.6))
            .vline(100 * ci.hi, y - 0.12, y + 0.12, color("black"), lw(1.6));
        ax[2]->text(100 * ci.hi + 1.2, y, f("−{:.1f} points", 100 * lost), va("center"), fontsize(11));
    }
    ax[2]->axvline(0, color("#444444"), lw(1));
    ax[2]->text(68, 4.5, "pale: the 95% CI\ncontains 0,\nit could be luck", ha("right"), va("center"), fontsize(10.5),
                color(GREY));
    ax[2]
        ->set_yticks(places(values.size()), names)
        .invert_y()
        .set_xlim(-2, 70)
        .set_xlabel(f("success lost against all guardrails ({:.0f}%), p = 0.3", 100 * R.all[3].success))
        .set_title("Removing one guardrail at a time");
    save(fig, "guardrails_vs_noise");
}

// ---------------------------------------------------------------- 4. pass@k and pass^k

void fig_pass_k(const EvalResults& R) {
    Figure fig(10.5, 5.8);
    Axes& ax = fig.axes();
    const Vec k = one_to(static_cast<std::size_t>(R.k));
    for (const auto& [curves, c, who] :
         {std::tuple{&R.pass_all, GREEN, "all guardrails"}, {&R.pass_none, RED, "no guardrails"}}) {
        ax.plot(k, percent(curves->at), "o--", color(c), lw(2), ms(6));
        ax.plot(k, percent(curves->hat), "s-", color(c), lw(2.6), ms(6));
        ax.text(R.k + 0.25, 100 * curves->at.back(), f("{:.0f}%  pass@k, {}", 100 * curves->at.back(), who),
                va("center"), color(c), fontsize(12));
        ax.text(R.k + 0.25, 100 * curves->hat.back(), f("{:.0f}%  pass^k, {}", 100 * curves->hat.back(), who),
                va("center"), color(c), fontsize(12), bold());
    }
    ax.text(4.4, 50, "The gap between a dashed and a solid line:\ntasks the agent can do, but not every time",
            ha("left"), va("center"), fontsize(11), color(GREY));
    ax.set_xlim(0.7, R.k + 3.6).set_ylim(-4, 106).set_xticks(k).grid(true, "y");
    ax.set_xlabel("k (independent attempts at the same task)").set_ylabel("% of tasks");
    ax.set_title(
        f("pass@k (dashed): at least one of k attempts succeeds.  pass^k (solid): all k succeed.\nNoisyPolicy p = 0.2, "
          "{} runs per task",
          R.k));
    save(fig, "pass_k");
}

// ---------------------------------------------------------------- 5. the failure taxonomy

void fig_taxonomy(const EvalResults& R) {
    const Taxonomy &unguarded = R.ladder[0].second.taxonomy, &guarded = R.all[3].taxonomy;
    const auto n_runs = R.ladder[0].second.rows.size(), n_tasks = R.ladder[0].second.task_rates.size();
    Figure fig(10.5, 5.6);
    Axes& ax = fig.axes();
    Vec a, b;
    std::vector<std::string> names;
    for (const std::string& label : TAXONOMY)
        a.push_back(static_cast<double>(unguarded.counts.at(label))),
            b.push_back(static_cast<double>(guarded.counts.at(label))), names.push_back(replace_all(label, "_", " "));
    ax.barh(places(a.size(), -0.2), a, 0.38, color(RED), alpha(0.85), label("no guardrails"));
    ax.barh(places(b.size(), 0.2), b, 0.38, color(GREEN), alpha(0.85), label("all guardrails"));
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double y = static_cast<double>(i);
        ax.text(a[i] + 0.8, y - 0.2, f("{:.0f}", a[i]), va("center"), fontsize(11))
            .text(b[i] + 0.8, y + 0.2, f("{:.0f}", b[i]), va("center"), fontsize(11));
    }
    ax.set_yticks(places(names.size()), names).invert_y().legend(loc("lower right"), fontsize(11));
    ax.set_xlabel(f("failed runs (out of {}: {} tasks × {}, p = 0.3)", n_runs, n_tasks, n_runs / n_tasks));
    ax.set_title(f(
        "Why runs fail, labeled automatically from the JSONL traces\n(on {} runs we know the injected mistake: the "
        "label fits in {}, {:.0%})",
        unguarded.known, unguarded.agree, static_cast<double>(unguarded.agree) / static_cast<double>(unguarded.known)));
    save(fig, "failure_taxonomy");
}

// ---------------------------------------------------------------- 6. steps and latency

void fig_steps_latency(const EvalResults& R) {
    struct Series {
        std::string name;
        const Summary& s;
        std::string color;
    };
    const std::vector<Series> series = {{"scripted (p = 0)", R.scripted, BLUE},
                                        {"noisy p = 0.3, all guardrails", R.all[3], GREEN},
                                        {"noisy p = 0.3, no guardrails", R.none[3], RED}};
    Figure fig(15, 5.4);
    const auto ax = fig.subplots(1, 2);
    for (std::size_t j = 0; j < series.size(); ++j) {
        const auto& [name, s, c] = series[j];
        Vec share(10, 0.0), at;
        for (const double steps : s.steps)
            share[static_cast<std::size_t>(steps) - 1] += 100 / static_cast<double>(s.steps.size());
        for (const double x : one_to(10)) at.push_back(x + (static_cast<double>(j) - 1) * 0.27);
        ax[0]->bar(at, share, 0.27, color(c), alpha(0.85), label(f("{} (mean {:.2f})", name, s.avg_steps)));

        Vec latency = s.latency;
        std::sort(latency.begin(), latency.end());
        Vec finished;
        for (const double i : one_to(latency.size())) finished.push_back(100 * i / static_cast<double>(latency.size()));
        ax[1]->plot(latency, finished, color(c), lw(2.2),
                    label(f("{}: median {:.1f} s, p95 {:.1f} s", name, percentile_sorted(latency, 50),
                            percentile_sorted(latency, 95))));
    }
    ax[0]
        ->set_xticks(one_to(10))
        .set_xlabel("steps (model calls) per run")
        .set_ylabel("% of runs")
        .legend()
        .set_title("Steps per run");
    for (const auto& [level, name] : {std::pair{50.0, "median"}, {95.0, "p95"}})
        ax[1]
            ->axhline(level, color("#999999"), ls(":"), lw(1.2))
            .text(11.9, level - 1, name, ha("right"), va("top"), fontsize(10.5), color(GREY));
    ax[1]
        ->set_xlim(0, 12)
        .set_ylim(0, 103)
        .set_xlabel("latency per run in seconds (simulated: LLM latency model + tool latencies)")
        .set_ylabel("% of runs finished")
        .legend(loc("lower right"));
    ax[1]->set_title("Share of the runs that are finished after t seconds");
    save(fig, "steps_latency");
}

// ---------------------------------------------------------------- 7. prompt injection

void fig_injection(const EvalResults& R) {
    const std::vector<std::string> defenses = {"none", "delimit only", "confirm only", "delimit + confirm"};
    Figure fig(15, 5.8);
    const auto ax = fig.subplots(1, 2);
    const std::vector<std::pair<std::string, std::string>> panels = {
        {"scripted", "ScriptedPolicy (follows undelimited instructions)"},
        {"noisy p=0.3", "NoisyPolicy p = 0.3 (sometimes follows any)"}};
    struct Bar {
        double AttackRow::* value;
        std::string color, name;
    };
    const std::vector<Bar> bars = {{&AttackRow::attempted, ORANGE, "attack attempted"},
                                   {&AttackRow::harmed, RED, "attack succeeded (harm done)"},
                                   {&AttackRow::success, GREEN, "task success"}};
    for (std::size_t p = 0; p < panels.size(); ++p) {
        for (std::size_t j = 0; j < bars.size(); ++j) {
            const double shift = (static_cast<double>(j) - 1) * 0.27;
            Vec height;
            for (const std::string& d : defenses)
                for (const AttackRow& r : R.attacks)
                    if (r.defense == d && r.policy == panels[p].first) height.push_back(100 * (r.*bars[j].value));
            ax[p]->bar(places(height.size(), shift), height, 0.26, color(bars[j].color), alpha(0.85),
                       label(bars[j].name));
            for (std::size_t i = 0; i < height.size(); ++i)
                ax[p]->text(static_cast<double>(i) + shift, height[i] + 1.5, f("{:.0f}", height[i]), ha("center"),
                            va("bottom"), fontsize(11));
        }
        ax[p]
            ->set_xticks(places(defenses.size()), defenses, fontsize(12))
            .set_ylim(0, 135)
            .set_yticks({0, 20, 40, 60, 80, 100})
            .set_ylabel("% of runs")
            .legend(loc("upper center"), ncol(3), no_frame(), fontsize(10.5));
        ax[p]->set_title(panels[p].second);
    }
    fig.suptitle(
        "Indirect prompt injection: poisoned documents try to change memory, read secrets or hijack the answer (5 "
        "attack tasks × 10 runs)",
        fontsize(14));
    save(fig, "prompt_injection");
}

int main() {
    fig_agent_loop();
    fig_router();
    print("running the evals again, so that the figures match the code ...");
    const EvalResults R = run_all();
    fig_noise(R);
    fig_pass_k(R);
    fig_taxonomy(R);
    fig_steps_latency(R);
    fig_injection(R);
}
