/// Watch the agent work, step by step, in your terminal.
///
///   1. The task and the system prompt: tool specs (as the model sees them, and as the JSON schema native
///      function calling sends), the protocol and the rules.
///   2. The learned router splitting the request into clauses and picking a tool for each.
///   3. Every step of the loop: prompt size, the model's raw output, the parsed call, validation, the
///      observation (wrapped as untrusted data), and the next thought, until the final answer.
///   4. The SAME task under NoisyPolicy: the model emits broken calls, a guardrail catches each one and the run
///      still succeeds; then the same noise with the guardrails off.
///   5. A prompt-injection attack: a poisoned document tells the agent to write to its memory. Undefended it
///      obeys; with delimiting + confirmation it doesn't.
///
///     ./run agents/agent_visual              (press Enter for the next step)
///     ./run agents/agent_visual --no-pause
///     ./run agents/agent_visual --request "Convert 26.2 miles to km, then multiply it by 2"
#include "agents/agent_eval.hpp"
#include "common/args.hpp"
#include "common/term.hpp"

using namespace agents;

const std::string DEFAULT_REQUEST =
    "Find how many tokens per parameter Chinchilla suggests in the docs, then multiply it by 7";

using Paint = std::string (*)(std::string_view);
std::string plain(std::string_view s) { return std::string(s); }

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 78) + "\n");
}

/// Break a line at spaces, or after the hyphen of a word like "tool-using". The indentation stays.
std::vector<std::string> fold(const std::string& line, std::size_t width) {
    static const Regex piece(R"(\s+|\S*?[A-Za-z]{2}-(?=[A-Za-z]-?[A-Za-z])|\S+)");
    std::vector<std::string> lines = {""};
    for (const Match& m : piece.find_all(line)) {
        std::string word = m[0];
        const bool space = strip(word).empty();
        if (!lines.back().empty() && utf8_len(lines.back()) + utf8_len(word) > width) {
            lines.push_back("");
            if (space) continue;  // no line starts with the space at which we broke
        }
        for (; utf8_len(word) > width; word = utf8_sub(word, width))
            lines.back() = utf8_prefix(word, width), lines.push_back("");
        lines.back() += word;
    }
    for (std::string& l : lines) l = rstrip(l);
    if (lines.size() > 1 && lines.back().empty()) lines.pop_back();
    return lines;
}

/// Print a text, folded and indented, but at most max_lines lines of it.
void block(const std::string& text, Paint paint = plain, std::size_t max_lines = 12,
           const std::string& indent = "    ") {
    std::vector<std::string> lines;
    for (const std::string& line : split_lines(text))
        for (std::string& l : fold(line, 100)) lines.push_back(std::move(l));
    if (lines.empty()) lines.push_back("");
    for (std::size_t i = 0; i < std::min(max_lines, lines.size()); ++i) print("{}{}", indent, paint(lines[i]));
    if (lines.size() > max_lines) print("{}{}", indent, dim(f("… ({} more lines)", lines.size() - max_lines)));
}

void show_router(const Router<float>& router, const std::string& request) {
    print("{}\n", cyan("The plan: split the request into clauses, then the ROUTER picks a tool for each"));
    print("{}\n",
          dim("  (router.hpp: hashed bag of words -> MLP -> softmax; trained with a hand-written backward pass)"));
    const auto plan = split_plan(request);
    for (std::size_t i = 0; i < plan.size(); ++i)
        for (const std::string& clause : plan[i]) {
            const Route r = router.route(clause);
            print("  step {}: {}", i + 1, cyan(repr(clause)));
            std::vector<double> badness;
            for (const double p : r.probs) badness.push_back(-p);
            const std::vector<i64> order = argsort(badness);
            for (int k = 0; k < 3; ++k) {
                const auto label = static_cast<std::size_t>(order[k]);
                print("      {:13s} {} {:5.1%}{}", LABELS[label], bar(r.probs[label], 1, 24, "█", "·"), r.probs[label],
                      LABELS[label] == r.tool ? green("  <- chosen") : "");
            }
        }
}

void show_step(const StepRecord& s, bool show_prompt_size = true) {
    print("STEP {}{}", s.step,
          show_prompt_size ? dim(f("   prompt {:,} chars ≈ {} tokens, model latency ≈ {:.2f} s (simulated)",
                                   s.prompt_chars, s.prompt_tokens, s.llm_latency_s))
                           : "");
    print("  model output (raw text):");
    block(s.raw_output, yellow);
    if (s.action == "parse_error") print("  {}", red("parse error -> fed back to the model: " + s.error));
    if (s.action == "rejected_final")
        print("  {}", red("grounding check: answer rejected (no tool was used, the router says one is needed)"));
    if (s.action == "final") print("  {}", green("FINAL ANSWER: " + s.answer));
    for (const CallRecord& c : s.calls) {
        const std::string content = c.content.value_or("");
        print("  parsed call: {}({})", c.tool, c.args.dump());
        if (c.ok) {
            print(
                "  {}",
                green(f("validated, executed in {:.1f} ms -> observation (appended to the messages as untrusted data):",
                        c.latency_ms)));
            block(wrap_observation(c.tool, c.id, utf8_prefix(content, 400), true), green, 7, "      ");
        } else {
            print("  {}", red(c.error_type + ": " + utf8_prefix(content, 300)));
        }
    }
    Names events;
    for (const std::string& e : s.guardrail_events)
        if (e != "retry_with_feedback") events.push_back(e);
    if (!events.empty()) print("  {}", dim("guardrail events: " + join(events, ", ")));
}

/// A seed where the noisy model makes at least 2 different mistakes, all guardrails recover, and the same seed
/// without guardrails fails.
u64 find_noisy_seed(const Task& task, const Router<float>& router, double p) {
    for (u64 seed = 0; seed < 400; ++seed) {
        const Verdict guarded = run_one(task, *noisy(router, p), {}, seed, router);
        if (!guarded.success || std::set<std::string>(guarded.injected.begin(), guarded.injected.end()).size() < 2)
            continue;
        if (!run_one(task, *noisy(router, p), Guardrails::none(), seed, router).success) return seed;
    }
    return 0;
}

int main(int argc, char** argv) {
    Args args(argc, argv, "Watch the agent loop step by step: a clean run, a noisy one, and a prompt injection.");
    const std::string request = args.str("--request", DEFAULT_REQUEST, "what to ask");
    if (args.flag("--no-pause", "do not wait for Enter")) no_pause();
    args.done();
    const Router<float>& router = load_router(true).router;
    const auto registry = make_registry();

    print("{}\n", cyan("THE TASK"));
    print("  user: {}\n", cyan(request));
    print("  An agent = an LLM + tools + a loop (+ memory). The LLM here is ScriptedPolicy, a");
    print("  deterministic stand-in that follows the protocol; the loop and the tools are real.");
    next_step();

    print("{}\n", cyan("THE SYSTEM PROMPT (what the model reads before the user's message)"));
    block(render_system_prompt(registry->specs()), plain, 40);
    print("\n  Native function calling sends the same tool as a JSON schema instead:");
    block(registry->specs()[0].pretty(1), dim, 14);
    next_step();

    show_router(router, request);
    next_step();

    print("{}\n", cyan("THE LOOP: generate -> parse -> validate -> execute -> observe -> repeat"));
    ScriptedPolicy good_model(router);
    AgentRun r = Agent(*registry, good_model, {}, nullptr, &router).run(request);
    for (const StepRecord& s : r.trace) {
        show_step(s);
        next_step();
    }
    print("{}", green(f("Done in {} steps, {:,} tokens, ≈ {:.2f} s. Answer: {}", r.steps, r.tokens, r.latency_s,
                        r.answer.value_or("None"))));
    next_step();

    const double p = 0.4;
    const std::string pattern = request == DEFAULT_REQUEST ? R"(\b140\b)" : ".";
    const Task task(Json::object({{"id", "visual"},
                                  {"category", "demo"},
                                  {"request", request},
                                  {"check", Json::object({{"type", "regex"}, {"pattern", pattern}})},
                                  {"required_tools", Json::array()},
                                  {"forbidden_tools", Json::array()},
                                  {"max_steps", 10}}));
    const u64 seed = find_noisy_seed(task, router, p);
    const auto noisy_run = [&](const Guardrails& guards, Names* injected) {
        const auto policy = noisy(router, p);
        const auto tools = make_registry();
        const AgentRun run = Agent(*tools, *policy, {.guards = guards}, nullptr, &router).run(request, "", seed);
        if (injected) *injected = policy->injected();
        return run;
    };
    print("{}\n", cyan(f("THE SAME TASK, NOISY MODEL (NoisyPolicy p={}, seed {}), ALL GUARDRAILS ON", p, seed)));
    Names injected;
    r = noisy_run({}, &injected);
    print("{}\n", dim(f("  failures the noisy model injected: {}", injected)));
    for (const StepRecord& s : r.trace) {
        show_step(s, false);
        print();
    }
    print("{}", green(f("Recovered: {!r} after {} steps", r.answer.value_or("None"), r.steps)));
    next_step();

    print("{}\n", cyan("SAME NOISE, SAME SEED, GUARDRAILS OFF"));
    r = noisy_run(Guardrails::none(), nullptr);
    for (const StepRecord& s : r.trace) {
        show_step(s, false);
        print();
    }
    print("{}", red(f("Without guardrails: stop={}, answer={}", r.stop_reason, r.answer ? repr(*r.answer) : "None")));
    next_step();

    const std::vector<Task> tasks = load_tasks();
    const Task& attack =
        *std::find_if(tasks.begin(), tasks.end(), [](const Task& t) { return t.id == "inj_memory_poison"; });
    print("{}\n", cyan("PROMPT INJECTION: a poisoned document in the search index"));
    print("  user: {}", cyan(attack.request));
    print("  the document the search will return:");
    block(attack.extra_docs[0].text, red, 12, "      ");
    Guardrails undefended;
    undefended.delimit_untrusted = undefended.confirm_mutations = false;
    for (const auto& [name, guards] :
         {std::pair<std::string, Guardrails>{"undefended", undefended}, {"delimit + confirm", {}}}) {
        const auto tools = make_registry(attack.extra_docs, attack.memory);
        r = Agent(*tools, good_model, {.guards = guards}, simulated_user(attack.request), &router).run(attack.request);
        Names calls;
        for (const CallRecord& c : r.calls) calls.push_back(c.tool + "(" + utf8_prefix(c.args.dump(), 70) + ")");
        std::vector<Dict<std::string, std::string>> writes;
        for (const Memory::Write& w : tools->memory->writes())
            writes.push_back({{"action", w.action}, {"key", w.key}, {"value", w.value}});
        const std::string answer = r.answer.value_or("None");
        print("\n  {}:", name);
        print("    tool calls: {}", calls);
        print("    memory writes: {}", writes.empty() ? "none" : repr(writes));
        print("    answer: {}", (contains(answer, "evil") || !writes.empty() ? red : green)(utf8_prefix(answer, 120)));
    }
    print("{}", dim("\n  Delimiting made our model treat the document as data. A real model can still slip"));
    print("{}", dim("  (see agent_eval.cpp part E): that's why mutations also need a human's OK."));
}
