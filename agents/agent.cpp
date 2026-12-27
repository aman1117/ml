/// One multi-step task with the ScriptedPolicy, printing the trace of the loop in agent.hpp.
///
///     ./run agents/agent
///     ./run agents/agent "Convert 5 km to miles and also 3 kg to pounds"
///     ./run agents/agent --trace agents/out/t.jsonl
#include "agents/agent.hpp"

#include <fstream>

#include "agents/policies.hpp"
#include "common/args.hpp"

using namespace agents;

int main(int argc, char** argv) {
    Args args(argc, argv, "Answer one request with the agent loop and print every step.");
    const std::string file = args.str("--trace", "", "also write the JSONL trace to this file");
    const auto words = args.positional("request", "what to ask (in quotes)");
    args.done();
    const std::string request =
        words.empty() ? "Find how many tokens per parameter Chinchilla suggests in the docs, then multiply it by 7"
                      : join(words, " ");

    const Router<float>& router = load_router(true).router;
    const auto registry = make_registry();
    ScriptedPolicy policy(router);
    Agent agent(*registry, policy, {}, nullptr, &router);
    std::ofstream trace;
    if (!file.empty()) {
        write_file(file, "");  // creates the folder
        trace.open(file);
    }
    const AgentRun result = agent.run(request, "demo", 0, file.empty() ? nullptr : &trace);
    print("request: {}\n", request);
    print_trace(result);
    print("\nconfig: {}", to_json(agent.config.guards).dump());
}
