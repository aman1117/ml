/// Run every agent experiment of agent_eval.hpp and print the tables.
///
///     ./run agents/agent_eval
///     ./run agents/agent_eval --runs 3          (faster, noisier)
///     ./run agents/agent_eval --http            (also run a real model, if one is configured)
#include "agents/agent_eval.hpp"

#include "common/args.hpp"

int main(int argc, char** argv) {
    lab::Args args(argc, argv,
                   "Evaluate the agent on tasks.jsonl: success, guardrail ablations, pass^k, prompt injection.");
    const auto runs = static_cast<int>(args.integer("--runs", 5, "independent runs per task for noisy configurations"));
    const auto k = static_cast<int>(args.integer("--k", 8, "runs per task for the pass^k experiment"));
    const bool http =
        args.flag("--http", "also evaluate the model behind OPENAI_BASE_URL / OPENAI_API_KEY / AGENT_MODEL");
    args.done();
    agents::run_all(runs, k, http);
}
