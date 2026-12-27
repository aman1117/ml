/// The scripted policy on a few requests, then the same requests with a noisy model (policies.hpp).
///
///     ./run agents/policies
#include "agents/policies.hpp"

using namespace agents;

int main() {
    const Router<float>& router = load_router(true).router;
    const std::vector<std::string> requests = {
        "Convert 5 km to miles and also 3 kg to pounds",
        "Find the KV cache memory per token of LLaMA-2-7B in the docs, then convert it to KB",
        "What is my favorite optimizer?"};
    for (const bool with_noise : {false, true}) {
        const auto policy = with_noise ? noisy(router, 0.4) : scripted(router);
        print("\n######## {} ########", policy->name());
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const auto registry = make_registry({}, Json::object({{"favorite optimizer", "AdamW"}}));
            const AgentRun result = Agent(*registry, *policy, {}, nullptr, &router).run(requests[i], "", i);
            print("\nrequest: {}", requests[i]);
            print_trace(result);
            if (with_noise) print("   injected failures: {}", policy->injected());
        }
    }
    print("\nHTTPPolicy: {}",
          HTTPPolicy::available()
              ? "configured"
              : "not configured (set OPENAI_BASE_URL, OPENAI_API_KEY, AGENT_MODEL to try a real model)");
}
