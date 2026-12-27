/// Measure an LLM judge against human labels (judge.hpp).
///
///     ./run evals/judge                                            simulated judge (default biases)
///     ./run evals/judge --position-bias 0 --verbosity-bias 0       an unbiased judge
///     ./run evals/judge --show-prompt                              print one filled rubric
///     ./run evals/judge --real                                     OpenAI-compatible endpoint, set
///         OPENAI_BASE_URL (e.g. http://localhost:11434/v1), OPENAI_API_KEY, JUDGE_MODEL
#include "evals/judge.hpp"

#include <cstdlib>

#include "common/args.hpp"

using namespace evals;

int real_judge(const std::vector<Pair>& pairs) {
    std::vector<std::string> values, missing;
    for (const char* name : {"OPENAI_BASE_URL", "OPENAI_API_KEY", "JUDGE_MODEL"}) {
        const char* value = std::getenv(name);
        values.push_back(value ? value : "");
        if (values.back().empty()) missing.push_back(name);
    }
    if (!missing.empty()) {
        print("--real: skipped, environment variable(s) not set: {}.", join(missing, ", "));
        print(
            "Set e.g. OPENAI_BASE_URL=https://api.openai.com/v1 OPENAI_API_KEY=... JUDGE_MODEL=gpt-4o-mini "
            "(any OpenAI-compatible server works, e.g. a local vLLM or llama.cpp server). "
            "The simulated judge needs none of this.");
        return 0;
    }
    HttpJudge judge(values[0], values[1], values[2]);
    try {
        evaluate(judge, pairs, 1);
    } catch (const std::exception& e) {
        print("--real: the endpoint failed ({}); nothing to report.", e.what());
    }
    return 0;
}

int main(int argc, char** argv) {
    Args args(argc, argv, "Compare an LLM judge with human labels.");
    Biases b;
    b.position = args.real("--position-bias", b.position, "bonus for the answer shown first");
    b.verbosity = args.real("--verbosity-bias", b.verbosity, "bonus per doubling of the length");
    b.noise = args.real("--noise", b.noise);
    const i64 k = args.integer("--k", 5, "samples per order for majority voting");
    const bool real = args.flag("--real", "use an OpenAI-compatible endpoint");
    const bool show_prompt = args.flag("--show-prompt", "print one filled rubric");
    args.done();
    const std::vector<Pair> pairs = load_pairs();
    if (show_prompt)
        print("{}\n", f(PAIRWISE_RUBRIC, pairs[0].question, pairs[0].reference, pairs[0].answer_a, pairs[0].answer_b));
    if (real) return real_judge(pairs);

    SimulatedJudge judge(b);
    evaluate(judge, pairs, k);

    print("\n  As the position bias grows (verbosity {}, noise {}), kappa vs human:", b.verbosity, b.noise);
    const std::vector<SweepRow> rows = sweep(pairs, k, b.verbosity, b.noise);
    print("  (mean over 20 judge seeds)");
    std::string header = "   position bias";
    for (const std::string& protocol : rows[0].kappa.keys()) header += f("{:>22}", protocol);
    print("{}", header);
    for (const SweepRow& row : rows) {
        std::string line = f("  {:14.1f}", row.position_bias);
        for (const auto& [protocol, kappa] : row.kappa) line += f("{:22.3f}", kappa);
        print("{}", line);
    }

    Dict<std::string, std::vector<double>> by_kind;
    const std::vector<std::string> single = verdicts(judge, pairs, k).at("single");
    for (std::size_t i = 0; i < pairs.size(); ++i) by_kind[pairs[i].kind].push_back(single[i] == pairs[i].human);
    std::vector<std::pair<std::string, std::vector<double>>> kinds(by_kind.begin(), by_kind.end());
    std::stable_sort(kinds.begin(), kinds.end(),
                     [](const auto& x, const auto& y) { return x.second.size() > y.second.size(); });
    print("\n  single-order agreement with the human, by kind of pair:");
    for (const auto& [kind, right] : kinds) print("    {:14} {:5.0%}  ({} pairs)", kind, mean(right), right.size());
}
