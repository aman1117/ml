/// The eval harness (harness.hpp) from the command line.
///
///     ./run evals/harness list
///     ./run evals/harness run --task next_word --model gpt
///     ./run evals/harness run --task next_word bpc --model gpt rnn bigram gpt-full
///     ./run evals/harness run --task next_word --model gpt@steps=300
///     ./run evals/harness compare evals/out/next_word/gpt.summary.json evals/out/next_word/gpt_steps300.summary.json
///     ./run evals/harness build-tasks       (regenerates bpc / next_word / calibration .jsonl)
///
/// `compare` exits with status 1 on a significant regression, so a CI pipeline can stop on it.
#include "evals/harness.hpp"

#include "common/args.hpp"

using namespace evals;

/// Take the words that follow an option, up to the next option, out of the command line:
/// --task next_word bpc.
std::vector<std::string> take_list(std::vector<std::string>& words, const std::string& option) {
    const auto first = std::find(words.begin(), words.end(), option);
    if (first == words.end()) return {};
    const auto last = std::find_if(first + 1, words.end(), [](const std::string& w) { return w.starts_with("-"); });
    const std::vector<std::string> values(first + 1, last);
    words.erase(first, last);
    return values;
}
/// Args for one sub-command, which plays the part of the program name.
Args args_for(std::vector<std::string>& words, const std::string& about) {
    std::vector<char*> argv;
    for (std::string& w : words) argv.push_back(w.data());
    return Args(static_cast<int>(argv.size()), argv.data(), about);
}

int run(std::vector<std::string> words) {
    const std::vector<std::string> names = take_list(words, "--task"), specs = take_list(words, "--model");
    Args args = args_for(words, "Evaluate models on tasks.");
    std::vector<std::string> known;
    for (const Task& t : tasks()) known.push_back(t.name);
    args.str("--task", "", "one or more of " + join(known, ", "));
    args.str("--model", "", "one or more of gpt, gpt-full, rnn, bigram; options like gpt@steps=300,seed=1");
    RunOptions o;
    o.seed = args.integer("--seed", o.seed);
    if (const i64 limit = args.integer("--limit", -1, "only the first N examples (-1 = all)"); limit >= 0)
        o.limit = limit;
    o.use_cache = !args.flag("--no-cache", "ask the model again, even for known answers");
    o.out_dir = args.str("--out-dir", o.out_dir, "where results and cached answers go");
    args.done();
    if (names.empty() || specs.empty()) stop("run needs --task and --model, e.g. run --task next_word --model gpt");
    for (const std::string& name : names) find_task(name);  // complain before any training starts
    for (const std::string& spec : specs) parse_spec(spec);
    for (const std::string& spec : specs) {
        const std::unique_ptr<Model> model = get_model(spec);
        for (const std::string& name : names) run_task(find_task(name), *model, o);
    }
    return 0;
}

int compare(std::vector<std::string> words) {
    Args args = args_for(words, "Paired test of NEW against BASE; exits with status 1 on a regression.");
    CompareOptions o;
    o.split = args.str("--split", "", "default: heldout if present, else all");
    o.alpha = args.real("--alpha", o.alpha, "significance level");
    if (const double margin =
            args.real("--margin", -1, "also fail unless the CI rules out a drop bigger than this (-1 = off)");
        margin >= 0)
        o.margin = margin;
    const std::vector<std::string> files = args.positional("BASE NEW", "two .summary.json files written by `run`");
    args.done();
    if (files.size() != 2) stop("compare needs two files: compare BASE.summary.json NEW.summary.json");
    return compare(files[0], files[1], o).passes() ? 0 : 1;
}

int main(int argc, char** argv) {
    std::vector<std::string> words(argv + 1, argv + argc);
    const std::string command = words.empty() ? "" : words[0];
    if (!words.empty()) words[0] = "harness " + command;
    if (command == "run") return run(words);
    if (command == "compare") return compare(words);
    if (command == "build-tasks") return build_tasks(), 0;
    if (command == "list") {
        for (const Task& t : tasks()) print("  {:17} {:5} examples  {}", t.name, t.examples().size(), t.description);
        print("  models: gpt, gpt-full, rnn, bigram (+ options, e.g. gpt@steps=300,seed=1)");
        return 0;
    }
    print("usage: harness list | build-tasks | run ... | compare ...   (add --help to run or compare)");
    return command == "--help" || command == "-h" ? 0 : 2;
}
