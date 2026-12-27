/// Mermaid check: parse every ```mermaid block with the real Mermaid parser (the library GitHub
/// draws the diagrams with), so that a diagram can never silently turn into an error box.
///
/// Mermaid only exists as a JavaScript library, so this program hands the diagrams to Node.js
/// (tools/mermaid_parse.js). It downloads the pinned library once into tools/.cache/. CI runs it
/// in its own job; it is not part of `./run checks`, which needs nothing but a C++ compiler.
///
///     ./run tools/mermaid_check
#include "common/check.hpp"
#include "common/json.hpp"
#include "common/process.hpp"
#include "tools/markdown.hpp"

using namespace lab;

int main() {
    const std::string version = "11.17.2";
    const std::string cache = repo_path("tools/.cache"), bundle = cache + "/mermaid-" + version + ".min.js";
    if (run_program({"node", "--version"}).exit_code != 0) {
        print("Node.js not found: install it to run the Mermaid check");
        return 1;
    }
    if (!file_exists(bundle)) {
        md::fs::create_directories(cache);
        const std::string url = "https://cdn.jsdelivr.net/npm/mermaid@" + version + "/dist/mermaid.min.js";
        print("downloading mermaid {} ...", version);
        const RunResult r = run_program({"curl", "--fail", "--silent", "--show-error", "--location", "--output", bundle, url});
        if (r.exit_code != 0) {
            md::fs::remove(bundle);
            print("{}", std::string_view(r.output));
            return 1;
        }
    }
    Json blocks = Json::array();
    std::set<std::string> with_diagrams;
    for (const std::string& path : md::files())
        for (const md::Fence& f : md::Doc::load(path).fences)
            if (f.language == "mermaid") {
                blocks.push_back(Json::object({{"file", path}, {"line", f.line}, {"code", join(f.content, "\n")}}));
                with_diagrams.insert(path);
            }
    const std::string input = cache + "/blocks.json";
    write_file(input, blocks.dump());

    Checks checks("Mermaid");
    const RunResult r = run_program({"node", repo_path("tools/mermaid_parse.js"), bundle, input});
    const auto lines = split_lines(strip(r.output));
    if (lines.empty() || !lines.back().starts_with("{")) {
        print("the parser did not run:\n{}", std::string_view(r.output));
        return 1;
    }
    const Json result = Json::parse(lines.back());
    const auto& errors = result["errs"].items();
    checks.report(f("{} Mermaid diagrams in {} files parse with mermaid {}", result["n"].integer(), with_diagrams.size(), version), errors.empty(), f("{} errors", errors.size()));
    for (const Json& e : errors) print("    - {}:{}: {}", e["file"].str(), e["line"].integer(), utf8_prefix(replace_all(e["err"].str(), "\n", " | "), 300));
    return checks.finish();
}
