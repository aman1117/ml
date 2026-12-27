/// Run every module's check in learning order and print a summary. CI runs this on every push.
///
///     ./run checks                       all modules, then the docs check
///     ./run checks rag agents docs       just these
///
/// A module's checks are the programs named *_check in its folder. Each exits non-zero on failure.
#include <algorithm>
#include <cstdlib>
#include <filesystem>

#include "common/args.hpp"
#include "common/process.hpp"
#include "common/text.hpp"
#include "tools/modules.hpp"

using namespace lab;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
    Args args(argc, argv, "Run every module's check in learning order.");
    std::vector<std::string> wanted = args.positional("module ...", "folders to check, or docs");
    args.done();
    std::vector<std::string> known = MODULES;
    if (file_exists(repo_path("review/review_check.cpp"))) known.push_back("review");
    known.push_back("docs");
    if (wanted.empty()) wanted = known;
    for (const std::string& m : wanted)
        if (std::find(known.begin(), known.end(), m) == known.end()) {
            eprint("unknown module {}; choose from {}", m, join(known, ", "));
            return 2;
        }

    const fs::path bin = fs::path(self_path()).parent_path().parent_path();
    int passed = 0, total = 0;
    for (const std::string& module : wanted) {
        std::vector<std::string> checks;
        if (module == "docs") {
            checks = {"tools/docs_check"};
        } else {
            for (const auto& e : fs::directory_iterator(repo_path(module)))
                if (e.path().filename().string().ends_with("_check.cpp")) checks.push_back(module + "/" + e.path().stem().string());
            std::sort(checks.begin(), checks.end(), [](const std::string& a, const std::string& b) {  // gradient checks first
                return std::pair(a.find("gradient_check") == std::string::npos, a) < std::pair(b.find("gradient_check") == std::string::npos, b);
            });
        }
        if (checks.empty()) {
            print("{:18} {:42} MISSING", module, "-");
            ++total;
        }
        for (const std::string& c : checks) {
#if defined(_WIN32)
            const std::string program = (bin / (c + ".exe")).string();
#else
            const std::string program = (bin / c).string();
#endif
            const RunResult r = run_program({program}, repo_path());
            const bool ok = r.exit_code == 0;
            if (!ok) print("{}", std::string_view(r.output));
            if (!ok && r.exit_code != 1) print("{} stopped early: exit code {}\n", c, r.exit_code);
            print("{:18} {:42} {}  ({:.1f} s)", module, c, ok ? "PASSED" : "FAILED", r.seconds);
            std::fflush(stdout);
            passed += ok, ++total;
        }
    }
    print("\n{}/{} checks passed", passed, total);
    return passed == total ? 0 : 1;
}
