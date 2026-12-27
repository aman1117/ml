/// Docs check: the Markdown of this repository is learning material, so a broken link, a formula
/// that GitHub cannot show or a command that does not exist is a bug. It checks:
///   1. links, images and anchors, also those into the system-design and math repositories when
///      they are cloned next to this one; commands (./run ...) and file names exist
///   2. formulas are written so that GitHub shows them as maths (rules in tools/markdown.hpp);
///      code fences and <details> are balanced; no placeholders
///   3. module READMEs: required sections, sequential section numbers, every figure is shown and
///      has a "What to look at" note
///
///     ./run tools/docs_check                   whole repository
///     ./run tools/docs_check rag agents        just these folders
///     ./run tools/docs_check --need-siblings   fail if the other repositories are missing (CI)
#include "common/args.hpp"
#include "common/check.hpp"
#include "tools/markdown.hpp"
#include "tools/modules.hpp"

using namespace lab;

namespace {

std::vector<std::string> module_problems(const std::string& module, const md::Doc& d) {
    std::vector<std::string> out;
    const auto say = [&](const std::string& m) { out.push_back(d.path + ": " + m); };
    const std::string text = d.text();
    const auto secs = md::sections(d);
    for (const char* need : {"Files", "Interview check", "Exercises", "Resources"})
        if (!md::find_section(secs, need)) say(std::string("missing section '") + need + "'");
    if (!contains(text, "### Suggested order")) say("missing '### Suggested order'");
    int want = 1;
    for (const auto& [name, body] : secs)
        if (std::isdigit(static_cast<unsigned char>(name[0])) && contains(name, ". ") && std::atoi(name.c_str()) != want++) {
            say("section numbers are not sequential at '" + name + "'");
            break;
        }
    std::set<std::string> shown, on_disk;
    for (const md::Link& l : md::links(d))
        if (l.image && l.target.starts_with("images/")) shown.insert(l.target.substr(7));
    if (md::fs::exists(repo_path(module + "/images")))
        for (const auto& e : md::fs::directory_iterator(repo_path(module + "/images"))) on_disk.insert(e.path().filename().string());
    for (const std::string& i : on_disk)
        if (!shown.count(i)) say("image not shown in the README: images/" + i);
    if (shown.size() < 5) say(f("only {} figures (< 5)", shown.size()));
    if (count_of(text, "What to look at:") < shown.size()) say("a figure has no 'What to look at:' note");
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Check every Markdown file: links, formulas, commands, required sections.");
    const bool need = args.flag("--need-siblings", "fail when ../system-design or ../math is missing");
    const std::vector<std::string> folders = args.positional("folder ...", "only these folders");
    args.done();

    md::Linter lint;
    lint.self = "ml";
    lint.siblings = {"system-design", "math"};
    Checks checks("Docs");
    std::vector<std::string> problems;
    for (const std::string& path : md::files(folders)) {
        const md::Doc d = md::Doc::load(path);
        std::vector<std::string> found = lint.check(d);
        const auto parts = split(path, "/");
        if (parts.size() == 2 && parts[1] == "README.md" && std::find(MODULES.begin(), MODULES.end(), parts[0]) != MODULES.end())
            for (std::string& m : module_problems(parts[0], d)) found.push_back(std::move(m));
        checks.report(path, found.empty(), found.empty() ? "" : f("{} problem(s)", found.size()));
        problems.insert(problems.end(), found.begin(), found.end());
    }
    for (const std::string& p : problems) print("    - {}", std::string_view(p));
    print("\n{} links into system-design and math checked{}", lint.sibling_links, lint.skipped_links ? f(", {} skipped (repository not cloned next to this one)", lint.skipped_links) : "");
    if (need) checks.report("the system-design and math repositories are available", lint.skipped_links == 0);
    return checks.finish();
}
