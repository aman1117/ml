/// Print what is in the corpus and in the eval set (corpus.hpp), and check every label: each
/// evidence string must occur exactly once in its file, inside the section it names.
///
///     ./run rag/corpus
#include "rag/corpus.hpp"

#include <map>

#include "common/args.hpp"

using namespace rag;

int main(int argc, char** argv) {
    Args(argc, argv, "Statistics of the corpus and of the eval set, and a check of every label.").done();

    print("Corpus: the six READMEs of this repo\n");
    print("  {:24s} {:>7s} {:>6s} {:>9s}  title", "file", "chars", "lines", "sections");
    i64 chars = 0, lines = 0;
    for (const Doc& d : load_corpus()) {
        const i64 n = std::count(d.text.begin(), d.text.end(), U'\n');
        print("  {:24s} {:7,d} {:6,d} {:9d}  {}", d.name, d.size(), n, d.sections.size(), utf8_prefix(d.title(), 44));
        chars += d.size(), lines += n;
    }
    print("  {:24s} {:7,d} {:6,d}", "total", chars, lines);

    const std::vector<Question> qs = load_qa();
    print("\nEval set: {} questions in rag/qa.jsonl", qs.size());
    for (const std::string& t : QTYPES)
        print("  {:13s} {:3d}", t, std::count_if(qs.begin(), qs.end(), [&](const Question& q) { return q.type == t; }));
    std::map<std::string, int> slots;
    for (const Question& q : qs)
        for (const Slot& s : q.slots) ++slots[s[0].file.substr(0, s[0].file.find('/'))];
    std::vector<std::string> parts;
    for (const auto& [name, n] : slots) parts.push_back(f("{} {}", name, n));
    print("  gold evidence slots by file: {}", join(parts, ", "));

    const std::vector<std::string> problems = validate_qa(qs);
    if (problems.empty()) print("\nevidence check: all {} evidence strings found exactly once, in the named section", count_evidence(qs));
    for (const std::string& p : problems) print("  PROBLEM: {}", p);
    return problems.empty() ? 0 : 1;
}
