#pragma once
/// @file
/// The corpus and the eval set: the six READMEs of this repo, parsed into a Markdown heading tree,
/// and the hand-written questions in rag/qa.jsonl with their gold evidence.
///
/// This file teaches one thing that most RAG tutorials skip: how to LABEL a retrieval eval so the
/// labels survive re-chunking. A gold label like "chunk 17 is relevant" breaks the moment you
/// change the chunk size. So each question in qa.jsonl points at the SOURCE instead: a file, a
/// section heading and a short evidence string that must appear word for word in that file. We
/// locate the string's character span once, and then any chunk from any chunker is relevant if it
/// covers at least half of that span. Change the chunker, the labels still mean the same thing.
///
///     {"id": "k07", "type": "keyword", "question": "...", "answer": "...",
///      "evidence": [{"file": "transformer/README.md",
///                    "section": "10. Generation: sampling and the KV cache",
///                    "text": "0.5 MB per token for LLaMA-2-7B in fp16",
///                    "alt": [ ...other places that also answer it... ]}]}
///
/// `evidence` is a list of SLOTS (multi-hop questions have 2: both are needed). A slot may list
/// alternatives (`alt`): any one of them satisfies the slot. Unanswerable questions have no slots:
/// the right behaviour is to abstain.
///
/// corpus.cpp prints the statistics of the corpus and of the eval set.

#include <algorithm>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "common/fmt.hpp"
#include "common/json.hpp"
#include "common/text.hpp"

namespace rag {

using namespace lab;

// ---------------------------------------------------------------- positions in a text

/// All positions in this module count characters, not bytes ("√" is one character, but three bytes
/// of UTF-8). So the documents are kept decoded, with one char32_t per character.
using Text = std::u32string;

/// The characters start, start + 1, ..., end - 1 of a text.
struct Span {
    i64 start = 0, end = 0;
    i64 size() const { return end - start; }
    friend bool operator==(const Span&, const Span&) = default;
};
inline std::string cut(const Text& text, Span s) { return utf8_encode(std::u32string_view(text).substr(s.start, s.size())); }

inline bool is_space(char32_t c) { return c == U' ' || (c >= U'\t' && c <= U'\r'); }
/// The span without the white space at both ends.
inline Span trim(const Text& text, Span s) {
    while (s.start < s.end && is_space(text[s.start])) ++s.start;
    while (s.end > s.start && is_space(text[s.end - 1])) --s.end;
    return s;
}
/// The lines inside a span, each with its newline.
inline std::vector<Span> lines_of(const Text& text, Span s) {
    std::vector<Span> out;
    while (s.start < s.end) {
        i64 e = s.start;
        while (e < s.end && text[e] != U'\n') ++e;
        e = std::min(e + 1, s.end);
        out.push_back({s.start, e});
        s.start = e;
    }
    return out;
}
/// Does this line open or close a ``` code block?
inline bool is_fence(const Text& text, Span line) {
    const Span s = trim(text, line);
    return s.size() >= 3 && text.compare(s.start, 3, U"```") == 0;
}

// ---------------------------------------------------------------- documents

struct Section {
    Span span;                      ///< from the heading line to the next heading of the same or a higher level
    int level;                      ///< 1 = "#", 2 = "##", ...
    std::string title;              ///< the heading without the #'s
    std::vector<std::string> path;  ///< titles from the document title down to this heading
};

/// Markdown headings -> sections with their heading path. Lines inside ``` code blocks are never
/// headings (a "# comment" in a shell example is not a title).
inline std::vector<Section> parse_sections(const Text& text) {
    std::vector<Section> out;
    std::vector<std::size_t> open;  // the sections we are inside of, outermost first
    const i64 n = static_cast<i64>(text.size());
    bool in_code = false;
    for (const Span line : lines_of(text, {0, n})) {
        if (is_fence(text, line)) in_code = !in_code;
        if (in_code) continue;
        i64 at = line.start;
        while (at < line.end && at - line.start < 6 && text[at] == U'#') ++at;
        if (at == line.start || at == line.end || !is_space(text[at])) continue;
        const int level = static_cast<int>(at - line.start);
        while (!open.empty() && out[open.back()].level >= level) {  // a heading closes its equals and everything below them
            out[open.back()].span.end = line.start;
            open.pop_back();
        }
        open.push_back(out.size());
        out.push_back({{line.start, n}, level, cut(text, trim(text, {at, line.end})), {}});
        for (const std::size_t k : open) out.back().path.push_back(out[k].title);
    }
    return out;
}

/// A text with every run of white space collapsed to one space, and where each kept character came
/// from. Evidence strings are written on one line, but the READMEs break their lines.
struct FlatText {
    Text text;
    std::vector<i64> from;
};
inline FlatText flatten(const Text& text) {
    FlatText out;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const bool space = is_space(text[i]);
        if (space && !out.text.empty() && out.text.back() == U' ') continue;
        out.text += space ? U' ' : text[i];
        out.from.push_back(static_cast<i64>(i));
    }
    return out;
}

struct Doc {
    std::string name;  ///< "transformer/README.md"
    Text text;
    std::vector<Section> sections;
    FlatText flat;  ///< for finding evidence strings

    Doc(std::string name, const std::string& utf8) : name(std::move(name)), text(utf8_decode(utf8)), sections(parse_sections(text)), flat(flatten(text)) {}
    i64 size() const { return static_cast<i64>(text.size()); }
    std::string title() const { return sections.empty() ? name : sections[0].title; }
    /// The innermost section containing the character at `pos`.
    const Section& section_at(i64 pos) const {
        const Section* best = &sections.at(0);
        for (const Section& s : sections)
            if (s.span.start <= pos && pos < s.span.end) best = &s;  // document order: the last match is the innermost
        return *best;
    }
    /// Every place where `evidence` occurs, whatever the line breaks.
    std::vector<Span> find_all(const std::string& evidence) const {
        const Text needle = utf8_decode(join(split(evidence), " "));
        std::vector<Span> out;
        if (needle.empty()) return out;
        for (auto i = flat.text.find(needle); i != Text::npos; i = flat.text.find(needle, i + 1))
            out.push_back({flat.from[i], flat.from[i + needle.size() - 1] + 1});
        return out;
    }
};

inline const std::vector<std::string> DOC_NAMES = {"mlp", "cnn", "rnn", "lstm", "attention", "transformer"};

/// The six READMEs, read when the program starts (so edits to them flow into the index).
inline const std::vector<Doc>& load_corpus() {
    static const std::vector<Doc> docs = [] {
        std::vector<Doc> d;
        for (const std::string& name : DOC_NAMES) d.emplace_back(name + "/README.md", replace_all(read_file(repo_path(name + "/README.md")), "\r\n", "\n"));
        return d;
    }();
    return docs;
}
/// The document with this name, or nullptr.
inline const Doc* find_doc(const std::string& name) {
    for (const Doc& d : load_corpus())
        if (d.name == name) return &d;
    return nullptr;
}

// ---------------------------------------------------------------- the eval set

inline const std::vector<std::string> QTYPES = {"keyword", "semantic", "multihop", "unanswerable"};

struct Evidence {
    std::string file, section, text;
    std::optional<Span> span;  ///< where it is; empty if the text is not found exactly once
};
using Slot = std::vector<Evidence>;  ///< alternatives: any one is enough

struct Question {
    std::string id, type, question, answer;
    std::vector<Slot> slots;
    bool answerable() const { return !slots.empty(); }
};

inline std::vector<Question> load_qa(const std::string& path = repo_path("rag/qa.jsonl")) {
    const auto locate = [](const Json& j) {
        Evidence e{j["file"].str(), j["section"].str(), j["text"].str(), {}};
        if (const Doc* d = find_doc(e.file))
            if (const std::vector<Span> spans = d->find_all(e.text); spans.size() == 1) e.span = spans[0];
        return e;
    };
    std::vector<Question> out;
    for (const Json& r : Json::parse_lines(read_file(path))) {
        Question q{r["id"].str(), r["type"].str(), r["question"].str(), r["answer"].str(), {}};
        for (const Json& ev : r["evidence"].items()) {
            q.slots.push_back({locate(ev)});
            if (ev.contains("alt"))
                for (const Json& a : ev["alt"].items()) q.slots.back().push_back(locate(a));
        }
        out.push_back(std::move(q));
    }
    return out;
}
inline std::vector<Question> answerable(const std::vector<Question>& qs) {
    std::vector<Question> out;
    for (const Question& q : qs)
        if (q.answerable()) out.push_back(q);
    return out;
}
inline i64 count_evidence(const std::vector<Question>& qs) {
    i64 n = 0;
    for (const Question& q : qs)
        for (const Slot& s : q.slots) n += static_cast<i64>(s.size());
    return n;
}

/// Every evidence string must occur EXACTLY ONCE in its file, inside the named section. Returns a
/// list of problems (empty = all good).
inline std::vector<std::string> validate_qa(const std::vector<Question>& qs) {
    std::vector<std::string> problems;
    std::set<std::string> seen;
    for (const Question& q : qs) {
        const auto say = [&](const std::string& what) { problems.push_back(q.id + ": " + what); };
        if (!seen.insert(q.id).second) say("duplicate id");
        if (std::find(QTYPES.begin(), QTYPES.end(), q.type) == QTYPES.end()) say("unknown type " + repr(q.type));
        if ((q.type == "unanswerable") == q.answerable()) say("unanswerable questions (and only they) have no evidence");
        if (q.type == "multihop" && q.slots.size() < 2) say("a multi-hop question needs >= 2 evidence slots");
        if (q.answerable() && strip(q.answer).empty()) say("missing gold answer");
        for (const Slot& slot : q.slots)
            for (const Evidence& e : slot) {
                const Doc* doc = find_doc(e.file);
                if (!doc) {
                    say("unknown file " + e.file);
                    continue;
                }
                const std::vector<Span> spans = doc->find_all(e.text);
                if (spans.size() != 1) {
                    say(f("evidence found {}x in {}: {!r}", spans.size(), e.file, e.text));
                    continue;
                }
                const std::string& title = doc->section_at(spans[0].start).title;
                if (title != e.section) say(f("evidence is in section {!r}, not {!r}", title, e.section));
            }
    }
    return problems;
}

}  // namespace rag
