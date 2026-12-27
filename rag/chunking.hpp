#pragma once
/// @file
/// Chunking: how to cut documents into the pieces a retriever can find.
///
/// A retriever never returns "a document", it returns a CHUNK. The chunk is the unit of scoring
/// (BM25 and embeddings see only its words) and the unit the generator reads. Too small, and a
/// chunk lacks the context to be found or understood. Too big, and its vector or term counts are
/// diluted by unrelated text, and you waste the LLM's context. Cut in the wrong place, and the
/// answer is split across two chunks that each look half-relevant.
///
/// Four strategies, all returning chunks with exact character spans into the source:
///
///     fixed-chars   every `size` characters with `overlap` (cuts mid-word, mid-table)
///     fixed-words   every `n` words with overlap (cuts mid-sentence)
///     sentence      pack whole sentences up to `max_chars`, overlap by one sentence
///     markdown      follow the heading tree: never cross a section, pack whole paragraphs and
///                   code blocks, split only oversized blocks by sentence
///     markdown+ctx  the same chunks, each PREFIXED with its file and heading path ("contextual
///                   headers"): "lstm/README.md | LSTM and GRU ... > 8. Practical tips"
///
/// The prefix is the cheapest trick in RAG: a chunk that says "set it to 1" is unfindable;
/// "LSTM ... > The forget-gate bias = 1 trick: set it to 1" is not. Anthropic's "Contextual
/// Retrieval" (2024) does the same with a context sentence written by an LLM.
///
/// chunking.cpp prints statistics per strategy, and one passage cut by every strategy.

#include <algorithm>
#include <functional>
#include <map>

#include "rag/corpus.hpp"

namespace rag {

struct Chunk {
    i64 id;
    std::string doc;      ///< "lstm/README.md"
    Span span;            ///< where the body is in the document
    std::string body;     ///< the text itself
    std::string heading;  ///< "LSTM and GRU ... > 8. Practical tips": the heading path where it starts
    std::string text;     ///< what gets indexed: the body, or header + body for contextual chunks

    std::string section() const {  ///< the last title of the heading path
        const auto at = heading.rfind(" > ");
        return at == std::string::npos ? heading : heading.substr(at + 3);
    }
};
using Chunks = std::vector<Chunk>;

// ---------------------------------------------------------------- text -> blocks -> sentences

struct Block {
    Span span;
    bool is_code;
};
/// Paragraphs (separated by blank lines) and whole ``` code blocks inside a span.
inline std::vector<Block> blocks(const Text& text, Span range) {
    std::vector<Block> out;
    std::optional<i64> start;  // of the block we are in
    bool in_code = false;
    const auto close = [&](i64 end) {
        if (start)
            if (const Span s = trim(text, {*start, end}); s.size() > 0) out.push_back({s, in_code});
        start.reset();
    };
    for (const Span line : lines_of(text, range)) {
        const bool fence = is_fence(text, line);
        if (in_code) {
            if (fence) close(line.end), in_code = false;
        } else if (fence) {
            close(line.start);
            start = line.start, in_code = true;
        } else if (trim(text, line).size() == 0) {
            close(line.start);
        } else if (!start) {
            start = line.start;
        }
    }
    close(range.end);
    return out;
}

inline bool is_one_of(char32_t c, std::u32string_view set) { return set.find(c) != std::u32string_view::npos; }
inline bool is_digit(char32_t c) { return c >= U'0' && c <= U'9'; }

/// "- item", "* item", "> quote", "| cell |" or "12. item": such a line starts a new unit.
inline bool starts_item(const Text& text, Span line) {
    if (is_one_of(text[line.start], U"-*>|")) return true;
    i64 i = line.start;
    while (i < line.end && is_digit(text[i])) ++i;
    return i > line.start && i + 1 < line.end && text[i] == U'.' && is_space(text[i + 1]);
}
/// If a sentence ends just before `i`, where does the next one start? A sentence ends with . ! or ?,
/// perhaps followed by closing quotes and brackets; then comes white space, and then a capital
/// letter, a digit or an opening mark.
inline std::optional<i64> next_sentence(const Text& text, i64 i, i64 end) {
    if (i == 0 || !is_one_of(text[i - 1], U".!?")) return {};
    while (i < end && is_one_of(text[i], U"\"')]*")) ++i;
    const i64 gap = i;
    while (i < end && is_space(text[i])) ++i;
    if (i == gap || i == end) return {};
    const char32_t c = text[i];
    if ((c >= U'A' && c <= U'Z') || is_digit(c) || is_one_of(c, U"`*([\"'")) return i;
    return {};
}
/// The dot of "et al.", "e.g." or of the number in front of a list item does not end a sentence.
inline bool is_abbreviation(const Text& text, Span s) {
    const std::string t = cut(text, s);
    for (const char* end : {"al.", "e.g.", "i.e.", "vs.", "etc.", "Fig.", "cf."})
        if (t.ends_with(end)) return true;
    const std::string number = t.starts_with("-") || t.starts_with("*") ? lstrip(t.substr(1)) : t;
    return number.size() > 1 && number.find_first_not_of("0123456789") == number.size() - 1 && number.back() == '.';
}

/// The sentences of a block. Code is split into its lines; list items, table rows and quotes start
/// a new unit; a wrapped line continues the previous one.
inline std::vector<Span> sentence_spans(const Text& text, const Block& block) {
    std::vector<Span> units;
    for (const Span line : lines_of(text, block.span)) {
        const Span s = trim(text, line);
        if (s.size() == 0) continue;
        if (block.is_code || units.empty() || starts_item(text, s)) units.push_back(s);
        else units.back().end = s.end;
    }
    std::vector<Span> out;
    for (const Span u : units) {
        i64 start = u.start;
        if (!block.is_code && text[u.start] != U'#')  // code lines and headings stay whole
            for (i64 i = u.start; i < u.end; ++i) {
                const std::optional<i64> next = next_sentence(text, i, u.end);
                if (!next) continue;
                if (!is_abbreviation(text, {start, i})) {
                    out.push_back(trim(text, {start, *next}));
                    start = *next;
                }
                i = *next - 1;
            }
        out.push_back(trim(text, {start, u.end}));
    }
    return out;
}

/// Put consecutive units together, as many as fit into max_chars, and start each span
/// `overlap_units` units before the end of the previous one. A unit that is too long on its own is
/// cut into fixed pieces (the last resort).
inline std::vector<Span> pack(const std::vector<Span>& units, i64 max_chars, std::size_t overlap_units = 0) {
    std::vector<Span> flat, out;
    for (Span u : units) {
        for (; u.size() > max_chars; u.start += max_chars) flat.push_back({u.start, u.start + max_chars});
        flat.push_back(u);
    }
    for (std::size_t i = 0; i < flat.size();) {
        std::size_t j = i + 1;
        while (j < flat.size() && flat[j].end - flat[i].start <= max_chars) ++j;
        out.push_back({flat[i].start, flat[j - 1].end});
        i = j < flat.size() ? std::max(j - overlap_units, i + 1) : j;
    }
    return out;
}

// ---------------------------------------------------------------- the chunkers

/// Append one chunk per span. The contextual header is one line: "file | title > section > ...".
inline void add_chunks(const Doc& doc, const std::vector<Span>& spans, bool contextual, Chunks& out) {
    for (const Span raw : spans) {
        const Span s = trim(doc.text, raw);
        if (s.size() == 0) continue;
        const std::string heading = join(doc.section_at(s.start).path, " > "), body = cut(doc.text, s);
        out.push_back({static_cast<i64>(out.size()), doc.name, s, body, heading, contextual ? doc.name + " | " + heading + "\n" + body : body});
    }
}

inline Chunks chunk_fixed_chars(i64 size = 1000, i64 overlap = 200) {
    Chunks out;
    for (const Doc& d : load_corpus()) {
        std::vector<Span> spans;
        for (i64 s = 0; s < std::max<i64>(1, d.size() - overlap); s += size - overlap) spans.push_back({s, std::min(s + size, d.size())});
        add_chunks(d, spans, false, out);
    }
    return out;
}

inline Chunks chunk_fixed_words(i64 n = 160, i64 overlap = 40) {
    Chunks out;
    for (const Doc& d : load_corpus()) {
        std::vector<Span> words, spans;
        for (i64 i = 0; i < d.size(); ++i) {
            if (is_space(d.text[i])) continue;
            if (i == 0 || is_space(d.text[i - 1])) words.push_back({i, i});
            words.back().end = i + 1;
        }
        const i64 total = static_cast<i64>(words.size());
        for (i64 i = 0; i < std::max<i64>(1, total - overlap); i += n - overlap) spans.push_back({words[i].start, words[std::min(i + n, total) - 1].end});
        add_chunks(d, spans, false, out);
    }
    return out;
}

inline Chunks chunk_sentences(i64 max_chars = 1000, std::size_t overlap = 1) {
    Chunks out;
    for (const Doc& d : load_corpus()) {
        std::vector<Span> units;
        for (const Block& b : blocks(d.text, {0, d.size()}))
            for (const Span s : sentence_spans(d.text, b)) units.push_back(s);
        add_chunks(d, pack(units, max_chars, overlap), false, out);
    }
    return out;
}

/// Each section's own text: from its heading to the next heading of ANY level.
inline std::vector<Span> own_regions(const Doc& d) {
    std::vector<Span> out;
    for (const Section& s : d.sections) {
        if (!out.empty()) out.back().end = s.span.start;
        out.push_back({s.span.start, d.size()});
    }
    return out;
}

inline Chunks chunk_markdown(bool contextual = true, i64 max_chars = 1000) {
    Chunks out;
    for (const Doc& d : load_corpus()) {
        if (!d.sections.empty() && d.sections[0].span.start > 0)  // text before the first heading
            add_chunks(d, pack({{0, d.sections[0].span.start}}, max_chars), contextual, out);
        for (const Span region : own_regions(d)) {
            const std::vector<Block> parts = blocks(d.text, region);
            if (parts.size() <= 1) continue;  // just a heading line: its title lives on in the paths of the subsections
            std::vector<Span> units;
            for (const Block& b : parts) {
                if (b.span.size() <= max_chars) units.push_back(b.span);
                else  // an oversized paragraph or code block: fall back to sentences or lines
                    for (const Span s : sentence_spans(d.text, b)) units.push_back(s);
            }
            add_chunks(d, pack(units, max_chars), contextual, out);
        }
    }
    return out;
}

struct Chunker {
    std::string name;
    std::function<Chunks()> run;
};
inline const std::vector<Chunker> CHUNKERS = {{"fixed-chars", [] { return chunk_fixed_chars(); }},
                                              {"fixed-words", [] { return chunk_fixed_words(); }},
                                              {"sentence", [] { return chunk_sentences(); }},
                                              {"markdown", [] { return chunk_markdown(false); }},
                                              {"markdown+ctx", [] { return chunk_markdown(true); }}};
inline const std::string DEFAULT_CHUNKER = "markdown+ctx";

/// The corpus cut by one strategy (computed once).
inline const Chunks& get_chunks(const std::string& name = DEFAULT_CHUNKER) {
    static std::map<std::string, Chunks> done;
    if (!done.count(name))
        for (const Chunker& c : CHUNKERS)
            if (c.name == name) done[name] = c.run();
    return done.at(name);
}
inline std::vector<std::string> texts_of(const Chunks& chunks) {
    std::vector<std::string> out;
    for (const Chunk& c : chunks) out.push_back(c.text);
    return out;
}

// ---------------------------------------------------------------- statistics

/// Sizes, plus the failure counts that matter for retrieval.
struct ChunkStats {
    i64 n = 0;
    double mean_chars = 0, mean_words = 0;
    i64 max_chars = 0;
    i64 cross = 0;            ///< chunks whose body spans two sections (mixes topics)
    i64 mid = 0;              ///< chunks that end in the middle of a sentence (or of a line of code)
    i64 split = 0;            ///< gold evidence strings that no single chunk contains completely ...
    i64 evidence = 0;         ///< ... out of this many
    i64 index_chars = 0;      ///< characters that get indexed, with overlaps and headers
};
inline ChunkStats chunk_stats(const Chunks& chunks, const std::vector<Question>& qs) {
    std::map<std::string, std::set<i64>> ends;  // of every sentence, per document
    for (const Doc& d : load_corpus())
        for (const Block& b : blocks(d.text, {0, d.size()}))
            for (const Span s : sentence_spans(d.text, b)) ends[d.name].insert(s.end);
    ChunkStats st;
    st.n = static_cast<i64>(chunks.size());
    for (const Chunk& c : chunks) {
        const Doc& d = *find_doc(c.doc);
        st.mean_chars += static_cast<double>(c.span.size()) / static_cast<double>(st.n);
        st.mean_words += static_cast<double>(split(c.text).size()) / static_cast<double>(st.n);
        st.max_chars = std::max(st.max_chars, c.span.size());
        st.cross += d.section_at(c.span.start).span.start != d.section_at(c.span.end - 1).span.start;
        st.mid += !ends[c.doc].contains(c.span.end);
        st.index_chars += static_cast<i64>(utf8_len(c.text));
    }
    for (const Question& q : qs)
        for (const Slot& slot : q.slots)
            for (const Evidence& e : slot) {
                ++st.evidence;
                st.split += !std::any_of(chunks.begin(), chunks.end(), [&](const Chunk& c) {
                    return e.span && c.doc == e.file && c.span.start <= e.span->start && e.span->end <= c.span.end;
                });
            }
    return st;
}

}  // namespace rag
