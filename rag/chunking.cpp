/// Cut the corpus with every strategy of chunking.hpp: statistics per strategy, and one passage of
/// lstm/README.md as each strategy cuts it.
///
///     ./run rag/chunking
#include "rag/chunking.hpp"

#include "common/args.hpp"

using namespace rag;

namespace {

/// The same passage through every chunker: position, first words and last words of each chunk.
void show_passage(const Doc& d, const Section& sec, i64 length) {
    const i64 lo = sec.span.start, hi = lo + length;
    print("How each strategy cuts {} around '{}' (chars {}-{}):\n", d.name, sec.title, lo, hi);
    for (const Chunker& chunker : CHUNKERS) {
        print("  {}:", chunker.name);
        for (const Chunk& c : get_chunks(chunker.name)) {
            if (c.doc != d.name || c.span.end <= lo || c.span.start >= hi) continue;
            const std::string body = join(split(c.body), " ");
            const std::size_t n = utf8_len(body);
            print("    [{:5d}-{:5d}] {!r} ... {!r}", c.span.start, c.span.end, utf8_prefix(join(split(c.text), " "), 70), utf8_sub(body, n > 30 ? n - 30 : 0));
        }
        print();
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args(argc, argv, "Compare five ways of cutting the corpus into chunks.").done();
    const std::vector<Question> qs = load_qa();
    i64 chars = 0;
    for (const Doc& d : load_corpus()) chars += d.size();
    print("Corpus: {} READMEs, {:,} chars\n", load_corpus().size(), chars);
    print("  {:13s} {:>6s} {:>10s} {:>5s} {:>10s} {:>13s} {:>12s} {:>15s} {:>13s}", "strategy", "chunks", "mean chars", "max", "mean words", "cross-section",
          "mid-sentence", "evidence split", "indexed chars");
    for (const Chunker& c : CHUNKERS) {
        const ChunkStats st = chunk_stats(get_chunks(c.name), qs);
        print("  {:13s} {:6d} {:10.0f} {:5d} {:10.0f} {:13d} {:12d} {:6d} of {:3d} {:13,d}", c.name, st.n, st.mean_chars, st.max_chars, st.mean_words, st.cross, st.mid,
              st.split, st.evidence, st.index_chars);
    }
    print("\n  cross-section = chunks whose text spans two sections (mixes topics)");
    print("  mid-sentence = chunks whose last character is not the end of a sentence");
    print("  evidence split = gold evidence strings that no single chunk contains in full");
    print("  indexed chars > corpus chars because of overlap and contextual headers\n");

    const Doc& d = *find_doc("lstm/README.md");
    for (const Section& s : d.sections)
        if (s.title.starts_with("The forget-gate bias")) show_passage(d, s, 1400);
}
