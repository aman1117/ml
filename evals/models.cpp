/// Train or load every model of models.hpp and print what it says after a prompt.
///
///     ./run evals/models
#include "evals/models.hpp"

using namespace evals;

int main() {
    const std::string text = load_story();
    const i64 off = split_offset(text), n = static_cast<i64>(text.size());
    print("story: {} chars. Train split = paragraphs 0-{} ({} chars); held out = paragraphs {}-{} ({} chars)\n", n,
          HELDOUT_PARAGRAPH - 1, off, HELDOUT_PARAGRAPH, paragraph_spans(text).size() - 1, n - off);
    const std::string prompt = "The girl saw the storm from her window in the ";
    for (const std::string spec : {"bigram", "rnn", "gpt", "gpt-full"}) {
        const std::unique_ptr<Model> m = get_model(spec);
        GenerateOptions o;
        o.max_chars = 40, o.stop = "\n";
        const std::vector<double> lp = m->logprobs(text.substr(off - 40, 40), text.substr(off, 200));
        print("  {:9} fingerprint {}  greedy: ...in the {!r}", spec, m->fingerprint, m->generate(prompt, o)[0]);
        print("  {:9} held-out text, first 200 chars: {:.3f} bits/char", "", bits_per_char(-sum(lp), 200));
    }
}
