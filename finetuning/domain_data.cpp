/// Write the lighthouse dataset (domain_data.hpp): sft_train.jsonl, sft_test.jsonl and prefs.jsonl.
/// Then print the handbook, one training chat with its loss mask, and two preference pairs.
///
///     ./run finetuning/domain_data
#include "finetuning/domain_data.hpp"

#include "common/dict.hpp"

using namespace finetuning;

namespace {

/// How many rows of each kind: {'train': 80, 'refusal_demo': 36}
template <class Row> Dict<std::string, i64> count_by(const std::vector<Row>& rows, std::string Row::* key) {
    std::vector<std::string> names;
    for (const Row& r : rows) names.push_back(r.*key);
    return tally(names);
}

void print_handbook(const Splits& s) {
    std::string header = f("  {:14s}", "lighthouse");
    for (const Attribute& a : ATTRIBUTES) header += f("{:>12s}", a.name);
    print("{}", header);
    for (std::size_t e = 0; e < LIGHTHOUSES.size(); ++e) {
        std::string line = f("  {:14s}", LIGHTHOUSES[e]);
        for (std::size_t a = 0; a < ATTRIBUTES.size(); ++a)
            line += f("{:>12s}", s.facts[e][a] + (s.unseen.contains({static_cast<i64>(e), static_cast<i64>(a)}) ? "*" : ""));
        print("{}", line);
    }
}

/// The chat as the model sees it, and under each trained character a ^.
void print_masked(const Chat& c) {
    const MaskedText m = render_with_mask(c.messages);
    std::string marks;
    const std::vector<std::string> chars = utf8_chars(m.text);
    for (std::size_t i = 0; i < chars.size(); ++i) marks += repeat(m.mask[i] ? "^" : " ", static_cast<i64>(utf8_len(show(chars[i]))));
    print("  {}\n  {}", show(m.text), marks);
}

}  // namespace

int main() {
    const Dataset d = write_data();
    const Splits s = build_splits();
    print("{} facts about {} lighthouses", LIGHTHOUSES.size() * ATTRIBUTES.size(), LIGHTHOUSES.size());
    print("  sft_train.jsonl: {} chats {}", d.train.size(), count_by(d.train, &Chat::split));
    print("  sft_test.jsonl:  {} chats {}", d.test.size(), count_by(d.test, &Chat::split));
    print("  prefs.jsonl:     {} pairs {}\n", d.prefs.size(), count_by(d.prefs, &Preference::kind));
    print("the handbook (* = held out, never trained):");
    print_handbook(s);

    print("\none training chat as the model sees it (^ = trained on):");
    print_masked(d.train[0]);
    std::vector<std::size_t> lengths;
    for (const std::vector<Chat>* rows : {&d.train, &d.test})
        for (const Chat& c : *rows) lengths.push_back(utf8_len(render(c.messages)));
    const auto [shortest, longest] = std::minmax_element(lengths.begin(), lengths.end());
    print("\nlengths: {}-{} characters per chat", *shortest, *longest);
    for (const Preference& p : {d.prefs[1], d.prefs.back()})
        print("a preference pair: prompt {}\n   chosen   {}\n   rejected {} ({})", repr(p.prompt[0].content), repr(p.chosen), repr(p.rejected), p.kind);
}
