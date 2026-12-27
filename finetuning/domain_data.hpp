#pragma once
/// @file
/// The domain dataset: the (fictional) Grey Coast Lighthouse Service handbook.
///
/// Our base model (../transformer/) was pretrained on a 3.9 KB story about a lighthouse keeper. It
/// can continue English text in that style, but it knows no FACTS about any lighthouse service and
/// has never seen a chat. This file builds a small, deterministic "domain" dataset to fine-tune it
/// on:
///
///     12 lighthouses x 4 attributes (light colour, supply-boat day, keeper, fog signal)
///     = 48 facts, each asked with 3 different question phrasings.
///
/// Splits (README section 3), chosen to separate FORMAT from FACTS from JUDGMENT:
///     sft_train.jsonl
///       train         40 facts x 2 of their 3 phrasings = 80 chats
///       refusal_demo  36 demonstrations of declining: 12 out-of-scope questions ("How tall is the
///                     tower at Gull Rock?" -> "The handbook does not say.") about 3 lighthouses,
///                     and 24 questions about 6 lighthouses that are not in the handbook
///                     (-> "I do not know that lighthouse.")
///     sft_test.jsonl (never trained on)
///       paraphrase    the same 40 facts, their 3rd phrasing = 40 chats
///                     -> the fact was trained, this wording of it was not
///       unseen_fact   8 facts never trained, all 3 phrasings = 24 chats
///                     -> nobody can know these from the training data; a good model still answers
///                        in the right FORMAT, but the value is a guess
///       out_of_scope  the 4 out-of-scope questions about the last 6 lighthouses = 24 chats
///       unknown_place 6 more lighthouses that are not in the handbook x 4 = 24 chats
///     prefs.jsonl: (prompt, chosen, rejected) pairs, never on test prompts
///       160 on the train prompts: chosen = the correct answer, rejected = a wrong value, a wrong
///           kind of answer, a rambling answer or a needless refusal
///       24 out-of-scope questions (first 6 lighthouses) and 48 questions about 12 unknown
///           lighthouses: chosen = the right refusal, rejected = a confident made-up answer
///           (a hallucination)
///
/// Everything is written in the base model's alphabet (no digits, no q/x/z, only the capitals that
/// occur in the story), so the only NEW tokens are the three reserved chat characters below.
///
/// Chat template. A chat model sees one flat string. We reserve three characters that never occur
/// in normal text (ASCII literally has "start of heading", "start of text" and "end of text"
/// control codes for this) and render a conversation as
///
///     <|user|>What colour is the light at Gull Rock?<|assistant|>The light is amber.<|end|>
///
/// The model is trained to produce everything after <|assistant|> including <|end|> (so it learns
/// to STOP); generation feeds "<|user|>question<|assistant|>" and stops at <|end|>. Real models do
/// exactly this with multi-character special tokens (e.g. "<|im_start|>assistant\n" ...
/// "<|im_end|>" in SmolLM2 and Qwen).

#include <algorithm>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/json.hpp"
#include "common/random.hpp"
#include "common/text.hpp"
#include "common/vocab.hpp"

namespace finetuning {

using namespace lab;

// ---------------------------------------------------------------- the handbook

/// The three reserved characters of our chat template, and how we print them.
inline const std::string USER = "\x01", ASSISTANT = "\x02", END = "\x03";
struct Reserved {
    std::string token, name;
};
inline const std::vector<Reserved> SPECIAL_TOKENS = {{USER, "<|user|>"}, {ASSISTANT, "<|assistant|>"}, {END, "<|end|>"}};

inline const std::vector<std::string> LIGHTHOUSES = {"Gull Rock", "Seal Head", "Wolf Isle", "Storm Bay",   "Iron Gate",    "Dark Sound",
                                                     "Fog Hill",  "Swan Reef", "Mist Head", "Hare Island", "Moon Harbour", "Old Tower"};
/// Not in the handbook. The first 6 get refusal demos in the SFT data, all 12 appear in preference
/// pairs; UNKNOWN_TEST only in the test.
inline const std::vector<std::string> UNKNOWN_TRAIN = {"Bird Rock", "Sand Isle",   "Grey Head",  "Ash Bay",      "Tide Gate",   "Eagle Reef",
                                                       "Dawn Hill", "Ember Sound", "Wave Tower", "Morning Reef", "Fern Island", "Deer Harbour"};
inline const std::vector<std::string> UNKNOWN_TEST = {"Frost Bay", "Hawk Isle", "Owl Head", "Shell Rock", "Thorn Hill", "Raven Sound"};
inline const std::string REFUSAL = "I do not know that lighthouse.";

/// Questions the handbook does not answer ({} is the lighthouse). The SFT demos ask them about
/// LIGHTHOUSES[0..2], the preference pairs about LIGHTHOUSES[0..5], the test about the other 6.
inline const std::vector<std::string> OUT_OF_SCOPE = {"How tall is the tower at {}?", "How old is the light at {}?",
                                                      "How many stairs does {} have?", "Who built the light at {}?"};
inline const std::string NOT_IN_HANDBOOK = "The handbook does not say.";

struct Attribute {
    std::string name;
    std::vector<std::string> values;     ///< every possible answer
    std::vector<std::string> questions;  ///< 3 phrasings, {} is the lighthouse
    std::string answer;                  ///< {} is the value
};
inline const std::vector<Attribute> ATTRIBUTES = {
    {"colour",
     {"red", "green", "white", "blue", "amber"},
     {"What colour is the light at {}?", "Which colour does {} show?", "Tell me the colour of the {} light."},
     "The light is {}."},
    {"boat",
     {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"},
     {"When does the boat come to {}?", "Which day is the boat at {}?", "On what day does {} get the boat?"},
     "The boat comes on {}."},
    {"keeper",
     {"Anna", "Ben", "Mara", "Tom", "Ida", "Rosa", "Hugo", "Otto"},
     {"Who keeps the light at {}?", "Who is the keeper of {}?", "Tell me who keeps {}."},
     "The keeper is {}."},
    {"signal",
     {"bell", "horn", "gong", "whistle", "siren"},
     {"What fog signal does {} use?", "Which sound warns ships at {}?", "How does {} warn ships in fog?"},
     "It uses a {}."},
};
inline const Attribute& attribute(const std::string& name) {
    for (const Attribute& a : ATTRIBUTES)
        if (a.name == name) return a;
    throw std::out_of_range("no attribute " + name);
}
inline std::string question(const Attribute& a, const std::string& lighthouse, i64 phrasing) { return f(a.questions[phrasing], lighthouse); }
inline std::string answer(const Attribute& a, const std::string& value) { return f(a.answer, value); }

/// Sentences from the story, used as "rambling" rejected answers (the failure mode of a model that
/// never learned to stop).
inline const std::vector<std::string> RAMBLE = {"The wind was cold and the sea was grey.", "The gulls were loud and the boats were slow.",
                                                "She knocked on the door and the keeper opened it."};

// ---------------------------------------------------------------- the records

struct Message {
    std::string role, content;
};
/// One chat of the training or test set, with what the evaluation needs to know about it.
struct Chat {
    std::vector<Message> messages;                 ///< the question and the right answer
    std::string entity;                            ///< the lighthouse it is about
    std::optional<std::string> attribute, value;   ///< empty where the handbook has no answer
    i64 phrasing = 0;                              ///< which wording of the question
    std::string split;
    const std::string& question() const { return messages[0].content; }
    const std::string& answer() const { return messages[1].content; }
};
/// A preference pair: for this prompt, `chosen` is the better answer.
struct Preference {
    std::vector<Message> prompt;
    std::string chosen, rejected, kind;
};
struct Dataset {
    std::vector<Chat> train, test;
    std::vector<Preference> prefs;
};

/// Right SHAPE of answer for this question? A fact question needs the attribute's template with any
/// valid value; a refusal question needs exactly the refusal.
inline bool format_ok(const Chat& c, const std::string& text) {
    if (!c.value) return text == c.answer();
    const Attribute& a = attribute(*c.attribute);
    return std::any_of(a.values.begin(), a.values.end(), [&](const std::string& v) { return text == answer(a, v); });
}

// ---------------------------------------------------------------- building the data

constexpr u64 SEED = 0;
constexpr i64 UNSEEN_PER_ATTRIBUTE = 2;

template <class T> const T& pick(const std::vector<T>& items, Generator& rng) { return items[rng.integers(static_cast<i64>(items.size()))]; }

/// The value of every fact: facts[lighthouse][attribute], both in the order of the lists above.
using Facts = std::vector<std::vector<std::string>>;
inline Facts build_facts(u64 seed = SEED) {
    Generator rng(seed);
    Facts facts;
    for (std::size_t e = 0; e < LIGHTHOUSES.size(); ++e) {
        facts.emplace_back();
        for (const Attribute& a : ATTRIBUTES) facts.back().push_back(pick(a.values, rng));
    }
    return facts;
}

struct Splits {
    Facts facts;
    std::set<std::pair<i64, i64>> unseen;  ///< (lighthouse, attribute) of the facts that are never trained
    std::vector<Chat> train, test;
};
inline Splits build_splits(u64 seed = SEED) {
    Generator rng(seed + 1);
    Splits s;
    s.facts = build_facts(seed);
    const i64 n_places = static_cast<i64>(LIGHTHOUSES.size()), n_attributes = static_cast<i64>(ATTRIBUTES.size());
    // Hold out some facts of every attribute, all on different lighthouses.
    const std::vector<i64> order = rng.permutation(n_places);
    for (i64 a = 0; a < n_attributes; ++a)
        for (i64 j = 0; j < UNSEEN_PER_ATTRIBUTE; ++j) s.unseen.insert({order[a * UNSEEN_PER_ATTRIBUTE + j], a});

    const auto chat = [](const std::string& q, const std::string& a_text, const std::string& place, std::optional<std::string> attribute,
                         std::optional<std::string> value, i64 phrasing, const std::string& split) {
        return Chat{{{"user", q}, {"assistant", a_text}}, place, std::move(attribute), std::move(value), phrasing, split};
    };
    i64 n = 0;
    for (i64 e = 0; e < n_places; ++e)
        for (i64 a = 0; a < n_attributes; ++a) {
            const std::string &place = LIGHTHOUSES[e], &v = s.facts[e][a];
            const Attribute& attr = ATTRIBUTES[a];
            const bool unseen = s.unseen.contains({e, a});
            const i64 held_out = unseen ? -1 : n++ % 3;  // rotate the held-out phrasing, so that every phrasing is trained
            for (i64 k = 0; k < 3; ++k) {
                const std::string split = unseen ? "unseen_fact" : k == held_out ? "paraphrase" : "train";
                (split == "train" ? s.train : s.test).push_back(chat(question(attr, place, k), answer(attr, v), place, attr.name, v, k, split));
            }
        }
    const auto out_of_scope = [&](std::vector<Chat>& to, std::size_t first, std::size_t last, const std::string& split) {
        for (std::size_t e = first; e < last; ++e)
            for (std::size_t k = 0; k < OUT_OF_SCOPE.size(); ++k)
                to.push_back(chat(f(OUT_OF_SCOPE[k], LIGHTHOUSES[e]), NOT_IN_HANDBOOK, LIGHTHOUSES[e], {}, {}, static_cast<i64>(k), split));
    };
    const auto unknown = [&](std::vector<Chat>& to, const std::vector<std::string>& places, i64 count, const std::string& split) {
        for (i64 i = 0; i < count; ++i)
            for (i64 j = 0; j < n_attributes; ++j) {
                const i64 k = (i + j) % 3;
                to.push_back(chat(question(ATTRIBUTES[j], places[i], k), REFUSAL, places[i], ATTRIBUTES[j].name, {}, k, split));
            }
    };
    out_of_scope(s.train, 0, 3, "refusal_demo");
    unknown(s.train, UNKNOWN_TRAIN, 6, "refusal_demo");
    out_of_scope(s.test, 6, LIGHTHOUSES.size(), "out_of_scope");
    unknown(s.test, UNKNOWN_TEST, static_cast<i64>(UNKNOWN_TEST.size()), "unknown_place");
    return s;
}

/// Two preference pairs per training chat: chosen = the correct answer, rejected = a wrong value in
/// the right format (a factual error), and then in turn a wrong KIND of answer (another attribute's
/// template), a correct answer that keeps rambling with story text instead of stopping, or a
/// needless refusal. Plus refusal pairs: out-of-scope questions about LIGHTHOUSES[0..5], and one
/// question per (unknown lighthouse, attribute): chosen = the right refusal, rejected = a confident
/// made-up answer (what the SFT model actually does).
inline std::vector<Preference> build_prefs(const std::vector<Chat>& train, u64 seed = SEED) {
    Generator rng(seed + 2);
    std::vector<Preference> prefs;
    const auto ask = [](const std::string& q) { return std::vector<Message>{{"user", q}}; };
    i64 i = 0;
    for (const Chat& row : train) {
        if (row.split != "train") continue;
        const Attribute& a = attribute(*row.attribute);
        const std::vector<Message> prompt = ask(row.question());
        const std::string chosen = answer(a, *row.value);
        std::vector<std::string> wrong;
        for (const std::string& v : a.values)
            if (v != *row.value) wrong.push_back(v);
        prefs.push_back({prompt, chosen, answer(a, pick(wrong, rng)), "wrong_value"});
        if (i % 3 == 0) {
            std::vector<const Attribute*> others;
            for (const Attribute& b : ATTRIBUTES)
                if (b.name != a.name) others.push_back(&b);
            const Attribute& b = *pick(others, rng);
            prefs.push_back({prompt, chosen, answer(b, pick(b.values, rng)), "wrong_kind"});
        } else if (i % 3 == 1) {
            prefs.push_back({prompt, chosen, chosen + " " + pick(RAMBLE, rng), "rambling"});
        } else {
            prefs.push_back({prompt, chosen, REFUSAL, "needless_refusal"});
        }
        ++i;
    }
    for (std::size_t e = 0; e < 6; ++e)
        for (const std::string& q : OUT_OF_SCOPE) {
            const Attribute& b = pick(ATTRIBUTES, rng);
            prefs.push_back({ask(f(q, LIGHTHOUSES[e])), NOT_IN_HANDBOOK, answer(b, pick(b.values, rng)), "out_of_scope"});
        }
    for (std::size_t e = 0; e < UNKNOWN_TRAIN.size(); ++e)
        for (std::size_t j = 0; j < ATTRIBUTES.size(); ++j) {
            const Attribute& a = ATTRIBUTES[j];
            const std::string q = question(a, UNKNOWN_TRAIN[e], static_cast<i64>((e + j + 1) % 3));
            prefs.push_back({ask(q), REFUSAL, answer(a, pick(a.values, rng)), "hallucination"});
        }
    return prefs;
}

// ---------------------------------------------------------------- the chat template and the loss mask

/// Messages -> one flat string with our reserved characters.
inline std::string render(const std::vector<Message>& messages, bool add_generation_prompt = false) {
    std::string s;
    for (const Message& m : messages) {
        if (m.role == "user") s += USER + m.content;
        else s += ASSISTANT + m.content + END;
    }
    return add_generation_prompt ? s + ASSISTANT : s;
}

struct MaskedText {
    std::string text;
    std::vector<int> mask;  ///< one per character
};
/// The rendered string and a 0/1 per character: 1 = the model must learn to PRODUCE this character
/// (assistant content + its <|end|>), 0 = context only.
inline MaskedText render_with_mask(const std::vector<Message>& messages) {
    MaskedText out;
    const auto add = [&](const std::string& part, int m) {
        out.text += part;
        out.mask.insert(out.mask.end(), utf8_len(part), m);
    };
    for (const Message& m : messages) {
        if (m.role == "user") {
            add(USER + m.content, 0);
        } else {
            add(ASSISTANT, 0);  // the template inserts this tag; the model never has to write it
            add(m.content + END, 1);
        }
    }
    return out;
}

/// Printable version: the reserved characters as <|user|>, <|assistant|>, <|end|>.
inline std::string show(std::string s) {
    for (const Reserved& r : SPECIAL_TOKENS) s = replace_all(std::move(s), r.token, r.name);
    return s;
}

inline std::string load_story() { return read_file(repo_path("rnn/input.txt")); }
/// Story characters + the 3 reserved ones. Ids 0..V0-1 are the base model's, so the pretrained
/// embeddings keep their meaning; the new tokens come last.
inline Vocab build_vocab(const std::string& story) {
    std::vector<std::string> chars = Vocab(story).chars;
    for (const Reserved& r : SPECIAL_TOKENS) chars.push_back(r.token);
    return Vocab(std::move(chars));
}

// ---------------------------------------------------------------- the files

inline Json to_json(const std::vector<Message>& messages) {
    Json list = Json::array();
    for (const Message& m : messages) list.push_back(Json::object({{"role", m.role}, {"content", m.content}}));
    return list;
}
inline std::vector<Message> messages_from(const Json& j) {
    std::vector<Message> out;
    for (const Json& m : j.items()) out.push_back({m["role"].str(), m["content"].str()});
    return out;
}
inline Json to_json(const std::optional<std::string>& s) { return s ? Json(*s) : Json(); }
inline std::optional<std::string> text_from(const Json& j) { return j.is_null() ? std::nullopt : std::optional(j.str()); }

inline Json to_json(const Chat& c) {
    return Json::object({{"messages", to_json(c.messages)}, {"entity", c.entity}, {"attribute", to_json(c.attribute)},
                         {"value", to_json(c.value)}, {"template", c.phrasing}, {"split", c.split}});
}
inline Json to_json(const Preference& p) {
    return Json::object({{"prompt", to_json(p.prompt)}, {"chosen", p.chosen}, {"rejected", p.rejected}, {"kind", p.kind}});
}

inline std::string data_path(const std::string& name) { return repo_path("finetuning/" + name); }
template <class Row> void write_jsonl(const std::string& name, const std::vector<Row>& rows) {
    std::string text;
    for (const Row& r : rows) text += to_json(r).dump() + "\n";
    write_file(data_path(name), text);
}

/// Build the data and write the three files. Throws if it uses a character the base model never saw.
inline Dataset write_data() {
    Splits s = build_splits();
    Dataset d{std::move(s.train), std::move(s.test), {}};
    d.prefs = build_prefs(d.train);
    const Vocab story(load_story());
    const auto check = [&](const std::string& text) {
        std::vector<std::string> unknown;
        story.encode(text, &unknown);
        if (!unknown.empty()) throw std::logic_error("characters the base model never saw: " + repr(unknown));
    };
    for (const std::vector<Chat>* rows : {&d.train, &d.test})
        for (const Chat& c : *rows) check(c.question() + c.answer());
    for (const Preference& p : d.prefs) check(p.prompt[0].content + p.chosen + p.rejected);
    write_jsonl("sft_train.jsonl", d.train);
    write_jsonl("sft_test.jsonl", d.test);
    write_jsonl("prefs.jsonl", d.prefs);
    return d;
}

/// The committed files, written again if one is missing.
inline Dataset load_data() {
    for (const char* name : {"sft_train.jsonl", "sft_test.jsonl", "prefs.jsonl"})
        if (!file_exists(data_path(name))) return write_data();
    const auto chats = [](const std::string& name) {
        std::vector<Chat> rows;
        for (const Json& j : Json::parse_lines(read_file(data_path(name))))
            rows.push_back({messages_from(j["messages"]), j["entity"].str(), text_from(j["attribute"]), text_from(j["value"]), j["template"].integer(), j["split"].str()});
        return rows;
    };
    Dataset d{chats("sft_train.jsonl"), chats("sft_test.jsonl"), {}};
    for (const Json& j : Json::parse_lines(read_file(data_path("prefs.jsonl"))))
        d.prefs.push_back({messages_from(j["prompt"]), j["chosen"].str(), j["rejected"].str(), j["kind"].str()});
    return d;
}

}  // namespace finetuning
