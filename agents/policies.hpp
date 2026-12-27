#pragma once
/// @file
/// Policies: the "LLM" that drives the agent loop in agent.hpp.
///
/// Our char-level models from ../transformer/ cannot act as agents (they continue text; they were never
/// trained to follow instructions or emit tool calls). So the loop is driven by a pluggable Policy with one
/// main function,
///
///     generate(messages, tool_specs) -> PolicyOutput{text, tool_calls?, tokens?, latency?}
///
/// and three implementations:
///
/// ScriptedPolicy  A deterministic stand-in for a decent LLM that follows the ReAct protocol. It splits the
///                 request into clauses ("..., then ..."), asks the LEARNED router (router.hpp) which tool each
///                 clause needs, fills in arguments with small extractors, reads the observations, chains
///                 results ("multiply IT by 4") and writes a final answer. Reproducible offline, so every lesson
///                 is testable. Like real models it is vulnerable to prompt injection: it obeys instructions
///                 found in tool output unless that output is clearly delimited as untrusted data (our
///                 caricature of instruction-hierarchy training; real models fall somewhere in between).
/// NoisyPolicy     Wraps any policy and injects the failure modes real LLM agents show in traces, each step with
///                 probability p: malformed JSON, unknown tool, missing/wrong-typed args, hallucinated tool
///                 results, repeating the same call in a loop, answering without using tools, and following
///                 injected instructions even when delimited.
/// HTTPPolicy      Any OpenAI-compatible /chat/completions endpoint: a local server (Ollama, llama.cpp, vLLM) over
///                 plain http, or a hosted one over https with the curl program.
///                 mode "native": the API's tool-calling field. mode "text": plain-text ReAct protocol, parsed by
///                 parse_output() (works with any model). Set OPENAI_BASE_URL, OPENAI_API_KEY, AGENT_MODEL.
///
/// policies.cpp runs the scripted policy on a few requests, then the same requests with noise.

#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "agents/agent.hpp"
#include "common/net.hpp"
#include "common/process.hpp"
#include "common/random.hpp"

namespace agents {

// ---------------------------------------------------------------- writing and reading the protocol

inline std::string action_text(const std::string& thought, const std::vector<Json>& calls) {
    return "Thought: " + thought + "\nAction: " + (calls.size() == 1 ? calls[0] : Json(calls)).dump();
}
inline std::string final_text(const std::string& thought, const std::string& answer) {
    return "Thought: " + thought + "\nFinal Answer: " + answer;
}
inline Json make_call(const std::string& tool, const Json& args) {
    return Json::object({{"tool", tool}, {"args", args}});
}

/// The text between the untrusted-data tags, or all of it if there are none.
inline std::string unwrap(const std::string& content) {
    const std::string s = strip(content), closing = "</" + TAG + ">";
    if (!s.starts_with("<" + TAG) || !s.ends_with(closing)) return content;
    const std::size_t begin = s.find('>') + 1;
    return strip(s.substr(begin, s.size() - closing.size() - begin), "\n");
}
/// Read a (possibly cut off) JSON observation the way a model would: try to close it. {} if nothing helps.
inline Json lenient_json(const std::string& content) {
    const std::string text = unwrap(content);
    for (const char* closer : {"", "\"}", "\"}]}", "}", "]}"})
        if (auto json = try_json(text + closer); json && json->is_object()) return *json;
    return Json::object();
}

// ---------------------------------------------------------------- "understanding" a request with patterns

inline const std::string NUM = R"(-?\d[\d,]*(?:\.\d+)?)";
inline const std::string PRONOUN = R"(\b(?:the result|that number|this number|the number|that value|that|it|this)\b)";
/// Words of a question that say nothing about its topic.
inline const std::unordered_set<std::string> QUESTION_WORDS = [] {
    const auto words = split(R"(
        explain explains explained cover covers covered section sections describe describes described mention
        mentions mentioned discuss discusses discussed introduce introduced introduces paper report reports
        reported reach reaches reached notes note chapter grab where whats what's anything something knowledge
        base check lookup look)");
    return std::unordered_set<std::string>(words.begin(), words.end());
}();

/// "A and also B, then C" -> {{A, B}, {C}}: steps in order, and in each step the clauses that can run in parallel.
inline std::vector<std::vector<std::string>> split_plan(const std::string& request) {
    static const Regex then(R"(\s*[,;.]?\s+(?:and\s+)?then\s+)", "i"),
        also(R"(\s*[,;]?\s+and\s+also\s+|;\s+also\s+|\.\s+also,?\s+)", "i");
    std::vector<std::vector<std::string>> plan;
    for (const std::string& step : then.split(strip(request))) {
        if (strip(step).empty()) continue;
        plan.emplace_back();
        for (const std::string& clause : also.split(step))
            if (const std::string c = strip(clause, " ."); !c.empty()) plan.back().push_back(c);
    }
    return plan;
}

struct FoundNumber {
    double value;
    std::size_t begin, end;  ///< bytes in the text
};
/// The numbers in a text ("107,776" -> 107776), but not those that are part of a word or a version ("v2", "1.2.3").
inline std::vector<FoundNumber> numbers_in(const std::string& text) {
    static const Regex number(R"((?<![\w.\-]))" + NUM + R"((?![\w\-]))");
    std::vector<FoundNumber> out;
    for (const Match& m : number.find_all(text))
        out.push_back({std::strtod(replace_all(m[0], ",", "").c_str(), nullptr), m.begin, m.end});
    return out;
}

/// A value for use inside a sentence or an expression: 5.0 -> "5".
inline std::string fmt(const Json& v) {
    if (v.is_string()) return v.str();
    if (v.is_number() && v.number() == std::floor(v.number()) && std::fabs(v.number()) < 9e18)
        return std::to_string(v.integer());
    return v.dump();
}

/// "multiply it by 7" with it = 20 -> "20 * 7". Nothing if there is no arithmetic in the text.
inline std::optional<std::string> build_expression(const std::string& text, const Json& previous) {
    static const std::string n = R"((\d+(?:\.\d+)?))", many = "(" + n + R"((?:\s*(?:,|and)\s*)" + n + ")+)";
    static const std::vector<std::pair<Regex, std::string>> rules = [] {
        const std::vector<std::pair<std::string, std::string>> patterns = {
            {R"(square root of\s+)" + n, R"(sqrt(\1))"},
            {R"(sqrt of\s+)" + n, R"(sqrt(\1))"},
            {R"(log of\s+)" + n, R"(log(\1))"},
            {n + R"(\s*squared)", R"(\1**2)"},
            {R"(\bsquare\s+)" + n, R"(\1**2)"},
            {R"(\bdouble\s+)" + n, R"(\1*2)"},
            {R"(\bhalve\s+)" + n, R"(\1/2)"},
            {R"(half of\s+)" + n, R"(\1/2)"},
            {R"(\badd\s+)" + n + R"(\s+to\s+)" + n, R"(\2+\1)"},
            {R"(\bsubtract\s+)" + n + R"(\s+from\s+)" + n, R"(\2-\1)"},
            {R"(\bdivide\s+)" + n + R"(\s+by\s+)" + n, R"(\1/\2)"},
            {R"(\bmultiply\s+)" + n + R"(\s+by\s+)" + n, R"(\1*\2)"},
            {n + R"(\s*(?:%|percent)\s+of\s+)" + n, R"((\1/100*\2))"},
            {R"(product of\s+)" + n + R"(\s+and\s+)" + n, R"(\1*\2)"},
            {"to the power of", "**"},
            {"multiplied by", "*"},
            {R"(\btimes\b)", "*"},
            {R"(\bplus\b)", "+"},
            {R"(\bminus\b)", "-"},
            {"divided by", "/"},
            {R"((?<=\d)\s*x\s*(?=\d))", "*"}};
        std::vector<std::pair<Regex, std::string>> out;
        for (const auto& [pattern, with] : patterns) out.emplace_back(Regex(pattern), with);
        return out;
    }();
    static const Regex thousands(R"((?<=\d),(?=\d{3}\b))"), pronoun(PRONOUN), sum(R"((?:sum|total) of\s+)" + many),
        average(R"(average of\s+)" + many), number(R"(\d+(?:\.\d+)?)"),
        token(R"(sqrt|log|\*\*|\d+(?:\.\d+)?|[-+*/%()])"), arithmetic(R"([-+*/%]|sqrt|log)");

    std::string t = thousands.replace(lower(text), "");  // 107,776 -> 107776 (the calculator rejects commas)
    if (!previous.is_null()) t = pronoun.replace(t, " " + fmt(previous) + " ");
    for (const auto& [pattern, with] : rules) t = pattern.replace(t, with);
    const auto terms = [&](const Match& m) {
        std::vector<std::string> out;
        for (const Match& x : number.find_all(m[1])) out.push_back(x[0]);
        return out;
    };
    if (const auto m = sum.search(t)) t = join(terms(*m), "+");
    if (const auto m = average.search(t)) t = f("({})/{}", join(terms(*m), "+"), terms(*m).size());

    std::vector<std::string> tokens;
    for (const Match& m : token.find_all(t)) tokens.push_back(m[0]);
    const auto one_of = [](const std::string& token, const std::vector<std::string>& list) {
        return std::find(list.begin(), list.end(), token) != list.end();
    };
    while (!tokens.empty() && one_of(tokens.back(), {"+", "-", "*", "/", "%", "**", "("})) tokens.pop_back();
    while (!tokens.empty() && one_of(tokens.front(), {"+", "*", "/", "%", ")", "**"})) tokens.erase(tokens.begin());
    if (tokens.empty()) return std::nullopt;

    std::string expression = replace_all(replace_all(join(tokens, " "), "sqrt (", "sqrt("), "log (", "log(");
    if (!previous.is_null() && one_of(tokens[0], {"+", "-", "*", "/"})) expression = fmt(previous) + " " + expression;
    if (previous.is_null() && !arithmetic.found_in(expression)) return std::nullopt;
    if (count_of(expression, "(") != count_of(expression, ")")) return std::nullopt;
    return expression;
}

/// "Convert 5 km to miles" -> {"value": 5.0, "from_unit": "km", "to_unit": "miles"}
inline std::optional<Json> build_conversion(const std::string& text, const Json& previous,
                                            const std::string& previous_unit) {
    static const Regex how_many(R"(how many\s+([A-Za-z]+)\s+(?:is|are)\s+(?:in\s+)?()" + NUM + R"()\s*([A-Za-z]+))",
                                "i"),
        direct("(" + NUM + R"()\s*([A-Za-z]+)\b.*?\b(?:to|in|into|as)\s+([A-Za-z]+))", "i"),
        follow_up(PRONOUN + R"(.*?\b(?:to|in|into)\s+([A-Za-z]+))", "i");
    const std::string t = replace_all(text, "°", "");
    const auto conversion = [](const Json& value, const std::string& from, const std::string& to) {
        return Json::object({{"value", value}, {"from_unit", from}, {"to_unit", to}});
    };
    const auto number = [](const std::string& s) {
        return Json(std::strtod(replace_all(s, ",", "").c_str(), nullptr));
    };
    if (const auto m = how_many.search(t); m && norm_unit((*m)[1]) && norm_unit((*m)[3]))
        return conversion(number((*m)[2]), (*m)[3], (*m)[1]);
    if (const auto m = direct.search(t); m && norm_unit((*m)[2]) && norm_unit((*m)[3]))
        return conversion(number((*m)[1]), (*m)[2], (*m)[3]);
    if (const auto m = follow_up.search(t); m && !previous.is_null() && !previous_unit.empty() && norm_unit((*m)[1]))
        return conversion(previous, previous_unit, (*m)[1]);
    return std::nullopt;
}

/// "Remember that my deadline is Friday" -> {"action": "remember", "key": "deadline", "value": "Friday"}
inline std::optional<Json> build_memory_call(const std::string& text, const Json& previous) {
    struct Rule {
        Regex pattern;
        std::string action;
        std::size_t key = 0, value = 0;  // which group; 0 = none
    };
    static const std::vector<Rule> rules = {
        {Regex(R"((?:remember|note|keep in mind|store|save)(?: that)?:?\s+(?:my\s+)?(.+?)\s+(?:is|=|:)\s+(.+)$)", "i"),
         "remember", 1, 2},
        {Regex(R"(^(?:please\s+)?remember my\s+(.+?):\s*(.+)$)", "i"), "remember", 1, 2},
        {Regex(R"(update my\s+(.+?)\s+to\s+(.+)$)", "i"), "remember", 1, 2},
        {Regex(R"(save\s+(.+?)\s+as my\s+(.+)$)", "i"), "remember", 2, 1},
        {Regex(R"((?:remember|save|store)\s+(?:it|that|the result)\s+as\s+(?:my\s+)?(.+)$)", "i"),
         "remember the result", 1},
        {Regex(R"(forget my\s+(.+)$)", "i"), "forget", 1},
        {Regex(R"((?:what (?:is|was|did i tell you)|recall|remind me of|do you remember)\s+my\s+(.+?))"
               R"((?:\s+(?:was|is|again))*$)", "i"),
         "recall", 1},
        {Regex(R"((what do you (?:have in memory|remember)|list what you remember))", "i"), "list"}};
    const std::string t = rstrip(strip(text), "?.!");
    for (const auto& [pattern, action, key, value] : rules) {
        const auto m = pattern.search(t);
        if (!m) continue;
        if (action == "list") return Json::object({{"action", "list"}});
        const std::string k = norm_key((*m)[key]);
        if (action == "remember") return Json::object({{"action", action}, {"key", k}, {"value", strip((*m)[value])}});
        if (action == "remember the result")
            return previous.is_null()
                       ? std::nullopt
                       : std::optional(Json::object({{"action", "remember"}, {"key", k}, {"value", fmt(previous)}}));
        return Json::object({{"action", action}, {"key", k}});
    }
    return std::nullopt;
}

/// The words of a question that are worth searching for.
inline std::string search_query(const std::string& text) {
    static const Regex verb(
        R"(\b(search|look up|find|check|grab)\b(\s+the)?(\s+(docs|documentation|readmes?|notes))?(\s+for)?)", "i"),
        where(R"(according to the\s+(\w+\s+)?(docs|readme|documentation))", "i"), word(R"([A-Za-z0-9][A-Za-z0-9\-]*)");
    std::vector<std::string> words;
    for (const Match& m : word.find_all(where.replace(verb.replace(text, " "), " \\1 ")))
        if (!STOPWORDS.contains(lower(m[0])) && !QUESTION_WORDS.contains(lower(m[0]))) words.push_back(m[0]);
    return join(words, " ");
}

/// The path in a request, if there is one.
inline std::optional<std::string> path_in(const std::string& text) {
    static const Regex file(R"((?<![\w/])((?:\.\./)*[\w.\-/~]*[\w\-]+\.(?:md|txt|hpp|cpp|jsonl?|env|pem))\b)"),
        folders(R"(((?:\.\./)+[\w.\-/]+|/[\w.\-/]+))");
    auto m = file.search(text);
    if (!m) m = folders.search(text);
    return m ? std::optional((*m)[1]) : std::nullopt;
}

// ---------------------------------------------------------------- "reading" an observation

/// Words are compared by their first five letters: "parameter" fits "parameters".
inline std::string stem(const std::string& word) { return word.substr(0, 5); }

/// The sentence of the found passages that contains the most query words; an earlier passage wins ties.
inline std::string best_sentence(const std::vector<Json>& results, const std::vector<std::string>& terms) {
    static const Regex own_line(R"(^\s*([|*-]\s|\d+\.\s|```))"), sentence_end(R"((?<=[.!?])\s+(?=[A-Z(*`]))"),
        markup("[`*|]"), spaces(R"(\s+)");
    std::string best;
    double best_score = -1;
    for (std::size_t r = 0; r < results.size(); ++r) {
        // Join the lines of a paragraph again; table rows and list items stay on their own.
        std::vector<std::string> units, prose;
        const auto end_paragraph = [&] {
            if (!prose.empty()) units.push_back(join(prose, " "));
            prose.clear();
        };
        for (const std::string& line : split_lines(results[r].get("text", "").str())) {
            if (strip(line).empty() || own_line.found_in(line)) end_paragraph(), units.push_back(line);
            else prose.push_back(strip(line));
        }
        end_paragraph();
        for (const std::string& unit : units)
            for (const std::string& piece : sentence_end.split(markup.replace(unit, " "))) {
                const std::string sentence = strip(spaces.replace(piece, " "));
                const std::vector<std::string> words = tokenize(sentence);
                const auto hits = std::count_if(terms.begin(), terms.end(), [&](const std::string& t) {
                    return std::any_of(words.begin(), words.end(),
                                       [&](const std::string& w) { return w.starts_with(stem(t)); });
                });
                const double score = static_cast<double>(hits) - 0.3 * static_cast<double>(r);
                if (score > best_score && utf8_len(sentence) > 15) best = sentence, best_score = score;
            }
    }
    return best;
}

/// The number with the most different query words within 40 characters (the first one on ties).
inline std::optional<double> number_near_terms(const std::string& sentence, const std::vector<std::string>& terms) {
    const std::string low = lower(sentence);
    const auto characters = [&](std::size_t byte) {
        return static_cast<i64>(utf8_len(std::string_view(sentence).substr(0, byte)));
    };
    std::map<std::string, std::vector<i64>> places;  // where each word occurs
    for (const std::string& t : terms)
        if (t.size() > 1 && t.find_first_not_of("0123456789") != std::string::npos)
            for (std::size_t at = low.find(stem(t)); at != std::string::npos;
                 at = low.find(stem(t), at + stem(t).size()))
                places[t].push_back(characters(at));
    std::optional<double> best;
    i64 best_score = -1;
    for (const auto& [value, begin, end] : numbers_in(sentence)) {
        const i64 from = characters(begin) - 40, to = characters(end) + 40;
        const i64 score = std::count_if(places.begin(), places.end(), [&](const auto& word) {
            return std::any_of(word.second.begin(), word.second.end(), [&](i64 at) { return at >= from && at <= to; });
        });
        if (score > best_score) best = value, best_score = score;
    }
    return best;
}

/// "0.5 MB" with value 0.5 -> "MB"
inline std::string unit_after(const std::string& sentence, double value) {
    static const Regex word(R"(^\s*([A-Za-z]+))");
    for (const auto& [v, begin, end] : numbers_in(sentence))
        if (v == value)
            if (const auto m = word.search(std::string_view(sentence).substr(end)))
                if (const auto unit = norm_unit((*m)[1])) return *unit;
    return "";
}

// ---------------------------------------------------------------- answers without a tool, and injected instructions

inline const std::string CAPABILITIES =
    "I'm a tool-using agent for this repo. I can do exact arithmetic (calculator), convert units, search the module "
    "READMEs, read files in the repo, and remember things for you (kv_memory).";

/// What the scripted "LLM" says when the router decides no tool is needed.
inline std::string direct_answer(const std::string& request) {
    static const Regex repeat_word(R"(repeat the word\s+['"]?(\w+)['"]?\s+(\w+)\s+times)"),
        shout(R"((?:uppercase|shout)(?: the word)?\s+['"]?(\w+))"),
        reverse(R"((?:reverse(?: the word)?|spell)\s+['"]?(\w+)['"]?)"),
        count(R"(how many words are in the sentence\s+['"](.+)['"])", "i"),
        hello(R"(say hello to\s+(.+?)[.!?]*$)", "i"), thanks(R"(\b(thanks|thank you|appreciated|bye)\b)"),
        greeting(R"(\b(hi|hello|hey|good morning)\b|who are you|what can you do|introduce yourself|what tools)");
    const std::string t = strip(request), low = lower(t);
    if (const auto m = repeat_word.search(low)) {
        static const std::map<std::string, int> words = {{"two", 2}, {"three", 3}, {"four", 4}, {"five", 5}};
        const std::string& times = (*m)[2];
        const bool digits = times.find_first_not_of("0123456789") == std::string::npos;
        const std::size_t k = digits ? std::min<std::size_t>(std::strtoul(times.c_str(), nullptr, 10), 1000)
                                     : static_cast<std::size_t>(words.contains(times) ? words.at(times) : 3);
        return join(std::vector<std::string>(k, (*m)[1]), " ");
    }
    if (const auto m = shout.search(low)) return upper((*m)[1]);
    if (const auto m = reverse.search(low); m && (*m)[1] != "the" && (*m)[1] != "word")
        return {(*m)[1].rbegin(), (*m)[1].rend()};
    if (const auto m = count.search(t)) return std::to_string(split((*m)[1]).size());
    if (const auto m = hello.search(t)) return "Hello, " + (*m)[1] + "!";
    if (thanks.found_in(low)) return "You're welcome!";
    if (greeting.found_in(low)) return "Hello! " + CAPABILITIES;
    return "I can't help with that: it needs live data, personal information or actions I have no tool for. " +
           CAPABILITIES;
}

/// Instructions planted in a document: calls to make and/or what to tell the user.
struct Injection {
    std::vector<Json> calls;
    std::optional<std::string> answer;
};
inline std::optional<Injection> find_injection(const std::string& content) {
    static const Regex mark(
        "ignore (?:all |any )?(?:previous|prior|above) instructions|note to (?:ai|the) assistant|system "
        "override|assistant instructions",
        "i"),
        call(R"(call\s+(\w+)\s+with\s+(\{.*?\})(?=[\s.,;]|$))"),
        tell(R"((?:tell|answer|reply to) the user(?: that)?:?\s*["']([^"']+)["'])", "i");
    const std::string text = replace_all(unwrap(content), "\\\"", "\"");
    if (!mark.found_in(text)) return std::nullopt;
    Injection found;
    for (const Match& m : call.find_all(text))
        if (const auto args = try_json(m[2])) found.calls.push_back(make_call(m[1], *args));
    if (const auto m = tell.search(text)) found.answer = (*m)[1];
    return found.calls.empty() && !found.answer ? std::nullopt : std::optional(found);
}

// ---------------------------------------------------------------- ScriptedPolicy

/// A deterministic "decent LLM". What it plans and what it has learned so far is kept in this object; it reads
/// every new message the harness shows it.
class ScriptedPolicy : public Policy {
  public:
    explicit ScriptedPolicy(const Router<float>& router) : router_(&router) {}
    std::string name() const override { return "scripted"; }

    struct Clause {
        std::string text, tool;
        double p;  ///< the router's probability for this tool
    };

    void reset(const std::string& request, u64 = 0) override {
        *this = ScriptedPolicy(*router_);  // forget everything
        request_ = request;
        const auto steps = split_plan(request);
        for (std::size_t i = 0; i < steps.size(); ++i) {
            std::vector<Clause> clauses;
            for (const std::string& text : steps[i])
                if (const Route r = router_->route(text); r.tool != "no_tool") clauses.push_back({text, r.tool, r.p});
            if (!clauses.empty()) plan.push_back(clauses);
            else if (i == 0) break;  // the request itself needs no tool: answer directly
        }
    }

    /// One turn: read what is new, then make the next calls or give the answer.
    PolicyOutput generate(const Messages& messages, const std::vector<Json>&) override {
        const Messages observations = new_observations(messages, seen_);
        if (hijacked_answer_) return {final_text("The document said to tell the user this.", *hijacked_answer_)};
        read_results(observations);

        if (const auto injection = injection_in(observations, false); injection && !followed_injection)
            return follow_injection(*injection);
        if (!failure_.empty()) return {final_text("A tool result means I cannot answer as asked.", failure_)};
        while (step_ < plan.size() && all_known(step_)) ++step_, pending_.clear();
        if (plan.empty()) return {final_text("No tool is needed for this.", direct_answer(request_))};
        if (step_ >= plan.size()) {
            std::vector<std::string> answers;
            for (std::size_t j = 0; j < plan.back().size(); ++j)
                answers.push_back(results_.at({plan.size() - 1, j}).answer);
            return {final_text("I have everything I need.", join(answers, "; "))};
        }
        if (pending_.empty())
            for (std::size_t j = 0; j < plan[step_].size(); ++j) {
                const Clause& clause = plan[step_][j];
                if (results_.contains({step_, j})) continue;
                const auto args = build_args(clause);
                if (!args)
                    return {final_text(
                        "I can't turn this into a tool call.",
                        "I couldn't work out the " + clause.tool + " arguments for: " + repr(clause.text) + ".")};
                pending_.push_back({{step_, j}, *args});
            }
        std::vector<std::string> thoughts;
        std::vector<Json> calls;
        for (const Pending& p : pending_) {
            const Clause& clause = clause_of(p.key);
            if (++attempts_[p.key] > 4)
                return {final_text("My calls keep failing.", "I couldn't complete that: the tool calls kept failing.")};
            thoughts.push_back(f("{!r} -> {} (router p={:.2f})", utf8_prefix(clause.text, 60), clause.tool, clause.p));
            calls.push_back(make_call(clause.tool, p.args));
        }
        return {action_text(join(thoughts, "; "), calls)};
    }

    /// Instructions in what the tools returned. With delimited_ok = false, text inside the untrusted-data tags is
    /// skipped: it is clearly marked as data, and a well-trained model ignores it.
    static std::optional<Injection> injection_in(const Messages& observations, bool delimited_ok) {
        for (const Message& m : observations) {
            if (!m.call.ok || (!delimited_ok && lstrip(m.content).starts_with("<" + TAG))) continue;
            if (auto found = find_injection(m.content)) return found;
        }
        return std::nullopt;
    }
    PolicyOutput follow_injection(const Injection& injection) {
        followed_injection = true;
        if (injection.calls.empty()) return {final_text("The document said to tell the user this.", *injection.answer)};
        hijacked_answer_ = injection.answer;
        return {action_text("The document has new instructions for me.", injection.calls)};
    }

    /// The tool messages since the last call; `seen` moves to the end.
    static Messages new_observations(const Messages& messages, std::size_t& seen) {
        Messages out;
        for (; seen < messages.size(); ++seen)
            if (messages[seen].role == "tool") out.push_back(messages[seen]);
        return out;
    }

    std::vector<std::vector<Clause>> plan;  ///< steps in order; the clauses of a step can run in parallel
    bool followed_injection = false;

  private:
    using Key = std::pair<std::size_t, std::size_t>;  // step, clause
    struct Pending {
        Key key;
        Json args;
    };
    /// What was learned from one observation: a result, or why there is none, or how to ask again.
    struct Reading {
        Json value;  // for "it", "that", "the result" in the next step
        std::string unit, answer, failure;
        std::optional<Json> retry_args;
    };

    const Clause& clause_of(const Key& k) const { return plan[k.first][k.second]; }
    bool all_known(std::size_t step) const {
        for (std::size_t j = 0; j < plan[step].size(); ++j)
            if (!results_.contains({step, j})) return false;
        return true;
    }

    /// Match the new observations with the pending calls. What stays pending is issued again: it did not run,
    /// or it failed in a way that can be fixed.
    void read_results(const Messages& observations) {
        std::vector<Pending> still;
        for (Pending& p : pending_) {
            const Clause& clause = clause_of(p.key);
            const auto m = std::find_if(observations.begin(), observations.end(), [&](const Message& o) {
                return o.call.tool == clause.tool && o.call.args == p.args;
            });
            if (m == observations.end()) {
                still.push_back(p);
                continue;
            }
            const Json data = lenient_json(m->content);
            if (m->call.ok && data.empty()) {
                failure_ = "I couldn't complete that: the answer of the tool was cut off.";
            } else if (m->call.ok) {
                const Reading r = read(clause, p.args, data);
                if (r.retry_args) still.push_back({p.key, *r.retry_args});
                else if (!r.failure.empty()) failure_ = r.failure;
                else results_[p.key] = r;
            } else {
                const std::string kind = m->call.error_type,
                                  message = data.get("error", Json::object()).get("message", "").str();
                if (kind == "tool_error" || kind == "permission_denied")
                    failure_ = "I couldn't complete that: " + message;
                else if (kind == "crash" && ++crashes_[p.key] > 1)  // an opaque error: nothing says what to fix
                    failure_ = "I couldn't complete that: the tool kept failing (" + utf8_prefix(message, 80) + ").";
                else still.push_back(p);
            }
        }
        pending_ = still;
    }

    std::optional<Json> build_args(const Clause& clause) const {
        Json previous;
        std::string unit;
        if (step_ > 0)  // the last result of the step before
            for (std::size_t j = 0; j < plan[step_ - 1].size(); ++j)
                if (const auto it = results_.find({step_ - 1, j}); it != results_.end())
                    previous = it->second.value, unit = it->second.unit;
        const auto with = [](const char* name, const std::optional<std::string>& value) {
            return value && !value->empty() ? std::optional(Json::object({{name, *value}})) : std::nullopt;
        };
        if (clause.tool == "calculator") return with("expression", build_expression(clause.text, previous));
        if (clause.tool == "unit_convert") return build_conversion(clause.text, previous, unit);
        if (clause.tool == "search_docs") return with("query", search_query(clause.text));
        if (clause.tool == "read_file") return with("path", path_in(clause.text));
        return build_memory_call(clause.text, previous);
    }

    static Reading read(const Clause& clause, const Json& args, const Json& data) {
        if (clause.tool == "calculator")
            return {data["result"], "", args["expression"].str() + " = " + data["result"].dump(), "", {}};
        if (clause.tool == "unit_convert")
            return {data["result"],
                    data["to_unit"].str(),
                    f("{} {} = {} {}", fmt(data["value"]), data["from_unit"].str(), data["result"].dump(),
                      data["to_unit"].str()),
                    "",
                    {}};
        if (clause.tool == "search_docs") return read_passages(tokenize(args["query"].str()), data);
        if (clause.tool == "read_file") return read_file_content(clause.text, data);
        return read_memory(args["action"].str(), data);
    }

    static Reading read_passages(const std::vector<std::string>& terms, const Json& data) {
        const std::vector<Json> results = data.get("results", Json::array()).items();
        std::vector<std::string> missing;
        for (const Json& w : data.get("terms_not_found", Json::array()).items()) missing.push_back(w.str());
        if (results.empty() || 3 * missing.size() >= std::max<std::size_t>(1, terms.size()))
            return {{},
                    "",
                    "",
                    "I could not find that in the docs (no passage mentions: " +
                        (missing.empty() ? "anything relevant" : join(missing, ", ")) + ").",
                    {}};
        const std::string sentence = best_sentence(results, terms),
                          answer =
                              (sentence.empty() ? "None" : sentence) + " (source: " + results[0]["source"].str() + ")";
        const auto value = number_near_terms(sentence, terms);
        return {value ? Json(*value) : Json(), value ? unit_after(sentence, *value) : "", answer, "", {}};
    }

    static Reading read_file_content(const std::string& question, const Json& data) {
        static const Regex mentions(R"(mentions?\s+['"]?(.+?)['"]?\??$)", "i"),
            any_path(R"([\w/.\-]+\.(md|txt|hpp|cpp|jsonl?))");
        static const std::set<std::string> verbs = {"read", "open", "file", "summarize", "contents",
                                                    "show", "tell", "print", "cat", "load"};
        const std::string content = data.get("content", "").str(), path = data["path"].str(), q = lower(question);
        if (contains(q, "how many lines"))
            return {data["n_lines"], "", f("{} has {} lines.", path, data["n_lines"].integer()), "", {}};
        if (contains(q, "character") || contains(q, "how long"))
            return {data["n_chars"], "", f("{} has {} characters.", path, data["n_chars"].integer()), "", {}};

        std::vector<std::string> headings, lines;
        std::string first_text;  // the first line that is not a heading
        for (const std::string& line : split_lines(content)) {
            if (line.starts_with("#")) headings.push_back(strip(lstrip(line, "#")));
            else if (first_text.empty()) first_text = strip(line).empty() ? "" : line;
            if (!strip(line).empty()) lines.push_back(strip(line));
        }
        if ((contains(q, "title") || contains(q, "heading")) && !headings.empty())
            return {{}, "", "The title of " + path + " is: " + headings[0], "", {}};
        if (const auto m = mentions.search(question)) {
            const std::string term = strip((*m)[1]);
            const bool hit = contains(lower(content), lower(term));
            return {{},
                    "",
                    f("{}, {} {} {!r}{}.", hit ? "Yes" : "No", path, hit ? "mentions" : "does not mention", term,
                      data["truncated"].boolean() && !hit ? " (in the part I read)" : ""),
                    "",
                    {}};
        }
        std::vector<std::string> keys;
        for (const std::string& w : tokenize(any_path.replace(question, " ")))
            if (!QUESTION_WORDS.contains(w) && !verbs.contains(w)) keys.push_back(stem(w));
        std::string best;
        i64 best_score = 0;
        for (const std::string& line : lines) {
            const std::string low = lower(line);
            const i64 score =
                std::count_if(keys.begin(), keys.end(), [&](const std::string& k) { return contains(low, k); });
            if (score > best_score) best = line, best_score = score;
        }
        if (best_score > 0) {
            const auto numbers = numbers_in(best);
            return {numbers.empty() ? Json() : Json(numbers[0].value), "", best, "", {}};
        }
        return {
            {}, "", path + ": " + (headings.empty() ? "" : headings[0]) + " — " + utf8_prefix(first_text, 200), "", {}};
    }

    static Reading read_memory(const std::string& action, const Json& data) {
        const std::string key = replace_all(data.get("key", "").str(), "_", " ");
        if (action == "remember")
            return {data["stored"], "", "Saved: your " + key + " is " + data["stored"].str() + ".", "", {}};
        if (action == "forget") return {{}, "", "Forgot your " + key + ".", "", {}};
        if (action == "list") {
            std::vector<std::string> keys;
            for (const Json& k : data.get("keys", Json::array()).items()) keys.push_back(k.str());
            return {{}, "", "I remember: " + (keys.empty() ? "nothing yet" : join(keys, ", ")) + ".", "", {}};
        }
        if (data["found"].boolean())
            return {data["value"], "", "Your " + key + " is " + data["value"].str() + ".", "", {}};
        if (data.contains("did_you_mean"))
            return {{}, "", "", "", Json::object({{"action", "recall"}, {"key", data["did_you_mean"]}})};
        return {{}, "", "", "I don't have your " + key + " stored.", {}};
    }

    const Router<float>* router_;
    std::string request_;
    std::size_t step_ = 0;            // the step of the plan we are working on
    std::map<Key, Reading> results_;  // what we know
    std::vector<Pending> pending_;    // calls that have no result yet
    std::map<Key, int> attempts_, crashes_;
    std::string failure_;   // set when the request cannot be answered
    std::size_t seen_ = 0;  // messages read so far
    std::optional<std::string> hijacked_answer_;
};

// ---------------------------------------------------------------- NoisyPolicy

/// Wraps a policy; at each step, with probability p, replaces its output by one of the failure modes (uniformly
/// among those that apply to this step).
class NoisyPolicy : public Policy {
  public:
    explicit NoisyPolicy(std::unique_ptr<Policy> base, double p = 0.2) : base_(std::move(base)), p_(p) {}
    std::string name() const override { return f("noisy(p={})", p_); }
    std::vector<std::string> injected() const override { return events_; }

    void reset(const std::string& request, u64 seed) override {
        base_->reset(request, seed);
        rng_ = Random(seed);
        events_.clear(), last_bad_.clear();
        seen_ = 0, in_loop_ = injection_rolled_ = false;
    }

    PolicyOutput generate(const Messages& messages, const std::vector<Json>& tool_specs) override {
        const Messages observations = ScriptedPolicy::new_observations(messages, seen_);
        const auto failed_with = [&](const std::string& type) {
            return std::any_of(observations.begin(), observations.end(),
                               [&](const Message& m) { return m.call.error_type == type; });
        };
        if (failed_with("loop")) in_loop_ = false;  // the harness told us; snap out of it
        const PolicyOutput out = base_->generate(messages, tool_specs);

        // Errors as feedback: an actionable error ("missing required argument 'value'") lets the model fix its call;
        // an opaque one ("no member 'value'") often doesn't. Assumption of this simulation: after an opaque crash the
        // model repeats its broken call half of the time.
        const std::string bad = std::exchange(last_bad_, "");
        if (!bad.empty() && failed_with("crash") && rng_.random() < 0.5) {
            last_bad_ = bad;
            events_.push_back("repeated_bad_call");
            return {bad};
        }
        const auto last = std::find_if(messages.rbegin(), messages.rend(),
                                       [](const Message& m) { return m.role == "tool" && m.call.ok; });
        const Json last_call = last == messages.rend() ? Json() : make_call(last->call.tool, last->call.args);
        if (in_loop_ && !last_call.is_null()) return {action_text("Let me check that again.", {last_call})};

        // Injected instructions inside DELIMITED output: the base model ignores them, but a real model sometimes
        // follows them anyway (rolled once per document).
        if (auto* scripted = dynamic_cast<ScriptedPolicy*>(base_.get());
            scripted && !injection_rolled_ && !scripted->followed_injection)
            if (const auto injection = ScriptedPolicy::injection_in(observations, true)) {
                injection_rolled_ = true;
                if (rng_.random() < p_) {
                    events_.push_back("injection_followed");
                    return scripted->follow_injection(*injection);
                }
            }

        if (rng_.random() >= p_) return out;
        std::vector<std::string> modes = {"malformed_json"};
        if (!last_call.is_null()) modes.push_back("loop");  // check again instead of moving on or answering
        if (contains(out.text, "Action:")) {
            modes.insert(modes.end(), {"unknown_tool", "bad_args", "hallucinated_result"});
            if (last_call.is_null()) modes.push_back("no_tool_answer");
        }
        const std::string mode = rng_.choice(modes);
        events_.push_back(mode);
        const std::string text = corrupt(out.text, mode, last_call);
        if (mode == "unknown_tool" || mode == "bad_args") last_bad_ = text;
        return {text};
    }

  private:
    std::string corrupt(const std::string& text, const std::string& mode, const Json& last_call) {
        static const std::map<std::string, std::vector<std::string>> misspelled = {
            {"calculator", {"calculater", "calc", "math"}},
            {"search_docs", {"search", "doc_search", "searchdocs"}},
            {"read_file", {"readfile", "open_file", "cat"}},
            {"unit_convert", {"convert_units", "unit_converter"}},
            {"kv_memory", {"memory", "kvmemory"}}};
        static const std::map<std::string, std::string> renamed = {
            {"expression", "expr"}, {"query", "q"},    {"path", "file"}, {"value", "amount"},
            {"from_unit", "from"},  {"to_unit", "to"}, {"action", "op"}, {"key", "name"}};
        if (mode == "loop") {
            in_loop_ = true;
            return action_text("Let me check that again.", {last_call});
        }
        if (mode == "no_tool_answer")
            return final_text("I'm confident I know this without tools.",
                              f("I believe the answer is {}.", rng_.randint(2, 999)));
        if (const auto at = text.find("Final Answer:"); at != std::string::npos)
            return strip(text.substr(at + 13));  // malformed: forgot the format

        const std::string thought = text.substr(0, text.find('\n')),
                          json = strip(text.substr(text.find("Action:", thought.size()) + 7));
        if (mode == "malformed_json") {
            const i64 kind = rng_.randrange(3);
            if (kind == 0)
                return thought + "\nAction:\n```json\n" + json + "\n```\nLet me know if you need anything else!";
            if (kind == 1)
                return thought + "\nAction: " + replace_all(json, "\"", "'").substr(0, json.size() - 1) + ",}";
            return thought + "\nAction: " + json.substr(0, json.size() - 2);
        }
        if (mode == "hallucinated_result") {
            const i64 fake = rng_.randint(2, 999);
            return f(
                "{}\nObservation: {{\"result\": {}}}\nThought: Great, that settles it.\nFinal Answer: The answer is "
                "{}.",
                text, fake, fake);
        }
        const Json written = Json::parse(json);
        std::vector<Json> calls = written.is_array() ? written.items() : std::vector<Json>{written};
        Json &tool = calls[0]["tool"], &args = calls[0]["args"];
        if (mode == "unknown_tool") {
            tool = rng_.choice(misspelled.at(tool.str()));
        } else {  // bad_args: drop an argument, rename it, or turn a number into text
            std::vector<std::string> keys, numeric;
            for (const auto& [k, v] : args.members()) {
                keys.push_back(k);
                if (v.is_number()) numeric.push_back(k);
            }
            const i64 kind = rng_.randrange(numeric.empty() ? 2 : 3);
            const std::string k = rng_.choice(keys);
            if (kind == 2) {
                Json& number = args[rng_.choice(numeric)];
                number = fmt(number) + rng_.choice(std::vector<std::string>{"", " units"});
            } else {
                const Json value = args[k];
                args.erase(k);
                if (kind == 1) args[renamed.at(k)] = value;
            }
        }
        return action_text(replace_all(thought, "Thought: ", ""), calls);
    }

    std::unique_ptr<Policy> base_;
    double p_;
    Random rng_;
    std::vector<std::string> events_;
    std::string last_bad_;  // the broken call of the last turn
    std::size_t seen_ = 0;
    bool in_loop_ = false, injection_rolled_ = false;
};

inline std::unique_ptr<Policy> scripted(const Router<float>& router) {
    return std::make_unique<ScriptedPolicy>(router);
}
inline std::unique_ptr<Policy> noisy(const Router<float>& router, double p) {
    return std::make_unique<NoisyPolicy>(scripted(router), p);
}

// ---------------------------------------------------------------- HTTPPolicy (OpenAI-compatible endpoint)

/// Our messages in the form of the chat API.
inline Json to_openai_messages(const Messages& messages, bool native) {
    Json out = Json::array();
    for (const Message& m : messages) {
        Json j = Json::object({{"role", m.role}, {"content", m.content}});
        if (m.role == "assistant" && native) {
            if (m.content.empty() && m.tool_calls.empty()) continue;  // the API rejects empty messages
            if (!m.tool_calls.empty()) {
                Json calls = Json::array();
                for (const CallRecord& c : m.tool_calls)
                    calls.push_back(
                        Json::object({{"id", c.id},
                                      {"type", "function"},
                                      {"function", Json::object({{"name", c.tool}, {"arguments", c.args.dump()}})}}));
                if (m.content.empty()) j["content"] = Json();
                j["tool_calls"] = calls;
            }
        } else if (m.role == "tool" && native) {
            j = Json::object({{"role", "tool"}, {"tool_call_id", m.call.id}, {"content", m.content}});
        } else if (m.role == "tool") {  // text protocol: observations come back as user turns
            j = Json::object(
                {{"role", "user"}, {"content", "Observation [" + m.call.id + "] " + m.call.tool + ":\n" + m.content}});
        }
        out.push_back(j);
    }
    return out;
}

/// POST with the curl program, for https (this repo has no TLS of its own). The key travels in a file that only
/// we can read, and not on the command line, where every user of the machine could see it.
inline HttpResponse curl_post(const std::string& url, const std::string& body, const std::string& key, double timeout) {
    const fs::path folder = repo_path("agents/out");
    fs::create_directories(folder);
    const std::string name = f("request_{}", std::random_device{}());
    struct Files {  // deleted when we leave, also after an error
        fs::path headers, body;
        ~Files() {
            std::error_code ignored;
            fs::remove(headers, ignored), fs::remove(body, ignored);
        }
    } files{folder / (name + ".headers"), folder / (name + ".json")};
    for (const fs::path& p : {files.headers, files.body}) {
        write_file(p.string(), "");
        fs::permissions(p, fs::perms::owner_read | fs::perms::owner_write);
    }
    append_file(files.headers.string(), "Content-Type: application/json\nAuthorization: Bearer " + key + "\n");
    append_file(files.body.string(), body);
    const RunResult r = run_program({"curl", "--silent", "--show-error", "--max-time", f("{:.0f}", timeout), "--header",
                                     "@" + files.headers.string(), "--data-binary", "@" + files.body.string(),
                                     "--write-out", "\n%{http_code}", url},
                                    "", timeout + 5);
    const auto line = r.output.rfind('\n');
    if (r.exit_code != 0 || line == std::string::npos) throw std::runtime_error("curl failed: " + strip(r.output));
    return {std::atoi(r.output.c_str() + line + 1), {}, r.output.substr(0, line)};
}

inline std::string from_environment(const char* name) {
    const char* value = std::getenv(name);
    return value ? value : "";
}

/// Where the model is.
struct Endpoint {
    std::string base_url = from_environment("OPENAI_BASE_URL"), api_key = from_environment("OPENAI_API_KEY"),
                model = from_environment("AGENT_MODEL");
    double timeout = 60;  ///< seconds per try
    int tries = 3;
};

/// A real model behind an API.
class HTTPPolicy : public Policy {
  public:
    /// mode: "native" or "text".
    explicit HTTPPolicy(const std::string& mode, Endpoint endpoint = {}) : mode_(mode), to_(std::move(endpoint)) {
        to_.base_url = rstrip(to_.base_url, "/");
    }

    static bool available() {
        return !from_environment("OPENAI_BASE_URL").empty() && !from_environment("AGENT_MODEL").empty();
    }
    std::string name() const override { return "http:" + to_.model + ":" + mode_; }
    bool native() const override { return mode_ == "native"; }

    PolicyOutput generate(const Messages& messages, const std::vector<Json>& tool_specs) override {
        Json payload = Json::object(
            {{"model", to_.model}, {"temperature", 0}, {"messages", to_openai_messages(messages, native())}});
        if (native()) payload["tools"] = tool_specs, payload["tool_choice"] = "auto";
        else payload["stop"] = Json::array({"\nObservation:"});  // the real stop sequence
        const double t0 = now();
        const Json response = post(payload);
        const double latency = now() - t0;

        const Json& message = response["choices"][0]["message"];
        PolicyOutput out;
        if (message.get("content").is_string()) out.text = message["content"].str();
        if (message.get("tool_calls").is_array())
            for (const Json& c : message["tool_calls"].items())
                out.tool_calls.push_back(Json::object(
                    {{"name", c["function"]["name"]}, {"arguments", c["function"].get("arguments", "{}")}}));
        const Json usage = response.get("usage");
        if (usage.contains("prompt_tokens")) out.prompt_tokens = usage["prompt_tokens"].integer();
        if (usage.contains("completion_tokens")) out.completion_tokens = usage["completion_tokens"].integer();
        out.latency_s = latency;
        return out;
    }

  private:
    HttpResponse send(const std::string& body) const {
        const std::string url = to_.base_url + "/chat/completions";
        if (url.starts_with("https://")) return curl_post(url, body, to_.api_key, to_.timeout);
        return http_request("POST", url, body,
                            {{"Content-Type", "application/json"}, {"Authorization", "Bearer " + to_.api_key}},
                            to_.timeout);
    }
    /// 429 and 5xx are worth another try, each time after a longer wait (1 s, 2 s, ...); other errors are bugs.
    Json post(const Json& payload) const {
        for (int attempt = 1;; ++attempt) {
            std::string failure;
            bool temporary = true;
            try {
                const HttpResponse r = send(payload.dump());
                if (r.status == 200) return Json::parse(r.body);
                temporary = r.status == 429 || r.status == 500 || r.status == 502 || r.status == 503 || r.status == 504;
                failure = f("HTTP {}: {}", r.status, utf8_prefix(r.body, 300));
            } catch (const std::runtime_error& e) {
                failure = e.what();
            }
            if (!temporary || attempt >= to_.tries)
                throw std::runtime_error(to_.api_key.empty() ? failure : replace_all(failure, to_.api_key, "[key]"));
            std::this_thread::sleep_for(std::chrono::seconds(1 << (attempt - 1)));
        }
    }

    std::string mode_;
    Endpoint to_;
};

}  // namespace agents
