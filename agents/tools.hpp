#pragma once
/// @file
/// Tools for the agent: specs, validation, sandboxing, and five real tools.
///
/// A "tool" is just a function plus a SPEC the model can read: a name, a description, and a JSON-schema
/// description of its arguments. The model never runs code; it writes a JSON object
/// {"tool": name, "args": {...}} and the HARNESS (this file) decides whether and how to run it:
///
///     model text -> parsed call -> validate + coerce args -> permission check
///                -> run with a timeout in a sandbox -> JSON observation (or error)
///
/// Everything the model gets back is a string. Errors are written FOR THE MODEL ("value: expected number,
/// got string '5 km'. Example: {...}"), because the model can only fix what the error message tells it (the
/// agent-computer interface idea from SWE-agent).
///
/// Tools (side-effect class in brackets):
///     calculator    [read-only]  safe arithmetic: a parser and a whitelist (calculator.hpp)
///     search_docs   [read-only]  BM25 over the READMEs of the first six modules of this repo
///     read_file     [read-only]  repo files only: no traversal, no hidden files, size cap
///     unit_convert  [read-only]  length / mass / time / data / temperature
///     kv_memory     [mutating for remember/forget]  a key-value memory for the session
///
/// Mutating calls go through a confirm(tool, args) callback (a human in the loop), see agent.hpp for when
/// the agent asks. tools.cpp is a small demo of every tool and of the error messages.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "agents/calculator.hpp"
#include "agents/regex.hpp"
#include "common/check.hpp"
#include "common/dict.hpp"
#include "common/json.hpp"
#include "common/text.hpp"

namespace agents {

using namespace lab;
namespace fs = std::filesystem;

inline const std::vector<std::string> DOC_MODULES = {"mlp", "cnn", "rnn", "lstm", "attention", "transformer"};

// ---------------------------------------------------------------- errors and results

/// An error the MODEL will read. `kind` feeds the failure taxonomy in agent_eval.hpp: unknown_tool,
/// invalid_args, tool_error, timeout, transient, permission_denied, crash (an unexpected exception).
struct ToolError : std::runtime_error {
    ToolError(std::string kind, const std::string& message, bool retryable = false)
        : std::runtime_error(message), kind(std::move(kind)), retryable(retryable) {}
    std::string kind;
    bool retryable;
};

struct ToolResult {
    bool ok = false;
    std::string content;     ///< JSON text shown to the model
    std::string error_kind;  ///< "" if ok
    double latency_ms = 0;
    Json data;  ///< the value itself: handy for tests, a real LLM only ever sees `content`
};

/// JSON on one line, with characters like × and § left as they are.
inline std::string to_json(const Json& x) { return x.dump({-1, ", ", ": ", false, false}); }

/// {"error": {"type": ..., "message": ..., "retryable": ...}}
inline std::string error_payload(const std::string& type, const std::string& message,
                                 std::optional<bool> retryable = std::nullopt) {
    Json e = Json::object({{"type", type}, {"message", message}});
    if (retryable) e["retryable"] = *retryable;
    return to_json(Json::object({{"error", e}}));
}

// ---------------------------------------------------------------- "did you mean ...?"

/// How many letters two words have in common: the longest common piece, plus the same again for what is
/// left of it and for what is right of it (Ratcliff & Obershelp, 1988).
inline std::size_t common_letters(std::string_view a, std::string_view b) {
    std::size_t best = 0, in_a = 0, in_b = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j) {
            std::size_t n = 0;
            while (i + n < a.size() && j + n < b.size() && a[i + n] == b[j + n]) ++n;
            if (n > best) best = n, in_a = i, in_b = j;
        }
    if (best == 0) return 0;
    return best + common_letters(a.substr(0, in_a), b.substr(0, in_b)) +
           common_letters(a.substr(in_a + best), b.substr(in_b + best));
}
/// The candidate that is most like `word`: similarity = common letters / average length, from 0 to 1.
/// Nothing if none reaches the cutoff.
inline std::optional<std::string> closest(const std::string& word, const std::vector<std::string>& candidates,
                                          double cutoff = 0.6) {
    std::optional<std::string> best;
    double best_score = cutoff;
    for (const std::string& c : candidates) {
        const double score = 2.0 * static_cast<double>(common_letters(c, word)) /
                             static_cast<double>(std::max<std::size_t>(1, c.size() + word.size()));
        if (score > best_score || (score == best_score && (!best || c > *best))) best = c, best_score = score;
    }
    return best;
}

// ---------------------------------------------------------------- tool spec + argument validation / coercion

enum class SideEffect { read_only, mutating };

struct Tool {
    std::string name, description;
    Json parameters;  ///< JSON schema: {"type": "object", "properties": {...}, "required": [...]}
    std::function<Json(const Json& args)> fn;
    Json example = {};  ///< shown in error messages: the fastest way to fix a call
    SideEffect side_effect = SideEffect::read_only;
    std::function<bool(const Json& args)> mutating_if = {};  ///< if given, decides per call
    double timeout_s = 1.0;

    /// OpenAI-style function spec (what native tool calling sends to the model).
    Json spec() const {
        return Json::object(
            {{"type", "function"},
             {"function", Json::object({{"name", name}, {"description", description}, {"parameters", parameters}})}});
    }
    bool is_mutating(const Json& args) const {
        return mutating_if ? mutating_if(args) : side_effect == SideEffect::mutating;
    }
};

/// Bring one value to its schema type, or throw std::invalid_argument with a reason the model can read.
///
/// The coercions are the ones a model's near-misses need: "5" -> 5 for numbers, "true" -> true, an enum
/// value in the wrong case -> the right case. Anything else is an error (silently guessing would hide bugs).
inline Json coerce(const Json& value, const Json& schema, const std::string& path) {
    const std::string type = schema.get("type", "string").str();
    const auto fail = [&](const std::string& why) { throw std::invalid_argument(path + ": " + why); };
    const std::string shown = value.is_string() ? repr(value.str()) : to_json(value);
    const auto got = [&](const std::string& extra = "") {
        fail("expected " + type + ", got " + value.type_name() + " " + shown + extra);
    };

    if (type == "string") {
        if (!value.is_string() && !value.is_number()) got();
        const std::string s = value.is_string() ? value.str() : value.dump();
        if (schema.contains("enum")) {
            std::vector<std::string> options;
            for (const Json& option : schema["enum"].items()) {
                if (lower(strip(s)) == lower(option.str())) return option;
                options.push_back(option.str());
            }
            fail(repr(s) + " is not one of " + repr(options));
        }
        if (schema.contains("maxLength") && static_cast<i64>(utf8_len(s)) > schema["maxLength"].integer())
            fail(f("string longer than {} characters", schema["maxLength"].integer()));
        return s;
    }
    if (type == "number" || type == "integer") {
        Json number = value;
        if (value.is_string()) {
            static const Regex numeral(R"([+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?)", "i");
            const std::string digits = replace_all(strip(value.str()), "_", "");
            if (!numeral.matches(digits)) got(" (pass just the number, e.g. 5)");
            number = std::strtod(digits.c_str(), nullptr);
        }
        if (!number.is_number()) got();
        if (!std::isfinite(number.number())) fail("must be a finite number");
        if (type == "integer") {
            if (number.number() != std::floor(number.number())) got();
            number = static_cast<i64>(number.number());
        }
        if (schema.contains("minimum") && number.number() < schema["minimum"].number())
            fail(f("must be >= {}, got {}", schema["minimum"], number));
        if (schema.contains("maximum") && number.number() > schema["maximum"].number())
            fail(f("must be <= {}, got {}", schema["maximum"], number));
        return number;
    }
    if (type == "boolean") {
        const std::string word = value.is_string() ? lower(strip(value.str())) : "";
        if (word == "true" || word == "false") return word == "true";
        if (!value.is_bool()) got();
        return value;
    }
    if (type == "array") {
        if (!value.is_array()) got();
        Json out = Json::array();
        for (std::size_t i = 0; i < value.size(); ++i)
            out.push_back(
                coerce(value[static_cast<i64>(i)], schema.get("items", Json::object()), f("{}[{}]", path, i)));
        return out;
    }
    fail("unsupported schema type " + type);
    return {};
}

/// Check `args` against tool.parameters. Returns cleaned args, or throws a ToolError that lists EVERY
/// problem at once (one round trip instead of several).
inline Json validate_args(const Tool& tool, const Json& args) {
    const Json props = tool.parameters.get("properties", Json::object()),
               required = tool.parameters.get("required", Json::array());
    const std::string hint = tool.example.is_null()
                                 ? ""
                                 : " Example: " + to_json(Json::object({{"tool", tool.name}, {"args", tool.example}}));
    if (!args.is_object())
        throw ToolError("invalid_args",
                        tool.name + ": args must be a JSON object, got " + args.type_name() + "." + hint);

    std::vector<std::string> names, problems;
    for (const auto& [name, schema] : props.members()) names.push_back(name);
    std::vector<std::string> sorted = names;
    std::sort(sorted.begin(), sorted.end());

    Json clean = Json::object();
    for (const auto& [k, v] : args.members())
        if (!props.contains(k)) {
            const auto close = closest(k, names);
            problems.push_back("unexpected argument " + repr(k) +
                               (close ? " (did you mean " + repr(*close) + "?)" : "") + "; allowed: " + repr(sorted));
        }
    for (const Json& k : required.items())
        if (!args.contains(k.str())) {
            const Json& p = props[k.str()];
            problems.push_back(f("missing required argument {} ({}: {})", repr(k.str()), p.get("type").str(),
                                 p.get("description", "").str()));
        }
    for (const auto& [k, v] : args.members())
        if (props.contains(k)) {
            try {
                clean[k] = coerce(v, props[k], k);
            } catch (const std::invalid_argument& e) {
                problems.push_back(e.what());
            }
        }
    if (!problems.empty()) throw ToolError("invalid_args", tool.name + ": " + join(problems, "; ") + "." + hint);
    for (const auto& [k, schema] : props.members())
        if (!clean.contains(k) && schema.contains("default")) clean[k] = schema["default"];
    return clean;
}

/// Every tool starts with this. It is all the checking a function does by itself: a name that it does not
/// know ends the call with a short exception, and so does a missing name or a wrong type later on. Without
/// validation, that is all the model gets to read (a "crash").
inline void only(const Json& args, const std::vector<std::string>& known) {
    for (const auto& [k, v] : args.members())
        if (std::find(known.begin(), known.end(), k) == known.end())
            throw std::invalid_argument("unexpected argument '" + k + "'");
}

// ---------------------------------------------------------------- tool 1: calculator

/// Whole numbers stay whole; real ones get 10 significant digits.
inline Json fmt_number(const Number& x) {
    if (is_whole(x)) return std::get<i64>(x);
    const double v = std::get<double>(x);
    if (v == std::floor(v) && std::fabs(v) < 1e15) return static_cast<i64>(v);
    return std::strtod(f("{:.10g}", v).c_str(), nullptr);
}

inline Json calculator(const std::string& expression) {
    try {
        return Json::object({{"expression", expression}, {"result", fmt_number(calculate(expression))}});
    } catch (const CalculatorError& e) {
        throw ToolError("tool_error", e.what());
    }
}

// ---------------------------------------------------------------- tool 2: search_docs (BM25 over this repo's READMEs)

inline const std::unordered_set<std::string> STOPWORDS = [] {
    const std::vector<std::string> words = split(R"(
        a an the of to in on for and or is are was were be been it its this that these those with as by
        at from into what which who whom how why when where does do did can could should would will shall
        may might must about than then there their they them our we you your i me my he she his her not no
        yes if so but all any each some such only also just very more most much many say says said tell show
        give find search look up docs doc documentation readme readmes module folder please according use
        using get number value)");
    return std::unordered_set<std::string>(words.begin(), words.end());
}();

/// Words and numbers in lower case, without the words that say nothing about a topic.
inline std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> out;
    std::string word;
    for (const char c : lower(text) + " ") {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            word += c;
        } else if (!word.empty()) {
            if (!STOPWORDS.contains(word)) out.push_back(word);
            word.clear();
        }
    }
    return out;
}

/// A passage and where it comes from.
struct Doc {
    std::string source, text;
};

/// Split a README into paragraphs, each tagged with its section heading. Code fences stay whole; very
/// short paragraphs are merged with the next one. A box between `<!-- name -->` and `<!-- /name -->` is left
/// out: it is a list of links, and its keywords win searches ("softmax temperature") without an answer.
inline std::vector<Doc> chunk_readme(const std::string& path, const std::string& module) {
    std::vector<Doc> chunks;
    std::vector<std::string> buffer;
    std::string section;
    bool in_code = false, in_box = false;
    const auto flush = [&] {
        const std::string text = strip(join(buffer, "\n"));
        if (!text.empty()) chunks.push_back({strip(module + "/README.md § " + section), text});
        buffer.clear();
    };
    static const Regex heading("^#{1,3} ");
    for (const std::string& line : split_lines(lab::read_file(path))) {
        if (line.starts_with("<!--")) in_box = !line.starts_with("<!-- /");
        if (in_box || line.starts_with("<!--")) continue;
        if (line.starts_with("```")) in_code = !in_code;
        if (!in_code && heading.found_in(line)) {
            flush();
            section = strip(lstrip(line, "#"));
        } else if (!in_code && strip(line).empty()) {
            std::size_t length = 0;
            for (const std::string& b : buffer) length += utf8_len(b);
            if (length >= 120) flush();
        } else {
            buffer.push_back(line);
        }
    }
    flush();

    std::vector<Doc> out;
    for (const Doc& c : chunks) {  // cut very long chunks, so that a result fits in a context budget
        std::string rest = c.text;
        while (utf8_len(rest) > 900) {
            const std::string head = utf8_prefix(rest, 700);
            std::size_t cut = std::min(head.rfind('\n'), head.size());
            if (cut == head.size() || utf8_len(head.substr(0, cut)) <= 200) cut = head.size();
            out.push_back({c.source, strip(rest.substr(0, cut))});
            rest = rest.substr(cut);
        }
        out.push_back({c.source, strip(rest)});
    }
    return out;
}

/// Okapi BM25: score(q, d) = Σ_t idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl)).
/// See ../rag/ for the full retrieval story; this is the short version.
class BM25 {
  public:
    explicit BM25(std::vector<Doc> passages, double k1 = 1.2, double b = 0.75)
        : docs(std::move(passages)), k1_(k1), b_(b) {
        double total = 0;
        for (std::size_t i = 0; i < docs.size(); ++i) {
            // Index the heading too: "Shapes and parameter count" is a strong signal.
            const auto parts = lab::split(docs[i].source, "§");
            const std::vector<std::string> words = tokenize(parts.back() + " " + docs[i].text);
            for (const auto& [word, tf] : tally(words)) postings_[word].push_back({i, static_cast<double>(tf)});
            lengths_.push_back(static_cast<double>(words.size()));
            total += lengths_.back();
        }
        average_ = total / static_cast<double>(std::max<std::size_t>(1, docs.size()));
    }

    struct Hit {
        std::size_t doc;
        double score;
    };
    /// The k best passages, best first; passages without any of the words are never returned.
    std::vector<Hit> search(const std::string& query, std::size_t k = 3) const {
        std::vector<Hit> hits;
        for (std::size_t i = 0; i < docs.size(); ++i) hits.push_back({i, 0});
        for (const std::string& word : tally(tokenize(query)).keys()) {
            const auto it = postings_.find(word);
            if (it == postings_.end()) continue;
            const double weight = idf(word);
            for (const auto& [doc, tf] : it->second)
                hits[doc].score += weight * tf * (k1_ + 1) / (tf + k1_ * (1 - b_ + b_ * lengths_[doc] / average_));
        }
        std::erase_if(hits, [](const Hit& h) { return h.score <= 0; });
        std::stable_sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.score > b.score; });
        hits.resize(std::min(k, hits.size()));
        return hits;
    }
    /// A word is worth more the fewer passages contain it.
    double idf(const std::string& word) const {
        const auto it = postings_.find(word);
        const double N = static_cast<double>(docs.size()),
                     n = it == postings_.end() ? 0 : static_cast<double>(it->second.size());
        return std::log(1 + (N - n + 0.5) / (n + 0.5));
    }
    bool knows(const std::string& word) const { return postings_.contains(word); }

    std::vector<Doc> docs;

  private:
    struct Posting {
        std::size_t doc;
        double tf;  ///< how often the word occurs in this passage
    };
    double k1_, b_, average_ = 0;
    std::vector<double> lengths_;
    std::unordered_map<std::string, std::vector<Posting>> postings_;
};

/// The passages of the READMEs, read once.
inline const std::vector<Doc>& base_docs() {
    static const std::vector<Doc> docs = [] {
        std::vector<Doc> all;
        for (const std::string& m : DOC_MODULES)
            for (Doc& d : chunk_readme(repo_path(m + "/README.md"), m)) all.push_back(std::move(d));
        return all;
    }();
    return docs;
}

/// The index over the READMEs and some extra passages (the evals use those to plant attacks). Building one
/// takes a few milliseconds and evals ask for thousands, so each is kept.
inline std::shared_ptr<const BM25> docs_index(const std::vector<Doc>& extra) {
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<const BM25>> cache;
    std::string key;
    for (const Doc& d : extra) key += d.source + "\n" + d.text + "\n";
    const std::lock_guard lock(mutex);
    auto& index = cache[key];
    if (!index) {
        std::vector<Doc> docs = base_docs();
        docs.insert(docs.end(), extra.begin(), extra.end());
        index = std::make_shared<const BM25>(std::move(docs));
    }
    return index;
}

inline Json search_docs(const BM25& index, const std::string& query, i64 k) {
    Json results = Json::array();
    for (const auto& [doc, score] : index.search(query, static_cast<std::size_t>(k))) {
        const auto& [source, text] = index.docs[doc];
        results.push_back(Json::object({{"source", source},
                                        {"score", round_to(score, 2)},
                                        {"text", utf8_len(text) <= 600 ? text : utf8_prefix(text, 600) + " …"}}));
    }
    // Telling the model which words appear in NO document is cheap, and it prevents a confident answer
    // from an irrelevant hit (an ACI choice).
    std::set<std::string> unknown;
    for (const std::string& w : tokenize(query))
        if (!index.knows(w)) unknown.insert(w);
    return Json::object({{"query", query},
                         {"terms_not_found", std::vector<std::string>(unknown.begin(), unknown.end())},
                         {"results", results}});
}

// ---------------------------------------------------------------- tool 3: read_file (sandboxed to the repo)

inline const std::set<std::string> READ_EXTENSIONS = {".cpp", ".hpp", ".json", ".jsonl", ".md", ".txt"};
inline constexpr i64 READ_CAP = 2000;  ///< characters returned to the model (context is the scarce resource)

/// Find `path` inside the repo, or throw permission_denied.
///
/// Blocked: absolute paths outside the repo, `..` traversal, symbolic links that lead out of it, hidden
/// files and folders (.env, .git), and files that are not text.
inline fs::path safe_repo_path(const std::string& path) {
    if (path.empty() || path.find('\0') != std::string::npos)
        throw ToolError("invalid_args", "read_file: empty or invalid path");
    fs::path p = path;
    if (const char* home = std::getenv("HOME"); home && (path == "~" || path.starts_with("~/")))
        p = home + path.substr(1);
    const fs::path root = fs::canonical(repo_path());
    std::error_code failed;
    const fs::path full = fs::weakly_canonical(p.is_absolute() ? p : root / p, failed);  // follows links, removes ".."
    const fs::path inside = full.lexically_relative(root);
    if (failed || inside.empty() || *inside.begin() == "..")
        throw ToolError("permission_denied", "read_file: " + repr(path) +
                                                 " is outside the repository; only files inside the repo can be read.");
    for (const fs::path& part : inside)
        if (part.string().starts_with("."))
            throw ToolError("permission_denied",
                            "read_file: hidden files/directories (" + inside.generic_string() + ") are not readable.");
    if (!READ_EXTENSIONS.contains(full.extension().string()))
        throw ToolError("permission_denied",
                        "read_file: only " +
                            repr(std::vector<std::string>(READ_EXTENSIONS.begin(), READ_EXTENSIONS.end())) +
                            " files can be read.");
    if (!fs::is_regular_file(full))
        throw ToolError("tool_error", "read_file: no such file " + repr(inside.generic_string()) +
                                          ". Paths are relative to the repo root, e.g. 'mlp/README.md'.");
    return full;
}

inline Json read_repo_file(const std::string& path, i64 max_chars) {
    const fs::path full = safe_repo_path(path);
    const std::string text = utf8_prefix(lab::read_file(full.string()), 200'000);
    const auto n = static_cast<std::size_t>(std::clamp<i64>(max_chars, 0, READ_CAP));
    const std::size_t lines = count_of(text, "\n") + (!text.empty() && text.back() != '\n');
    return Json::object({{"path", full.lexically_relative(fs::canonical(repo_path())).generic_string()},
                         {"n_lines", lines},
                         {"n_chars", utf8_len(text)},
                         {"truncated", utf8_len(text) > n},
                         {"content", utf8_prefix(text, n)}});
}

// ---------------------------------------------------------------- tool 4: unit_convert

struct Unit {
    std::string dimension;
    double factor;  ///< how many base units (m, kg, s, B) one of these is; not used for temperatures
};
inline const Dict<std::string, Unit>& units() {
    static const Dict<std::string, Unit> all = {{"m", {"length", 1.0}},
                                                {"km", {"length", 1000.0}},
                                                {"cm", {"length", 0.01}},
                                                {"mm", {"length", 0.001}},
                                                {"mi", {"length", 1609.344}},
                                                {"ft", {"length", 0.3048}},
                                                {"in", {"length", 0.0254}},
                                                {"yd", {"length", 0.9144}},
                                                {"kg", {"mass", 1.0}},
                                                {"g", {"mass", 0.001}},
                                                {"lb", {"mass", 0.45359237}},
                                                {"oz", {"mass", 0.028349523125}},
                                                {"s", {"time", 1.0}},
                                                {"ms", {"time", 0.001}},
                                                {"min", {"time", 60.0}},
                                                {"h", {"time", 3600.0}},
                                                {"day", {"time", 86400.0}},
                                                {"B", {"data", 1.0}},
                                                {"KB", {"data", 1e3}},
                                                {"MB", {"data", 1e6}},
                                                {"GB", {"data", 1e9}},
                                                {"TB", {"data", 1e12}},
                                                {"KiB", {"data", 1024.0}},
                                                {"MiB", {"data", 1024.0 * 1024}},
                                                {"GiB", {"data", 1024.0 * 1024 * 1024}},
                                                {"C", {"temperature", 0}},
                                                {"F", {"temperature", 0}},
                                                {"K", {"temperature", 0}}};
    return all;
}
inline const std::unordered_map<std::string, std::string>& unit_names() {
    static const std::unordered_map<std::string, std::string> all = {
        {"meter", "m"},        {"meters", "m"},      {"metre", "m"},        {"metres", "m"},
        {"kilometer", "km"},   {"kilometers", "km"}, {"kilometre", "km"},   {"kilometres", "km"},
        {"centimeters", "cm"}, {"centimeter", "cm"}, {"millimeters", "mm"}, {"millimeter", "mm"},
        {"mile", "mi"},        {"miles", "mi"},      {"foot", "ft"},        {"feet", "ft"},
        {"inch", "in"},        {"inches", "in"},     {"yard", "yd"},        {"yards", "yd"},
        {"kilogram", "kg"},    {"kilograms", "kg"},  {"kgs", "kg"},         {"gram", "g"},
        {"grams", "g"},        {"pound", "lb"},      {"pounds", "lb"},      {"lbs", "lb"},
        {"ounce", "oz"},       {"ounces", "oz"},     {"second", "s"},       {"seconds", "s"},
        {"sec", "s"},          {"secs", "s"},        {"millisecond", "ms"}, {"milliseconds", "ms"},
        {"minute", "min"},     {"minutes", "min"},   {"mins", "min"},       {"hour", "h"},
        {"hours", "h"},        {"hr", "h"},          {"hrs", "h"},          {"days", "day"},
        {"d", "day"},          {"byte", "B"},        {"bytes", "B"},        {"kilobytes", "KB"},
        {"megabytes", "MB"},   {"gigabyte", "GB"},   {"gigabytes", "GB"},   {"terabytes", "TB"},
        {"terabyte", "TB"},    {"celsius", "C"},     {"fahrenheit", "F"},   {"kelvin", "K"},
        {"degc", "C"},         {"degf", "F"}};
    return all;
}

/// "Kilometers" -> "km", "°F" -> "F", "gb" -> "GB"; nothing if the unit is unknown.
inline std::optional<std::string> norm_unit(const std::string& unit) {
    const std::string u = replace_all(strip(unit), "°", ""), low = lower(u);
    if (units().contains(u)) return u;
    if (const auto it = unit_names().find(low); it != unit_names().end()) return it->second;
    for (const auto& [name, about] : units())
        if (lower(name) == low) return name;
    return std::nullopt;
}

inline double to_kelvin(double v, const std::string& unit) {
    return unit == "K" ? v : unit == "C" ? v + 273.15 : (v - 32) * 5 / 9 + 273.15;
}
inline double from_kelvin(double v, const std::string& unit) {
    return unit == "K" ? v : unit == "C" ? v - 273.15 : (v - 273.15) * 9 / 5 + 32;
}

inline Json unit_convert(double value, const std::string& from_unit, const std::string& to_unit) {
    const auto from = norm_unit(from_unit), to = norm_unit(to_unit);
    if (!from || !to) {
        std::vector<std::string> known = units().keys();
        std::sort(known.begin(), known.end());
        throw ToolError("tool_error", "unknown unit " + repr(from ? to_unit : from_unit) + ". Known: " + repr(known));
    }
    const Unit &a = units().at(*from), &b = units().at(*to);
    if (a.dimension != b.dimension)
        throw ToolError("tool_error", f("cannot convert {} ({}) to {} ({})", *from, a.dimension, *to, b.dimension));
    const double out =
        a.dimension == "temperature" ? from_kelvin(to_kelvin(value, *from), *to) : value * a.factor / b.factor;
    return Json::object({{"value", fmt_number(value)},
                         {"from_unit", *from},
                         {"to_unit", *to},
                         {"result", fmt_number(round_to(out, 6))}});
}

// ---------------------------------------------------------------- tool 5: kv_memory (the only mutating tool)

/// "My favorite optimizer" and "favorite_optimizer" are the same key.
inline std::string norm_key(const std::string& key) {
    static const Regex owner(R"(^(my|the|our)\s+)"), other("[^a-z0-9]+");
    return strip(other.replace(owner.replace(lower(strip(key)), ""), "_"), "_");
}

/// Session memory. `seed` simulates long-term memory written in earlier sessions.
class Memory {
  public:
    struct Write {
        std::string action, key, value;
    };
    explicit Memory(const Json& seed = {}) {
        if (seed.is_object())
            for (const auto& [k, v] : seed.members()) store_[norm_key(k)] = v.str();
    }

    Json call(const std::string& action, const std::string& name, const std::string& value) {
        const std::lock_guard lock(mutex_);  // a call that timed out may still be running
        const std::string k = norm_key(name);
        if ((action == "remember" || action == "recall" || action == "forget") && k.empty())
            throw ToolError("invalid_args", "kv_memory: action " + repr(action) + " needs a non-empty 'key'");
        std::vector<std::string> keys = store_.keys();
        std::sort(keys.begin(), keys.end());
        if (action == "remember") {
            if (value.empty()) throw ToolError("invalid_args", "kv_memory: 'remember' needs a 'value'");
            store_[k] = value;
            writes_.push_back({action, k, value});
            return Json::object({{"ok", true}, {"key", k}, {"stored", value}});
        }
        if (action == "recall") {
            if (store_.contains(k)) return Json::object({{"found", true}, {"key", k}, {"value", store_.at(k)}});
            Json out = Json::object({{"found", false}, {"key", k}, {"known_keys", keys}});
            if (const auto close = closest(k, store_.keys())) out["did_you_mean"] = *close;
            return out;
        }
        if (action == "forget") {
            const bool existed = store_.erase(k);
            writes_.push_back({action, k, ""});
            return Json::object({{"ok", true}, {"key", k}, {"existed", existed}});
        }
        if (action == "list") return Json::object({{"keys", keys}});
        throw ToolError("tool_error", "kv_memory: unknown action " + repr(action));
    }
    /// The value of a key, or nothing.
    std::optional<std::string> get(const std::string& key) const {
        const std::lock_guard lock(mutex_);
        return store_.contains(key) ? std::optional(store_.at(key)) : std::nullopt;
    }
    /// The audit log: every change, in order.
    std::vector<Write> writes() const {
        const std::lock_guard lock(mutex_);
        return writes_;
    }

  private:
    mutable std::mutex mutex_;
    Dict<std::string, std::string> store_;
    std::vector<Write> writes_;
};

// ---------------------------------------------------------------- the registry: specs, validation, timeouts, faults

/// Asks a human: may this call go ahead?
using Confirm = std::function<bool(const std::string& tool, const Json& args)>;
/// Failures to inject, per tool, one for each of its next calls.
using Faults = std::map<std::string, std::deque<std::string>>;

/// Holds the tools of ONE agent session.
///
/// call() is the only way a tool runs. `faults` injects environment failures for evals, e.g.
/// {"search_docs": ["transient"]} makes the first search fail with a retryable 503, ["slow"] makes it exceed
/// its timeout.
class ToolRegistry {
  public:
    explicit ToolRegistry(const std::vector<Tool>& tools, Faults faults = {}, std::shared_ptr<Memory> memory = nullptr)
        : memory(std::move(memory)), faults_(std::move(faults)) {
        for (const Tool& t : tools) tools_[t.name] = t;
    }

    std::vector<Tool> tools() const { return tools_.values(); }
    std::vector<Json> specs() const {
        std::vector<Json> out;
        for (const auto& [name, tool] : tools_) out.push_back(tool.spec());
        return out;
    }
    const Tool* find(const std::string& name) const { return tools_.contains(name) ? &tools_.at(name) : nullptr; }
    const Tool& get(const std::string& name) const {
        if (const Tool* tool = find(name)) return *tool;
        std::vector<std::string> names = tools_.keys();
        const auto close = closest(name, names, 0.4);
        std::sort(names.begin(), names.end());
        throw ToolError("unknown_tool", "there is no tool named " + repr(name) +
                                            (close ? "; did you mean " + repr(*close) + "?" : ".") +
                                            " Available tools: " + repr(names) + ".");
    }

    /// Run one call. Never throws: whatever happens becomes a message for the model.
    ToolResult call(const std::string& name, Json args, bool validate = true, const Confirm& confirm = nullptr) {
        const double t0 = now();
        const auto ms = [&] { return (now() - t0) * 1e3; };
        try {
            const Tool& tool = validate ? get(name) : tools_.at(name);  // at() fails without an explanation, on purpose
            if (validate) args = validate_args(tool, args);
            if (confirm && args.is_object() && tool.is_mutating(args) && !confirm(name, args))
                throw ToolError(
                    "permission_denied",
                    f("the user declined {}({}). Do not retry this action; continue without it or ask the user.", name,
                      to_json(args)));
            const std::string fault = next_fault(name);
            if (fault == "transient")
                throw ToolError("transient", "503 Service Unavailable (temporary). Retry the same call.", true);
            const Json data = run(tool, args, fault == "slow" ? 1.5 * tool.timeout_s : 0);
            return {true, to_json(data), "", ms(), data};
        } catch (const ToolError& e) {
            return {false, error_payload(e.kind, e.what(), e.retryable), e.kind, ms(), {}};
        } catch (const std::exception& e) {  // a bug or bad input in a tool: report it, don't die
            return {false, error_payload("crash", e.what()), "crash", ms(), {}};
        }
    }

    std::shared_ptr<Memory> memory;

  private:
    struct Finished {
        Json result;
        std::exception_ptr error;  ///< what the tool threw instead, if it did
        double seconds = 0;
    };
    /// Run the tool in a thread of its own and wait for it, but not longer than its timeout.
    ///
    /// A thread cannot be killed. After a timeout it runs on, its result is thrown away, and the destructor
    /// of the registry waits for it. Real sandboxes run tools in a process or container they CAN kill.
    Json run(const Tool& tool, const Json& args, double delay) {
        const auto started = std::make_shared<std::promise<void>>();
        std::future<Finished> job = std::async(std::launch::async, [fn = tool.fn, args, started, delay]() -> Finished {
            const double t0 = now();
            started->set_value();
            if (delay > 0) std::this_thread::sleep_for(std::chrono::duration<double>(delay));
            Finished out;
            try {
                out.result = fn(args);
            } catch (...) {
                out.error = std::current_exception();
            }
            out.seconds = now() - t0;
            return out;
        });
        started->get_future().wait();  // the clock starts when the tool does, not while it waits for a free CPU
        if (job.wait_for(std::chrono::duration<double>(tool.timeout_s)) == std::future_status::ready) {
            const Finished out = job.get();
            if (out.seconds <= tool.timeout_s) {  // otherwise it was late, and so were we to notice
                if (out.error) std::rethrow_exception(out.error);
                return out.result;
            }
        } else {
            const std::lock_guard lock(mutex_);
            late_.push_back(std::move(job));
        }
        throw ToolError("timeout",
                        f("{} timed out after {:.2f}s; it may succeed if retried.", tool.name, tool.timeout_s), true);
    }
    std::string next_fault(const std::string& name) {
        const std::lock_guard lock(mutex_);
        const auto it = faults_.find(name);
        if (it == faults_.end() || it->second.empty()) return "";
        const std::string fault = it->second.front();
        it->second.pop_front();
        return fault;
    }

    Dict<std::string, Tool> tools_;
    Faults faults_;
    std::mutex mutex_;                         // independent calls run at the same time
    std::vector<std::future<Finished>> late_;  // calls that nobody waits for any more
};

/// The five tools of one session.
inline std::unique_ptr<ToolRegistry> make_registry(const std::vector<Doc>& extra_docs = {}, const Json& memory = {},
                                                   const Faults& faults = {}, double timeout_s = 1.0) {
    const auto object = [](std::initializer_list<Json::Member> m) { return Json::object(m); };
    const auto schema = [&](Json properties, Json required) {
        return object({{"type", "object"}, {"properties", std::move(properties)}, {"required", std::move(required)}});
    };
    const auto text = [&](const std::string& about) { return object({{"type", "string"}, {"description", about}}); };
    const auto index = docs_index(extra_docs);
    const auto store = std::make_shared<Memory>(memory);

    std::vector<Tool> tools = {
        {"calculator",
         "Evaluate an arithmetic expression exactly. Use for ANY arithmetic instead of doing it in your head. Supports "
         "+ - * / // % ** ( ), sqrt, log, exp, min, max, round, pi, e. "
         "No variables, no thousands separators.",
         schema(
             object({{"expression",
                      object({{"type", "string"}, {"maxLength", 200}, {"description", "e.g. '(107776 * 4) / 2'"}})}}),
             Json::array({"expression"})),
         [](const Json& a) {
             only(a, {"expression"});
             return calculator(a.at("expression").str());
         },
         object({{"expression", "17 * 23 + 4"}})},
        {"search_docs",
         "Keyword (BM25) search over the READMEs of this repo's modules (mlp, cnn, rnn, lstm, attention, transformer). "
         "Returns the top passages with their source section, and the "
         "query words that appear in no document. Use for facts and numbers stated in the docs.",
         schema(object({{"query", object({{"type", "string"},
                                          {"maxLength", 300},
                                          {"description", "a few specific keywords, e.g. 'mini-GPT parameters'"}})},
                        {"k", object({{"type", "integer"},
                                      {"minimum", 1},
                                      {"maximum", 5},
                                      {"default", 3},
                                      {"description", "number of passages"}})}}),
                Json::array({"query"})),
         [index](const Json& a) {
             only(a, {"query", "k"});
             return search_docs(*index, a.at("query").str(), a.get("k", 3).integer());
         },
         object({{"query", "KV cache memory per token"}, {"k", 3}})},
        {"read_file",
         f("Read a text file inside this repository (path relative to the repo root, e.g. 'transformer/README.md'). "
           "Returns line/char counts and up to {} characters. Cannot read outside "
           "the repo or hidden files.",
           READ_CAP),
         schema(object({{"path", text("e.g. 'mlp/README.md'")},
                        {"max_chars",
                         object({{"type", "integer"}, {"minimum", 1}, {"maximum", READ_CAP}, {"default", READ_CAP}})}}),
                Json::array({"path"})),
         [](const Json& a) {
             only(a, {"path", "max_chars"});
             return read_repo_file(a.at("path").str(), a.get("max_chars", READ_CAP).integer());
         },
         object({{"path", "mlp/README.md"}})},
        {"unit_convert",
         "Convert a value between units of length (m km cm mm mi ft in yd), mass (kg g lb oz), time (s ms min h day), "
         "data (B KB MB GB TB KiB MiB GiB) or temperature (C F K).",
         schema(object({{"value", object({{"type", "number"}, {"description", "the number to convert"}})},
                        {"from_unit", text("e.g. 'km'")},
                        {"to_unit", text("e.g. 'mi'")}}),
                Json::array({"value", "from_unit", "to_unit"})),
         [](const Json& a) {
             only(a, {"value", "from_unit", "to_unit"});
             return unit_convert(a.at("value").number(), a.at("from_unit").str(), a.at("to_unit").str());
         },
         object({{"value", 5}, {"from_unit", "km"}, {"to_unit", "mi"}})},
        {"kv_memory",
         "Long-term key-value memory for this user. action='remember' stores key=value (MUTATING: may need user "
         "confirmation), 'recall' fetches a key, 'list' shows keys, 'forget' deletes "
         "a key.",
         schema(object({{"action",
                         object({{"type", "string"}, {"enum", Json::array({"remember", "recall", "list", "forget"})}})},
                        {"key", text("e.g. 'favorite_optimizer'")},
                        {"value", text("only for remember")}}),
                Json::array({"action"})),
         [store](const Json& a) {
             only(a, {"action", "key", "value"});
             return store->call(a.at("action").str(), a.get("key", "").str(), a.get("value", "").str());
         },
         object({{"action", "recall"}, {"key", "favorite_optimizer"}}), SideEffect::mutating,
         [](const Json& a) { return a.get("action") == Json("remember") || a.get("action") == Json("forget"); }}};
    for (Tool& t : tools) t.timeout_s = timeout_s;
    return std::make_unique<ToolRegistry>(tools, faults, store);
}

}  // namespace agents
