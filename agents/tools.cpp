/// A small demo of every tool of tools.hpp, and of the error messages a model gets to read.
///
///     ./run agents/tools
#include "agents/tools.hpp"

using namespace agents;

int main() {
    const auto registry = make_registry({}, Json::object({{"favorite optimizer", "AdamW"}}));
    Dict<std::string, std::string> classes;
    for (const Tool& t : registry->tools())
        classes[t.name] = t.side_effect == SideEffect::mutating ? "mutating" : "read_only";
    print("Side-effect classes: {} \n", classes);

    const std::vector<std::pair<std::string, Json>> cases = {
        {"calculator", Json::object({{"expression", "107776 * 4 / 2"}})},
        {"calculator", Json::object({{"expression", "__import__('os').system('ls')"}})},
        {"calculator", Json::object({{"expression", "9**9**9"}})},
        {"calculator", Json::object({{"expr", "2+2"}})},
        {"search_docs", Json::object({{"query", "KV cache memory LLaMA"}, {"k", 1}})},
        {"read_file", Json::object({{"path", "../../etc/passwd"}})},
        {"read_file", Json::object({{"path", ".gitignore"}})},
        {"read_file", Json::object({{"path", "mlp/README.md"}, {"max_chars", 80}})},
        {"unit_convert", Json::object({{"value", "5"}, {"from_unit", "kilometers"}, {"to_unit", "miles"}})},
        {"unit_convert", Json::object({{"value", "5 km"}, {"from_unit", "km"}, {"to_unit", "kg"}})},
        {"kv_memory", Json::object({{"action", "Recall"}, {"key", "my favorite optimizer"}})},
        {"calculater", Json::object({{"expression", "1+1"}})}};
    for (const auto& [name, args] : cases) {
        const ToolResult r = registry->call(name, args);
        print("{}({})\n  -> {} {}\n", name, to_json(args), r.ok ? "OK " : "ERR", utf8_prefix(r.content, 240));
    }
}
