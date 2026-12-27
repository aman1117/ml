#include "common/args.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>

#include "common/text.hpp"

namespace lab {
namespace {
bool is_option(const std::string& w) {  // "-3" and "-.5" are numbers, not options
    return w.size() > 1 && w[0] == '-' && !(std::isdigit(static_cast<unsigned char>(w[1])) || w[1] == '.');
}
}  // namespace

Args::Args(int argc, char** argv, std::string about) : about_(std::move(about)) {
    program_ = argc ? std::filesystem::path(argv[0]).filename().string() : "program";
    for (int i = 1; i < argc; ++i) {
        const std::string w = argv[i];
        const auto eq = w.find('=');
        if (w.starts_with("--") && eq != std::string::npos) {  // --lr=0.1 is --lr 0.1
            words_.push_back(w.substr(0, eq));
            words_.push_back(w.substr(eq + 1));
        } else {
            words_.push_back(w);
        }
    }
    used_.assign(words_.size(), false);
}

void Args::fail(const std::string& why) const {
    eprint("{}: {}\ntry {} --help", program_, why, program_);
    std::exit(2);
}

int Args::find(const std::string& name) {
    for (std::size_t i = 0; i < words_.size(); ++i)
        if (words_[i] == name && !used_[i]) {
            used_[i] = true;
            return static_cast<int>(i);
        }
    return -1;
}

bool Args::given(const std::string& name) const { return std::find(words_.begin(), words_.end(), name) != words_.end(); }

bool Args::flag(const std::string& name, const std::string& help) {
    usage_ += f("  {:<24} {}\n", name, help);
    return find(name) >= 0;
}

std::string Args::value_of(const std::string& name, const std::string& fallback, const std::string& help) {
    usage_ += f("  {:<24} {}\n", name + " VALUE", help + (fallback.empty() ? "" : (help.empty() ? "" : " ") + ("(default " + fallback + ")")));
    const int i = find(name);
    if (i < 0) return fallback;
    if (i + 1 >= static_cast<int>(words_.size()) || is_option(words_[i + 1])) fail(name + " needs a value");
    used_[i + 1] = true;
    return words_[i + 1];
}

i64 Args::integer(const std::string& name, i64 fallback, const std::string& help) {
    const std::string s = value_of(name, std::to_string(fallback), help);
    i64 v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size()) fail(name + " needs an integer, got '" + s + "'");
    return v;
}
double Args::real(const std::string& name, double fallback, const std::string& help) {
    const std::string s = value_of(name, repr(fallback), help);
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (s.empty() || *end || (!std::isfinite(v) && std::isfinite(fallback))) fail(name + " needs a number, got '" + s + "'");
    return v;
}
std::string Args::str(const std::string& name, const std::string& fallback, const std::string& help) {
    return value_of(name, fallback, help);
}
std::string Args::choice(const std::string& name, const std::string& fallback, const std::vector<std::string>& allowed,
                         const std::string& help) {
    const std::string v = value_of(name, fallback, (help.empty() ? "" : help + ", ") + "one of " + join(allowed, ", "));
    if (std::find(allowed.begin(), allowed.end(), v) == allowed.end()) fail(name + " must be one of " + join(allowed, ", "));
    return v;
}

std::vector<std::string> Args::values_of(const std::string& name, bool& present) {
    std::vector<std::string> out;
    const int i = find(name);
    present = i >= 0;
    for (int k = i + 1; present && k < static_cast<int>(words_.size()) && !is_option(words_[k]); ++k) {
        used_[k] = true;
        for (const std::string& part : split(words_[k], ","))
            if (!part.empty()) out.push_back(part);
    }
    return out;
}
std::vector<i64> Args::integers(const std::string& name, const std::vector<i64>& fallback, const std::string& help) {
    usage_ += f("  {:<24} {} (default {})\n", name + " N ...", help, repr(fallback));
    bool present;
    const auto words = values_of(name, present);
    if (!present) return fallback;
    std::vector<i64> v;
    for (const std::string& s : words) {
        char* end = nullptr;
        v.push_back(std::strtoll(s.c_str(), &end, 10));
        if (*end) fail(name + " needs integers, got '" + s + "'");
    }
    return v;
}
std::vector<double> Args::reals(const std::string& name, const std::vector<double>& fallback, const std::string& help) {
    usage_ += f("  {:<24} {} (default {})\n", name + " X ...", help, repr(fallback));
    bool present;
    const auto words = values_of(name, present);
    if (!present) return fallback;
    std::vector<double> v;
    for (const std::string& s : words) {
        char* end = nullptr;
        v.push_back(std::strtod(s.c_str(), &end));
        if (*end || !std::isfinite(v.back())) fail(name + " needs numbers, got '" + s + "'");
    }
    return v;
}

std::vector<std::string> Args::positional(const std::string& name, const std::string& help) {
    usage_ += f("  {:<24} {}\n", name, help);
    std::vector<std::string> out;
    for (std::size_t i = 0; i < words_.size(); ++i)
        if (!used_[i] && !is_option(words_[i])) used_[i] = true, out.push_back(words_[i]);
    return out;
}

void Args::done() {
    for (const std::string& w : words_)
        if (w == "--help" || w == "-h") {
            print("{}\n\nusage: {} [options]\n{}", about_, program_, usage_);
            std::exit(0);
        }
    for (std::size_t i = 0; i < words_.size(); ++i)
        if (!used_[i]) fail("unknown argument '" + words_[i] + "'");
}

}  // namespace lab
