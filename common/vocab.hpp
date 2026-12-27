#pragma once
/// @file
/// The smallest tokenizer: every character is a token, and its id is its place in the alphabet.
///
///     const Vocab vocab(text);                       // the characters of a text, each once, sorted
///     std::vector<i64> ids = vocab.encode("The sea");
///     std::string back = vocab.decode(ids);          // "The sea"

#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/fmt.hpp"
#include "common/text.hpp"

namespace lab {

class Vocab {
  public:
    Vocab() = default;
    explicit Vocab(const std::string& text) {
        const std::vector<std::string> all = utf8_chars(text);
        const std::set<std::string> unique(all.begin(), all.end());
        *this = Vocab(std::vector<std::string>(unique.begin(), unique.end()));
    }
    /// Characters in a fixed order: the i-th one gets id i.
    explicit Vocab(std::vector<std::string> chars) : chars(std::move(chars)) {
        for (std::size_t i = 0; i < this->chars.size(); ++i) id_[this->chars[i]] = static_cast<i64>(i);
    }

    i64 size() const { return static_cast<i64>(chars.size()); }
    bool contains(const std::string& c) const { return id_.contains(c); }
    i64 id(const std::string& c) const { return id_.at(c); }
    const std::string& operator[](i64 i) const { return chars[static_cast<std::size_t>(i)]; }

    /// One id per character. Characters outside the vocabulary are skipped, and listed in
    /// `unknown` (each once, sorted) if it is given.
    std::vector<i64> encode(const std::string& s, std::vector<std::string>* unknown = nullptr) const {
        std::vector<i64> ids;
        std::set<std::string> skipped;
        for (const std::string& c : utf8_chars(s)) {
            const auto it = id_.find(c);
            if (it != id_.end()) ids.push_back(it->second);
            else skipped.insert(c);
        }
        if (unknown) unknown->assign(skipped.begin(), skipped.end());
        return ids;
    }
    std::string decode(const std::vector<i64>& ids) const {
        std::string s;
        for (const i64 i : ids) s += (*this)[i];
        return s;
    }
    friend bool operator==(const Vocab& a, const Vocab& b) { return a.chars == b.chars; }

    std::vector<std::string> chars;

  private:
    std::unordered_map<std::string, i64> id_;
};

}  // namespace lab
