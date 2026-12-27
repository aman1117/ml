#pragma once
/// @file
/// Dict: a hash map that remembers insertion order, so simulations iterate the same way on every
/// machine (std::unordered_map's order is unspecified and differs between standard libraries).
/// Lookup, insertion and removal are O(1) on average.

#include <algorithm>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <list>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/fmt.hpp"

namespace lab {

/// Hash for keys the standard library does not cover: pairs, tuples and vectors.
struct KeyHash {
    static std::size_t mix(std::size_t h, std::size_t v) { return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)); }
    template <class T> std::size_t operator()(const T& v) const { return std::hash<T>{}(v); }
    template <class A, class B> std::size_t operator()(const std::pair<A, B>& p) const {
        return mix((*this)(p.first), (*this)(p.second));
    }
    template <class... T> std::size_t operator()(const std::tuple<T...>& t) const {
        std::size_t h = 0;
        std::apply([&](const auto&... e) { ((h = mix(h, (*this)(e))), ...); }, t);
        return h;
    }
    template <class T> std::size_t operator()(const std::vector<T>& v) const {
        std::size_t h = v.size();
        for (const T& e : v) h = mix(h, (*this)(e));
        return h;
    }
};

template <class K, class V> class Dict {
  public:
    using Item = std::pair<const K, V>;
    using iterator = typename std::list<Item>::iterator;
    using const_iterator = typename std::list<Item>::const_iterator;

    Dict() = default;
    Dict(std::initializer_list<Item> items) {
        for (const Item& i : items) (*this)[i.first] = i.second;
    }
    Dict(const Dict& o) {
        for (const Item& i : o.items_) (*this)[i.first] = i.second;
    }
    Dict(Dict&& o) noexcept = default;
    Dict& operator=(Dict o) {
        items_.swap(o.items_);
        at_.swap(o.at_);
        return *this;
    }

    /// The value for k, created (at the end) if missing.
    V& operator[](const K& k) {
        if (const auto it = at_.find(k); it != at_.end()) return it->second->second;
        items_.emplace_back(k, V{});
        at_.emplace(k, std::prev(items_.end()));
        return items_.back().second;
    }
    V& at(const K& k) {
        const auto it = at_.find(k);
        if (it == at_.end()) throw std::out_of_range("Dict: no key " + repr(k));
        return it->second->second;
    }
    const V& at(const K& k) const { return const_cast<Dict*>(this)->at(k); }
    /// The value for k, or `other` if missing.
    V get(const K& k, V other = V{}) const {
        const auto it = at_.find(k);
        return it == at_.end() ? other : it->second->second;
    }
    bool contains(const K& k) const { return at_.count(k) != 0; }
    iterator find(const K& k) {
        const auto it = at_.find(k);
        return it == at_.end() ? items_.end() : it->second;
    }
    const_iterator find(const K& k) const {
        const auto it = at_.find(k);
        return it == at_.end() ? items_.end() : const_iterator(it->second);
    }
    bool erase(const K& k) {
        const auto it = at_.find(k);
        if (it == at_.end()) return false;
        items_.erase(it->second);
        at_.erase(it);
        return true;
    }
    iterator erase(iterator it) {
        at_.erase(it->first);
        return items_.erase(it);
    }
    /// Remove and return the value for k.
    V pop(const K& k) {
        V v = std::move(at(k));
        erase(k);
        return v;
    }
    /// Remove and return the oldest item.
    std::pair<K, V> pop_front() {
        if (items_.empty()) throw std::out_of_range("Dict: pop from an empty dict");
        std::pair<K, V> r(items_.front().first, std::move(items_.front().second));
        erase(items_.begin());
        return r;
    }
    std::pair<K, V> pop_back() {
        if (items_.empty()) throw std::out_of_range("Dict: pop from an empty dict");
        std::pair<K, V> r(items_.back().first, std::move(items_.back().second));
        erase(std::prev(items_.end()));
        return r;
    }
    /// Make k the newest (or oldest) item: the whole of an LRU policy.
    void move_to_end(const K& k, bool last = true) {
        const auto it = at_.find(k);
        if (it == at_.end()) throw std::out_of_range("Dict: no key " + repr(k));
        items_.splice(last ? items_.end() : items_.begin(), items_, it->second);
    }
    void clear() {
        items_.clear();
        at_.clear();
    }

    std::size_t size() const { return items_.size(); }
    bool empty() const { return items_.empty(); }
    iterator begin() { return items_.begin(); }
    iterator end() { return items_.end(); }
    const_iterator begin() const { return items_.begin(); }
    const_iterator end() const { return items_.end(); }
    Item& front() { return items_.front(); }
    Item& back() { return items_.back(); }
    const Item& front() const { return items_.front(); }
    const Item& back() const { return items_.back(); }

    std::vector<K> keys() const {
        std::vector<K> v;
        for (const Item& i : items_) v.push_back(i.first);
        return v;
    }
    std::vector<V> values() const {
        std::vector<V> v;
        for (const Item& i : items_) v.push_back(i.second);
        return v;
    }
    friend bool operator==(const Dict& a, const Dict& b) {
        if (a.size() != b.size()) return false;
        for (const Item& i : a.items_) {
            const auto it = b.at_.find(i.first);
            if (it == b.at_.end() || !(it->second->second == i.second)) return false;
        }
        return true;
    }

  private:
    std::list<Item> items_;
    std::unordered_map<K, iterator, KeyHash> at_;
};

template <class K, class V> std::string repr(const Dict<K, V>& d) {
    std::string s = "{";
    for (const auto& [k, v] : d) s += (s.size() > 1 ? ", " : "") + repr(k) + ": " + repr(v);
    return s + "}";
}

/// Counts of each value, most common first (ties keep first-seen order).
template <class C> auto tally(const C& items) {
    Dict<std::decay_t<decltype(*std::begin(items))>, i64> d;
    for (const auto& x : items) ++d[x];
    return d;
}
template <class K, class V> std::vector<std::pair<K, V>> most_common(const Dict<K, V>& d, std::size_t n = SIZE_MAX) {
    std::vector<std::pair<K, V>> v(d.begin(), d.end());
    std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    if (v.size() > n) v.resize(n);
    return v;
}

}  // namespace lab
