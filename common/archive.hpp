#pragma once
/// @file
/// Archive: named arrays and texts in one file, for saving trained models and results.
///
///     Archive a;
///     a.put("W0", W);  a.put_text("activation", "relu");  a.save("mlp/model.bin");
///     const Archive b = Archive::load("mlp/model.bin");   auto W = b.get<double>("W0");

#include <string>

#include "common/dict.hpp"
#include "common/nd.hpp"

namespace lab {

class Archive {
  public:
    template <class T> void put(const std::string& name, const Array<T>& a) {
        static_assert(std::is_same_v<T, double> || std::is_same_v<T, float> || std::is_same_v<T, i64> || std::is_same_v<T, u8>);
        const auto* p = reinterpret_cast<const char*>(a.data());
        items_[name] = {code<T>(), a.shape(), std::string(p, static_cast<std::size_t>(a.size()) * sizeof(T))};
    }
    template <class T> void put(const std::string& name, const std::vector<T>& v) { put(name, Array<T>::from(v)); }
    void put(const std::string& name, double x) { put(name, ArrD(Shape{}, x)); }
    void put_text(const std::string& name, const std::string& text) { items_[name] = {'t', {static_cast<i64>(text.size())}, text}; }

    /// The array, converted to T if it was stored in another numeric type.
    template <class T> Array<T> get(const std::string& name) const {
        const Entry& e = items_.at(name);
        switch (e.type) {
            case 'd': return raw<double>(e).template as<T>();
            case 'f': return raw<float>(e).template as<T>();
            case 'i': return raw<i64>(e).template as<T>();
            case 'u': return raw<u8>(e).template as<T>();
            default: throw std::runtime_error("archive: '" + name + "' is text");
        }
    }
    double number(const std::string& name) const { return get<double>(name)[0]; }
    std::string text(const std::string& name) const { return items_.at(name).bytes; }
    bool contains(const std::string& name) const { return items_.contains(name); }
    std::vector<std::string> names() const { return items_.keys(); }

    void save(const std::string& path) const;
    static Archive load(const std::string& path);

  private:
    struct Entry {
        char type = 0;
        Shape shape;
        std::string bytes;
        friend bool operator==(const Entry&, const Entry&) = default;
    };
    template <class T> static constexpr char code() {
        return std::is_same_v<T, double> ? 'd' : std::is_same_v<T, float> ? 'f' : std::is_same_v<T, i64> ? 'i' : 'u';
    }
    template <class T> static Array<T> raw(const Entry& e) {
        Array<T> a(e.shape);
        std::copy(e.bytes.begin(), e.bytes.end(), reinterpret_cast<char*>(a.data()));
        return a;
    }
    Dict<std::string, Entry> items_;
};

}  // namespace lab
