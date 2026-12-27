#include "common/archive.hpp"

#include "common/hash.hpp"
#include "common/text.hpp"

namespace lab {
namespace {
constexpr std::string_view magic = "LAB-ARCHIVE-1\n";
}

void Archive::save(const std::string& path) const {
    std::string out(magic);
    const auto num = [&](u64 v) { out += le_bytes(v, 8); };
    num(items_.size());
    for (const auto& [name, e] : items_) {
        num(name.size());
        out += name;
        out += e.type;
        num(e.shape.size());
        for (const i64 d : e.shape) num(static_cast<u64>(d));
        num(e.bytes.size());
        out += e.bytes;
    }
    write_file(path, out);
}

Archive Archive::load(const std::string& path) {
    const std::string s = read_file(path);
    std::size_t i = magic.size();
    if (s.compare(0, i, magic) != 0) throw std::runtime_error(path + " is not an archive");
    const auto bytes = [&](std::size_t n) {
        if (i + n > s.size()) throw std::runtime_error(path + " is truncated");
        i += n;
        return s.substr(i - n, n);
    };
    const auto num = [&] { return from_le(bytes(8)); };
    Archive a;
    for (u64 k = num(); k > 0; --k) {
        const std::string name = bytes(num());
        Entry e;
        e.type = bytes(1)[0];
        for (u64 d = num(); d > 0; --d) e.shape.push_back(static_cast<i64>(num()));
        e.bytes = bytes(num());
        a.items_[name] = e;
    }
    return a;
}

}  // namespace lab
