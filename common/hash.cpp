#include "common/hash.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace lab {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

u32 be32(const unsigned char* p) { return u32(p[0]) << 24 | u32(p[1]) << 16 | u32(p[2]) << 8 | p[3]; }
u32 le32(const unsigned char* p) { return u32(p[3]) << 24 | u32(p[2]) << 16 | u32(p[1]) << 8 | p[0]; }
u64 be64(const unsigned char* p) { return u64(be32(p)) << 32 | be32(p + 4); }
u64 le64(const unsigned char* p) { return u64(le32(p + 4)) << 32 | le32(p); }

/// Merkle-Damgard padding: a 1 bit, zeros, then the message length in bits.
std::string pad(std::string_view data, std::size_t block, bool big_endian) {
    std::string m(data);
    const u64 bits = u64(data.size()) * 8;
    const std::size_t len_bytes = block == 128 ? 16 : 8;
    m += '\x80';
    while (m.size() % block != block - len_bytes) m += '\0';
    if (block == 128) m += std::string(8, '\0');
    m += big_endian ? be_bytes(bits, 8) : le_bytes(bits, 8);
    return m;
}

const unsigned char* bytes(const std::string& s) { return reinterpret_cast<const unsigned char*>(s.data()); }

constexpr std::array<u64, 80> K512 = {
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc, 0x3956c25bf348b538,
    0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118, 0xd807aa98a3030242, 0x12835b0145706fbe,
    0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2, 0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235,
    0xc19bf174cf692694, 0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5, 0x983e5152ee66dfab,
    0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4, 0xc6e00bf33da88fc2, 0xd5a79147930aa725,
    0x06ca6351e003826f, 0x142929670a0e6e70, 0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df, 0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30, 0xd192e819d6ef5218,
    0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8, 0x19a4c116b8d2d0c8, 0x1e376c085141ab53,
    0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8, 0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3, 0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b, 0xca273eceea26619c,
    0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178, 0x06f067aa72176fba, 0x0a637dc5a2c898a6,
    0x113f9804bef90dae, 0x1b710b35131c471b, 0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c, 0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817};

constexpr std::array<u64, 8> H512 = {0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b,
                                     0xa54ff53a5f1d36f1, 0x510e527fade682d1, 0x9b05688c2b3e6c1f,
                                     0x1f83d9abfb41bd6b, 0x5be0cd19137e2179};

}  // namespace

std::string md5(std::string_view data) {
    static const auto K = [] {
        std::array<u32, 64> k{};
        for (int i = 0; i < 64; ++i) k[i] = static_cast<u32>(std::floor(std::fabs(std::sin(i + 1.0)) * 4294967296.0));
        return k;
    }();
    static constexpr int R[4][4] = {{7, 12, 17, 22}, {5, 9, 14, 20}, {4, 11, 16, 23}, {6, 10, 15, 21}};
    u32 h[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
    const std::string m = pad(data, 64, false);
    for (std::size_t off = 0; off < m.size(); off += 64) {
        u32 a = h[0], b = h[1], c = h[2], d = h[3];
        for (int i = 0; i < 64; ++i) {
            u32 f;
            int g;
            if (i < 16) f = (b & c) | (~b & d), g = i;
            else if (i < 32) f = (d & b) | (~d & c), g = (5 * i + 1) % 16;
            else if (i < 48) f = b ^ c ^ d, g = (3 * i + 5) % 16;
            else f = c ^ (b | ~d), g = 7 * i % 16;
            const u32 x = a + f + K[i] + le32(bytes(m) + off + 4 * g);
            a = d, d = c, c = b;
            b += std::rotl(x, R[i / 16][i % 4]);
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d;
    }
    std::string out;
    for (const u32 v : h) out += le_bytes(v, 4);
    return out;
}

std::string sha1(std::string_view data) {
    u32 h[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};
    const std::string m = pad(data, 64, true);
    for (std::size_t off = 0; off < m.size(); off += 64) {
        u32 w[80];
        for (int i = 0; i < 16; ++i) w[i] = be32(bytes(m) + off + 4 * i);
        for (int i = 16; i < 80; ++i) w[i] = std::rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        u32 a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        for (int i = 0; i < 80; ++i) {
            u32 f, k;
            if (i < 20) f = (b & c) | (~b & d), k = 0x5A827999;
            else if (i < 40) f = b ^ c ^ d, k = 0x6ED9EBA1;
            else if (i < 60) f = (b & c) | (b & d) | (c & d), k = 0x8F1BBCDC;
            else f = b ^ c ^ d, k = 0xCA62C1D6;
            const u32 t = std::rotl(a, 5) + f + e + k + w[i];
            e = d, d = c, c = std::rotl(b, 30), b = a, a = t;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e;
    }
    std::string out;
    for (const u32 v : h) out += be_bytes(v, 4);
    return out;
}

std::string sha256(std::string_view data) {
    // SHA-256's constants are the top halves of SHA-512's first 64 (both are cube roots of primes).
    u32 h[8];
    for (int i = 0; i < 8; ++i) h[i] = static_cast<u32>(H512[i] >> 32);
    const std::string m = pad(data, 64, true);
    for (std::size_t off = 0; off < m.size(); off += 64) {
        u32 w[64];
        for (int i = 0; i < 16; ++i) w[i] = be32(bytes(m) + off + 4 * i);
        for (int i = 16; i < 64; ++i) {
            const u32 s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const u32 s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        u32 v[8];
        std::memcpy(v, h, sizeof v);
        for (int i = 0; i < 64; ++i) {
            const u32 s1 = std::rotr(v[4], 6) ^ std::rotr(v[4], 11) ^ std::rotr(v[4], 25);
            const u32 ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const u32 t1 = v[7] + s1 + ch + static_cast<u32>(K512[i] >> 32) + w[i];
            const u32 s0 = std::rotr(v[0], 2) ^ std::rotr(v[0], 13) ^ std::rotr(v[0], 22);
            const u32 maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            for (int k = 7; k > 0; --k) v[k] = v[k - 1];
            v[4] += t1;
            v[0] = t1 + s0 + maj;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    std::string out;
    for (const u32 v : h) out += be_bytes(v, 4);
    return out;
}

std::string sha512(std::string_view data) {
    std::array<u64, 8> h = H512;
    const std::string m = pad(data, 128, true);
    for (std::size_t off = 0; off < m.size(); off += 128) {
        u64 w[80];
        for (int i = 0; i < 16; ++i) w[i] = be64(bytes(m) + off + 8 * i);
        for (int i = 16; i < 80; ++i) {
            const u64 s0 = std::rotr(w[i - 15], 1) ^ std::rotr(w[i - 15], 8) ^ (w[i - 15] >> 7);
            const u64 s1 = std::rotr(w[i - 2], 19) ^ std::rotr(w[i - 2], 61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::array<u64, 8> v = h;
        for (int i = 0; i < 80; ++i) {
            const u64 s1 = std::rotr(v[4], 14) ^ std::rotr(v[4], 18) ^ std::rotr(v[4], 41);
            const u64 ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const u64 t1 = v[7] + s1 + ch + K512[i] + w[i];
            const u64 s0 = std::rotr(v[0], 28) ^ std::rotr(v[0], 34) ^ std::rotr(v[0], 39);
            const u64 maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            for (int k = 7; k > 0; --k) v[k] = v[k - 1];
            v[4] += t1;
            v[0] = t1 + s0 + maj;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    std::string out;
    for (const u64 v : h) out += be_bytes(v, 8);
    return out;
}

std::string blake2b(std::string_view data, std::size_t digest_size, std::string_view key, std::string_view salt,
                    std::string_view person) {
    if (digest_size < 1 || digest_size > 64 || key.size() > 64 || salt.size() > 16 || person.size() > 16)
        throw std::invalid_argument("blake2b: digest 1..64 bytes, key up to 64, salt and person up to 16");
    static constexpr unsigned char S[12][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};
    std::array<u64, 8> h = H512;
    h[0] ^= 0x01010000 ^ static_cast<u64>(key.size()) << 8 ^ digest_size;
    std::string sp(32, '\0');
    std::copy(salt.begin(), salt.end(), sp.begin());
    std::copy(person.begin(), person.end(), sp.begin() + 16);
    for (int i = 0; i < 4; ++i) h[4 + i] ^= le64(bytes(sp) + 8 * i);

    std::string m;
    if (!key.empty()) m = std::string(key) + std::string(128 - key.size(), '\0');
    m += data;
    const std::size_t total = m.size();
    if (m.empty() || m.size() % 128) m.resize((m.size() / 128 + 1) * 128, '\0');
    for (std::size_t off = 0; off < m.size(); off += 128) {
        const bool last = off + 128 == m.size();
        u64 w[16], v[16];
        for (int i = 0; i < 16; ++i) w[i] = le64(bytes(m) + off + 8 * i);
        for (int i = 0; i < 8; ++i) v[i] = h[i], v[i + 8] = H512[i];
        v[12] ^= last ? total : off + 128;
        if (last) v[14] = ~v[14];
        const auto g = [&](int a, int b, int c, int d, u64 x, u64 y) {
            v[a] += v[b] + x, v[d] = std::rotr(v[d] ^ v[a], 32);
            v[c] += v[d], v[b] = std::rotr(v[b] ^ v[c], 24);
            v[a] += v[b] + y, v[d] = std::rotr(v[d] ^ v[a], 16);
            v[c] += v[d], v[b] = std::rotr(v[b] ^ v[c], 63);
        };
        for (const auto& s : S) {
            for (int i = 0; i < 4; ++i) g(i, i + 4, i + 8, i + 12, w[s[2 * i]], w[s[2 * i + 1]]);
            for (int i = 0; i < 4; ++i)
                g(i, (i + 1) % 4 + 4, (i + 2) % 4 + 8, (i + 3) % 4 + 12, w[s[8 + 2 * i]], w[s[9 + 2 * i]]);
        }
        for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
    }
    std::string out;
    for (const u64 v : h) out += le_bytes(v, 8);
    return out.substr(0, digest_size);
}

std::string Hasher::hexdigest() const { return hex(digest()); }

std::string hmac(Hasher::Fn hash, std::string_view key, std::string_view message) {
    const std::size_t block = hash == static_cast<Hasher::Fn>(sha512) ? 128 : 64;
    std::string k(key.size() > block ? hash(key) : std::string(key));
    k.resize(block, '\0');
    std::string inner = k, outer = k;
    for (std::size_t i = 0; i < block; ++i) inner[i] ^= 0x36, outer[i] ^= 0x5c;
    return hash(outer + hash(inner + std::string(message)));
}

std::string pbkdf2(Hasher::Fn hash, std::string_view password, std::string_view salt, int iterations,
                   std::size_t length) {
    std::string out;
    for (u32 block = 1; out.size() < length; ++block) {
        std::string u = hmac(hash, password, std::string(salt) + be_bytes(block, 4)), t = u;
        for (int i = 1; i < iterations; ++i) {
            u = hmac(hash, password, u);
            for (std::size_t j = 0; j < t.size(); ++j) t[j] ^= u[j];
        }
        out += t;
    }
    return out.substr(0, length);
}

bool constant_time_equal(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

std::uint32_t crc32(std::string_view data, std::uint32_t crc) {
    static const auto table = [] {
        std::array<u32, 256> t{};
        for (u32 i = 0; i < 256; ++i) {
            u32 c = i;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    u32 c = ~crc;
    for (const char ch : data) c = table[(c ^ static_cast<unsigned char>(ch)) & 0xFF] ^ (c >> 8);
    return ~c;
}

std::uint32_t adler32(std::string_view data) {
    u32 a = 1, b = 0;
    for (const char ch : data) a = (a + static_cast<unsigned char>(ch)) % 65521, b = (b + a) % 65521;
    return b << 16 | a;
}

std::string hex(std::string_view bytes) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    for (const char ch : bytes) {
        const auto c = static_cast<unsigned char>(ch);
        out += digits[c >> 4];
        out += digits[c & 15];
    }
    return out;
}

std::string unhex(std::string_view text) {
    const auto val = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        throw std::invalid_argument("not a hex digit");
    };
    if (text.size() % 2) throw std::invalid_argument("odd number of hex digits");
    std::string out;
    for (std::size_t i = 0; i < text.size(); i += 2) out += static_cast<char>(val(text[i]) << 4 | val(text[i + 1]));
    return out;
}

namespace {
std::string alphabet(bool url) {
    return std::string("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") + (url ? "-_" : "+/");
}
}  // namespace

std::string base64(std::string_view s, bool url_safe) {
    const std::string abc = alphabet(url_safe);
    std::string out;
    for (std::size_t i = 0; i < s.size(); i += 3) {
        u32 v = 0;
        const std::size_t n = std::min<std::size_t>(3, s.size() - i);
        for (std::size_t k = 0; k < 3; ++k) v = v << 8 | (k < n ? static_cast<unsigned char>(s[i + k]) : 0);
        for (std::size_t k = 0; k < 4; ++k) out += k <= n ? abc[v >> (18 - 6 * k) & 63] : '=';
    }
    return out;
}

std::string unbase64(std::string_view s, bool url_safe) {
    const std::string abc = alphabet(url_safe);
    if (s.size() % 4) throw std::invalid_argument("base64: length is not a multiple of 4");
    while (!s.empty() && s.back() == '=') s.remove_suffix(1);
    std::string out;
    u32 v = 0;
    int bits = 0;
    for (const char c : s) {
        const std::size_t k = abc.find(c);
        if (k == std::string::npos) throw std::invalid_argument("base64: bad character");
        v = v << 6 | static_cast<u32>(k);
        if ((bits += 6) >= 8) out += static_cast<char>(v >> (bits -= 8) & 0xFF);
    }
    return out;
}

std::string be_bytes(std::uint64_t v, int width) {
    std::string s(static_cast<std::size_t>(width), '\0');
    for (int i = width - 1; i >= 0; --i, v >>= 8) s[i] = static_cast<char>(v & 0xFF);
    return s;
}
std::string le_bytes(std::uint64_t v, int width) {
    std::string s(static_cast<std::size_t>(width), '\0');
    for (int i = 0; i < width; ++i, v >>= 8) s[i] = static_cast<char>(v & 0xFF);
    return s;
}
std::uint64_t from_be(std::string_view b) {
    u64 v = 0;
    for (const char c : b) v = v << 8 | static_cast<unsigned char>(c);
    return v;
}
std::uint64_t from_le(std::string_view b) {
    u64 v = 0;
    for (std::size_t i = b.size(); i-- > 0;) v = v << 8 | static_cast<unsigned char>(b[i]);
    return v;
}

}  // namespace lab
