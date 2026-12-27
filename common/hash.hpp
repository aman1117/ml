#pragma once
/// @file
/// Hash functions, message authentication, checksums and byte encodings, written from their
/// specifications: MD5 (RFC 1321), SHA-1/256/512 (FIPS 180-4), BLAKE2b (RFC 7693), HMAC (RFC 2104),
/// PBKDF2 (RFC 8018), CRC-32 (the reflected polynomial 0xEDB88320 of zlib, PNG and Ethernet).
///
/// A digest is returned as raw bytes in a std::string; hex() makes it printable. For learning and
/// simulation only: production cryptography belongs in an audited library.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace lab {

std::string md5(std::string_view data);
std::string sha1(std::string_view data);
std::string sha256(std::string_view data);
std::string sha512(std::string_view data);
/// BLAKE2b with a digest of 1 to 64 bytes and an optional key of up to 64 bytes.
std::string blake2b(std::string_view data, std::size_t digest_size = 64, std::string_view key = "",
                    std::string_view salt = "", std::string_view person = "");

/// Feed a hash piece by piece: Hasher h(sha256); h.update(a); h.update(b); h.hexdigest().
class Hasher {
  public:
    using Fn = std::string (*)(std::string_view);
    explicit Hasher(Fn fn, std::string_view first = "") : fn_(fn), buf_(first) {}
    Hasher& update(std::string_view data) {
        buf_ += data;
        return *this;
    }
    std::string digest() const { return fn_(buf_); }
    std::string hexdigest() const;

  private:
    Fn fn_;
    std::string buf_;
};

/// HMAC over any of the hashes above: hmac(sha256, key, message).
std::string hmac(Hasher::Fn hash, std::string_view key, std::string_view message);
std::string pbkdf2(Hasher::Fn hash, std::string_view password, std::string_view salt, int iterations,
                   std::size_t length);
/// Compare without stopping at the first difference, so timing reveals nothing.
bool constant_time_equal(std::string_view a, std::string_view b);

std::uint32_t crc32(std::string_view data, std::uint32_t crc = 0);
std::uint32_t adler32(std::string_view data);

std::string hex(std::string_view bytes);
std::string unhex(std::string_view text);
std::string base64(std::string_view bytes, bool url_safe = false);
/// Throws std::invalid_argument on characters outside the alphabet or wrong padding.
std::string unbase64(std::string_view text, bool url_safe = false);

/// Bytes of an unsigned integer, and back. `width` is the number of bytes.
std::string be_bytes(std::uint64_t v, int width);
std::string le_bytes(std::uint64_t v, int width);
std::uint64_t from_be(std::string_view bytes);
std::uint64_t from_le(std::string_view bytes);

}  // namespace lab
