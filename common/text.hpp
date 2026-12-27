#pragma once
/// @file
/// Strings and UTF-8. A std::string here always holds UTF-8 bytes; the utf8_* functions work on
/// characters (code points), which is what "length" and "column width" mean to a reader.

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace lab {

/// Number of bytes of the character starting at byte i (1 to 4).
std::size_t utf8_char_len(std::string_view s, std::size_t i);
/// Is this well-formed UTF-8 (no cut or stray bytes, no overlong forms, no surrogates)?
bool utf8_valid(std::string_view s);
/// Number of characters.
std::size_t utf8_len(std::string_view s);
/// The first n characters.
std::string utf8_prefix(std::string_view s, std::size_t n);
/// Characters [from, to) of s (clamped to its length).
std::string utf8_sub(std::string_view s, std::size_t from, std::size_t to = std::string::npos);
/// One string per character.
std::vector<std::string> utf8_chars(std::string_view s);
std::u32string utf8_decode(std::string_view s);
std::string utf8_encode(char32_t c);
std::string utf8_encode(std::u32string_view s);

/// Split on a separator; split("a,,b", ",") == {"a", "", "b"}.
std::vector<std::string> split(std::string_view s, std::string_view sep);
/// Split on runs of whitespace, ignoring leading and trailing whitespace.
std::vector<std::string> split(std::string_view s);
/// Lines without their "\n" (a final newline does not create an empty last line).
std::vector<std::string> split_lines(std::string_view s);
std::string join(const std::vector<std::string>& parts, std::string_view sep);

std::string strip(std::string_view s, std::string_view chars = " \t\n\r\f\v");
std::string lstrip(std::string_view s, std::string_view chars = " \t\n\r\f\v");
std::string rstrip(std::string_view s, std::string_view chars = " \t\n\r\f\v");
std::string lower(std::string_view s);  ///< ASCII only
std::string upper(std::string_view s);  ///< ASCII only
std::string replace_all(std::string s, std::string_view from, std::string_view to);
bool contains(std::string_view s, std::string_view part);
/// How often `part` occurs, without overlaps.
std::size_t count_of(std::string_view s, std::string_view part);

/// "ab" * 3 == "ababab"; n <= 0 gives "".
std::string repeat(std::string_view s, long long n);
/// Pad to a width counted in characters.
std::string ljust(std::string_view s, std::size_t width, char fill = ' ');
std::string rjust(std::string_view s, std::size_t width, char fill = ' ');
std::string center(std::string_view s, std::size_t width, char fill = ' ');
/// Break a paragraph into lines of at most `width` characters.
std::vector<std::string> wrap(std::string_view s, std::size_t width);

/// Whole-file IO. Reading a missing file throws std::runtime_error with the path in the message.
std::string read_file(const std::string& path);
void write_file(const std::string& path, std::string_view text);
void append_file(const std::string& path, std::string_view text);
bool file_exists(const std::string& path);
/// Absolute path of a file in this repository: repo_path("rnn/input.txt"). Works from any folder.
std::string repo_path(const std::string& relative = "");
/// The path as written from the repository root, for messages.
std::string shown_path(const std::string& path);

}  // namespace lab
