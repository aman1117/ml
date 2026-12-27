#include "common/term.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

#include "common/fmt.hpp"
#include "common/text.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#define LAB_ISATTY(f) _isatty(_fileno(f))
#else
#include <unistd.h>
#define LAB_ISATTY(f) isatty(fileno(f))
#endif

namespace lab {
namespace {

bool pauses = true;

int detect_color() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (GetConsoleMode(h, &mode)) SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
#endif
    return stdout_is_terminal() && std::getenv("NO_COLOR") == nullptr;
}
bool& color_on() {
    static bool on = detect_color();
    return on;
}

/// On Windows the console needs UTF-8 switched on before the first character is printed.
[[maybe_unused]] const bool console_ready = color_on();

}  // namespace

bool stdout_is_terminal() { return LAB_ISATTY(stdout) != 0; }
bool stdin_is_terminal() { return LAB_ISATTY(stdin) != 0; }
void use_color(bool on) { color_on() = on; }

std::string ansi(std::string_view code, std::string_view s) {
    if (!color_on()) return std::string(s);
    return "\033[" + std::string(code) + "m" + std::string(s) + "\033[0m";
}
std::string cyan(std::string_view s) { return ansi("96", s); }
std::string yellow(std::string_view s) { return ansi("93", s); }
std::string green(std::string_view s) { return ansi("92", s); }
std::string red(std::string_view s) { return ansi("91", s); }
std::string magenta(std::string_view s) { return ansi("95", s); }
std::string blue(std::string_view s) { return ansi("94", s); }
std::string bold(std::string_view s) { return ansi("1", s); }
std::string dim(std::string_view s) { return ansi("2", s); }

void no_pause() { pauses = false; }
void pause(std::string_view prompt) {
    if (!pauses || !stdin_is_terminal()) return;
    write_out(dim(prompt));
    std::fflush(stdout);
    std::string line;
    if (!std::getline(std::cin, line)) pauses = false;
}

std::string sparkline(const std::vector<double>& v) {
    if (v.empty()) return "";
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    return sparkline(v, *lo, *hi);
}
std::string sparkline(const std::vector<double>& v, double lo, double hi) {
    static const std::vector<std::string> blocks = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    std::string s;
    for (const double x : v) {
        const double t = hi > lo ? (x - lo) / (hi - lo) : 0.5;
        s += blocks[static_cast<std::size_t>(std::clamp(static_cast<int>(t * 8), 0, 7))];
    }
    return s;
}

std::string bar(double value, double full, int width, std::string_view fill, std::string_view rest) {
    const int n = full > 0 ? std::clamp(static_cast<int>(std::lround(value / full * width)), 0, width) : 0;
    return repeat(fill, n) + repeat(rest, width - n);
}

}  // namespace lab
