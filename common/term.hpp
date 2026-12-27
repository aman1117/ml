#pragma once
/// @file
/// Terminal helpers for the step-by-step visuals: colours that switch off when the output is not
/// a terminal, a pause between steps, and small text charts.

#include <string>
#include <string_view>
#include <vector>

namespace lab {

bool stdout_is_terminal();
bool stdin_is_terminal();
/// Force colours on or off (default: on exactly when stdout is a terminal).
void use_color(bool on);

std::string cyan(std::string_view s);
std::string yellow(std::string_view s);
std::string green(std::string_view s);
std::string red(std::string_view s);
std::string magenta(std::string_view s);
std::string blue(std::string_view s);
std::string bold(std::string_view s);
std::string dim(std::string_view s);
/// Any SGR code: ansi("7", text) is reverse video.
std::string ansi(std::string_view code, std::string_view s);

/// Wait for Enter between steps. Returns at once when stdin is not a terminal, or after no_pause().
void pause(std::string_view prompt = "   [Enter] for the next step ");
void no_pause();

/// One block character per value, scaled between lo and hi (default: the data's own range).
std::string sparkline(const std::vector<double>& v);
std::string sparkline(const std::vector<double>& v, double lo, double hi);
/// A horizontal bar of `value` out of `full`, `width` characters long.
std::string bar(double value, double full, int width, std::string_view fill = "█", std::string_view rest = "");

}  // namespace lab
