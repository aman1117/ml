#pragma once
/// @file
/// The skeleton of every *_check program: one OK/FAIL line per property, a summary, and an exit
/// code that is non-zero if anything failed.
///
///     Checks checks("Estimation");
///     checks.section("1. M/M/1");
///     checks.report("mean wait matches the formula", ok, f("{:.3f} vs {:.3f}", sim, exact));
///     return checks.finish();      // prints "Estimation check PASSED"

#include <chrono>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "common/fmt.hpp"
#include "common/worse.hpp"

namespace lab {

class Checks {
  public:
    explicit Checks(std::string title) : title_(std::move(title)), start_(std::chrono::steady_clock::now()) {}

    void section(std::string_view name) { print("\n{}", name); }
    bool report(std::string_view name, bool ok, std::string_view detail = "") {
        ++n_;
        if (!ok) failed_.emplace_back(name);
        print("  {} {}{}", ok ? "OK  " : "FAIL", name, detail.empty() ? "" : "  (" + std::string(detail) + ")");
        std::fflush(stdout);  // so that the last line survives a crash
        return ok;
    }
    int count() const { return n_; }
    bool ok() const { return failed_.empty() && n_ > 0; }

    /// Print the summary; returns the process exit code.
    int finish() const {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
        print("\n{} checks in {:.1f} s", n_, s);
        for (const std::string& f : failed_) print("  failed: {}", f);
        print("{} check {}", title_, ok() ? "PASSED" : "FAILED");
        return ok() ? 0 : 1;
    }

  private:
    std::string title_;
    std::chrono::steady_clock::time_point start_;
    int n_ = 0;
    std::vector<std::string> failed_;
};

/// Seconds since the program started, for timing sections.
inline double now() {
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace lab
