#pragma once
/// @file
/// Start other programs, wait for them, and read what they print.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace lab {

struct RunResult {
    int exit_code = -1;
    std::string output;  ///< stdout and stderr together
    double seconds = 0;
};
/// Run a program to its end and capture its output. A program that does not finish within
/// `timeout` seconds is stopped and reported with exit code 124.
RunResult run_program(const std::vector<std::string>& command, const std::string& folder = "", double timeout = 3600,
                      const std::map<std::string, std::string>& env = {});

/// A program running in the background; its output goes where ours goes.
class Child {
  public:
    explicit Child(const std::vector<std::string>& command, const std::map<std::string, std::string>& env = {}, bool quiet = false);
    Child(Child&& o) noexcept : handle_(o.handle_) { o.handle_ = -1; }
    ~Child();
    Child(const Child&) = delete;
    int wait();
    void stop();   ///< ask it to end (SIGTERM on Linux and macOS) and wait for it
    void kill();   ///< end it at once, like a power cut: it cannot clean up

  private:
    std::intptr_t handle_ = -1;
};

/// Path of the program that is running now (to start more copies of itself).
std::string self_path();

}  // namespace lab
