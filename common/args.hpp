#pragma once
/// @file
/// Command-line options. Declare each option once, where its value is used, then call done():
///
///     Args args(argc, argv, "Train the MLP on spirals.");
///     const int epochs = args.integer("--epochs", 300, "passes over the data");
///     const double lr = args.real("--lr", 0.5, "learning rate");
///     const bool quiet = args.flag("--quiet", "print less");
///     args.done();   // handles --help, and stops on an unknown option

#include <string>
#include <vector>

#include "common/fmt.hpp"

namespace lab {

class Args {
  public:
    Args(int argc, char** argv, std::string about);

    bool flag(const std::string& name, const std::string& help = "");
    i64 integer(const std::string& name, i64 fallback, const std::string& help = "");
    double real(const std::string& name, double fallback, const std::string& help = "");
    std::string str(const std::string& name, const std::string& fallback, const std::string& help = "");
    /// One of a fixed set of values.
    std::string choice(const std::string& name, const std::string& fallback, const std::vector<std::string>& allowed,
                       const std::string& help = "");
    /// Any number of values after the option: --hidden 64 64 (or none).
    std::vector<i64> integers(const std::string& name, const std::vector<i64>& fallback, const std::string& help = "");
    std::vector<double> reals(const std::string& name, const std::vector<double>& fallback, const std::string& help = "");
    /// Words that belong to no option, in order. Call after the options are declared.
    std::vector<std::string> positional(const std::string& name = "args", const std::string& help = "");
    /// Was this option given on the command line?
    bool given(const std::string& name) const;

    /// Print the help and exit on --help; stop with exit code 2 on anything not declared.
    void done();

  private:
    [[noreturn]] void fail(const std::string& why) const;
    int find(const std::string& name);
    std::string value_of(const std::string& name, const std::string& fallback, const std::string& help);
    std::vector<std::string> values_of(const std::string& name, bool& present);

    std::string program_, about_, usage_;
    std::vector<std::string> words_;
    std::vector<bool> used_;
};

}  // namespace lab
