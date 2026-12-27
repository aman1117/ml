#pragma once
/// @file
/// parallel_for: run a loop on all cores. Results never depend on the number of threads, because
/// callers only split work whose pieces are independent (each output cell is written by one piece).

#include <cstdint>
#include <functional>

namespace lab {

/// Threads used by parallel_for (default: all cores).
int num_threads();
void set_num_threads(int n);

/// Call body(begin, end) on disjoint pieces that cover [0, n). Runs inline when n <= grain, when
/// only one thread is allowed, or when already inside a parallel_for.
void parallel_for(std::int64_t n, std::int64_t grain, const std::function<void(std::int64_t, std::int64_t)>& body);

}  // namespace lab
