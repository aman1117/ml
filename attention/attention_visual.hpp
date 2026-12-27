#pragma once
/// @file
/// A hand-made attention lookup with 4-number vectors you can read. attention_visual.cpp walks
/// through it step by step, make_figures.cpp draws it.
///
/// The decoder of a date translator has read "wed 3 march 2021" and is about to write one part of
/// the date. It asks a question (the query), every input token offers a label (its key) and some
/// content (its value). Real models learn their 64..12288-number vectors; these 4 are hand-made, so
/// each number has a meaning.

#include <string>
#include <vector>

#include "common/nd.hpp"

namespace attention::by_hand {

using namespace lab;

inline const std::vector<std::string> TOKENS = {"wed", "3", "march", "2021"};
inline const std::vector<std::string> KEY_FEATURES = {"weekday?", "day?", "month?", "year?"};
inline const std::vector<std::string> VALUE_FEATURES = {"day", "month", "year", "weekday"};
/// Keys: "what kind of thing am I?" (one row per input token)
inline const ArrD K = ArrD::of({{2.0, 0.0, 0.0, 0.0},    // wed
                                {0.0, 2.0, 0.0, 0.5},    // 3      (a small number: a bit year-like too)
                                {0.0, 0.0, 2.0, 0.0},    // march
                                {0.0, 0.5, 0.0, 2.0}});  // 2021   (digits: a bit day-like too)
/// Values: "what do I hand over if you pick me?"
inline const ArrD V = ArrD::of({{0.0, 0.0, 0.0, 3.0},     // wed   -> weekday 3
                                {3.0, 0.0, 0.0, 0.0},     // 3     -> day 3
                                {0.0, 3.0, 0.0, 0.0},     // march -> month 3
                                {0.0, 0.0, 21.0, 0.0}});  // 2021  -> year 21
/// Queries: "what am I looking for right now?" (one row per output step)
inline const std::vector<std::string> QUERIES = {"write the DAY", "write the MONTH", "write the YEAR"};
inline const ArrD Q = ArrD::of({{0.0, 4.0, 0.0, 1.0}, {0.0, 1.0, 4.0, 0.0}, {0.0, 1.0, 0.0, 4.0}});
inline constexpr i64 MONTH = 1;  ///< the row of Q that most explanations use

/// The same lookup in a padded batch: one <pad> at the end. Padding vectors are garbage (whatever
/// the network computes), so a mask must hide them.
inline const std::vector<std::string> PADDED_TOKENS = {"wed", "3", "march", "2021", "<pad>"};
inline const ArrD PAD_KEY = ArrD::of({{0.0, 1.0, 1.0, 1.0}}), PAD_VALUE = ArrD::of({{9.0, 9.0, 9.0, 9.0}});
inline const ArrD PADDED_K = concat<double>({K, PAD_KEY}), PADDED_V = concat<double>({V, PAD_VALUE});
inline const Mask PADDING_MASK({1, 5}, {1, 1, 1, 1, 0});  // 1 = may look

}  // namespace attention::by_hand
