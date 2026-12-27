#pragma once
/// @file
/// The worked example that conv_visual.cpp computes step by step and make_figures.cpp draws: one 6x6
/// image, one 3x3 kernel, one bias. Small enough to follow every number by hand.

#include "common/nd.hpp"

namespace cnn {

/// A bright block with a dimmer "shoulder" on its left, on a dark background.
inline const lab::ArrD EXAMPLE_IMAGE = lab::ArrD::of({{0, 0, 0, 0, 0, 0},
                                                      {0, 0, 1, 1, 0, 0},
                                                      {0, 0, 1, 1, 0, 0},
                                                      {0, 0.5, 1, 1, 1, 0},
                                                      {0, 0.5, 1, 1, 1, 0},
                                                      {0, 0, 0, 0, 0, 0}});
/// The Sobel vertical-edge kernel: "is the right side brighter than the left side?"
inline const lab::ArrD EXAMPLE_KERNEL = lab::ArrD::of({{-1, 0, 1},
                                                       {-2, 0, 2},
                                                       {-1, 0, 1}});
/// It takes more than 1 unit of "edge evidence" to survive the ReLU.
constexpr double EXAMPLE_BIAS = -1.0;

}  // namespace cnn
