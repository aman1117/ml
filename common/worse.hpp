#pragma once
/// @file
/// The worst of several errors, for every program that compares two results.

#include <cmath>
#include <type_traits>

namespace lab {

/// The larger of two errors, or NaN if one of them is NaN. std::max(m, NaN) is m, because every comparison
/// with a NaN is false. So with std::max a completely broken result would look like a perfect one.
template <class T> T worse(T a, std::type_identity_t<T> b) {
    if constexpr (std::is_floating_point_v<T>)
        if (std::isnan(b)) return b;
    return b > a ? b : a;
}
template <class T, class... More> T worse(T a, std::type_identity_t<T> b, More... more) { return worse(worse(a, b), more...); }

}  // namespace lab
