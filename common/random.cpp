#include "common/random.hpp"

#include <bit>
#include <set>
#include <unordered_set>

#include "common/hash.hpp"

namespace lab {

// ---------------------------------------------------------------- Mersenne Twister, CPython recipes

namespace {

int bit_length(std::uint64_t n) { return n ? 64 - std::countl_zero(n) : 0; }

}  // namespace

void MersenneTwister::seed(const std::vector<std::uint32_t>& key) {
    seed(19650218u);
    const int n = static_cast<int>(N), len = static_cast<int>(key.size());
    const auto prev = [&](int i) { return x_[i - 1] ^ x_[i - 1] >> 30; };
    int i = 1, j = 0;
    for (int k = std::max(n, len); k; --k) {
        x_[i] = (x_[i] ^ prev(i) * 1664525u) + key[j] + static_cast<std::uint32_t>(j);
        if (++i >= n) x_[0] = x_[n - 1], i = 1;
        if (++j >= len) j = 0;
    }
    for (int k = n - 1; k; --k) {
        x_[i] = (x_[i] ^ prev(i) * 1566083941u) - static_cast<std::uint32_t>(i);
        if (++i >= n) x_[0] = x_[n - 1], i = 1;
    }
    x_[0] = 0x80000000u;
    pos_ = N;
}

void Random::seed_key(const std::vector<std::uint32_t>& key) {
    mt_.seed(key);
    has_gauss_ = false;
}

void Random::seed_words(std::uint64_t s) {
    std::vector<std::uint32_t> key{static_cast<std::uint32_t>(s)};
    if (s >> 32) key.push_back(static_cast<std::uint32_t>(s >> 32));
    seed_key(key);
}

void Random::seed_text(std::string_view text) {
    // The integer whose big-endian bytes are text + sha512(text), as 32-bit words, lowest first.
    const std::string bytes = std::string(text) + sha512(text);
    std::vector<std::uint32_t> key;
    for (std::size_t end = bytes.size(); end > 0;) {
        const std::size_t begin = end >= 4 ? end - 4 : 0;
        std::uint32_t w = 0;
        for (std::size_t i = begin; i < end; ++i) w = w << 8 | static_cast<unsigned char>(bytes[i]);
        key.push_back(w);
        end = begin;
    }
    while (key.size() > 1 && key.back() == 0) key.pop_back();
    seed_key(key);
}

Random::Random(double x) { seed_words(static_cast<std::uint64_t>(hash_double(x))); }

std::int64_t hash_double(double x) {
    constexpr int bits = 61;
    constexpr std::uint64_t mod = (1ULL << bits) - 1;
    if (std::isnan(x)) return 0;
    if (std::isinf(x)) return x > 0 ? 314159 : -314159;
    int e;
    double m = std::frexp(x, &e);
    int sign = 1;
    if (m < 0) sign = -1, m = -m;
    std::uint64_t h = 0;
    while (m != 0) {
        h = ((h << 28) & mod) | h >> (bits - 28);
        m *= 268435456.0;
        e -= 28;
        const auto y = static_cast<std::uint64_t>(m);
        m -= static_cast<double>(y);
        h += y;
        if (h >= mod) h -= mod;
    }
    e = e >= 0 ? e % bits : bits - 1 - ((-1 - e) % bits);
    h = ((h << e) & mod) | h >> (bits - e);
    std::int64_t r = static_cast<std::int64_t>(h) * sign;
    return r == -1 ? -2 : r;
}

std::uint64_t Random::getrandbits(int k) {
    if (k <= 0) return 0;
    if (k <= 32) return next_u32() >> (32 - k);
    const std::uint64_t lo = next_u32();
    const std::uint64_t hi = next_u32() >> (64 - k);
    return hi << 32 | lo;
}

std::string Random::randbytes(std::size_t n) {
    std::string out(n, '\0');
    std::size_t i = 0;
    while (i < n) {
        std::uint32_t w = next_u32();
        const std::size_t left = n - i;
        if (left < 4) w >>= 32 - 8 * left;
        for (std::size_t b = 0; b < 4 && i < n; ++b, ++i) out[i] = static_cast<char>(w >> (8 * b) & 0xFF);
    }
    return out;
}

std::uint64_t Random::below_unsigned(std::uint64_t n) {
    const int k = bit_length(n);
    std::uint64_t r = getrandbits(k);
    while (r >= n) r = getrandbits(k);  // throw away instead of taking the remainder: no bias
    return r;
}
std::int64_t Random::below(std::int64_t n) {
    if (n <= 0) throw std::invalid_argument("empty range for a random integer");
    return static_cast<std::int64_t>(below_unsigned(static_cast<std::uint64_t>(n)));
}

double Random::gauss(double mu, double sigma) {
    double z;
    if (has_gauss_) {
        z = next_gauss_;
        has_gauss_ = false;
    } else {
        const double x2pi = random() * 2.0 * std::numbers::pi;
        const double g2rad = std::sqrt(-2.0 * std::log(1.0 - random()));
        z = std::cos(x2pi) * g2rad;
        next_gauss_ = std::sin(x2pi) * g2rad;
        has_gauss_ = true;
    }
    return mu + z * sigma;
}

double Random::normalvariate(double mu, double sigma) {
    static const double magic = 4 * std::exp(-0.5) / std::sqrt(2.0);
    double z;
    for (;;) {
        const double u1 = random();
        const double u2 = 1.0 - random();
        z = magic * (u1 - 0.5) / u2;
        if (z * z / 4.0 <= -std::log(u2)) break;
    }
    return mu + z * sigma;
}

double Random::gammavariate(double alpha, double beta) {
    static const double log4 = std::log(4.0), sgmagic = 1.0 + std::log(4.5);
    if (alpha > 1.0) {  // Cheng, 1977
        const double ainv = std::sqrt(2.0 * alpha - 1.0), bbb = alpha - log4, ccc = alpha + ainv;
        for (;;) {
            const double u1 = random();
            if (!(1e-7 < u1 && u1 < .9999999)) continue;
            const double u2 = 1.0 - random();
            const double v = std::log(u1 / (1.0 - u1)) / ainv;
            const double x = alpha * std::exp(v);
            const double z = u1 * u1 * u2, r = bbb + ccc * v - x;
            if (r + sgmagic - 4.5 * z >= 0.0 || r >= std::log(z)) return x * beta;
        }
    }
    if (alpha == 1.0) return -std::log(1.0 - random()) * beta;
    for (;;) {  // Ahrens & Dieter, 1974
        const double u = random(), b = (std::numbers::e + alpha) / std::numbers::e, p = b * u;
        const double x = p <= 1.0 ? std::pow(p, 1.0 / alpha) : -std::log((b - p) / alpha);
        const double u1 = random();
        if (p > 1.0) {
            if (u1 <= std::pow(x, alpha - 1.0)) return x * beta;
        } else if (u1 <= std::exp(-x)) {
            return x * beta;
        }
    }
}

double Random::betavariate(double alpha, double beta) {
    const double y = gammavariate(alpha, 1.0);
    return y ? y / (y + gammavariate(beta, 1.0)) : 0.0;
}

double Random::triangular(double low, double high, double mode) {
    double u = random(), c = (mode - low) / (high - low);
    if (u > c) {
        u = 1.0 - u, c = 1.0 - c;
        std::swap(low, high);
    }
    return low + (high - low) * std::sqrt(u * c);
}

std::vector<std::int64_t> Random::sample_indices(std::int64_t n, std::int64_t k) {
    if (k < 0 || k > n) throw std::invalid_argument("sample larger than the population");
    std::vector<std::int64_t> out(static_cast<std::size_t>(k));
    std::int64_t setsize = 21;
    if (k > 5) setsize += static_cast<std::int64_t>(std::pow(4.0, std::ceil(std::log(k * 3.0) / std::log(4.0))));
    if (n <= setsize) {  // a pool of the items not chosen yet
        std::vector<std::int64_t> pool(static_cast<std::size_t>(n));
        std::iota(pool.begin(), pool.end(), 0);
        for (std::int64_t i = 0; i < k; ++i) {
            const std::int64_t j = below(n - i);
            out[i] = pool[j];
            pool[j] = pool[n - i - 1];
        }
    } else {  // k is small: draw and reject repeats
        std::unordered_set<std::int64_t> seen;
        for (std::int64_t i = 0; i < k; ++i) {
            std::int64_t j = below(n);
            while (seen.count(j)) j = below(n);
            seen.insert(j);
            out[i] = j;
        }
    }
    return out;
}

// ---------------------------------------------------------------- PCG64, NumPy recipes

namespace {

struct U128 {
    std::uint64_t hi, lo;
};
U128 mul64(std::uint64_t a, std::uint64_t b) {
    const std::uint64_t a0 = a & 0xFFFFFFFF, a1 = a >> 32, b0 = b & 0xFFFFFFFF, b1 = b >> 32;
    const std::uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const std::uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFF) + (p10 & 0xFFFFFFFF);
    return {p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32), mid << 32 | (p00 & 0xFFFFFFFF)};
}

/// O'Neill's seed_seq hash, as used by NumPy's SeedSequence: any amount of entropy in, a pool of
/// four well-mixed words, any number of output words.
std::vector<std::uint32_t> seed_sequence(const std::vector<std::uint32_t>& entropy, int n_words) {
    constexpr std::uint32_t INIT_A = 0x43b0d7e5u, MULT_A = 0x931e8875u, INIT_B = 0x8b51f9ddu,
                            MULT_B = 0x58f38dedu, MIX_L = 0xca01f9ddu, MIX_R = 0x4973f715u;
    std::array<std::uint32_t, 4> pool{};
    std::uint32_t h = INIT_A;
    const auto hashmix = [&](std::uint32_t v) {
        v ^= h;
        h *= MULT_A;
        v *= h;
        return v ^ v >> 16;
    };
    const auto mix = [&](std::uint32_t x, std::uint32_t y) {
        const std::uint32_t r = MIX_L * x - MIX_R * y;
        return r ^ r >> 16;
    };
    for (std::size_t i = 0; i < 4; ++i) pool[i] = hashmix(i < entropy.size() ? entropy[i] : 0);
    for (std::size_t s = 0; s < 4; ++s)
        for (std::size_t d = 0; d < 4; ++d)
            if (s != d) pool[d] = mix(pool[d], hashmix(pool[s]));
    for (std::size_t s = 4; s < entropy.size(); ++s)
        for (std::size_t d = 0; d < 4; ++d) pool[d] = mix(pool[d], hashmix(entropy[s]));
    std::vector<std::uint32_t> out(static_cast<std::size_t>(n_words));
    h = INIT_B;
    for (int i = 0; i < n_words; ++i) {
        std::uint32_t v = pool[i % 4] ^ h;
        h *= MULT_B;
        v *= h;
        out[i] = v ^ v >> 16;
    }
    return out;
}

/// The layers of a ziggurat: equal-area horizontal strips that cover a decreasing density.
/// x[i] is the right edge of layer i, scaled by 2^-52 so that a 52-bit integer times w[i] is a
/// point in the layer; k[i] is the largest such integer that is certainly under the curve.
struct Ziggurat {
    std::array<double, 256> w{}, y{};
    std::array<std::uint64_t, 256> k{};
};
template <class Pdf, class Inv> Ziggurat make_ziggurat(double r, double area, double scale, Pdf pdf, Inv inv) {
    Ziggurat z;
    double x1 = r;
    z.w[255] = x1 / scale;
    z.y[255] = pdf(x1);
    z.k[0] = static_cast<std::uint64_t>(x1 * z.y[255] / area * scale);
    z.w[0] = area / z.y[255] / scale;
    z.y[0] = 1.0;
    for (int i = 254; i > 0; --i) {
        const double x = inv(area / x1 + z.y[i + 1]);
        z.k[i + 1] = static_cast<std::uint64_t>(x / x1 * scale);
        z.w[i] = x / scale;
        z.y[i] = pdf(x);
        x1 = x;
    }
    z.k[1] = 0;
    return z;
}

constexpr double kNorR = 3.6541528853610087963519472518, kNorInvR = 0.27366123732975827203338247596;
constexpr double kExpR = 7.6971174701310497140446280481;
const Ziggurat& normal_table() {
    // Every layer has the area of the bottom one: a rectangle of width r plus the tail beyond r.
    static const double area = kNorR * std::exp(-0.5 * kNorR * kNorR) +
                               std::sqrt(std::numbers::pi / 2) * std::erfc(kNorR / std::numbers::sqrt2);
    static const Ziggurat z = make_ziggurat(
        kNorR, area, 4503599627370496.0, [](double x) { return std::exp(-0.5 * x * x); },
        [](double y) { return std::sqrt(-2.0 * std::log(y)); });
    return z;
}
const Ziggurat& exp_table() {
    static const double area = (kExpR + 1) * std::exp(-kExpR);
    static const Ziggurat z = make_ziggurat(
        kExpR, area, 9007199254740992.0, [](double x) { return std::exp(-x); },
        [](double y) { return -std::log(y); });
    return z;
}

}  // namespace

Generator::Generator(const std::vector<std::uint64_t>& entropy) {
    std::vector<std::uint32_t> words;
    for (const std::uint64_t e : entropy) {
        words.push_back(static_cast<std::uint32_t>(e));
        if (e >> 32) words.push_back(static_cast<std::uint32_t>(e >> 32));
    }
    const auto w = seed_sequence(words, 8);
    const auto u = [&](int i) { return static_cast<std::uint64_t>(w[2 * i + 1]) << 32 | w[2 * i]; };
    // PCG's own seeding: the stream selector becomes an odd increment, then two steps.
    inc_hi_ = u(2) << 1 | u(3) >> 63;
    inc_lo_ = u(3) << 1 | 1;
    step();
    const std::uint64_t lo = state_lo_ + u(1);
    state_hi_ += u(0) + (lo < state_lo_);
    state_lo_ = lo;
    step();
}

void Generator::step() {  // state = state * multiplier + increment (mod 2^128)
    constexpr std::uint64_t mh = 2549297995355413924ULL, ml = 4865540595714422341ULL;
    const U128 p = mul64(state_lo_, ml);
    const std::uint64_t hi = p.hi + state_hi_ * ml + state_lo_ * mh;
    const std::uint64_t lo = p.lo + inc_lo_;
    state_hi_ = hi + inc_hi_ + (lo < p.lo);
    state_lo_ = lo;
}

std::uint64_t Generator::next_u64() {
    step();
    return std::rotr(state_hi_ ^ state_lo_, static_cast<int>(state_hi_ >> 58));
}

std::uint32_t Generator::next_u32() {
    if (has_u32_) {
        has_u32_ = false;
        return saved_u32_;
    }
    const std::uint64_t x = next_u64();
    has_u32_ = true;
    saved_u32_ = static_cast<std::uint32_t>(x >> 32);
    return static_cast<std::uint32_t>(x);
}

std::uint64_t Generator::bounded(std::uint64_t max) {
    if (max == 0) return 0;
    if (max == ~0ULL) return next_u64();
    if (max < 0xFFFFFFFFULL) {
        const std::uint32_t n = static_cast<std::uint32_t>(max) + 1;
        std::uint64_t m = static_cast<std::uint64_t>(next_u32()) * n;
        if (static_cast<std::uint32_t>(m) < n) {
            const std::uint32_t threshold = (0xFFFFFFFFu - static_cast<std::uint32_t>(max)) % n;
            while (static_cast<std::uint32_t>(m) < threshold) m = static_cast<std::uint64_t>(next_u32()) * n;
        }
        return m >> 32;
    }
    if (max == 0xFFFFFFFFULL) return next_u32();
    const std::uint64_t n = max + 1;
    U128 m = mul64(next_u64(), n);
    if (m.lo < n) {
        const std::uint64_t threshold = (~0ULL - max) % n;
        while (m.lo < threshold) m = mul64(next_u64(), n);
    }
    return m.hi;
}

std::uint64_t Generator::masked(std::uint64_t max) {
    if (max == 0) return 0;
    const std::uint64_t mask = ~0ULL >> std::countl_zero(max);
    for (;;) {
        const std::uint64_t v = (max <= 0xFFFFFFFFULL ? next_u32() : next_u64()) & mask;
        if (v <= max) return v;
    }
}

double Generator::standard_normal() {
    const Ziggurat& z = normal_table();
    for (;;) {
        std::uint64_t r = next_u64();
        const int i = static_cast<int>(r & 0xFF);
        r >>= 8;
        const bool negative = r & 1;
        const std::uint64_t m = r >> 1 & 0x000FFFFFFFFFFFFFULL;
        double x = static_cast<double>(m) * z.w[i];
        if (negative) x = -x;
        if (m < z.k[i]) return x;  // about 98.5% of all draws end here
        if (i == 0) {              // the tail beyond r
            for (;;) {
                const double xx = -kNorInvR * std::log1p(-random());
                const double yy = -std::log1p(-random());
                if (yy + yy > xx * xx) return (m >> 8 & 1) ? -(kNorR + xx) : kNorR + xx;
            }
        }
        if ((z.y[i - 1] - z.y[i]) * random() + z.y[i] < std::exp(-0.5 * x * x)) return x;
    }
}

double Generator::standard_exponential() {
    const Ziggurat& z = exp_table();
    for (;;) {
        std::uint64_t r = next_u64() >> 3;
        const int i = static_cast<int>(r & 0xFF);
        r >>= 8;
        const double x = static_cast<double>(r) * z.w[i];
        if (r < z.k[i]) return x;
        if (i == 0) return kExpR - std::log1p(-random());
        if ((z.y[i - 1] - z.y[i]) * random() + z.y[i] < std::exp(-x)) return x;
    }
}

double Generator::standard_gamma(double shape) {
    if (shape == 1.0) return standard_exponential();
    if (shape == 0.0) return 0.0;
    if (shape < 1.0) {
        for (;;) {
            const double u = random(), v = standard_exponential();
            if (u <= 1.0 - shape) {
                const double x = std::pow(u, 1. / shape);
                if (x <= v) return x;
            } else {
                const double y = -std::log((1 - u) / shape);
                const double x = std::pow(1.0 - shape + shape * y, 1. / shape);
                if (x <= v + y) return x;
            }
        }
    }
    const double b = shape - 1. / 3., c = 1. / std::sqrt(9 * b);  // Marsaglia & Tsang, 2000
    for (;;) {
        double x, v;
        do {
            x = standard_normal();
            v = 1.0 + c * x;
        } while (v <= 0.0);
        v = v * v * v;
        const double u = random();
        if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return b * v;
        if (std::log(u) < 0.5 * x * x + b * (1. - v + std::log(v))) return b * v;
    }
}

std::vector<double> Generator::dirichlet(const std::vector<double>& alpha) {
    std::vector<double> x(alpha.size());
    if (*std::max_element(alpha.begin(), alpha.end()) < 0.1) {  // break a stick, piece by piece
        double left = 1.0, tail = std::accumulate(alpha.begin(), alpha.end(), 0.0);
        for (std::size_t i = 0; i + 1 < alpha.size(); ++i) {
            tail -= alpha[i];
            // Johnk's beta sampler: both parameters are below 1.
            double v;
            for (;;) {
                const double u = random(), w = random();
                const double a = std::pow(u, 1.0 / alpha[i]), b = std::pow(w, 1.0 / tail);
                if (a + b <= 1.0 && u + w > 0.0) {
                    if (a + b > 0) {
                        v = a / (a + b);
                    } else {
                        double la = std::log(u) / alpha[i], lb = std::log(w) / tail;
                        const double lm = std::max(la, lb);
                        la -= lm, lb -= lm;
                        v = std::exp(la - std::log(std::exp(la) + std::exp(lb)));
                    }
                    break;
                }
            }
            x[i] = left * v;
            left *= 1.0 - v;
        }
        x.back() = left;
        return x;
    }
    double sum = 0;
    for (std::size_t i = 0; i < alpha.size(); ++i) sum += x[i] = standard_gamma(alpha[i]);
    const double inv = 1.0 / sum;
    for (double& v : x) v *= inv;
    return x;
}

std::int64_t Generator::poisson(double lam) {
    if (lam <= 0) return 0;
    if (lam < 10) {  // multiply uniforms until the product drops below e^-lambda
        const double limit = std::exp(-lam);
        std::int64_t k = 0;
        double prod = 1.0;
        for (;;) {
            prod *= random();
            if (prod > limit) ++k;
            else return k;
        }
    }
    const double slam = std::sqrt(lam), loglam = std::log(lam);  // Hormann's PTRS, 1993
    const double b = 0.931 + 2.53 * slam, a = -0.059 + 0.02483 * b;
    const double inv_alpha = 1.1239 + 1.1328 / (b - 3.4), vr = 0.9277 - 3.6224 / (b - 2);
    for (;;) {
        const double u = random() - 0.5, v = random(), us = 0.5 - std::fabs(u);
        const auto k = static_cast<std::int64_t>(std::floor((2 * a / us + b) * u + lam + 0.43));
        if (us >= 0.07 && v <= vr) return k;
        if (k < 0 || (us < 0.013 && v > us)) continue;
        if (std::log(v) + std::log(inv_alpha) - std::log(a / (us * us) + b) <=
            -lam + static_cast<double>(k) * loglam - std::lgamma(static_cast<double>(k) + 1))
            return k;
    }
}

std::int64_t Generator::binomial(std::int64_t n, double p) {
    if (n == 0 || p == 0) return 0;
    if (p > 0.5) return n - binomial(n, 1.0 - p);
    if (p * static_cast<double>(n) > 30.0) {  // sum of n coins, 64 at a time would be faster; clarity wins
        std::int64_t k = 0;
        for (std::int64_t i = 0; i < n; ++i) k += random() < p;
        return k;
    }
    const double q = 1.0 - p, qn = std::exp(static_cast<double>(n) * std::log(q)), np = static_cast<double>(n) * p;
    const auto bound = static_cast<std::int64_t>(std::min(static_cast<double>(n), np + 10.0 * std::sqrt(np * q + 1)));
    std::int64_t x = 0;
    double px = qn, u = random();
    while (u > px) {
        if (++x > bound) {
            x = 0;
            px = qn;
            u = random();
        } else {
            u -= px;
            px = (static_cast<double>(n - x + 1) * p * px) / (static_cast<double>(x) * q);
        }
    }
    return x;
}

std::vector<std::int64_t> Generator::permutation(std::int64_t n) {
    std::vector<std::int64_t> v(static_cast<std::size_t>(n));
    std::iota(v.begin(), v.end(), 0);
    shuffle(v);
    return v;
}

std::vector<std::int64_t> Generator::choice(std::int64_t n, std::int64_t size, bool replace) {
    if (replace) return integers(0, n, static_cast<std::size_t>(size));
    if (size > n) throw std::invalid_argument("choice without replacement: size larger than the population");
    if (n > 10000 && size > n / 50) {  // shuffle only the tail we return
        std::vector<std::int64_t> v(static_cast<std::size_t>(n));
        std::iota(v.begin(), v.end(), 0);
        for (std::int64_t i = n - 1; i >= std::max<std::int64_t>(n - size, 1); --i)
            std::swap(v[i], v[bounded(static_cast<std::uint64_t>(i))]);
        return {v.end() - size, v.end()};
    }
    std::vector<std::int64_t> out(static_cast<std::size_t>(size));  // Floyd's algorithm, then a shuffle
    std::unordered_set<std::int64_t> seen;
    for (std::int64_t j = n - size; j < n; ++j) {
        const auto v = static_cast<std::int64_t>(bounded(static_cast<std::uint64_t>(j)));
        out[j - n + size] = seen.insert(v).second ? v : j;
        if (out[j - n + size] == j) seen.insert(j);
    }
    for (std::int64_t i = size - 1; i > 0; --i) std::swap(out[i], out[bounded(static_cast<std::uint64_t>(i))]);
    return out;
}

std::vector<std::int64_t> Generator::choice(std::int64_t n, std::int64_t size, bool replace, std::vector<double> p) {
    if (static_cast<std::int64_t>(p.size()) != n) throw std::invalid_argument("choice: p has the wrong length");
    const auto draw = [&](std::int64_t count) {  // positions of `count` uniforms in the running sum of p
        std::vector<double> u = random(static_cast<std::size_t>(count)), cdf(p.size());
        std::partial_sum(p.begin(), p.end(), cdf.begin());
        for (double& c : cdf) c /= cdf.back() == 0 ? 1 : cdf.back();
        std::vector<std::int64_t> idx;
        for (const double x : u) idx.push_back(std::upper_bound(cdf.begin(), cdf.end(), x) - cdf.begin());
        return idx;
    };
    if (replace) return draw(size);
    std::vector<std::int64_t> found;
    while (static_cast<std::int64_t>(found.size()) < size) {
        for (const std::int64_t i : found) p[i] = 0;
        std::set<std::int64_t> fresh;
        for (const std::int64_t i : draw(size - static_cast<std::int64_t>(found.size())))
            if (fresh.insert(i).second) found.push_back(i);
    }
    return found;
}

// ---------------------------------------------------------------- Mersenne Twister, PyTorch recipes

void TorchRng::fill_uniform(std::span<float> x, float lo, float hi) {
    for (float& v : x) v = uniform_f32() * (hi - lo) + lo;
}
void TorchRng::fill_uniform(std::span<double> x, double lo, double hi) {
    for (double& v : x) v = uniform_f64() * (hi - lo) + lo;
}

double TorchRng::normal_scalar() {
    if (has_normal_) {
        has_normal_ = false;
        return next_normal_;
    }
    const double u1 = uniform_f64(), u2 = uniform_f64();
    const double r = std::sqrt(-2.0 * std::log1p(-u2)), theta = 2.0 * std::numbers::pi * u1;
    next_normal_ = r * std::sin(theta);
    has_normal_ = true;
    return r * std::cos(theta);
}

namespace {
/// Box-Muller on 16 uniforms at once: 8 radii and 8 angles give 16 normals.
template <class T> void box_muller_16(T* d, T mean, T sd) {
    for (int j = 0; j < 8; ++j) {
        const T u1 = 1 - d[j], u2 = d[j + 8];
        const T radius = std::sqrt(-2 * std::log(u1));
        const T theta = static_cast<T>(2.0f * std::numbers::pi * u2);
        d[j] = radius * std::cos(theta) * sd + mean;
        d[j + 8] = radius * std::sin(theta) * sd + mean;
    }
}
template <class T, class Uniform, class Scalar>
void fill_normal_impl(std::span<T> x, T mean, T sd, Uniform uniform, Scalar scalar) {
    const std::size_t n = x.size();
    if (n < 16) {
        for (T& v : x) v = static_cast<T>(scalar() * static_cast<double>(sd) + static_cast<double>(mean));
        return;
    }
    for (T& v : x) v = uniform();
    for (std::size_t i = 0; i + 16 <= n; i += 16) box_muller_16(x.data() + i, mean, sd);
    if (n % 16) {  // the last, incomplete block is redrawn so that it is a full one
        T* tail = x.data() + n - 16;
        for (int i = 0; i < 16; ++i) tail[i] = uniform();
        box_muller_16(tail, mean, sd);
    }
}
}  // namespace

void TorchRng::fill_normal(std::span<float> x, float mean, float sd) {
    fill_normal_impl(x, mean, sd, [&] { return uniform_f32(); }, [&] { return normal_scalar(); });
}
void TorchRng::fill_normal(std::span<double> x, double mean, double sd) {
    fill_normal_impl(x, mean, sd, [&] { return uniform_f64(); }, [&] { return normal_scalar(); });
}

std::vector<std::int64_t> TorchRng::randint(std::int64_t lo, std::int64_t hi, std::size_t n) {
    const auto range = static_cast<std::uint64_t>(hi - lo);
    std::vector<std::int64_t> v(n);
    for (auto& x : v)
        x = static_cast<std::int64_t>((range >= 1ULL << 28 ? next_u64() : next_u32()) % range) + lo;
    return v;
}

std::vector<std::int64_t> TorchRng::randperm(std::int64_t n) {
    std::vector<std::int64_t> v(static_cast<std::size_t>(n));
    std::iota(v.begin(), v.end(), 0);
    for (std::int64_t i = 0; i < n - 1; ++i)
        std::swap(v[i], v[i + static_cast<std::int64_t>(next_u32() % static_cast<std::uint64_t>(n - i))]);
    return v;
}

}  // namespace lab
