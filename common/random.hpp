#pragma once
/// @file
/// Random numbers you can reproduce.
///
/// A pseudo-random generator is a deterministic function: the same **seed** always gives the same
/// "random" numbers. Every experiment in this repo fixes its seed, so the numbers printed on your
/// machine are the numbers quoted in the README.
///
/// Three generators, each following a published algorithm and the exact recipes of a widely used
/// library, so results can be compared with experiments run elsewhere:
///   - Random     Mersenne Twister (Matsumoto & Nishimura, 1998); the recipes of CPython's `random`
///   - Generator  PCG64 (O'Neill, 2014) seeded by a hash; the recipes of NumPy's `default_rng`
///   - TorchRng   Mersenne Twister; the recipes of PyTorch's CPU generator
///
/// How uniform bits become other distributions (inverse CDF, Box-Muller, ziggurat, rejection) is
/// explained in the math repo's `randomness/` module.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace lab {

/// The Mersenne Twister MT19937: 624 words of state, period 2^19937 - 1, one 32-bit word per call.
class MersenneTwister {
  public:
    /// Fill the state from one 32-bit seed (Knuth's multiplier 1812433253).
    void seed(std::uint32_t s) {
        x_[0] = s;
        for (std::uint32_t i = 1; i < N; ++i) x_[i] = 1812433253u * (x_[i - 1] ^ (x_[i - 1] >> 30)) + i;
        pos_ = N;
    }
    /// Fill the state from a key of any length (the authors' init_by_array).
    void seed(const std::vector<std::uint32_t>& key);

    std::uint32_t operator()() {
        if (pos_ == N) refill();
        std::uint32_t y = x_[pos_++];
        y ^= y >> 11;  // tempering: an invertible mix that evens out the output bits
        y ^= y << 7 & 0x9d2c5680u;
        y ^= y << 15 & 0xefc60000u;
        return y ^ y >> 18;
    }

  private:
    static constexpr std::uint32_t N = 624, M = 397;
    void refill() {
        for (std::uint32_t k = 0; k < N; ++k) {
            const std::uint32_t y = (x_[k] & 0x80000000u) | (x_[(k + 1) % N] & 0x7fffffffu);
            x_[k] = x_[(k + M) % N] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0u);
        }
        pos_ = 0;
    }
    std::array<std::uint32_t, N> x_{};
    std::uint32_t pos_ = N;
};

/// Mersenne Twister with CPython's seeding and sampling recipes.
class Random {
  public:
    explicit Random(std::int64_t seed = 0) { this->seed(seed); }
    explicit Random(int seed) { this->seed(static_cast<std::int64_t>(seed)); }
    explicit Random(std::uint64_t seed) { seed_words(seed); }
    explicit Random(std::string_view text) { seed_text(text); }
    explicit Random(const char* text) { seed_text(text); }
    /// Seeding with a real number uses its hash (see hash_double).
    explicit Random(double x);

    void seed(std::int64_t s) { seed_words(s < 0 ? 0 - static_cast<std::uint64_t>(s) : static_cast<std::uint64_t>(s)); }

    std::uint32_t next_u32() { return mt_(); }
    /// Uniform on [0, 1) with 53 random bits.
    double random() {
        const std::uint32_t a = next_u32() >> 5, b = next_u32() >> 6;
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }
    /// k random bits as an integer, 0 <= k <= 64.
    std::uint64_t getrandbits(int k);
    /// n random bytes.
    std::string randbytes(std::size_t n);

    /// Uniform integer in [0, n), without bias (rejection sampling).
    std::int64_t below(std::int64_t n);
    std::int64_t randrange(std::int64_t stop) { return below(stop); }
    std::int64_t randrange(std::int64_t start, std::int64_t stop) {
        if (stop <= start) throw std::invalid_argument("empty range for a random integer");
        const auto lo = static_cast<std::uint64_t>(start);  // unsigned, because the range may be wider than 2^63
        return static_cast<std::int64_t>(lo + below_unsigned(static_cast<std::uint64_t>(stop) - lo));
    }
    std::int64_t randrange(std::int64_t start, std::int64_t stop, std::int64_t step) {
        return start + step * below((stop - start + step - 1) / step);
    }
    /// Uniform integer in [a, b], both ends included.
    std::int64_t randint(std::int64_t a, std::int64_t b) { return a + below(b - a + 1); }

    double uniform(double a, double b) { return a + (b - a) * random(); }
    /// Exponential with rate lambda (mean 1/lambda), by inverting its CDF.
    double expovariate(double lambda) { return -std::log(1.0 - random()) / lambda; }
    /// Normal by Box-Muller; the second value of each pair is kept for the next call.
    double gauss(double mu = 0.0, double sigma = 1.0);
    /// Normal by the Kinderman-Monahan ratio-of-uniforms method.
    double normalvariate(double mu = 0.0, double sigma = 1.0);
    double lognormvariate(double mu, double sigma) { return std::exp(normalvariate(mu, sigma)); }
    double paretovariate(double alpha) { return 1.0 / std::pow(1.0 - random(), 1.0 / alpha); }
    double weibullvariate(double alpha, double beta) {
        return alpha * std::pow(-std::log(1.0 - random()), 1.0 / beta);
    }
    double gammavariate(double alpha, double beta);
    double betavariate(double alpha, double beta);
    double triangular(double low, double high, double mode);

    template <class C> const typename C::value_type& choice(const C& items) {
        if (items.empty()) throw std::out_of_range("choice from an empty sequence");
        return items[static_cast<std::size_t>(below(static_cast<std::int64_t>(items.size())))];
    }
    /// From a temporary list the element is copied: a reference into it would point to freed memory.
    template <class C>
        requires(!std::is_lvalue_reference_v<C>)
    typename C::value_type choice(C&& items) {
        return choice(static_cast<const C&>(items));
    }
    char choice(std::string_view s) { return s[static_cast<std::size_t>(below(static_cast<std::int64_t>(s.size())))]; }

    /// k draws with replacement, optionally weighted.
    template <class T>
    std::vector<T> choices(const std::vector<T>& items, const std::vector<double>& weights, int k = 1) {
        std::vector<double> cum(weights.size());
        std::partial_sum(weights.begin(), weights.end(), cum.begin());
        const double total = cum.back();
        std::vector<T> out;
        for (int i = 0; i < k; ++i) {
            const double x = random() * total;
            const auto it = std::upper_bound(cum.begin(), cum.end() - 1, x);
            out.push_back(items[static_cast<std::size_t>(it - cum.begin())]);
        }
        return out;
    }
    template <class T> std::vector<T> choices(const std::vector<T>& items, int k = 1) {
        std::vector<T> out;
        const double n = static_cast<double>(items.size());
        for (int i = 0; i < k; ++i) out.push_back(items[static_cast<std::size_t>(std::floor(random() * n))]);
        return out;
    }

    /// k distinct positions out of 0..n-1, in random order.
    std::vector<std::int64_t> sample_indices(std::int64_t n, std::int64_t k);
    template <class T> std::vector<T> sample(const std::vector<T>& items, std::int64_t k) {
        std::vector<T> out;
        for (const std::int64_t i : sample_indices(static_cast<std::int64_t>(items.size()), k))
            out.push_back(items[static_cast<std::size_t>(i)]);
        return out;
    }

    /// Fisher-Yates: every ordering is equally likely.
    template <class C> void shuffle(C& items) {
        for (std::size_t i = items.size(); i-- > 1;) {
            const auto j = static_cast<std::size_t>(below(static_cast<std::int64_t>(i) + 1));
            std::swap(items[i], items[j]);
        }
    }

  private:
    std::uint64_t below_unsigned(std::uint64_t n);
    void seed_words(std::uint64_t s);
    void seed_key(const std::vector<std::uint32_t>& key);
    void seed_text(std::string_view text);

    MersenneTwister mt_;
    bool has_gauss_ = false;
    double next_gauss_ = 0;
};

/// CPython's hash of a finite double: its value modulo the prime 2^61 - 1.
std::int64_t hash_double(double x);

/// PCG64 with NumPy's seeding and sampling recipes.
class Generator {
  public:
    explicit Generator(std::uint64_t seed) : Generator(std::vector<std::uint64_t>{seed}) {}
    explicit Generator(const std::vector<std::uint64_t>& entropy);

    std::uint64_t next_u64();
    std::uint32_t next_u32();

    /// Uniform on [0, 1).
    double random() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    double uniform(double lo, double hi) { return lo + (hi - lo) * random(); }
    /// Normal by the 256-layer ziggurat (Marsaglia & Tsang, 2000).
    double standard_normal();
    double normal(double mean, double sd) { return mean + sd * standard_normal(); }
    double lognormal(double mean, double sigma) { return std::exp(normal(mean, sigma)); }
    double standard_exponential();
    double exponential(double scale) { return scale * standard_exponential(); }
    double standard_gamma(double shape);
    std::int64_t poisson(double lam);
    std::int64_t binomial(std::int64_t n, double p);
    /// Uniform integer in [lo, hi), without bias (Lemire, 2019).
    std::int64_t integers(std::int64_t lo, std::int64_t hi) {
        return lo + static_cast<std::int64_t>(bounded(static_cast<std::uint64_t>(hi - 1 - lo)));
    }
    std::int64_t integers(std::int64_t hi) { return integers(0, hi); }

    std::vector<double> random(std::size_t n) { return fill(n, [&] { return random(); }); }
    std::vector<double> uniform(double lo, double hi, std::size_t n) { return fill(n, [&] { return uniform(lo, hi); }); }
    std::vector<double> standard_normal(std::size_t n) { return fill(n, [&] { return standard_normal(); }); }
    std::vector<double> normal(double m, double s, std::size_t n) { return fill(n, [&] { return normal(m, s); }); }
    std::vector<double> exponential(double scale, std::size_t n) { return fill(n, [&] { return exponential(scale); }); }
    std::vector<std::int64_t> integers(std::int64_t lo, std::int64_t hi, std::size_t n) {
        std::vector<std::int64_t> v(n);
        for (auto& x : v) x = integers(lo, hi);
        return v;
    }
    /// A point on the simplex: positive numbers that sum to 1.
    std::vector<double> dirichlet(const std::vector<double>& alpha);

    template <class C> void shuffle(C& items) {
        for (std::size_t i = items.size(); i-- > 1;)
            std::swap(items[i], items[static_cast<std::size_t>(masked(i))]);
    }
    /// A random ordering of 0..n-1.
    std::vector<std::int64_t> permutation(std::int64_t n);
    /// `size` positions out of 0..n-1, with or without replacement.
    std::vector<std::int64_t> choice(std::int64_t n, std::int64_t size, bool replace = true);
    /// The same with probabilities p (which must sum to 1).
    std::vector<std::int64_t> choice(std::int64_t n, std::int64_t size, bool replace, std::vector<double> p);
    /// One weighted draw.
    std::int64_t choice(const std::vector<double>& p) { return choice(static_cast<std::int64_t>(p.size()), 1, true, p)[0]; }

    /// Uniform integer in [0, max], both ends included (Lemire's multiply-and-reject).
    std::uint64_t bounded(std::uint64_t max);
    /// The same by masking: keep just enough random bits, and draw again if they exceed max.
    /// Slower on average, but it is what shuffle() uses, so orderings match NumPy's.
    std::uint64_t masked(std::uint64_t max);

  private:
    template <class F> static std::vector<double> fill(std::size_t n, F draw) {
        std::vector<double> v(n);
        for (double& x : v) x = draw();
        return v;
    }
    void step();

    // A 128-bit integer as two halves, so the code also builds where __int128 does not exist.
    std::uint64_t state_hi_ = 0, state_lo_ = 0, inc_hi_ = 0, inc_lo_ = 0;
    bool has_u32_ = false;
    std::uint32_t saved_u32_ = 0;
};

inline Generator default_rng(std::uint64_t seed) { return Generator(seed); }
inline Generator default_rng(const std::vector<std::uint64_t>& entropy) { return Generator(entropy); }

/// Mersenne Twister with PyTorch's CPU sampling recipes. The autograd modules use it for weight
/// initialisation, batches and dropout.
class TorchRng {
  public:
    explicit TorchRng(std::uint64_t seed = 0) { manual_seed(seed); }
    TorchRng& manual_seed(std::uint64_t seed) {
        mt_.seed(static_cast<std::uint32_t>(seed));
        has_normal_ = false;
        return *this;
    }

    std::uint32_t next_u32() { return mt_(); }
    std::uint64_t next_u64() {
        const std::uint64_t hi = next_u32();
        return hi << 32 | next_u32();
    }
    float uniform_f32() { return static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f); }
    double uniform_f64() { return static_cast<double>(next_u64() & ((1ULL << 53) - 1)) * (1.0 / 9007199254740992.0); }

    void fill_uniform(std::span<float> x, float lo = 0, float hi = 1);
    void fill_uniform(std::span<double> x, double lo = 0, double hi = 1);
    void fill_normal(std::span<float> x, float mean = 0, float sd = 1);
    void fill_normal(std::span<double> x, double mean = 0, double sd = 1);
    /// Uniform integers in [lo, hi).
    std::vector<std::int64_t> randint(std::int64_t lo, std::int64_t hi, std::size_t n);
    std::vector<std::int64_t> randperm(std::int64_t n);
    /// 1 with probability p, else 0.
    bool bernoulli(double p) { return uniform_f64() < p; }
    double exponential(double lambda = 1.0) { return -1.0 / lambda * std::log1p(-uniform_f64()); }
    /// One draw from unnormalised weights, by the exponential race: argmax w_i / E_i.
    template <class T> std::int64_t multinomial(std::span<const T> weights) {
        std::int64_t best = 0;
        T best_v = -1;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const T v = weights[i] / static_cast<T>(exponential());
            if (v > best_v) best_v = v, best = static_cast<std::int64_t>(i);
        }
        return best;
    }

  private:
    double normal_scalar();
    MersenneTwister mt_;
    bool has_normal_ = false;
    double next_normal_ = 0;
};

}  // namespace lab
