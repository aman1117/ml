#pragma once
/// @file
/// Shared plumbing for serving/: the model we serve, its tokenizer, and the small helpers that the
/// server, the load tester and the monitor all use.
///
///   - get_model(): the trained mini-GPT of ../transformer/ (transformer/model.bin). If it does not
///     exist, train one with the default settings (~10 s, the same seed as ./run
///     transformer/transformer) and keep it as serving/model_cache.bin (ignored by git), so that
///     this module never writes outside its own folder.
///   - model_version(): a hash of the weights. Every log line carries it, so a quality regression
///     can be traced to the exact weights that produced it.
///   - attend_in_place(): attention for one new token, straight from the KV cache's memory.
///   - encode(): text -> ids, reporting the characters the model has never seen (a failure mode of
///     real services that we log and monitor).
///   - repetition_ratio() / loop_period(): cheap output-quality signals for the logs.
///   - tiny_model(): a small random-weight GPT for fast exact checks.
///   - Percentiles, cpu_time(), best_time(): how latencies and speeds are measured and reported.
///   - iso_time() / parse_time(): the time stamps of the logs.

#include <chrono>
#include <cstdio>
#include <ctime>
#include <optional>
#include <set>

#include "common/hash.hpp"
#include "common/parallel.hpp"
#include "common/stats.hpp"
#include "transformer/generate.hpp"

namespace serving {

using namespace lab;
using transformer::Block;
using transformer::CausalSelfAttention;
using transformer::Config;
using transformer::decode_step;
using transformer::evaluate;
using transformer::generate_ids;
using transformer::GPT;
using transformer::KVCache;
using transformer::Linear;
using transformer::prefill;
using transformer::sample_next;
using transformer::Slot;

inline std::string heldout_path() { return repo_path("serving/heldout.txt"); }
/// Logs, reports and eval cases go here (ignored by git).
inline std::string log_path(const std::string& name) { return repo_path("serving/out/" + name); }

// ---------------------------------------------------------------- the model

/// "gpt-<8 hex digits>": a hash of the config and of every weight, the same for float and double.
template <class R>
std::string model_version(GPT<R>& model) {
    Hasher h(sha256, transformer::to_json(model.config).dump({-1, ", ", ": ", true, true}));
    transformer::Params<R> params = model.params();
    std::sort(params.begin(), params.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
    for (const auto& p : params) {
        const Array<float> w = p.value->template as<float>();
        h.update(p.name).update(
            {reinterpret_cast<const char*>(w.data()), static_cast<std::size_t>(w.size()) * sizeof(float)});
    }
    return "gpt-" + h.hexdigest().substr(0, 8);
}

template <class R>
struct Served {
    GPT<R> model;
    Vocab vocab;
    std::string version;
};
/// The GPT we serve. Trains it first if there is no saved one.
template <class R = float>
Served<R> get_model(bool verbose = true) {
    const std::string shared = repo_path("transformer/model.bin"), own = repo_path("serving/model_cache.bin");
    const std::string path = file_exists(shared) ? shared : own;
    if (!file_exists(path)) {
        if (verbose) {
            print("No transformer/model.bin yet, so training the default mini-GPT first (~10 s).");
            print("To share it with ../transformer/, run: ./run transformer/transformer");
        }
        const transformer::Corpus corpus = transformer::load_text();
        auto [model, history] =
            transformer::train(corpus.data, {.vocab_size = corpus.vocab.size()}, {.verbose = false});
        transformer::save_model(path, model, corpus.vocab, &history);
    }
    transformer::Saved<R> s = transformer::load_model<R>(path);
    const std::string version = model_version(s.model);
    if (verbose) print("(serving {}: {:,} params, version {})", shown_path(path), s.model.n_params(), version);
    return {std::move(s.model), std::move(s.vocab), version};
}

/// Random weights that give peaky (far from uniform) outputs, for exact equivalence checks.
template <class R = double>
GPT<R> tiny_model(const Config& c = {.vocab_size = 12, .n_layer = 2, .n_head = 2, .d_model = 16, .block_size = 16},
                  u64 seed = 0, double sd = 0.3) {
    Generator rng(seed);
    GPT<R> model(c, seed);
    for (const auto& p : model.params())
        for (R& x : *p.value)
            x = static_cast<R>(p.name.ends_with("gamma") ? 1 + 0.1 * rng.standard_normal()
                                                         : sd * rng.standard_normal());
    return model;
}

// ---------------------------------------------------------------- attention for ONE new token

/// A number as it is used in the arithmetic. kernels.hpp adds one for its 16-bit floats.
inline float widen(float x) { return x; }
inline double widen(double x) { return x; }

/// x[0] w[0] + ... + x[n-1] w[n-1]. With one running sum every addition would wait for the previous
/// one; LANES sums side by side let the CPU work on several vector registers at once.
template <int LANES, class T, class W>
T dot_product(const T* x, const W* w, i64 n) {
    T sums[LANES] = {};
    i64 i = 0;
    for (; i + LANES <= n; i += LANES)
        for (int k = 0; k < LANES; ++k) sums[k] += x[i + k] * widen(w[i + k]);
    for (int half = LANES / 2; half > 0; half /= 2)
        for (int k = 0; k < half; ++k) sums[k] += sums[k + half];
    for (; i < n; ++i) sums[0] += x[i] * widen(w[i]);
    return sums[0];
}

/// One head of attention for one query q (hs numbers) that reads the KV cache where it lies:
///     w_j = softmax(q · k_j · scale)        out += Σ_j w_j v_j
/// The key of token j starts at k + at[j] and its value at v + at[j]. `w` is scratch memory.
template <class R>
void attend_in_place(const R* q, const R* k, const R* v, const std::vector<i64>& at, i64 hs, double scale, R* out,
                     std::vector<R>& w) {
    w.resize(at.size());
    R largest = -std::numeric_limits<R>::infinity(), sum = 0;
    for (std::size_t j = 0; j < at.size(); ++j) {
        w[j] = dot_product<16>(q, k + at[j], hs) * static_cast<R>(scale);
        largest = std::max(largest, w[j]);
    }
    for (R& x : w) x = lab::fast::exp(x - largest);
    for (const R x : w) sum += x;
    for (std::size_t j = 0; j < at.size(); ++j) {
        const R share = w[j] / sum;
        const R* value = v + at[j];
        for (i64 d = 0; d < hs; ++d) out[d] += share * value[d];
    }
}

// ---------------------------------------------------------------- text

struct Tokens {
    std::vector<i64> ids;
    i64 n_unknown = 0;                 ///< characters the model has never seen: dropped, not guessed
    std::vector<std::string> unknown;  ///< the same, each once, sorted
};
inline Tokens encode(const Vocab& vocab, const std::string& text) {
    Tokens t;
    t.ids = vocab.encode(text, &t.unknown);
    t.n_unknown = static_cast<i64>(utf8_chars(text).size() - t.ids.size());
    return t;
}
inline std::vector<i64> file_ids(const Vocab& vocab, const std::string& path) {
    Tokens t = encode(vocab, read_file(path));
    if (t.n_unknown > 0) throw std::runtime_error(path + " has characters outside the vocabulary: " + repr(t.unknown));
    return std::move(t.ids);
}
/// New sentences in the style of the training text, never trained on.
inline std::vector<i64> heldout_ids(const Vocab& vocab) { return file_ids(vocab, heldout_path()); }
inline std::vector<i64> train_ids(const Vocab& vocab) { return file_ids(vocab, transformer::default_text()); }

/// Fraction of the n-character pieces of a text that already appeared earlier in it.
/// About 0 for varied text, close to 1 for a degenerate loop like "the the the the".
inline double repetition_ratio(const std::string& text, std::size_t n = 4) {
    const std::u32string s = utf8_decode(text);
    if (s.size() < n) return 0;
    const std::size_t total = s.size() - n + 1;
    std::set<std::u32string> distinct;
    for (std::size_t i = 0; i < total; ++i) distinct.insert(s.substr(i, n));
    return 1 - static_cast<double>(distinct.size()) / static_cast<double>(total);
}

/// The smallest p such that the text ENDS with the same p characters `repeats` times in a row
/// ("... and the and the and the" -> 8), or 0.
inline i64 loop_period(const std::string& text, std::size_t repeats = 3, std::size_t max_period = 12) {
    const std::u32string s = utf8_decode(text);
    for (std::size_t p = 1; p <= max_period && p * repeats <= s.size(); ++p) {
        const std::u32string unit = s.substr(s.size() - p);
        if (strip(utf8_encode(unit)).empty()) continue;  // trailing spaces are not a loop
        bool loop = true;
        for (std::size_t k = 2; k <= repeats && loop; ++k) loop = s.compare(s.size() - k * p, p, unit) == 0;
        if (loop) return static_cast<i64>(p);
    }
    return 0;
}

// ---------------------------------------------------------------- time

/// The numbers that describe a latency: 95 of 100 requests were faster than p95. The mean says
/// little about a typical request, but the average number of requests in flight depends on it.
struct Percentiles {
    double p50, p95, p99, mean;
    explicit Percentiles(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        p50 = percentile_sorted(v, 50), p95 = percentile_sorted(v, 95), p99 = percentile_sorted(v, 99);
        mean = v.empty() ? 0 : average(v);
    }
};

/// Seconds since 1970, from a clock that never jumps back while the program runs.
inline double wall_clock() {
    static const double start =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count() - now();
    return start + now();
}
/// "2026-11-04T00:47:21.271+00:00", in UTC with milliseconds.
inline std::string iso_time(double seconds) {
    using namespace std::chrono;
    const sys_time<milliseconds> at(round<milliseconds>(duration<double>(seconds)));
    const sys_days day = floor<days>(at);
    const year_month_day date(day);
    const hh_mm_ss<milliseconds> clock(at - day);
    return f("{:04d}-{:02d}-{:02d}T{:02d}:{:02d}:{:02d}.{:03d}+00:00", static_cast<int>(date.year()),
             static_cast<unsigned>(date.month()), static_cast<unsigned>(date.day()), clock.hours().count(),
             clock.minutes().count(), clock.seconds().count(), clock.subseconds().count());
}
/// The inverse of iso_time(). Throws std::invalid_argument if the text is not such a time.
inline double parse_time(const std::string& s) {
    using namespace std::chrono;
    int year = 0, month = 0, day = 0, hour = 0, minute = 0;
    double second = 0;
    if (std::sscanf(s.c_str(), "%d-%d-%dT%d:%d:%lf+00:00", &year, &month, &day, &hour, &minute, &second) != 6)
        throw std::invalid_argument("not a time: " + s);
    const sys_days date = std::chrono::year(year) / month / day;
    return static_cast<double>(date.time_since_epoch().count()) * 86400 + hour * 3600 + minute * 60 + second;
}

/// Seconds of computing that this program has done so far. The clock stands still while other
/// programs have the core, so it is the right one for short computations of ONE thread on a busy
/// machine. (On Windows it ticks only once per millisecond, so an ordinary clock is used there.)
inline double cpu_time() {
    if constexpr (CLOCKS_PER_SEC < 100000) return now();
    else return static_cast<double>(std::clock()) / static_cast<double>(CLOCKS_PER_SEC);
}
/// While this object lives, everything runs on one core.
class OneCore {
  public:
    OneCore() { set_num_threads(1); }
    ~OneCore() { set_num_threads(before_); }
    OneCore(const OneCore&) = delete;
    OneCore& operator=(const OneCore&) = delete;

  private:
    int before_ = num_threads();
};

/// The shortest of several runs, in seconds: the one that other programs disturbed least.
template <class F>
double best_time(F fn, int repeats = 5, double (*clock)() = now) {
    fn();  // warm up: caches, threads
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < repeats; ++i) {
        const double t0 = clock();
        fn();
        best = std::min(best, clock() - t0);
    }
    return best;
}

}  // namespace serving
