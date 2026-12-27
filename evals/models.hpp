#pragma once
/// @file
/// The models under evaluation: this repo's own character-level language models, trained on demand
/// and wrapped behind ONE small interface, so the harness never cares what is inside (exactly how a
/// production harness treats an API model).
///
///     gpt         the mini-GPT of ../transformer/transformer.hpp, trained on the TRAIN split of the
///                 story (paragraphs 0-16), default settings
///     gpt-full    the same model trained on the WHOLE story, i.e. on the eval set too: identical to
///                 ../transformer/model.bin, our "contaminated" model
///     rnn         the char-RNN of ../rnn/rnn.hpp (same loop and settings), train split
///     bigram      a smoothed character-bigram counter: the "is it better than trivial?" baseline
///
/// Options go after an @, e.g. "gpt@steps=300" (an under-trained model, our fake regression) or
/// "gpt@seed=1" (same recipe, different seed). Trained weights are cached in evals/out/models/;
/// delete them to retrain.

#include <atomic>
#include <charconv>
#include <cstdlib>
#include <map>
#include <memory>

#include "common/hash.hpp"
#include "evals/metrics.hpp"
#include "rnn/rnn.hpp"
#include "transformer/transformer.hpp"

namespace evals {

/// End the program with a message: for mistakes on the command line.
[[noreturn]] inline void stop(const std::string& message) {
    eprint("{}", message);
    std::exit(1);
}

// ---------------------------------------------------------------- the story and its split

inline constexpr i64 HELDOUT_PARAGRAPH = 17;  ///< paragraphs 17..23 (the last 29% of the story) are never trained on

/// Plain ASCII, so one byte is one character.
inline std::string load_story() { return read_file(repo_path("rnn/input.txt")); }

struct Span {
    i64 start, end;
};
/// Start and end of every paragraph (one line each, separated by blank lines).
inline std::vector<Span> paragraph_spans(const std::string& text) {
    std::vector<Span> spans;
    for (std::size_t at = 0; (at = text.find_first_not_of('\n', at)) != std::string::npos;) {
        const std::size_t end = std::min(text.find('\n', at), text.size());
        spans.push_back({static_cast<i64>(at), static_cast<i64>(end)});
        at = end;
    }
    return spans;
}
/// Where the held-out part begins.
inline i64 split_offset(const std::string& text) { return paragraph_spans(text)[HELDOUT_PARAGRAPH].start; }
inline i64 paragraph_of(const std::string& text, i64 pos) {
    const std::vector<Span> spans = paragraph_spans(text);
    i64 p = 0;
    while (p + 1 < static_cast<i64>(spans.size()) && pos > spans[p].end) ++p;
    return p;
}
/// Every model uses the FULL story's 44 characters, so held-out text can always be encoded
/// (characters seen only in held-out text just get a low probability, like rare tokens in a real
/// tokenizer).
inline Vocab story_vocab() { return Vocab(load_story()); }

// ---------------------------------------------------------------- the interface

struct GenerateOptions {
    i64 n = 1;               ///< how many completions
    double temperature = 0;  ///< 0 = greedy (always the most likely character)
    i64 max_chars = 20;
    std::string stop;  ///< a completion ends before the first of these characters
    u64 seed = 0;
};

/// What the harness needs from a model. Nothing else leaks in. (A model behind an HTTP API would
/// be one more subclass.)
class Model {
  public:
    virtual ~Model() = default;
    virtual std::vector<std::string> generate(const std::string& prompt, const GenerateOptions& o = {}) = 0;
    /// log p(continuation[i] | prompt + continuation[:i]) for every character i, in nats.
    virtual std::vector<double> logprobs(const std::string& prompt, const std::string& continuation) = 0;
    /// The scores of the character after each prompt: (prompts, V).
    virtual ArrD next_char_logits(const std::vector<std::string>& prompts) = 0;

    std::vector<i64> encode(const std::string& s) const {
        std::vector<std::string> unknown;
        std::vector<i64> ids = vocab.encode(s, &unknown);
        if (!unknown.empty()) throw std::invalid_argument("not in the model's vocabulary: " + repr(unknown));
        return ids;
    }
    std::vector<i64> encode_prompt(const std::string& s) const {
        if (s.empty()) throw std::invalid_argument("the prompt needs at least one character");
        return encode(s);
    }

    std::string name;
    std::string fingerprint;  ///< changes whenever the weights change (cache key)
    Vocab vocab;
};

/// log(softmax(z)) along the last axis, without computing the log of a number that became 0.
inline ArrD log_softmax(const ArrD& z) {
    const ArrD shifted = z - max(z, -1, true);
    return shifted - log(sum(exp(shifted), -1, true));
}

/// One draw from every row of probabilities (inverse-CDF sampling): the first position whose
/// cumulative probability reaches a uniform random number.
inline std::vector<i64> sample_rows(const ArrD& p, Generator& rng) {
    std::vector<i64> picks;
    for (i64 row = 0; row < p.dim(0); ++row) {
        const double u = rng.random();
        i64 k = 0;
        for (double cumulative = p(row, 0); cumulative < u && k + 1 < p.dim(1); cumulative += p(row, k)) ++k;
        picks.push_back(k);
    }
    return picks;
}

/// The logic that all our models share. A subclass says how its State starts, how it moves on by
/// one character and which scores it gives. A state holds n sequences that run in parallel.
template <class State>
class CharLM : public Model {
  public:
    CharLM(std::string model_name, Vocab chars) { name = std::move(model_name), vocab = std::move(chars); }
    virtual State start(const std::vector<i64>& prompt, i64 n) = 0;
    virtual State step(State state, const std::vector<i64>& next) = 0;
    virtual ArrD logits(const State& state) = 0;  ///< (n, V)

    std::vector<std::string> generate(const std::string& prompt, const GenerateOptions& o = {}) override {
        Generator rng(o.seed);
        State state = start(encode_prompt(prompt), o.n);
        std::vector<std::string> out(static_cast<std::size_t>(o.n));
        std::vector<bool> done(out.size(), false);
        for (i64 t = 0; t < o.max_chars; ++t) {
            const ArrD z = logits(state);
            const std::vector<i64> next =
                o.temperature <= 0 ? argmax(z, 1).vec() : sample_rows(softmax(z / o.temperature), rng);
            for (std::size_t i = 0; i < out.size(); ++i) {
                const std::string& c = vocab[next[i]];
                if (contains(o.stop, c)) done[i] = true;
                else if (!done[i]) out[i] += c;
            }
            if (std::find(done.begin(), done.end(), false) == done.end()) break;
            state = step(std::move(state), next);
        }
        return out;
    }
    std::vector<double> logprobs(const std::string& prompt, const std::string& continuation) override {
        State state = start(encode_prompt(prompt), 1);
        std::vector<double> out;
        for (const i64 id : encode(continuation)) {
            out.push_back(log_softmax(logits(state))(0, id));
            state = step(std::move(state), {id});
        }
        return out;
    }
    ArrD next_char_logits(const std::vector<std::string>& prompts) override {
        std::vector<ArrD> rows;
        for (const std::string& p : prompts) rows.push_back(logits(start(encode_prompt(p), 1)));
        return concat(rows);
    }
};

/// A hash of the weights: the response cache is keyed on it, so retraining a model can never serve
/// stale cached answers.
inline std::string hash_weights(const std::map<std::string, const ArrD*>& arrays) {
    Hasher h(sha1);
    for (const auto& [name, a] : arrays) {
        h.update(name);
        h.update({reinterpret_cast<const char*>(a->data()), static_cast<std::size_t>(a->size()) * sizeof(double)});
    }
    return h.hexdigest().substr(0, 12);
}

// ---------------------------------------------------------------- the three models

/// The mini-GPT. State = the n token sequences (n, t); every step runs the last T tokens again (no
/// KV cache needed at this size).
class GPTModel : public CharLM<ArrI> {
  public:
    GPTModel(std::string model_name, Vocab chars, transformer::GPT<double> model)
        : CharLM(std::move(model_name), std::move(chars)), gpt(std::move(model)), T(gpt.config.block_size) {
        std::map<std::string, const ArrD*> weights;
        for (const auto& p : gpt.params()) weights[p.name] = p.value;
        fingerprint = hash_weights(weights);
    }

    ArrI start(const std::vector<i64>& prompt, i64 n) override {
        const i64 t = static_cast<i64>(prompt.size());
        return broadcast_to(ArrI({1, t}, prompt), {n, t});
    }
    ArrI step(ArrI state, const std::vector<i64>& next) override {
        return concat<i64>({state, ArrI({state.dim(0), 1}, next)}, 1);
    }
    ArrD logits(const ArrI& state) override {
        return last_logits(state.slice(-std::min(T, state.dim(1)), state.dim(1), 1));
    }

    /// The logits after the last token of every window, for equally long windows: (N, L) -> (N, V).
    ArrD last_logits(const ArrI& windows) {
        const i64 chunk = 512;  // windows per forward pass
        std::vector<ArrD> parts;
        for (i64 lo = 0; lo < windows.dim(0); lo += chunk) {
            const ArrD z = gpt.forward(windows.slice(lo, lo + chunk));
            parts.push_back(z.slice(-1, z.dim(1), 1).reshape({z.dim(0), z.dim(2)}));
        }
        return concat(parts);
    }
    /// The same for windows of any length: those of one length go through the model together.
    ArrD last_logits(const std::vector<std::vector<i64>>& windows) {
        std::map<std::size_t, std::vector<i64>> by_length;
        for (std::size_t w = 0; w < windows.size(); ++w) by_length[windows[w].size()].push_back(static_cast<i64>(w));
        ArrD out({static_cast<i64>(windows.size()), vocab.size()});
        for (const auto& [length, group] : by_length) {
            std::vector<i64> ids;
            for (const i64 w : group) ids.insert(ids.end(), windows[w].begin(), windows[w].end());
            const ArrD z =
                last_logits(ArrI({static_cast<i64>(group.size()), static_cast<i64>(length)}, std::move(ids)));
            for (std::size_t k = 0; k < group.size(); ++k) out.set_row(group[k], z.row(static_cast<i64>(k)));
        }
        return out;
    }

    /// Sliding window: every character of the continuation is predicted from the T characters right
    /// before it, all windows in one batch. (Scoring windows that don't overlap gives worse numbers:
    /// README section 9.)
    std::vector<double> logprobs(const std::string& prompt, const std::string& continuation) override {
        const std::vector<i64> ids = encode(prompt + continuation);
        const i64 first = static_cast<i64>(encode_prompt(prompt).size()), n = static_cast<i64>(ids.size());
        std::vector<std::vector<i64>> windows;
        for (i64 t = first; t < n; ++t) windows.emplace_back(ids.begin() + std::max<i64>(0, t - T), ids.begin() + t);
        const ArrD lp = log_softmax(last_logits(windows));
        std::vector<double> out;
        for (i64 t = first; t < n; ++t) out.push_back(lp(t - first, ids[t]));
        return out;
    }
    ArrD next_char_logits(const std::vector<std::string>& prompts) override {
        std::vector<std::vector<i64>> windows;
        for (const std::string& p : prompts) {
            const std::vector<i64> ids = encode_prompt(p);
            windows.emplace_back(ids.end() - std::min(T, static_cast<i64>(ids.size())), ids.end());
        }
        return last_logits(windows);
    }

    transformer::GPT<double> gpt;
    i64 T;  ///< the longest context it can read
};

/// The char-RNN. State = the hidden vectors of the n sequences, one per column: (H, n).
class RNNModel : public CharLM<ArrD> {
  public:
    RNNModel(std::string model_name, Vocab chars, rnn::RNN model)
        : CharLM(std::move(model_name), std::move(chars)), w(std::move(model.w)) {
        std::map<std::string, const ArrD*> weights;
        for (std::size_t k = 0; k < rnn::Weights::names.size(); ++k) weights[rnn::Weights::names[k]] = w.all()[k];
        fingerprint = hash_weights(weights);
    }
    ArrD start(const std::vector<i64>& prompt, i64 n) override {
        const i64 H = w.W_hh.dim(0);
        ArrD h({H, 1});
        for (const i64 id : prompt) h = step(std::move(h), {id});
        return broadcast_to(h, {H, n});  // the n sequences only part ways after the prompt
    }
    ArrD step(ArrD h, const std::vector<i64>& next) override {
        // W_xh x with a one-hot x is a column of W_xh: take one column per sequence.
        return tanh(w.W_xh.take(next, 1) + matmul(w.W_hh, h) + w.b_h.reshape({-1, 1}));
    }
    ArrD logits(const ArrD& h) override { return (matmul(w.W_hy, h) + w.b_y.reshape({-1, 1})).t(); }

    rnn::Weights w;
};

/// p(next | previous character) from smoothed counts on the training text. State = the last
/// character of each sequence.
class BigramModel : public CharLM<std::vector<i64>> {
  public:
    BigramModel(std::string model_name, Vocab chars, const std::string& text, double alpha)
        : CharLM(std::move(model_name), std::move(chars)) {
        const i64 V = vocab.size();
        ArrD counts({V, V}, alpha);
        const std::vector<i64> ids = encode(text);
        for (std::size_t i = 0; i + 1 < ids.size(); ++i) counts(ids[i], ids[i + 1]) += 1;
        logp = log(counts / sum(counts, 1, true));
        fingerprint = hash_weights({{"logp", &logp}});
    }
    std::vector<i64> start(const std::vector<i64>& prompt, i64 n) override {
        return std::vector<i64>(static_cast<std::size_t>(n), prompt.back());
    }
    std::vector<i64> step(std::vector<i64>, const std::vector<i64>& next) override { return next; }
    ArrD logits(const std::vector<i64>& state) override { return logp.take(state); }

    ArrD logp;  ///< (V, V)
};

// ---------------------------------------------------------------- training on demand

/// A model by name, with its options: "gpt@steps=300,seed=1".
struct Spec {
    std::string name, kind;  ///< "gpt-full" is a model of kind "gpt"
    Dict<std::string, std::string> options;

    i64 count(const std::string& option) const {
        const std::string& s = options.at(option);
        i64 v = 0;
        const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
        if (r.ec != std::errc() || r.ptr != s.data() + s.size() || v < 0)
            stop(f("option {} of {} needs a whole number, got {!r}", option, name, s));
        return v;
    }
    double real(const std::string& option) const {
        const std::string& s = options.at(option);
        char* end = nullptr;
        const double v = std::strtod(s.c_str(), &end);
        if (s.empty() || *end) stop(f("option {} of {} needs a number, got {!r}", option, name, s));
        return v;
    }
};
inline Spec parse_spec(const std::string& text) {
    const std::vector<Spec> known = {{"gpt", "gpt", {{"data", "train"}, {"steps", "2000"}, {"seed", "0"}}},
                                     {"gpt-full", "gpt", {{"data", "full"}, {"steps", "2000"}, {"seed", "0"}}},
                                     {"rnn", "rnn", {{"data", "train"}, {"iters", "10000"}, {"seed", "0"}}},
                                     {"bigram", "bigram", {{"data", "train"}, {"alpha", "0.1"}}}};
    const std::string name = text.substr(0, text.find('@'));
    const auto it = std::find_if(known.begin(), known.end(), [&](const Spec& s) { return s.name == name; });
    if (it == known.end())
        stop(f("unknown model {!r}; choose from gpt, gpt-full, rnn, bigram (options: gpt@steps=300,seed=1)", name));
    Spec spec = *it;
    for (const std::string& pair : split(text.substr(std::min(name.size() + 1, text.size())), ",")) {
        if (pair.empty()) continue;
        const std::string key = pair.substr(0, pair.find('='));
        if (!spec.options.contains(key))
            stop(f("unknown option {!r} for {}; options: {}", key, name, join(spec.options.keys(), ", ")));
        spec.options[key] = pair.substr(std::min(key.size() + 1, pair.size()));
    }
    return spec;
}

/// The loop of ../rnn/rnn.hpp's train() (Adagrad, truncated BPTT), without the printing and with the
/// vocabulary of the whole story.
inline rnn::RNN train_rnn(const std::string& text, const Vocab& vocab, const rnn::TrainOptions& o) {
    const std::vector<i64> data = vocab.encode(text);
    rnn::RNN model(vocab.size(), o.hidden, o.seed);
    rnn::Weights mem(vocab.size(), o.hidden);
    ArrD h({o.hidden});
    i64 p = 0;
    for (i64 it = 0; it <= o.iters; ++it) {
        if (p + o.seq_len + 1 > static_cast<i64>(data.size())) p = 0, h = ArrD({o.hidden});
        const auto at = data.begin() + p;
        rnn::RNN::Run run = model.forward({at, at + o.seq_len}, {at + 1, at + o.seq_len + 1}, h);
        const rnn::Weights g = model.backward(run.cache);
        h = std::move(run.h);
        for (std::size_t k = 0; k < g.all().size(); ++k) {
            ArrD &w = *model.w.all()[k], &m = *mem.all()[k];
            const ArrD& gk = *g.all()[k];
            for (i64 i = 0; i < w.size(); ++i) {
                const double d = std::clamp(gk[i], -o.clip, o.clip);
                m[i] += d * d;
                w[i] -= o.lr * d / std::sqrt(m[i] + 1e-8);
            }
        }
        p += o.seq_len;
    }
    return model;
}

/// Where the weights of a trained model are kept, e.g. evals/out/models/gpt_datatrain_steps300_seed0.bin
inline std::string model_path(const Spec& spec) {
    std::string file = spec.kind;
    for (const auto& [option, value] : spec.options) file += "_" + option + value;
    return repo_path("evals/out/models/" + file + ".bin");
}

/// The part of the story a model may learn from.
inline std::string training_text(const Spec& spec) {
    const std::string story = load_story(), &data = spec.options.at("data");
    if (data != "train" && data != "full")
        stop(f("option data of {} must be train or full, got {!r}", spec.name, data));
    return data == "full" ? story : story.substr(0, static_cast<std::size_t>(split_offset(story)));
}
/// Train the model that `spec` describes and save its weights.
inline void train_model(const Spec& spec) {
    const std::string text = training_text(spec);
    const Vocab vocab = story_vocab();
    const u64 seed = static_cast<u64>(spec.count("seed"));
    if (spec.kind == "gpt") {
        transformer::Config c;
        c.vocab_size = vocab.size();
        transformer::TrainOptions o;
        o.steps = spec.count("steps"), o.seed = seed, o.verbose = false;
        auto [model, history] = transformer::train(vocab.encode(text), c, o);
        transformer::save_model(model_path(spec), model, vocab, &history);
    } else {
        rnn::TrainOptions o;
        o.iters = spec.count("iters"), o.seed = seed;
        rnn::save_model(model_path(spec), train_rnn(text, vocab, o), vocab);
    }
}

/// Build the model named by `text`: load its weights, and train it first if there are none.
inline std::unique_ptr<Model> get_model(const std::string& text, bool verbose = true) {
    set_num_threads(std::min(4, num_threads()));  // our matrices are small: more threads would only wait for each other
    const Spec spec = parse_spec(text);
    const Vocab vocab = story_vocab();
    if (spec.kind == "bigram")
        return std::make_unique<BigramModel>(text, vocab, training_text(spec), spec.real("alpha"));

    const std::string path = model_path(spec);
    const bool is_gpt = spec.kind == "gpt";
    if (!file_exists(path)) {
        const i64 steps = spec.count(is_gpt ? "steps" : "iters");
        if (verbose)
            print("[models] training {} on {} text ({} chars, {} {}, ~{:.0f} s)...", text, spec.options.at("data"),
                  training_text(spec).size(), steps, is_gpt ? "steps" : "iterations",
                  static_cast<double>(steps) / (is_gpt ? 150 : 3500));
        std::fflush(stdout);
        const double t0 = now();
        train_model(spec);
        if (verbose) print("[models]   done in {:.1f} s, cached in {}", now() - t0, shown_path(path));
        std::fflush(stdout);
    }
    // The GPT was trained in single precision. Evaluate it in double precision, so that rounding
    // does not decide between two almost equal scores.
    if (is_gpt) return std::make_unique<GPTModel>(text, vocab, transformer::load_model<double>(path).model);
    return std::make_unique<RNNModel>(text, vocab, rnn::load_model(path).first);
}

/// Train those models of the list that have no weights yet, four at a time. Every training run is a
/// computation of its own, so the results are the same as one after the other.
inline void train_missing(const std::vector<std::string>& names) {
    Dict<std::string, Spec> missing;  // by path: two names can mean the same model
    for (const std::string& name : names) {
        const Spec spec = parse_spec(name);
        if (spec.kind != "bigram" && !file_exists(model_path(spec))) missing[model_path(spec)] = spec;
    }
    if (missing.empty()) return;
    print("[models] training {} models, four at a time...", missing.size());
    std::fflush(stdout);
    const double t0 = now();
    const std::vector<Spec> specs = missing.values();
    std::atomic<std::size_t> next{0};
    set_num_threads(std::min(4, num_threads()));
    parallel_for(4, 1, [&](i64, i64) {
        for (std::size_t k; (k = next++) < specs.size();) train_model(specs[k]);
    });
    print("[models]   done in {:.1f} s, cached in evals/out/models/", now() - t0);
}

}  // namespace evals
