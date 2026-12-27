#pragma once
/// @file
/// The tool router: a tiny learned classifier, from scratch, with a hand-written backward pass.
///
///     request text --hashed bag of words--> x (D) --Linear--> ReLU --Linear--> softmax over
///         {calculator, search_docs, read_file, unit_convert, kv_memory, no_tool}
///
/// Why a router? Every agent turn starts with "does this need a tool, and which one?". A frontier LLM
/// answers that implicitly while generating; production systems often ALSO put a small, fast, cheap
/// classifier in front (to pick a tool subset, a model size, or a workflow). Here it is the one LEARNED
/// piece of the agent: ScriptedPolicy (policies.hpp) asks it which tool to use for every clause of a request,
/// and the "grounding check" guardrail (agent.hpp) asks it whether an answer given without any tool call
/// should have used one.
///
/// Features (the "hashing trick", Weinberger et al. 2009): lowercase words, numbers -> <num>, file paths ->
/// <path> + <ext:md>, plus word bigrams; each feature is hashed with crc32 into one of D buckets. No
/// vocabulary to store, and words never seen before still land somewhere.
///
/// Every layer has a hand-written backward(); gradient_check.cpp verifies them. router.cpp trains the
/// router and shows where it is wrong.

#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "agents/regex.hpp"
#include "common/archive.hpp"
#include "common/check.hpp"
#include "common/hash.hpp"
#include "common/json.hpp"
#include "common/nd.hpp"
#include "common/stats.hpp"
#include "common/text.hpp"

namespace agents {

using namespace lab;

inline const std::vector<std::string> LABELS = {"calculator", "search_docs", "read_file",
                                                "unit_convert", "kv_memory", "no_tool"};
inline const i64 N_LABELS = static_cast<i64>(LABELS.size());
inline constexpr i64 D_HASH = 2048;

// ---------------------------------------------------------------- features

inline std::vector<std::string> router_tokens(const std::string& text) {
    static const Regex token(R"([A-Za-z0-9_./\-]+|[+*/^%=?$()-])"),
        path(R"([\w\-]+(/[\w.\-]+)*\.(md|hpp|cpp|txt|json|jsonl))"), number(R"(-?\d[\d,]*(\.\d+)?(e-?\d+)?)");
    std::vector<std::string> tokens;
    for (const Match& m : token.find_all(lower(text))) {
        const std::string& t = m[0];
        if (path.matches(t)) {
            tokens.insert(tokens.end(), {"<path>", "<ext:" + t.substr(t.rfind('.') + 1) + ">"});
        } else if (number.matches(t)) {
            tokens.push_back("<num>");
        } else {
            const std::string bare = strip(t, "./-");
            tokens.push_back(bare.empty() ? t : bare);
        }
    }
    return tokens;
}

/// The buckets of a text: one per word, one per pair of neighbouring words, one for "<bias>". Two features
/// can share a bucket (a collision); a bucket counts once.
inline std::vector<i64> feature_ids(const std::string& text, i64 D = D_HASH) {
    std::vector<std::string> features = router_tokens(text);
    const std::size_t n = features.size();
    for (std::size_t i = 0; i + 1 < n; ++i) features.push_back(features[i] + "_" + features[i + 1]);
    features.push_back("<bias>");
    std::set<i64> ids;
    for (const std::string& feature : features) ids.insert(static_cast<i64>(crc32(feature)) % D);
    return {ids.begin(), ids.end()};
}

/// Texts -> X (N, D). A row holds k equal numbers and zeros. k ones would be a vector of length √k, so each
/// is 1/√k: every row has length 1, and long and short requests have the same scale.
template <class T>
Array<T> featurize(const std::vector<std::string>& texts, i64 D = D_HASH) {
    Array<T> X({static_cast<i64>(texts.size()), D});
    for (std::size_t i = 0; i < texts.size(); ++i) {
        const std::vector<i64> ids = feature_ids(texts[i], D);
        for (const i64 id : ids)
            X(static_cast<i64>(i), id) = static_cast<T>(1.0 / std::sqrt(static_cast<double>(ids.size())));
    }
    return X;
}

// ---------------------------------------------------------------- layers (forward keeps what backward needs)

/// y = x W + b.   x: (N, D_in)  W: (D_in, D_out)  b: (D_out)
template <class T>
struct Linear {
    Linear(i64 d_in, i64 d_out, Generator& rng)
        : W((randn(rng, {d_in, d_out}) * std::sqrt(2.0 / static_cast<double>(d_in))).template as<T>()), b({d_out}) {}

    Array<T> operator()(const Array<T>& x) const { return matmul(x, W) + b; }
    Array<T> forward(const Array<T>& x) {
        x_ = x;
        return (*this)(x);
    }
    Array<T> backward(const Array<T>& dy) {
        dW = matmul(x_.t(), dy);  // (D_in, N) @ (N, D_out)
        db = sum(dy, 0);
        return matmul(dy, W.t());  // (N, D_out) @ (D_out, D_in)
    }
    Array<T> W, b, dW, db;

  private:
    Array<T> x_;
};

template <class T>
struct ReLU {
    Array<T> operator()(const Array<T>& x) const { return maximum(x, T{0}); }
    Array<T> forward(const Array<T>& x) {
        on_ = (x > T{0}).template as<T>();  // 1 where x is positive, 0 elsewhere: the slope of ReLU
        return x * on_;
    }
    Array<T> backward(const Array<T>& dy) const { return dy * on_; }

  private:
    Array<T> on_;
};

template <class T>
struct Loss {
    double value;
    Array<T> dlogits;  ///< dL/d(logits)
};
/// Mean softmax cross-entropy and its gradient (p - onehot(y)) / N.
template <class T>
Loss<T> cross_entropy(const Array<T>& logits, const ArrI& y) {
    const i64 N = y.size();
    Array<T> d = softmax(logits);
    const double loss = -mean(log(pick(d, y) + static_cast<T>(1e-12)));
    for (i64 i = 0; i < N; ++i) d(i, y[i]) -= T{1};
    return {loss, d / static_cast<T>(N)};
}

/// The router's answer for one text.
struct Route {
    std::string tool;
    double p;                   ///< its probability
    std::vector<double> probs;  ///< of every label, in the order of LABELS
};

template <class T>
class Router {
  public:
    explicit Router(i64 D = D_HASH, i64 hidden = 64, u64 seed = 0) : Router(D, hidden, Generator(seed)) {}

    Array<T> forward(const Array<T>& X) { return fc2.forward(act.forward(fc1.forward(X))); }
    /// The same scores without keeping anything for backward(): safe to use from several threads.
    Array<T> logits(const Array<T>& X) const { return fc2(act(fc1(X))); }

    double loss(const Array<T>& X, const ArrI& y) {
        const auto [value, dlogits] = cross_entropy(forward(X), y);
        dlogits_ = dlogits;
        return value;
    }
    /// Gradients of the last loss(), last layer first.
    void backward() { fc1.backward(act.backward(fc2.backward(dlogits_))); }

    struct Param {
        std::string name;
        Array<T>*value, *grad;
    };
    std::vector<Param> params() {
        return {{"fc1.W", &fc1.W, &fc1.dW},
                {"fc1.b", &fc1.b, &fc1.db},
                {"fc2.W", &fc2.W, &fc2.dW},
                {"fc2.b", &fc2.b, &fc2.db}};
    }
    i64 n_params() const { return fc1.W.size() + fc1.b.size() + fc2.W.size() + fc2.b.size(); }

    ArrI predict(const Array<T>& X) const { return argmax(logits(X), 1); }
    Route route(const std::string& text) const {
        const Array<T> p = softmax(logits(featurize<T>({text}, D)));
        const i64 best = argmax(p);
        return {LABELS[best], static_cast<double>(p[best]), to_vec(p)};
    }

    i64 D, hidden;
    Linear<T> fc1;
    ReLU<T> act;
    Linear<T> fc2;

  private:
    Router(i64 D, i64 hidden, Generator rng) : D(D), hidden(hidden), fc1(D, hidden, rng), fc2(hidden, N_LABELS, rng) {}
    Array<T> dlogits_;
};

// ---------------------------------------------------------------- data, training, evaluation

struct Examples {
    std::vector<std::string> texts;
    ArrI y;  ///< the number of each text's label
};
/// Lines of {"text": ..., "label": ...}, written by make_router_data.cpp.
inline Examples load_examples(const std::string& name) {
    Examples e;
    std::vector<i64> y;
    for (const Json& row : Json::parse_lines(read_file(repo_path("agents/" + name)))) {
        e.texts.push_back(row["text"].str());
        y.push_back(std::find(LABELS.begin(), LABELS.end(), row["label"].str()) - LABELS.begin());
    }
    e.y = ArrI::from(y);
    return e;
}

/// C(i, j): how many examples of label i were given label j.
inline ArrI confusion(const ArrI& truth, const ArrI& predicted) {
    ArrI C({N_LABELS, N_LABELS});
    for (i64 i = 0; i < truth.size(); ++i) ++C(truth[i], predicted[i]);
    return C;
}
inline double accuracy(const ArrI& predicted, const ArrI& truth) { return mean(equal(predicted, truth)); }

struct TrainOptions {
    i64 hidden = 64;
    int epochs = 25;
    double lr = 3e-3;
    i64 batch = 64;
    double weight_decay = 1e-4;
    u64 seed = 0;
    bool verbose = true;
};
struct History {
    std::vector<double> loss;                            ///< of every mini-batch
    std::vector<double> train_acc, test_acc, test_loss;  ///< after every epoch
    double seconds = 0;
};
struct Trained {
    Router<float> router;
    History history;
};

/// Mini-batch Adam with decoupled weight decay on W (not on b).
inline Trained train(const TrainOptions& o = {}) {
    const Examples tr = load_examples("router_train.jsonl"), te = load_examples("router_test.jsonl");
    const ArrF Xtr = featurize<float>(tr.texts), Xte = featurize<float>(te.texts);
    Trained out{Router<float>(D_HASH, o.hidden, o.seed), {}};
    auto& [model, history] = out;

    const auto params = model.params();
    std::vector<ArrF> m, v;  // running means of the gradient and of its square
    for (const auto& p : params) m.push_back(zeros_like(*p.value)), v.push_back(zeros_like(*p.value));
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    Generator rng(o.seed);
    const double t0 = now();
    int t = 0;
    for (int epoch = 1; epoch <= o.epochs; ++epoch) {
        const std::vector<i64> order = rng.permutation(tr.y.size());
        double sum_loss = 0;
        int batches = 0;
        for (std::size_t i = 0; i < order.size(); i += static_cast<std::size_t>(o.batch), ++batches) {
            const std::vector<i64> idx(
                order.begin() + static_cast<i64>(i),
                order.begin() + static_cast<i64>(std::min(order.size(), i + static_cast<std::size_t>(o.batch))));
            history.loss.push_back(model.loss(Xtr.take(idx), tr.y.take(idx)));
            sum_loss += history.loss.back();
            model.backward();
            ++t;
            const auto fix1 = static_cast<float>(1 - std::pow(b1, t)),
                       fix2 = static_cast<float>(1 - std::pow(b2, t));  // both means start at 0
            for (std::size_t k = 0; k < params.size(); ++k) {
                ArrF& p = *params[k].value;
                const ArrF& g = *params[k].grad;
                const auto shrink = static_cast<float>(params[k].name.ends_with("W") ? o.lr * o.weight_decay : 0.0);
                for (i64 j = 0; j < p.size(); ++j) {
                    m[k][j] = static_cast<float>(b1) * m[k][j] + static_cast<float>(1 - b1) * g[j];
                    v[k][j] = static_cast<float>(b2) * v[k][j] + static_cast<float>(1 - b2) * g[j] * g[j];
                    p[j] -= shrink * p[j];
                    p[j] -= static_cast<float>(o.lr) * (m[k][j] / fix1) /
                            (std::sqrt(v[k][j] / fix2) + static_cast<float>(eps));
                }
            }
        }
        const ArrF test_logits = model.logits(Xte);
        history.train_acc.push_back(accuracy(model.predict(Xtr), tr.y));
        history.test_acc.push_back(accuracy(argmax(test_logits, 1), te.y));
        history.test_loss.push_back(cross_entropy(test_logits, te.y).value);
        if (o.verbose && (epoch <= 3 || epoch % 5 == 0))
            print("epoch {:3d} | train loss {:.4f} | train acc {:.3f} | test loss {:.4f} | test acc {:.3f}", epoch,
                  sum_loss / batches, history.train_acc.back(), history.test_loss.back(), history.test_acc.back());
    }
    history.seconds = now() - t0;
    return out;
}

inline std::string router_path() { return repo_path("agents/router.bin"); }

inline void save_router(Trained& t, const std::string& path = router_path()) {
    Archive a;
    a.put("size", std::vector<i64>{t.router.D, t.router.hidden});
    for (const auto& p : t.router.params()) a.put("param." + p.name, *p.value);
    a.put("history.loss", t.history.loss), a.put("history.train_acc", t.history.train_acc);
    a.put("history.test_acc", t.history.test_acc), a.put("history.test_loss", t.history.test_loss);
    a.put("history.seconds", t.history.seconds);
    a.save(path);
}

/// The trained router. Trains (and saves) one with the default settings if agents/router.bin doesn't exist
/// yet, so every program works from a fresh clone.
inline const Trained& load_router(bool verbose = false) {
    static const Trained trained = [&] {
        if (!file_exists(router_path())) {
            if (verbose) print("(no agents/router.bin yet: training the router, ~1 s)");
            Trained t = train({.verbose = false});
            save_router(t);
            return t;
        }
        const Archive a = Archive::load(router_path());
        const auto size = a.get<i64>("size");
        Trained t{Router<float>(size[0], size[1]), {}};
        for (const auto& p : t.router.params()) *p.value = a.get<float>("param." + p.name);
        const auto numbers = [&](const std::string& name) { return a.get<double>("history." + name).vec(); };
        t.history = {numbers("loss"), numbers("train_acc"), numbers("test_acc"), numbers("test_loss"),
                     a.number("history.seconds")};
        return t;
    }();
    return trained;
}

}  // namespace agents
