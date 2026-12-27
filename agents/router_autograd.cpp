/// The tool router on the autograd engine (../autograd/), and how it looks at a larger scale.
///
/// 1. Equivalence: builds the same router (Linear -> ReLU -> Linear) from the engine's layers, copies the
///    weights of the hand-written router (router.hpp) into it, and checks in double precision that
///        - the logits and the loss are identical, and
///        - the automatic gradients equal our hand-written backward() for every parameter.
/// 2. The sparse view: a bag of hashed features times W1 is just a SUM of rows of W1. That operation has a name,
///    an embedding bag. Checks that it gives the same hidden layer as the dense matmul, without ever building the
///    (N, D) matrix. This is how production text classifiers (fastText, Joulin et al. 2016) handle millions of
///    hash buckets.
/// 3. Idiomatic training at a larger scale: an embedding bag over 2^16 buckets, dropout, AdamW, a validation
///    split carved out of the training set, early stopping on the validation loss, then test accuracy and
///    per-request routing latency.
///
///     ./run agents/router_autograd            (about 10 s)
#include "agents/router.hpp"
#include "autograd/nn.hpp"
#include "autograd/optim.hpp"

namespace agents_autograd {

using namespace lab;
using agents::Examples, agents::LABELS, agents::N_LABELS, agents::load_examples;

// ---------------------------------------------------------------- 1. the same router, gradients for free

class Router : public Module<double> {
  public:
    explicit Router(const agents::Router<double>& hand) : fc1(hand.D, hand.hidden), fc2(hand.hidden, N_LABELS) {
        add_child("fc1", &fc1), add_child("fc2", &fc2);
        fc1.W.node()->value = hand.fc1.W, fc1.b.node()->value = hand.fc1.b;
        fc2.W.node()->value = hand.fc2.W, fc2.b.node()->value = hand.fc2.b;
    }
    Tensor<double> operator()(const Tensor<double>& x) const { return fc2(relu(fc1(x))); }

    Linear<double> fc1, fc2;
};

bool equivalence(agents::Router<double>& hand) {
    print("1. Hand-written router == autograd router (double precision)\n");
    const Examples all = load_examples("router_train.jsonl");
    const std::vector<std::string> texts(all.texts.begin(), all.texts.begin() + 64);
    const ArrI y = all.y.slice(0, 64);
    const ArrD X = agents::featurize<double>(texts);
    const double loss = hand.loss(X, y);
    hand.backward();

    const Router automatic(hand);
    const Tensor<double> logits = automatic(Tensor<double>(X)), l = cross_entropy(logits, y);
    l.backward();

    bool ok = true;
    const auto compare = [&](const std::string& what, const std::string& name, double difference) {
        ok &= difference < 1e-10;
        print("   {:5s} {:7s} max |hand-written - autograd| = {:.1e}", what, name, difference);
    };
    compare("value", "logits", max_abs_diff(hand.logits(X), logits.value()));
    compare("value", "loss", std::fabs(loss - l.item()));
    compare("grad", "fc1.W", max_abs_diff(hand.fc1.dW, automatic.fc1.W.grad()));
    compare("grad", "fc1.b", max_abs_diff(hand.fc1.db, automatic.fc1.b.grad()));
    compare("grad", "fc2.W", max_abs_diff(hand.fc2.dW, automatic.fc2.W.grad()));
    compare("grad", "fc2.b", max_abs_diff(hand.fc2.db, automatic.fc2.b.grad()));
    print("   (the loss differs by ~1e-12 only because our hand-written loss adds 1e-12 inside the log)");
    print("   -> {}\n", ok ? "identical" : "MISMATCH");
    return ok;
}

// ---------------------------------------------------------------- 2. a bag of features is a sum of rows

/// Many bags in one flat list: bag i is ids[offsets[i] .. offsets[i + 1]). The weights are the 1/√k of
/// featurize().
template <class T>
struct Bags {
    std::vector<i64> ids, offsets;
    std::vector<T> weights;
};
template <class T>
Bags<T> bags_of(const std::vector<std::string>& texts, i64 D) {
    Bags<T> b;
    for (const std::string& text : texts) {
        const std::vector<i64> ids = agents::feature_ids(text, D);
        b.offsets.push_back(static_cast<i64>(b.ids.size()));
        b.ids.insert(b.ids.end(), ids.begin(), ids.end());
        b.weights.insert(b.weights.end(), ids.size(), static_cast<T>(1.0 / std::sqrt(static_cast<double>(ids.size()))));
    }
    return b;
}

bool embedding_bag(const agents::Router<double>& hand) {
    print("2. Bag of hashed features @ W1  ==  a sum of rows of W1 (embedding bag)\n");
    const Examples all = load_examples("router_test.jsonl");
    const std::vector<std::string> texts(all.texts.begin(), all.texts.begin() + 50);
    const ArrD dense = matmul(agents::featurize<double>(texts), hand.fc1.W);
    EmbeddingBag<double> bag(hand.D, hand.hidden, false);
    bag.W.node()->value = hand.fc1.W;  // row i = what bucket i adds to the hidden layer
    const Bags<double> b = bags_of<double>(texts, hand.D);
    const double difference = max_abs_diff(dense, bag(b.ids, b.offsets, &b.weights).value());
    const double touched = static_cast<double>(b.ids.size()) / static_cast<double>(texts.size());
    print(
        "   max |dense - embedding bag| = {:.1e}; on average a request touches {:.2f} of {} buckets, so the sparse "
        "version does {:.0f}x less work\n",
        difference, touched, hand.D, static_cast<double>(hand.D) / touched);
    return difference < 1e-10;
}

// ---------------------------------------------------------------- 3. the way it is done in practice

class BagRouter : public Module<float> {
  public:
    BagRouter(i64 D, i64 hidden, double dropout)
        : bag_(D, hidden, false), b1_(add_param("b1", ArrF({hidden}))), drop_(dropout), out_(hidden, N_LABELS) {
        add_child("bag", &bag_), add_child("drop", &drop_), add_child("out", &out_);
    }
    Tensor<float> operator()(const Bags<float>& b) const {
        return out_(drop_(relu(bag_(b.ids, b.offsets, &b.weights) + b1_)));
    }

  private:
    EmbeddingBag<float> bag_;
    Tensor<float> b1_;
    Dropout<float> drop_;
    Linear<float> out_;
};

void idiomatic() {
    const i64 D = 1 << 16, hidden = 128;
    const int epochs = 15, patience = 5;
    const std::size_t batch = 64;
    print(
        "3. Idiomatic training: embedding bag over D = 2^16 = {:,} buckets, hidden {}, dropout, AdamW, early "
        "stopping\n",
        D, hidden);
    manual_seed(0);
    const Examples all = load_examples("router_train.jsonl"), test = load_examples("router_test.jsonl");
    const std::vector<i64> order = Generator(0).permutation(all.y.size());
    const auto n_val = order.size() / 10;
    const auto pick = [&](const std::vector<i64>& idx) {
        Examples e;
        for (const i64 i : idx) e.texts.push_back(all.texts[static_cast<std::size_t>(i)]);
        e.y = all.y.take(idx);
        return e;
    };
    const Examples val = pick({order.begin(), order.begin() + static_cast<i64>(n_val)}),
                   train = pick({order.begin() + static_cast<i64>(n_val), order.end()});
    const Bags<float> val_bags = bags_of<float>(val.texts, D), test_bags = bags_of<float>(test.texts, D);

    BagRouter model(D, hidden, 0.2);
    AdamW<float> opt(model.parameters(), 3e-3, 1e-4);
    const auto accuracy = [&](const Bags<float>& bags, const ArrI& y) {
        return agents::accuracy(argmax(model(bags).value(), 1), y);
    };
    double best = std::numeric_limits<double>::infinity(), val_acc = 0;
    std::vector<ArrF> best_weights;
    int bad_epochs = 0;
    const double t0 = now();
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        model.train();
        const std::vector<i64> perm = torch_rng().randperm(static_cast<i64>(train.texts.size()));
        double loss = 0;
        for (std::size_t i = 0; i < perm.size(); i += batch) {
            const std::vector<i64> idx(perm.begin() + static_cast<i64>(i),
                                       perm.begin() + static_cast<i64>(std::min(perm.size(), i + batch)));
            std::vector<std::string> texts;
            for (const i64 j : idx) texts.push_back(train.texts[static_cast<std::size_t>(j)]);
            const Tensor<float> l = cross_entropy(model(bags_of<float>(texts, D)), train.y.take(idx));
            opt.zero_grad();
            l.backward();
            opt.step();
            loss = l.item();
        }
        model.eval();
        const NoGrad off;
        const double val_loss = cross_entropy(model(val_bags), val.y).item();
        val_acc = accuracy(val_bags, val.y);
        if (epoch <= 3 || epoch % 5 == 0)
            print("   epoch {:2d}  train loss {:.4f}  val loss {:.4f}  val acc {:.3f}", epoch, loss, val_loss, val_acc);
        if (val_loss < best - 1e-4) {
            best = val_loss, bad_epochs = 0, best_weights.clear();
            for (const Tensor<float>& p : model.parameters()) best_weights.push_back(p.value());
        } else if (++bad_epochs >= patience) {
            print("   early stop at epoch {} (val loss hasn't improved for {} epochs)", epoch, patience);
            break;
        }
    }
    const auto params = model.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) params[i].node()->value = best_weights[i];
    model.eval();
    const NoGrad off;
    const double test_acc = accuracy(test_bags, test.y);
    print("\n   trained in {:.1f} s, {:,} parameters (almost all in the bag table)", now() - t0, model.n_params());
    const agents::Trained small = agents::train({.verbose = false});
    print("   test accuracy (held-out phrasings): embedding bag {:.3f}  vs  hand-written router {:.3f}", test_acc,
          small.history.test_acc.back());
    print(
        "   note: validation accuracy {:.3f} vs test {:.3f}. The validation split comes from the SAME templates\n   as "
        "training, the test set from held-out phrasings: a validation set that doesn't look like\n"
        "   production traffic tells you nothing about it.",
        val_acc, test_acc);

    const auto route_one = [&] { return model(bags_of<float>({"Convert 3 GiB to MB"}, D)); };
    double seconds = std::numeric_limits<double>::infinity();
    for (int round = 0; round < 10; ++round) {  // the fastest round counts: other programs can only add time
        const double t1 = now();
        for (int i = 0; i < 100; ++i) route_one();
        seconds = std::min(seconds, (now() - t1) / 100);
    }
    print(
        "   routing one request takes {:.0f} µs on this CPU, vs hundreds of ms for one LLM call: that's why\n"
        "   production systems put small classifiers in front of big models",
        seconds * 1e6);
}

}  // namespace agents_autograd

int main() {
    agents::Router<double> hand;
    lab::Generator rng(1);
    for (const auto& p : hand.params()) *p.value += lab::randn(rng, p.value->shape()) * 0.05;  // biases that are not 0
    const bool same = agents_autograd::equivalence(hand), sparse = agents_autograd::embedding_bag(hand);
    agents_autograd::idiomatic();
    if (same && sparse) return 0;
    lab::print("equivalence check FAILED");
    return 1;
}
