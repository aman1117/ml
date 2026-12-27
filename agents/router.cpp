/// Train the tool router (router.hpp) on the synthetic requests, then show how good it is and where it fails.
///
///     ./run agents/router                              (about 1 s)
///     ./run agents/router --hidden 32 --epochs 10
#include "agents/router.hpp"

#include "common/args.hpp"

using namespace agents;

int main(int argc, char** argv) {
    Args args(argc, argv, "Train the tool router: hashed bag of words -> two linear layers -> softmax over 6 labels.");
    TrainOptions o;
    o.hidden = args.integer("--hidden", o.hidden, "hidden units");
    o.epochs = static_cast<int>(args.integer("--epochs", o.epochs));
    o.lr = args.real("--lr", o.lr, "learning rate");
    o.batch = args.integer("--batch", o.batch, "requests per step");
    o.weight_decay = args.real("--weight-decay", o.weight_decay);
    o.seed = static_cast<u64>(args.integer("--seed", 0));
    args.done();

    const Examples tr = load_examples("router_train.jsonl"), te = load_examples("router_test.jsonl");
    Router<float> fresh(D_HASH, o.hidden);
    print("data: {} train / {} test requests, {} labels (test uses held-out phrasings)", tr.y.size(), te.y.size(),
          N_LABELS);
    print("model: hashed BoW (D={0}) -> Linear({0},{1}) -> ReLU -> Linear({1},{2}) -> softmax  ({3:,} parameters)",
          D_HASH, o.hidden, N_LABELS, fresh.n_params());
    const std::vector<std::string> some(tr.texts.begin(), tr.texts.begin() + 256);
    print("first loss should be ≈ ln({}) = {:.3f}: {:.3f}\n", N_LABELS, std::log(static_cast<double>(N_LABELS)),
          fresh.loss(featurize<float>(some), tr.y.slice(0, 256)));

    Trained trained = train(o);
    const Router<float>& model = trained.router;
    print("\ntrained in {:.1f} s", trained.history.seconds);

    const ArrI pred = model.predict(featurize<float>(te.texts)), C = confusion(te.y, pred);
    const ArrI in_class = sum(C, 1), in_answer = sum(C, 0);
    print("\ntest accuracy {:.3f}   (always predicting the most common label: {:.3f})\n", accuracy(pred, te.y),
          static_cast<double>(max(in_class)) / static_cast<double>(te.y.size()));

    const std::size_t w = std::max_element(LABELS.begin(), LABELS.end(), [](const auto& a, const auto& b) {
                              return a.size() < b.size();
                          })->size();
    const std::string margin(w + 2, ' ');
    const auto cells = [](auto cell) {
        std::vector<std::string> out;
        for (i64 j = 0; j < N_LABELS; ++j) out.push_back(cell(j));
        return join(out, " ");
    };
    const auto share = [](i64 a, i64 b) { return static_cast<double>(a) / static_cast<double>(std::max<i64>(1, b)); };
    print("{}predicted →", margin);
    print("{}{}  recall", margin, cells([](i64 j) { return f("{:>6s}", LABELS[j].substr(0, 6)); }));
    for (i64 i = 0; i < N_LABELS; ++i)
        print("{}  {}  {:.2f}", rjust(LABELS[i], w), cells([&](i64 j) { return f("{:6d}", C(i, j)); }),
              share(C(i, i), in_class[i]));
    print("{}  {}", rjust("precision", w), cells([&](i64 j) { return f("{:6.2f}", share(C(j, j), in_answer[j])); }));

    std::vector<i64> wrong;
    for (i64 i = 0; i < pred.size(); ++i)
        if (pred[i] != te.y[i]) wrong.push_back(i);
    if (!wrong.empty()) {
        print("\nsome mistakes ({} total):", wrong.size());
        for (std::size_t k = 0; k < std::min<std::size_t>(8, wrong.size()); ++k)
            print("  true {:12s} pred {:12s} {!r}", LABELS[te.y[wrong[k]]], LABELS[pred[wrong[k]]], te.texts[wrong[k]]);
    }
    print("\nrouting a few new requests:");
    for (const std::string q : {"Find the parameter count of the mini-GPT in the docs, then multiply it by 4",
                                "multiply it by 4", "convert 3 GiB to MB", "What is my favorite optimizer?",
                                "How many lines does rnn/input.txt have?", "thanks a lot!"}) {
        const Route r = model.route(q);
        print("  {:12s} {:5.2f}  {}", r.tool, r.p, q);
    }
    save_router(trained);
    print("\nsaved {}", shown_path(router_path()));
}
