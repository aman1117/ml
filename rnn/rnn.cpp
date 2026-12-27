/// Train the from-scratch RNN (rnn.hpp) on a short story and watch its samples improve.
///
///     ./run rnn/rnn
///     ./run rnn/rnn --hidden 128 --seq-len 50 --iters 20000
#include "rnn/rnn.hpp"

#include "common/args.hpp"

using namespace rnn;

int main(int argc, char** argv) {
    Args args(argc, argv, "Train a vanilla RNN on characters, with backpropagation through time written by hand.");
    TrainOptions o;
    const std::string file = args.str("--file", repo_path("rnn/input.txt"), "training text");
    o.hidden = args.integer("--hidden", o.hidden);
    o.seq_len = args.integer("--seq-len", o.seq_len, "characters per chunk");
    o.lr = args.real("--lr", o.lr);
    o.iters = args.integer("--iters", o.iters);
    o.sample_every = args.integer("--sample-every", o.sample_every);
    const double temperature = args.real("--temperature", 0.8, "temperature for the final sample");
    const std::string save = args.str("--save", repo_path("rnn/model.bin"), "where the trained model goes (used by generate)");
    args.done();

    const std::string text = read_file(file);
    auto [model, vocab] = train(text, o);

    const std::string first = utf8_prefix(text, 1);
    print("\n===== final sample (temperature {}) =====", temperature);
    print("{}{}", first, vocab.decode(model.sample(ArrD({o.hidden}), vocab.id(first), 400, temperature)));

    save_model(save, model, vocab);
    print("\nSaved model to {}. Try: ./run rnn/generate", shown_path(save));
}
