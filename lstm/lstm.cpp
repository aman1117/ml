/// Train the from-scratch LSTM (or GRU) of lstm.hpp on the same short story as ../rnn/rnn.cpp and
/// watch its samples improve.
///
///     ./run lstm/lstm                     LSTM, saves lstm/model.bin
///     ./run lstm/lstm --cell gru          GRU, saves lstm/model_gru.bin
///     ./run lstm/lstm --hidden 128 --seq-len 50 --iters 20000
#include "lstm/lstm.hpp"

#include "common/args.hpp"
#include "common/check.hpp"
#include "common/stats.hpp"

using namespace lstm;

namespace {

template <class Cell>
void train_and_save(const std::string& text, const TrainOptions& o, double temperature, const std::string& path) {
    const double t0 = now();
    Trained<Cell> t = train<Cell>(text, o);
    const std::vector<double> last(t.losses.end() - std::min<i64>(200, static_cast<i64>(t.losses.size())),
                                   t.losses.end());
    print("\ntrained in {:.1f} s. Average loss per char over the last 200 chunks: {:.3f}", now() - t0, average(last));
    print("(the 'loss' printed above is summed over a {}-char chunk, like in rnn.cpp)", o.seq_len);

    const std::string first = utf8_prefix(text, 1);
    print("\n===== final sample (temperature {}) =====", temperature);
    print("{}{}", first, t.vocab.decode(sample(t.model, t.model.start(), t.vocab.id(first), 400, temperature)));

    save_model(path, t);
    print("\nSaved model to {}. Try: ./run lstm/generate{}", shown_path(path),
          std::is_same_v<Cell, LSTM> ? "" : " --cell gru");
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Train an LSTM or a GRU on characters, with backpropagation through time written by hand.");
    TrainOptions o;
    const std::string file =
        args.str("--file", repo_path("rnn/input.txt"), "training text, by default the same as the vanilla RNN's");
    const std::string cell = args.choice("--cell", "lstm", {"lstm", "gru"});
    o.hidden = args.integer("--hidden", o.hidden);
    o.seq_len = args.integer("--seq-len", o.seq_len, "characters per chunk");
    o.lr = args.real("--lr", o.lr);
    o.iters = args.integer("--iters", o.iters);
    o.sample_every = args.integer("--sample-every", o.sample_every, "0 = never");
    const double temperature = args.real("--temperature", 0.8, "temperature for the final sample");
    const std::string save = args.str("--save", default_path(cell), "where the trained model goes (used by generate)");
    args.done();

    const std::string text = read_file(file);
    if (cell == "lstm") train_and_save<LSTM>(text, o, temperature, save);
    else train_and_save<GRU>(text, o, temperature, save);
}
