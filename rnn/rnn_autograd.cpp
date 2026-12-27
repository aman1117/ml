/// The same character-level RNN on the autograd engine (../autograd/): write only the forward pass,
/// get backpropagation through time for free.
///
/// 1. Checks that the engine's RNN layer computes exactly
///        h_t = tanh(x_t Wx + bx + h_{t-1} Wh + bh)
///    by writing it again as an explicit loop.
/// 2. Trains a CharRNN (Embedding -> RNN -> Linear) with Adam, using truncated BPTT and clipping by
///    the global gradient norm, then samples text.
///
/// Vectors are rows here (x W + b), so every matrix is the transpose of the one in rnn.hpp. An
/// Embedding(V, E) picks one row of a (V, E) table: the same as multiplying a one-hot vector by it,
/// i.e. the W_xh lookup in rnn.hpp.
///
///     ./run rnn/rnn_autograd
#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "common/args.hpp"
#include "common/parallel.hpp"
#include "common/vocab.hpp"

using namespace lab;

namespace {

void check_rnn_layer() {
    manual_seed(0);
    const i64 B = 3, T = 10, I = 5, H = 7;
    const RNN<float> rnn(I, H);
    const ArrF x = init_normal<float>({B, T, I}), h0 = init_normal<float>({B, H});
    const auto layer = rnn(Tensor<float>(x), Tensor<float>(h0));

    std::vector<ArrF> all;
    ArrF h = h0;
    for (i64 t = 0; t < T; ++t) {
        const ArrF x_t = x.slice(t, t + 1, 1).reshape({B, I});  // step t of every sequence
        h = tanh(matmul(x_t, rnn.Wx.value()) + rnn.bx.value() + matmul(h, rnn.Wh.value()) + rnn.bh.value());
        all.push_back(h);
    }
    if (!allclose(layer.all.value(), stack(all, 1), 1e-5, 1e-6) || !allclose(layer.h.value(), h, 1e-5, 1e-6))
        throw std::logic_error("the RNN layer and the explicit loop disagree");
    print("The RNN layer matches the hand-written equations ✔");
    print("  output shape (B, T, H) = {}, last memory shape (B, H) = {}\n", shape_str(layer.all.shape()),
          shape_str(layer.h.shape()));
}

class CharRNN : public Module<float> {
  public:
    CharRNN(i64 vocab, i64 embed, i64 hidden) : embed_(vocab, embed), rnn_(embed, hidden), head_(hidden, vocab) {
        add_child("embed", &embed_), add_child("rnn", &rnn_), add_child("head", &head_);
    }
    struct Output {
        Tensor<float> logits;  ///< (B, T, V)
        Tensor<float> h;       ///< the memory after the last step, (B, H)
    };
    /// Read idx (B, T), starting from the memory h (left out: zeros).
    Output operator()(const ArrI& idx, const Tensor<float>& h = {}) const {
        const auto run = rnn_(embed_(idx), h);
        return {head_(run.all), run.h};
    }
    /// Write n characters after the first one, feeding each prediction back as the next input.
    std::vector<i64> sample(i64 first, i64 n, double temperature = 1.0) const {
        const NoGrad no_grad;
        std::vector<i64> ids = {first};
        Tensor<float> h;
        for (i64 k = 0; k < n; ++k) {
            const Output out = (*this)(ArrI({1, 1}, ids.back()), h);  // one sequence of one character
            h = out.h;
            const ArrF p = softmax(out.logits.value() / static_cast<float>(temperature));
            ids.push_back(torch_rng().multinomial(std::span<const float>(p.vec())));
        }
        return ids;
    }

  private:
    Embedding<float> embed_;
    RNN<float> rnn_;
    Linear<float> head_;
};

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Train a character-level RNN with automatic gradients.");
    const std::string file = args.str("--file", repo_path("rnn/input.txt"), "training text");
    const i64 hidden = args.integer("--hidden", 128);
    const i64 seq_len = args.integer("--seq-len", 50, "characters per chunk");
    const i64 batch = args.integer("--batch", 32, "how many places of the text are read at the same time");
    const i64 steps = args.integer("--steps", 1500);
    const double lr = args.real("--lr", 3e-3), temperature = args.real("--temperature", 0.8);
    args.done();
    set_num_threads(4);  // the matrices are small: more threads would only wait for each other

    check_rnn_layer();

    manual_seed(0);
    const std::string text = read_file(file);
    const Vocab vocab(text);
    const std::vector<i64> data = vocab.encode(text);

    // Cut the text into `batch` parallel streams. Each stream is read in consecutive chunks, so the
    // memory can carry context from one chunk to the next.
    const i64 n = (static_cast<i64>(data.size()) - 1) / batch;
    const ArrI xs({batch, n}, std::vector<i64>(data.begin(), data.begin() + batch * n));
    const ArrI ys({batch, n}, std::vector<i64>(data.begin() + 1, data.begin() + batch * n + 1));  // the next characters

    CharRNN model(vocab.size(), 32, hidden);
    Adam<float> opt(model.parameters(), lr);
    print("vocab {}, params {:,}", vocab.size(), model.n_params());

    Tensor<float> h;
    i64 pos = 0;
    for (i64 step = 0; step <= steps; ++step) {
        if (pos + seq_len > n) h = {}, pos = 0;  // end of the streams: reset the memory
        const ArrI x = xs.slice(pos, pos + seq_len, 1), y = ys.slice(pos, pos + seq_len, 1);
        pos += seq_len;

        if (h.defined()) h = h.detach();  // truncated BPTT: keep the values, drop the graph
        const CharRNN::Output out = model(x, h);
        h = out.h;
        const Tensor<float> loss = cross_entropy(out.logits, y);

        opt.zero_grad();
        loss.backward();
        clip_grad_norm(model.parameters(), 1.0);
        opt.step();

        if (step % 250 == 0) print("step {:5d}  loss/char {:.3f}", step, loss.item());
    }

    print("\n===== sample (temperature {}) =====", temperature);
    print("{}", vocab.decode(model.sample(data[0], 400, temperature)));
}
