/// The same LSTM / GRU on the autograd engine (../autograd/): write only the forward pass, get the
/// gradients for free.
///
/// 1. Verifies that the engine's layers compute exactly our equations. Here every example is a ROW,
///    so the matrices stand on the right (x Wx instead of W_xh x):
///      LSTM (gate order i, f, g, o):
///          i, f, g, o = the four blocks of  x Wx + bx + h Wh + bh
///          c' = σ(f) ⊙ c + σ(i) ⊙ tanh(g),   h' = σ(o) ⊙ tanh(c')
///      GRU (gate order r, z, n):
///          r, z = σ(x Wxr + bxr + h Whr + bhr), σ(...)
///          n    = tanh(x Wxn + bxn + r ⊙ (h Whn + bhn))    <- r is applied AFTER Whn
///          h'   = (1 - z) ⊙ n + z ⊙ h
///    by re-implementing them with explicit loops over plain arrays. nn.LSTM and nn.GRU of PyTorch
///    use the same equations and the same gate order; they store every matrix transposed.
/// 2. Copies the weights of our hand-written LSTM and GRU (lstm.hpp) into the engine's layers and
///    checks that autograd gives the same gradients as our hand-written BPTT, including the
///    gradients for the initial state (h0, c0).
/// 3. Trains a CharLSTM (Embedding -> LSTM -> Linear) with Adam, truncated BPTT (detach BOTH h and
///    c) and clipping by global norm, then samples text.
///
///     ./run lstm/lstm_autograd
///     ./run lstm/lstm_autograd --cell gru
#include <memory>

#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "common/args.hpp"
#include "common/parallel.hpp"
#include "lstm/lstm.hpp"

namespace lstm_autograd {

using namespace lab;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::logic_error("check failed: " + what);
}

// ---------------------------------------------------------------- 1. equations

/// The memory of a batch of sequences, one row each. A GRU has no c.
struct Memory {
    ArrF h, c;
};

/// One LSTM step, written out. x: (B, I), h and c: (B, H).
Memory lstm_step(const LSTM<float>& layer, const ArrF& x, const Memory& before) {
    const i64 H = layer.hidden();
    const ArrF gates = matmul(x, layer.Wx.value()) + layer.bx.value() + matmul(before.h, layer.Wh.value()) +
                       layer.bh.value();  // (B, 4H)
    const auto block = [&](i64 k) { return gates.slice(k * H, (k + 1) * H, 1); };
    const ArrF i = sigmoid(block(0)), f = sigmoid(block(1)), g = tanh(block(2)), o = sigmoid(block(3));
    const ArrF c = f * before.c + i * g;
    return {o * tanh(c), c};
}
/// One GRU step, written out.
Memory gru_step(const GRU<float>& layer, const ArrF& x, const Memory& before) {
    const i64 H = layer.hidden();
    const ArrF from_x = matmul(x, layer.Wx.value()) + layer.bx.value();         // (B, 3H): r, z, n votes from the input
    const ArrF from_h = matmul(before.h, layer.Wh.value()) + layer.bh.value();  // (B, 3H): ... and from the memory
    const auto block = [&](const ArrF& a, i64 k) { return a.slice(k * H, (k + 1) * H, 1); };
    const ArrF r = sigmoid(block(from_x, 0) + block(from_h, 0)), z = sigmoid(block(from_x, 1) + block(from_h, 1));
    const ArrF n = tanh(block(from_x, 2) + r * block(from_h, 2));  // r scales (h Whn + bhn)
    return {(1.0f - z) * n + z * before.h, {}};
}

/// Run a layer over x (B, T, I) at once, and `step` in a loop over time: both must give the same.
template <class Layer, class Step>
bool same_as_loop(const Layer& layer, Step step, const ArrF& x, Memory memory) {
    const auto out =
        layer(Tensor<float>(x), Tensor<float>(memory.h), memory.c.empty() ? Tensor<float>() : Tensor<float>(memory.c));
    bool same = true;
    for (i64 t = 0; t < x.dim(1); ++t) {
        memory = step(layer, x.take({t}, 1).reshape({x.dim(0), x.dim(2)}), memory);
        same &= allclose(out.all.value().take({t}, 1).reshape(memory.h.shape()), memory.h, 1e-5, 1e-6);
    }
    return same && allclose(out.h.value(), memory.h, 1e-5, 1e-6) &&
           (memory.c.empty() || allclose(out.c.value(), memory.c, 1e-5, 1e-6));
}

void check_equations() {
    manual_seed(0);
    const i64 B = 3, T = 10, I = 5, H = 7;
    const auto shape = [](const auto& a) { return shape_str(a.shape()); };

    const LSTM<float> cell(I, H);
    const ArrF x = init_normal<float>({B, I}), h = init_normal<float>({B, H}), c = init_normal<float>({B, H});
    const auto [h1, c1] = cell.cell(Tensor<float>(x), Tensor<float>(h), Tensor<float>(c));
    const Memory by_hand = lstm_step(cell, x, {h, c});
    require(allclose(h1.value(), by_hand.h, 1e-5, 1e-6) && allclose(c1.value(), by_hand.c, 1e-5, 1e-6),
            "one LSTM step");
    print("one step of the LSTM layer matches the hand-written equations (gate order i, f, g, o) ✔");

    const LSTM<float> lstm(I, H);
    const ArrF xs = init_normal<float>({B, T, I}), h0 = init_normal<float>({B, H}), c0 = init_normal<float>({B, H});
    require(same_as_loop(lstm, lstm_step, xs, {h0, c0}), "LSTM over time");
    const auto out = lstm(Tensor<float>(xs), Tensor<float>(h0), Tensor<float>(c0));
    print("the LSTM layer matches an explicit loop over time ✔");
    print("  Wx {} = (I, 4H), Wh {} = (H, 4H)", shape(lstm.Wx), shape(lstm.Wh));
    print("  output (B, T, H) = {}, last h and c (B, H) = {} and {}", shape(out.all), shape(out.h), shape(out.c));

    const GRU<float> gru(I, H);
    require(same_as_loop(gru, gru_step, xs, {h0, {}}), "GRU over time");
    print("the GRU layer matches an explicit loop (gate order r, z, n; r ⊙ (h Whn + bhn)) ✔");
    print("  Wx {} = (I, 3H): 3 blocks instead of the LSTM's 4\n", shape(gru.Wx));
}

// ---------------------------------------------------------------- 2. gradients

/// Give a layer the weights of a hand-written model. That model multiplies columns (W x), the engine
/// rows (x W), so every matrix is transposed.
void copy_weights(const lstm::LSTM::Weights& from, LSTM<double>& to) {
    to.Wx.value() = from.W_xh.t(), to.Wh.value() = from.W_hh.t();
    to.bx.value() = from.b_h;  // our single b_h = bx + bh
    to.bh.value().fill(0);
}
void copy_weights(const lstm::GRU::Weights& from, GRU<double>& to) {
    to.Wx.value() = from.W_xh.t(), to.Wh.value() = from.W_hh.t();
    to.bx.value() = from.b_xh, to.bh.value() = from.b_hh;
}

/// The same gradient computed twice.
struct Gradient {
    std::string name;
    ArrD ours, automatic;
};
std::vector<Gradient> bias_gradients(const lstm::LSTM::Weights& g, const LSTM<double>& layer) {
    return {{"b_h", g.b_h, layer.bx.grad()}};
}
std::vector<Gradient> bias_gradients(const lstm::GRU::Weights& g, const GRU<double>& layer) {
    return {{"b_xh", g.b_xh, layer.bx.grad()}, {"b_hh", g.b_hh, layer.bh.grad()}};
}

/// Copy a hand-written model into the engine and compare autograd with our backward().
template <class Cell, class Layer>
void check_against_hand_written() {
    Generator rng(0);
    const i64 V = 6, H = 5;
    const std::size_t T = 8;
    Cell by_hand(V, H);
    for (ArrD* p : by_hand.w.all()) *p = randn(rng, p->shape()) * 0.5;  // non-trivial weights so every path matters
    const std::vector<i64> inputs = rng.integers(0, V, T), targets = rng.integers(0, V, T);
    typename Cell::State state = by_hand.start();
    for (ArrD* s : state.all()) *s = randn(rng, {H}) * 0.5;
    typename Cell::Grads grads = by_hand.backward(lstm::forward(by_hand, inputs, targets, state).cache);

    Layer layer(V, H);
    Linear<double> head(H, V);
    copy_weights(by_hand.w, layer);
    head.W.value() = by_hand.w.W_hy.t(), head.b.value() = by_hand.w.b_y;

    const ArrD x = one_hot<double>(ArrI::from(inputs), V).reshape({1, static_cast<i64>(T), V});  // one-hot, like ours
    std::vector<Tensor<double>> start;
    for (const ArrD* s : state.all()) start.push_back(parameter(s->reshape({1, H})));
    const auto out = layer(Tensor<double>(x), start[0], start.size() > 1 ? start[1] : Tensor<double>());
    const Tensor<double> average = cross_entropy(head(out.all.reshape({static_cast<i64>(T), H})), ArrI::from(targets));
    (average * static_cast<double>(T)).backward();  // our loss is the SUM over the steps

    std::vector<Gradient> all = {{"W_xh", grads.w.W_xh, layer.Wx.grad().t()},
                                 {"W_hh", grads.w.W_hh, layer.Wh.grad().t()},
                                 {"W_hy", grads.w.W_hy, head.W.grad().t()},
                                 {"b_y", grads.w.b_y, head.b.grad()}};
    for (const Gradient& g : bias_gradients(grads.w, layer)) all.push_back(g);
    const auto ours = grads.state.all();
    for (std::size_t k = 0; k < start.size(); ++k)
        all.push_back({k == 0 ? "h0" : "c0", *ours[k], start[k].grad().reshape({H})});
    std::vector<std::string> names;
    for (const Gradient& g : all) {
        require(allclose(g.automatic, g.ours, 1e-5, 1e-10), std::string(Cell::name) + " gradient of " + g.name);
        names.push_back(g.name);
    }
    print("autograd == our hand-written {} BPTT ✔  ({})", upper(Cell::name), join(names, ", "));
}

// ---------------------------------------------------------------- 3. training

std::unique_ptr<Recurrent<float>> make_layer(const std::string& cell, i64 in, i64 hidden) {
    if (cell == "lstm") return std::make_unique<LSTM<float>>(in, hidden);
    return std::make_unique<GRU<float>>(in, hidden);
}

/// Embedding -> LSTM or GRU -> Linear.
class CharModel : public Module<float> {
  public:
    /// The memory (h, c), (B, H) each; c stays empty for a GRU. A new State starts from zeros.
    struct State {
        Tensor<float> h, c;
    };
    CharModel(i64 vocab, const std::string& cell, i64 embed = 32, i64 hidden = 128)
        : embed_(vocab, embed), rnn_(make_layer(cell, embed, hidden)), head_(hidden, vocab) {
        add_child("embed", &embed_), add_child("rnn", rnn_.get()), add_child("head", &head_);
        if (cell != "lstm") return;
        // Forget-gate bias = 1 (the default is a small random bias). The gate order is i, f, g, o, so
        // the f block is [H, 2H); the two biases add up.
        rnn_->bx.value().set_slice(hidden, ones<float>({hidden}));
        rnn_->bh.value().set_slice(hidden, zeros<float>({hidden}));
    }
    /// Ids (B, T) -> scores (B, T, V). `state` comes in from the previous chunk and leaves updated.
    Tensor<float> operator()(const ArrI& idx, State& state) const {
        const auto out = (*rnn_)(embed_(idx), state.h, state.c);
        state = {out.h, out.c};
        return head_(out.all);
    }
    std::vector<i64> sample(i64 start, i64 n, double temperature = 1.0) const {
        const NoGrad no_grad;
        State state;
        std::vector<i64> out = {start};
        for (i64 k = 0; k < n; ++k) {
            const Tensor<float> scores = (*this)(ArrI({1, 1}, std::vector<i64>{out.back()}), state);
            out.push_back(torch_rng().multinomial(
                std::span<const float>(softmax(scores.value() / static_cast<float>(temperature)).vec())));
        }
        return out;
    }

  private:
    Embedding<float> embed_;
    std::unique_ptr<Recurrent<float>> rnn_;
    Linear<float> head_;
};

struct Options {
    std::string cell = "lstm";
    i64 hidden = 128, seq_len = 50, batch = 32, steps = 1500;
    double lr = 3e-3, temperature = 0.8;
};

void train(const std::string& text, const Options& o) {
    manual_seed(0);
    const Vocab vocab(text);
    const std::vector<i64> data = vocab.encode(text);

    // Split the text into `batch` parallel streams, read in consecutive chunks, so the state can
    // carry context from one chunk to the next.
    const i64 n = (static_cast<i64>(data.size()) - 1) / o.batch;
    const ArrI xs({o.batch, n}, std::vector<i64>(data.begin(), data.begin() + n * o.batch));
    const ArrI ys({o.batch, n}, std::vector<i64>(data.begin() + 1, data.begin() + n * o.batch + 1));

    CharModel model(vocab.size(), o.cell, 32, o.hidden);
    Adam<float> opt(model.parameters(), o.lr);
    print("Char{}: vocab {}, params {:,}", upper(o.cell), vocab.size(), model.n_params());

    CharModel::State state;
    i64 pos = 0;
    for (i64 step = 0; step <= o.steps; ++step) {
        if (pos + o.seq_len > n) state = {}, pos = 0;  // end of the streams: reset the memory
        const ArrI x = xs.slice(pos, pos + o.seq_len, 1), y = ys.slice(pos, pos + o.seq_len, 1);
        pos += o.seq_len;

        // Truncated BPTT: keep the numbers, drop the graph. Forgetting to detach c is a classic bug.
        if (state.h.defined()) state.h = state.h.detach();
        if (state.c.defined()) state.c = state.c.detach();

        const Tensor<float> loss = cross_entropy(model(x, state), y);
        opt.zero_grad();
        loss.backward();
        clip_grad_norm(model.parameters(), 1.0);
        opt.step();
        if (step % 250 == 0) print("step {:5d}  loss/char {:.3f}", step, loss.item());
    }
    print("\n===== sample (temperature {}) =====", o.temperature);
    print("{}", vocab.decode(model.sample(data[0], 400, o.temperature)));
}

}  // namespace lstm_autograd

int main(int argc, char** argv) {
    using namespace lstm_autograd;
    Args args(argc, argv,
              "Check the engine's LSTM and GRU against our equations and gradients, then train a character model.");
    Options o;
    const std::string file = args.str("--file", repo_path("rnn/input.txt"), "training text");
    o.cell = args.choice("--cell", o.cell, {"lstm", "gru"});
    o.hidden = args.integer("--hidden", o.hidden);
    o.seq_len = args.integer("--seq-len", o.seq_len, "characters per chunk");
    o.batch = args.integer("--batch", o.batch, "streams read side by side");
    o.steps = args.integer("--steps", o.steps);
    o.lr = args.real("--lr", o.lr);
    o.temperature = args.real("--temperature", o.temperature, "temperature for the final sample");
    args.done();
    set_num_threads(1);  // small matrices: more threads would only wait for each other

    check_equations();
    check_against_hand_written<lstm::LSTM, LSTM<double>>();
    check_against_hand_written<lstm::GRU, GRU<double>>();
    print();
    train(read_file(file), o);
}
