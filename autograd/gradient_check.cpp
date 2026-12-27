/// Gradient check for the whole engine: every operation of tensor.hpp and every layer of nn.hpp
/// against central differences, in double precision:
///
///     dL/dx  ~  (L(x + eps) - L(x - eps)) / (2 eps)
///
/// The loss of every test is L = sum(R * output) with fixed random numbers R, so that each output
/// entry receives a different gradient. A plain sum would hide mistakes: the outputs of a softmax
/// always sum to 1, so with L = sum(output) the right gradient is 0 and a broken pullback that
/// also gives 0 would pass. Section 12 shows exactly that.
///
/// It also checks the rules of the graph (what is kept, what is freed, what is an error), hooks and
/// the profiler, the optimizers against their formulas written out by hand, and the check itself:
/// pullbacks with a deliberate mistake must be caught. Try it on the engine: break a line in
/// tensor.hpp and re-run.
///
///     ./run autograd/gradient_check
#include <chrono>
#include <thread>

#include "autograd/nn.hpp"
#include "autograd/optim.hpp"
#include "common/check.hpp"
#include "common/text.hpp"

using namespace lab;
using T = Tensor<double>;
using Output = std::function<T()>;

// ---------------------------------------------------------------- the check

/// Random inputs that need a gradient, always the same ones in every run.
Generator& numbers() {
    static Generator rng(0);
    return rng;
}
T input(Shape s) { return parameter(randn(numbers(), std::move(s))); }
T positive(Shape s) { return parameter(uniform(numbers(), 0.5, 2.0, std::move(s))); }

T weighted_sum(const T& y) {
    Generator rng(1);
    return sum(y * randn(rng, y.shape()));
}
T plain_sum(const T& y) { return sum(y); }

/// The largest difference between two gradients, relative to their largest entry.
double relative_error(const ArrD& a, const ArrD& b) {
    double difference = 0, largest = 1e-4;  // below that, rounding errors would dominate
    for (i64 i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        difference = std::max(difference, std::fabs(a[i] - b[i]));
        largest = std::max({largest, std::fabs(a[i]), std::fabs(b[i])});
    }
    return difference / largest;
}

/// Compare backward() with nudging every number of every input. `output` recomputes its result
/// from the current values of the inputs (a Tensor is a handle: copies share the same numbers).
double gradient_error(const std::vector<T>& inputs, const Output& output, T (*loss)(const T&) = weighted_sum) {
    for (T x : inputs) x.zero_grad();
    loss(output()).backward();
    const double eps = 1e-5;
    double worst = 0;
    for (T x : inputs) {
        const NoGrad off;  // nudging only needs the value of the loss
        ArrD numerical(x.shape());
        for (i64 i = 0; i < x.size(); ++i) {
            const double old = x.value()[i];
            x.value()[i] = old + eps;
            const double up = loss(output()).item();
            x.value()[i] = old - eps;
            const double down = loss(output()).item();
            x.value()[i] = old;
            numerical[i] = (up - down) / (2 * eps);
        }
        worst = std::max(worst, relative_error(x.has_grad() ? x.grad() : ArrD(x.shape()), numerical));
    }
    return worst;
}

void check(Checks& c, const std::string& name, const std::vector<T>& inputs, const Output& output) {
    const double error = gradient_error(inputs, output);
    c.report(name, error < 1e-6, f("error {:.0e}", error));
}

// ---------------------------------------------------------------- tensor.hpp

void arithmetic(Checks& c) {
    c.section("1. Arithmetic, with broadcasting");
    const T a = input({2, 3}), b = positive({2, 3}), row = positive({3}), column = positive({2, 1}), number = positive({});
    const ArrD plain = randn(numbers(), {2, 3});
    check(c, "a + b", {a, b}, [=] { return a + b; });
    check(c, "a - b", {a, b}, [=] { return a - b; });
    check(c, "a * b", {a, b}, [=] { return a * b; });
    check(c, "a / b", {a, b}, [=] { return a / b; });
    check(c, "(2, 3) + (3): one row used for every row", {a, row}, [=] { return a + row; });
    check(c, "(2, 3) * (2, 1): one column used for every column", {a, column}, [=] { return a * column; });
    check(c, "(2, 1) - (3): both are repeated", {column, row}, [=] { return column - row; });
    check(c, "(2, 3) / (): one number used for every entry", {a, number}, [=] { return a / number; });
    check(c, "with constants: 2 + a, 1 - a, a - 3, 4 a, a / 5, -a", {a}, [=] { return (2.0 + a) * (1.0 - a) + (a - 3.0) * (4.0 * a) - a / 5.0 + -a; });
    check(c, "with plain arrays: a + A, a - A, a * A", {a}, [=] { return (a + plain) * (a - plain) + a * plain; });
}

void functions(Checks& c) {
    c.section("2. Functions of one number");
    const T x = input({8}), p = positive({8});
    check(c, "relu", {x}, [=] { return relu(x); });
    check(c, "tanh", {x}, [=] { return tanh(x); });
    check(c, "sigmoid", {x}, [=] { return sigmoid(x); });
    check(c, "exp", {x}, [=] { return exp(x); });
    check(c, "log", {p}, [=] { return log(p); });
    check(c, "sqrt", {p}, [=] { return sqrt(p); });
    check(c, "square", {x}, [=] { return square(x); });
    check(c, "abs", {x}, [=] { return abs(x); });
    check(c, "pow", {p}, [=] { return pow(p, 2.5); });
    check(c, "gelu (the tanh form)", {x}, [=] { return gelu(x); });
    check(c, "gelu_exact", {x}, [=] { return gelu_exact(x); });
    check(c, "silu", {x}, [=] { return silu(x); });
    check(c, "log_sigmoid", {x}, [=] { return log_sigmoid(x); });
}

void shapes(Checks& c) {
    c.section("3. Moving numbers around");
    const T m = input({4, 3}), n = input({4, 2}), cube = input({2, 3, 4}), other = input({2, 3, 4});
    const Mask mask({4, 1}, {0, 1, 0, 1});
    check(c, "reshape", {m}, [=] { return m.reshape({2, -1}); });
    check(c, "t", {m}, [=] { return m.t(); });
    check(c, "swapaxes", {cube}, [=] { return cube.swapaxes(0, 2); });
    check(c, "permute", {cube}, [=] { return cube.permute({2, 0, 1}); });
    check(c, "slice of rows", {m}, [=] { return m.slice(1, 3); });
    check(c, "slice of the middle axis, positions from the end", {cube}, [=] { return cube.slice(-2, -1, 1); });
    check(c, "slice with positions outside the axis (cut off, as for arrays)", {m}, [=] { return concat<double>({m.slice(2, 99), m.slice(-99, 2)}); });
    check(c, "take with repeats and a negative position", {m}, [=] { return m.take({2, 0, 2, -1}); });
    check(c, "take along the last axis", {cube}, [=] { return cube.take({3, 3, 0}, -1); });
    check(c, "concat", {m, n}, [=] { return concat<double>({m, n}, 1); });
    check(c, "stack", {cube, other}, [=] { return stack<double>({cube, other}, 1); });
    check(c, "masked_fill, one mask column for every column", {m}, [=] { return masked_fill(m, mask, -5); });
    check(c, "gather_last", {m}, [=] { return gather_last(m, ArrI::of({2, 0, 0, 1})); });
}

void products(Checks& c) {
    c.section("4. Sums and products");
    const T m = input({3, 4}), cube = input({2, 3, 4});
    const T W = input({4, 2}), many = input({2, 4, 2}), wide = input({5, 1, 4, 2}), b = input({2});
    check(c, "sum", {m}, [=] { return sum(m); });
    check(c, "mean", {m}, [=] { return mean(m); });
    check(c, "sum over the first axis", {cube}, [=] { return sum(cube, 0); });
    check(c, "sum over the middle axis, kept as size 1", {cube}, [=] { return sum(cube, 1, true); });
    check(c, "mean over the last axis", {cube}, [=] { return mean(cube, -1); });
    check(c, "max over the middle axis", {cube}, [=] { return max(cube, 1); });
    check(c, "matmul (3, 4) @ (4, 2)", {m, W}, [=] { return matmul(m, W); });
    check(c, "matmul (2, 3, 4) @ (4, 2): one matrix for the batch", {cube, W}, [=] { return matmul(cube, W); });
    check(c, "matmul (2, 3, 4) @ (2, 4, 2): one matrix each", {cube, many}, [=] { return matmul(cube, many); });
    check(c, "matmul (2, 3, 4) @ (5, 1, 4, 2): batch axes broadcast", {cube, wide}, [=] { return matmul(cube, wide); });
    check(c, "linear: x W + b", {m, W, b}, [=] { return linear(m, W, b); });
    check(c, "linear on a (2, 3, 4) batch, no bias", {cube, W}, [=] { return linear(cube, W); });
    check(c, "linear on a single example (4)", {m, W, b}, [=] { return linear(m.slice(0, 1).reshape({4}), W, b); });
}

void losses(Checks& c) {
    c.section("5. Softmax and losses");
    const T z = input({4, 3});
    const ArrI y = ArrI::of({2, 0, 1, 1}), padded = ArrI::of({2, -100, 1, -100});
    check(c, "softmax", {z}, [=] { return softmax(z); });
    check(c, "log_softmax", {z}, [=] { return log_softmax(z); });
    check(c, "cross_entropy", {z}, [=] { return cross_entropy(z, y); });
    check(c, "cross_entropy with ignored rows (padding)", {z}, [=] { return cross_entropy(z, padded); });

    const T scores3 = parameter(ArrD::of({2, 1, 0}));
    const T loss = cross_entropy(scores3.reshape({1, 3}), ArrI::of({0}));
    loss.backward();
    const ArrD fused_gradient = scores3.grad();
    scores3.node()->grad = ArrD();
    (-log(softmax(scores3)).slice(0, 1)).backward();
    c.report("scores (2, 1, 0), class 0 is right: the same in one step and in two", allclose(fused_gradient, scores3.grad(), 1e-12), f("loss {:.3f}, gradient ({:.3f}, {:.3f}, {:.3f})", loss.item(), fused_gradient[0], fused_gradient[1], fused_gradient[2]));

    // e^-800 is too small for a double: softmax returns 0, log(0) is -inf, and 0 * inf is not a number.
    const ArrD scores = ArrD::of({{0, -800}});
    const T fused(scores, true), steps(scores, true);
    const T good = cross_entropy(fused, ArrI::of({1})), bad = -sum(gather_last(log(softmax(steps)), ArrI::of({1})));
    good.backward();
    bad.backward();
    c.report("scores (0, -800), target 1: one fused operation stays exact", good.item() == 800 && fused.grad() == ArrD::of({{1, -1}}), f("loss {}, gradient {}", good.item(), fused.grad()));
    c.report("   ... softmax, then log, does not", std::isinf(bad.item()) && std::isnan(steps.grad()[1]), f("loss {}, gradient {}", bad.item(), steps.grad()));
}

void fused_layers(Checks& c) {
    c.section("6. Operations that are a whole layer");
    const T x = input({3, 4}), W = input({4, 4}), gamma = positive({4}), beta = input({4}), table = input({5, 3});
    const T q = input({2, 3, 4}), k = input({2, 5, 4}), v = input({2, 5, 6});
    const T image = input({2, 2, 5, 6}), filter = input({3, 2, 3, 2}), bias = input({3});
    const Mask padding({2, 1, 5}, {1, 1, 1, 0, 0, 1, 1, 1, 1, 1});
    check(c, "embedding, one row used twice", {table}, [=] { return embedding(table, ArrI::of({{1, 4}, {0, 1}})); });
    check(c, "layer_norm", {x, gamma, beta}, [=] { return layer_norm(x, gamma, beta); });
    check(c, "layer_norm without beta", {x, gamma}, [=] { return layer_norm(x, gamma, T()); });
    check(c, "rms_norm", {x, gamma}, [=] { return rms_norm(x, gamma); });
    check(c, "dropout (the same units every time)", {x}, [=] { return manual_seed(3), dropout(x, 0.4, true, torch_rng()); });
    check(c, "attention, 3 queries and 5 keys", {q, k, v}, [=] { return attention(q, k, v); });
    check(c, "attention, padding mask", {q, k, v}, [=] { return attention(q, k, v, {.mask = &padding}); });
    check(c, "attention, causal, Q = K = V", {q}, [=] { return attention(q, q, q, {.causal = true}); });
    q.node()->grad = ArrD();
    ArrD first_only(q.shape());
    first_only(0, 0, 0) = 1;
    attention(q, q, q, {.causal = true}).backward(first_only);
    c.report("attention, causal: the first position gets no gradient from later ones", max(abs(q.grad().slice(1, 3, 1))) == 0 && max(abs(q.grad().slice(0, 1, 1))) > 0);
    check(c, "attention, dropout on the weights", {q, k, v}, [=] { return manual_seed(3), attention(q, k, v, {.dropout = 0.4, .rng = &torch_rng()}); });
    check(c, "conv2d", {image, filter, bias}, [=] { return conv2d(image, filter, bias); });
    check(c, "conv2d, stride 2, padding 1, no bias", {image, filter}, [=] { return conv2d(image, filter, T(), 2, 1); });
    check(c, "max_pool2d", {image}, [=] { return max_pool2d(image, 2); });
    check(c, "max_pool2d, overlapping windows", {image}, [=] { return max_pool2d(image, 3, 1); });
    check(c, "checkpoint: its input and the parameters it uses", {x, W}, [=] {
        return checkpoint<double>([W](const T& h) { return tanh(matmul(h, W)); }, x);
    });
    check(c, "checkpoint that uses a computed value from outside", {x}, [=] {
        const T outside = tanh(x);
        return checkpoint<double>([=](const T& h) { return h * outside; }, x);
    });
    check(c, "checkpoint inside checkpoint, with a computed value from outside", {x, W}, [=] {
        const T outside = tanh(x);
        const auto inner = [=](const T& h) { return matmul(h * outside, W); };
        return checkpoint<double>([=](const T& h) { return tanh(checkpoint<double>(inner, h)) * outside; }, x) + outside;
    });
    check(c, "checkpoint with dropout: the second run drops the same units", {x, W}, [=] {
        manual_seed(3);
        return checkpoint<double>([W](const T& h) { return dropout(tanh(matmul(h, W)), 0.5, true, torch_rng()); }, x);
    });
}

void used_twice(Checks& c) {
    c.section("7. A value that is used more than once");
    const T x = input({3, 4}), b = input({4}), W = input({4, 4}), table = input({5, 4});
    const ArrI tokens = ArrI::of({1, 4, 1}), next = ArrI::of({4, 1, 0});
    check(c, "x * x", {x}, [=] { return x * x; });
    check(c, "a * (a + b)", {x, b}, [=] { return x * (x + b); });
    check(c, "residual connection: x + tanh(x)", {x}, [=] { return x + tanh(x); });
    check(c, "overlapping slices: x[0:3] * x[1:4]", {x}, [=] { return x.slice(0, 3, 1) * x.slice(1, 4, 1); });
    check(c, "one matrix in two layers", {x, W}, [=] { return matmul(tanh(matmul(x, W)), W); });
    check(c, "tied weights: one table reads and predicts tokens", {table}, [=] { return cross_entropy(matmul(tanh(embedding(table, tokens)), table.t()), next); });
}

// ---------------------------------------------------------------- nn.hpp

/// The inputs of a layer together with all its parameters.
std::vector<T> all_of(std::vector<T> inputs, const Module<double>& m) {
    for (const T& p : m.parameters()) inputs.push_back(p);
    return inputs;
}
T flat(const std::vector<T>& parts) {
    std::vector<T> v;
    for (const T& p : parts) if (p.defined()) v.push_back(p.reshape({-1}));
    return concat(v);
}

template <class Layer> void recurrent(Checks& c, const std::string& name) {
    const Layer layer(3, 4);
    const bool lstm = std::is_same_v<Layer, LSTM<double>>;
    const T x = input({2, 5, 3}), h = input({2, 4}), cell = lstm ? input({2, 4}) : T();
    const std::vector<i64> lengths = {5, 2};
    std::vector<T> in = all_of({x, h}, layer);
    if (lstm) in.push_back(cell);
    const auto run = [&](const std::vector<i64>* lengths, bool backwards) {
        const auto o = layer(x, h, cell, lengths, backwards);
        return flat({o.all, o.h, o.c});
    };
    check(c, name + ", 5 time steps from a given state", in, [&] { return run(nullptr, false); });
    check(c, name + ", right to left, rows of length 5 and 2", in, [&] { return run(&lengths, true); });
    const std::vector<i64> reversed = {4, 3, 2, 1, 0};
    c.report(name + ": right to left is the same as reading the reversed row", allclose(layer(x, h, cell, nullptr, true).all.value(), layer(x.take(reversed, 1), h, cell).all.value().take(reversed, 1), 1e-12));
    const auto row = [](const T& t) { return t.defined() ? t.slice(1, 2) : T(); };
    const T padded = layer(x, h, cell, &lengths).h, alone = layer(row(x).slice(0, 2, 1), row(h), row(cell)).h;
    c.report(name + ": a padded row ends in the same state as the row alone", allclose(padded.value().slice(1, 2), alone.value(), 1e-12));
}

/// All the pieces at once, wired like a real language model: one Transformer block with two
/// attention heads, run through checkpoint(), and a token table that is also the output layer.
template <class R> class TinyGpt : public Module<R> {
  public:
    TinyGpt() {
        this->add_child("tokens", &tokens);
        this->add_child("positions", &positions);
        this->add_child("norm1", &norm1);
        this->add_child("qkv", &qkv);
        this->add_child("norm2", &norm2);
        this->add_child("up", &up);
        this->add_child("down", &down);
        this->add_child("last", &last);
        this->share_param("head", tokens.W);
    }
    Tensor<R> loss(const ArrI& in, const ArrI& out) const {
        const Tensor<R> h = checkpoint<R>([this](const Tensor<R>& x) { return block(x); }, tokens(in) + positions.W);
        return cross_entropy(matmul(last(h), tokens.W.t()), out);
    }
    static constexpr i64 V = 7, L = 5, D = 8;  // vocabulary, length, width

  private:
    Tensor<R> block(const Tensor<R>& x) const {
        const Tensor<R> z = qkv(norm1(x));
        const auto heads = [&](i64 k) { return z.slice(k * D, (k + 1) * D, 2).reshape({-1, L, 2, D / 2}).swapaxes(1, 2); };
        const Tensor<R> h = x + attention(heads(0), heads(1), heads(2), {.causal = true}).swapaxes(1, 2).reshape({-1, L, D});
        return h + down(gelu(up(norm2(h))));
    }
    Embedding<R> tokens{V, D}, positions{L, D};
    LayerNorm<R> norm1{D}, norm2{D}, last{D};
    Linear<R> qkv{D, 3 * D, false}, up{D, 2 * D}, down{2 * D, D};
};

void layers(Checks& c) {
    c.section("8. Layers of nn.hpp: their inputs and all their parameters");
    manual_seed(0);
    const T x = input({3, 4}), image = input({2, 2, 5, 5});
    const std::vector<i64> bag = {1, 4, 0, 1, 2}, starts = {0, 2};
    const std::vector<double> weights = {1, 0.5, 2, -1, 3};
    const Linear<double> dense(4, 3), no_bias(4, 3, false);
    const Embedding<double> table(5, 3, 0);
    const EmbeddingBag<double> total(5, 3, false), average(5, 3, true);
    const LayerNorm<double> norm(4);
    const RMSNorm<double> rms(4);
    const Dropout<double> drop(0.4);
    const Conv2d<double> conv(2, 3, 3, 2, 1);
    check(c, "Linear", all_of({x}, dense), [&] { return dense(x); });
    check(c, "Linear without a bias", all_of({x}, no_bias), [&] { return no_bias(x); });
    check(c, "Embedding", all_of({}, table), [&] { return table(ArrI::of({0, 3, 3})); });
    const ArrD before = table.W.grad();
    table.clear_padding_grad();
    c.report("Embedding: clear_padding_grad() empties the padding row only", max(abs(before.row(0))) > 0 && max(abs(table.W.grad().row(0))) == 0 && table.W.grad().slice(1, 5) == before.slice(1, 5));
    check(c, "EmbeddingBag, sum", all_of({}, total), [&] { return total(bag, starts); });
    check(c, "EmbeddingBag, mean", all_of({}, average), [&] { return average(bag, starts); });
    check(c, "EmbeddingBag, a weight per token", all_of({}, total), [&] { return total(bag, starts, &weights); });
    check(c, "LayerNorm", all_of({x}, norm), [&] { return norm(x); });
    check(c, "RMSNorm", all_of({x}, rms), [&] { return rms(x); });
    check(c, "Dropout", {x}, [&] { return manual_seed(3), drop(x); });
    check(c, "Conv2d, stride 2, padding 1", all_of({image}, conv), [&] { return conv(image); });
    struct Net : Module<double> {
        Net() { add_child("drop", &drop); }
        Dropout<double> drop{0.4};
    } net;
    net.eval();
    const bool off = net.drop(x).value() == x.value();
    net.train();
    c.report("eval() switches dropout off in the layers inside, train() on again", off && !(net.drop(x).value() == x.value()));
    recurrent<RNN<double>>(c, "RNN");
    recurrent<GRU<double>>(c, "GRU");
    recurrent<LSTM<double>>(c, "LSTM");

    const TinyGpt<double> model;
    const ArrI in = randint(numbers(), 0, model.V, {2, model.L}), out = randint(numbers(), 0, model.V, {2, model.L});
    const double error = gradient_error(model.parameters(), [&] { return model.loss(in, out); });
    c.report("a tiny GPT: attention, residuals, tied weights, checkpoint", error < 1e-6, f("{} parameters, error {:.0e}", model.n_params(), error));

    c.report("a tied weight has two names but is one parameter", model.named_parameters().size() == model.parameters().size() + 1 && model.n_params() == 616);
    Archive file;
    model.save(file);
    manual_seed(1);
    TinyGpt<double> loaded;
    const double other = loaded.loss(in, out).item();
    loaded.load(file);
    c.report("save() and load() bring back every parameter", other != model.loss(in, out).item() && loaded.loss(in, out).item() == model.loss(in, out).item());

    const TinyGpt<float> small;  // training uses float, with its own fast exp and tanh
    const auto a = small.parameters();
    const auto b = model.parameters();
    for (std::size_t i = 0; i < a.size(); ++i) a[i].node()->value = b[i].value().as<float>(), b[i].node()->grad = ArrD();
    small.loss(in, out).backward();
    model.loss(in, out).backward();
    double worst = 0;
    for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, relative_error(a[i].grad().as<double>(), b[i].grad()));
    c.report("the same GPT in float: the same gradients", worst < 1e-5, f("error {:.0e}", worst));
}

// ---------------------------------------------------------------- the graph itself

/// The message of the exception that fn throws, or "" if it does not throw.
std::string error_of(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

void graph_rules(Checks& c) {
    c.section("9. The rules of the graph");
    const T x = input({3}), W = input({3, 3});
    const auto fresh = [&] { x.node()->grad = W.node()->grad = ArrD(); };

    sum(x * 3.0).backward();
    sum(x * 5.0).backward();
    c.report("gradients of two backward() calls add up", x.grad() == ArrD({3}, 8.0), f("{}", x.grad()));

    fresh();
    const T h = tanh(x);
    sum(h).backward();
    c.report("only leaves keep their gradient", x.has_grad() && !h.has_grad());

    fresh();
    const T y = tanh(x);
    const ArrD v = randn(numbers(), {3});
    y.backward(v);
    const ArrD from_seed = x.grad();
    fresh();
    sum(tanh(x) * v).backward();
    c.report("y.backward(v) is the gradient of sum(v * y)", allclose(from_seed, x.grad(), 1e-12));

    const T in = parameter(ArrD::of({3, 2}));
    concat<double>({in.slice(0, 1) * in.slice(1, 2), sum(in).reshape({1})}).backward(ArrD::of({10, 1}));
    c.report("y = (x1 x2, x1 + x2) at (3, 2): (10, 1) times the Jacobian (2 3; 1 1)", in.grad() == ArrD::of({21, 31}), f("{}", in.grad()));

    fresh();
    sum(x.detach() * x).backward();
    c.report("detach(): no gradient flows through it", x.grad() == x.value());
    {
        const NoGrad off;
        const T p = tanh(x);
        c.report("NoGrad: the result remembers nothing", !p.needs_grad() && p.node()->parents.empty() && !p.node()->pullback);
    }
    c.report("   ... and recording is on again afterwards", tanh(x).needs_grad());

    // The first operation runs its pullback last: by then the value after it must be gone.
    std::weak_ptr<Node<double>> later;
    bool gone = false;
    const T first(x.value(), "first", {x}, [&](const ArrD& g) { gone = later.expired(), x.node()->add_grad(g); });
    T middle = tanh(first);
    later = middle.node();
    const T loss = sum(middle);
    middle = T();
    loss.backward();
    c.report("backward() frees every value as soon as its pullback has run", gone);

    T chain = x;
    for (int i = 0; i < 100000; ++i) chain = chain + 1.0;
    fresh();
    sum(chain).backward();
    c.report("100,000 operations in a row: no recursion, no stack overflow", x.grad() == ArrD({3}, 1.0));

    fresh();
    x.node()->grad = ArrD::of({3, 4, 0});
    const double length = clip_grad_norm<double>({x}, 1.0);
    c.report("clip_grad_norm: (3, 4, 0) has length 5, scaled to 1", length == 5 && allclose(x.grad(), ArrD::of({0.6, 0.8, 0})));

    fresh();
    const T shared = matmul(x.reshape({1, 3}), W);
    const T one = sum(shared), two = sum(square(shared));
    one.backward();
    c.report("a second backward() through a released graph is an error", contains(error_of([&] { two.backward(); }), "released"));
    c.report("backward() from more than one number needs a seed", !error_of([&] { tanh(x).backward(); }).empty());
    c.report("a seed or gradient of the wrong shape is an error", !error_of([&] { tanh(x).backward(ArrD({2})); }).empty());
    c.report("backward() without any parameter is an error", !error_of([&] { sum(x.detach()).backward(); }).empty());
    c.report("a target that is not a class is an error", !error_of([&] { cross_entropy(W, ArrI::of({0, 1, 3})); }).empty());
    const T two_numbers(ArrD({2})), image(ArrD({1, 1, 4, 4}));
    const std::vector<std::function<void()>> misfits = {
        [&] { linear(W, W, two_numbers); },
        [&] { layer_norm(W, x, two_numbers); },
        [&] { rms_norm(W, two_numbers); },
        [&] { conv2d(image, T(ArrD({2, 1, 5, 5})), T()); },
        [&] { max_pool2d(image, 5); },
        [&] { masked_fill(x, Mask({2, 3}), 0); },
        [&] { gather_last(W, ArrI::of({0, 1})); },
        [&] { embedding(W, ArrI::of({3})); },
        [&] { EmbeddingBag<double>(3, 2, true)({0, 3}, {0}); },
    };
    c.report("inputs that do not fit together are an error", std::all_of(misfits.begin(), misfits.end(), [](const auto& fn) { return !error_of(fn).empty(); }), f("{} cases", misfits.size()));
    const auto fails = [](const T&) -> T { throw std::runtime_error("stop"); };
    c.report("an exception inside checkpoint() leaves nothing switched", error_of([&] { checkpoint<double>(fails, x); }) == "stop" && grad_enabled() && !detail::outside_values<double>());
}

/// The value of x, with a pullback that only writes a line into the log.
T logged(const T& x, std::vector<std::string>& log, const std::string& line) {
    const auto n = x.node();
    return T(x.value(), "logged", {x}, [&log, n, line](const ArrD& g) { log.push_back(line), n->add_grad(g); });
}

void hooks_and_profiler(Checks& c) {
    c.section("10. Hooks and the profiler");
    const T w = parameter(ArrD::of({2.0})), v = parameter(ArrD::of({3.0})), unused = parameter(ArrD::of({1.0}));
    std::vector<std::string> log;
    w.on_grad([&](ArrD& g) { log.push_back(f("w {:g}", g[0])); });
    v.on_grad([&](ArrD& g) { log.push_back(f("v {:g}", g[0])), g *= 0.5; });
    unused.on_grad([&](ArrD&) { log.push_back("unused"); });

    // y = w * w * w * v. Its operations run their pullbacks in the order 3, 2, 1.
    const T square = logged(w * w, log, "1"), cube = logged(square * w, log, "2"), y = logged(cube * v, log, "3");
    y.backward();
    c.report("a hook runs once, right after the last use of its leaf", log == std::vector<std::string>{"3", "v 8", "2", "1", "w 36"}, join(log, ", "));
    c.report("a hook may change the gradient; an unused leaf is not called", v.grad()[0] == 4);

    const auto part = [&](const T& x) { return tanh(x * w); };
    const T x = parameter(ArrD::of({0.3}));
    w.node()->grad = ArrD();
    (part(part(x)) * w).backward();
    const double expected = w.grad()[0];
    w.node()->grad = ArrD();
    std::vector<double> seen;
    w.on_grad([&](ArrD& g) { seen.push_back(g[0]); });
    (checkpoint<double>(part, checkpoint<double>(part, x)) * w).backward();
    c.report("a weight in two checkpoints and outside: one call, with the whole gradient", seen.size() == 1 && std::fabs(seen[0] - expected) < 1e-12);

    log.clear();
    seen.clear();
    w.on_grad(nullptr);
    (w * v).backward();
    c.report("on_grad(nullptr) removes the hook", seen.empty() && log.size() == 1);
    c.report("a hook on the result of an operation is an error", !error_of([&] { (w * v).on_grad([](ArrD&) {}); }).empty());

    std::vector<Profiler::Row> rows;
    const T m = input({64, 64});
    const double start = now();
    {
        const Profiler p;
        const T h = checkpoint<double>([&](const T& a) { return tanh(matmul(a, m)); }, m);
        sum(matmul(h, m)).backward();
        rows = p.table(99);
    }
    const double wall = now() - start;
    const auto row = [&](const std::string& op) {
        for (const auto& r : rows) if (r.op == op) return r;
        return Profiler::Row();
    };
    double total = 0;
    for (const auto& r : rows) total += r.forward + r.backward;
    c.report("the profiler counts the second run of a checkpoint", row("@").calls == 3 && row("tanh").calls == 2 && row("checkpoint").calls == 1, f("{} matmuls", row("@").calls));
    c.report("   ... and no time is counted twice", total > 0 && total <= wall, f("{:.0%} of the time is inside operations", total / wall));
    v.on_grad([](ArrD&) { std::this_thread::sleep_for(std::chrono::milliseconds(300)); });
    {
        const Profiler p;
        ((w * w) * v).backward();
        double backward = 0;
        for (const auto& r : p.table()) backward += r.backward;
        c.report("   ... and the time inside a hook is not charged to an operation", backward < 0.2);
    }
    c.report("no profiler, no measurements", Profiler::active() == nullptr);
}

// ---------------------------------------------------------------- optim.hpp

/// Adam as in the textbook, for one weight: the direction of the next step for gradient g.
struct AdamByHand {
    double m = 0, v = 0;
    int t = 0;
    double direction(double g) {
        ++t;
        m = 0.9 * m + 0.1 * g;
        v = 0.999 * v + 0.001 * g * g;
        const double m_hat = m / (1 - std::pow(0.9, t)), v_hat = v / (1 - std::pow(0.999, t));
        return m_hat / (std::sqrt(v_hat) + 1e-8);
    }
};

void optimizers(Checks& c) {
    c.section("11. Optimizers against the formulas written out by hand");
    const auto weight = [](double w) { return parameter(ArrD::of({w})); };
    /// Feed five gradients to an optimizer and to a formula that maps (w, g) to the new w.
    const auto compare = [&](const std::string& name, const T& w, Optimizer<double>&& opt, std::function<double(double, double)> formula) {
        double by_hand = w.item(), worst = 0;
        for (const double g : {0.5, -1.0, 2.0, 0.1, -0.3}) {
            w.node()->grad = ArrD::of({g});
            opt.step();
            by_hand = formula(by_hand, g);
            worst = std::max(worst, std::fabs(w.item() - by_hand));
        }
        c.report(name, worst < 1e-12, f("after 5 steps {:.6f}, by hand {:.6f}", w.item(), by_hand));
    };
    const double lr = 0.1, decay = 0.01;
    T w = weight(1);
    compare("SGD", w, SGD<double>({w}, lr), [=](double w, double g) { return w - lr * g; });
    w = weight(1);
    compare("SGD with momentum 0.9 and L2", w, SGD<double>({w}, lr, 0.9, decay), [=, v = 0.0](double w, double g) mutable {
        v = 0.9 * v + (g + decay * w);
        return w - lr * v;
    });
    w = weight(1);
    compare("Adam", w, Adam<double>({w}, lr), [=, a = AdamByHand()](double w, double g) mutable { return w - lr * a.direction(g); });
    w = weight(1);
    compare("Adam with L2: the decay goes through the averages", w, Adam<double>(std::vector<ParamGroup<double>>{{{w}, decay}}, lr),
            [=, a = AdamByHand()](double w, double g) mutable { return w - lr * a.direction(g + decay * w); });
    w = weight(1);
    compare("AdamW: the decay shrinks the weight directly", w, AdamW<double>({w}, lr, decay), [=, a = AdamByHand()](double w, double g) mutable {
        return w * (1 - lr * decay) - lr * a.direction(g);
    });

    const auto after = [](Optimizer<double>&& opt, const std::vector<T>& weights, const std::vector<double>& gradients) {
        for (std::size_t i = 0; i < weights.size(); ++i) weights[i].node()->grad = ArrD::of({gradients[i]});
        opt.step();
        return std::pair(weights[0].item(), weights[1].item());
    };
    T p = weight(1), q = weight(1);
    const auto [tiny, huge] = after(Adam<double>({p, q}, 0.1), {p, q}, {0.02, 200});
    c.report("Adam's first step is lr for a gradient of 0.02 and of 200", std::fabs(tiny - 0.9) < 1e-6 && std::fabs(huge - 0.9) < 1e-6, f("1 -> {:.6f} and {:.6f}", tiny, huge));
    p = weight(10), q = weight(1);
    const auto [d10, d1] = after(AdamW<double>({p, q}, 0.1, 0.1), {p, q}, {0, 0});
    c.report("AdamW, gradient 0: 10 and 1 both lose 1%", std::fabs(d10 - 9.9) < 1e-6 && std::fabs(d1 - 0.99) < 1e-6, f("{:.2f} and {:.2f}", d10, d1));
    p = weight(10), q = weight(1);
    const auto [l10, l1] = after(Adam<double>(std::vector<ParamGroup<double>>{{{p, q}, 0.1}}, 0.1), {p, q}, {0, 0});
    c.report("Adam with L2, gradient 0: both lose 0.1, whatever their size", std::fabs(l10 - 9.9) < 1e-6 && std::fabs(l1 - 0.9) < 1e-6, f("{:.2f} and {:.2f}", l10, l1));

    // Two groups, a new learning rate, and a parameter whose first gradient arrives at step 3.
    T decayed = weight(1), late = weight(1);
    AdamW<double> opt(std::vector<ParamGroup<double>>{{{decayed}, 0.5}, {{late}, 0}}, 0.1);
    opt.set_lr(0.2);
    for (int step = 0; step < 3; ++step) {
        opt.zero_grad();
        decayed.grad() = ArrD::of({0.0});
        if (step == 2) late.grad() = ArrD::of({7.0});
        opt.step();
    }
    c.report("groups have their own decay, set_lr() counts", std::fabs(decayed.item() - 0.9 * 0.9 * 0.9) < 1e-12, f("0.9^3 = {:.3f}", decayed.item()));
    c.report("a parameter without a gradient waits, then starts at its own step 1", std::fabs(late.item() - 0.8) < 1e-6, f("1 -> {:.6f}", late.item()));
}

// ---------------------------------------------------------------- can the check fail?

/// An operation of one input with any pullback we like.
T operation(const T& x, ArrD value, std::function<ArrD(const ArrD&)> pullback) {
    const auto n = x.node();
    return T(std::move(value), "wrong", {x}, [n, pullback](const ArrD& g) { n->add_grad(pullback(g)); });
}

void negative_controls(Checks& c) {
    c.section("12. Negative controls: a wrong pullback must be caught");
    const T x = input({3, 3}), W = input({3, 3}), b = input({3}), z = input({2, 3});
    const auto caught = [&](const std::string& name, const std::vector<T>& inputs, const Output& output) {
        const double error = gradient_error(inputs, output);
        c.report(name, error > 1e-2, f("error {:.2f}", error));
    };
    caught("tanh with the slope 1 - y instead of 1 - y^2", {x}, [=] {
        const ArrD y = tanh(x.value());
        return operation(x, y, [y](const ArrD& g) { return g * (1.0 - y); });
    });
    caught("matmul without the transpose (the shapes still fit)", {W}, [=] {
        return operation(W, matmul(x.value(), W.value()), [x](const ArrD& g) { return matmul(x.value(), g); });
    });
    caught("a bias that takes the gradient of the first row only", {b}, [=] {
        return operation(b, x.value() + b.value(), [](const ArrD& g) { return g.row(0); });
    });
    caught("x * x where the second gradient replaces the first", {x}, [=] {
        const auto n = x.node();
        return T(x.value() * x.value(), "wrong", {x, x}, [n](const ArrD& g) { n->grad = g * n->value, n->grad = g * n->value; });
    });
    const Output no_factor = [=] {  // the right rule is p_i (g_i - sum_j g_j p_j)
        const ArrD p = softmax(z.value());
        return operation(z, p, [p](const ArrD& g) { return g - sum(g * p, 1, true); });
    };
    caught("softmax without the factor p", {z}, no_factor);
    const double blind = gradient_error({z}, no_factor, plain_sum);
    c.report("   ... which L = sum(output) cannot see: hence the random numbers R", blind < 1e-6, f("error {:.0e}", blind));
}

int main() {
    Checks checks("Autograd gradient");
    arithmetic(checks);
    functions(checks);
    shapes(checks);
    products(checks);
    losses(checks);
    fused_layers(checks);
    used_twice(checks);
    layers(checks);
    graph_rules(checks);
    hooks_and_profiler(checks);
    optimizers(checks);
    negative_controls(checks);
    return checks.finish();
}
