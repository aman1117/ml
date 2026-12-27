# Autograd: a PyTorch-style engine from scratch

In [`../mlp/`](../mlp/) you wrote the backward pass by hand: for every line of the forward pass, a
line of chain rule. For a Transformer that is hundreds of lines, and one wrong line gives wrong
gradients without any error message. **Autograd** (automatic differentiation) does this work for
you. You write the forward pass, call `loss.backward()`, and every parameter has its gradient.

This folder is a complete engine of this kind. It works like PyTorch, and it is small enough to
read. Every `*_autograd.cpp` program in this repo is built on it.

> **Prerequisite:** [`../mlp/`](../mlp/), sections 5 and 6 (loss, chain rule, backprop by hand).

<!-- maths -->
> **Maths for this module:** [The chain rule](https://github.com/aman1117/math/blob/main/derivatives/README.md#the-chain-rule) (one step back) · [The chain rule over many paths](https://github.com/aman1117/math/blob/main/backprop/README.md#the-chain-rule-over-many-paths) (values that are used twice) · [DAGs, topological order and the critical path](https://github.com/aman1117/math/blob/main/graphs/README.md#dags-topological-order-and-the-critical-path) (the order of the backward pass) · [Jacobians and why reverse mode is cheap](https://github.com/aman1117/math/blob/main/backprop/README.md#jacobians-and-why-reverse-mode-is-cheap) (why it starts at the loss) · [Gradient of a matrix product](https://github.com/aman1117/math/blob/main/backprop/README.md#gradient-of-a-matrix-product) (matrix products) · [Transpose, reshape and broadcasting](https://github.com/aman1117/math/blob/main/matrices/README.md#transpose-reshape-and-broadcasting) (undoing a broadcast) · [Checking a gradient](https://github.com/aman1117/math/blob/main/backprop/README.md#checking-a-gradient) (proving it right). [Every section, with the lessons that explain it](https://github.com/aman1117/math/blob/main/where_used/ml.md#autograd).
<!-- /maths -->

## Files

| File | What it teaches |
|------|-----------------|
| `tensor.hpp` | **The engine.** A tensor that remembers how it was computed, `backward()`, and about 40 operations, each with its gradient rule. Also `NoGrad`, `checkpoint()`, hooks and a profiler. |
| `nn.hpp` | Layers (`Linear`, `Embedding`, `LayerNorm`, `Conv2d`, `LSTM`, ...) and `Module`, which finds all parameters of a model. |
| `optim.hpp` | Optimizers: SGD with momentum, Adam, AdamW. |
| `graph_visual.cpp` | **Visual, step by step in your terminal:** a small graph is built, then the gradients walk back through it, one operation at a time. Press Enter for each step. |
| `gradient_check.cpp` | Checks every operation and every layer against numerical gradients, the optimizers against formulas written out by hand, and that a wrong gradient rule is caught. |
| `cost_of_gradients.hpp`, `cost_of_gradients.cpp` | What a gradient costs: all derivatives of a million-parameter network in milliseconds or in hours, and the memory that `NoGrad` and `checkpoint()` save (~10 s). |
| `make_figures.cpp` → `images/` | Generates every picture in this README from real computations (`./run autograd/make_figures`, ~10 s). |

### Suggested order

1. Read sections 1–3 (look at the picture), then run `./run autograd/graph_visual`.
2. Read sections 4–5. They are the two ideas that make the engine correct.
3. Open `tensor.hpp` and read `Node`, `Tensor::backward` and `operator*`. That is the whole engine.
   The rest of the file is a list of rules, one per operation.
4. Read sections 6–7, then run `./run autograd/cost_of_gradients`.
5. Read sections 8–10, then run `./run autograd/gradient_check`.
6. Read sections 11–13 about memory.
7. Read section 14 next to `nn.hpp` and `optim.hpp`. Then read `mlp/mlp_autograd.cpp` again: now you
   know what happens behind every line.
8. Read section 15, answer the interview questions (section 18) out loud, then do the exercises.

Run everything from the repo root. `./run` builds the program first if needed.

---

## 1. What autograd does

This is the forward pass of a tiny calculation, copied from `graph_visual.cpp`. `T` is short for
`Tensor<double>`, an array of numbers that remembers where it came from.

```cpp
const T w(ArrD::of({2}), true);  // true: we want dL/dw
const T x(ArrD::of({3}));        // data: no gradient needed
const T b(ArrD::of({1}), true);
const T a = w * x;
const T c = a + b;
const T L = a * c;
```

It computes $a = 2 \cdot 3 = 6$, $c = 6 + 1 = 7$ and $L = 6 \cdot 7 = 42$. One more line,
`L.backward()`, gives the derivatives: `w.grad()` is 39 and `b.grad()` is 6. Nobody wrote a backward
pass.

The trick: **every operation does three things**.

1. It computes its **value**.
2. It remembers its inputs, called its **parents**.
3. It stores a small function for later, its **pullback**. The pullback knows one step of the chain
   rule: given "how much does $L$ change when my output changes", it works out "how much does $L$
   change when each of my inputs changes".

`backward()` calls these functions from the last operation to the first. That is backpropagation,
the same as in `mlp/backprop_by_hand.cpp`, but done by a loop.

**Three ways to get a derivative** (a common interview question):

| Way | How | Problem |
|---|---|---|
| Numerical | nudge the input, look at the change | approximate, and slow: a run or two per parameter. Good for checks |
| Symbolic | build a formula for the derivative, as in school | the formula grows very fast; loops and `if` do not fit in |
| **Automatic** | apply the exact rule of every small operation to numbers | needs memory for the forward values (section 11) |

## 2. The computation graph

Here is the example again, as the engine sees it. This table is printed by `graph_visual.cpp`:

```
   id  name  operation  parents  value  gradient so far
    1  w     leaf                    2  -
    2  x     leaf                    3  (data: not needed)
    3  b     leaf                    1  -
    4  a     *          w, x         6  -
    5  c     +          a, b         7  -
    6  L     *          a, c        42  -
```

The parents are arrows: $w$ and $x$ point to $a$, then $a$ and $b$ point to $c$, and so on. So the
program has drawn a graph while it was computing.

A **computation graph** is the record of a calculation. Every value is a **node**. Arrows go from
the inputs of an operation to its result. They never form a circle, because a value can only be
computed from values that already exist. (The name for this is a *directed acyclic graph*, DAG.)
Nodes that were not computed are **leaves**: the parameters and the data. The last node is the loss.

![A computation graph, forward and backward](images/graph.svg)
*What to look at: top, the arrows show where each value came from. Two arrows leave a, because it is
used twice. Bottom, the same graph with all arrows turned around: every operation sends a gradient
(red) to each of its inputs. The two gradients that reach a are added.*

In `tensor.hpp` a node is a small struct (shortened):

```cpp
template <class T> struct Node {
    Array<T> value;
    Array<T> grad;                                      // dL/d(value); empty until backward() reaches it
    bool needs_grad = false;
    std::vector<std::shared_ptr<Node>> parents;         // the inputs of the operation
    std::function<void(const Array<T>&)> pullback;      // dL/d(this) -> adds to the parents' grads
    const char* op = "leaf";
    u64 id = 0;                                         // creation order: inputs always have smaller ids
};
```

- A `Tensor` is only a **handle** to a node. Copying a tensor does not copy the numbers.
- `needs_grad` spreads: the result of an operation needs a gradient if one of its inputs does.
  Operations on pure data record nothing.
- **Every forward pass builds a new graph.** So `if` and loops just work: the graph holds what was
  really computed, not what the program could have computed.

## 3. Backward: one pullback at a time

Start at the end with $\partial L / \partial L = 1$: nudge $L$ by 1 and $L$ changes by 1. Then go
back:

1. $L = a \cdot c$. The rule for a product: each input gets the arriving gradient times the *other*
   input. So $a$ gets $1 \cdot 7 = 7$ and $c$ gets $1 \cdot 6 = 6$.
2. $c = a + b$. The rule for a sum: each input gets the gradient unchanged. So $a$ gets 6 more, and
   $b$ gets 6. Now $a$ has $7 + 6 = 13$.
3. $a = w \cdot x$. So $w$ gets $13 \cdot 3 = 39$. $x$ is data and gets nothing.

Is it true? As a formula in $w$ this is $L = 3w(3w + 1) = 9w^2 + 3w$. Its slope is $18w + 3$, and at
$w = 2$ that is 39.

In general, an operation $y = f(x)$ receives $g = \partial L / \partial y$ and sends back

```math
\frac{\partial L}{\partial x} = g \cdot \frac{\partial y}{\partial x} \qquad \text{gradient arriving} \times \text{local derivative}
```

This is the code for the product. The part in `[x, y](...) { ... }` is the pullback:

```cpp
template <class T> Tensor<T> operator*(const Tensor<T>& a, const Tensor<T>& b) {
    const auto x = a.node(), y = b.node();
    return Tensor<T>(a.value() * b.value(), "*", {a, b}, [x, y](const Array<T>& g) {
        if (x->needs_grad) x->add_grad(sum_to(g * y->value, x->value.shape()));
        if (y->needs_grad) y->add_grad(sum_to(g * x->value, y->value.shape()));
    });
}
```

(`sum_to` is for inputs of different shapes, see section 8.) All other operations look the same,
with another rule inside:

| Operation | What an arriving $g$ sends back | In words |
|---|---|---|
| `a + b` | $g$ to $a$, $g$ to $b$ | a sum copies the gradient |
| `a * b` | $g \cdot b$ to $a$, $g \cdot a$ to $b$ | a product swaps the inputs |
| `relu(a)` | $g$ where $a > 0$, else 0 | a switch |
| `tanh(a)`, with output $y$ | $g \cdot (1 - y^2)$ | needs its own output |
| `sum(a)` | $g$ to every entry of $a$ | adding forwards, copying backwards |
| `max(a, axis)` | $g$ to the largest entry, 0 to the others | only the winner learns |
| `a.slice(lo, hi)` | $g$ at these positions, 0 elsewhere | the other entries were not used |
| `matmul(a, b)` | $g b^\top$ to $a$, $a^\top g$ to $b$ | section 9 |

A GPT needs only about a dozen such rules.

## 4. A value used twice adds its gradients

In the example $a$ is used twice: directly in $L = a \cdot c$, and inside $c = a + b$. Nudge $a$
from 6 to 6.01. Both uses feel it:

- Directly: $a$ is multiplied by $c = 7$, so $L$ grows by $0.01 \cdot 7 = 0.07$.
- Through $c$: $c$ also grows by 0.01, and it is multiplied by $a = 6$, so $L$ grows by
  $0.01 \cdot 6 = 0.06$.

Together 0.13, which is 13 times the nudge. And really $6.01 \cdot 7.01 = 42.1301$. (The extra
0.0001 is $0.01 \cdot 0.01$. It disappears for tiny nudges.)

![A value used twice](images/used_twice.svg)
*What to look at: left, the two ways from a to L. Right, the same thing as an area: L is a rectangle
with the sides a and c. When a grows by δ, both sides grow, so two strips are added: 7δ (blue) and
6δ (orange).*

In general, if $a$ is used by the values $u_1, \dots, u_k$, every use sends its own gradient, and
they add up:

```math
\frac{\partial L}{\partial a} = \sum_{i=1}^{k} \frac{\partial L}{\partial u_i} \cdot \frac{\partial u_i}{\partial a}
```

In the code this is one character, the `+` in `grad += g` (`Node::add_grad`). With `=` instead, the
second gradient would replace the first. That is the most common bug when people write their own
engine, and it gives no error message.

Values are used more than once all the time:

- **Residual connections** $x + f(x)$: one gradient goes through $f$, one goes straight back. The
  straight one is why very deep networks can learn.
- **Shared weights**: an RNN uses the same matrix at every time step, a CNN the same filter at every
  pixel.
- **Tied weights**: GPT-2 uses one matrix to read tokens and to predict them.
- **Broadcasting**: one bias, used for every example (section 8).

For the same reason, the gradients of two `backward()` calls add up in the parameters. So we clear
them before every step with `zero_grad()`. It can also be useful: add up the gradients of four small
batches, then take one optimizer step, and you have trained on one large batch that would not fit
into memory (**gradient accumulation**, see exercise 10).

## 5. Why the reverse order works

What if the pullback of $a$ runs too early? `graph_visual.cpp` tries it:

```
   after the pullback of L:   a has  7   w has  -
   after the pullback of a:   a has  7   w has 21
   after the pullback of c:   a has 13   w has 21
```

$a$ passed on $7 \cdot 3 = 21$ when only the 7 had arrived. The 6 came too late and got stuck. $w$
ends with 21 instead of 39.

So there is one rule: **a pullback may run only when every operation that uses its value has already
sent its gradient.** Such an order comes for free. An operation can only use values that already
exist, so in the order of creation every arrow points from an earlier node to a later one. An order
like this, with every operation after its inputs, is called a **topological order**. Walk it
backwards, and every value comes after everything that uses it.

![Why the reverse order works](images/order.svg)
*What to look at: every arrow points to the right, from a smaller id to a larger one. Going from
right to left, we reach a only after L and c, the two operations that use it (orange arrows).*

`Tensor::backward` does exactly this (shortened):

```cpp
std::sort(order.begin(), order.end(), [](const NodePtr& a, const NodePtr& b) { return a->id > b->id; });
n_->add_grad(seed);
for (NodePtr& n : order) {
    if (!n->pullback) continue;  // only leaves (parameters, inputs) keep their gradient
    n->pullback(n->grad);
    n->grad = Array<T>();
}
```

**Adding up first is also what makes it fast.** Take 50 residual blocks $x + f(x)$ in a row. Each
block has two ways through, so there are $2^{50} \approx 10^{15}$ paths from the input to the loss,
and the chain rule wants the sum over all of them. But at every node the engine adds up everything
that arrived and passes on *one* number. So every operation runs its pullback once: 50 blocks, about
50 times the work of one. (This trick, solving a part once and reusing the result, is called dynamic
programming.)

## 6. Pullbacks are vector-Jacobian products

So far every value was one number. Now two numbers go in and two come out: $y_1 = x_1 x_2$ and
$y_2 = x_1 + x_2$, at $x_1 = 3$, $x_2 = 2$. There are four local derivatives. Write them in a table
with one row per output and one column per input. This table is the **Jacobian** $J$:

```math
J = \begin{pmatrix} \partial y_1 / \partial x_1 & \partial y_1 / \partial x_2 \\ \partial y_2 / \partial x_1 & \partial y_2 / \partial x_2 \end{pmatrix} = \begin{pmatrix} x_2 & x_1 \\ 1 & 1 \end{pmatrix} = \begin{pmatrix} 2 & 3 \\ 1 & 1 \end{pmatrix}
```

Say the gradient $g = (10, 1)$ arrives: $L$ changes by 10 per unit of $y_1$ and by 1 per unit of
$y_2$. Each input is used by both outputs, so we add (section 4): $x_1$ gets
$10 \cdot 2 + 1 \cdot 1 = 21$ and $x_2$ gets $10 \cdot 3 + 1 \cdot 1 = 31$. That is the row $g$
times the table $J$:

```math
g^\top J = \begin{pmatrix} 10 & 1 \end{pmatrix} \begin{pmatrix} 2 & 3 \\ 1 & 1 \end{pmatrix} = \begin{pmatrix} 21 & 31 \end{pmatrix}
```

This is true for every operation: a pullback computes a **vector-Jacobian product** (VJP), a row of
gradients times the table of local derivatives. In general, for $n$ inputs and $m$ outputs:

```math
\frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} g_i \, J_{ij} \qquad J_{ij} = \frac{\partial y_i}{\partial x_j}, \quad J \text{ has } m \text{ rows and } n \text{ columns}
```

**The table itself is never built.** Take `tanh` on 1024 examples with 256 numbers each. That is
262,144 inputs and as many outputs, so $J$ would have $262144^2 \approx 7 \times 10^{10}$ entries,
275 GB in float. Almost all of them are 0, because output $i$ depends only on input $i$. The
pullback is one line, `g * (1 - y * y)`, and needs about 500,000 multiplications.

You can start the walk with any row: `y.backward(g)` computes $g^\top J$ for every parameter that led
to $y$. `loss.backward()` is the case $g = 1$. That is why it works without an argument only when
the loss is a single number.

## 7. Reverse mode and forward mode

The chain rule multiplies the tables of all operations. Take a small chain: 8 parameters give 3
numbers $h$, these give 3 numbers $z$, and these give the loss. The tables have the shapes (1 × 3),
(3 × 3) and (3 × 8). A product of matrices can be computed from either end, and the result is the
same:

- From the left: (1 × 3) times (3 × 3) is a row, times (3 × 8) is a row. That is $9 + 24 = 33$
  multiplications.
- From the right: (3 × 3) times (3 × 8) is a table with 8 columns, then a row. That is
  $72 + 24 = 96$ multiplications.

![Reverse mode and forward mode](images/modes.svg)
*What to look at: the sizes of what is carried along. Starting at the loss (green), it is always one
row. Starting at the parameters (red), it is one column per parameter, all the way.*

- **Reverse mode** starts at the loss. One run back gives the derivative of **one output with
  respect to all inputs**.
- **Forward mode** starts at the inputs. One run forward gives the derivative of **all outputs with
  respect to one input**: "if I nudge this parameter, how does everything change?"

A loss is one number, and a model has millions of parameters. So reverse mode needs **one** run
back, and forward mode needs **a million** runs. `cost_of_gradients.cpp` measures it (the times
change a little from run to run, so the picture below does not show exactly the same numbers):

```
              one forward  REVERSE MODE:           FORWARD MODE:   nudging:
  parameters  run          1 run and 1 back        1 run per       2 runs per
                                                   parameter       parameter
          47  0.00477 ms   0.011 ms  = 2.3 runs   0.45 ms         0.469 ms
         371  0.013 ms     0.0248 ms = 1.9 runs   9.51 ms         9.58 ms
       4,547  0.0498 ms    0.104 ms  = 2.1 runs   499 ms          460 ms
      67,331  0.379 ms     1.06 ms   = 2.8 runs   65.6 s          50.8 s
   1,055,747  4.32 ms      14.1 ms   = 3.3 runs   3.53 hours      2.63 hours
```

![The cost of all derivatives](images/cost.svg)
*What to look at: the green line stays a small step above the grey one, for any size: all
derivatives cost about 2 to 4 forward runs. The red line leaves them behind: milliseconds against
hours.*

**Why about three runs?** The forward run of a layer needs one matrix product. Its pullback needs
two (section 9). Together that is three.

**Is forward mode useless?** No. It is better with few inputs and many outputs, for example "how
does the whole simulation change when I turn this one knob". It also needs no memory for old values.
The price of reverse mode is exactly that memory (section 11).

Forward mode is easy to write: every value carries its derivative along. This is all it takes for a
layer (from `cost_of_gradients.hpp`):

```cpp
struct Dual {
    ArrD v, d;
};
/// x W + b. The derivative of a product: change the first factor, then the second.
inline Dual linear(const Dual& x, const ArrD& W, const ArrD& dW, const ArrD& b, const ArrD& db) {
    return {matmul(x.v, W) + b, matmul(x.d, W) + matmul(x.v, dW) + db};
}
```

## 8. Gradients through broadcasting

A batch has 3 examples, and the bias $b = (10, 20)$ is added to each of them. $b$ is one row, but it
is used three times. So three gradients come back, and they add up (section 4). If $(1, 2)$,
$(3, 4)$ and $(5, 6)$ arrive at the three rows, then

```math
\frac{\partial L}{\partial b} = (1 + 3 + 5, \; 2 + 4 + 6) = (9, 12)
```

![Broadcasting](images/broadcasting.svg)
*What to look at: forward, one row is used for all examples. Backward, the gradients of all those
uses are summed into one row, so the gradient has the same shape as b.*

The general rule: **what was copied on the way forward is summed on the way back.** (And the other
way round: `sum` adds on the way forward and copies on the way back.) A gradient always has the
shape of its value.

The function `sum_to(g, shape)` does it for every operation. It sums over the axes that the smaller
input does not have, and over those where its size is 1. For (2, 3) `*` (2, 1), the gradient of the
column has the shape (2, 1): the sum over the 3 columns.

This also answers a classic question. Why is the gradient of a bias the *sum* over the batch?
Because the same bias is used by every example.

## 9. Gradients through a matrix product

$Y = XW$ with three examples:

```math
X = \begin{pmatrix} 1 & 2 \\ 3 & 4 \\ 0 & 1 \end{pmatrix} \quad W = \begin{pmatrix} 1 & 0 \\ 2 & 1 \end{pmatrix} \quad Y = \begin{pmatrix} 5 & 2 \\ 11 & 4 \\ 2 & 1 \end{pmatrix} \quad G = \frac{\partial L}{\partial Y} = \begin{pmatrix} 1 & 0 \\ 0 & 2 \\ 1 & 1 \end{pmatrix}
```

Look at one weight, the 0 in the top right corner of $W$. It is used once per example: it multiplies
the first number of the row (1, then 3, then 0), and the result goes into the second column of $Y$.
The gradients that arrive there are 0, 2 and 1. So this weight gets
$1 \cdot 0 + 3 \cdot 2 + 0 \cdot 1 = 6$. That is a column of $X$ times a column of $G$. For all
weights at once:

```math
\frac{\partial L}{\partial W_{ij}} = \sum_n X_{ni} G_{nj} \quad \Rightarrow \quad \frac{\partial L}{\partial W} = X^\top G \qquad \text{and in the same way} \qquad \frac{\partial L}{\partial X} = G W^\top
```

![The pullback of a matrix product](images/matmul.svg)
*What to look at: the yellow weight touches a whole column of Y, so its gradient (green, 6) is a sum
over the examples. At the bottom is the gradient that travels on to the layer before.*

**To remember it, use the shapes.** $X$ is $(N, D_{\text{in}})$, $W$ is
$(D_{\text{in}}, D_{\text{out}})$ and $G$ is $(N, D_{\text{out}})$. The gradient of $W$ must be
$(D_{\text{in}}, D_{\text{out}})$, and $X^\top G$ is the only product that fits.

With more axes, for example (batch, time, features), the same $W$ is used for every example *and*
every time step, so its gradient sums over both. `matmul` flattens them into rows. `linear(x, W, b)`
is the product and the bias in one operation.

## 10. Softmax with cross-entropy

The scores are $(2, 1, 0)$ and class 0 is correct, as in `../mlp/`, section 5. Softmax gives
$p = (0.665, 0.245, 0.090)$, and $L = -\log 0.665 = 0.408$. Go back in two steps:

1. $L = -\log p_0$ depends only on $p_0$, with slope $-1 / 0.665 = -1.503$. So $g = (-1.503, 0, 0)$
   arrives at the softmax.
2. In a softmax every output depends on *every* score, because they share one sum. Its pullback is

```math
\frac{\partial L}{\partial z_i} = p_i \Big( g_i - \sum_j g_j p_j \Big)
```

Here the sum is $-1.503 \cdot 0.665 = -1$. So the scores get $0.665 \cdot (-1.503 + 1) = -0.335$,
then $0.245 \cdot (0 + 1) = 0.245$, and $0.090$. That is $p$ minus $(1, 0, 0)$: the formula
$p - \mathrm{onehot}(y)$ from the MLP module.

**Where the rule comes from.** From $p_i = e^{z_i} / \sum_k e^{z_k}$ you get
$\partial p_i / \partial z_i = p_i (1 - p_i)$ for the score's own output and
$\partial p_j / \partial z_i = -p_j p_i$ for every other one (more for one class means less for the
others). Multiply by $g$ and add up: $g_i p_i - \sum_j g_j p_j p_i$.

**Why one operation?** `cross_entropy(scores, targets)` does both steps at once. It is shorter, and
above all it is safe. From `gradient_check.cpp`:

```
  OK   scores (0, -800), target 1: one fused operation stays exact  (loss 800.0, gradient [[1.0, -1.0]])
  OK      ... softmax, then log, does not  (loss inf, gradient [[nan, nan]])
```

$e^{-800}$ is too small for a `double`, so softmax returns 0. Then $\log 0 = -\infty$, and the
backward pass computes $0 \cdot \infty$, which is not a number (NaN). The fused operation never
computes $\log p$ from $p$. It uses $L = \log \sum_j e^{z_j} - z_y$ and subtracts the largest score
first.

So give `cross_entropy` the **raw scores** (logits). Applying softmax before it is a common mistake:
the model still learns, but badly.

The loss is a mean over the rows. Rows whose target is `ignore` (padding) count neither in the loss
nor in the gradient.

## 11. What is stored, and when it is freed

Take the network of `cost_of_gradients.cpp`: 16 layers `tanh(x W + b)`, 256 numbers wide, 1024
examples. One array of activations has $1024 \cdot 256$ numbers of 4 bytes: 1.05 MB. All weights
together are 4.2 MB. But after the forward pass the program holds **53.5 MB**. Why?

Because the pullbacks need old values:

| Operation | Its pullback needs |
|---|---|
| `a + b` | only the shapes |
| `a * b` | both inputs |
| `linear(x, W, b)` | `x` and `W` |
| `relu(a)` | the sign of the input |
| `tanh(a)`, `sigmoid(a)`, `softmax(a)` | its own output |
| `cross_entropy(z, y)` | the probabilities and the targets |

Every layer leaves three arrays behind: the output of `linear`, the output of `tanh`, and a second
copy of that output inside the pullback. That makes 48 arrays, plus 3 for the input and the loss: 51
arrays, 53.5 MB. **Training memory is mostly activations, and it grows with the depth and with the
batch size.** (Our engine keeps the value of every node. PyTorch is more careful and keeps only what
a pullback needs.)

![Memory during one training step](images/memory.svg)
*What to look at: the red curve climbs in the forward pass, layer by layer, and falls in the
backward pass. The green one (NoGrad) stays flat. The blue one (checkpointing, section 13) climbs
only a little, then computes one piece at a time again.*

**When is it freed?** The loss holds its parents, they hold theirs, and so on. As long as somebody
holds the loss, the whole graph lives. `backward()` releases every node as soon as its pullback has
run: nobody needs that value any more. Only the leaves stay: your parameters and their gradients.

Two things follow, and both are interview favourites:

- **A second `backward()` through the same graph is an error.** The pullbacks are gone. Our engine
  says: `the graph behind this '*' was released by an earlier backward()`.
- **"My memory grows with every step."** Somebody holds a graph. The usual line is
  `total = total + loss`: the total remembers every loss it was made of. Write
  `total += loss.item()` instead. `item()` gives a plain number, and a plain number has no history.

## 12. NoGrad: when you need no gradients

To predict, nobody needs pullbacks. With `NoGrad` the same network keeps **0.0 MB** after the
forward pass, and at most 4.2 MB on the way. From `mlp/mlp_autograd.cpp`:

```cpp
const NoGrad off;  // no graph needed for evaluation
const Tensor<float> logits = model(Xval);
```

While `off` is alive, operations compute their value and nothing else: no parents, no pullback. Each
value is freed as soon as the next layer has used it. At the end of the block, recording is on
again.

Three things are easy to mix up:

| | It switches off | Use it for |
|---|---|---|
| `NoGrad` | the graph, for all operations in the block | validation, generating text |
| `model.eval()` | dropout (it changes what the layers compute) | validation, generating text |
| `t.detach()` | the history of one tensor | a value that should count as a constant |

For validation you need the first **and** the second.

## 13. Activation checkpointing: less memory for more time

16 layers, and the graph remembers all of them: 16 units of memory. Instead, cut the network into 4
pieces of 4 layers. In the forward pass, remember only the value at each cut: 4 units. In the
backward pass, take the last piece, **compute it again** (4 units), go back through it, free it, and
continue with the piece before. At most $4 + 4 = 8$ units. The price: every layer runs forward
twice.

In general, $n$ layers in $k$ pieces need about $k + n/k$ units. For $n = 16$:

| pieces $k$ | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| $k + 16/k$ | 17 | 10 | **8** | 10 | 17 |

The best choice is $k = \sqrt{n}$, which gives $2\sqrt{n}$ units. (The numbers $k$ and $n/k$ always
have the product $n$, and two numbers with a fixed product have the smallest sum when they are
equal.) For 100 layers that is 20 units instead of 100.

The real measurement:

```
                          kept after    at the worst
                          the forward   moment         time
  NoGrad (forward only)       0.0 MB        4.2 MB        26 ms
  the whole graph            53.5 MB       55.6 MB        80 ms
  checkpoint, 2 pieces        5.3 MB       32.5 MB       117 ms
  checkpoint, 4 pieces        7.4 MB       22.0 MB       121 ms
  checkpoint, 8 pieces       11.6 MB       20.0 MB       108 ms
  checkpoint, 16 pieces      20.0 MB       25.2 MB       118 ms
```

The best is 8 pieces here, not 4: inside a piece a layer keeps three arrays, but a cut keeps only
one. So the sum is $k + 3 \cdot 16 / k$, and it is smallest at $k = \sqrt{48} \approx 7$. The extra
time is about one forward run.

```cpp
h = checkpoint<float>([this, lo, size](const Tensor<float>& x) { return run(x, lo, lo + size); }, h);
```

Two details that matter:

- **Dropout** must drop the same units in the second run, or the gradient belongs to another
  network. So `checkpoint` saves the state of the random generator and restores it.
- The piece may use parameters from outside. The first run writes down which ones, so the graph
  knows them as inputs and waits for their gradients.

Large models are almost always trained this way. See [`../distributed/`](../distributed/).

## 14. Layers, optimizers, hooks and the profiler

### Layers (`nn.hpp`)

`Linear(2, 3)` has 2 inputs and 3 outputs: a matrix with $2 \cdot 3 = 6$ weights and 3 biases, so 9
parameters. A layer is just that, some parameters and a function:

```cpp
template <class T> class Linear : public Module<T> {
  public:
    Linear(i64 in, i64 out, bool bias = true) {
        const double bound = 1 / std::sqrt(static_cast<double>(in));
        W = this->add_param("W", init_uniform<T>({out, in}, bound).t());
        if (bias) b = this->add_param("b", init_uniform<T>({out}, bound));
    }
    Tensor<T> operator()(const Tensor<T>& x) const { return linear(x, W, b); }
    Tensor<T> W, b;
};
```

The first weights are drawn evenly between $-1/\sqrt{n}$ and $1/\sqrt{n}$ for $n$ inputs, exactly like
PyTorch's `nn.Linear`. That is a standard deviation of $1/\sqrt{3n}$, smaller than the $\sqrt{2/n}$ that
[`../mlp/`](../mlp/#initialization) recommends for ReLU: the signal shrinks to 0.41 of its size in every
ReLU layer ([why](https://github.com/aman1117/math/blob/main/optimization/README.md#starting-weights)).
Two or three layers don't mind, and a transformer repairs the size with LayerNorm. For a deep network
without it, set `W.value()` yourself, as [`../transformer/`](../transformer/) does.

`Module` keeps two lists: the parameters of this layer (`add_param`) and the layers inside it
(`add_child`). So a model is a tree, and walking through it finds every parameter with its full
name, for example `norm1.gamma`. Three things need that list: the optimizer, saving and loading, and
counting.

**Tied weights.** `share_param` puts the same node into the tree under a second name. Both uses add
to one gradient, and `parameters()` returns it once. Otherwise the optimizer would update it twice.

Available: `Linear`, `Embedding`, `EmbeddingBag`, `LayerNorm`, `RMSNorm`, `Dropout`, `Conv2d`,
`RNN`, `GRU`, `LSTM`.

### Optimizers (`optim.hpp`)

With $w = 2$, the gradient 39 and the learning rate 0.01, SGD gives $w = 2 - 0.01 \cdot 39 = 1.61$.
A training step is four lines (from `mlp/mlp_autograd.cpp`):

```cpp
Tensor<float> loss = cross_entropy(model(Xtr.take(idx)), tr.y.take(idx));
opt.zero_grad();   // gradients add up by default, so clear them
loss.backward();   // backprop
opt.step();        // gradient descent step
```

| Optimizer | One step, with gradient $g$ and learning rate $\eta$ |
|---|---|
| `SGD` | $w \leftarrow w - \eta g$ |
| `SGD` with momentum $\mu$ | $v \leftarrow \mu v + g$, then $w \leftarrow w - \eta v$ |
| `Adam` | $w \leftarrow w - \eta \hat{m} / (\sqrt{\hat{v}} + \epsilon)$, see [`../mlp/`](../mlp/), section 7 |
| `AdamW` with decay $\lambda$ | $w \leftarrow (1 - \eta \lambda) w$, then the Adam step |

**Why AdamW and not Adam with L2?** Two weights, 10 and 1, have the gradient 0. The learning rate is
0.1 and the decay is 0.1.

- AdamW takes 1% off both: 9.90 and 0.99.
- With L2, the decay $\lambda w$ becomes part of the gradient: 1 and 0.1. But Adam divides every
  gradient by its own usual size. So both weights move by the full learning rate: 9.90 and 0.90. The
  small weight lost 10%.

Adam cancels the size of the decay. AdamW keeps the decay away from that division. That is why
Transformers are trained with AdamW.

Adam remembers two numbers per weight ($m$ and $v$), so it needs twice the memory of the weights on
top of the weights and their gradients. It also counts the updates of each parameter separately: a
parameter that gets its first gradient late starts at its own step 1.

### Hooks: act as soon as a gradient is ready

Take $y = w \cdot w \cdot w \cdot v$ with $w = 2$ and $v = 3$. $v$ is used only by the last
operation. So its gradient (8) is complete after the first pullback, while most of the backward pass
is still to come. $w$ is used by the first operation too, so its gradient (36) is complete only at
the very end. A **hook** is a function that runs at exactly that moment:

```cpp
v.on_grad([&](ArrD& g) { log.push_back(f("v {:g}", g[0])), g *= 0.5; });
```

This is the order of events in `gradient_check.cpp` (3, 2 and 1 mark the three products):

```
  OK   a hook runs once, right after the last use of its leaf  (3, v 8, 2, 1, w 36)
```

How does the engine know? While it collects the graph, it counts how often each value is used. Every
pullback counts down for its inputs. At zero the gradient is complete, and the hook runs, once per
`backward()`.

This is how training on many GPUs saves time. As soon as the gradients of the last layers are ready,
they are sent to the other GPUs, while the earlier layers are still computing. See
[`../distributed/`](../distributed/). A hook may also change the gradient in place, as above.

### The profiler: where does the time go?

While a `Profiler` is alive, the engine measures every operation. This is the 16-layer network
again, first with the whole graph and then with 4 checkpoints (`cost_of_gradients.cpp`):

```
  whole graph    calls  forward ms  backward ms
  linear            16       23.75        54.95
  tanh              16        3.94         0.73
  square             1        0.06         0.05
  sum                1        0.04         0.01

  4 checkpoints  calls  forward ms  backward ms
  linear            32       41.10        48.07
  tanh              32        6.26         0.68
  checkpoint         4        0.07         0.08
  leaf               5        0.11         0.00
```

Read it like this: matrix products take almost all the time, and the pullback of `linear` takes a bit
more than twice as long as its forward run (two products instead of one). With checkpoints, `linear`
runs forward 32 times instead of 16.

```cpp
const Profiler p;
net.loss(pieces).backward();
const auto rows = p.table(4);  // operation, calls, forward seconds, backward seconds
```

The forward time of an operation is the time since the previous tensor was created. The backward
time is the time inside its pullback. Without a `Profiler` the engine only tests a pointer, which
costs nothing you could measure.

## 15. How this maps to PyTorch

| Here | PyTorch | Good to know |
|---|---|---|
| `Tensor<float> w(v, true)`, `parameter(v)` | `torch.tensor(v, requires_grad=True)`, `nn.Parameter(v)` | only leaves you create yourself need the flag, it spreads to all results |
| `t.node()->op`, `->parents`, `->pullback` | `t.grad_fn`, `grad_fn.next_functions`, calling `grad_fn` | the `grad_fn` of a leaf is `None` |
| `loss.backward()` | `loss.backward()` | both start with 1 and need a single number |
| `y.backward(g)` | `y.backward(gradient=g)` | the vector-Jacobian product $g^\top J$ |
| `w.grad()` | `w.grad` | both add up until you clear them |
| `const NoGrad off;` | `with torch.no_grad():` | for this thread only, in both |
| `t.detach()` | `t.detach()` | ours copies the numbers, PyTorch shares the memory |
| `checkpoint<float>(part, x)` | `torch.utils.checkpoint.checkpoint(part, x)` | both restore the random generator |
| `w.on_grad(fn)` | `w.register_post_accumulate_grad_hook(fn)` | leaves only, in both |
| `Tensor<T>(value, "name", inputs, pullback)` | `torch.autograd.Function` with `forward` and `backward` | an operation of your own |
| `Profiler` | `torch.profiler.profile` | |
| `gradient_check.cpp` | `torch.autograd.gradcheck` | both use double precision |

Short answers for interviews:

- **`requires_grad`** says "I want the gradient of this leaf". The result of an operation needs a
  gradient if one of its inputs does. Set it to `False` to freeze a layer: its weights get no
  gradient, and if nothing before it needs one either, nothing is recorded at all.
- **`grad_fn`** is the node that made a tensor. It holds the pullback and links to the nodes before
  it. The graph is made of these nodes, built again in every forward pass.
- **`backward()`** walks the graph from the loss to the leaves, latest operation first. It adds to
  `.grad` of the leaves, and frees what the pullbacks had saved. Intermediate values keep no `.grad`
  unless you call `retain_grad()`.
- **`no_grad()`** stops recording. It does not switch off dropout, that is `eval()`.
  `inference_mode()` is a stricter and slightly faster version.
- **`retain_graph=True`** keeps the graph after `backward()`, so that you can walk it again. You
  need it when two losses share a part and you call `backward()` for each. Usually it is better to
  add the losses and walk once: `(loss1 + loss2).backward()`. If you see the error "Trying to
  backward through the graph a second time" and did not plan it, you probably carry a value from the
  last step into this one (the hidden state of an RNN, for example). `detach()` it.
- **In-place changes.** If you change a value that a pullback still needs, the gradient is wrong.
  PyTorch counts the changes of every tensor and raises an error. Our engine does not notice.

What our engine does not have: GPUs, `retain_graph`, second derivatives (our pullbacks compute with
plain arrays, so they record no graph themselves), and the check for in-place changes.

## 16. How this connects to everything else

- **MLP:** `mlp/mlp_autograd.cpp` proves that the engine gives the same gradients as your backward
  pass by hand.
- **RNN and LSTM:** backprop through time is nothing new. The loop over time steps builds a long
  graph, and every step adds to the gradient of the same weights (section 4).
- **CNN:** `conv2d` is one operation with its own pullback. A filter is used at every position, so
  its gradient is a sum over positions.
- **Transformer:** embedding, attention, `linear`, `gelu`, `layer_norm`, residual sums,
  `cross_entropy`. `gradient_check.cpp` checks a tiny GPT with all of them at once: 616 parameters,
  tied weights and a checkpoint included.
- **Large models:** training costs about three forward runs of time (section 7) and memory for all
  activations (section 11). [`../distributed/`](../distributed/) spreads both over many GPUs.

## 17. Practical tips / debugging checklist

- **A new operation?** Run a gradient check, in double precision. Multiply the output by random
  numbers before you sum it: a plain sum can hide a mistake (section 12 of `gradient_check.cpp`
  shows one).
- **A parameter has no gradient** (`has_grad()` is false)? It is not connected to the loss. Look for
  a `detach()`, a `NoGrad`, or a layer you created but never used.
- **The loss does not go down?** Check that `zero_grad()`, `backward()` and `step()` all run, and
  that the optimizer got the parameters of *this* model.
- **The error "released by an earlier backward()"?** You use a value from an older graph. Run the
  forward pass again, add the losses, or `detach()`.
- **NaN?** Look for $\log 0$, a division by 0, or $\sqrt{0}$ (its slope is infinite). Use the fused
  `cross_entropy` and `log_softmax`.
- **Memory grows with every step?** Somebody holds a loss tensor. Keep `loss.item()` instead.
- **Memory is too small?** A smaller batch, checkpointing, `NoGrad` for the validation.
- **The backward pass is slow?** Use the profiler. A real case from this engine: the pullback of
  `slice` once built a full-size array for every slice. A loop over $T$ time steps then costs $T^2$.
  Adding in place made 400 steps about 100 times faster.

## 18. Interview check

Questions that come up in ML engineer interviews. Answer each one out loud in under a minute:

1. What is a computation graph? What are its nodes, and who builds it?
2. What does one operation have to store so that `backward()` works?
3. A value is used twice. What happens to its gradient, and why?
4. In which order must the pullbacks run? What goes wrong in another order?
5. What is a vector-Jacobian product? Why do we never build the Jacobian?
6. Why does deep learning use reverse mode? When is forward mode better?
7. How expensive is a training step compared to a forward pass, and why?
8. Derive the gradients of $Y = XW$ with respect to $W$ and to $X$. How do you check them quickly?
9. Why is the gradient of a bias summed over the batch?
10. Why does `cross_entropy` take logits and not probabilities?
11. Why does training need much more memory than inference? What frees it?
12. `no_grad()`, `eval()` and `detach()`: what does each one do?
13. What is activation checkpointing? What does it cost, and how many pieces are best?
14. What does `retain_graph=True` do? When do you need it, and what is usually better?
15. Why do we call `zero_grad()`? When is it useful not to call it?
16. What is the difference between Adam with L2 and AdamW?
17. Implement a tiny autograd for single numbers with `+` and `*` on a whiteboard (about 30 lines).

## 19. Exercises

1. Change the numbers in `build()` in `graph_visual.cpp`. Work out all gradients on paper first,
   then run it.
2. Break one rule in `tensor.hpp`, for example `1 - y * y` in `tanh`, and run
   `./run autograd/gradient_check`. Which lines fail? Restore it.
3. Write the operation `softplus(a)`, $\log(1 + e^a)$. Its slope is the sigmoid. Add a line for it
   to `gradient_check.cpp`.
4. In `Node::add_grad`, replace `+=` by `=`. Which checks fail, and what do they have in common?
5. Write autograd for single numbers from memory: a struct with a value, a gradient, parents and a
   pullback, plus `+`, `*` and `tanh`. Use it for the network in `mlp/backprop_by_hand.cpp`.
6. In `cost_of_gradients.cpp`, let the depth grow instead of the width. How does the ratio of
   reverse mode to one forward run change?
7. `elementwise` in `tensor.hpp` keeps a second copy of its output for the pullback. Why can the
   pullback not simply hold a `shared_ptr` to its own node? (Who owns whom?) Find a way to save the
   copy, and measure it with `./run autograd/cost_of_gradients`.
8. Add `relu` and `sigmoid` for `Dual` in `cost_of_gradients.hpp`, and check forward mode against
   reverse mode.
9. Write a second derivative: use `backward()` for the gradient and nudge the input for the change
   of the gradient. Test it on $x^3$ at $x = 2$ (the answer is 12).
10. Train the model of `mlp/mlp_autograd.cpp` with gradient accumulation: 4 batches of 8 instead of
    one batch of 32. How must you scale the loss to get the same numbers?

## 20. Resources

- Andrej Karpathy, *The spelled-out intro to neural networks and backpropagation: building
  micrograd* (YouTube): the same idea for single numbers, in two hours.
- Baydin, Pearlmutter, Radul & Siskind, *Automatic Differentiation in Machine Learning: a Survey*
  (2018): forward and reverse mode, clearly explained.
- PyTorch documentation, *Autograd mechanics*: what is saved, in-place operations, `no_grad` and
  `inference_mode`.
- Edward Yang, *PyTorch internals* (blog post, 2019): how the real engine is built.
- Chen, Xu, Zhang & Guestrin, *Training Deep Nets with Sublinear Memory Cost* (2016): the paper
  behind checkpointing and the square root.
- Stanford CS231n notes: "Backpropagation, Intuitions".
- Griewank & Walther, *Evaluating Derivatives*: the book, for the theory behind "all derivatives for
  a few runs".
