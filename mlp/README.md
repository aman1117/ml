# Multi-Layer Perceptron (MLP): the basic neural network

Everything else (CNNs, RNNs, Transformers) is built from the ideas in this
folder: **neurons, activations, forward pass, loss, backpropagation, gradient
descent, and overfitting**. Learn these well and the other models become
"the same thing, wired differently."

<!-- maths -->
> **Maths for this module:** [The dot product](https://github.com/aman1117/math/blob/main/vectors/README.md#the-dot-product) (one neuron) · [Matrix multiplication](https://github.com/aman1117/math/blob/main/matrices/README.md#matrix-multiplication) (a whole layer) · [S-curves and non-linearity](https://github.com/aman1117/math/blob/main/functions/README.md#s-curves-and-non-linearity) (activation functions) · [Softmax, temperature and log-sum-exp](https://github.com/aman1117/math/blob/main/exponents_logs/README.md#softmax-temperature-and-log-sum-exp) (scores to probabilities) · [Cross-entropy and perplexity](https://github.com/aman1117/math/blob/main/information/README.md#cross-entropy-and-perplexity) (the loss) · [The chain rule](https://github.com/aman1117/math/blob/main/derivatives/README.md#the-chain-rule) (how backprop works) · [Gradient of softmax with cross-entropy](https://github.com/aman1117/math/blob/main/backprop/README.md#gradient-of-softmax-with-cross-entropy) (the famous "p - y") · [Starting weights](https://github.com/aman1117/math/blob/main/optimization/README.md#starting-weights) (Xavier and He) · [Momentum and Adam](https://github.com/aman1117/math/blob/main/optimization/README.md#momentum-and-adam) (the optimisers) · [Checking a gradient](https://github.com/aman1117/math/blob/main/backprop/README.md#checking-a-gradient) (the gradient check). [Every section, with the lessons that explain it](https://github.com/aman1117/math/blob/main/where_used/ml.md#mlp).
<!-- /maths -->

## Files

| File | What it teaches |
|------|-----------------|
| `layer_visual.cpp` | **Visual, step by step in your terminal:** how one layer of neurons turns into `X W + b` (talent-show analogy: examples = contestants, neurons = judges). Press Enter for each step. |
| `backprop_by_hand.cpp` | A tiny network computed with plain numbers. Every chain-rule step is printed. |
| `mlp.hpp`, `mlp.cpp` | A full MLP from scratch: any number of layers, ReLU/tanh/sigmoid, softmax + cross-entropy, backprop, mini-batch SGD, L2 regularization. Learns to separate 3 spirals and draws the result in the terminal. |
| `predict.cpp` | Type in a point and the trained model tells you its class and how confident it is. |
| `gradient_check.cpp` | Verifies the backprop code against numerical gradients for every activation. |
| `overfitting.cpp` | Shows overfitting, then fixes it with L2 regularization and more data (~35 s). |
| `mlp_autograd.cpp` | Checks that our [autograd engine](../autograd/) gives the same gradients as the hand-written code, then trains the same model with it. |
| `make_figures.cpp` → `images/` | Generates every picture in this README from real computations (`./run mlp/make_figures`, ~10 s). |

### Suggested order

1. Read section 1 (look at the pictures), then run `./run mlp/layer_visual`.
2. Read sections 2–5, then run `./run mlp/backprop_by_hand` and follow every line.
3. Read section 6, then read `MLP::forward` and `MLP::backward` in `mlp.hpp`.
4. Run `./run mlp/gradient_check`.
5. Read section 7 and train: `./run mlp/mlp`. Then `./run mlp/predict`.
6. Read section 9 and run `./run mlp/overfitting`.
7. Run `./run mlp/mlp_autograd`.
8. Answer the interview questions (section 12) out loud, then do the exercises.

Run everything from the repo root. `./run` builds the program first if needed.

---

## 1. The neuron

A neuron takes some numbers, multiplies each by a **weight**, adds them up
with a **bias**, then applies an **activation function**:

```math
\begin{aligned}
z &= w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b && \text{weighted sum: how strongly do the inputs vote?} \\
a &= f(z) && \text{activation: a non-linear squash}
\end{aligned}
```

- **Weights** say how important each input is (they can be negative).
- **The bias** shifts the threshold: how easily the neuron "fires".
- **Learning** means finding good values for all the weights and biases.

![One neuron](images/neuron.svg)
*What to look at: each input is multiplied by its weight, everything is summed with the bias (z = 4), and ReLU turns z into the output.*

A whole **layer** of neurons is a matrix multiplication. With a batch of $N$
examples as rows:

```math
\begin{aligned}
Z &= XW + b && X: (N, D_{\text{in}}) \quad W: (D_{\text{in}}, D_{\text{out}}) \quad b: (D_{\text{out}},) \quad Z: (N, D_{\text{out}}) \\
A &= f(Z)
\end{aligned}
```

Each **column** of $W$ holds one neuron's weights. $Z$ is a table with $N$ rows and
$b$ is one row: the same $b$ is added to every row of the table (this is called
**broadcasting**). Always track the shapes: most bugs are shape bugs.

![A layer is a matrix multiplication](images/layer_matmul.svg)
*What to look at: **rows of X = examples** (contestants), **columns of W = neurons** (judges, each with their
own opinion of each skill). Every cell of Z is one example's row · one neuron's column + that neuron's bias.
The green cell is the same calculation as the single neuron above. Run `./run mlp/layer_visual`
to watch the table get filled in one cell at a time.*

## 2. Why multiple layers, and why non-linearity?

An **MLP** stacks layers. The output of one layer is the input of the next:

```
input (2) → hidden layer (64, ReLU) → output layer (3 scores, "logits")
```

**Without an activation function, stacking layers is useless.**
$(XW_1)W_2 = X(W_1 W_2)$: two linear layers are just one linear layer. Biases don't
help: $(XW_1 + b_1)W_2 + b_2 = X(W_1 W_2) + (b_1 W_2 + b_2)$ has the same form. A
linear model can only draw straight-line boundaries, and the spirals in this
folder can't be separated by straight lines.

The non-linearity (ReLU, tanh, ...) lets each layer **bend** the space. Many
simple bends stacked together can make any shape (the **universal approximation
theorem**: one hidden layer with enough neurons can approximate any
continuous function on a bounded region, as closely as you like). Deeper networks usually get there with far fewer neurons.

![Why non-linearity](images/why_nonlinearity.svg)
*What to look at: the left two models only draw straight boundaries (53%; blind guessing
would get 33%). Adding a hidden layer **without**
an activation changes nothing. With ReLU the boundaries curve to follow the spirals (97%).*

Try it: `./run mlp/mlp --hidden` (no hidden layer = linear model) gets
about 50% accuracy, and the picture shows straight boundaries.

## 3. Activation functions

| Name | Formula | Derivative | Output range | Notes |
|------|---------|-----------|--------------|-------|
| **Sigmoid** | $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ | $a(1 - a)$ | $(0, 1)$ | Historical. Saturates at both ends (slope $\approx 0$ → **vanishing gradients**). Max slope is only 0.25. Still used for gates (LSTM) and yes/no outputs. |
| **Tanh** | $\tanh(z) = \dfrac{e^{z} - e^{-z}}{e^{z} + e^{-z}}$ | $1 - a^2$ | $(-1, 1)$ | Zero-centered sigmoid. Also saturates. Used in RNNs. |
| **ReLU** | $\max(0, z)$ | $1$ if $z > 0$, else $0$ | $[0, \infty)$ | **Default choice.** Cheap, and doesn't saturate for $z > 0$. Downside: "dead" neurons stuck at $z < 0$ never update. |
| GELU / SiLU | smooth ReLU-like | — | — | Used in Transformers (GPT uses GELU). |

Here $e \approx 2.718$ and $a$ is the output of the function. To get a feeling for the sigmoid:
$\sigma(-2) = 0.12$, $\sigma(0) = 0.5$, $\sigma(2) = 0.88$.

**Where the derivatives come from.** For the sigmoid, differentiate $(1 + e^{-z})^{-1}$:

```math
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \underbrace{\frac{1}{1 + e^{-z}}}_{a} \cdot \underbrace{\frac{e^{-z}}{1 + e^{-z}}}_{1 - a} = a(1 - a)
```

It is never larger than 0.25, because $a(1 - a) = \tfrac{1}{4} - (a - \tfrac{1}{2})^2$: a quarter minus something
that cannot be negative. The best case is $a = \tfrac{1}{2}$.

**Saturation** matters: if $f'(z) \approx 0$, almost no gradient flows back through
that neuron, so the weights before it barely learn. This is the same problem
that hurts RNNs (see `rnn/README.md`, section 5).

![Activation functions](images/activations.svg)
*What to look at: the bottom row (the slope) is what backprop multiplies by. Red zones = slope ≈ 0 = no learning
signal. Sigmoid's best slope is only 0.25, while ReLU passes the gradient through unchanged (slope 1) for z > 0.*

## 4. Forward pass

"Forward pass" just means running the network on an input to get the output:

```math
\begin{aligned}
A_0 &= X \\
Z_1 &= A_0 W_1 + b_1, \quad A_1 = \mathrm{ReLU}(Z_1) && \text{hidden layer} \\
Z_2 &= A_1 W_2 + b_2 && \text{output logits (no activation)}
\end{aligned}
```

We **save** (cache) $A_0, Z_1, A_1, \dots$ because the backward pass needs them.
That's why training uses more memory than inference.

![Forward and backward pass](images/network.svg)
*What to look at: every grey line is one weight. Forward (blue) turns inputs into class scores, layer by layer.
Backward (red) starts from the error at the end and walks back through the same layers to find each weight's gradient.*

## 5. Loss: how wrong are we?

The **loss** is a single number that measures how bad the predictions are. Training = making it small.

- **Regression** (predict a number): mean squared error, $L = \mathrm{mean}\big((\hat{y} - y)^2\big)$.
  `backprop_by_hand.cpp` uses it with a $\tfrac{1}{2}$ in front, so that the 2 from the derivative of the
  square cancels. The best weights stay the same.
- **Classification** (pick a class): **softmax + cross-entropy**. Used in `mlp.hpp`.

**An example first.** The network gives the scores $(2, 1, 0)$ for three classes. Exponentials make them positive:
$e^2 = 7.39$, $e^1 = 2.72$, $e^0 = 1$. Their sum is $11.11$. Divide each by the sum and you get probabilities:
$(0.67, 0.24, 0.09)$. If class 0 is correct, the loss is $-\log 0.67 = 0.41$. In general:

```math
\begin{aligned}
p_k &= \mathrm{softmax}(z)_k = \frac{e^{z_k}}{\sum_j e^{z_j}} && \text{turn scores into probabilities that sum to 1} \\
L &= -\log p_{y} \quad (y = \text{correct class}) && \text{small if the model is confident AND right}
\end{aligned}
```

($\log$ always means the natural logarithm here, the same as $\ln$.)

- If the model gives the right class probability 1.0, $L = 0$.
- If it gives 0.01, $L = -\ln 0.01 = 4.6$. Confident-and-wrong is punished hard.
- Random guessing gives every one of $C$ classes the probability $1/C$, so $L = -\ln(1/C) = \ln C$ (1.10 for
  3 classes). That's a good sanity check at epoch 1.

The gradient of softmax + cross-entropy is beautifully simple ($\partial L / \partial z$ asks how $L$ changes
when one score changes a little; section 6 explains the idea):

```math
\frac{\partial L}{\partial z} = p - \mathrm{onehot}(y) \qquad \text{predicted probabilities minus the truth}
```

Why? Take the logarithm of the fraction: $L = -\ln p_y = -z_y + \ln \sum_j e^{z_j}$. The derivative of the second
term with respect to $z_k$ is $e^{z_k} / \sum_j e^{z_j} = p_k$. The first term adds $-1$ only when $k = y$. So the
gradient is $p_k - 1$ for the correct class and $p_k$ for every other class. In the example above it is
$(0.67 - 1, 0.24, 0.09) = (-0.33, 0.24, 0.09)$: raise the correct score, lower the other two.

## 6. Backpropagation (the important part)

Goal: for **every** weight, find $\partial L / \partial w$, i.e. "if I nudge this weight up a tiny
bit, how much does the loss change?" Then we know which direction to move it.

**The chain rule**: if $L$ depends on $y$, and $y$ depends on $w$, then
$\dfrac{\partial L}{\partial w} = \dfrac{\partial L}{\partial y} \cdot \dfrac{\partial y}{\partial w}$. Backprop applies this from the loss **backwards**
through the network, reusing results so every gradient is computed in one pass.

Worked example (exactly what `backprop_by_hand.cpp` prints). Forward:

```math
z_1 = w_1 x_1 + w_2 x_2 + b_1 \;\to\; h = \tanh(z_1) \;\to\; \hat{y} = w_3 h + b_2 \;\to\; L = \tfrac{1}{2}(\hat{y} - y)^2
```

Backward:

```math
\begin{aligned}
\frac{\partial L}{\partial \hat{y}} &= \hat{y} - y \\
\frac{\partial L}{\partial w_3} &= \frac{\partial L}{\partial \hat{y}} \cdot h & \frac{\partial L}{\partial b_2} &= \frac{\partial L}{\partial \hat{y}} \\
\frac{\partial L}{\partial h} &= \frac{\partial L}{\partial \hat{y}} \cdot w_3 \\
\frac{\partial L}{\partial z_1} &= \frac{\partial L}{\partial h} \cdot (1 - h^2) & &\leftarrow \text{through tanh} \\
\frac{\partial L}{\partial w_1} &= \frac{\partial L}{\partial z_1} \cdot x_1 & \frac{\partial L}{\partial w_2} &= \frac{\partial L}{\partial z_1} \cdot x_2 & \frac{\partial L}{\partial b_1} &= \frac{\partial L}{\partial z_1}
\end{aligned}
```

With the numbers of that script: $z_1 = 0.5$, $h = \tanh(0.5) = 0.462$, $\hat{y} = 0.8 \cdot 0.462 + 0.1 = 0.470$, and the
target is $y = 0.5$. So $\partial L / \partial \hat{y} = 0.470 - 0.5 = -0.030$ and
$\partial L / \partial w_3 = -0.030 \cdot 0.462 = -0.014$. It is negative: raising $w_3$ a little lowers the loss.

Notice the pattern: **gradient arriving from above × local derivative**.

![Backprop on a computational graph](images/backprop_graph.svg)
*What to look at: the top graph shows forward values and gradients. Follow the backward cards
from A on the right to D on the left: each step multiplies the incoming gradient by a local derivative.
At the output, gradients branch to w3, b2, and h; the gradient for h continues through tanh
to w1, w2, and b1. We do not update h or z1 directly: their gradients help compute parameter gradients.
The bottom table shows the optimizer's updates and the next forward pass.
All gradients use the old parameters, before any updates.*

The same pattern in matrix form, for one layer $Z = A_{\text{prev}} W + b$, $A = f(Z)$
(this is `MLP::backward`; $dX$ is short for $\partial L / \partial X$):

```math
\begin{aligned}
dZ &= dA \odot f'(Z) && \text{through the activation } (\odot = \text{element-wise}) \\
dW &= A_{\text{prev}}^\top dZ && \text{gradient for this layer's weights} \\
db &= \textstyle\sum_{n=1}^{N} dZ_n && \text{sum of } dZ \text{ over the batch} \\
dA_{\text{prev}} &= dZ\, W^\top && \text{pass the gradient down to the previous layer}
\end{aligned}
```

The loss is a mean over the batch, so the walk starts at the last layer with
$dZ = (p - \mathrm{onehot}(y)) / N$.

**Why** $dW = A_{\text{prev}}^\top dZ$? Look at one weight. $Z_{nj} = \sum_i A_{ni} W_{ij} + b_j$, so $W_{ij}$ touches
$Z_{nj}$ in every example $n$, each time multiplied by $A_{ni}$. Add up all these effects:
$dW_{ij} = \sum_n A_{ni} dZ_{nj}$. That sum is one entry of $A_{\text{prev}}^\top dZ$.

**Shape trick** (to remember it): $dW$ must have the same shape as $W$, and there's only one way to
multiply $A_{\text{prev}}$ $(N, D_{\text{in}})$ and $dZ$ $(N, D_{\text{out}})$ to get $(D_{\text{in}}, D_{\text{out}})$. If you
forget the formula, the shapes tell you (unless all sizes happen to be equal).

**Always gradient-check** new backprop code (`gradient_check.cpp`): compare
against $\dfrac{L(w + \epsilon) - L(w - \epsilon)}{2\epsilon}$. It's slow but it can't be wrong in the same way.
Nudging to both sides is much more exact than nudging to one. For $w^3$ at $w = 1$ (true slope 3) and
$\epsilon = 0.1$, one side gives 3.31 and two sides give 3.01. Don't make $\epsilon$ too small either: below about
$5 \times 10^{-6}$ the rounding errors of the computer take over.

**Autograd** (`loss.backward()` in PyTorch and in our own [`../autograd/`](../autograd/)) does exactly this for you
automatically. `mlp_autograd.cpp` proves it gives the same numbers.

## 7. Gradient descent: actually learning

The gradient points uphill (the direction that increases the loss). So step the other way:

```math
w \leftarrow w - \eta \, \frac{\partial L}{\partial w} \qquad (\eta = \text{learning rate})
```

Repeat thousands of times and the loss rolls downhill.

![Gradient descent and the learning rate](images/gradient_descent.svg)
*What to look at: the rings are a loss "map" for two weights (center ★ = lowest loss). Each red dot is one
update step. Too small a learning rate creeps along, a good one arrives, and too big a one overshoots
further every step and explodes. This is why the loss becomes NaN when lr is too high.*

**Where is the limit?** The steep direction of this picture is $L = \tfrac{1}{2} \cdot 10 w^2$, with slope $10w$. One step gives
$w - \eta \cdot 10 w = (1 - 10\eta) w$: every step multiplies $w$ by $1 - 10\eta$. For the three learning rates that
factor is $0.8$ (shrinks slowly), $-0.5$ (shrinks fast, changing sides) and $-1.05$ (grows a little every step: it
explodes). The limit is where the factor reaches $-1$: $\eta = 0.2$. The steeper the loss, the smaller the
learning rate must be.

- **Learning rate (lr):** the step size. Too small: slow. Too big: the loss bounces or explodes (NaN).
  It's the single most important hyperparameter. Try 0.01, 0.1, 1.0.
- **Batch GD** uses all data per step (accurate but slow). **Stochastic GD (SGD)** uses
  1 example (noisy). **Mini-batch SGD** uses e.g. 32 examples, the standard compromise.
  The noise even helps escape bad spots.
- **Epoch:** one pass over the whole training set. Shuffle every epoch.
- **Better optimizers:** **Momentum** keeps a running "velocity" to smooth out zig-zags.
  **Adam** adapts the step size per parameter. Adam (AdamW) is the default for
  Transformers/LLMs, and SGD+momentum is common for CNNs.

Adam keeps two running averages per weight: $m$, the recent gradients, and $v$, their recent squares. With
gradient $g$ at step $t$ (usually $\beta_1 = 0.9$, $\beta_2 = 0.999$):

```math
\begin{aligned}
m &\leftarrow \beta_1 m + (1 - \beta_1) g & v &\leftarrow \beta_2 v + (1 - \beta_2) g^2 \\
\hat{m} &= \frac{m}{1 - \beta_1^t} & \hat{v} &= \frac{v}{1 - \beta_2^t} && \text{(both start at 0, so early values are too small: correct them)} \\
w &\leftarrow w - \eta \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
\end{aligned}
```

First step with $g = 0.02$: $m = 0.002$, $\hat{m} = 0.002 / 0.1 = 0.02$; $v = 4 \times 10^{-7}$, $\hat{v} = 0.0004$, and
$\sqrt{\hat{v}} = 0.02$. The step is $\eta \cdot 0.02 / 0.02 = \eta$. With a gradient of 200 the first step is also $\eta$. That is
the point: Adam divides by the usual size of the gradient, so every weight moves at a similar speed.

### Initialization

Start weights **small and random**:
- **All zeros:** every neuron in a layer computes the same thing and gets the same
  gradient forever (the symmetry is never broken).
- **Too large:** activations saturate or explode.
- **He init** ($\text{std} = \sqrt{2 / \text{fan-in}}$) for ReLU and **Xavier-style init** ($\sqrt{1 / \text{fan-in}}$) for
  tanh keep the signal's size stable from layer to layer. `mlp.hpp` uses these. (Xavier's original
  formula is $\sqrt{2 / (\text{fan-in} + \text{fan-out})}$; it is the same when both are equal.)

**Why exactly these numbers?** *Std* is the standard deviation: the typical distance from the mean. Its square is the
**variance**. The fan-in $n$ is the number of inputs of a neuron. A neuron adds $n$ terms $w_i x_i$, and variances of
independent terms add up: with inputs of variance 1, the sum has variance $n \cdot \mathrm{Var}(w)$. To keep it at 1
we need $\mathrm{Var}(w) = 1/n$, that is std $\sqrt{1/n}$. ReLU throws away the negative half of the signal, so for ReLU
we double it: $\mathrm{Var}(w) = 2/n$. With the wrong size, say twice too large, the signal doubles in every layer: after
10 layers it is $2^{10} = 1024$ times too large.

## 8. Training loop, in one picture

```
for each epoch:
    shuffle the training data
    for each mini-batch (X, y):
        logits, cache = forward(X)                 // 1. predict
        loss, dlogits = cross_entropy(logits, y)   // 2. measure the error
        grads = backward(dlogits, cache)           // 3. backprop
        params -= lr * grads                       // 4. update
    evaluate on validation data                    // 5. are we generalizing?
```

This loop is the same for every model in this repo, up to GPT.

## 9. Overfitting (and underfitting)

We don't care about doing well on the training data. We care about **new**
data. So we split the data:

- **Training set:** used to update the weights.
- **Validation set:** used to choose hyperparameters and decide when to stop. Never trained on.
- **Test set:** touched once at the very end to report the final score.

| | Train loss | Val loss | Meaning | Fix |
|---|---|---|---|---|
| **Underfitting** | high | high | Model too simple / not trained enough | Bigger model, train longer, higher lr |
| **Good fit** | low | low (close to train) | 🎉 | — |
| **Overfitting** | very low | high / rising | Memorized the training noise | See below |

`overfitting.cpp` output (60 training points, ~67k-parameter network):

```
 epoch | train loss | val loss | train acc | val acc
   281 |   0.179    |  0.673   |    98%    |   83%  <- best val loss (early stopping)
  2000 |   0.009    |  0.900   |   100%    |   87%
```

Train loss goes to ~0 while val loss climbs: the model becomes **over-confident**
on new points. (Val *accuracy* can still creep up while val *loss* gets worse.
Loss also measures confidence, which is why we watch it.)

![Overfitting](images/overfitting.svg)
*What to look at: left, the gap opening between the blue (training) and orange (validation) curves after
epoch 281 is overfitting. Middle vs right: the same network without and with L2 regularization. Regularization
gives up a little training accuracy (100% → 98%) but nearly halves validation loss (0.90 → 0.47).*

**Fixes, roughly in order of how much they help:**
1. **More data.** In Part 3 of `overfitting.cpp`, best val loss goes from 0.67 to 0.26.
2. **L2 regularization / weight decay:** add $\tfrac{1}{2} \lambda \sum w^2$ to the loss, which keeps weights
   small and the function smooth. $\lambda$ sets the strength (0.01 in the picture; `--reg` in `mlp.cpp`).
   The gradient gains a $+\lambda w$ term, so each step first multiplies every weight by $1 - \eta\lambda$: it shrinks.
3. **Early stopping:** keep the weights from the epoch with the best val loss.
4. **Dropout:** randomly zero neurons during training so no single neuron can be relied on. With drop
   probability $p$, divide the kept ones by $1 - p$, so that the average signal stays the same.
5. **A smaller model.**

**Bias–variance tradeoff:** simple models underfit (high bias), and huge models
overfit small datasets (high variance). Here *bias* is the error from being too simple (not the $b$ of a neuron),
and *variance* is how much the result would change with a different training set. Modern LLMs are huge but are trained on
so much data that they mostly sit on the "more data" side of this.

## 10. How this connects to everything else

- **RNN:** an MLP layer applied at every timestep, reusing the same weights, with the
  previous hidden state as an extra input. Backprop through time = this folder's
  backprop on the unrolled network.
- **CNN:** an MLP whose weights are shared across positions in an image.
- **Transformer:** attention layers plus **MLP blocks** (`Linear → GELU → Linear`) in every
  layer. In GPT-style models, about 2/3 of the parameters are in these MLPs.

## 11. Practical tips / debugging checklist

- **First-step loss $\approx \ln C$?** If not, the initialization or the loss is wrong.
- **Overfit a tiny batch first** (e.g. 10 examples → ~0 loss). If the model can't, there's a bug.
- **Loss is NaN** → lower the lr, and check $\log(0)$ / $\exp(\text{big})$ (softmax must subtract the largest score $m$
  first; this changes nothing, because $\frac{e^{z_k - m}}{\sum_j e^{z_j - m}}$ has the factor $e^{-m}$ on top and below).
- **Loss is flat** → the lr is too small, there are dead ReLUs, or the gradients don't reach the weights (gradient check!).
- **Always print shapes** when something is off.

## 12. Interview check

Questions that come up in ML engineer interviews. Answer each one out loud in under a minute:

1. Why do we need non-linear activation functions?
2. Derive the gradient of softmax + cross-entropy w.r.t. the logits.
3. Write backprop for a 2-layer MLP from memory (shapes included).
4. Why not initialize all weights to zero?
5. Sigmoid vs tanh vs ReLU: pros and cons? What is a dead ReLU?
6. What happens if the learning rate is too high? Too low?
7. Batch vs mini-batch vs stochastic gradient descent?
8. How do you detect overfitting? Name 4 ways to reduce it.
9. What's the difference between the validation set and the test set?
10. How does Adam differ from SGD? What is weight decay?
11. Why does training use more memory than inference?
12. How would you debug a network whose loss isn't going down?

## 13. Exercises

1. In `backprop_by_hand.cpp`, change the activation to sigmoid and redo the derivatives on paper first.
2. Break one line in `MLP::backward()` and confirm that `gradient_check.cpp` catches it.
3. `./run mlp/mlp --hidden` (linear model): what does the picture look like, and why?
4. Compare `--activation relu`, `tanh` and `sigmoid`, and `--hidden 8` vs `--hidden 64 64`.
5. Try `--lr 0.01`, `--lr 0.5` and `--lr 5`. Describe what happens.
6. Add **momentum** to `sgd_step` (`v = 0.9*v - lr*g; w += v`). Does it train faster?
7. Implement **dropout** in `forward` (training only) and use it in `overfitting.cpp`.
8. Implement **early stopping** in `train()`: save the best weights by val loss.
9. Train on the MNIST digits with your MLP. The files are a short header followed by raw bytes, so a reader
   is about 20 lines of C++. ~97% is achievable.

## 14. Resources

- 3Blue1Brown, *Neural Networks* series (YouTube), chapters 1–4: best visual intuition.
- Andrej Karpathy, *Neural Networks: Zero to Hero*, video 1 ("micrograd"): build backprop from scratch.
- Stanford CS231n notes: "Optimization", "Backpropagation", "Neural Networks Part 1–3".
- Michael Nielsen, *Neural Networks and Deep Learning* (free online book), chapters 1–3.
- Goodfellow, Bengio & Courville, *Deep Learning*, chapters 6–8.
