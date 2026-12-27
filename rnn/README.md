# Recurrent Neural Networks (RNNs)

A hands-on guide to vanilla RNNs: the intuition, the math, a from-scratch C++
implementation, and the same model on our own autograd engine.

> **Prerequisite:** [`../mlp/`](../mlp/). An RNN is an MLP layer reused at every
> timestep, so learn backprop and gradient descent there first.

<!-- maths -->
> **Maths for this module:** [Recurrences and fixed points](https://github.com/aman1117/math/blob/main/sequences_sums/README.md#recurrences-and-fixed-points) (the hidden state) · [S-curves and non-linearity](https://github.com/aman1117/math/blob/main/functions/README.md#s-curves-and-non-linearity) (tanh) · [Cross-entropy and perplexity](https://github.com/aman1117/math/blob/main/information/README.md#cross-entropy-and-perplexity) (the loss per character) · [The chain rule over many paths](https://github.com/aman1117/math/blob/main/backprop/README.md#the-chain-rule-over-many-paths) (backpropagation through time) · [Vanishing and exploding gradients](https://github.com/aman1117/math/blob/main/backprop/README.md#vanishing-and-exploding-gradients) (why plain RNNs forget) · [Length and distance](https://github.com/aman1117/math/blob/main/vectors/README.md#length-and-distance) (gradient clipping) · [Sampling from a model](https://github.com/aman1117/math/blob/main/randomness/README.md#sampling-from-a-model) (writing text). [Every section, with the lessons that explain it](https://github.com/aman1117/math/blob/main/where_used/ml.md#rnn).
<!-- /maths -->

## Files

| File | What it teaches |
|------|-----------------|
| `rnn.hpp`, `rnn.cpp` | Full RNN from scratch: forward pass, backprop through time (BPTT), Adagrad, sampling. Trains a character-level language model and saves it to `model.bin`. |
| `generate.cpp` | Loads the trained model. You type the start of some text and it continues it. |
| `gradient_check.cpp` | Verifies the hand-written BPTT gradients against numerical gradients. |
| `vanishing_gradients.hpp`, `vanishing_gradients.cpp` | Shows numerically why gradients vanish or explode over long sequences. |
| `rnn_autograd.cpp` | Same model on our [autograd engine](../autograd/), plus a check that its RNN layer computes exactly the equations below. |
| `input.txt` | Small training text. Replace it with any text you like. |
| `rnn_step_visual.cpp` | Step-by-step terminal walkthrough: watch the trained RNN read a prompt one character at a time (input, memory, the two contributions, `tanh`, top-5 next-char guesses). |
| `make_figures.cpp` | Trains the model and draws every picture in this README into `images/`. All numbers in the pictures are computed, not made up. |
| `images/` | The figures (SVG) shown below. |

### Suggested order

1. Read sections 1–2 of this file (look closely at the pictures).
2. Run `./run rnn/rnn_step_visual` and press Enter to step through the RNN
   reading `keep` one character at a time. Then try
   `./run rnn/rnn_step_visual --prompt "said the keep"`.
3. Read sections 3–4.
4. Read `rnn.hpp` top to bottom, then run `./run rnn/gradient_check`.
5. Train: `./run rnn/rnn`. Watch the samples improve.
   Then talk to it: `./run rnn/generate` and type a prompt like `The keeper`.
   It's a text *continuer*, not a chatbot: it only predicts the next character
   in the style of `input.txt`.
6. Read section 5, then run `./run rnn/vanishing_gradients`.
7. Run `./run rnn/rnn_autograd` and compare it with the hand-written version.
8. Read section 8 (how this leads to ChatGPT) and answer the interview questions in section 9.
9. Do the exercises at the end.

To redraw the pictures: `./run rnn/make_figures` (a few seconds).

Run everything from the repo root. `./run` builds the program first if needed.

---

## 1. Why RNNs?

A feed-forward network (MLP/CNN) maps one fixed-size input to one output and has
**no memory**. Many problems are **sequences** where order matters and lengths vary:
text, audio, time series, DNA.

An RNN processes a sequence **one element at a time** and keeps a **hidden state**
$h_t$, a vector that summarizes everything seen so far. At each step it:

1. reads the current input $x_t$,
2. combines it with the previous memory $h_{t-1}$,
3. produces a new memory $h_t$ (and optionally an output $y_t$).

The **same weights are reused at every timestep** (weight sharing). This is what lets
an RNN handle sequences of any length with a fixed number of parameters.

## 2. The equations

```math
\begin{aligned}
h_t &= \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b_h) && \text{new hidden state} \\
y_t &= W_{hy} h_t + b_y && \text{output logits} \\
p_t &= \mathrm{softmax}(y_t) && \text{probabilities over the vocabulary}
\end{aligned}
```

![One RNN time step](images/rnn_cell.svg)

**What to look at:** the new memory $h_t$ is built from two arrows, what the cell just
read ($W_{xh} x_t$, blue) and what it remembered ($W_{hh} h_{t-1}$, orange). $h_t$ then goes
up to make a prediction *and* right to become the next step's memory. The inset shows
the real trained model: after reading "said the k" it gives 92% to `'e'`.

Shapes (column vectors, as in `rnn.hpp`), with $V$ = input/vocab size and $H$ = hidden size:

| Symbol | Shape | Meaning |
|--------|-------|---------|
| $x_t$  | $(V, 1)$ | input at step $t$ (one-hot character) |
| $h_t$  | $(H, 1)$ | hidden state / memory |
| $W_{xh}$ | $(H, V)$ | input → hidden |
| $W_{hh}$ | $(H, H)$ | hidden → hidden (**the recurrence**) |
| $W_{hy}$ | $(V, H)$ | hidden → output |
| $b_h$, $b_y$ | $(H, 1)$, $(V, 1)$ | biases |

$h_{-1}$ (the initial state) is usually zeros.

**One-hot** means: a 1 at the place of the character and 0 everywhere else. So $W_{xh} x_t$ is
simply one column of $W_{xh}$, and `rnn.hpp` just picks that column.

In [`../mlp/`](../mlp/) an example is a row and a layer computes $XW + b$. Here a vector is a column
and a layer computes $Wx + b$. It is the same rule with rows and columns swapped.

**Why $\tanh$?** It keeps $h$ in $(-1, 1)$, so repeatedly applying $W_{hh}$ doesn't blow
up the activations, and it's zero-centered. ReLU RNNs exist but are harder to keep stable.

### Unrolling

An RNN is a deep feed-forward network with one layer per timestep, all sharing weights:

```
          y_0         y_1         y_2
           ↑           ↑           ↑
         [W_hy]      [W_hy]      [W_hy]
           ↑           ↑           ↑
h_{-1} → [ h_0 ] ──→ [ h_1 ] ──→ [ h_2 ] ──→ ...
   W_hh    ↑    W_hh   ↑    W_hh   ↑
         [W_xh]      [W_xh]      [W_xh]
           ↑           ↑           ↑
          x_0         x_1         x_2
```

Sequence length = depth. This view explains both how training works (backprop
through the unrolled graph) and why it's hard (very deep networks → vanishing gradients).

![The RNN unrolled over "keepe"](images/unrolled.svg)

**What to look at:** the boxes with the same colour are the *same* matrix, reused at every
step; only $h$ changes. Each step has its own target (the next character) and its own
loss, and the chunk's loss is their sum. The note at the bottom shows that the memory
matters: with an empty $h_{-1}$ the same model is far less sure that `'e'` follows "ke".

To see the same thing with real numbers in your terminal, run
`./run rnn/rnn_step_visual`.

### Looking inside: what the memory `h_t` looks like

![Hidden state heatmap](images/hidden_state.svg)

**What to look at:** each column is the full memory right after one character. Some
units learn readable jobs on their own, like the highlighted "just saw a space" unit.
Most values sit near $\pm 1$, so $\tanh$ is saturated (its slope is $\approx 0$ there), which matters for section 5.

## 3. Training: loss and Backpropagation Through Time (BPTT)

For a character language model, the target at step $t$ is the next character.
The loss is the summed cross-entropy:

```math
L = \sum_t -\log p_t[\text{target}_t]
```

Here $p_t[\text{target}_t]$ is the probability that the model gave to the correct character, and $\log$ is
the natural logarithm. **Why a sum?** The probability of the whole text is the *product* of the
probabilities of its characters (each given the ones before it), and the logarithm turns a product into
a sum. Two characters with probabilities 0.5 and 0.25 have $0.5 \cdot 0.25 = 0.125$ together, and
$-\log 0.125 = 2.08 = 0.69 + 1.39$.

**BPTT** is ordinary backprop on the unrolled graph. Because weights are shared,
**each weight's gradient is the sum of its gradients at every timestep**. The smallest example:
$y = w \cdot (w \cdot x)$ uses $w$ twice. Its slope is $2wx = wx + wx$, one part for each use.

Going backwards from the last step, with $dh_{\text{next}} = 0$ initially ($dX$ is short for $\partial L / \partial X$,
$\odot$ multiplies element by element, and $W^\top$ is $W$ with rows and columns swapped):

```math
\begin{aligned}
dy_t &= p_t - \mathrm{onehot}(\text{target}_t) && \text{softmax + cross-entropy gradient} \\
dW_{hy} &\mathrel{+}= dy_t \, h_t^\top \\
db_y &\mathrel{+}= dy_t \\
dh_t &= W_{hy}^\top dy_t + dh_{\text{next}} && \text{from the output AND from the future} \\
da_t &= (1 - h_t^2) \odot dh_t && \text{through tanh } (\tanh' = 1 - \tanh^2) \\
dW_{xh} &\mathrel{+}= da_t \, x_t^\top \\
dW_{hh} &\mathrel{+}= da_t \, h_{t-1}^\top \\
db_h &\mathrel{+}= da_t \\
dh_{\text{next}} &= W_{hh}^\top da_t && \text{pass gradient to step } t-1
\end{aligned}
```

The key line is $dh_t = W_{hy}^\top dy_t + dh_{\text{next}}$. The hidden state affects the loss
**now** (through the output) **and in the future** (through $h_{t+1}$), so both paths
contribute to the gradient.

![Gradient of the last step's loss flowing back through time](images/bptt.svg)

**What to look at:** this is the $dh_{\text{next}} = W_{hh}^\top da_t$ line run backwards from the
*last* prediction only, on a real 25-character chunk. Each bar is how much learning
signal reaches that earlier step: the length of the gradient vector there. It fades as it goes back
(log scale!), so early characters barely get credit for the last prediction. Section 5 explains why.

### Truncated BPTT

Backpropagating through a whole book is impossible, so we split the text into chunks
of `seq_len` (e.g. 25) characters:

- **Forward**: carry the hidden state across chunks, so the model keeps context.
- **Backward**: only backprop within the chunk. Gradients don't flow across chunk boundaries.

In `rnn.hpp` this happens naturally: `backward()` sees one chunk only. With autograd
(`rnn_autograd.cpp`, or PyTorch) you call `h = h.detach()` between chunks.

### Gradient clipping

Gradients can occasionally explode (section 5). Clipping, either element-wise
(`std::clamp`) or by global norm (`clip_grad_norm`), is a standard, cheap fix.

- **Element-wise:** every single number is limited, in `rnn.hpp` to the range from -5 to 5.
- **By global norm** (PyTorch: `clip_grad_norm_`): put all gradients into one long vector $g$. Its length is
  $\lVert g \rVert = \sqrt{g_1^2 + g_2^2 + \dots}$. If the length is above a limit $c$, multiply $g$ by
  $c / \lVert g \rVert$: the direction stays, only the length changes. Example: $(3, 4)$ has length 5. Clipped to
  length 1 it becomes $(0.6, 0.8)$.

The clipped gradient then moves the weight. `rnn.hpp` uses **Adagrad**. For every weight it keeps $m$, the
sum of all its squared gradients so far ($\eta$ is the learning rate, 0.1):

```math
m \leftarrow m + g^2 \qquad\qquad w \leftarrow w - \frac{\eta \, g}{\sqrt{m + 10^{-8}}}
```

At the first step $m = g^2$, so the weight moves by $\eta$, however big the gradient is. After that, a weight
that has seen big gradients takes smaller steps. (The $10^{-8}$ only prevents a division by zero.)

### Watching it learn

![Training loss and samples](images/training_progress.svg)

**What to look at:** the loss starts at random guessing, $\ln 44 \approx 3.78$ per character,
and falls to about 1. The samples underneath go from random symbols, to "the the the",
to word-like text. This is what `./run rnn/rnn` prints, drawn as a picture.
(The plot shows loss *per character*; `rnn.cpp` prints the sum over 25 characters.)
The jump at the very start comes from Adagrad's first steps: they move most weights by about 0.1,
while the weights start at about 0.01.

## 4. Inference: sampling text

To generate text: feed a seed character, get $p_t$, **sample** the next character
from $p_t$, feed it back as the next input, and repeat.

**Temperature** controls randomness: $p = \mathrm{softmax}(y / T)$.
Take two characters with the scores 2 and 0. $T = 1$ gives 88% and 12%. $T = 0.5$ doubles the scores to
4 and 0: 98% and 2%. $T = 2$ halves them to 1 and 0: 73% and 27%.
- $T < 1$: more confident and repetitive.
- $T > 1$: more random and creative, with more errors.

![Next-character probabilities at three temperatures](images/next_char_probs.svg)

**What to look at:** after "The keepe" the model's favourite is `'r'` (38% at $T = 1$).
$T = 0.5$ makes the favourite win more often (65%), while $T = 2$ flattens the bars (18%) so unlikely
characters get picked much more often. The logits are the same; only the division by $T$ changes.

During training we use **teacher forcing**: the true previous character is the
input, not the model's own prediction.

## 5. Vanishing and exploding gradients

How much does the loss at step $t$ depend on the hidden state at an earlier step $k$?

**One unit first.** Take $h_t = \tanh(w h_{t-1})$. By the chain rule, every step back multiplies the slope by
$(1 - h_t^2) w$. With $w = 0.9$ each factor is at most 0.9, so after 20 steps at most $0.9^{20} = 0.12$ of the
signal is left.

**Many units.** Now the slopes form a table, the **Jacobian** $\partial h_t / \partial h_k$: how much each unit of $h_t$
(row) changes with each unit of $h_k$ (column). Every step back multiplies it by one matrix:

```math
\frac{\partial h_t}{\partial h_k} = \prod_{i=k+1}^{t} \mathrm{diag}(1 - h_i^2) \, W_{hh}
```

$\prod$ means: multiply all the factors, with the newest step on the left. $\mathrm{diag}(1 - h_i^2)$ is a matrix with the
$\tanh$ slopes of step $i$ on its diagonal and zeros elsewhere, so it multiplies each row of $W_{hh}$ by the slope
of that unit.

This is a product of $t - k$ matrices. How much can one matrix stretch a vector? At most by its **largest
singular value** (that is the definition). Roughly:

- If the largest singular value of $W_{hh}$ (times the tanh slope $\le 1$) is **$< 1$**, the
  product **shrinks exponentially** → **vanishing gradients**. The model can't
  learn long-range dependencies because the signal from far back is ~0.
- If it is **$> 1$**, the product can **grow exponentially** → **exploding gradients**,
  which cause unstable training and NaNs.
- Saturated tanh units ($\lvert h \rvert \approx 1$ → slope $\approx 0$) make vanishing even worse.

`vanishing_gradients.cpp` shows this numerically:

![Gradient norm vs distance for different W_hh radii](images/vanishing_gradients.svg)

**What to look at:** on a log scale, $\text{radius}^d$ is a straight line. Below radius 1 the
lines dive (vanishing), and above 1 the linear ones shoot up (exploding). With $\tanh$
(right) saturation drags even radius 1.5 back down. The BPTT picture in section 3 is the
same effect inside our real trained model.

The **radius** (spectral radius) is the size of the largest eigenvalue of $W_{hh}$. It is the average stretch per
step in the long run, and it can be much smaller than the largest singular value. The matrix with radius 0.9
(left picture) can stretch a vector by 1.77 in one step, but after 59 steps only 0.005 is left. The singular
value limits one step; the radius decides the long run.

**Fixes:**

| Problem | Fix |
|---------|-----|
| Exploding | Gradient clipping |
| Vanishing | **LSTM / GRU** (gated, additive memory paths), careful init (orthogonal / identity $W_{hh}$), skip connections, and eventually attention / Transformers |

(An **orthogonal** matrix keeps the length of every vector, like a rotation. So the signal neither shrinks
nor explodes.)

## 6. Architectures and variants

**Input/output patterns**
- **Many-to-one**: sentiment classification (use only the final $h_T$; here $T$ is the last step, not the temperature).
- **One-to-many**: image captioning (an image feature initializes $h$).
- **Many-to-many, aligned**: char language model, POS tagging (an output at every step).
- **Many-to-many, seq2seq**: translation (an encoder RNN produces a context, a decoder RNN generates the output).

**Variants**
- **Stacked / deep RNN**: the $h_t$ of layer 1 is the input $x_t$ of layer 2.
- **Bidirectional RNN**: one RNN reads left→right, another right→left, and their states are concatenated. Useful when the full sequence is available (not for generation).
- **LSTM** (preview, the next folder: [`../lstm/`](../lstm/)):
  $$f, i, o = \sigma(\dots), \sigma(\dots), \sigma(\dots) \qquad \text{forget, input, output gates}$$
  $$g = \tanh(\dots) \qquad \text{candidate memory}$$
  $$c_t = f \odot c_{t-1} + i \odot g \qquad \text{ADDITIVE cell update} \to \text{gradients flow}$$
  $$h_t = o \odot \tanh(c_t)$$
  The additive $c_t$ path lets gradients flow across many steps when $f \approx 1$.
- **GRU**: a simpler gated variant with 2 gates (update, reset) and no separate cell state.

## 7. Practical tips

- Initialize $W_{hh}$ small (or orthogonal). With large random weights the activations saturate.
- A healthy starting loss for a char model $\approx \text{seq-len} \cdot \ln V$ (uniform guessing).
  `rnn.cpp` prints the **summed** loss over `seq_len` chars, while `rnn_autograd.cpp`
  prints the **mean per character**. Divide the first number by `seq_len` to compare.
- `input.txt` is tiny (~4 KB), so the model of `rnn_autograd.cpp` memorizes it (loss → ~0.02).
  That's **overfitting**. For real learning, use a bigger text (1 MB+) and hold out a
  validation split to watch for overfitting.
- If the loss is NaN: lower the learning rate and check clipping.
- In PyTorch, mind `batch_first=True`, and that the hidden state shape is `(num_layers, B, H)`.
- RNNs are inherently **sequential** (step $t$ needs step $t-1$), which makes them slow
  on GPUs. This is a big reason Transformers replaced them.

## 8. From char-RNN to ChatGPT (why this matters for an AI engineer)

Your char-RNN does **the same job as GPT**: *autoregressive next-token prediction*.
Read some text, predict a probability for every possible next token, sample one,
append it, repeat. `generate.cpp` is a tiny version of what happens when ChatGPT replies.

| | This folder | GPT-style LLM |
|---|---|---|
| Token | 1 character (vocab 44) | sub-word piece from **BPE tokenization** (vocab ~100k–200k) |
| How the past is remembered | one hidden vector $h_t$, updated step by step | **attention**: every token can look directly at every earlier token |
| Training | parallel only across batch | parallel across the whole sequence (fast on GPUs) |
| Long-range memory | fades after ~10–20 steps | thousands to millions of tokens of context |
| Size / data | ~19k params, 4 KB text | billions of params, trillions of tokens |
| Becomes an assistant by | — | **instruction fine-tuning + RLHF** on top of pre-training |

The concepts you learn here carry over directly:
- **Cross-entropy on the next token** is exactly the LLM pre-training loss.
- **Perplexity** = $\exp(\text{mean loss per token})$ is the standard way to report language-model quality.
  Uniform guessing over $V$ tokens gives perplexity $V$. Lower is better. A loss of $\ln 4 = 1.39$ gives
  perplexity 4: the model is as unsure as in a fair choice among 4 characters.
- **Sampling:** temperature (here), plus top-k and top-p (nucleus) sampling in real LLMs.
- **Teacher forcing**, **truncated context**, and **gradient clipping** are all still used.
- The **vanishing-gradient problem** is the reason LSTMs, and then attention, were invented.

**RNNs are making a comeback:** modern "linear RNN" / state-space models (e.g. Mamba,
RWKV) keep the RNN's cheap, constant-memory-per-token generation but are designed
to train in parallel like Transformers. Understanding the vanilla RNN makes those papers readable.

## 9. Interview check

Answer each one out loud in under a minute:

1. Write the RNN forward equations with shapes. Which weights are shared across time, and why?
2. What is backpropagation through time? Why is the gradient for $W_{hh}$ a **sum** over timesteps?
3. Why do vanilla RNNs suffer from vanishing/exploding gradients? (Use $\partial h_t / \partial h_k$.)
4. How does gradient clipping work, and which of the two problems does it fix?
5. How does an LSTM fix vanishing gradients? What does each gate do?
6. LSTM vs GRU: what are the differences?
7. What is truncated BPTT, and why do we `detach()` the hidden state in PyTorch?
8. What is teacher forcing? What is "exposure bias"?
9. What does temperature do when sampling? What about top-k and top-p?
10. What is perplexity? A model has a loss of 1.0 nat per token: what's its perplexity?
    (A nat is the unit of a loss computed with the natural logarithm. 1 nat = 1.44 bits.)
11. Why did Transformers replace RNNs? Name one advantage RNNs still have.
12. How is a character-level RNN language model related to GPT?

## 10. Exercises

1. Derive the BPTT equations in section 3 on paper. Then break one line in
   `backward()` and confirm that `gradient_check.cpp` catches it.
2. Train with `--hidden 32` vs `--hidden 256`, and `--seq-len 5` vs `--seq-len 50`. Compare the final loss and samples.
3. Sample at temperatures 0.5, 1.0 and 1.5.
4. Replace `tanh` with ReLU in `rnn.hpp`. What happens without clipping?
5. Initialize $W_{hh}$ as an orthogonal matrix. Does training change?
6. Turn it into a **many-to-one** classifier (e.g. predict whether a binary string has an even number of 1s).
7. Add a second layer (stacked RNN) to the hand-written model.
8. Write an LSTM cell by hand and reuse the gradient checker.
9. Hold out the last 10% of the text as validation data and report the validation **perplexity** during training.
10. Add **top-k sampling** to `generate.cpp` (only sample from the $k$ most likely characters).
11. Train on a 1 MB+ text (e.g. a book from Project Gutenberg) and compare the samples with `input.txt`.

## 11. Resources

- Andrej Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks* (blog), and his `min-char-rnn` (gist), on which `rnn.hpp` is modeled.
- Christopher Olah, *Understanding LSTM Networks* (blog).
- Stanford CS231n, Lecture 10: Recurrent Neural Networks.
- Goodfellow, Bengio & Courville, *Deep Learning*, Chapter 10.
- Pascanu, Mikolov & Bengio (2013), *On the difficulty of training recurrent neural networks*.
