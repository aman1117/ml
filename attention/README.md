# Seq2seq + Attention: from the bottleneck to `softmax(Q Kᵀ / √d_k) V`

This folder is the bridge between RNNs and Transformers. First we build an
**encoder-decoder** (seq2seq) out of GRUs and watch it hit a wall: it must squeeze a whole
input sequence into **one fixed-size vector**, and that fails as inputs get longer. Then we
add **attention**, a differentiable, soft dictionary lookup that lets the decoder re-read
the whole input at every step, and the wall disappears. We write attention from scratch
(forward and backward, gradient-checked), prove that our autograd engine computes the same thing, and
end with the general form $\mathrm{Attention}(Q, K, V) = \mathrm{softmax}(Q K^\top / \sqrt{d_k}) V$ that every
Transformer layer is built on.

> **Prerequisite:** [`../rnn/`](../rnn/) (hidden states, BPTT, teacher forcing) and
> [`../lstm/`](../lstm/) (gated cells; our encoder and decoder are GRUs). Attention was
> invented on top of these models, to fix their biggest weakness.
>
> **Next:** [`../transformer/`](../transformer/). "Attention is all you need" = drop the RNN,
> keep the attention from this folder, and let a sequence attend to *itself* (self-attention).

<!-- maths -->
> **Maths for this module:** [The dot product](https://github.com/aman1117/math/blob/main/vectors/README.md#the-dot-product) (the scores) · [Softmax, temperature and log-sum-exp](https://github.com/aman1117/math/blob/main/exponents_logs/README.md#softmax-temperature-and-log-sum-exp) (the weights) · [Weighted averages and interpolation](https://github.com/aman1117/math/blob/main/functions/README.md#weighted-averages-and-interpolation) (the context vector) · [Adding random quantities](https://github.com/aman1117/math/blob/main/expectation/README.md#adding-random-quantities) (why we divide by the root of d) · [Matrix multiplication](https://github.com/aman1117/math/blob/main/matrices/README.md#matrix-multiplication) (all queries at once) · [Transpose, reshape and broadcasting](https://github.com/aman1117/math/blob/main/matrices/README.md#transpose-reshape-and-broadcasting) (batches and heads) · [Gradient of softmax with cross-entropy](https://github.com/aman1117/math/blob/main/backprop/README.md#gradient-of-softmax-with-cross-entropy) (the softmax gradient). [Every section, with the lessons that explain it](https://github.com/aman1117/math/blob/main/where_used/ml.md#attention).
<!-- /maths -->

## Files

| File | What it teaches |
|------|-----------------|
| `attention_visual.cpp` | **Start here.** Step by step in your terminal: one attention lookup with 4-number vectors you can check by hand (scores, $\div \sqrt{d_k}$, softmax bars, weighted sum), then the matrix form for several queries, then a padding mask. Part B watches the real trained date model write `2021-03-03` one character at a time, showing where it looks. The hand-made numbers are in `attention_visual.hpp`. |
| `attention.hpp`, `attention.cpp` | From scratch: scaled dot-product attention and additive (Bahdanau) attention, forward **and** backward, with batches and masks. Plus a tiny model trained with hand-written backprop where attention is the whole solution: key-value retrieval (100% test accuracy in under a second). Saves `kv_model.bin`. |
| `gradient_check.cpp` | Numerical vs analytic gradients for $dQ, dK, dV$ (no mask, padding mask, causal mask), all 6 gradients of additive attention, and every parameter of the retrieval model. |
| `tasks.hpp`, `tasks.cpp` | The two toy datasets, generated in code: dates in 7 human formats → `YYYY-MM-DD`, and reversing digit strings of length 5..40. |
| `seq2seq_autograd.hpp`, `seq2seq_autograd.cpp` | (a) Proves that attention and multi-head attention on our [autograd engine](../autograd/) match the hand-written forward and backward. (b) A GRU encoder-decoder with `--attention dot / additive / none`, trained on dates (100% exact match on unseen days in ~6 s). Saves `date_model.bin`. |
| `gru.hpp`, `gru_check.cpp` | The GRU layer of the encoder-decoder: a whole sequence as one operation, with backpropagation through time written by hand. The check compares it with the engine's step-by-step GRU. (Optional reading; [`../lstm/`](../lstm/) explains the GRU.) |
| `bottleneck.hpp`, `bottleneck.cpp` | **The key experiment.** Same model with and without attention, same data, same steps: accuracy vs input length on the reverse task (~30 s). |
| `translate.cpp` | Type a date in any supported format, get `YYYY-MM-DD` plus an ASCII attention heatmap (output chars × input chars). |
| `make_figures.cpp` → `images/` | Draws every picture in this README from real computations (~1 s if the models exist). |

### Suggested order

1. Read sections 1–2 (look closely at the pictures).
2. Run `./run attention/bottleneck` and watch the no-attention model collapse on long inputs.
3. Read sections 3–4, then run `./run attention/attention_visual` and press Enter
   through every step.
4. Read sections 5–7. Read `scaled_dot_product_attention_backward` in `attention.hpp`,
   then run `./run attention/gradient_check`.
5. Read section 8 and train the retrieval model: `./run attention/attention`.
   Then `./run attention/attention --no-attention` for the ablation.
6. Read section 9 and run `./run attention/seq2seq_autograd`. Then play:
   `./run attention/translate` and type `tuesday 24 november 1987`.
7. Read sections 10–13 (cost, self-attention, tips, and how this becomes an LLM).
8. Answer the interview questions out loud, then do the exercises.

To redraw the pictures: `./run attention/make_figures` (uses the saved models, or trains
them first; `--retrain` forces it).

Run everything from the repo root. `./run` builds the program first if needed. Saved models (`*.bin`) are
gitignored.

---

## 1. Seq2seq: the encoder-decoder

Many problems map a sequence to a **different** sequence, often of a different length:
translation, summarization, speech → text, and our toy tasks:

```
"wednesday 3 march 2021"  →  "2021-03-03"        (date normalization, character level)
"48213"                   →  "31284"             (reverse the digits)
```

An RNN language model (`../rnn/`) produces one output per input. Here the input and output
don't line up, so we use **two** RNNs (Sutskever et al. 2014, Cho et al. 2014):

1. The **encoder** reads the whole input and summarizes it.
2. The **decoder** is a language model that writes the output one token at a time,
   *conditioned* on that summary.

The equations of the model in `seq2seq_autograd.hpp`, for one example. (Here the vectors are columns, as in the
papers. The code keeps one example per **row**, like `../mlp/`, so there the matrix stands on the right: $c W_b$.)

```math
\begin{aligned}
\text{encoder:} &\quad h_j = [\overrightarrow{h}_j ; \overleftarrow{h}_j] = \mathrm{BiGRU}(\mathrm{embed}(x_j)) && \text{one vector per input char} \\
\text{summary:} &\quad c = [\overrightarrow{h}_S ; \overleftarrow{h}_1] && \text{the whole input in ONE vector} \\
\text{decoder:} &\quad s_0 = \tanh(W_b c + b_b) \\
&\quad s_t = \mathrm{GRU}(\mathrm{embed}(y_{t-1}), s_{t-1}) && \text{reads its previous output char} \\
\text{context:} &\quad c_t = c && \text{(no attention: the same vector every step)} \\
&\quad c_t = \textstyle\sum_j \alpha_{tj} h_j && \text{(attention: section 3)} \\
\text{output:} &\quad \tilde{h}_t = \tanh(W_c [s_t ; c_t] + b_c) \\
&\quad p(y_t \mid y_{\lt t}, x) = \mathrm{softmax}(W_o \tilde{h}_t + b_o) \\
\text{loss:} &\quad L = -\textstyle\sum_t \log p(y^*_t \mid y^*_{\lt t}, x) && \text{cross-entropy on every output char (the code averages them)}
\end{aligned}
```

Read the bar in $p(y_t \mid y_{< t}, x)$ as "given": the probability of $y_t$ when the input $x$ and all outputs before
step $t$ (that is $y_{< t}$) are known. The star in $y^\ast_t$ marks the **true** output. $[a ; b]$ puts two vectors one after
the other.

Shapes (defaults; $B$ = batch, $S$ = input length, $T$ = output length, $V$ = vocab size):

| Symbol | Shape | Meaning |
|--------|-------|---------|
| $x$, $y$ | $(B, S)$, $(B, T)$ | input and output character ids |
| $\mathrm{embed}(\cdot)$ | $(B, \cdot, 32)$ | learned character embeddings (shared by both sides) |
| $h$ | $(B, S, 128)$ | encoder states: 64 forward + 64 backward per input char |
| $c$ | $(B, 128)$ | the summary vector: the **bottleneck** |
| $s_t$ | $(B, 128)$ | decoder state at step $t$ |
| $c_t$ | $(B, 128)$ | context the decoder uses at step $t$ |
| $W_c$, $W_o$ | $(256 \to 128)$, $(128 \to V)$ | output layers |

**Special tokens** (`tasks.hpp`): `<pad>` fills short sequences in a batch, `<sos>` is the
decoder's first input ("start writing"), and `<eos>` is the decoder's way of saying "done".
Because the decoder decides when to stop, the output length can differ from the input length.

**Teacher forcing.** During training, the decoder reads the **true** previous character
$y^\ast_{t-1}$, not its own guess. All decoder inputs are then known in advance, so in our
model all $T$ steps run in one call of the GRU layer. At test time there is no true answer, so the
decoder must feed back its own predictions. The mismatch is called **exposure bias**: the
model never practised recovering from its own mistakes.

**Decoding.** *Greedy* decoding picks the most likely character at each step (what we use).
*Beam search* keeps the $k$ best partial outputs at each step and returns the best complete
one; it fixes cases where a locally best choice leads to a bad sentence. It matters for
translation; for our tasks greedy is already 100% right. LLMs mostly *sample* instead (see
temperature in `../rnn/`).

## 2. The bottleneck problem

Look at what the decoder gets without attention: $c$, **128 numbers**. Every digit of the
input must survive inside that one vector, through 40 encoder steps, and then be pulled
back out in the right order.

![Seq2seq without attention: the bottleneck](images/bottleneck_diagram.svg)

**What to look at:** everything the encoder read funnels into one red vector (its real 128
values are drawn). The decoder never sees the input again: $c$ sets its start state and is
the same vector at every output step. Even on this length-10 input the trained model gets 2
of 10 digits wrong. The table at the bottom is the whole story: 94% at length 5, 40% at
length 10, 0% from length 15 on.

`bottleneck.cpp` trains the **same** model twice on the reverse task (lengths 5..40): same
167,789 parameters, same data, same seed, same 800 steps. The only difference is the
context $c_t$. It prints:

```
          |   exact match (all digits right)  |   per-digit accuracy
 length   |  no attention     with attention  |  no attention   with attention
----------+-----------------------------------+--------------------------------
     5    |     94.5%           100.0%       |     98.9%          100.0%
    10    |     40.0%           100.0%       |     77.5%          100.0%
    15    |      0.5%           100.0%       |     50.6%          100.0%
    20    |      0.0%            99.0%       |     37.7%           99.7%
    25    |      0.0%            99.5%       |     31.6%           99.6%
    30    |      0.0%            95.5%       |     26.5%           98.7%
    35    |      0.0%            99.0%       |     22.6%           99.8%
    40    |      0.0%            95.5%       |     21.0%           97.2%
```

The two accuracies do not fit together as you might expect. If each digit were right with probability 0.775,
independently of the others, 10 digits would all be right only $0.775^{10} = 8$% of the time, not 40%. So the mistakes come
in clusters: some strings are perfect, others fall apart.

![Accuracy vs input length, with and without attention](images/accuracy_vs_length.svg)

**What to look at:** the red curves fall off a cliff as inputs get longer; the blue ones
stay flat near 100%. Per-digit accuracy without attention sinks towards random guessing
(10%): at length 40 it is 21%. The heatmap on the right shows *why* attention wins: to write
output digit $t$, the model simply looks at input position $S-1-t$ (both counted from 0), the anti-diagonal.

Is this just undertraining? Partly, and that is the point: a bottleneck makes learning
**harder**. With 5× the training (`./run attention/bottleneck --steps 4000`, ~2 min),
the no-attention model improves on short inputs (94.5% at length 10, 75.5% at length 15),
but still gets 18.0% at length 20, 2.5% at length 25 and 0% from length 30 on, while the
attention model is at 99–100% everywhere. Its mistakes have a telling pattern: on a length-30
input it gets the first 9 output digits right (the *last* input digits, which the forward GRU read most
recently) and then falls apart. A fixed-size vector remembers the recent past best.

**Short inputs are fine.** On dates (inputs of at most ~27 characters) the no-attention model
also reaches 99.9% exact match (`./run attention/seq2seq_autograd --attention none`).
Attention still learns much faster there: 86.7% vs 3.2% after 100 steps, 100% vs 43.1% after
200. The bottleneck bites with **length**, which is exactly what real translation has
(sentences of 50+ words). Sutskever et al. (2014) even found that reversing the *input*
sentence helped, because it put the first source words close to the first target words:
a hack around the same bottleneck.

## 3. The idea of attention

Bahdanau, Cho & Bengio (2014) asked: why throw away the encoder states $h_1, \dots, h_S$? Keep
them all, and let the decoder **look back** at them at every step, choosing *where* to look
based on what it is about to write.

**An example first.** At one output step, three input characters get the scores $(2, 1, 0)$. The softmax turns them into
weights that sum to 1: $e^2 = 7.39$, $e^1 = 2.72$ and $e^0 = 1$, each divided by their sum $11.11$, give
$(0.67, 0.24, 0.09)$. The context is the blend $0.67 h_1 + 0.24 h_2 + 0.09 h_3$. In general, with $e_{tj}$ as the name of
the scores:

```math
\begin{aligned}
\text{score:} &\quad e_{tj} = \mathrm{score}(s_t, h_j) && \text{how relevant is input } j \text{ for output step } t\text{?} \\
\text{weights:} &\quad \alpha_{tj} = \mathrm{softmax}_j(e_{tj}) && \text{positive, } \textstyle\sum_j \alpha_{tj} = 1 \\
\text{context:} &\quad c_t = \textstyle\sum_j \alpha_{tj} h_j && \text{a weighted average of the encoder states}
\end{aligned}
```

The small $j$ under the softmax says what it runs over: all input positions $j$, for one fixed output step $t$.

Now $c_t$ is recomputed for every output character. The decoder doesn't need to remember
the input; it can re-read the relevant part on demand. The model learns *where to look*
end to end, from (input, output) pairs only, because every step is differentiable.

The scoring function is the only design choice:

| Name | $\mathrm{score}(s, h)$ | Paper |
|------|---------------|-------|
| additive (concat) | $v^\top \tanh(W_q s + W_k h)$ | Bahdanau et al. 2014 |
| dot | $s^\top h$ | Luong et al. 2015 |
| general | $s^\top W_a h$ | Luong et al. 2015 |
| scaled dot-product | $(W_q s) \cdot (W_k h) / \sqrt{d_k}$ | Vaswani et al. 2017 (Transformer) |

Our `--attention dot` is the last row with $d_k = 64$: it is Luong's "general" score with
$W_a = W_q^\top W_k$ (low rank) plus the $\sqrt{d_k}$ scaling, because
$(W_q s) \cdot (W_k h) = (W_q s)^\top (W_k h) = s^\top W_q^\top W_k h$. *Low rank* means: this $128 \times 128$ matrix is built
from two $64 \times 128$ ones, so it can only react to 64 directions. `--attention additive` is Bahdanau's.
Both reach 100% on dates; dot-product is cheaper (one matrix multiply instead of a $\tanh$ for
every (query, key) pair: ~6 s vs ~9 s here) and gave sharper alignments, so it is the
default. Two smaller differences from the original papers: Bahdanau used the *previous*
decoder state $s_{t-1}$ as the query and fed $c_t$ into the GRU; we follow Luong and use the
*current* $s_t$ and combine $[s_t ; c_t]$ after the GRU. With teacher forcing the GRU can then run first, and the
attention of all decoder steps is computed in parallel after it.

**Attention weights are an alignment.** Each $\alpha_t$ is a probability distribution over the
input positions, so we can draw them:

![Real alignments from the trained date model](images/date_alignments.svg)

**What to look at:** each row is one output character, each column one input character, and
dark = high weight. The year digits look at the year, the day digits look at the day, and
the month digits look at `11` or at the letters of `nov`/`november`. The three formats put
these pieces in different places, and the model finds them anyway. Nobody labelled any
alignment. (The encoder is bidirectional, so $h_j$ also knows its neighbours: looking at one
letter of "nov" is enough to read the month.)

Try it yourself: `./run attention/translate --date "tuesday 24 november 1987"`. Inputs
outside the training formats show the limits: `2021/03/03` comes out as `2003-01-21`. The
model never saw year-first dates, and the heatmap shows it looking in the wrong places.

## 4. The general form: `Attention(Q, K, V)`

Strip away the RNNs and attention is a **soft dictionary lookup**:

- a **query** $q$: what am I looking for? (here: the decoder state)
- **keys** $k_j$: what does item $j$ contain? (here: projected encoder states)
- **values** $v_j$: what does item $j$ hand over if chosen? (here: the encoder states)

A `std::map` does a *hard* lookup: exact key match, or "not found". Attention compares the
query with **every** key, turns the similarities into weights, and returns a weighted blend
of **all** values. Because nothing is a hard choice, gradients flow to every query, key and
value. This is also called **content-based addressing**: you find memory by *what* is in
it, not by *where* it is.

![Attention with real numbers](images/attention_mechanism.svg)

**What to look at:** the query asks for a month. Its dot product with `march`'s key is 8,
far above the others (0, 2, 0.5). Check it: $q = (0, 1, 4, 0)$ and $k = (0, 0, 2, 0)$ give $4 \cdot 2 = 8$. After
$\div \sqrt{4}$ the score is 4, and the softmax gives $e^4 / 59.6 = 54.6 / 59.6$: `march` gets 91.6% of the
weight, and the context `[0.14 2.75 0.45 0.05]` is mostly `march`'s value `[0 3 0 0]`.
The other tokens still leak in a little (the year's 21 adds 0.45). These are the same
hand-made numbers that `attention_visual.cpp` steps through.

With many queries at once (one per output step, or one per token in a Transformer):

```math
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V \qquad \text{(softmax over each ROW, i.e. over the keys)}
```

From here on the vectors are **rows**, as in the code, so $K^\top$ stands on the right. $V$ now means the values (in
section 1 it was the vocabulary size) and $S$ the scores.

| Symbol | Shape | Meaning |
|--------|-------|---------|
| $Q$ | $(n, d_k)$ | $n$ queries |
| $K$ | $(m, d_k)$ | $m$ keys (same size as the queries, so we can dot them) |
| $V$ | $(m, d_v)$ | $m$ values, one per key |
| $S = Q K^\top / \sqrt{d_k}$ | $(n, m)$ | every query's score for every key |
| $A = \mathrm{softmax}(S)$ | $(n, m)$ | attention weights, each row sums to 1 |
| $\text{Out} = A V$ | $(n, d_v)$ | one context vector per query |

With a batch, add a leading $B$: $(B, n, d_k)$ and so on. In our seq2seq model,
$Q = s W_q$ is $(B, T, 64)$, $K = h W_k$ is $(B, S, 64)$, $V = h$ is $(B, S, 128)$, so the
context is $(B, T, 128)$. (In these shapes $S$ is still the input length.) $n$ and $m$ don't have to match: the output can be shorter or
longer than the input.

![softmax(QKᵀ/√d)V as matrices](images/qkv_matrices.svg)

**What to look at:** row $i$ of $S$ is query $i$ compared with every key. The softmax turns
each row into weights (green, rows sum to 1), and row $i$ of $\text{Out}$ is query $i$'s blend of
the value rows. The DAY query puts 0.88 on `3`, MONTH 0.92 on `march`, YEAR 0.88 on `2021`.
The inner sizes must match: $Q$ and $K$ share $d_k$, and $A$ has one column per row of $V$.

## 5. Why divide by `√d_k`?

If the entries of $q$ and $k$ are independent random numbers with mean 0 and variance 1, then $q \cdot k$ is a sum
of $d_k$ products $q_i k_i$, so its variance is $d_k$ and its standard deviation is $\sqrt{d_k}$.
Bigger vectors give bigger scores, for no good reason.

Why? ($\mathbb{E}$ is the average over many random draws.) One product has mean
$\mathbb{E}[q_i] \cdot \mathbb{E}[k_i] = 0$ and variance $\mathbb{E}[q_i^2 k_i^2] = \mathbb{E}[q_i^2] \cdot \mathbb{E}[k_i^2] = 1 \cdot 1 = 1$:
averages of independent numbers can be multiplied. And the variances of independent terms add up, so $d_k$ terms give
$d_k$. *Independent* matters: for $k = q$ the score is $\sum_i q_i^2$, which has mean $d_k$, not 0.

![Why divide by sqrt(d_k)](images/why_sqrt_dk.svg)

**What to look at:** left, raw dot products spread out like $\sqrt{d}$: std 2.0, 8.1 and 22.4 for
$d = 4, 64, 512$ (after $\div \sqrt{d}$ all three have std $\approx 1.00$). Middle, over 10 keys the softmax's
largest weight grows from 0.50 ($d = 4$) to 0.86 ($d = 64$) to 0.95 ($d = 512$) without scaling: it
becomes nearly one-hot. With scaling it stays at 0.30–0.32. Right, the size of the softmax's
Jacobian (how much gradient gets through; size = the root of the sum of all its squared entries, averaged over 2000
random queries) falls from 0.34 to 0.065 without scaling, and stays
at 0.35 with it. (The Jacobian is the table of all slopes $\partial a_i / \partial s_j$, see section 7.)

A saturated softmax is like a saturated $\tanh$ (`../mlp/`, `../rnn/`): its slope is $\approx 0$, so
almost no learning signal reaches $Q$ and $K$. Dividing by $\sqrt{d_k}$ keeps the scores at unit
scale for any head size, so attention starts out soft and trainable. (The model can still
learn to make scores large when it wants sharp attention, as our trained models do.)

## 6. Masking

Batches pad short inputs with `<pad>`. The pad positions have encoder states too (garbage),
and a query must never attend to them. The fix: before the softmax, set forbidden scores
to $-\infty$. Then $\exp(-\infty) = 0$: exactly zero weight, and zero gradient.

```math
\begin{aligned}
S &= Q K^\top / \sqrt{d_k} \\
S_{ij} &= -\infty \quad \text{wherever } \text{mask}_{ij} = \text{False} && \text{(our code uses } -10^9\text{: exp underflows to exactly 0)} \\
A &= \mathrm{softmax}(S)
\end{aligned}
```

![Padding mask and causal mask](images/masking.svg)

**What to look at:** left, a real padded batch: each row gets its own mask from its length.
Right, the junk `<pad>` (key `[0 1 1 1]`, value `[9 9 9 9]`) steals 17% of the MONTH
query's weight and pollutes the context to `[1.64 3.81 1.90 1.57]`. With the mask it gets
0.00 and the context is back to `[0.14 2.75 0.45 0.05]`. Middle: a **causal mask** (query $i$
may only see keys $\le i$) is how GPT-style models stop a token from looking at the future.
That is the Transformer's job, in `../transformer/`.

Mask conventions differ between libraries, a classic bug source: in our code and in
`F.scaled_dot_product_attention(attn_mask=...)`, `True` means *may attend*; in
`nn.MultiheadAttention(key_padding_mask=...)`, `True` means *ignore*. (Both functions are PyTorch's. Our
`MultiheadAttention` copies the second convention, so that you meet the trap here first.) `seq2seq_autograd.cpp`
checks both conventions against the hand-written code.

## 7. The backward pass of attention

Forward, for one batch element (rows = queries):

```math
\begin{aligned}
S &= Q K^\top / \sqrt{d} && (n, m) \\
A &= \mathrm{softmax}(S) && (n, m) \quad \text{row-wise} \\
\text{Out} &= A V && (n, d_v)
\end{aligned}
```

Backward, given $d\text{Out} = \partial L / \partial \text{Out}$ (as in `../mlp/`, $dX$ is short for $\partial L / \partial X$):

```math
\begin{aligned}
dV &= A^\top d\text{Out} && (m, d_v) && \text{like } dW = X^\top dZ \text{ in ../mlp/} \\
dA &= d\text{Out}\, V^\top && (n, m) \\
dS &= A \odot \Big(dA - \textstyle\sum_{\text{each row}} (dA \odot A)\Big) && (n, m) && \text{softmax backward, row by row} \\
dQ &= dS\, K / \sqrt{d} && (n, d) \\
dK &= dS^\top Q / \sqrt{d} && (m, d)
\end{aligned}
```

The only new piece is the softmax. For one row, $a = \mathrm{softmax}(s)$ has Jacobian
$\partial a_i / \partial s_j = a_i (\delta_{ij} - a_j)$, where $\delta_{ij}$ is 1 if $i = j$ and 0 otherwise.

**Why?** Write $a_i = e^{s_i} / Z$ with the sum $Z = \sum_k e^{s_k}$, so $\partial Z / \partial s_j = e^{s_j}$. The quotient rule gives

```math
\frac{\partial a_i}{\partial s_i} = \frac{e^{s_i} Z - e^{s_i} e^{s_i}}{Z^2} = a_i (1 - a_i),
\qquad
\frac{\partial a_i}{\partial s_j} = \frac{0 - e^{s_i} e^{s_j}}{Z^2} = -a_i a_j \quad (i \ne j)
```

Raising one score raises its own weight and lowers all the others. With $a = (0.7, 0.2, 0.1)$, raising $s_1$ changes the
weights at the rates $0.21, -0.14, -0.07$; they sum to 0, because the weights always sum to 1. Now the chain rule:

```math
dS_j = \sum_i dA_i \cdot a_i (\delta_{ij} - a_j) = a_j\, dA_j - a_j \sum_i dA_i\, a_i = a_j \Big(dA_j - \sum_i dA_i\, a_i\Big)
```

which is the $dS$ line, vectorized. Two things to notice:

- **Masked positions get no gradient** automatically: their $a_j = 0$, so $dS_j = 0$.
- **The backward pass needs $A$**, an $(n, m)$ matrix per head. For long sequences this is
  the memory problem of section 10.

Additive attention adds a $\tanh$ layer inside the score; its backward (in
`additive_attention_backward`) is the same softmax step followed by ordinary MLP backprop
through $v^\top \tanh(q W_q + k W_k)$, summing over all (query, key) pairs.

`./run attention/gradient_check` compares all of this with central differences in
`double`. Every gradient matches to within $10^{-6}$ (the largest relative error is about $3 \times 10^{-7}$,
for $dW_q$ of additive attention), with and without padding and causal masks. And
`seq2seq_autograd.cpp` checks that autograd gives the same $dQ, dK, dV$ and the same
6 additive-attention gradients as our hand-written code.

## 8. A model where attention is everything: key-value retrieval

`attention.cpp` trains a tiny model on a task that is *literally* a dictionary lookup:

```
pairs: c→7  k→2  a→5  f→9      query: a      answer: 5       (2..8 pairs, padded to 8)
```

```math
\begin{aligned}
q &= E_{\text{key}}[\text{query}]\, W_q && (B, 1, 16) \\
k_i &= E_{\text{key}}[\text{key}_i]\, W_k && (B, 8, 16) \\
v_i &= E_{\text{val}}[\text{value}_i] && (B, 8, 16) \\
\text{ctx} &= \mathrm{softmax}\!\left(\frac{q k^\top}{\sqrt{16}} + \text{mask}\right) v \\
p &= \mathrm{softmax}(\text{ctx}\, W_o + b_o) && (B, 10)
\end{aligned}
```

1,098 parameters, Adam, hand-written backprop (the embedding backward *adds* each gradient to its table row,
because the same row can be looked up several times).

![Key-value retrieval: learned attention](images/kv_retrieval.svg)

**What to look at:** test accuracy goes from 14.8% to 99.0% in 100 steps and 100% after 150;
the green dashed line (average weight on the matching key) follows it to 0.996. On new
examples (right) each row puts ~all its weight on the pair whose key matches the query, and
pad slots get exactly 0. The red line is the ablation (`--no-attention`, $q = 0$, so all
pairs get equal weight): it plateaus at 37.0%, because averaging the pairs can't tell
*which* value you asked for. (Not 10%: the best blind answer is the most common value in the set. That is right
55% of the time with 2 pairs and 30% with 8, on average 38%.)

Notice what the model has to learn: $W_q W_k^\top$ must make $q \cdot k$ large only when the two
symbols are the same. The same embedding table feeds both sides, just like the shared token
embeddings feeding $W_Q$ and $W_K$ in a Transformer. Also notice there is no notion of
**position**: shuffle the pairs and the answer is identical. Attention is a *set*
operation; Transformers must add position information explicitly.

## 9. Training the seq2seq models

`seq2seq_autograd.cpp` and `bottleneck.cpp` use the same loop: fresh random examples every
step (batch 64), cross-entropy ignoring `<pad>` targets, Adam (lr 3e-3) with cosine decay,
and gradient-norm clipping at 1.0. *Cosine decay* means that step $t$ of $N$ uses the learning rate
$\eta_t = \eta \cdot \frac{1}{2} (1 + \cos(\pi t / N))$: it starts at $\eta$, is $\eta / 2$ halfway and ends at 0. *Clipping* means:
if all gradients together, seen as one long vector, are longer than 1, shrink them to length 1. (Adam's formula is in
[`../mlp/`](../mlp/#7-gradient-descent-actually-learning).) Dates: every 10th calendar day is held out, so the
1000 test examples are on days the model never saw.

```
./run attention/seq2seq_autograd
step   100 | loss 0.070 | test exact match  86.7% |   0.7 s
step   200 | loss 0.003 | test exact match 100.0% |   1.4 s
...
final test exact match: 100.0%  (trained in 6 s)
```

![Training curves with and without attention](images/training_curves.svg)

**What to look at:** on the reverse task (lengths 5..40) the attention model's loss drops
by more than 100× within ~200 steps (and keeps falling towards 0.002), while the
no-attention model is stuck near 1 nat per digit (a nat is the unit of $-\ln p$). Test exact match ends at 99.0% vs 15.0%. Same data, same seed, same
parameter count: the only difference is whether $c_t$ may change from step to step.

The program starts with the equivalence checks:

```
the engine's attention() == our hand-written softmax(Q Kᵀ/√d + mask) V ✔
MultiheadAttention (1 and 2 heads, identity projections) == the same equations ✔
autograd dQ, dK, dV == our hand-written backward (with the padding mask) ✔
additive attention: forward and all 6 autograd gradients == our hand-written code ✔
```

Multi-head attention (our `MultiheadAttention`, PyTorch's `nn.MultiheadAttention`) is just
$\mathrm{softmax}(Q K^\top / \sqrt{d}) V$ with learned projections around it
($W_Q, W_K, W_V$ in, $W_O$ out), once per head on its own part of the vectors. Set them to identity, with one head, and
you get our function back.

## 10. Cost: `O(n·m)` time and memory

$Q K^\top$ computes every query against every key: $n \cdot m \cdot d_k$ multiply-adds, and $A V$ another
$n \cdot m \cdot d_v$. The weights $A$ take $n \cdot m$ numbers, per head, per layer, and the backward pass
needs them. $O(\cdot)$ means "grows in proportion to". So the memory for the weights is $O(n m)$, and the time is $O(n m d)$;
the title leaves out $d$, because the vector size does not grow with the text.

- Our reverse task: at most $41 \times 40 = 1{,}640$ weights per example. Nothing.
- **Self-attention** (section 11) has $n = m = L$, so cost is $O(L^2)$. A 128k-token context
  has $131{,}072^2 \approx 1.7 \cdot 10^{10}$ weights per head per layer: 34 GB in 16-bit floats.
- This is why long-context LLMs use **FlashAttention** (computes attention in tiles with a
  running softmax and never stores $A$; the backward recomputes it) and, at inference, a
  **KV cache** (keys and values of past tokens are stored and reused, so each new token is
  one query against $L$ keys: $O(L)$ per token).
- An RNN costs $O(1)$ memory per step but must run step after step. Attention compares
  everything with everything, but all of it in parallel: one big matrix multiply, which is
  what GPUs are built for.

## 11. Cross-attention vs self-attention

In this folder the queries come from one sequence (the decoder) and the keys/values from
**another** (the encoder). That is **cross-attention**.

**Self-attention** uses the *same* sequence for all three:

```math
\begin{aligned}
Q &= X W_Q, \quad K = X W_K, \quad V = X W_V && X: (L, d_{\text{model}}), \text{ one row per token} \\
\text{Out} &= \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + \text{mask}\right) V && \text{every token looks at every (allowed) token}
\end{aligned}
```

Each token builds its new representation by looking up the other tokens it needs, in one
parallel step instead of $L$ sequential RNN steps. Run several attentions side by side with
different projections (**multi-head attention**), add an MLP, residual connections and
layer norm, stack it: that's a Transformer (`../transformer/`). In a decoder (GPT), the
causal mask from section 6 makes it a language model.

| | RNN seq2seq (here, no attention) | RNN seq2seq + attention (here) | Transformer |
|---|---|---|---|
| How the decoder sees the input | one vector $c$ | cross-attention over all $h_j$ | cross-attention over all encoder outputs |
| How a sequence sees itself | recurrence, step by step | recurrence, step by step | **self-attention**, all at once |
| Path between two tokens far apart | $O(\text{distance})$ steps | $O(1)$ via attention, encoder is still RNN | $O(1)$ |
| Parallel over the sequence (training) | no | only the attention (with teacher forcing); both GRUs go step by step | yes |

## 12. Practical tips and debugging

- **Print the shapes** of $Q, K, V, S, A$. Most attention bugs are a transposed $K$, a softmax
  over the wrong axis (it must be over the **keys**, the last axis), or a mask that
  broadcasts wrongly.
- **Check that rows of $A$ sum to 1** and that padded columns are exactly 0.
- **Never let a row be fully masked.** A row of all `-inf` gives $0/0 = \text{NaN}$. Our hand-written code
  uses `-1e9` (a fully masked row then becomes uniform instead of NaN); our autograd model
  uses `-inf`, which is safe because every input has at least one real character.
- **Mind the mask convention** of each API (section 6).
- **Look at the attention maps.** Uniform weights everywhere mean the model hasn't learned to
  use attention yet (or the scores are too small); one-hot weights from step 1 mean the
  scores are too big (missing $\sqrt{d_k}$?).
- **Teacher forcing hides decoding bugs.** Always evaluate with real greedy decoding
  (`exact_match` does), not just the training loss.
- **Attention maps are not explanations.** They show where the model looked, which is
  suggestive, but the encoder states mix information from neighbours (our month digits look
  at `c` of "march"), so "looked at X" is not "used only X".

## 13. From here to LLMs (why this matters for an AI engineer)

Attention started as a fix for RNN translation. It became the core of modern AI:

- **Every Transformer layer is this.** GPT-style models are stacks of
  $\mathrm{softmax}(Q K^\top / \sqrt{d_k}) V$ (self-attention, causal mask, many heads) plus MLPs. The function
  you gradient-checked here is the one running in every layer of every LLM.
- **Cross-attention is still everywhere.** Encoder-decoder Transformers (the original 2017
  model, T5, Whisper for speech → text) have exactly the decoder-queries / encoder-keys-values
  attention of this folder. Text-to-image diffusion models (e.g. Stable Diffusion) condition
  on the prompt by cross-attending from image features (queries) to the text encoder's token
  embeddings (keys/values).
- **Retrieval / RAG is "attention over documents".** Embed the question (query) and the
  documents (keys), score by dot product, pick the best matches, and give their text
  (values) to the LLM. It is the soft lookup of section 4, made hard (top-k) and scaled to
  millions of items. Then the LLM's own attention reads the retrieved text.
- **Induction heads.** Interpretability research (Olsson et al. 2022) found attention heads
  that do `[A][B] ... [A] → predict [B]`: find the earlier occurrence of the current token
  and copy what came after it. That is our key-value retrieval task, discovered by training,
  and it is believed to be a key mechanism behind in-context learning.
- **The engineering problems are attention problems:** context length $(O(L^2))$,
  FlashAttention, KV-cache memory at inference, multi-query / grouped-query attention to
  shrink that cache, and how to tell a model where tokens are (positional encodings).

## 14. Interview check

Answer each one out loud in under a minute:

1. Draw an RNN encoder-decoder. What are teacher forcing, `<sos>` and `<eos>` for?
2. What is the bottleneck problem? What does `bottleneck.cpp` show, with numbers?
3. Write Bahdanau (additive) attention and Luong (dot / general) attention. What's the difference in cost?
4. Write $\mathrm{Attention}(Q, K, V)$ and give the shape of every intermediate result.
5. Why divide by $\sqrt{d_k}$? Derive the variance of $q \cdot k$ for independent random entries with mean 0 and variance 1.
6. Explain attention as a soft dictionary lookup. What are queries, keys and values in seq2seq? In self-attention?
7. How does a padding mask work, and why $-\infty$ (or a large negative number) *before* the softmax? What is a causal mask?
8. Derive the backward pass of softmax and of attention ($dQ$, $dK$, $dV$).
9. What is the time and memory cost of attention? How does FlashAttention help? What is a KV cache?
10. Cross-attention vs self-attention: where is each used (T5, GPT, Whisper, Stable Diffusion)?
11. Can you read attention weights as an alignment or an explanation? What are the caveats?
12. Greedy decoding vs beam search vs sampling. What is exposure bias?
13. Is attention permutation-invariant? What does a Transformer need to add because of that?
14. Why did attention make the RNN unnecessary (the step to "Attention Is All You Need")?

## 15. Exercises

1. Break one line of `scaled_dot_product_attention_backward` (e.g. drop the `/ root` in
   `dK`) and confirm that `gradient_check.cpp` catches it.
2. Run `./run attention/bottleneck --hidden 128` (a 256-number bottleneck) and
   `--steps 3000`. At what length does the no-attention model fail now?
3. Run the experiments with `--attention additive` (in `bottleneck.cpp` and
   `seq2seq_autograd.cpp`). Compare accuracy, speed, and the sharpness of the heatmaps.
4. Remove the `/ std::sqrt(...)` in `Seq2Seq::attend` and retrain with
   `--attention dot`. Does it still train? Then try a larger `attn_dim`.
5. Length generalization: train the reverse task on lengths 5..30 only
   (`sample_reverse(n, rng, 5, 30)` as `TrainOptions::sample`) and test on 35..50. Which model generalizes, and why?
6. Implement **beam search** next to `Seq2Seq::greedy` (beam size 3). Does it change the date
   results? Try it on a harder task (e.g. sorting the digits).
7. Add **input feeding** (Bahdanau-style): feed $c_{t-1}$ into the decoder GRU together
   with the embedding. You will need a loop over the decoder steps. What gets slower?
8. In `attention.hpp`, turn attention into **self-attention**: $Q = X W_q$, $K = X W_k$,
   $V = X W_v$ from one sequence, with an optional causal mask. Extend `gradient_check.cpp`.
   You've built the first piece of a Transformer.
9. Add **multi-head** attention to `KVModel` (split $d = 16$ into 4 heads of 4). Does it
   learn faster or slower?
10. Why does `--no-attention` reach 37% instead of 10%? Measure accuracy by number of pairs.
11. Type `2021/03/03` into `./run attention/translate`. Add a year-first format to `DATE_FORMATS` in `tasks.hpp`,
    retrain, and check the new heatmap.
12. Compute the **entropy** $H = -\sum_j a_j \ln a_j$ of each attention row for the date model. (It is 0 for a one-hot row
    and $\ln 8 = 2.08$ for 8 equal weights: the more spread out, the larger.) Which output
    characters have the most spread-out attention, and why?

## 16. Resources

- Sutskever, Vinyals & Le (2014), *Sequence to Sequence Learning with Neural Networks*.
- Cho et al. (2014), *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation* (also introduces the GRU).
- Bahdanau, Cho & Bengio (2014), *Neural Machine Translation by Jointly Learning to Align and Translate*.
- Luong, Pham & Manning (2015), *Effective Approaches to Attention-based Neural Machine Translation*.
- Vaswani et al. (2017), *Attention Is All You Need*.
- Lilian Weng, *Attention? Attention!* (blog, 2018).
- Jay Alammar, *Visualizing A Neural Machine Translation Model (Mechanics of Seq2seq Models With Attention)* (blog).
- Chris Olah & Shan Carter (2016), *Attention and Augmented Recurrent Neural Networks* (Distill).
- Olsson et al. (2022), *In-context Learning and Induction Heads* (Transformer Circuits Thread).
- Dao et al. (2022), *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*.
- Stanford CS224n, lectures on machine translation, seq2seq and attention.
