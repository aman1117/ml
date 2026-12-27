# Fine-tuning: SFT, LoRA and DPO from scratch, on domain data

How a pretrained text continuer becomes a domain assistant, written from scratch in
C++: a small domain dataset with a chat template, supervised
fine-tuning (SFT) with a loss mask, full fine-tuning vs **LoRA** (with a hand-written
backward and merge), catastrophic forgetting and how to measure it, RLHF in one page,
and **DPO** derived from the RLHF objective, implemented, and caught in the act of
failing. Everything is done to the mini-GPT of [`../transformer/`](../transformer/),
and one program does the same to a real open model (SmolLM2-135M): it reads the
published weights and tokenizer itself, then uses our own LoRA and training loop. No HF
Trainer, no PEFT, no TRL.

> **Prerequisite:** [`../transformer/`](../transformer/) (the GPT we fine-tune: its
> `Linear` layers, its training loop, its sampler; section 15 there previews
> SFT/RLHF/DPO). [`../llama/`](../llama/) explains the modern blocks (`q_proj`,
> `v_proj`, RMSNorm, RoPE) you meet in open models in section 12, and
> [`../distributed/`](../distributed/) explains the memory arithmetic (mixed
> precision, optimizer states, ZeRO) behind section 4. Evaluation is only sketched
> here; [`../evals/`](../evals/) goes deep.

<!-- maths -->
> **Maths for this module:** [Outer products and low-rank matrices](https://github.com/aman1117/math/blob/main/matrices/README.md#outer-products-and-low-rank-matrices) (LoRA) · [Independence and rank](https://github.com/aman1117/math/blob/main/matrices/README.md#independence-and-rank) (what "rank" means) · [The singular value decomposition](https://github.com/aman1117/math/blob/main/eigen_svd/README.md#the-singular-value-decomposition) (what the adapter learned) · [Maximum likelihood](https://github.com/aman1117/math/blob/main/statistics/README.md#maximum-likelihood) (supervised fine-tuning) · [S-curves and non-linearity](https://github.com/aman1117/math/blob/main/functions/README.md#s-curves-and-non-linearity) (the DPO loss) · [Kullback-Leibler divergence](https://github.com/aman1117/math/blob/main/information/README.md#kullback-leibler-divergence) (staying close to the old model) · [Gradient of a matrix product](https://github.com/aman1117/math/blob/main/backprop/README.md#gradient-of-a-matrix-product) (the adapter gradients). [Every section, with the lessons that explain it](https://github.com/aman1117/math/blob/main/where_used/ml.md#finetuning).
<!-- /maths -->

## Files

| File | What it teaches |
|------|-----------------|
| `domain_data.hpp`, `domain_data.cpp` | The domain: a fictional lighthouse service's handbook (12 lighthouses x 4 facts). Writes the chat datasets deterministically, defines the char-level **chat template** (`<\|user\|>`, `<\|assistant\|>`, `<\|end\|>` as 3 reserved characters) and the **loss mask**. |
| `sft_train.jsonl`, `sft_test.jsonl`, `prefs.jsonl` | The committed data: 116 training chats; 112 held-out questions in 4 splits that separate *format*, *facts* and *judgment*; 232 preference pairs (chosen vs rejected). |
| `lora.hpp`, `lora.cpp` | LoRA from scratch ($y = x W_0 + (\alpha/r) \cdot x A B$, $W_0$ frozen, $B = 0$ at init) with hand-written backward for $A$, $B$ and $x$, column slices for the fused q/k/v matrix, merge/unmerge; the masked SFT loss and the DPO loss with their backward passes; the whole pipeline (pretrain → LoRA SFT → merge → LoRA DPO). |
| `lora_visual.cpp` | Step-by-step terminal walkthrough with the trained models: $W_0$ vs $A$ and $B$, one token through the adapter, the trained $\Delta W$ as a heatmap and its singular values, merging, the loss mask on a chat, one DPO pair with its margin. |
| `gradient_check.cpp` | Numerical vs analytic gradients: LoRA layer (x, A, B, slices), masked CE, sequence log-prob, DPO, and every A and B inside a tiny GPT; the $B = 0$ init, merge == unmerged, base weights bit-identical after a step. Ends `Gradient check PASSED`. |
| `lora_autograd.hpp` | LoRA for any model on our [autograd engine](../autograd/), as a formula for the weight: $W = W_0 + (\alpha/r) \cdot A B$. The masked loss and the DPO loss without a backward by hand. |
| `finetune.hpp`, `finetune.cpp` | (1) The autograd LoRA == the hand-written one (logits, SFT and DPO gradients, merge, to 1e-14). (2) The experiment: pretrain a 4-layer GPT, then 1-shot prompting vs SFT full vs SFT + replay vs SFT LoRA vs DPO vs DPO + NLL: accuracy, format, refusals, **forgetting**, params, time, and the singular values of the full fine-tune's $\Delta W$. |
| `open_model.hpp`, `finetune_open_model.cpp` | A real model, SmolLM2-135M-Instruct, in our own code: the weights file (`safetensors`), the byte-level BPE, the chat template and a KV cache around the LLaMA of [`../llama/`](../llama/); our LoRA on its attention, our masked loss, our training loop; saves only the adapter (3.7 MB) and merges it. Downloads 269 MB once; skips cleanly without a network. |
| `make_figures.cpp` → `images/` | Draws every picture in this README from real runs (~100 s once `finetune_results.bin` exists; from scratch it first runs the experiment and the pipeline of `lora.hpp`, ~6 min). |

### Suggested order

1. Read sections 1–3. Run `./run finetuning/domain_data` and open the three
   jsonl files.
2. Read sections 4–5, then run `./run finetuning/lora_visual` and press Enter
   through it (it trains the small models first if needed, ~45 s).
3. Read section 6, then `lora.hpp` top to bottom, then run
   `./run finetuning/gradient_check`.
4. Run `./run finetuning/lora` (~45 s): the whole pipeline with hand-written
   backward passes.
5. Read sections 7–10 while `./run finetuning/finetune` runs (~3.5 min the first time).
6. Read sections 11–12, then run `./run finetuning/finetune_open_model`
   (~3.5 min on a laptop CPU, plus a download of 269 MB the first time).
7. Read sections 13–14, answer the interview questions out loud, do the exercises.

To redraw the pictures: `./run finetuning/make_figures`.

Run everything from the repo root; `./run` builds a program first if needed. The
trained models are saved as `finetuning/*.bin` (git ignores them). Delete one to train
it again.

---

## 1. When to fine-tune (and when to prompt or retrieve)

A pretrained model already "knows" a lot; the question is how to get *your* behavior
out of it. Three tools, in order of cost:

| | Prompting (+ few-shot examples) | Retrieval (RAG, [`../rag/`](../rag/)) | Fine-tuning (this folder) |
|---|---|---|---|
| Changes | the input | the input (adds retrieved documents) | the weights |
| Good at | anything the model can already do; quick iteration | **facts** that change or are too many to memorize; citations | **format, style, tone, skills**, a fixed output schema, a narrow task done cheaply by a small model, refusing the right things |
| Bad at | long, strict formats; small models can't do in-context learning | behaviour and style; reasoning the model can't do | injecting new **facts** reliably (section 11); anything that changes weekly |
| Cost | tokens per call | an index + tokens per call | data + GPU hours, then cheaper calls |

Rules of thumb from practice: start with a prompt and an eval set; add retrieval when
the model lacks information; fine-tune when the model has the knowledge but not the
behaviour, when you need a small/cheap model to match a big one on a narrow task
(distillation), or when the prompt gets so long that it costs more than training.
This folder's results reproduce two classic findings: SFT teaches the answer **format**
fast and reliably, but it does not let a model answer questions about facts it was never
trained on (the `unseen_fact` split stays at chance, section 11), and training on new
facts makes it answer confidently anyway (Gekhman et al. 2024, *Does fine-tuning LLMs
on new knowledge encourage hallucinations?*).

Our base model makes the case for fine-tuning extreme: it is a 4-layer char-level GPT
pretrained on a 3.9 KB story. Given a solved example in the prompt (1-shot), it scores
**0%** on every split and continues the story instead (`'I skeep?'`). In-context
learning is an emergent ability of large models; small models must be trained.

## 2. The three stages: pretraining → SFT → preference tuning

```
pretraining          next-token loss on raw text            -> a text CONTINUER ("base model")
  (trillions of tokens; ../transformer/ trains on 3.9 KB)
SFT                  next-token loss on (prompt, answer)    -> follows the chat FORMAT and the
  (1k-1M curated chats)   pairs, ONLY on the answer tokens       demonstrated behaviour
preference tuning    learn from COMPARISONS: answer A is    -> better judgment: prefers helpful,
  (RLHF/PPO, DPO, ...)    better than answer B for prompt x      honest, harmless, well-formatted
```

Each stage uses the same network and (for SFT and DPO) almost the same code: a forward
pass, log-probabilities of tokens, a loss, a backward pass. What changes is **which
tokens count** and **what the loss rewards**:

| Stage | Loss | Data | In this folder |
|-------|------|------|----------------|
| Pretraining | $-\mathrm{mean} \log p(\text{next token})$ over all tokens | raw text | `finetune.cpp` pretrains on `../rnn/input.txt` (~90 s) |
| SFT | the same, **masked** to the assistant's tokens | chats | `masked_cross_entropy`, `train_sft` |
| RLHF (PPO) | maximize a learned reward $-\beta \cdot \mathrm{KL}$ to the SFT model | prompts + a reward model trained on comparisons | section 9 (concepts only) |
| DPO | $-\log \sigma\big(\beta [\Delta \log \pi(\text{chosen}) - \Delta \log \pi(\text{rejected})]\big)$ | (prompt, chosen, rejected) | `dpo_loss`, `train_dpo` |

The symbols in the last two rows (sections 9 and 10 use them all the time):

- $\pi(y \mid x)$ is the probability that the model gives to the whole answer $y$ after
  the prompt $x$. $\Delta \log \pi$ compares two models: the log-probability of an answer
  now minus what it was before preference tuning. $\beta$ sets how strongly the old model
  counts.
- $\sigma(z) = 1 / (1 + e^{-z})$ turns any number into one between 0 and 1:
  $\sigma(0) = 0.5$, $\sigma(3) = 0.95$. So the DPO loss is small when the chosen answer
  gained more than the rejected one.
- $\mathrm{KL}(p \thinspace \Vert \thinspace q) = \sum p \ln(p/q)$ measures how far
  the distribution $p$ has moved away from $q$: 0 if they are equal, larger the more they
  differ. $(0.5, 0.5)$ against $(0.9, 0.1)$ gives
  $0.5 \ln\frac{0.5}{0.9} + 0.5 \ln\frac{0.5}{0.1} = 0.51$.

InstructGPT (Ouyang et al. 2022) made this pipeline famous: labelers preferred the
outputs of a 1.3B model trained with SFT + RLHF over those of the 175B GPT-3 it started
from. The alignment stages are cheap compared with pretraining but decide most of what
users experience.

## 3. Data: formats, chat templates, special tokens, loss masking, packing

### The data format

Chat data is stored as lists of messages, the format every API and open-model
tokenizer uses (`sft_train.jsonl`, one JSON object per line):

```json
{"messages": [{"role": "user", "content": "Which colour does Gull Rock show?"},
              {"role": "assistant", "content": "The light is amber."}], ...}
```

Preference data (`prefs.jsonl`) is the format DPO trainers use: a prompt and two answers.

```json
{"prompt": [{"role": "user", "content": "How tall is the tower at Storm Bay?"}],
 "chosen": "The handbook does not say.", "rejected": "The boat comes on Tuesday."}
```

### Chat templates and special tokens

The model never sees JSON. A **chat template** flattens the messages into one string
with **special tokens** marking who speaks and where a turn ends. SmolLM2 and Qwen use
ChatML:

```
<|im_start|>user
Which colour does Gull Rock show?<|im_end|>
<|im_start|>assistant
The light is amber.<|im_end|>
```

Our model is char-level, so `domain_data.hpp` reserves three characters that never occur
in text (ASCII's own "start of heading", "start of text", "end of text" codes) and
prints them as `<|user|>`, `<|assistant|>`, `<|end|>`:

```
<|user|>Which colour does Gull Rock show?<|assistant|>The light is amber.<|end|>
```

At inference you feed `<|user|>question<|assistant|>` (the "generation prompt") and
stop at `<|end|>`. Three things follow, and each is a classic production bug:

1. **The template must be identical in training and serving.** A missing newline or a
   different system prompt is a distribution shift the model was never trained on.
   That is why `finetune_open_model.cpp` renders everything with the model's own chat
   template and checks that the prompt is a prefix of the full chat, as text and as tokens.
2. **New special tokens are new rows in the embedding and output matrices.** Our three
   reserved characters extend the vocabulary from 44 to 47; their rows were never
   trained during pretraining (so the 1-shot baseline must use plain quoted dialogue
   instead). With LoRA, those rows stay frozen at their random init, and the model
   still learns to read and emit them through the adapters, but `<|end|>` is the hardest
   token to learn (loss 0.426 after SFT, every other answer character < 0.002,
   `lora_visual.cpp` step 5). Real recipes make new-token rows trainable (exercise 10).
3. **The model must learn to stop.** `<|end|>` is part of the target. Drop it from the
   loss and the model rambles to the length limit (exercise 3).

### Loss masking

![The loss mask](images/loss_mask.svg)

**What to look at:** each box is a *target* character (predicted from everything before
it). Only the green ones, the assistant's answer and its `<|end|>`, have mask 1:

```math
L = \frac{\sum_t m_t \cdot \big(-\log p_t[y_t]\big)}{\sum_t m_t} \qquad m_t \in \{0, 1\}, \text{ one per target position}
```

The base model of `lora.hpp` has a masked loss of **7.04** nats/char on this chat. Guessing
all 47 characters with equal probability would cost $-\ln(1/47) = 3.85$ (with the natural
logarithm, the unit of a loss is called a **nat**). The base model does worse because it is
confidently wrong: it has never seen `<|end|>`, 19.4 nats. After LoRA SFT: **0.021**.
The prompt bars on the left are still high after SFT: they are computed in the forward
pass (they are the context) but multiplied by 0, so the model never learns to *write*
user questions. Why mask? Loss on the prompt spends
capacity on modelling questions instead of answers, teaches the model to continue
in the user's voice, and with long prompts and short answers drowns the answer signal.

### Packing

Our chats are 48–77 characters; `pad_batch` right-pads each batch to its longest chat
and masks the pads. At scale, padding wastes compute, so trainers **pack** several
examples into one long sequence. Naive packing lets example 2 attend to example 1;
correct packing resets positions and uses a block-diagonal (per-document) attention
mask (FlashAttention's variable-length kernels do this without materializing the
mask). For a text of 2 tokens followed by a text of 1 token (row = the token that looks,
column = the token it may look at):

```math
\begin{bmatrix} 1 & 0 & 0 \\ 1 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}
```

The last row must not look at the first text. Exercise 9.

### Quality over quantity, and our dataset

LIMA (Zhou et al. 2023) fine-tuned a 65B LLaMA on just 1,000 carefully curated
prompt/response pairs and got responses humans often preferred to those of much more
heavily tuned models: SFT mostly teaches *format and style* on top of knowledge the
base model already has ("superficial alignment hypothesis"). Ten clean, consistent,
correct examples beat a thousand noisy ones; contradictions in the data (two answers in
different styles for the same question) become randomness in the model.

`./run finetuning/domain_data` builds our data deterministically. The handbook:

```
  lighthouse          colour        boat      keeper      signal
  Gull Rock            amber      Friday        Ida*        horn
  Seal Head            green      Monday        Anna       bell*
  ... 12 lighthouses (* = held out, never trained)
```

| Split | File | n | What it tests |
|-------|------|---|---------------|
| `train` | sft_train | 80 | 40 facts x 2 of their 3 question phrasings |
| `refusal_demo` | sft_train | 36 | decline out-of-scope questions ("How tall is the tower at Gull Rock?" → "The handbook does not say.") for 3 lighthouses, and questions about 6 lighthouses not in the handbook (→ "I do not know that lighthouse.") |
| `paraphrase` | sft_test | 40 | a trained fact, asked with the phrasing that was held out for it: recall beyond the exact wording |
| `unseen_fact` | sft_test | 24 | 8 facts never trained. The value can only be guessed (chance $\approx$ 17%); a good model still answers in the right **format** |
| `out_of_scope` | sft_test | 24 | the 4 out-of-scope questions about the 6 lighthouses without refusal demos |
| `unknown_place` | sft_test | 24 | 6 new lighthouses that are not in the handbook |
| prefs | prefs.jsonl | 232 | on train prompts only: chosen = correct; rejected = wrong value (80), wrong kind of answer (27), rambling (27), needless refusal (26); plus refusal pairs: out-of-scope (24, first 6 lighthouses) and hallucination (48, 12 unknown lighthouses) |

Where the 17% comes from: a guess is right for 1 of 5 colours, 1 of 7 days, 1 of 8
keepers and 1 of 5 signals, and every attribute has the same number of questions, so
$\frac{1}{4} \big( \frac{1}{5} + \frac{1}{7} + \frac{1}{8} + \frac{1}{5} \big) = 0.167$. It is
the yardstick for the main result of section 11.

Everything is written in the base model's alphabet (no digits, no `q`, `x`, `z`, only
the 14 capitals of the story), so the only new tokens are the three reserved ones.
Being honest about the scale: the domain has 48 facts and a few templates; a 100k–1M
parameter model can learn the format and memorize the facts, and that is all we ask of it.

## 4. Full fine-tuning and what it costs

Full fine-tuning = keep training every weight, on the new data, usually with a 10–100x
smaller learning rate than pretraining. It is the most expressive option and the most
expensive one, mostly in **memory**, not compute. With mixed-precision AdamW, every
parameter costs (see [`../distributed/`](../distributed/)):

```math
\begin{aligned}
&\underbrace{2\text{ B}}_{\text{bf16 weights}} + \underbrace{2\text{ B}}_{\text{bf16 gradient}} + \underbrace{4\text{ B}}_{\text{fp32 master weight}} + \underbrace{4\text{ B}}_{\text{Adam } m} + \underbrace{4\text{ B}}_{\text{Adam } v} \\
&= 16\text{ bytes per parameter, before activations}
\end{aligned}
```

| Model | Full fine-tuning (16 B/param) | LoRA, bf16 frozen base (2 B/param) + adapters | QLoRA, 4-bit base (~0.5 B/param) |
|-------|------|------|------|
| ours (821,760 params) | 13 MB | 1.6 MB + 1.2 MB of adapters ($73{,}728 \times 16$ B) = 2.8 MB | — |
| 7B | 112 GB | 14 GB + ~0.6 GB (r=16, all linear layers: 40M params) | ~4 GB + ~0.6 GB |
| 70B | 1.1 TB | 140 GB + adapters | ~35 GB + adapters (fits one 48 GB GPU) |

The adapters are trained, so they cost the full 16 bytes: 40M × 16 B = 0.64 GB for a 7B
model.

Full fine-tuning a 7B model therefore needs several 80 GB GPUs and ZeRO/FSDP sharding;
LoRA fits on one; QLoRA fits a 65B model on one 48 GB GPU (Dettmers et al. 2023).
Activations come on top (they scale with batch x sequence length; gradient
checkpointing trades them for recompute). A second cost is **storage and serving**: a
full fine-tune is a new 14 GB checkpoint per task; a LoRA adapter is megabytes
(`finetune_open_model.cpp` saves a 3.7 MB adapter for a 538 MB model) and many adapters
can share one base model in memory.

## 5. LoRA: the low-rank update

**The idea** (Hu et al. 2021). Fine-tuning changes a weight matrix by some $\Delta W$. Bet that
$\Delta W$ has low "intrinsic rank", and parameterize it as a product of two thin matrices:

```math
\begin{aligned}
y &= x W_0 + b + (\alpha/r) \cdot (x A) B && x: (N, d_{\text{in}}) \quad W_0: (d_{\text{in}}, d_{\text{out}}) \text{ FROZEN} \\
& && A: (d_{\text{in}}, r) \quad B: (r, d_{\text{out}}) \text{ trainable} \\
\Delta W &= (\alpha/r) \cdot A B && \mathrm{rank}(\Delta W) \le r, \quad r \ll \min(d_{\text{in}}, d_{\text{out}})
\end{aligned}
```

The **rank** of a matrix is its number of independent rows. Each row of $AB$ is a mix of
the $r$ rows of $B$, so there can't be more than $r$ of them. With $r = 1$, the second row
is just twice the first:

```math
\begin{bmatrix} 1 \\ 2 \end{bmatrix} \begin{bmatrix} 3 & 4 \end{bmatrix} = \begin{bmatrix} 3 & 4 \\ 6 & 8 \end{bmatrix}
```

Trainable numbers per matrix: $r \cdot (d_{\text{in}} + d_{\text{out}})$ instead of $d_{\text{in}} \cdot d_{\text{out}}$.

![LoRA](images/lora_diagram.svg)

**What to look at:** the frozen path and the adapter path are added. The adapter
squeezes every token through $r$ numbers ($h = xA$). Nothing about the frozen path
changes: no gradient for $W_0$ is computed or stored, and it needs no optimizer state.

Why it is plausible: Aghajanyan et al. (2020) showed that fine-tuning has a low
*intrinsic dimension*: draw ~200 fixed random directions $v_i$ in the space of all weights
and learn only how far to go along each one, $\theta = \theta_0 + \sum_{i=1}^{200} c_i v_i$.
These 200 numbers get RoBERTa to 90% of full fine-tuning performance on MRPC. Larger
pretrained models have *lower* intrinsic dimension. LoRA makes this practical with a
structured (low-rank) subspace that can be merged back into the weights. On GPT-3 175B,
LoRA cut trainable parameters 10,000x and GPU memory 3x while matching full
fine-tuning on their benchmarks.

### Initialization: why B = 0 and A random

- $B = 0$ → $\Delta W = 0$: the adapted model starts **exactly** at the pretrained model
  (`gradient_check.cpp`: $\max \lvert \text{diff} \rvert = 0$). A random $B$ would add random noise to every
  layer at step 0 and damage the base model before learning starts.
- $A$ random → the gradient $dB = (\alpha/r) \cdot (xA)^\top dy$ is non-zero, so learning starts. If
  both were zero, $dA = (\alpha/r) \cdot x^\top (dy\thinspace B^\top) = 0$ and $dB = 0$ forever: a
  **saddle point**, a flat spot that is neither top nor bottom. The simplest one is
  $f(a, b) = ab$ at $(0, 0)$: both slopes are 0, yet $f$ goes up along $a = b$ and down
  along $a = -b$.
- So at step 0, only $B$ moves (`gradient_check.cpp`: $\max \lvert dA \rvert = 0$, $\max \lvert dB \rvert = 10.49$); once
  $B \ne 0$, $A$ starts moving too.

### The α/r scaling

$\Delta W$ is scaled by $\alpha/r$. With Adam, the size of each update to $A$ and $B$ is about
`lr`, whatever the gradient scale; the scaling makes the effective step size of $\Delta W$
roughly independent of $r$, so you can change the rank without retuning the learning
rate. Why divide by $r$? An entry of $AB$ is a sum of $r$ products. If they all have the
same sign, the sum grows like $r$, and dividing by $r$ keeps its size. If the signs are
random, most of it cancels and the sum grows only like $\sqrt{r}$: then $\alpha/\sqrt{r}$ is
the right scale. That is the argument of rsLoRA (Kalajdzievski 2023) for large ranks
(exercise 6). The LoRA paper sets $\alpha$ to the first $r$ tried and never tunes it; common
recipes use $\alpha = 2r$ (we do: $r = 8, \alpha = 16$).

### Which layers

The LoRA paper adapted only $W_q$ and $W_v$ of GPT-3 and found that $q, v$ at $r = 4$
beat a single matrix at $r = 8$. QLoRA found that adapting **all** linear layers is
needed to match full fine-tuning, and that became the default. Our GPT fuses
$W_q, W_k, W_v$ into one $(C, 3C)$ matrix (`c_attn`), so `LoRALinear` supports
**column slices**: one $(A, B)$ per slice, so `--targets q,v` adapts columns $[0, C)$ and
$[2C, 3C)$ and leaves $k$ untouched (`gradient_check.cpp`: $\max \lvert \Delta W_k \rvert = 0$). Defaults
here: `q, k, v, o` and both MLP matrices (`fc`, `proj`).

![Parameters vs rank](images/params_vs_rank.svg)

**What to look at:** left, our 4-layer GPT: rank 8 on all six matrix types trains
73,728 numbers, 9.0% of 821,760; rank 1 trains 1.1%. Because our model is tiny ($d = 128$),
LoRA saves little here. Right, the same arithmetic for one $4096 \times 4096$ matrix of a 7B
model: rank 8 is 65,536 numbers, **0.39%** of 16.8M. LoRA's savings grow with $d$.

### Merging

After training, fold the adapter into the weight once: $W_0 \leftarrow W_0 + (\alpha/r) \cdot A B$. The merged
model is an ordinary model with **zero extra inference cost**; `unmerge` subtracts it
again to swap adapters. In double precision the merged and unmerged outputs agree to
1.1e-15 (`gradient_check.cpp`); in float32, to 1.1e-5 on the logits
(`lora_visual.cpp` step 4); a merged autograd model and the unmerged hand-written one
agree to 6.2e-15 (`finetune.cpp` part 1). Serving systems can also keep
adapters *unmerged* and batch requests for many different adapters on one base model
(S-LoRA, Punica, vLLM's multi-LoRA).

### QLoRA and NF4 (conceptually)

QLoRA (Dettmers et al. 2023) keeps the frozen $W_0$ in **4 bits** and trains bf16 LoRA
adapters on top:

- **NF4 (4-bit NormalFloat)**: pretrained weights are roughly normally distributed, so
  the 16 quantization levels are placed at quantiles of a normal distribution (each level
  equally likely), instead of evenly spaced. Quantiles cut the bell curve into slices of
  equal area: for 4 slices the cuts are at −0.67, 0 and 0.67 standard deviations. Each
  block of 64 weights is scaled by its own absmax, $w \approx \mathrm{absmax}_{\text{block}} \cdot \mathrm{NF4}[\text{code}]$.
- **Double quantization**: the per-block scales are themselves quantized (8-bit),
  saving ~0.37 bits per parameter. One 32-bit scale per 64 weights costs $32/64 = 0.5$
  bits per weight; 8-bit scales plus one 32-bit scale per 256 of them cost
  $8/64 + 32/(64 \cdot 256) = 0.127$.
- **Paged optimizers**: optimizer states spill to CPU memory on spikes instead of OOM.
- In the forward pass $W_0$ is dequantized to bf16 block by block; the gradient flows
  through it to $x$ (and so to the adapters of earlier layers), never into $W_0$.

This let them fine-tune a 65B model on one 48 GB GPU; their Guanaco models reached
99.3% of ChatGPT's level on the Vicuna benchmark. Exercise 12 builds a toy 4-bit $W_0$.

### DoRA, briefly

DoRA (Liu et al. 2024) splits each weight into a magnitude and a direction,
$W = m \odot \dfrac{W_0 + (\alpha/r) A B}{\lVert W_0 + (\alpha/r) A B \rVert_c}$. The norm $\lVert \cdot \rVert_c$
is the length of every column, so it and the magnitude vector $m$ have one number per
output, $d_{\text{out}}$ in all (the paper writes $BA$ because it uses column vectors). $m$ is
trained directly and the direction with LoRA. Analyses of full fine-tuning showed that it
changes magnitude and direction in a way plain LoRA struggles to imitate; DoRA closes part
of the gap to full fine-tuning at almost the same cost, and also merges into $W_0$.

## 6. The backward passes, and the gradient check

Row-vector convention, $dZ = \partial L / \partial Z$, $s = \alpha/r$, $h = xA$ (cached in the forward pass).

**LoRA linear** (`LoRALinear::backward`):

```math
\begin{aligned}
dB &= s \cdot h^\top dy && (r, N) \cdot (N, d_{\text{out}}) \\
dh &= s \cdot dy\, B^\top && (N, d_{\text{out}}) \cdot (d_{\text{out}}, r) \\
dA &= x^\top dh && (d_{\text{in}}, N) \cdot (N, r) \\
dx &= dy\, W_0^\top + dh\, A^\top && \text{the frozen path still passes gradient to } x \text{ (earlier layers need it)} \\
dW_0 &: \text{not computed} && \text{frozen: no gradient, no Adam state, no memory for them}
\end{aligned}
```

**Masked cross-entropy**: the softmax-CE gradient of `../transformer/`, with each row
weighted by its mask and normalized by the number of trained targets:

```math
d\text{logits}_t = \frac{m_t \cdot \big(\mathrm{softmax}(z_t) - \mathrm{onehot}(y_t)\big)}{\sum m}
```

**Sequence log-prob** (the quantity DPO works with), $\log \pi(y \mid x) = \sum_t m_t \log p_t[y_t]$:

```math
\frac{\partial \log \pi(y \mid x)}{\partial z_t} = m_t \cdot \big(\mathrm{onehot}(y_t) - \mathrm{softmax}(z_t)\big)
```

**DPO** (section 10), $z = \beta\big[(\log \pi_w - \log \pi_{\text{ref},w}) - (\log \pi_l - \log \pi_{\text{ref},l})\big]$,
$L = -\log \sigma(z)$:

```math
\frac{\partial L}{\partial \log \pi_w} = -\beta\, \sigma(-z) \qquad \frac{\partial L}{\partial \log \pi_l} = +\beta\, \sigma(-z) \qquad (\pi_{\text{ref}}\text{: constants})
```

The first one step by step: $\sigma'(z) = \sigma(z) \thinspace (1 - \sigma(z))$, so

```math
\frac{d}{dz} \big(-\ln \sigma(z)\big) = -\frac{\sigma(z) \thinspace (1 - \sigma(z))}{\sigma(z)} = -(1 - \sigma(z)) = -\sigma(-z)
```

and $z$ grows by $\beta$ for every 1 that $\log \pi_w$ grows. Then chain into the logits with
the sequence log-prob rule, and into the network with the GPT's own backward. In code,
`model.dlogits = ...; model.backward()` reuses every hand-written backward pass of
`../transformer/transformer.hpp` unchanged.

`./run finetuning/gradient_check` (~0.3 s) checks all of it with central finite
differences in double precision: the LoRA layer alone (x, A, B, and q/v slices of a fused qkv
matrix), the masked CE (and that masked positions get exactly zero gradient and do not
change the loss), the sequence log-prob, the DPO loss through the logits (and that it
equals $\log 2$ when policy = reference), and all 24 A/B tensors of a tiny GPT through the
SFT loss (worst relative error 4.1e-9) and through the DPO loss (2.2e-9). It also checks
that one AdamW step on A and B leaves all 29 base tensors bit-identical. Break a line
(exercise 1) and it prints `FAIL` and `Gradient check FAILED`.

`finetune.cpp` part 1 then compares it with a second implementation. `lora_autograd.hpp`
writes LoRA as a formula for the weight, $W = W_0 + (\alpha/r) \cdot A B$, and lets the
[autograd engine](../autograd/) find the gradients, so the same products are multiplied in
another order: $x \thinspace (A B)$ instead of $(x A) \thinspace B$. With the same random
weights the logits agree to 6.2e-15, the SFT loss is exactly equal, all A/B gradients of
the SFT loss agree to 3.3e-15 and those of the DPO loss to 3.4e-15. (Multiplying $A B$
first has a price: the engine then computes a gradient as large as $W_0$ and splits it into
$dA$ and $dB$. The hand-written layer never builds it.)

## 7. SFT results: full vs LoRA, rank, and how low-rank a fine-tune really is

`./run finetuning/finetune` pretrains the base GPT (4 layers, d_model 128, 4
heads, block 128, 821,760 parameters, dropout 0.1) for 1,000 steps on the first 90% of
the story (~90 s; story loss 0.100 per char on the trained part, 1.247 on the held-out
10%), then fine-tunes copies of it on the 116 training chats: 500 steps of 16 chats
(~70 epochs; the data is tiny), AdamW, warmup + cosine.

```
                       trainable   time   train   para.   para.  unseen  unseen  out of  unknown
                          params    (s)   exact   exact  format   exact  format   scope    place
SFT full                 821,760   23.3  100.0%   80.0%   95.0%    4.2%   87.5%  100.0%     0.0%
SFT LoRA r=8              73,728   22.2   97.5%   82.5%   97.5%   16.7%   95.8%   70.8%     0.0%
```

LoRA with 9% of the trainable parameters matches full fine-tuning on the facts it was
trained on and on paraphrases of them, and on the answer format (not on refusals:
section 11). Its learning rate is 3x higher (3e-3 vs 1e-3): adapters start at zero and need
bigger steps, a pattern that holds at scale (LoRA lr ~1e-4–3e-4 vs ~1e-5–2e-5 for full
fine-tuning of 7B models).
It is *not* noticeably faster per step here (22.2 s vs 23.3 s for 500 steps): the backward
pass still runs through every frozen layer to reach the adapters below it, and our autograd
version even computes the full $dW$ (section 6). The savings are memory and optimizer work,
which our tiny model doesn't feel.

![SFT curves](images/sft_curves.svg)

**What to look at:** left, full fine-tuning drives the training loss lowest (0.0058 at
the end vs 0.0337 for $r = 8$); each doubling of the rank lowers the LoRA curve.
Middle, held-out results from the rank sweep of `make_figures.cpp` ($\alpha = 2r$): rank 1
and 2 are too small (train exact 23.8% and 50.0%), rank 4 nearly memorizes the training
facts (96.2%, paraphrase 65.0%), rank 8 and 16 come close to full fine-tuning on
paraphrases (82.5%, 75.0% vs 80.0%). Right, forgetting tends to grow with the rank: story loss
3.57 at $r = 1$, 5.50 at $r = 16$, 6.67 for full fine-tuning. More capacity to learn is
also more capacity to forget.

### Is a full fine-tune's update really low-rank?

`finetune.cpp` computes the singular values of $\Delta W = W_{\text{after}} - W_{\text{before}}$ for every
matrix of the fully fine-tuned model. What they are: a matrix stretches space by certain
factors in certain directions, and these factors are its **singular values**, the largest
first: $\sigma_1, \sigma_2, \dots$. Their squares add up to the sum of all squared entries,
written $\lVert \Delta W \rVert^2$. So $\sigma_i^2$ tells how much of the update lies in
direction $i$. For example,

```math
\begin{bmatrix} 3 & 0 \\ 0 & 1 \end{bmatrix}
```

has the singular values 3 and 1: one direction holds $9/10 = 90$% of it. An update of rank
$r$ has only $r$ singular values that are not 0.

![Spectrum of ΔW](images/delta_spectrum.svg)

**What to look at:** left, the singular values of all 16 full-fine-tuning $\Delta W\text{s}$
(normalized) fall much faster than those of a random Gaussian matrix of the same shape.
Right, for `h.0.attn.c_attn` ($128 \times 384$): 37 of 128 directions hold 90% of
$\lVert \Delta W \rVert^2$ (median over the 16 matrices: 35), versus 94 for a random matrix. LoRA $r = 8$'s
update has rank at most 24 there by construction (8 per q, k, v slice) and needs 16
directions for 90%. Honest reading: the full fine-tune's update is concentrated but not
rank 8, and yet rank 8 reaches the same accuracy. Full fine-tuning spends many directions
on things the evaluation doesn't need (including forgetting the story). Biderman et al.
(2024) measured the same at scale: full fine-tuning's $\Delta W$ has a rank 10–100x higher
than typical LoRA configurations, LoRA "learns less" on hard targets (code, math) and
"forgets less".

## 8. Catastrophic forgetting

Training on a narrow distribution moves the weights away from whatever made the model
good at everything else: **catastrophic forgetting** (McCloskey & Cohen 1989; Kirkpatrick
et al. 2017). Measure it: keep a held-out sample of the *original* distribution (and the
general benchmarks you care about) and evaluate it before and after every fine-tune. Our
probe is the loss per character on the story, train part and held-out part:

```
                     story train   story val
base model                 0.100       1.247
SFT full                   6.673       7.014     worse than uniform guessing (3.850)
SFT full + replay          0.110       1.201     4 story windows mixed into every step
SFT LoRA r=8               5.127       5.319
```

![Results and forgetting](images/results.svg)

**What to look at:** the right panel. Every chat-only fine-tune destroys the story
model; LoRA forgets less than full fine-tuning (5.13 vs 6.67) but still forgets
completely at this learning rate and number of epochs. A tiny model trained for 70
epochs on one narrow task is the worst case; real fine-tunes of large models lose a few
points on benchmarks, not everything, but the direction is the same and it is easy to
miss if you never measure it.

Remedies, roughly in order of how often they are used:

- **Replay / data mixing**: mix some pretraining-like or general instruction data into the
  fine-tuning set. Here, 4 story windows per step keep the story loss at 0.110 (held-out
  1.201, even slightly better than the base) while train accuracy stays at 100% and
  paraphrase exact is 72.5% (vs 80.0%): forgetting fixed for a small cost and
  ~30% more time.
- **Fewer steps, lower learning rate, early stopping** on a held-out set that includes
  the original distribution.
- **LoRA with a small rank** (constrains how far the weights can move; the rank sweep in
  section 7).
- **Regularize toward the old weights**: EWC (Kirkpatrick et al. 2017) penalizes moving
  weights that were important for the old task: it adds
  $\tfrac{\lambda}{2} \sum_i F_i (\theta_i - \theta^{\ast}_i)^2$ to the loss. $\theta^{\ast}$ are the old
  weights and $\lambda$ sets the strength. $F_i$, the diagonal **Fisher information**, is the
  average squared slope of the old task's log-probability with respect to weight $i$: large
  if the old task is sensitive to it. The KL term of RLHF and the reference model of DPO
  play the same role for preference tuning.
- **Model merging / interpolation** between the base and the fine-tune (WiSE-FT).

## 9. RLHF: a reward model and PPO

SFT can only imitate demonstrations. But it is often easier to *judge* two answers than
to write the perfect one. RLHF (Christiano et al. 2017; Stiennon et al. 2020; Ouyang et
al. 2022) learns from comparisons in two steps:

1. **Reward model.** Collect prompts, sample two answers, ask a human which is better.
   Train a model $r_\phi(x, y)$ (usually the SFT model with a scalar head) with the
   **Bradley–Terry** model of preferences (Bradley & Terry 1952). Here $\succ$ means "is
   preferred to", $w$ is the winner and $l$ the loser:
   $$P(y_w \succ y_l \mid x) = \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \qquad L_{\text{RM}} = -\log \sigma(r_w - r_l)$$
   Rewards of 2 and 1 give $\sigma(1) = 0.73$: the first answer should win 73% of the time.
2. **RL against it, with a leash.** Maximize the reward of the policy's own samples,
   but stay close to the SFT model, or the policy finds answers the reward model
   wrongly loves (reward hacking):
   $$\max_\pi \thickspace \mathbb E_{x, \thinspace y \sim \pi} \big[ r_\phi(x, y) \big] - \beta \cdot \mathrm{KL}\big( \pi(\cdot \mid x) \thinspace \Vert \thinspace \pi_{\text{ref}}(\cdot \mid x) \big)$$
   $\mathbb E$ is an average: the prompts $x$ come from the data, and the answers $y$ are
   sampled from the policy $\pi$. The objective is optimized with **PPO** (Schulman et al.
   2017): sample answers, score them, estimate the advantage $A$ of each one (how much better
   it was than expected) with a learned value function, and take clipped policy-gradient
   steps, $\min\big(\rho A, \mathrm{clip}(\rho, 1 - \epsilon, 1 + \epsilon) A\big)$ with
   $\rho = \pi_{\text{new}} / \pi_{\text{old}}$, so one batch can't move the policy too far. With
   $\epsilon = 0.2$, $\rho = 1.5$ and $A = 2$ this is $\min(3, 2.4) = 2.4$: a move of more than
   20% earns nothing extra.

The cost: four models in memory (policy, reference, reward model, value model),
on-policy sampling inside the training loop (generation is slow), and many sensitive
hyperparameters. Variants drop the value model (GRPO estimates advantages from a group
of samples per prompt) or replace the reward model by a program that checks the answer
(RL with verifiable rewards, used for math and code reasoning models).

## 10. DPO: derivation, implementation, and how it fails

### From the RLHF objective to a classification loss

DPO (Rafailov et al. 2023) notices that the KL-regularized objective above has a closed-form
optimum for any reward $r$:

```math
\pi^*(y \mid x) = \frac{\pi_{\text{ref}}(y \mid x) \exp\big(r(x, y) / \beta\big)}{Z(x)} \qquad Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp\big(r(x, y) / \beta\big)
```

Two answers with $\pi_{\text{ref}} = (\frac{1}{2}, \frac{1}{2})$, rewards $(1, 0)$ and $\beta = 1$ give the
best policy $(0.73, 0.27)$: the better answer gets more probability, but not all of it.

Why is it the best? Solve the formula for the reward:
$r(x, y) = \beta \log \dfrac{\pi^{\ast}(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$. Put this into the
objective of section 9. The terms with $\pi_{\text{ref}}$ cancel, and what is left is

```math
\mathbb E_{y \sim \pi} \big[ r(x, y) \big] - \beta\,\mathrm{KL}\big( \pi \Vert \pi_{\text{ref}} \big) = \beta \log Z(x) - \beta\,\mathrm{KL}\big( \pi \Vert \pi^* \big)
```

$Z(x)$ does not depend on $\pi$, and a KL is never negative and is 0 only when the two
distributions are equal. So the maximum is at $\pi = \pi^{\ast}$.

Now plug the reward into the Bradley–Terry likelihood. $Z(x)$ is intractable: it sums over
every possible answer, and with 47 characters and 50 positions there are
$47^{50} \approx 10^{84}$ of them. But it is the same for both answers and **cancels**.
Fitting the reward model and solving the RL problem collapse into one supervised loss on
the policy itself:

```math
L_{\text{DPO}} = -\log \sigma\Big( \beta \Big[ \underbrace{\big(\log \pi(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x)\big)}_{\text{implicit reward of the chosen}} - \underbrace{\big(\log \pi(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x)\big)}_{\text{implicit reward of the rejected}} \Big] \Big)
```

"Your language model is secretly a reward model": $\beta \log(\pi / \pi_{\text{ref}})$ is the reward. No
reward model, no sampling, no value function, no RL: two forward passes per pair (the
reference log-probs never change, so `train_dpo` computes them once). Its gradient
(section 6) weights each pair by $\sigma(-z)$: pairs already ranked correctly stop
contributing.

**The reference model for free.** If the policy is "SFT model + a fresh LoRA", then the
reference (the SFT model) is the same network with the adapter switched off:
`lora.hpp` calls `set_lora_enabled(model, false)` to compute $\log \pi_{\text{ref}}$, so DPO
needs no second copy of the weights. `finetune.cpp` uses an explicit frozen copy,
to show the general case. **Turn dropout off** for both (TRL does too): with dropout the
policy and the reference disagree before the first update, and the log-ratios are noise.

### What happened

`finetune.cpp` starts from the merged SFT LoRA model (out-of-scope refusal
70.8%, unknown place 0%) and runs DPO with a fresh rank-8 LoRA, $\beta = 0.5$, lr 1e-3, 150
steps of 16 pairs, once as plain DPO and once with an extra NLL loss on the chosen answers:

```
                       train   para.   para.  unseen  out of  unknown   refuses on   refuses on
                       exact   exact  format  format   scope    place   paraphrase  unseen fact
SFT LoRA r=8           97.5%   82.5%   97.5%   95.8%   70.8%     0.0%         2.5%         4.2%
LoRA SFT + DPO         48.8%   22.5%   27.5%   12.5%   62.5%    16.7%        12.5%        16.7%
LoRA SFT + DPO+NLL    100.0%   65.0%   67.5%   54.2%  100.0%    33.3%        17.5%        25.0%
```

![DPO curves](images/dpo_curves.svg)

**What to look at:** both runs optimize the DPO objective perfectly: the loss falls from
$\log 2$ to ~0, the margin rises to +12–15, and preference accuracy on the training pairs is
1.00 after 50 steps (right and left panels). The margin is
$z = \beta (\Delta_{\text{chosen}} - \Delta_{\text{rejected}})$; at the last step of plain DPO
$0.5 \cdot (-1.18 + 30.33) = 14.6$. The middle panel shows *how* it grows: the rejected
answers are pushed down by 25–30 nats (25 nats = a factor $e^{25} = 7 \times 10^{10}$ less
likely). In plain DPO the chosen answers go **down** too
($\Delta \log \pi = -1.18$ at the end): the objective only cares about the *difference*, so
pushing everything down while pushing the rejected down faster is a valid solution. The
probability mass goes to answers nobody wrote: plain DPO answers `'ht use.'` and
`'The ha handbook does not say.'`, and train accuracy collapses from 97.5% to 48.8%.
This is **likelihood displacement** (Razin et al. 2024; Pal et al. 2024): the chosen and
rejected answers share most of their tokens ("The light is …"), so pushing down one
drags down the other.

The fix used here is the simplest one: add $\text{nll} \cdot (\text{masked CE of the chosen answers})$ to
the loss (`--nll 1.0`; Pang et al. 2024 call it DPO+NLL, others RPO). The chosen
log-probs now rise (+0.83), train accuracy is 100%, and the new behaviour **generalizes
where SFT alone was weak**: out-of-scope refusal 70.8% → 100% on lighthouses that had
no refusal example, and refusals on lighthouses not in the handbook 0% → 33.3%.

The honest price is over-refusal: the model now also refuses on 17.5% of paraphrases of
facts it knows (paraphrase exact 82.5% → 65.0%). The preference data contained only
26 "needless refusal" negatives, all on training prompts; the refusal boundary spread
further than intended. This is the helpfulness/harmlessness trade-off every alignment
team measures, and why the evaluation must track both (section 11). The model also
refuses 25% of the unseen facts, which is arguably the *right* answer: it cannot know them.

Other knobs and variants, each a short change to `dpo_loss`: a larger $\beta$ keeps the
policy closer to the reference (smaller moves, less displacement); a lower lr or fewer
steps; IPO (Azar et al. 2023) replaces $-\log \sigma$ with a squared loss so the margin can't
grow forever; SimPO drops the reference and normalizes by length; KTO learns from
single thumbs-up/down labels instead of pairs; and **on-policy** preference data
(sample from the current model, rank, train, repeat) avoids the off-policy problem of
pushing down answers the model would never produce (exercise 8).

## 11. Evaluating fine-tunes, and the honest results

A fine-tune is only as good as its eval. What we measure, and why (see
[`../evals/`](../evals/) for statistics, confidence intervals and LLM-as-judge):

- **Held-out splits that separate what you want to know**: `paraphrase` (did it learn
  the fact or the string?), `unseen_fact` (does it hallucinate?), `out_of_scope` and
  `unknown_place` (judgment). A single "accuracy" would hide every interesting result
  of this folder.
- **Exact match** for closed answers; **format adherence** (the right kind of answer,
  then the end token) for everything, because format is what SFT reliably buys.
- **Over-refusal** next to refusal (section 10).
- **Forgetting**: the original distribution, before and after (section 8).
- **Greedy decoding** for reproducible numbers (with a KV cache; `finetune.cpp` part 1
  checks that the cache changes no answer). With sampling, average several samples and
  report the spread. With 24–40 questions per split, one question is 2.5–4.2
  points: differences of a few points here are noise. 17 right answers out of 24 are
  71% ± 18 points (95% interval). And the 24 `unseen_fact` questions are only 8 facts asked
  in 3 ways, so they say even less than 24 separate questions: see clustered errors in
  [`../evals/`](../evals/).

`./run finetuning/finetune`, the full table (greedy decoding):

```
                       trainable   time   train   para.   para.  unseen  unseen  out of  unknown   story   story
                          params    (s)   exact   exact  format   exact  format   scope    place   train     val
base, 1-shot prompt            0    0.6    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%     0.0%   0.100   1.247
SFT full                 821,760   23.3  100.0%   80.0%   95.0%    4.2%   87.5%  100.0%     0.0%   6.673   7.014
SFT full + replay        821,760   30.3  100.0%   72.5%   92.5%    8.3%   87.5%   66.7%     0.0%   0.110   1.201
SFT LoRA r=8              73,728   22.2   97.5%   82.5%   97.5%   16.7%   95.8%   70.8%     0.0%   5.127   5.319
LoRA SFT + DPO            73,728   17.3   48.8%   22.5%   27.5%    4.2%   12.5%   62.5%    16.7%   5.770   5.946
LoRA SFT + DPO+NLL        73,728   15.1  100.0%   65.0%   67.5%    4.2%   54.2%  100.0%    33.3%   5.651   5.837
```

Every number except the time (here the best of several runs) reproduces exactly from run to
run, with any number of threads. Another processor or compiler rounds a little differently,
and after thousands of training steps that can change a few answers per split.

What the numbers say, honestly:

1. **Format is easy, facts are memorized, unseen facts are guessed.** Every SFT model
   answers unseen-fact questions in the right format 88–96% of the time, with the
   right value only 4–17% of the time (chance $\approx$ 17%). Fine-tuning does not create
   knowledge; it teaches the model to *sound* like it has it. For facts, use retrieval.
2. **Paraphrase recall is real but partial** (72.5–82.5%): the models learned
   facts as (lighthouse, attribute) → value, not just as strings, most of the time.
3. **Refusal generalizes by question type, not by entity.** "How tall is the tower at
   X?" is recognisable from its wording, so SFT demos on 3 lighthouses transfer to the
   other 6 (66.7–100%). Knowing that a *lighthouse* is unknown requires knowing what you
   know; SFT models never give the right refusal there (0%), and even after DPO only
   33.3% of the time. The flip side: models sometimes refuse on known lighthouses that had
   refusal demos (the paraphrase example printed at the end of the program is Gull Rock:
   4 of 5 fine-tunes answer "The handbook does not say."), a spurious correlation from the
   demo data.
4. **LoRA $\approx$ full fine-tuning here** on facts and format, at 9% of the parameters, and
   it forgets less. But it refuses fewer out-of-scope questions: 17 of 24, against 24 of 24.
   That is more than chance explains (Fisher's exact test: $p = 0.009$).
5. **Preference tuning works on the objective long before it works on the behaviour**,
   and can destroy the behaviour while the training metrics look perfect. Always
   evaluate generations, not just the loss and the reward margin.

The hand-written pipeline (`./run finetuning/lora`, 2 layers, d_model 64, 114,304
parameters, LoRA $r = 8$ = 16.1% of them, ~45 s) shows the same shape with a weaker model:

```
                            train       paraphrase      unseen_fact     out_of_scope    unknown_place   story
                     exact format     exact format     exact format     exact format     exact format    loss
base (no chat)        0.0%   0.0%      0.0%   0.0%      0.0%   0.0%      0.0%   0.0%      0.0%   0.0%   0.131
LoRA SFT            100.0% 100.0%     65.0%  75.0%      4.2%  70.8%     37.5%  37.5%      4.2%   4.2%   6.619
LoRA SFT + DPO      100.0% 100.0%     42.5%  47.5%      0.0%  33.3%     33.3%  33.3%     25.0%  25.0%   6.990
```

The smaller model memorizes the training chats perfectly but generalizes less
(paraphrase 65.0%); DPO + NLL makes it refuse more unknown lighthouses (4.2% → 25.0%) at
the price of paraphrase accuracy (65.0% → 42.5%).

## 12. Fine-tuning open models in practice

`finetune_open_model.cpp` repeats the experiment on a real model, SmolLM2-135M-Instruct,
and nothing but the published files comes from outside. `open_model.hpp` turns four files
into a model that we can train:

- **`model.safetensors`**, the weights: 8 bytes with the length of a header, a JSON header
  with the name, type, shape and place of every tensor, then the raw numbers. They are
  stored in bf16, the upper half of a float32, so reading one is a shift by 16 bits.
- **`config.json`**, the sizes: 30 layers, d_model 576, 9 query heads that share 3 K/V heads,
  SwiGLU with 1,536 hidden units, tied embeddings. That is the LLaMA of
  [`../llama/`](../llama/) with other numbers. One detail: the published files pair number
  $i$ of a head with number $i + 32$ in RoPE, our code number $2i$ with $2i + 1$. So the
  columns of $W_q$ and $W_k$ change places when they are loaded.
- **`tokenizer.json`**, a byte-level BPE as in [`../tokenizer/`](../tokenizer/): 49,152
  tokens and 48,900 merges.
- **`tokenizer_config.json`**, the chat template.

We compared the result once with the reference implementation (`transformers` 4.57.6): the
token ids of all 456 prompts and chats are identical, and the logits of a 45-token chat
differ by at most 0.0003 (they lie between −32 and 41). One known difference: rare signs such as
½ or Ⅻ are cut differently, because our scanner knows only the decimal digits.

```
  134.5M params, vocab 49152
-> 44 tokens, loss on the last 6: 'The light is amber.<|im_end|>'
  before fine-tuning    train   0.0%/  0.0%  paraphrase   0.0%/  0.0%  unseen_fact   0.0%/  0.0%  out_of_scope   0.0%/  0.0%  unknown_place   0.0%/  0.0%
LoRA r=8 alpha=16 injected into 120 Linear layers (k_proj,o_proj,q_proj,v_proj): 921,600 trainable params = 0.69% of 134,515,008
  step   0 | masked loss 4.2374 ...  step 199 | masked loss 0.0605
  after LoRA SFT        train 100.0%/100.0%  paraphrase  67.5%/ 97.5%  unseen_fact   8.3%/ 95.8%  out_of_scope 100.0%/100.0%  unknown_place   8.3%/  8.3%
saved ONLY the adapters: finetuning/open_lora.bin (3.7 MB, vs 538 MB for the float32 model)
merged the saved adapters into the base weights: max |logit diff| = 0.0e+00
  merged model          train 100.0%/100.0%  paraphrase  67.5%/ 97.5%  unseen_fact   8.3%/ 95.8%  out_of_scope 100.0%/100.0%  unknown_place   8.3%/  8.3%
```

(exact / format per split; the output is shortened. The chat template adds SmolLM2's default
system prompt, so a chat is 44 tokens of which 6 are trained.) Before fine-tuning, the
instruct model answers questions about lighthouses it can't know with long, plausible text:
0% exact, 0% format. After 200 steps (~14 epochs, ~160 s on a laptop CPU), out-of-scope
refusal is 100% and the format is right 96–100% of the time (a refusal of an unknown
lighthouse apart). With `--steps 60` the format and the out-of-scope refusals were already
learned (100% / 100%), but only 37.5% of the training *facts*: behaviour first, facts
later, again. The pretrained model also generalizes refusals to unknown lighthouses a little
(8.3%), where our story-pretrained GPT never did.

The program then rebuilds the model from the pretrained weights and the adapter file alone
and gets the same logits, bit for bit. (A layer that keeps the two paths $x W_0$ and
$(x A) \thinspace B$ apart until the merge changes by float rounding: 1.5e-5 in `lora.cpp`.)

The rest is the code you already know: the loss mask starts where the generation prompt
ends, `LoRA::add` puts an adapter on every `q_proj`, `k_proj`, `v_proj` and `o_proj`, and
decoding is our own greedy loop with a KV cache, like `../transformer/generate.hpp`. One
trick matters with a vocabulary of 49,152: positions with mask 0 don't count, so their
logits are never computed.

**Hyperparameters that matter**, with typical starting points for 1B–70B models (they
vary by model and data; tune on a held-out set):

| Knob | Typical | Notes |
|------|---------|-------|
| learning rate | LoRA 1e-4–3e-4; full FT 1e-5–2e-5 | the most important knob; too high = forgetting and loss spikes |
| epochs | 1–3 (big data), more for tiny data | watch held-out loss; over-training memorizes and forgets |
| rank $r$, $\alpha$ | $r$ 8–64, $\alpha = r$ or $2r$ | higher r helps hard tasks (code, math), rarely format tasks |
| target modules | all linear layers (q,k,v,o, gate, up, down) | q,v only is cheaper and often enough for style |
| LoRA dropout | 0–0.1 | on the adapter input |
| batch / seq length | as large as memory allows; pack sequences | gradient accumulation for effective batch size |
| DPO $\beta$ | ~0.1 (0.01–0.5) | larger = closer to the reference |
| DPO lr | 5–10x below the SFT lr | DPO overfits fast (section 10) |

Run it yourself (the files are downloaded once, into `finetuning/data/`):

```bash
./run finetuning/finetune_open_model                                              # ~3.5 min on a laptop CPU
./run finetuning/finetune_open_model --steps 60
./run finetuning/finetune_open_model --model Qwen/Qwen2.5-0.5B-Instruct --steps 100
```

(The Qwen model is 988 MB and has 3.7 times as many weights. Its token ids and logits were
compared with the reference in the same way. Its training was only tried for 8 steps.)

## 13. Practical tips and debugging

- **Evaluate before you train.** Run the base model on your eval set first (here: 0%
  everywhere). Without a baseline you can't tell what the fine-tune bought.
- **Overfit a handful of chats first.** The masked loss should go to ~0 on 10 examples;
  if not, the mask, the template or the learning rate is wrong.
- **Print one rendered training example with its mask** (`domain_data.cpp` does) and
  one decoded batch. Most fine-tuning bugs are data bugs: the wrong template, the
  loss on the prompt, the end token missing from the target, truncation cutting off the
  answers.
- **EOS not learned → the model rambles** to the length limit (`max_new`). Check that the
  end-of-turn token is in the target and that generation stops on it (and on `eos_token_id`).
- **Template mismatch**: train and serve with the same chat template (`apply_chat_template`
  in Hugging Face's library), including the system prompt and the generation prompt. A
  model that "worked in training" and fails in production often sees a slightly different
  string.
- **Loss on prompt tokens**: the model learns to write questions, and short answers get
  a tiny share of the gradient. Mask them (or weight them down).
- **Overfitting tiny data**: training loss $\to 0$, held-out flat or worse. More epochs on
  80 chats memorize strings; paraphrase and held-out splits catch it.
- **Forgetting**: keep a slice of general data in the eval (and possibly in the training
  mix, section 8).
- **LoRA does nothing?** Check that $B$ actually changes (it starts at 0), that the
  optimizer received the adapter parameters (and only them: `n_trainable` should be a
  few %), that the adapters are not merged during training, and that $\alpha/r$ isn't tiny.
- **Merged model differs from the adapter model**: merging in bf16/fp16 loses precision;
  merge in float32 and cast after. Ours: 1.5e-5 logit difference in float32 (`lora.cpp`).
- **DPO**: watch $\log \pi(\text{chosen})$ as well as the margin; if it falls, lower lr, raise $\beta$,
  add the NLL term, or use fewer epochs. Turn dropout off. Check that the reference
  log-probs come from the SFT model, not the base.
- **Determinism**: fixed seeds make our runs reproduce to the last digit; on GPUs,
  non-deterministic kernels make that harder, so compare runs with several seeds.

## 14. From this folder to production / frontier labs (why this matters for an AI engineer)

Every open-model fine-tuning stack (HF TRL/PEFT, Axolotl, torchtune, Unsloth, OpenAI's
and Anthropic's fine-tuning APIs) runs the loop in this folder: render chats with a
template, mask the loss, train adapters or full weights, merge, evaluate, ship. Knowing
it line by line is what lets you debug it: a wrong mask, a template mismatch or a DPO
run whose margin looks great while generations collapse are each a one-line diagnosis
here and a lost week otherwise.

| | this folder | production |
|---|---|---|
| Base model | 822k-param char GPT, 3.9 KB story | 1B–70B open model (Llama, Qwen, Mistral, Gemma) |
| Data | 116 templated chats, 232 pairs | 1k–1M curated chats, synthetic data from a stronger model, human/AI preference labels |
| Tokens / template | 3 reserved characters | the tokenizer's special tokens and Jinja chat template |
| LoRA | our `LoRALinear` with a hand-written backward, and `LoRA` on our autograd engine | PEFT / torchtune / Unsloth, QLoRA with bitsandbytes NF4 |
| Memory | trivial | ZeRO/FSDP, gradient checkpointing, bf16, packing ([`../distributed/`](../distributed/)) |
| Preference tuning | DPO (+ NLL) on 232 static pairs | DPO/IPO/KTO on large datasets, online/iterative DPO, PPO/GRPO with reward models or verifiers |
| Evaluation | 4 held-out splits, refusal, forgetting | task evals + general benchmarks + safety/over-refusal + LLM-as-judge + A/B tests ([`../evals/`](../evals/)) |
| Serving | merge | merged weights, or many unmerged adapters on one base (multi-LoRA serving, [`../serving/`](../serving/)) |

What frontier labs care about here: post-training (SFT, RLHF, DPO, RL with verifiable
rewards) is where models get their behaviour, their refusals and much of their
reasoning; data quality and evaluation design dominate; and failure modes like reward
hacking, likelihood displacement, over-refusal and forgetting are found by people who
look at generations and metrics at the same time. For an AI engineer building domain
systems, the decision "prompt, retrieve or fine-tune?" (section 1), a clean eval set
before any training, and a LoRA fine-tune of an open model on your own data with your
own eval are the core skills.

## 15. Interview check

Answer each one out loud in under a minute:

1. When would you fine-tune instead of prompting or using RAG? When would you not?
2. Describe pretraining → SFT → preference tuning. What does each stage change?
3. What is a chat template? Name two bugs it causes in production.
4. Why mask the loss on prompt tokens? What goes wrong if the end-of-turn token is not
   in the target?
5. What is sequence packing, and what goes wrong with naive packing?
6. Estimate the GPU memory to fully fine-tune a 7B model with AdamW in mixed precision.
   Where does each of the 16 bytes per parameter go?
7. Write the LoRA forward pass with shapes. How many trainable parameters does a
   $4096 \times 4096$ matrix get at $r = 8$?
8. Why is $B$ initialized to zero and $A$ randomly? What if both were zero? Both random?
9. What does $\alpha/r$ do? What does rsLoRA change?
10. Derive the LoRA backward pass for $A$, $B$ and $x$. Why is no gradient for $W_0$ needed?
11. How do you merge a LoRA adapter, and what does it cost at inference before and after?
12. Which layers do you put LoRA on, and what did the LoRA and QLoRA papers find?
13. What does QLoRA quantize, what is NF4, and where do gradients flow?
14. What is DoRA in one sentence?
15. What is catastrophic forgetting, how do you measure it, and name three mitigations.
16. Explain the RLHF pipeline: reward model loss, the KL-regularized objective, why PPO.
17. Derive the DPO loss from the KL-regularized RLHF objective. Why does $Z(x)$ cancel?
18. What is the implicit reward in DPO? What does $\beta$ control?
19. DPO's training margin goes up but generations get worse. What is happening and how
    do you fix it?
20. How would you get a DPO reference model without a second copy of the weights?
21. Why can fine-tuning on new facts increase hallucinations?
22. How would you evaluate a domain fine-tune? Which splits and metrics?
23. What is the "superficial alignment hypothesis" (LIMA)?
24. Why does LoRA "learn less and forget less"? What does the singular value spectrum of
    a full fine-tune's $\Delta W$ look like?

## 16. Exercises

1. Drop `* s` in the `dB` line of `LoRALinear::backward` in `lora.hpp`, or change
   `dz * -beta` to `dz * beta` in `dpo_loss`, and watch `./run finetuning/gradient_check`
   print `FAIL` and exit with code 1. Restore it.
2. **Loss on the prompt.** In `render_with_mask` (`domain_data.hpp`), give the user part
   mask 1. Re-run `./run finetuning/finetune --no-check`: what happens to paraphrase
   accuracy, and what does the model generate after `<|user|>`?
3. **Forget the end token.** Give `<|end|>` mask 0. Format adherence should collapse;
   look at the answers (the "rambling" failure).
4. `./run finetuning/finetune --targets q,v --rank 4` (the original LoRA setting) vs the
   default: trainable parameters, accuracy, forgetting. Do the same with
   `./run finetuning/finetune_open_model --targets q_proj,v_proj --rank 4`, and compare
   `--steps 60` with `--steps 200`: which split needs the most steps?
5. Initialize $B$ randomly (std 0.02) instead of 0 in `LoRALinear`. Evaluate the model
   *before* training: is it still the base model? Compare the first SFT losses.
6. Implement rsLoRA (`scale = alpha / std::sqrt(r)`) and re-run the rank sweep in
   `make_figures.cpp`. Do high ranks behave differently?
7. Run with `--beta` 0.1, 0.5 and 2.0 (and `--nll 0` vs `--nll 1`). Plot out-of-scope
   refusal against over-refusal on paraphrases.
8. **On-policy DPO.** Sample 4 answers per training prompt from the SFT model at
   temperature 1, label each with exact match against the gold answer (a verifier),
   build (correct, incorrect) pairs, and run `train_dpo` on them. Compare with the
   static `prefs.jsonl`.
9. **Packing.** Pack several chats into one 128-character sequence, with positions
   restarting at each chat and a block-diagonal causal mask (pass a `mask` in the
   `AttentionOptions` of `attention()` in `../autograd/tensor.hpp`; PyTorch calls it
   `attn_mask`). Check that the loss equals the padded version.
10. **Train the new tokens.** In LoRA mode, make the three reserved rows of `wte` and
    `lm_head` trainable (after `backward()`, set the gradient of the other rows to 0). Does
    the loss on `<|end|>` drop? How many parameters does it add?
11. Add IPO ($\big(z/\beta - 1/(2\beta)\big)^2$-style squared loss on the log-ratio difference) or SimPO to
    `dpo_loss`, extend `gradient_check.cpp` to cover it, and compare with DPO + NLL.
12. **Toy QLoRA.** Quantize $W_0$ of every `LoRALinear` to 4 bits (per-block absmax, block
    64, 16 evenly spaced or normal-quantile levels), dequantize in `forward`, and train
    the adapters on top. How much accuracy do you lose? NF4 vs uniform levels?

## 17. Resources

- Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*.
- Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*.
- Liu et al. (2024), *DoRA: Weight-Decomposed Low-Rank Adaptation*.
- Kalajdzievski (2023), *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA* (rsLoRA).
- Aghajanyan, Zettlemoyer & Gupta (2020), *Intrinsic Dimensionality Explains the
  Effectiveness of Language Model Fine-Tuning*.
- Biderman et al. (2024), *LoRA Learns Less and Forgets Less*.
- Ouyang et al. (2022), *Training language models to follow instructions with human
  feedback* (InstructGPT).
- Christiano et al. (2017), *Deep Reinforcement Learning from Human Preferences*;
  Stiennon et al. (2020), *Learning to Summarize from Human Feedback*.
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*.
- Rafailov et al. (2023), *Direct Preference Optimization: Your Language Model is
  Secretly a Reward Model*.
- Azar et al. (2023), *A General Theoretical Paradigm to Understand Learning from Human
  Preferences* (IPO).
- Pang et al. (2024), *Iterative Reasoning Preference Optimization* (DPO + NLL).
- Pal et al. (2024), *Smaug: Fixing Failure Modes of Preference Optimisation with
  DPO-Positive*; Razin et al. (2024), *Unintentional Unalignment: Likelihood Displacement
  in Direct Preference Optimization*.
- Zhou et al. (2023), *LIMA: Less Is More for Alignment*.
- Kirkpatrick et al. (2017), *Overcoming catastrophic forgetting in neural networks* (EWC).
- Gekhman et al. (2024), *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?*
- Ovadia et al. (2023), *Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs*.
- Bradley & Terry (1952), *Rank Analysis of Incomplete Block Designs: I. The Method of
  Paired Comparisons*.
- Sebastian Raschka, *Practical Tips for Finetuning LLMs Using LoRA (Low-Rank
  Adaptation)* (Ahead of AI, 2023).
- Hugging Face documentation, *Chat Templates* (how `apply_chat_template` and the Jinja
  templates work).
- Nathan Lambert, *Reinforcement Learning from Human Feedback* (the RLHF book, rlhfbook.com).
