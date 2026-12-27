# Serving and monitoring: from a trained model to a monitored production endpoint

A hands-on guide to what happens after training: how an LLM inference server turns a
model into an endpoint that many users can hit at once, and how you keep it healthy.
Everything is built from scratch in standard C++, around the
mini-GPT of [`../transformer/`](../transformer/): batched generation (static and
continuous) over a paged KV cache, int8/int4 weight quantization, speculative decoding,
fast kernels for a model that does not fit in the CPU's caches,
a real HTTP server with streaming, backpressure, timeouts and Prometheus metrics, a load
tester with fault injection, and a monitor that turns the request logs into SLOs, a
failure-mode taxonomy, drift alerts and eval cases. No vLLM, TGI, web framework or
Prometheus client: you see every line.

> **Prerequisite:** [`../transformer/`](../transformer/) (the GPT we serve; its
> sections 10–11 on sampling, the KV cache and the cost of generation are the starting
> point here). [`../llama/`](../llama/) for grouped-query attention, which shrinks the
> KV cache (section 2), and [`../evals/`](../evals/) for the eval harness that the
> production failures exported here feed into (section 16). The code only depends on
> `../transformer/`.

<!-- maths -->
> **Maths for this module:** [Little's law](https://github.com/aman1117/math/blob/main/queueing/README.md#littles-law) (requests in the system) · [Why waiting explodes near full load](https://github.com/aman1117/math/blob/main/queueing/README.md#why-waiting-explodes-near-full-load) (why load must stay below 100%) · [Percentiles](https://github.com/aman1117/math/blob/main/statistics/README.md#percentiles) (p50 and p99) · [Remember instead of recompute](https://github.com/aman1117/math/blob/main/complexity/README.md#remember-instead-of-recompute) (the KV cache) · [Few bits: quantisation](https://github.com/aman1117/math/blob/main/numerics/README.md#few-bits-quantisation) (int8 weights) · [Geometric sums](https://github.com/aman1117/math/blob/main/sequences_sums/README.md#geometric-sums) (speculative decoding) · [Making any distribution from uniform numbers](https://github.com/aman1117/math/blob/main/randomness/README.md#making-any-distribution-from-uniform-numbers) (accept and reject) · [Kullback-Leibler divergence](https://github.com/aman1117/math/blob/main/information/README.md#kullback-leibler-divergence) (drift). [Every section, with the lessons that explain it](https://github.com/aman1117/math/blob/main/where_used/ml.md#serving).
<!-- /maths -->

## Files

| File | What it teaches |
|------|-----------------|
| `common.hpp` | The model we serve (`transformer/model.bin`, trained on demand if missing), its version (a hash of its weights), the char tokenizer that reports unseen characters, latency percentiles, cheap output-quality signals (repetition ratio, loop detection), and attention for one query that reads the KV cache in place. |
| `heldout.txt` | 1,392 characters of new sentences in the style of the training text, never trained on: the held-out set for quantization and speculative decoding. |
| `batching.hpp`, `batching.cpp` | **Static batching** (left padding + attention mask + per-sequence positions), a **paged KV cache** (blocks, block tables, free list, attention through the table), a **continuous batching** scheduler with admission, preemption and window slides; replays a Poisson trace and measures throughput, TTFT, TPOT, p50/p95/p99 and KV memory; measures this CPU's **roofline**. |
| `quantize.hpp`, `quantize.cpp` | int8 with one scale per tensor or per channel, int4 with one scale per group and two values per byte, and a `QLinear` layer that replaces the model's `Linear`; size, weight error, held-out bits/char, KL and top-1 agreement for fp32/fp16/int8/int4; the **outlier problem**; KV-cache quantization. |
| `speculative.hpp`, `speculative.cpp` | Speculative decoding with a tiny draft GPT (and an n-gram draft): $\gamma$ drafts, one target pass, the exact accept/reject rule and residual resampling; greedy equality, a chi-square test that the output distribution is the target's, acceptance rate and speed-up vs $\gamma$. |
| `kernels.hpp`, `kernels.cpp` | What makes a decode step fast when the weights must come from memory: a streaming product in float, bf16 and **int8 with 32-bit sums**, one fused loop instead of many passes, a KV cache that is allocated once, and decode throughput against batch size on a 53M-parameter model. |
| `server.hpp`, `server.cpp` | A real HTTP server from sockets and threads: `POST /v1/completions` (JSON or server-sent events over chunked encoding), `GET /health`, `GET /metrics` (Prometheus text format), strict validation, bounded queue + 429, per-request timeouts, a continuous-batching engine thread, canary routing, graceful shutdown, one JSON log line per request. `--quantize int8`. |
| `load_test.hpp`, `load_test.cpp` | An open-loop load generator with threads and fault injection (oversized and invalid requests, unseen characters, timeouts, slow uploads, disconnects, a burst, input drift, a canary rollout). It starts a server in the same process; `--url` tests one that is already running. |
| `monitor.hpp`, `monitor.cpp` | Production log analysis: SLIs, SLO error budget and multi-window burn rates, a **failure-mode taxonomy**, quality by model version (an exact test), **drift** (PSI, KL), alert rules, a markdown report and an **eval-case export** for `../evals/`. |
| `serving_check.cpp` | Every fast path vs a reference: static and continuous batching == one-at-a-time generation, attention through block tables == over a contiguous cache, quantization error bounds and packing, kernels, speculative sampling distribution, server schema over real HTTP, percentiles, histograms, PSI and the taxonomy on a synthetic log. ~1 s. |
| `serving_visual.cpp` | Step-by-step terminal walkthrough: one request from raw HTTP bytes to the log line (KV blocks filling up, decode steps, SSE frames), then continuous vs static batching of six requests with the KV block owners per step. |
| `make_figures.cpp` → `images/` | Draws every picture in this README from real computations and the load-test log (~60 s). |

### Suggested order

1. Read sections 1–3 (what serving optimizes, the inference arithmetic, prefill vs decode).
2. Run `./run serving/serving_visual` and press Enter to follow one request through
   the server, then watch six requests share the engine.
3. Read sections 4–5. Run `./run serving/batching` (~25 s) and read `batching.hpp`
   top to bottom: static batching, then the paged KV cache, then the scheduler.
4. Read section 6 and run `./run serving/quantize` (~2 s).
5. Read section 7 and run `./run serving/speculative` (~8 s).
6. Run `./run serving/serving_check`: every claim so far, checked in ~1 s.
7. Read sections 8–9. Start the server, `./run serving/server`, and talk to it with
   the `curl` commands it prints. Stop it with Ctrl+C (a graceful shutdown).
8. Read section 10 and run `./run serving/load_test` (~23 s).
9. Read sections 11–16 with `./run serving/monitor` and `serving/out/report.md` open.
10. Run `./run serving/kernels` (~10 s) and read sections 17–18.
11. Read sections 19–20, then answer the interview questions out loud and do the exercises.

To redraw the pictures: `./run serving/make_figures` (it runs the load test first if
`serving/out/requests.jsonl` doesn't exist).

Run everything from the repo root. `./run` builds the program first if needed. Logs,
reports and eval cases go to `serving/out/` (ignored by git).

---

## 1. What serving is: latency, throughput, cost

Training is one big batch job. Serving is the opposite: many small, independent requests
arrive at random times, each user waits for *their* answer, and the bill is per GPU-hour.
Three numbers matter, and they pull against each other.

| Metric | Definition | Who cares |
|---|---|---|
| **TTFT** (time to first token) | arrival → first generated token (queueing + prefill) | a chat user staring at an empty box |
| **TPOT** (time per output token, a.k.a. inter-token latency) | $(\text{last token time} - \text{first token time}) / (n - 1)$ for $n$ tokens | anyone reading a stream; must beat reading speed |
| **End-to-end latency** | arrival → last token $\approx \text{TTFT} + (n - 1) \cdot \text{TPOT}$ | API callers, agents chaining calls |
| **Throughput** | generated tokens per second across all users | whoever pays for the GPUs |
| **Goodput** | throughput of requests that *met* their latency SLO | the honest version of throughput |

(Why $n - 1$? 5 tokens have 4 gaps between them, like fence posts.)

**Cost** follows from throughput. Take a GPU that costs \$2 per hour (an assumption) and
decodes 140 tokens/s, one user at a time (section 2). In an hour that is
$140 \times 3{,}600 = 504{,}000$ tokens for \$2, so one million tokens cost $2 / 0.504 = 3.97$ dollars:

```math
\text{dollars per million tokens} = \frac{\text{GPU dollars per hour}}{\text{tokens/s} \times 3{,}600} \times 10^{6}
```

Batching it up to 2,500 tokens/s
brings that to \$0.22. Most of this folder is about getting from the first number to the
second without wrecking latency.

The model we serve is the mini-GPT from `../transformer/`: 107,776 parameters, two
layers, $d_{\text{model}} = 64$, a 32-character context window, a 44-character vocabulary,
trained on a 3.9 KB story. Its version string is a hash of its weights,
`gpt-a7427a5c`; every log line carries it. (If `transformer/model.bin` is missing,
`get_model()` in `common.hpp` trains the same model with the same seed in ~10 s and saves it as
`serving/model_cache.bin`: the same weights, the same hash.) It is tiny on purpose: every
mechanism below is the real one, and every check runs in seconds on a laptop.

![The life of a request](images/request_lifecycle.svg)

**What to look at:** the path of one request through `server.hpp`. A handler thread
parses and validates it, a bounded queue holds it (or answers 429), the engine thread
admits it into the running batch (allocating KV-cache blocks), prefills the prompt, then
generates one token per engine step, *sharing every step with the other running
requests*, and streams the tokens back. Every request ends as one JSON log line and a
few metric updates, which `monitor.cpp` analyzes later. The bottom bar is the median
request of the load test (section 10): ~0.47 ms of queue + prefill until the first token,
then 50 tokens at ~0.074 ms each, ~4.0 ms in total. Decode dominates.

## 2. Inference math: 2N FLOPs, the KV cache, memory bandwidth

**FLOPs.** A forward pass costs about $2N$ FLOPs per token for a model with $N$ weights (one
multiply and one add per weight, `../transformer/` section 11), plus attention's
$4 \cdot L \cdot t \cdot d$ for a context of $t$ tokens, $L$ layers and vectors of length $d$.
(Per layer: $t$ dot products of length $d$ for the scores, then a weighted sum of $t$ vectors
of length $d$. That is $2td$ multiply-adds, so $4td$ operations.) Our model:
$2 \times 107{,}776 \approx 0.22$ MFLOP per token. A 7B model: 14 GFLOP per token.

**The KV cache.** Generating token $t+1$ needs the keys and values of all $t$ earlier
tokens in every layer, so the server keeps them:

```math
\begin{aligned}
\text{KV bytes} &= 2\;(\text{K and V}) \cdot n_{\text{layer}} \cdot n_{\text{kv-heads}} \cdot d_{\text{head}} \cdot \text{tokens} \cdot \text{bytes per number} \\[4pt]
\text{ours (fp32):} \quad 2 \cdot 2 \cdot 4 \cdot 16 \cdot 4\text{ B} &= 1{,}024\text{ B per token} && \text{(32 KB for a full window)} \\
\text{LLaMA-2-7B (fp16):} \quad 2 \cdot 32 \cdot 32 \cdot 128 \cdot 2\text{ B} &= 0.5\text{ MiB per token} && \text{(2 GiB for 4,096 tokens)} \\
\text{LLaMA-2-70B, GQA:} \quad 2 \cdot 80 \cdot 8 \cdot 128 \cdot 2\text{ B} &= 0.31\text{ MiB per token} && \text{(MHA would be 2.5 MiB)}
\end{aligned}
```

For a big batch of long conversations the KV cache, not the weights, fills the GPU. That
is why grouped-query attention ([`../llama/`](../llama/): 8 KV heads shared by 64 query
heads in LLaMA-2-70B) and KV-cache quantization (section 6) matter so much for serving,
and why section 5 manages this memory like an operating system manages RAM.

**Memory bandwidth.** A decode step processes *one* new token per sequence but must read
*every* weight from memory. A 7B model in fp16 is 14 GB; an A100 reads 2 TB/s, so one
step takes at least 7 ms, i.e. at most ~140 tokens/s for a single user, while the
tensor cores (312 TFLOP/s) sit at about 0.6% utilization (14 GFLOP in 7 ms = 2 TFLOP/s).
The fix is to make one read of the weights serve many tokens: batching.

**Arithmetic intensity** is FLOPs per byte moved. For one weight matrix $W$ ($d \times d$) in
fp16 applied to $b$ token vectors $x$ ($b \times d$):

```math
\begin{aligned}
\text{FLOPs} &= 2 \cdot b \cdot d^2 \\
\text{bytes} &\approx \underbrace{2 \cdot d^2}_{\text{read } W} + \underbrace{4 \cdot b \cdot d}_{\text{read } x\text{, write } y} \\
\text{intensity} &\approx \frac{2bd^2}{2d^2} = b && (\text{for } b \ll d)
\end{aligned}
```

With 4-byte floats the same step moves twice the bytes, so its intensity is $b / 2$.

**The roofline.** A step needs $\text{FLOPs} / F$ seconds of arithmetic on a machine with peak speed $F$
(FLOP/s), and $\text{bytes} / M$ seconds of reading with memory bandwidth $M$ (bytes/s). It cannot be
faster than the slower of the two, so its speed has a roof (Williams et al. 2009):

```math
\text{time} \ge \max\left(\frac{\text{FLOPs}}{F}, \frac{\text{bytes}}{M}\right)
\qquad\text{so}\qquad
\text{FLOP/s} \le \min\left(F,\; M \cdot \text{intensity}\right)
```

Both limits are equal when the intensity is $F / M$, the *ridge point*. Below it the step is
**memory-bound**: it waits for the weights. Above it, it is **compute-bound**.
For an A100, $312 \times 10^{12} / (2 \times 10^{12}) = 156$: decode steps with fewer than ~156 tokens in
the batch are memory-bound, and adding sequences to the batch is nearly free.

![Roofline](images/roofline.svg)

**What to look at:** left, the roofline sketch for a 7B model on an A100: a decode step at
batch 1 has intensity ~1 and reaches ~2 TFLOP/s; batch 64 reaches ~128; a 2,048-token prefill
sits on the flat compute roof. Right, *measured* on this CPU by `batching.cpp` ($y = x W$ with
a 64 MB float matrix): all cores together read ~226 GB/s, the best matrix product does ~792
GFLOP/s, so the ridge is at ~3.5 FLOPs/byte, about 7 rows. Blue: one pass over $W$, as in
section 17. One row takes ~0.30 ms, and that is the time to read 64 MB: the first point lies on
the roof, and no trick makes a decode step at batch 1 faster. Four rows do 4 times the work in
only ~1.2 times the time: memory-bound, so the extra rows are nearly free. From about 8 rows on
the arithmetic decides. Orange: our general matrix product (`matmul` of `common/nd.cpp`). For 2
to 16 rows it needs ~6–7 ms *whatever* $b$ *is*. That looks like a memory limit but is not one:
it reads the matrix at only ~10 GB/s, far below the roof. It is a *fixed cost per call*: the
function first copies $W$ into small blocks, which pays only if many rows use the copy. GPU
libraries ship special small-batch kernels for decode for exactly this reason.

## 3. Prefill vs decode, TTFT and TPOT

Every request has two phases with opposite costs (`../transformer/generate.hpp` already
has both):

```
PREFILL   the whole prompt (P tokens) in ONE forward pass; fills the KV cache
          intensity ~ P: compute-bound; determines TTFT
DECODE    one token per forward pass, reading the whole cache and all weights
          intensity ~ batch size: memory-bound; determines TPOT
```

Measured by `batching.cpp` on the mini-GPT (float):

| | time | tokens/s |
|---|---|---|
| prefill, 32 tokens in one pass | ~0.18 ms | ~180,000 |
| decode, batch 1 | ~0.017 ms/step | ~60,000 |
| decode, batch 16 | ~0.11 ms/step | ~150,000 |
| decode, batch 64 | ~0.36 ms/step | ~175,000 |

Prefill processes ~3.0× more tokens per second than decoding a single sequence. Batching helps,
but not much here: 16 tokens per step take ~6× the time of one. From batch 4 on a step takes
about $0.025 + 0.0053 \cdot b$ ms: a fixed cost that the whole batch shares, plus a cost for
each token. Per token that is $0.025/b + 0.0053$, so the shared part soon matters little.

Honest caveat: our 431 KB of weights fit in the CPU's cache, so reading them costs almost
nothing, and there is little to share. On a real model the fixed cost is the reading of all the
weights from memory, by far the largest part of a step, and batching gains much more: section
17 measures a 53M-parameter model where the weights really must be streamed from memory.

Two consequences shape every serving system:

- **TTFT and TPOT fight.** A long prefill admitted into the running batch stalls every
  decoding user for one step (a TPOT spike). *Chunked prefill* (section 8) splits it.
- **$\text{Latency} = \text{TTFT} + (n - 1) \cdot \text{TPOT}$**, and for typical chat lengths the decode part
  dominates (~3.6 ms of decoding against ~0.47 ms TTFT in our load test).

## 4. Batching: static, dynamic, continuous

**Static batching** runs $B$ requests through the model together. Prompts have different
lengths, so they are padded to a rectangle, and three things must be right or the
batched answer silently differs from the single one:

```
            column:   0  1  2  3  4
row 0 "The"           ·  ·  T  h  e      real: 0 0 1 1 1    positions: 0 0 0 1 2
row 1 "The k"         T  h  e  ␣  k      real: 1 1 1 1 1    positions: 0 1 2 3 4

LEFT padding:  every prompt's last token is in the last column -> next logits = last column
MASK:          query i sees key j  iff  j <= i (causal) AND j is real (not a pad)
POSITIONS:     each row counts from 0 at its own first real token, not at column 0
```

```cpp
// batching.hpp, padded_prefill(): B prompts, W = the longest one
for (i64 b = 0; b < B; ++b) {
    const i64 pads = W - cache.length[b];
    for (i64 j = pads; j < W; ++j) tokens[b * W + j] = prompts[b][j - pads], positions[b * W + j] = j - pads;
    for (i64 i = 0; i < W; ++i)
        for (i64 j = 0; j <= i; ++j) mask(b, i, j) = j >= pads || j == i;
}
```

(The `j == i`: a pad query sees only itself, so its softmax row is never all `-inf`; its output is
garbage that no real token reads.) Decoding then appends one column per step for all
rows. One more subtlety: our model only knows positions 0..31, so when a row's window is
full it must re-prefill its last 16 tokens exactly when `generate.hpp` would;
`refill_rows` does that for some rows of the rectangle while the others keep going.
`serving_check.cpp` proves the result equal to one-at-a-time `generate.hpp`, greedy and with
per-request seeds, prompts of 1–20 tokens, windows sliding.

The problem with static batching: **the batch runs until its longest request is done.**
Finished rows keep burning compute, and new arrivals wait for the whole batch.
**Dynamic batching** (wait up to a few ms to fill a batch) helps the start, not the end.

**Continuous batching** (iteration-level scheduling, Orca, Yu et al. 2022) re-forms the
batch at *every* decode step: finished requests leave, waiting ones join immediately.
The trick that makes it work is Orca's *selective batching*: every Linear, LayerNorm and
MLP sees all the new tokens of all requests as one $(B, C)$ matrix (the weights are read
once), and only attention is per sequence, because each has its own cache length.

```cpp
// batching.hpp, ContinuousBatcher::decode(): one engine step for B requests
Array<R> x = embed(model, tokens, positions).reshape({B, 1, model.config.d_model});  // one new token each
for (std::size_t i = 0; i < model.blocks.size(); ++i) {
    ...
    a.project(blk.ln_1.forward(x));                       // batched: q, k, v (B, nh, 1, hs)
    kv.write_tokens(l, seqs, positions, a.k, a.v);        // into each request's own blocks
    const Array<R> y = kv.attend(l, seqs, a.q, a.scale);  // per request, through the block tables
    x += a.c_proj->forward(y);                            // batched
    x += blk.mlp.forward(blk.ln_2.forward(x));            // batched
}
```

`batching.cpp` replays the same trace through both policies on the real model: 300
requests at 1,000 req/s, prompts of 4–32 characters, outputs of 5–160
tokens (mean 48), at most 16 in a batch.

- *Poisson arrivals*: people arrive independently of each other, so the gaps are random:
  1 ms on average, often much shorter, sometimes 5 ms (an exponential distribution).
- *Log-normal lengths*: the logarithm of the output length follows a bell curve. Half of the
  outputs are shorter than about 40 tokens, a few are longer than 100.
- *p95* (95th percentile): 95 of 100 requests were faster, 5 were slower. p50 is the median.

Compute time is real (every engine step is timed, on one core); waiting for the next arrival is simulated.

| | tokens/s | TTFT p50 / p99 | TPOT p50 | latency p50 / p95 / p99 |
|---|---|---|---|---|
| static | ~27,400 | ~110 / 180 ms | ~0.19 ms | ~130 / 190 / 200 ms |
| continuous | ~41,500 | ~0.22 / 0.64 ms | ~0.075 ms | ~3.3 / 13 / 20 ms |

Static batching cannot keep up with this load: requests come in while a batch runs, they wait
until its longest request is done, and the queue grows. Continuous batching keeps up: its
median TTFT is ~500× lower and its p99 latency ~10× lower, because nobody waits for someone
else's long answer.

Now saturate the server (the same 300 requests at
10,000 req/s: almost all of them are waiting at once) and sweep the batch size:

| max batch | static tokens/s | continuous tokens/s | static TPOT p50 | continuous TPOT p50 |
|---|---|---|---|---|
| 1 | ~39,500 | ~39,000 | ~0.023 ms | ~0.024 ms |
| 4 | ~30,400 | ~49,500 | ~0.069 ms | ~0.076 ms |
| 16 | ~27,600 | ~67,000 | ~0.20 ms | ~0.22 ms |
| 64 | ~24,600 | ~71,900 | ~0.71 ms | ~0.80 ms |

With continuous batching a bigger batch gives more tokens/s, and every single user waits longer
per token. With static batching a bigger batch gives *fewer* tokens/s here. Two numbers from
the table and the trace explain it. At batch 16 a step takes ~0.20 ms for 16 slots, so a slot
costs ~12 µs, against ~23 µs per token at batch 1: a gain of 1.9×. But the longest of 16
outputs has 129 tokens on average and the mean is 48.4, so only $48.4 / 129 = 37.5$% of the slots do
useful work. $1.9 \times 0.375 = 0.71$, and the table says the same: 0.70 times the tokens/s of batch 1.
The waste is larger than the gain.

Why is the gain so small? Our tiny model fits in the CPU's cache, so a batch has little to
share (section 3). On a GPU, where 16 tokens cost about as much as one, even static batching
would gain about $16 \times 0.375 = 6$ times, and continuous batching up to 16 times.

![Static vs continuous batching](images/batching_gantt.svg)

**What to look at:** thirty requests of a real replay, one row each (grey: waiting, colour:
generating, hatched: finished but stuck in its batch). Static batching (top) forms batches of
up to 4, and everybody in a batch waits for its longest member, while the next requests queue
behind the whole batch. Continuous batching (bottom) starts each request as soon as a slot is
free. In this figure's run: median latency 7.8 → 2.6 ms, p99 13.1 → 6.2 ms.

![Throughput vs latency](images/throughput_latency.svg)

**What to look at:** left, the batch-size knob of the saturated replay. Continuous batching
(green): bigger batches give more tokens/s *in total* but make every step slower (more time per
token for each user). That is the fundamental serving trade-off; you pick the largest batch
whose TPOT still meets the SLO. Static batching (red) is left of the green line everywhere
above batch 1: at the same waiting time per token it always gives fewer tokens/s. (The step
back at batch 2 is the fixed cost of section 2: the matrix product copies the weights first,
and two rows are too few to pay for that.) Right, a model of 53M parameters (section 17) whose
weights must come from memory: 4 times the batch costs only ~1.5× the time, so batching pays
much more than on the tiny model, until the arithmetic takes over.

## 5. PagedAttention: the KV cache as virtual memory

How do you store the KV cache of requests whose final length you don't know? Reserving
`prompt + max_tokens` contiguous slots per request wastes the unused tail, and
fragments memory as requests come and go. vLLM's **PagedAttention** (Kwon et al. 2023)
borrows the operating system's answer, paging:

```
pool:        K, V arrays of shape (n_layer, num_blocks, block_size, n_head, head_size)
free list:   ids of unused blocks
block table: per sequence, the physical block of each logical block
             token at position p  ->  block table[p / block_size], slot p % block_size

request "The keeper was ..." (block_size 4):  table [7, 8, 9, 10, 11]
  #7 [T h e ␣]  #8 [k e e p]  #9 [e r ␣ w]  #10 [a s ␣ o]  #11 [l d · ·]
```

(`/` is integer division: position 13 is in block $13 / 4 = 3$, slot 1.)
A new block is taken from the free list only when a sequence crosses a block boundary,
and all of a sequence's blocks go back the moment it finishes. The only waste is the
unfilled tail of each sequence's last block (internal fragmentation, < one block per
sequence). That last block holds 1 to $s$ tokens, each equally likely, so on average
$(s - 1) / 2$ slots are empty: 3.5 per sequence for blocks of $s = 8$.
The attention kernel reads K and V *through* the table (`PagedKVCache::attend`): nothing is
copied. `serving_check.cpp` checks that the result equals attention over one
contiguous cache, bit for bit, even with scattered physical blocks.

When the pool runs dry mid-generation, the scheduler **preempts** the most recently
admitted request: frees its blocks and re-queues it at the front; later it is re-admitted
by recomputing its cache from its tokens (vLLM's "recompute" policy; the alternative is
swapping blocks to CPU memory). Admission keeps a watermark of one free block per running
request so a newcomer isn't preempted again at once (thrashing). The same block tables
enable **prefix sharing**: requests with the same system prompt can point at the same
physical blocks (reference counts, copy-on-write), the basis of prefix caching (section 8).

![KV paging](images/kv_paging.svg)

**What to look at:** left, KV memory over the replayed trace. Static batching reserves a
rectangle (batch × longest prompt + longest output) for the whole batch duration (red); the
paged cache (blue) tracks the tokens actually cached (dotted) closely. Middle, the 64 physical
blocks at the busiest moment: 15 requests' blocks interleaved anywhere in the pool, which is
fine because the table, not adjacency, defines a sequence. Right, the time-averaged waste:
paged with blocks of 1, 2, 4, 8, 16, 32 tokens wastes 0%, 2%, 6%, 12%, 23% and 29%; contiguous
max-length reservation 29%; static rectangles 72%. `batching.cpp` reports the same thing as
utilization: static ~28% (~134 tokens used of ~477 reserved on average), continuous + paged
~88% (~95 of ~108). Honest caveat: our context is only 32 tokens, which caps how much a
contiguous reservation can waste (29%). With real context limits of thousands of tokens it is
much worse: Kwon et al. measured that existing systems used only 20.4–38.2% of their KV memory
for actual tokens; paging is what lets vLLM reach 2–4× the throughput of earlier systems at the
same latency (Kwon et al. 2023).

Block size is a trade-off: small blocks waste less, but the block tables grow and every
attention step reads more, smaller pieces. vLLM defaults to 16 tokens.

## 6. Quantization

Decode is memory-bound, so **bytes per weight is speed**. Store weights in 8 or 4 bits
instead of 32 (or 16), turn them back into floats inside the matrix product, and each step moves 4–8× fewer
bytes.

An example with 4 bits: we use the whole numbers from −7 to 7. The weights
$(0.5, -0.2, 0.01)$ get the scale $s = 0.5 / 7 = 0.071$ (their largest size becomes 7).
Divide by $s$ and round: $q = (7, -3, 0)$. Multiply by $s$ to come back: $(0.5, -0.214, 0)$.
Every error is below $s / 2 = 0.036$.

The variants differ in how many weights share one scale. Our `Linear` stores $W$ as
$(n_{\text{in}}, n_{\text{out}})$; an output channel is a column.

```math
\begin{aligned}
&\text{int8 absmax per tensor:} && s = \frac{\max \lvert W \rvert}{127}, \quad q = \mathrm{round}(W / s) \in [-127, 127] \\
&\text{int8 absmax per channel:} && s_j = \frac{\max_i \lvert W_{ij} \rvert}{127} \quad \text{(one scale per output column)} \\
&\text{int4 group-wise:} && \text{each group of } g \text{ consecutive inputs of a column } (g = 32 \text{ or } 64)\text{:} \\
& && s = \frac{\max \lvert W_{\text{group}} \rvert}{7}, \quad q \in [-7, 7], \quad \text{two values per byte} \\
&\text{dequantize:} && \hat{W} = q \cdot s, \quad \lvert W - \hat{W} \rvert \le s / 2 \text{ elementwise (rounding)} \\
&\text{on-the-fly matmul:} && y_j = s_j \cdot \sum_i x_i q_{ij} \quad \text{(the scale leaves the sum)}
\end{aligned}
```

```
int4 packing:             byte = (q[2i] & 0xF) | (q[2i+1] << 4); unpack, then sign-extend
                          with (n ^ 8) - 8:   [-8, 7, -1, 0, 3, -5] -> 0x78 0x0f 0xb3
```

(4 bits count from 0 to 15, and 8 to 15 stand for −8 to −1. `^ 8` flips the highest bit: 13,
which is 1101 in binary, becomes 0101 = 5, and 5 − 8 = −3. With our scale the code −8 stays unused.)

The $s / 2$ bound and the exact pack/unpack round-trip (all 256 nibble pairs) are checked
in `serving_check.cpp`. `QLinear` derives from the model's `Linear`, so `quantize_model()` can put
it in the place of every Linear. The weight matrices hold 101,120 of the 107,776 parameters (94%);
embeddings, LayerNorms and biases stay
in fp32. Measured by `quantize.cpp`:

| variant | size | × smaller | mean $\lvert \Delta W \rvert$ | held-out bits/char | loss on train text | top-1 = fp32 | KL vs fp32 |
|---|---|---|---|---|---|---|---|
| fp32 | 431,104 B | 1.00 | 0 | 4.0743 | 0.2360 | 100.0% | 0 |
| fp16 | 228,864 B | 1.88 | 0.000009 | 4.0744 | 0.2360 | 100.0% | 0.00000 |
| int8 per-tensor | 127,780 B | 3.37 | 0.000709 | 4.0734 | 0.2366 | 98.5% | 0.00186 |
| int8 per-channel | 132,528 B | 3.25 | 0.000370 | 4.0760 | 0.2362 | 99.1% | 0.00044 |
| int4 per-channel | 81,968 B | 5.26 | 0.006715 | 4.1214 | 0.2727 | 89.2% | 0.12314 |
| int4 group 64 | 83,504 B | 5.16 | 0.006278 | 4.0949 | 0.2708 | 89.5% | 0.12192 |
| int4 group 32 | 89,824 B | 4.80 | 0.005519 | 4.0409 | 0.2673 | 89.6% | 0.09559 |

The last two columns compare each variant with the fp32 model on the held-out text. *Top-1* is how
often both find the same next character most likely. *KL* is the average of $\ln(p / q)$, weighted
by fp32's probabilities $p$ against the variant's $q$. It is 0 if both models give the same
probabilities; $(0.5, 0.5)$ against $(0.6, 0.4)$ gives 0.02.

**Honest caveat about the held-out column.** Int4 with groups of 32 makes held-out bits/char *better*
(4.041 vs 4.074). That is not a free lunch: our model memorized its 3.9 KB story (loss
0.24 on it vs 2.82 nats on new text). On new text it is often wrong and too sure of itself,
so a little noise in the weights can help by luck; the other two int4 variants got worse
(4.121 and 4.095). The columns that measure what
quantization does to *this model's function* tell the real story: on the text it knows,
int4 raises the loss by 0.031–0.037, and it changes the most likely next character at
10–11% of held-out positions, while int8 changes 0.9–1.5%. In practice you always compare a
quantized model with its own fp16 version on agreement and downstream evals, not only
perplexity. Smaller groups help int4 (group 32 beats per-channel: KL 0.096 vs 0.123), at
the cost of more scales (89,824 vs 81,968 bytes).

**The outlier problem.** LLM activations have a few feature dimensions with values 20–100×
larger than the rest (Dettmers et al. 2022), and weights have outliers too. A single big
value sets the absmax scale for everything that shares it. `quantize.cpp` makes
one: it scales output column 5 of $W_v$ in layer 0 by 50 and divides row 5 of $W_o$ by
50, so the model computes *exactly the same function* (attention is linear in $v$), but
`c_attn` now has an outlier column.

| scheme | other weights of the matrix rounded to 0 | their mean relative error | top-1 = fp32 (without → with outlier) |
|---|---|---|---|
| int8 per-tensor | 40.1% | 30.0% | 98.5% → 83.1% |
| int8 per-channel | 0.9% | 0.7% | 99.1% → 98.1% |
| int4 group 32 | 15.7% | 11.3% | 89.6% → 87.5% |

Per-tensor int8 collapses because its one scale is now 17× too coarse for every other
weight. (Why 17 and not 50? The scale is the largest weight of the whole matrix ÷ 127. That was
0.457, in another column; the largest weight of column 5 was 0.158. After the change it is
$50 \times 0.158 = 7.9$, and $7.9 / 0.457 = 17.3$.)
Per-channel and group scales are local, so only the outlier's own column or
group pays. (The small drop of per-channel int8 is the *activation* side: the scaled-up
$v_5$ makes the next layer's rounding error in row 5 count 50× more.) The real methods:

- **LLM.int8()** (Dettmers et al. 2022): int8 per-row/column, but the few outlier
  feature dimensions are computed in fp16 (mixed-precision decomposition).
- **SmoothQuant** (Xiao et al. 2022): divide activation outlier channels by $s$ and
  multiply the matching weight rows by $s$ (our transform, used on purpose) to make both
  easy to quantize to int8 (W8A8).
- **GPTQ** (Frantar et al. 2022): quantize weights one column at a time and update the
  remaining columns to compensate the error, using second-order (Hessian) information
  from calibration data; int4/int3 with little loss. (*Second-order*: near a minimum the loss
  rises like a parabola, $\frac{1}{2} h \cdot \Delta w^2$. The curvature $h$ says for which weights an
  error is expensive.)
- **AWQ** (Lin et al. 2023): protect the ~1% of *salient* weight channels (those that see
  large activations) by scaling them before group-wise int4 quantization.

**KV-cache quantization.** For long contexts and big batches the cache, not the weights,
dominates memory. Quantizing every K and V vector per (token, head) with absmax:

| KV cache | bytes/token | held-out loss |
|---|---|---|
| fp32 | 1,024 | 2.8241 |
| int8 | 320 | 2.8242 (+0.0001) |
| int4 | 192 | 2.8442 (+0.0201) |

(Why 320 and not $1{,}024 / 4 = 256$? Each of the $2 \times 2 \times 4 = 16$ vectors per token (2 layers, K
and V, 4 heads) also needs its scale: 16 one-byte numbers plus a 4-byte scale make 20 bytes,
and $16 \times 20 = 320$. With 4 bits: $16 \times (8 + 4) = 192$.)

**Speed caveat.** `QLinear` makes our decode step *slower*: ~0.021 ms in fp32,
~0.026 ms in int8, ~0.13 ms in int4. It writes a whole float matrix to memory before it multiplies,
so it moves *more* bytes than fp32, not fewer. The speed comes from kernels that read the small weights and
widen them inside the CPU's registers (bitsandbytes, GPTQ/AWQ/Marlin kernels, llama.cpp); section 17
builds such kernels. Quantization buys memory first, speed
only with the right kernels on memory-bound hardware.

![Quantization](images/quantization.svg)

**What to look at:** left, the sizes (the fp32 embeddings and LayerNorms put a floor
under the compression: 3.3× for int8, 5.3× for int4 instead of 4× and 8×). Middle, the
quality cost: int8 is nearly free, int4 is not, and group-wise int4 is the best int4.
Right, the outlier: per-tensor int8 goes from 1.5% to 16.9% of next-char predictions
changed, because 40% of the matrix's other weights round to zero.

## 7. Speculative decoding

When decode is memory-bound, scoring $\gamma + 1$ tokens in one forward pass costs about the same as
scoring one: the weights are read once either way. So let
a small, cheap **draft** model guess $\gamma$ tokens, and let the big **target** model check all
of them in one pass (Leviathan et al. 2023; Chen et al. 2023):

```math
\begin{aligned}
&1.\ \text{draft:} && x_1, \dots, x_\gamma \text{ with } x_i \sim q_i = q(\cdot \mid \text{context}, x_{\lt i}) && \gamma \text{ cheap steps} \\
&2.\ \text{target:} && \text{ONE forward over } [\text{last token}, x_1, \dots, x_\gamma] \to p_1, \dots, p_{\gamma+1} && \text{one pass} \\
&3.\ \text{for } i = 1, \dots, \gamma\text{:} && \text{accept } x_i \text{ with probability } \min\left(1, \frac{p_i(x_i)}{q_i(x_i)}\right) \\
& && \text{on the first rejection: sample from the residual } \mathrm{norm}\big(\max(0, p_i - q_i)\big) \text{ and stop} \\
& && \text{if all } \gamma \text{ accepted: sample a bonus token from } p_{\gamma+1} \\
&4. && \text{roll both KV caches back to the accepted tokens}
\end{aligned}
```

($\mathrm{norm}$ divides by the sum, so that the numbers are probabilities again.)

**Why the output is distributed exactly as the target's.** First a small example with two
possible tokens. The target wants $p = (0.6, 0.4)$, the draft has $q = (0.8, 0.2)$.

- The draft says token 1 in 80% of the cases, and it is accepted with probability
  $0.6 / 0.8 = 0.75$. So token 1 comes out with probability
  $0.8 \times 0.75 = 0.6$, as the target wants.
- In another $0.8 \times 0.25 = 20$% of the cases token 1 is proposed but rejected. The residual is
  $\max(0, p - q) = (0, 0.2)$, so the answer is then always token 2.
- The draft itself says token 2 in 20% of the cases, and it is always accepted ($0.4 > 0.2$).
  Together token 2 comes out in 20% + 20% = 40% of the cases, as the target wants.

In general, for one position,
$P(\text{output} = x) = q(x) \cdot \min\big(1, p(x)/q(x)\big) + P(\text{reject}) \cdot \mathrm{residual}(x)$.
The first term is $\min(p(x), q(x))$. The rejection probability is
$1 - \sum_y \min(p(y), q(y))$, and the residual is
$\big(p(x) - \min(p(x), q(x))\big) / \big(1 - \sum_y \min(p(y), q(y))\big)$, so the second term
is $p(x) - \min(p(x), q(x))$. They add up to $p(x)$. Each accepted token is therefore a genuine
sample from the target, whatever the draft is; a bad draft only lowers the acceptance rate
$\alpha = \sum \min(p, q) = 1 - \mathrm{TV}(p, q)$. (TV, the *total variation* distance, is
half of $\sum \lvert p - q \rvert$. In the example it is $(0.2 + 0.2) / 2 = 0.2$, so 80% of the
drafts are accepted.)

**How many tokens per round?** One token for sure, a second one if the first draft is accepted
(probability $\alpha$), a third one if the second is accepted too ($\alpha^2$), and so on. If every tested
draft is accepted independently with probability $\alpha$, one round gives on average

```math
1 + \alpha + \alpha^2 + \dots + \alpha^\gamma = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} \text{ tokens}
```

For $\alpha = 0.8$ and $\gamma = 3$: $1 + 0.8 + 0.64 + 0.51 = 2.95$.

Our model's window adds one rule: never draft across a window slide
($\gamma_{\text{eff}} = \min(\gamma, \text{room left}){}$), so the target computes exactly the
conditionals `generate.hpp` would. `speculative.cpp` measures:

- **The rule** (10 possible tokens, random $p$ and $q$, 200,000 draws): accept rate 0.5134 vs
  theory $\sum \min(p, q) = 0.5139$; output vs $p$: TV 0.0038, $\chi^2 = 21.5 < 27.9$. A *naive*
  rule (keep the draft if $p(x) \ge q(x)$, else sample again from $p$) gives TV 0.1269,
  $\chi^2 = 17{,}454$: biased.
- **Greedy** speculative decoding == greedy target decoding, token for token, for 300
  tokens in double precision.
- **The distribution, end to end:** 20,000 runs of 3 characters after `"The "` at
  temperature 1 with $\gamma = 3$, vs the target's exact probabilities: TV 0.0108 / 0.0113 / 0.0116,
  $\chi^2$ 30.8 / 23.1 / 21.9 against critical values 52.6 / 43.8 / 49.7. 29,132 of 46,251 drafted
  tokens were accepted. (The exact probability of the 2nd character needs all 44 possible first ones:
  $P(x_2) = \sum_{x_1} P(x_1) \cdot P(x_2 \mid x_1)$. The 3rd needs all $44^2$ beginnings.)

(How to read $\chi^2 = \sum (\text{seen} - \text{expected})^2 / \text{expected}$: with 10
possible tokens, luck alone gives about 9 on average, because there are 9 *degrees of freedom*:
the last count is fixed by the total. Luck gives more than 27.9, the *critical value*, only
once in 1,000 experiments.)

| draft | cost per step | $\gamma$ | $\alpha$ = accepted ÷ tested | accepted ÷ proposed | tokens per round (formula) | tokens per target pass | speed-up |
|---|---|---|---|---|---|---|---|
| GPT, 1 layer, $d = 32$ (16,608 params, ~2 s to train) | ~0.0059 ms (~0.3× target) | 1 | 0.770 | 0.770 | 1.73 (1.77) | 1.57 | ~0.7× |
| | | 3 | 0.755 | 0.590 | 2.58 (2.76) | 2.24 | ~0.7× |
| | | 8 | 0.718 | 0.315 | 3.00 (3.37) | 2.54 | ~0.5× |
| 6-gram counts of the training text | ~0.0002 ms (~0.01×) | 1 | 0.793 | 0.793 | 1.75 (1.79) | 1.59 | ~0.8× |
| | | 4 | 0.807 | 0.607 | 3.13 (3.41) | 2.64 | ~1.1× |
| | | 6 | 0.819 | 0.559 | 3.74 (4.16) | 3.06 | ~1.0× |

(Temperature 0.8.) Two ratios are easy to confuse. $\alpha$ counts only the drafts that were *tested*, and it
hardly depends on $\gamma$. The share of all *proposed* drafts that is kept must fall as $\gamma$ grows,
because everything after the first rejection is thrown away untested. The measured tokens per
round are a little below the formula because our 32-token window cuts some drafts short.
"Tokens per target pass" also counts the prefill passes, which bring only one token.

**Is it faster?** Count everything in plain decode steps of the target:

```math
\text{speed-up} \approx \frac{\text{tokens per round}}{\text{cost of one checking pass} + \gamma \cdot \text{cost of one draft step}}
```

Our checking pass over 5 tokens costs ~2.8 plain steps, not ~1. With the 6-gram draft and $\gamma = 4$
that gives $3.13 / (2.8 + 4 \cdot 0.01) = 1.1$. With the GPT draft it gives
$2.78 / (2.8 + 4 \cdot 0.3) = 0.7$: *slower* than no draft at all.
The reason is that our tiny target sits in the CPU's cache. There is no slow memory
read to share, so more tokens in a pass simply mean more arithmetic.
Section 17 has a model of 53M parameters that must be read from memory. There a step for 4 tokens costs only
~1.4 times a step for one, and the 6-gram draft with $\gamma = 3$ (4 tokens per pass, 2.70 tokens
per round) would be about $2.70 / 1.4 = 1.9$ times faster. On a GPU
a pass over a few tokens costs about one step, and a 1B draft for a 70B target costs a few percent
of it: there 2–3× speed-ups are typical.

The n-gram draft, which is nearly free, is also a real technique ("prompt lookup" decoding drafts from
n-grams of the prompt). Other draft designs: extra decoding heads on the target itself
(Medusa, Cai et al. 2024; EAGLE, Li et al. 2024).

![Speculative decoding](images/speculative.svg)

**What to look at:** top left, a tested draft passes with the same chance at every $\gamma$
(solid lines), while the kept share of all drafts falls (dashed): everything after the first
rejection is thrown away. Top right, tokens per round: a little below
$1 + \alpha + \dots + \alpha^\gamma$ (dotted). Bottom left, the speed: the GPT draft never pays
on our tiny target, and the 6-gram draft only just breaks even. Bottom right, the 2nd generated
character after `"The "`: the target's exact probabilities and 20,000 speculative runs show the
same distribution.

## 8. Other tricks: prefix caching, chunked prefill, FlashAttention, parallelism

Each of these is a paragraph here and a big engineering project in a real server.

- **Prefix caching.** Many requests share a long prefix (a system prompt, few-shot
  examples, a document in RAG, the history of a multi-turn chat). Keep the KV blocks of
  previous prefixes and point new requests at them: TTFT drops and memory is shared.
  SGLang's **RadixAttention** (Zheng et al. 2023) keeps all cached prefixes in a radix tree
  with LRU eviction; vLLM's automatic prefix caching hashes full blocks. Exercise 5 builds
  it on our block tables.
- **Chunked prefill** (Sarathi-Serve, Agrawal et al. 2024). A 4,000-token prompt admitted
  into a running batch makes that step long and stalls every decoding user. Split the
  prefill into chunks and run each chunk *in the same step* as the ongoing decodes
  ("stall-free batching"): steadier TPOT, better GPU utilization (decode alone is
  memory-bound, the prefill chunk fills the compute). A related idea, *disaggregated*
  serving (e.g. DistServe, Zhong et al. 2024), runs prefill and decode on different GPUs.
- **FlashAttention / FlashDecoding.** FlashAttention (Dao et al. 2022) computes exact
  attention in on-chip tiles without writing the $T \times T$ matrix; it accelerates prefill.
  At decode time there is one query per sequence, so the parallelism must come from the
  *keys*: Flash-Decoding (Dao et al. 2023) splits a long KV cache into chunks processed in
  parallel and combines them with a log-sum-exp reduction. (A softmax needs the total of all
  $e^{\text{score}}$. Each part adds up its own share, and the partial sums are added at the end;
  working with their logarithms keeps the numbers small.) PagedAttention kernels do the
  same through block tables.
- **Tensor-parallel inference.** A model too big for one GPU (or too slow on one) is
  split across GPUs: each holds a slice of every weight matrix (Megatron-style column/row
  parallel layers, two all-reduces per layer) and its slice of the KV heads. Pope et al.
  (2022) work out the partitioning that minimizes latency and communication for large
  models on TPUs, including the multi-query attention that makes the KV cache cheap.
  Pipeline parallelism (layers on different GPUs) adds throughput but not latency. See
  [`../distributed/`](../distributed/) for the training-side versions.
- Also standard: CUDA graphs and fused kernels (section 17) to remove launch overhead from the decode
  step, structured/constrained decoding (JSON schemas, grammars), and LoRA adapters
  served on top of one shared base model.

## 9. The server: API design, streaming, backpressure, timeouts

`server.hpp` is about 940 lines of standard C++ (plus the engine from `batching.hpp` and the
sockets of `common/net.hpp`). Its shape:

```
accept loop ── one handler thread per connection ────────┐
   parse, validate (400), tokenize, make a Job ─────────┤
   engine.submit(job): bounded queue ────────── full ──> 429 + Retry-After
                                                        │
Engine thread (one per model version):                  │
   loop: pull jobs while the batch has room (max_batch) │
         drop timed-out / cancelled jobs (free KV)      │
         ContinuousBatcher::step() ─── tokens ──> job.events (a queue per request)
handler thread: waits on job.events until done or deadline -> JSON (Content-Length)
                or SSE frames (Transfer-Encoding: chunked)
at the end: metrics + one JSON log line
```

Why a single engine thread? The batch *is* the unit of work: a GPU runs one batched step
at a time, and the model and KV pool are not thread-safe. Handler threads only parse,
wait and write, so many slow clients don't slow down generation.

**The API** follows the shape of OpenAI-style completions, so any client library would
fit:

```
$ curl -s localhost:8000/v1/completions -d '{"prompt": "The keeper", "max_tokens": 60, "seed": 1}'
{"id": "cmpl-7da0243530b0", "object": "text_completion", "model": "gpt-a7427a5c",
 "created": 1798374918, "choices": [{"text": " was old and his legs were tired, and he could
 not climbed t", "index": 0, "finish_reason": "length"}], "usage": {"prompt_tokens": 10,
 "completion_tokens": 60, "total_tokens": 70}, "timing": {"queue_s": 5.8e-05, "ttft_s":
 0.000288, "latency_s": 0.002082}, "warnings": []}
```

| field | rule | error type (400) |
|---|---|---|
| `prompt` | non-empty string, $\le 512$ chars | `invalid_prompt`, `prompt_too_long` |
| `max_tokens` | integer in $[1, 256]$ (not a bool), default 64 | `invalid_max_tokens` |
| `temperature` | number in $[0, 2]$ (0 = greedy; NaN rejected), default 0.8 | `invalid_temperature` |
| `top_k` | null or integer in $[1, 44]$ | `invalid_top_k` |
| `seed` | null or non-negative integer (reproducible sampling) | `invalid_seed` |
| `stop` | null, a string or $\le 4$ strings of 1–16 chars; not returned in the text | `invalid_stop` |
| `stream` | boolean | `invalid_stream` |
| `timeout_s` | number in $(0, 60]$, default 10 | `invalid_timeout` |
| anything else | rejected: a typo like `max_token` fails loudly instead of being ignored | `unknown_field` |

Other statuses: 404 (unknown path), 408 `slow_client` (body not received within the read
timeout), 411 (no `Content-Length`), 413 (body > 64 KB), 429 `overloaded`, 499
`client_disconnected` (logged only: the client is gone), 500, 503 `shutting_down`, 504
`timeout`. Characters the model has never seen are *dropped with a warning* (and counted
in the log); a prompt longer than the 32-token context is truncated to its end, also with
a warning. Silent truncation is a classic production bug: always tell the caller.

**Streaming.** With `"stream": true` the response is a stream of server-sent events, each
token one `data: {...}\n\n` frame, then a final frame with the usage and `data: [DONE]`.
Without a known length, HTTP/1.1 sends the body in *chunks*: `<hex length>\r\n<bytes>\r\n`,
ended by a zero-length chunk (`serving_visual.cpp` step 7 shows the bytes). Streaming
doesn't make generation faster; it makes TTFT the latency the user perceives. Once the
200 status line is sent you can't change it, so a mid-stream timeout is reported as an
in-band `{"error": ...}` event.

**Backpressure.** Without a bound, an overloaded server queues requests until every one
of them times out: latency explodes, throughput collapses, and clients retry, making it
worse. A bounded queue (32 per model) answers **429 + `Retry-After`** immediately, so
clients back off and the requests that are admitted still meet their SLO. A lesson from
building it: there is one more queue *below* our code. The operating system keeps a short list of
connections that the program has not accepted yet (the *listen backlog*). With room for only 5,
eight test runs lost between 0 and 96 of the burst's 150 connections, depending on how quickly
the accepting thread got a CPU core. These clients see a connection error, and our log sees
nothing. With room for 512 every one of them gets a proper answer (200 or 429). Overload
protection has to exist at every layer.

**Timeouts.** Each request has a deadline (`timeout_s`). The handler stops waiting at the
deadline (504), *and* the engine drops the job and frees its KV blocks, so an abandoned
request doesn't keep consuming the batch. Client disconnects (a write fails) cancel the
job the same way. The socket read timeout (5 s; 2 s in the load test) protects the
handler threads from slow-upload ("slowloris") clients.

**Graceful shutdown** (Ctrl+C or SIGTERM, as a deployment would send): `/health` turns
503 so the load balancer stops routing new traffic, new requests get 503, in-flight
requests finish (up to a drain timeout), then the engines stop, the socket closes and the
logs are flushed. Tested by stopping the server in the middle of a burst: `draining: 22 in
flight`. All of them got their complete answer, 7 later requests got a 503, and the server had
stopped 0.3 s after the signal.

**Canary routing.** `--canary draft --canary-frac 0.1` serves a second model version to a
fraction of the traffic (sticky by request id). Every response and log line names the
version. That is how new models, quantizations or prompts are rolled out: a slice of
real traffic first, compared with the stable version (section 13).

**`/metrics`** is the Prometheus text format, written by hand (`Metric`, `LatencyHistogram`):

```
# TYPE serving_requests_total counter
serving_requests_total{status="200"} 3
serving_requests_total{status="400"} 2
# TYPE serving_request_latency_seconds histogram
serving_request_latency_seconds_bucket{le="0.001"} 1
serving_request_latency_seconds_bucket{le="0.0025"} 2
serving_request_latency_seconds_bucket{le="0.005"} 2
serving_request_latency_seconds_bucket{le="0.01"} 3
...
serving_request_latency_seconds_bucket{le="+Inf"} 3
serving_request_latency_seconds_sum 0.008602
serving_request_latency_seconds_count 3
```

Histogram buckets are *cumulative* counters, so a monitoring system can sum them across
servers and compute percentiles over any time window (`histogram_quantile`). Averaging
per-server p99s is meaningless; summing buckets is not. (Server A answers 1,000 requests in 10 ms
each, server B 10 requests in 1,000 ms each. The average of the two p99s is 505 ms, but the p99 of all
1,010 requests is 10 ms.) Also exported: tokens generated,
prompt tokens, engine steps, queue depth, in-flight requests, batch size and KV blocks in
use (per model), uptime, and `serving_model_info{version, quantization, role}`.

**One JSON line per request** in `serving/out/requests.jsonl` (a real one from the load
test, shortened; a server that you start yourself writes to `serving/out/server.jsonl`):

```json
{"ts": "2026-12-27T12:05:30.284+00:00", "request_id": "cmpl-3b308bfc8b6f",
 "model_version": "gpt-a7427a5c", "quantization": "none", "status": 200, "error_type": null,
 "prompt_chars": 20, "prompt_tokens": 20, "unknown_chars": 0, "prompt_truncated": false,
 "max_tokens": 32, "temperature": 0.8, "top_k": null, "seed": 166879142, "stop": null,
 "stream": false, "output_tokens": 32, "finish_reason": "length", "queue_s": 9e-05,
 "ttft_s": 0.000254, "latency_s": 0.00215, "tpot_s": 5.9e-05, "queue_depth": 0,
 "inflight": 1, "preemptions": 0, "rep4": 0.3448, "loop_period": 0,
 "prompt_sha": "ac8715ab8ab3", "prompt": "own careful hand.\n\nT",
 "output": "he wind was cold. The wind was c"}
```

(`queue_s` is the time until the engine started to work on the request, `ttft_s` the time until its
first token: the difference is the prefill.)

## 10. Load testing and capacity planning

A load test answers "how much traffic can this deployment take while meeting its SLO, and
how does it fail beyond that?". Two rules:

- **Open loop.** Real users don't wait for each other. `load_test.cpp` sends requests on a
  fixed Poisson schedule regardless of responses (256 client threads fire each one on time).
  A closed loop (N clients, each waiting for its answer) slows down with the server and
  hides overload ("coordinated omission").
- **Realistic mix, plus faults.** Production traffic is not your happy path.

`./run serving/load_test` (20 s at 40 req/s + a burst):

| traffic | what it is | expected |
|---|---|---|
| normal | story-like prompts (5–40 chars), mixed temperatures, 30% streamed, 25% with a stop string | 200 |
| oversized (2%) | 600–2,000 char prompts | 400 `prompt_too_long` |
| invalid (4%) | `temperature: -1`, `max_tokens: 0`, `max_token`, `top_k: 999`, `stream: "yes"`, broken JSON | 400 |
| unseen (4%) | `"Hello! "`, `"café "`, `"✓ done. "` ... prepended | 200 + warning |
| timeout (2%) | `timeout_s` of 0.5–2 ms for 200 tokens | 504 |
| slow (1%) | half the body, a stall longer than the read timeout | 408 |
| disconnect (2%) | streaming client hangs up after 3 events | 499 (server log) |
| greedy (8%) | temperature 0, 100–200 tokens | 200 |
| burst | 150 requests at once at t = 12 s | 429 |
| drift | from t = 10 s, half the clients send 60–300 char ALL-CAPS prompts | 200 + truncation/unknown chars |
| canary | from t = 8 s, 30% of traffic goes to the 6× smaller draft model | 200 (worse quality) |

Result of the run analyzed below (section 18 compares it with seven more): 972 requests in 22.0
s; 819 successful (37.2 req/s, 2,381 tokens/s); by status (client side) 200: 838, 400: 52, 408:
9, 429: 60, 504: 13. Client-side latency of successes: p50 4.7 ms, p95 43 ms, p99 113 ms. The
server's own `/metrics` agree: 200: 819, 400: 52, 408: 9, 429: 60, 499: 16, 504: 16 (three
timeouts happened mid-stream, after a 200 status line; the 16 disconnects only the server can
see).

**Capacity planning** starts from Little's law (Little 1961): the average number of
requests in the system = arrival rate × average time in the system, $L = \lambda W$. The
successful requests arrive at 41 per second and stay 9.4 ms on average, so
$41 \times 0.0094 = 0.39$ requests are in flight: the server is mostly idle. $W$ must be the
*mean*. The median is only 4.0 ms, because most requests are quick, and it would give 0.16: too
few by a factor of 2.4. The median tells you what a typical user sees; the mean, which the few slow
requests of the burst pull up, tells you how full the server is.

To size a deployment: measure the saturated
throughput at the batch size whose TPOT meets the SLO (section 4), divide the peak
expected tokens/s by it, add headroom for bursts and a failed replica ($N + 1$), and verify
with a load test at the target rate. Example: the peak is 30,000 tokens/s and one server manages
8,000 within the SLO. $30 / 8 = 3.75$, so you need 4 servers, plus 1 that may fail: 5.

![Latency CDF](images/latency_cdf.svg)

**What to look at:** one curve per model version. A CDF shows which share of the requests
needed at most this long: height 0.9 at 50 ms means that 90% were done within 50 ms. Most
requests finish in 0.9–10 ms. The knee at ~0.9 is the burst: requests that queued behind 150
simultaneous arrivals took up to 110 ms. That is why you track p95/p99 too: the median (4.0 ms)
says nothing about the users who waited up to 27 times longer. TTFT has the same shape: 0.47 ms
normally, 25 ms at p95.

## 11. Observability: logs, metrics, traces

- **Metrics** are cheap aggregate numbers over time (counters, gauges, histograms),
  scraped every few seconds: dashboards and alerts. They answer "is something wrong?"
  Keep label cardinality low: label by status, model version, endpoint, never by request
  id or prompt.
- **Logs** are one structured record per event, here per request: they answer "what
  exactly happened to *these* requests?" and they are what the failure analysis, drift
  detection and eval export below run on. JSON lines, one schema, a request id, the model
  version: then any question is a query.
- **Traces** follow one request through every service and stage as timed spans
  (OpenTelemetry). We only log the stage timestamps (`queue_s`, `ttft_s`, `latency_s`,
  `tpot_s`), a poor man's trace; with a retriever, a reranker and tools in front of the
  model (`../rag/`, `../agents/`), real traces become essential.

**What to log for an LLM endpoint:** request id, timestamps, model version and
quantization, sampling parameters and seed, prompt/output lengths in tokens, finish
reason (length vs stop), the latency breakdown, queue depth at arrival, preemptions,
error type, cheap quality signals of the output (our `rep4`: fraction of repeated
4-grams; `loop_period`: does the text end in a repeating unit), and input signals
(unknown characters, truncation). In a real product add user feedback (thumbs,
regenerations, edits), safety-classifier scores and tool-call outcomes.

**PII care.** Prompts and outputs are the most useful debugging data and the most
sensitive. `./run serving/server --no-log-text` logs only a SHA-256 hash of the prompt (enough to
deduplicate and join, not to read). In production: redact or hash identifiers, restrict
access, set retention limits, keep raw text in a separate, audited store, and only export
consented data into eval sets.

## 12. SLIs, SLOs and error budgets

An **SLI** is a measured ratio of good events; an **SLO** is the target for it over a
window; the **error budget** is what the SLO allows to fail (Google SRE book, ch. 4).

```math
\begin{aligned}
\text{availability SLI} &= \frac{\text{good requests}}{\text{valid requests}} \\
\text{good} &= 200 \text{ with no error} \\
\text{valid} &= \text{everything except the client's own faults (400, 408, 411, 413, 499)} \\
&\quad \text{(429, 5xx and timeouts count against us)} \\
\text{SLO: } 99\% &\to \text{error budget} = 1\% \text{ of valid requests} \\
\text{burn rate} &= \frac{\text{observed error rate}}{1 - \text{SLO}} && (1 = \text{spend exactly the budget})
\end{aligned}
```

`monitor.cpp` on the load-test log: availability **91.51%** (819 good / 895 valid), i.e.
**8.5× the error budget** over the run: the burst's 429s and the timeouts. (The error rate is
8.5%, and $8.5 / 1 = 8.5$.) Latency SLI:
96.1% of successes under 50 ms; p50 4.0 ms, p95 41 ms, p99 109 ms; TTFT p50 0.47 ms, p95
25 ms; 2,633 tokens/s over the log's 19.9 s.

Why an error budget instead of "as reliable as possible": it turns reliability into a
number product and infra can trade. Budget left: ship faster (canaries, experiments).
Budget burnt: freeze risky changes and fix reliability. Alerting on it is section 15.

## 13. Failure modes in production: the taxonomy

A dashboard says *that* the error rate went up; a **taxonomy** says *why*. `monitor.cpp`
classifies every request (a request can have several modes) and keeps counts, the
first-seen time and examples:

| mode | detected by | count (of 972) | first seen | typical fix |
|---|---|---|---|---|
| timeout | 504 / `error_type` | 16 (1.6%) | 0.3 s | capacity, shorter `max_tokens`, check client timeouts |
| validation_4xx | 400/411/413 (+ subtype) | 52 (5.3%) | 0.7 s | client bug: tell the owner; document the schema |
| overload_429 | 429 | 60 (6.2%) | 12.0 s | autoscale, rate limits per client, bigger batch |
| slow_client | 408 | 9 (0.9%) | 1.9 s | fine as is; watch for abuse |
| client_disconnect | 499 | 16 (1.6%) | 0.1 s | users giving up: check latency at that moment |
| server_error_5xx | 500/503 | 0 | – | page someone |
| empty_output | 200 but empty/whitespace text | 16 (1.6%) | 0.4 s | here: `stop: " "` matching the very first token |
| degenerate_repetition | $\ge 20$ tokens and (repeating suffix or `rep4` $\ge 0.35$) | 10 (1.0%) | 1.3 s | roll back the model, repetition penalty, eval set |
| max_token_truncation | a stop string was requested but `max_tokens` hit first | 57 (5.9%) | 1.4 s | raise the default, document it |
| unknown_chars | characters dropped by the tokenizer | 192 (19.8%) | 2.6 s | byte-level tokenizer ([`../tokenizer/`](../tokenizer/)) |
| context_truncation | prompt longer than the context | 314 (32.3%) | 0.1 s | longer context ([`../llama/`](../llama/) RoPE), chunking |
| latency_outlier | latency per output token far above the usual one ($\ge 10$ tokens) | 0 | – | usually queueing; find what else coincides |

What is "far above"? Take the logarithm of every latency per token, because latencies have a
long tail. Take the distance of each one from the median. The median of these distances, times 1.4826,
is the *robust standard deviation* (SD): for a bell curve it equals the usual one, but a few
extreme values cannot inflate it. The limit is the median plus 4 robust SDs, here ~1.9 ms per
token, and in this run nothing crosses it. The latency per token varies a lot even without a
problem (90% of the requests lie between 0.019 and 0.34 ms), because a short answer pays the
same fixed costs (HTTP, waiting, prefill) as a long one. With 3 robust SDs the rule would flag
16 requests, all of them in the burst. Such a limit must be tuned on your own traffic.

The canary is the most instructive one. **By model version:**

| version | requests | degenerate | rate | $z$ vs the rest | exact $p$ (worse than the rest) |
|---|---|---|---|---|---|
| gpt-a7427a5c (stable) | 813 | 1 of 664 ok | 0.2% | −5.8 | 1 |
| gpt-e3f3429c (canary, from 8 s) | 159 | 9 of 155 ok | 5.8% | +5.8 | 2e-06 |

The 6× smaller canary falls into loops under greedy decoding (a real log line:
`'great steps, ten steps, ten steps, ten steps, ten steps, ten steps, ten '`, rep4 0.80,
loop period 11). Its *latency* is fine (p95 36 vs 41 ms); a latency-only
dashboard would have promoted it.

Is 9 of 155 against 1 of 664 bad luck or a real difference? *Fisher's exact test* answers with counting only.
There are 10 bad outputs among 819 requests. Suppose the version does not matter, and deal
these 10 out at random: how likely is it that 9 or more of them fall on the canary's 155? The answer is
$p = 2 \cdot 10^{-6}$. The usual shortcut is a z-test: how many standard errors is the difference
away from 0?

```math
z = \frac{0.058 - 0.002}{\sqrt{\hat p \cdot (1 - \hat p) \cdot (1/155 + 1/664)}} = 5.8
\qquad \text{with } \hat p = 10/819
```

The bell curve then turns $z$ into a probability: $p = 4 \cdot 10^{-9}$, about 550 times too
small. It is a good picture only if the counts are not tiny (a usual rule: at least 5 bad
outputs *expected* in each group), and here we expect only 155 × 10/819 = 1.9 in the canary. A
count that small cannot fall below 0 but it can jump up, so large values are much more common
than the thin, symmetric tail of a bell curve says. That is why `monitor.cpp` prints $z$ but
decides with the exact test. (Here both lead to the same decision.)

**Can you trust this alert?** Not after one run, and this run is an easy one for the test. In
seven more runs (section 18) the canary had 4 to 9 broken answers among 149 to 190, and $p$ was
as large as 0.02. The rule fires at $p < 0.01$, so once it missed the bad canary. You can
expect that. The canary breaks ~3.9% of its answers, so ~170 answers contain ~6.6 broken ones
on average. The rule needs 5 of them if the stable version has 2 (4 against 2 gives
$p = 0.02$). How often are there only 4 or fewer? Counts of rare events follow the
[Poisson distribution](https://github.com/aman1117/math/blob/main/distributions/README.md#poisson-counting-rare-events):

```math
P(4 \text{ or fewer}) = e^{-6.6} \cdot \left(1 + 6.6 + \frac{6.6^2}{2} + \frac{6.6^3}{6} + \frac{6.6^4}{24}\right) = 0.21
```

So about one run in five misses this canary, although it really is worse. A silent rule does
not prove that the new version is fine: maybe there are just not enough answers yet. Decide *before*
the rollout
[how many answers you need](https://github.com/aman1117/math/blob/main/inference/README.md#errors-power-and-sample-size).

Honest caveat: the one "degenerate" output of the stable model is a false alarm. The 4-gram
heuristic fires on training text that really is repetitive
(`'e wind was cold. The wind was warm. The sea was grey. The sea w'`, rep4 0.35). Heuristic
quality signals need a threshold calibrated on the stable version and a statistical comparison,
not an absolute rule; in production, an LLM judge or a reward model scores a sample of outputs
(`../evals/`).

![Failure taxonomy](images/failure_taxonomy.svg)

**What to look at:** red bars count against the availability SLO (timeouts, 429s,
5xx); blue ones are quality, input and client issues that availability can't see. The
biggest bars are *input* problems (context truncation 32%, unknown characters 20%) that
do not show up as errors: 296 of the 314 truncated prompts got a normal 200.

## 14. Drift detection

Models are evaluated on one input distribution and then served on whatever arrives.
**Drift** monitoring compares a reference window of inputs with recent windows. For a
feature binned into $k$ bins with shares $r$ (reference) and $c$ (current):

```math
\text{PSI} = \sum_i (c_i - r_i) \cdot \ln \frac{c_i}{r_i} = \mathrm{KL}(c \,\Vert\, r) + \mathrm{KL}(r \,\Vert\, c)
```

- Example with two bins: the shares move from $(0.5, 0.5)$ to $(0.8, 0.2)$. Then
  $\text{PSI} = 0.3 \cdot \ln 1.6 - 0.3 \cdot \ln 0.4 = 0.14 + 0.27 = 0.42$.
- The identity on the right is checked in `serving_check.cpp`.
- Rule of thumb: $< 0.1$ stable, 0.1–0.25 moderate shift, $> 0.25$ major shift.
- Bins: reference deciles for numeric features (each bin holds 10% of the reference);
  one bin per character (+ one for "never seen in the reference") for text.
- An empty bin would make the logarithm infinite, so the code adds 0.0001 to every count.
  When whole bins are empty the result depends on that choice: our character PSI is 5.6 with
  0.000001, 5.03 with 0.0001 and 3.9 with 0.5. Read a large PSI as "very different", not as an exact number.

`monitor.cpp` uses the first 30% of the log as the reference and compares prompt length,
the character histogram and character classes:

- prompt length: mean 42 → 101 characters, median 21 → 35, **PSI 0.88**. (The mean of the reference
  misleads: four prompts of 600 or more characters lift it from 22 to 42.)
- characters: **PSI 5.03**, $\mathrm{KL}(\text{current} \Vert \text{reference})$ 3.65;
  character classes PSI 3.32.

![Drift](images/drift_psi.svg)

**What to look at:** left, PSI of each 2-second window vs the reference: flat until the drift
starts at 10 s, then far above 0.25 for both features (the window at 13 s, mostly the burst's
short story prompts, dips back for length). Honest caveat: even without drift the length PSI
wanders between 0.09 and 0.18 with ~80 prompts per window. Chance alone does that: two random
samples of $n$ and $m$ prompts from the *same* distribution have a PSI of about
$(k - 1) \cdot (1/n + 1/m)$ on average. Our 10 bins give $9 \cdot (1/80 + 1/265) = 0.15$, and
one window in 20 exceeds 0.30. So "below 0.1 is stable" is of no use with windows this small:
take more prompts per window, or raise the threshold when $n$ is small, before you page anyone.
Middle, the length histogram: the last 10% has 48% of its prompts in the top reference bin (39
characters or more). Right, character classes: lowercase 76% → 12%, uppercase 2% → 65%.

Input drift is not always bad (new users, new use cases), but it means the offline evals
no longer describe production: sample the drifted traffic into the eval set. For real
LLMs, character histograms become embedding distributions (drift of prompt embeddings,
topic clusters) and output-side signals (length, refusal rate, judge scores).

## 15. Alerting

Good alerts are about **symptoms users feel** (errors, latency, bad answers), page only
when someone must act now, and come with a runbook. `monitor.cpp`'s rules on this log:

| rule | state | detail |
|---|---|---|
| availability fast burn (page): 5 s & 1 s windows > 14.4 | **FIRING** | first at t = 12.5 s; max burn 20.6 over 5 s, 33.5 over 1 s |
| availability slow burn (page): 15 s & 3 s windows > 6 | **FIRING** | first at t = 12.5 s; max burn 10.9 over 15 s, 25.4 over 3 s |
| error budget exhausted (ticket) | **FIRING** | 8.5× the budget used |
| p95 latency > 50 ms | ok | p95 41.3 ms |
| overload: 429 rate > 2% | **FIRING** | 6.2% |
| server errors: 5xx > 0.5% | ok | 0.0% |
| quality regression gpt-a7427a5c | ok | degenerate 1 of 664 = 0.2%, exact p = 1 |
| quality regression gpt-e3f3429c | **FIRING** | degenerate 9 of 155 = 5.8%, exact p = 2e-06 |
| input drift: PSI > 0.25 | **FIRING** | length 0.88, characters 5.03 |
| unseen characters > 10% of recent prompts | **FIRING** | 45% of the last 20% |

Another run can give other states: in seven more runs the fast burn rule fired six times, the p95 rule four
times and the canary rule six times (section 18).

**Multi-window, multi-burn-rate alerts** (Google's SRE workbook): page when the burn rate over
a *long* window exceeds a threshold (the problem is big) *and* the burn rate over a *short*
window does too (it is still happening, so the alert also resolves quickly). Why 14.4? A 30-day
budget has 720 hours. At burn rate 1 one hour uses $1/720$ of it, at 14.4 it uses
$14.4/720 = 2$%: a lot for one hour. The workbook's windows are 1 h & 5 min (14.4) and 6 h & 30
min (6); our log lasts 20 s, so the windows are scaled down to seconds while the thresholds
stay.

![Dashboard](images/dashboard.svg)

**What to look at:** six panels any on-call engineer would recognize, all computed from the log
(the dashed line is the canary rollout at 8 s). Requests/s by outcome: the 429 spike at 12 s.
Latency percentiles: p95/p99 jump above the 50 ms SLO line during the burst only. Tokens/s: the
engine peaks at ~12,600 in the second of the burst. Queue depth at arrival: from ~0 to 61. Burn
rate: both windows cross their thresholds at 12.5 s; the fast one recovers at ~17 s, the slow
one stays high. Degenerate outputs by version: the canary's cumulative rate starts noisy (1 of
its first 2 outputs, off the chart) and settles between 4% and 6%, the stable version's near 0.2%.

## 16. Closing the loop: failures → eval cases → fixes → regression gate

Monitoring is only useful if what it finds changes the system. `monitor.cpp` exports
failing requests as eval cases, `serving/out/eval_cases.jsonl` (122 in this run: at most
20 per mode, one per prompt, overload/client issues excluded), each with the input to
replay, what was observed and the check that should pass after a fix:

```json
{"id": "prod-degenerate_repetition-4b989935f5dd", "source": "production",
 "failure_mode": "degenerate_repetition", "request_id": "cmpl-9478dfa2d17f",
 "model_version": "gpt-e3f3429c",
 "input": {"prompt": "you bread and honey.\"\n\n\"Good morning", "max_tokens": 148,
           "temperature": 0.0, "top_k": null, "seed": 798148038, "stop": null},
 "observed": {"status": 200, "output": " a small boy.\"\n\n\"Good morning a basket of bread
              and her stairs lead and the sun.\n\n\"Good morning a basket ...", "rep4": 0.3517},
 "check": {"type": "max_repetition_ratio", "value": 0.35}}
```

The loop, which [`../evals/`](../evals/) implements on the offline side:

1. **Detect** in production (alerts, taxonomy, user feedback).
2. **Export** representative failures as eval cases (deduplicated, PII-scrubbed).
3. **Fix**: roll back the canary; add a repetition penalty; switch to a byte-level
   tokenizer for the unknown characters; extend the context; fine-tune on the failure
   cases (`../finetuning/`); document `max_tokens`.
4. **Regression gate**: the eval set, now including these cases, runs in CI and before
   every canary is promoted. A new model version must pass the old failures.
5. **Canary** the fix, compare by version in production, promote or roll back.

## 17. Fast kernels: fewer bytes, fused loops, bigger batches

Our mini-GPT fits in the CPU's cache, so it cannot show what limits a real server. `kernels.cpp`
uses a random GPT with 53M parameters ($d = 1024$, 4 layers, 211 MB as floats). Its weights must come
from memory for every token, as on a GPU. (The time of a step does not depend on their values.)

**A KV cache that is allocated once.** `batch_decode` writes every new K and V in place and
reads them in place; nothing is copied. Prefill 1 token + 31 decode steps vs one full forward,
in double precision: the largest difference of a logit is **$1.4 \cdot 10^{-14}$**. Greedy
generation of 120 tokens (6 and 7 window slides) is identical to `generate.hpp` for both test
prompts.

**Smaller weights, quality.** On the trained mini-GPT and the held-out text:

| variant | held-out loss | top-1 = fp32 | KL vs fp32 |
|---|---|---|---|
| float | 2.8241 | 100.0% | 0 |
| bf16 weights | 2.8245 | 99.9% | 0.00002 |
| int8 weights **and activations** | 2.8249 | 98.8% | 0.00144 |
| int8 weights only, per-channel | 2.8253 | 99.1% | 0.00044 |
| int8 weights only, per-tensor | 2.8235 | 98.5% | 0.00186 |

bf16 is the upper half of a float: the same range, but only 7 fraction bits. The int8 kernel is
a real one: weights and activations are 8-bit integers, and one product is at most
$127 \times 127 = 16{,}129$, so the sums are kept in 32-bit integers:

```cpp
// kernels.hpp
inline i32 dot_product(const i8* x, const i8* w, i64 n) {
    i32 sum = 0;
    for (i64 i = 0; i < n; ++i) sum += i32{x[i]} * i32{w[i]};
    return sum;
}
```

At the end one float multiplication per output restores the scale:
$y_j = s_x \cdot s_j \cdot \text{sum}$. It also rounds the activations, so its KL is 3 times
that of weight-only int8. (The scale $s_x$ is chosen for each token on the fly, like PyTorch's
`quantize_dynamic`.)

**Smaller weights, speed.** One decode step at batch 1 with 64 cached tokens:

| | weights | time | speed-up |
|---|---|---|---|
| float, general matrix product | 211 MB | ~3.0 ms | 1.0× |
| float, streaming kernel | 211 MB | ~1.3 ms | ~2.3× |
| bf16, streaming kernel | 105 MB | ~1.2 ms | ~2.5× |
| int8, streaming kernel | 53 MB | ~0.7 ms | ~4.3× |
| int8, back to float in memory, then multiply | 53 MB | ~5.1 ms | ~0.6× |

The general matrix product runs on one core here or copies the weights into blocks first, so it
needs ~2.3 times longer than one pass over them with all cores. In that pass most of the time
is reading: 211 MB at ~226 GB/s take ~0.9 ms. int8 has a quarter of the bytes and is ~1.9×
faster than float, not 4×: the small numbers must be widened before they can be multiplied, the
activations must be quantized first, and the attention stays as it is. bf16 has half the bytes,
but here the widening costs about as much time as the shorter read saves: in 12 runs it was
between 0.6 and 1.6 times as fast as float. (Real kernels use the special bf16 and int8
instructions of the CPU or GPU for this.) The last row does what `QLinear` does: it writes the
int8 weights back to memory as floats before it multiplies. That moves *more* bytes than the
float model, so it is the slowest.

**One fused loop.** Written with whole-array operations, GELU is nine passes over memory:
square, multiply, add, tanh, and so on. Each pass reads its input and writes a new array. A
fused loop does all of it for one number before it goes to the next:

```cpp
// kernels.hpp, fused_gelu()
for (float& v : x) v = 0.5f * v * (1 + fast::tanh(C * (v + 0.044715f * v * v * v)));
```

This is what `torch.compile` does to a PyTorch model. Alone, the fused GELU is ~1.8× faster on
16M numbers and the fused LayerNorm ~2.8×. But the *whole decode step* does not get measurably
faster (in 12 runs the fused version was between 1.2 times slower and 1.2 times faster, so this
is noise): at batch 1 almost all of its time goes into the matrix products. Measure what fills
the time before you optimize it.

**Batched decode throughput** of the same model (float, streaming kernel):

| batch | ms per step | tokens/s |
|---|---|---|
| 1 | ~1.3 | ~780 |
| 2 | ~1.7 | ~1,200 |
| 4 | ~1.9 | ~2,150 |
| 8 | ~2.5 | ~3,140 |
| 16 | ~4.6 | ~3,460 |
| 32 | ~8.7 | ~3,670 |
| 64 | ~18 | ~3,610 |
| 128 | ~35 | ~3,620 |
| 256 | ~72 | ~3,560 |

From batch 1 to 4 the step gets only ~1.4× longer: every step must read the 211 MB anyway
(memory-bound). After that the arithmetic decides, and the time grows in proportion to the
batch: 256× the tokens cost ~56× the time. The gain ends at ~4.7× the tokens per second of
batch 1. On an A100 the same turn comes only at ~156 tokens (section 2), because a GPU has far
more arithmetic per byte of memory bandwidth.

## 18. Results (and an honest look at them)

| What | Result |
|---|---|
| Batched generation == one at a time | static and continuous, greedy and seeded sampling, with preemption and window slides: identical tokens |
| Continuous vs static (1,000 req/s, batch 16) | median TTFT ~110 → ~0.22 ms, p99 latency ~200 → ~20 ms, ~1.5× tokens/s |
| Continuous vs static (saturated, batch 16 / 64) | ~2.4× / ~2.9× tokens/s |
| KV memory utilization | static rectangles ~28%, paged (blocks of 8) ~88% |
| int8 per-channel / int4 group 32 | 3.25× / 4.80× smaller; 99.1% / 89.6% top-1 agreement |
| Outlier column, int8 per-tensor | top-1 agreement 98.5% → 83.1%; per-channel 98.1% |
| Speculative decoding | exact distribution (chi-square passes, naive rule fails); 3.1 tokens per round with an n-gram draft at temperature 0.8, but hardly any speed-up (~1.1×) on a model that fits in the cache |
| Kernels, 53M parameters | int8 with 32-bit sums ~4.3× faster than the general float product; 4.7 times the tokens per second from batch 1 to 32 |
| Load test (one run) | 972 requests, 819 OK, availability 91.5% (8.5× the 99% budget; 5.9–8.9× in seven more runs), every failure classified |
| Monitoring (one run) | canary regression found at $p = 2 \cdot 10^{-6}$ (in seven more runs found six times, missed once); drift PSI 0.88 (length) / 5.03 (characters); 7 alerts firing for the right reasons |

**Honest caveats.** Everything runs on a laptop CPU with a 108k-parameter model, so
absolute numbers are toys: the weights fit in the CPU's cache, so batching and
speculative decoding gain much less than on a real model (the 53M-parameter
model and the roofline measurements are the real
memory-bound evidence). The relative effects (continuous ≫ static under load, paging ≫
contiguous reservation, int8 ≈ free and int4 not, per-tensor quantization fragile to
outliers, speculative decoding exact but only as fast as its draft and its checking pass are cheap) are the
same ones the papers report on GPUs.

**How stable are these numbers?** The correctness results, the quantization errors and the test
of the speculative sampler are the same in every run. Timings are not, because other programs were
running on the same computer. So every timing table shows the calmest of several runs; six runs of
`kernels` under more load were 1.4 to 2.5 times slower. Even ratios move: in 12 runs int8 was
1.7 to 3.0 times faster than float.

The load test depends on timing too, because timing decides which requests succeed. Sections 10–16
describe *one* recorded run. Seven more runs of the same program gave:

| run | good of valid | budget used | p95 latency | canary: broken answers | exact $p$ | fast burn rule | p95 rule | canary rule |
|---|---|---|---|---|---|---|---|---|
| sections 10–16 | 819 of 895 | 8.5× | 41 ms | 9 of 155 | 2e-06 | fires | silent | fires |
| 1 | 816 of 895 | 8.8× | 39 ms | 9 of 173 | 3e-05 | fires | silent | fires |
| 2 | 842 of 895 | 5.9× | 58 ms | 4 of 172 | 0.007 | **silent** | fires | fires |
| 3 | 822 of 895 | 8.2× | 68 ms | 4 of 173 | 0.02 | fires | fires | **silent** |
| 4 | 822 of 895 | 8.2× | 52 ms | 8 of 190 | 0.0002 | fires | fires | fires |
| 5 | 817 of 896 | 8.8× | 42 ms | 8 of 164 | 2e-05 | fires | silent | fires |
| 6 | 817 of 897 | 8.9× | 54 ms | 5 of 167 | 0.005 | fires | fires | fires |
| 7 | 816 of 896 | 8.9× | 48 ms | 8 of 149 | 3e-05 | fires | silent | fires |

What holds in all eight runs: the burst uses up several times the whole error budget, and the rules for
the slow burn, the budget, overload, drift and unseen characters fire. Three rules do not give the
same answer every time: the fast burn, the p95 latency (it lies close to the limit of 50 ms) and the
canary (section 13). The recorded run has the smallest canary $p$ of all eight, so do not take it as typical.

## 19. Practical tips and debugging

- **Prove batching exact before measuring it.** Batched output must equal unbatched
  output in double precision with greedy decoding (and with per-request seeds). Most batching bugs
  are padding visible to attention, positions counted from the pad, or a cache that wasn't
  cleared; they produce *plausible* text, so only an equality test catches them.
- **Per-request RNGs.** If requests share one random generator, the output of a request
  depends on who else is in the batch: irreproducible and hard to debug. Seed per request.
- **Measure TTFT and TPOT separately**, and percentiles, never only means. Report the
  load (arrival rate, prompt/output length distribution) with every latency number.
- **Bound every queue** and set every timeout: request read, generation deadline, drain.
  Check the operating system's listen backlog too (the lost connections of section 9).
- **Abort means free.** A timed-out or disconnected request must release its KV blocks
  and batch slot immediately, or abandoned requests slow everyone down.
- **Version everything in the logs**: model hash, quantization, tokenizer, prompt
  template. Compare versions with a statistical test, not by eye.
- **Quantization**: compare against the same model in fp16 on agreement/KL and task evals,
  not just perplexity (one of our int4 variants *improved* held-out perplexity). Look for outliers
  ($\max \lvert W \rvert / \mathrm{mean} \lvert W \rvert$ per tensor) before choosing per-tensor scales.
- **Speculative decoding**: test greedy equality first (any mismatch is a cache rollback
  or position bug), then the distribution with a chi-square test. Measure the cost of a checking
  pass and of a draft step before tuning $\gamma$ (section 7).
- **Know what limits you.** Compare a step's time with the time to read its weights from memory. If they
  are close, move fewer bytes or share them (quantize, batch, speculate). If not, look for a fixed
  cost per step first: our general matrix product needs the same time for 2 rows as for 16.
- **Don't trust a single heuristic quality signal**: calibrate thresholds on the stable
  version (our 4-gram detector flags the training text's own repetitions).
- **Logs must be parseable by a dumb tool**: one JSON object per line, stable field
  names, no multi-line messages; the monitor counts malformed lines instead of crashing.

## 20. From this folder to production / frontier labs (why this matters for an AI engineer)

Every LLM product is a serving system. The difference between a demo and a product is
exactly this folder: the model is the same, but somebody has to make it answer thousands
of concurrent users within an SLO at an acceptable cost, notice when it degrades, and
turn what it gets wrong into the next eval set.

| | this folder | a production LLM service |
|---|---|---|
| Engine | C++ on a CPU, one engine thread per model, continuous batching, paged KV (blocks of 8) | vLLM / TGI / TensorRT-LLM / SGLang on GPUs: CUDA graphs, PagedAttention and FlashAttention kernels, chunked prefill, prefix caching |
| Scale | 108k params, 32-token context, 2,381 tokens/s over HTTP in the load test | 7B–400B+ params, 8k–1M context, tensor-parallel across 8+ GPUs, thousands of tokens/s per GPU |
| Quantization | int8/int4 weights, one int8 kernel with 32-bit sums, measured | FP8/INT8 activations, INT4 (GPTQ/AWQ) weights, FP8 KV cache with fused kernels |
| Speculative decoding | GPT and n-gram drafts | small draft models, Medusa/EAGLE heads, n-gram lookup |
| API | `/v1/completions`, SSE, 429/504 | the same, plus chat templates, tool calls, structured output, auth, per-tenant rate limits |
| Monitoring | JSON logs, hand-written Prometheus text, one monitor program | Prometheus/Grafana, OpenTelemetry traces, log pipelines, on-call rotations, LLM-judge sampling of outputs |
| Loop | failures → `eval_cases.jsonl` → `../evals/` | the same loop: production traces feed eval sets, fine-tuning data and regression gates |

The owner's goal for this repo is to "ship monitored end-to-end systems" and "track
failure modes in production logs". The skills here map directly: estimating latency and
cost from the inference arithmetic before buying GPUs; choosing batch size, quantization
and speculative decoding from measurements instead of folklore; designing an API that
fails loudly and predictably; and, above all, the habit of logging the right fields so that
"the model got worse last Tuesday for long prompts from one client" is a query, not a
mystery. Frontier labs run exactly these loops at enormous scale: their inference teams
live in the roofline and the KV cache, and their product teams in the taxonomy, the
canary and the eval set.

## 21. Interview check

Answer each one out loud in under a minute:

1. Define TTFT, TPOT, end-to-end latency, throughput and goodput. Which does batching
   improve and which does it hurt?
2. Estimate the time per token of a 7B fp16 model at batch 1 on a GPU with 2 TB/s. What
   is the ceiling on tokens/s, and how much of the GPU's compute is used?
3. Derive the arithmetic intensity of a decode step vs a prefill. Where is the ridge
   point of an A100, and what does it imply for the batch size?
4. Give the KV-cache size formula. Compute it for LLaMA-2-7B at 4k tokens, and say how
   GQA changes it for a 70B model.
5. Why is prefill compute-bound and decode memory-bound? What is chunked prefill for?
6. Explain left padding, the attention mask and per-sequence positions in static
   batching. What breaks if you right-pad, or count positions from column 0?
7. What is continuous (iteration-level) batching, and why does it beat static batching
   in throughput *and* latency? What is "selective batching"?
8. Explain PagedAttention: block tables, free list, internal vs external fragmentation,
   and why it allows bigger batches. How does it enable prefix sharing?
9. What happens when the KV pool runs out mid-generation? Compare recompute and swap
   preemption.
10. Write int8 absmax quantization and its error bound. Per-tensor vs per-channel vs
    group-wise: costs and benefits.
11. What is the outlier problem? How do LLM.int8(), SmoothQuant, GPTQ and AWQ each
    deal with it?
12. Why can a quantized model be *slower* than fp32? When does quantization give speed? Why does an
    int8 kernel need 32-bit sums?
13. Write the speculative-decoding accept/reject rule and prove the output distribution
    equals the target's. What is the expected number of tokens per target pass?
14. When does speculative decoding not help? What determines the best $\gamma$?
15. Design the API of an LLM completion endpoint: validation, errors, streaming,
    idempotency, timeouts. Why reject unknown fields?
16. What is backpressure and why is a bounded queue + 429 better than an unbounded queue?
17. How do you shut down an inference server without dropping requests?
18. Open-loop vs closed-loop load testing: what is coordinated omission?
19. Little's law: estimate the concurrency needed for 100 req/s at 2 s latency.
20. SLI, SLO, error budget, burn rate: define them and design a multi-window burn-rate
    alert. Why two windows?
21. Why are Prometheus histograms aggregatable and summaries/percentiles not?
22. List ten failure modes of an LLM endpoint in production and how you would detect each
    from logs.
23. A new model version has the same latency but users complain. How do you find out,
    statistically, whether it is worse?
24. What is PSI, how is it related to KL divergence, and how do you choose bins? What
    makes it noisy?
25. How do production failures become eval cases and a regression gate? What do you have
    to be careful about (PII, deduplication, bias toward loud failures)?

## 22. Exercises

1. Break one line of `padded_prefill` in `batching.hpp`: write `mask(b, i, j) = 1`, so that
   pads are visible, and watch `./run serving/serving_check` fail its static-batching check.
   Then try counting positions from column 0 (`positions[b * W + j] = j`) instead of from each
   row's first token.
2. Break the residual in `accept_reject` of `speculative.hpp` (`residual[t] = ps[i][t]` instead of
   `max(ps[i][t] - qs[i][t], 0)`) and watch the distribution check fail (TV jumps from ~0.02 to
   ~0.16). Then change the 7 in `quant_int4_group` of `quantize.hpp` to 8 and watch the int4 check fail. Why
   does the number 8 not fit into 4 bits?
3. Add **top-p** to the server: validation (`top_p` in $(0, 1]$), sampling in the batcher,
   and a check that batched == unbatched with top-p.
4. Implement **swap** preemption: copy a preempted request's blocks to a second store
   and back, instead of recomputing. Compare the time per preemption with recompute.
5. Implement **prefix caching**: hash each full block of prompt tokens (chained with the
   previous block's hash), keep finished requests' blocks with reference counts, and
   reuse them. Replay a trace where 80% of prompts share a 24-token prefix; measure TTFT
   and the hit rate.
6. Implement **chunked prefill**: admit long prompts 8 tokens per engine step alongside
   the decodes. Measure the p99 TPOT of running requests with and without it on a trace
   with occasional 32-token prompts.
7. **AWQ-lite**: before int4 group quantization, multiply each input channel $i$ of a Linear's
   weights by $(\mathrm{mean} \lvert x_i \rvert)^{0.5}$, the root of its mean activation
   (measured on the training text), and fold the inverse into the previous LayerNorm; measure
   top-1 agreement vs plain int4.
8. Store the **paged KV cache in int8** (values + one scale per token and head) and
   measure greedy agreement with fp32 over 1,000 tokens, plus the memory saved.
9. Log the **mean log-probability** of each generated token (a cheap confidence signal),
   add it to `monitor.hpp`, and check whether it separates the canary from the stable model
   better than `rep4`.
10. **Automatic canary analysis**: in `load_test.hpp`, raise the canary fraction 10% → 30% →
    100% every few seconds unless `monitor.hpp`'s quality-regression rule fires on the log
    so far; then roll back to 0%.
11. Turn `eval_cases.jsonl` into a **regression gate**: a program that replays every case
    against a running server, applies its `check`, and exits non-zero if more than 5%
    still fail. Run it against the stable model and the canary.
12. Add a **latency SLO burn-rate alert** (fraction of requests over 50 ms, 99% target)
    with two windows, and tune the windows so the burst pages but a single slow request
    doesn't.

## 23. Resources

- Kwon et al. (2023), *Efficient Memory Management for Large Language Model Serving with
  PagedAttention* (vLLM, SOSP 2023).
- Yu et al. (2022), *Orca: A Distributed Serving System for Transformer-Based Generative
  Models* (OSDI 2022): iteration-level scheduling and selective batching.
- Leviathan, Kalman & Matias (2023), *Fast Inference from Transformers via Speculative
  Decoding* (ICML 2023).
- Chen et al. (2023), *Accelerating Large Language Model Decoding with Speculative
  Sampling* (DeepMind).
- Dettmers et al. (2022), *LLM.int8(): 8-bit Matrix Multiplication for Transformers at
  Scale*.
- Frantar et al. (2022), *GPTQ: Accurate Post-Training Quantization for Generative
  Pre-trained Transformers*.
- Lin et al. (2023), *AWQ: Activation-aware Weight Quantization for LLM Compression and
  Acceleration*.
- Xiao et al. (2022), *SmoothQuant: Accurate and Efficient Post-Training Quantization for
  Large Language Models*.
- Pope et al. (2022), *Efficiently Scaling Transformer Inference*.
- Williams, Waterman & Patterson (2009), *Roofline: An Insightful Visual Performance
  Model for Multicore Architectures* (Communications of the ACM).
- Beyer, Jones, Petoff & Murphy (eds.) (2016), *Site Reliability Engineering* (the Google
  SRE book), chapter 4 "Service Level Objectives" and chapter 6 "Monitoring Distributed
  Systems"; and Beyer et al. (eds.) (2018), *The Site Reliability Workbook*, chapter 5
  "Alerting on SLOs" (multi-window, multi-burn-rate alerts).
- Agrawal et al. (2024), *Taming Throughput-Latency Tradeoff in LLM Inference with
  Sarathi-Serve* (OSDI 2024): chunked prefill.
- Zheng et al. (2023), *SGLang: Efficient Execution of Structured Language Model
  Programs* (RadixAttention prefix caching).
- Dao et al. (2022), *FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness*; Dao, Haziza, Massa & Sizov (2023), *Flash-Decoding for long-context
  inference* (blog post).
- Shazeer (2019), *Fast Transformer Decoding: One Write-Head is All You Need* (MQA);
  Ainslie et al. (2023), *GQA: Training Generalized Multi-Query Transformer Models from
  Multi-Head Checkpoints*.
- Cai et al. (2024), *Medusa: Simple LLM Inference Acceleration Framework with Multiple
  Decoding Heads*; Li et al. (2024), *EAGLE: Speculative Sampling Requires Rethinking
  Feature Uncertainty*.
- Zhong et al. (2024), *DistServe: Disaggregating Prefill and Decoding for
  Goodput-optimized Large Language Model Serving*.
- Little (1961), *A Proof for the Queuing Formula: L = λW* (Operations Research).
- Kullback & Leibler (1951), *On Information and Sufficiency* (KL divergence).
- Cade Daniel et al. (2023), *How continuous batching enables 23x throughput in LLM
  inference while reducing p50 latency* (Anyscale blog).
- kipply (2022), *Transformer Inference Arithmetic* (blog post); Horace He (2022),
  *Making Deep Learning Go Brrrr From First Principles* (blog post).
- The Prometheus documentation: *Exposition formats* and *Histograms and summaries*;
  the WHATWG HTML Living Standard, *Server-sent events*; RFC 9112, *HTTP/1.1* (chunked
  transfer coding).
