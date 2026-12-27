# Papers: read one core section, implement it, log it

The daily habit: **read one core section of a paper and implement it in code the same
day**. Not skimming abstracts. A paper counts as done only when its key equation or
algorithm runs in this repo, is checked (gradient check, equivalence check or a
reproduced number), and is logged below.

> **How to use this page:** pick the next unchecked row, read only the section named in
> "What to implement", write the code in the module folder listed (or an exercise there),
> run the module's check, then add a line to the log at the bottom.

## Files

| File | What it is |
|------|-----------------|
| `README.md` | This page: the reading list mapped to code, and the implementation log. |

---

## 1. Reading list, mapped to code

"Where" is the folder that implements it (✅ already implemented by the module, so
re-derive it and compare with the code) or the exercise / addition that is your job (🛠).
"Maths first" links to the lessons of the [maths repo](https://github.com/aman1117/math) that the section needs.

### Transformers and modern LLM architecture

| Done | Paper | What to implement | Maths first | Where |
|------|-------|-------------------|-------------|-------|
| [ ] | Vaswani et al. (2017), *Attention Is All You Need* | Scaled dot-product and multi-head attention, sinusoidal positions | [Softmax](https://github.com/aman1117/math/blob/main/exponents_logs/README.md#softmax-temperature-and-log-sum-exp) · [Adding random quantities](https://github.com/aman1117/math/blob/main/expectation/README.md#adding-random-quantities) | ✅ `transformer/` |
| [ ] | Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture* | Pre-LN vs post-LN stability | [Vanishing and exploding gradients](https://github.com/aman1117/math/blob/main/backprop/README.md#vanishing-and-exploding-gradients) | 🛠 `transformer/` exercise 10 |
| [ ] | Sennrich et al. (2016), *Neural Machine Translation of Rare Words with Subword Units* | The BPE merge algorithm | [Codes and compression](https://github.com/aman1117/math/blob/main/information/README.md#codes-and-compression) | ✅ `tokenizer/` |
| [ ] | Radford et al. (2019), *Language Models are Unsupervised Multitask Learners* (GPT-2) | Byte-level BPE with a pre-tokenization regex | [Codes and compression](https://github.com/aman1117/math/blob/main/information/README.md#codes-and-compression) | ✅ `tokenizer/` |
| [ ] | Zhang & Sennrich (2019), *Root Mean Square Layer Normalization* | RMSNorm forward and backward | [Gradients through normalisation](https://github.com/aman1117/math/blob/main/backprop/README.md#gradients-through-normalisation) | ✅ `llama/` |
| [ ] | Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding* | RoPE and its relative-position property | [Rotations and complex numbers](https://github.com/aman1117/math/blob/main/geometry/README.md#rotations-and-complex-numbers) | ✅ `llama/` |
| [ ] | Shazeer (2020), *GLU Variants Improve Transformer* | SwiGLU MLP | [S-curves and non-linearity](https://github.com/aman1117/math/blob/main/functions/README.md#s-curves-and-non-linearity) | ✅ `llama/` |
| [ ] | Shazeer (2019), *Fast Transformer Decoding: One Write-Head is All You Need*; Ainslie et al. (2023), *GQA* | Multi-query / grouped-query attention and KV-cache size | [Matrix multiplication](https://github.com/aman1117/math/blob/main/matrices/README.md#matrix-multiplication) | ✅ `llama/` |
| [ ] | Touvron et al. (2023), *LLaMA: Open and Efficient Foundation Language Models* | The full architecture diff vs GPT-2 | — | ✅ `llama/` |
| [ ] | Fedus et al. (2021), *Switch Transformers* | Top-k routing and the load-balancing loss | [Softmax](https://github.com/aman1117/math/blob/main/exponents_logs/README.md#softmax-temperature-and-log-sum-exp) | ✅ `llama/moe.cpp` |
| [ ] | Kaplan et al. (2020), *Scaling Laws for Neural Language Models*; Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models* | Fit a loss-vs-compute power law on your own small runs | [Power laws](https://github.com/aman1117/math/blob/main/functions/README.md#quadratic-and-power-law-growth) · [Log scales and log-log plots](https://github.com/aman1117/math/blob/main/exponents_logs/README.md#log-scales-and-log-log-plots) | 🛠 `projects/` project 4 |
| [ ] | Dao et al. (2022), *FlashAttention* | Tiled attention with online softmax in C++, checked against plain attention | [Overflow, underflow and safe formulas](https://github.com/aman1117/math/blob/main/numerics/README.md#overflow-underflow-and-safe-formulas) | 🛠 your addition to `transformer/` |
| [ ] | Olsson et al. (2022), *In-context Learning and Induction Heads* | Train a 2-layer model until induction heads form | — | 🛠 `transformer/` exercise 11 |

**Fitting a power law** (scaling laws): the model is $L = a C^{-b}$ for the loss $L$ and the compute $C$. Take logarithms:
$\ln L = \ln a - b \ln C$. That is a straight line in $\ln C$, so fit a line to the logarithms of your measurements; its slope is $-b$.

### Training at scale

| Done | Paper | What to implement | Maths first | Where |
|------|-------|-------------------|-------------|-------|
| [ ] | Micikevicius et al. (2018), *Mixed Precision Training* | fp16 with loss scaling and fp32 master weights | [Floating-point numbers](https://github.com/aman1117/math/blob/main/numerics/README.md#floating-point-numbers) · [Overflow, underflow and safe formulas](https://github.com/aman1117/math/blob/main/numerics/README.md#overflow-underflow-and-safe-formulas) | ✅ `distributed/` |
| [ ] | Kalamkar et al. (2019), *A Study of BFLOAT16 for Deep Learning Training* | bf16 rounding and why it needs no loss scaling | [Floating-point numbers](https://github.com/aman1117/math/blob/main/numerics/README.md#floating-point-numbers) | ✅ `distributed/` |
| [ ] | Li et al. (2020), *PyTorch Distributed: Experiences on Accelerating Data Parallel Training* | DDP with gradient all-reduce, in buckets that overlap with the backward pass | [Stochastic gradients](https://github.com/aman1117/math/blob/main/optimization/README.md#stochastic-gradients) | ✅ `distributed/` |
| [ ] | Rajbhandari et al. (2020), *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* | ZeRO stages 1/2/3 and their memory formulas | [Units and conversions](https://github.com/aman1117/math/blob/main/units/README.md#units-and-conversions) | ✅ `distributed/` |
| [ ] | Shoeybi et al. (2019), *Megatron-LM* | Column/row-parallel MLP and head-parallel attention | [Block matrices](https://github.com/aman1117/math/blob/main/matrices/README.md#special-matrices) | ✅ `distributed/` |
| [ ] | Huang et al. (2019), *GPipe*; Narayanan et al. (2021), *Efficient Large-Scale Language Model Training on GPU Clusters* | Pipeline schedules and the bubble fraction | [Critical path](https://github.com/aman1117/math/blob/main/graphs/README.md#dags-topological-order-and-the-critical-path) | ✅ `distributed/` |
| [ ] | Chen et al. (2016), *Training Deep Nets with Sublinear Memory Cost*; Korthikanti et al. (2022), *Reducing Activation Recomputation in Large Transformer Models* | Activation checkpointing and the activation-memory formula | [Remember instead of recompute](https://github.com/aman1117/math/blob/main/complexity/README.md#remember-instead-of-recompute) | ✅ `distributed/` |

### Fine-tuning and alignment

| Done | Paper | What to implement | Maths first | Where |
|------|-------|-------------------|-------------|-------|
| [ ] | Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models* | LoRA forward/backward, init, scaling, merge | [Low-rank matrices](https://github.com/aman1117/math/blob/main/matrices/README.md#outer-products-and-low-rank-matrices) | ✅ `finetuning/` |
| [ ] | Ouyang et al. (2022), *Training language models to follow instructions with human feedback* | The SFT stage with loss masking | [Cross-entropy and perplexity](https://github.com/aman1117/math/blob/main/information/README.md#cross-entropy-and-perplexity) | ✅ `finetuning/` |
| [ ] | Rafailov et al. (2023), *Direct Preference Optimization* | The DPO loss and its gradient | [KL divergence](https://github.com/aman1117/math/blob/main/information/README.md#kullback-leibler-divergence) · [Optimising under a constraint](https://github.com/aman1117/math/blob/main/optimization/README.md#optimising-under-a-constraint) | ✅ `finetuning/` |
| [ ] | Dettmers et al. (2023), *QLoRA* | NF4 quantization of the frozen base + LoRA | [Quantisation](https://github.com/aman1117/math/blob/main/numerics/README.md#few-bits-quantisation) | 🛠 `finetuning/` exercise |
| [ ] | Zhou et al. (2023), *LIMA: Less Is More for Alignment* | Data-quality ablation on your domain set | [Errors, power and sample size](https://github.com/aman1117/math/blob/main/inference/README.md#errors-power-and-sample-size) | 🛠 `projects/` project 2 |

### Evals

| Done | Paper | What to implement | Maths first | Where |
|------|-------|-------------------|-------------|-------|
| [ ] | Chen et al. (2021), *Evaluating Large Language Models Trained on Code* | The unbiased pass@k estimator | [Choices: combinations](https://github.com/aman1117/math/blob/main/counting/README.md#choices-combinations) · [Estimators: bias and variance](https://github.com/aman1117/math/blob/main/statistics/README.md#estimators-bias-and-variance) | ✅ `evals/` |
| [ ] | Miller (2024), *Adding Error Bars to Evals* | Standard errors, clustered SEs, paired comparisons, power | [The standard error](https://github.com/aman1117/math/blob/main/averages_tails/README.md#the-standard-error) · [Paired comparisons](https://github.com/aman1117/math/blob/main/inference/README.md#less-noise-pairs-strata-and-control-variates) | ✅ `evals/` |
| [ ] | Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* | Pairwise judging, position-swap debiasing, agreement | [Comparing answers and texts](https://github.com/aman1117/math/blob/main/metrics/README.md#comparing-answers-and-texts) | ✅ `evals/` |
| [ ] | Guo et al. (2017), *On Calibration of Modern Neural Networks* | ECE and reliability diagrams | [Calibration](https://github.com/aman1117/math/blob/main/metrics/README.md#calibration) | ✅ `evals/` |

### Retrieval and RAG

| Done | Paper | What to implement | Maths first | Where |
|------|-------|-------------------|-------------|-------|
| [ ] | Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond* | BM25 scoring | [Shared information and rare words](https://github.com/aman1117/math/blob/main/information/README.md#shared-information-and-rare-words) | ✅ `rag/` |
| [ ] | Karpukhin et al. (2020), *Dense Passage Retrieval* | Bi-encoder with in-batch negatives | [The dot product](https://github.com/aman1117/math/blob/main/vectors/README.md#the-dot-product) | ✅ `rag/` |
| [ ] | Oord et al. (2018), *Representation Learning with Contrastive Predictive Coding* | The InfoNCE loss and its gradient | [Gradient of softmax with cross-entropy](https://github.com/aman1117/math/blob/main/backprop/README.md#gradient-of-softmax-with-cross-entropy) | ✅ `rag/` |
| [ ] | Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* | Retrieve → generate with citations | [Conditional probability](https://github.com/aman1117/math/blob/main/probability/README.md#conditional-probability) | ✅ `rag/` |
| [ ] | Jégou et al. (2011), *Product Quantization for Nearest Neighbor Search* | IVF and PQ | [Nearest neighbours](https://github.com/aman1117/math/blob/main/geometry/README.md#nearest-neighbours) | ✅ `rag/` |
| [ ] | Malkov & Yashunin (2018), *HNSW* | A small HNSW graph index, recall vs exact search | [Shortest paths](https://github.com/aman1117/math/blob/main/graphs/README.md#shortest-paths) · [Nearest neighbours](https://github.com/aman1117/math/blob/main/geometry/README.md#nearest-neighbours) | 🛠 `rag/` exercise |
| [ ] | Khattab & Zaharia (2020), *ColBERT* | Late-interaction (MaxSim) reranking as a new stage in `rag/retrieval_eval.cpp` | [Angles and cosine similarity](https://github.com/aman1117/math/blob/main/vectors/README.md#angles-and-cosine-similarity) | 🛠 your addition to `rag/` |
| [ ] | Liu et al. (2023), *Lost in the Middle* | Measure answer quality vs position of the gold chunk | [Comparing two groups](https://github.com/aman1117/math/blob/main/inference/README.md#comparing-two-groups) | 🛠 `rag/` exercise |

### Agents

| Done | Paper | What to implement | Maths first | Where |
|------|-------|-------------------|-------------|-------|
| [ ] | Yao et al. (2022), *ReAct: Synergizing Reasoning and Acting in Language Models* | The thought → action → observation loop | [State machines](https://github.com/aman1117/math/blob/main/graphs/README.md#state-machines) | ✅ `agents/` |
| [ ] | Yao et al. (2024), *τ-bench* | pass^k reliability metric | [Independence and when it fails](https://github.com/aman1117/math/blob/main/probability/README.md#independence-and-when-it-fails) | ✅ `agents/` |
| [ ] | Greshake et al. (2023), *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection* | An injection attack through tool output, and the defense | — | ✅ `agents/` |
| [ ] | Yang et al. (2024), *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering* | Tool design (ACI) ablation on your agent | [Cause or coincidence](https://github.com/aman1117/math/blob/main/inference/README.md#cause-or-coincidence) | 🛠 `projects/` project 3 |

### Serving

| Done | Paper | What to implement | Maths first | Where |
|------|-------|-------------------|-------------|-------|
| [ ] | Pope et al. (2022), *Efficiently Scaling Transformer Inference* | Prefill vs decode cost model, memory-bandwidth bound decode | [Roofline](https://github.com/aman1117/math/blob/main/complexity/README.md#limits-of-parallel-speed-up) | ✅ `serving/` |
| [ ] | Yu et al. (2022), *Orca* | Continuous (iteration-level) batching | [Little's law](https://github.com/aman1117/math/blob/main/queueing/README.md#littles-law) | ✅ `serving/` |
| [ ] | Kwon et al. (2023), *Efficient Memory Management for LLM Serving with PagedAttention* | Paged KV-cache block allocator | [Floor, ceiling and rounding](https://github.com/aman1117/math/blob/main/functions/README.md#floor-ceiling-and-rounding) | ✅ `serving/` |
| [ ] | Leviathan et al. (2023), *Fast Inference from Transformers via Speculative Decoding* | Draft-and-verify with exact rejection sampling | [Sampling from a model](https://github.com/aman1117/math/blob/main/randomness/README.md#sampling-from-a-model) | ✅ `serving/` |
| [ ] | Dettmers et al. (2022), *LLM.int8()* | Absmax int8, the outlier problem | [Quantisation](https://github.com/aman1117/math/blob/main/numerics/README.md#few-bits-quantisation) | ✅ `serving/` |
| [ ] | Frantar et al. (2022), *GPTQ* | Weight quantization of one layer that uses the curvature of the loss (second derivatives), compared with absmax int4 | [Curvature, minima and convexity](https://github.com/aman1117/math/blob/main/derivatives/README.md#curvature-minima-and-convexity) · [Least squares](https://github.com/aman1117/math/blob/main/eigen_svd/README.md#least-squares) | 🛠 your addition to `serving/quantize.hpp` |

## 2. Implementation log

One line per session. Keep it honest: what you implemented, how you checked it, and what
confused you.

| Date | Paper / section | Code (file, function) | Check (how verified) | Notes / open questions |
|------|-----------------|----------------------|----------------------|------------------------|
| YYYY-MM-DD | | | | |
