# Evals: measuring models honestly

A hands-on guide to the part of AI engineering that decides what ships: evaluation.
A from-scratch eval harness (tasks, a model interface, seeds, caching, per-example
logs, error bars, a CI regression gate), the metrics (exact match, F1, pass@k,
bits per byte, calibration), the statistics that tell you whether a difference is
real (bootstrap, paired tests, McNemar, clustered errors, sample-size math), an
LLM-as-a-judge pipeline validated against human labels, contamination detection,
and the ways evals lie to you (Goodhart, test-set reuse, leakage). Everything runs
on this repo's own trained models, so every number below is one you can reproduce.

> **Prerequisite:** [`../transformer/`](../transformer/) (the mini-GPT we evaluate,
> its sampler and its log-probs) and [`../rnn/`](../rnn/) (the char-RNN, the story
> `input.txt`, perplexity). [`../finetuning/`](../finetuning/) is the natural reason
> to be here: every fine-tune needs an eval to say whether it helped. Sections 5–7
> recap the statistics from scratch, so no stats background is assumed.

<!-- maths -->
> **Maths for this module:** [Precision and recall](https://github.com/aman1117/math/blob/main/metrics/README.md#precision-and-recall) (precision, recall, F1) · [Confidence intervals](https://github.com/aman1117/math/blob/main/statistics/README.md#confidence-intervals) (error bars) · [The bootstrap](https://github.com/aman1117/math/blob/main/statistics/README.md#the-bootstrap) (error bars without a formula) · [Less noise: pairs, strata and control variates](https://github.com/aman1117/math/blob/main/inference/README.md#less-noise-pairs-strata-and-control-variates) (paired comparisons) · [Errors, power and sample size](https://github.com/aman1117/math/blob/main/inference/README.md#errors-power-and-sample-size) (how many questions you need) · [Many tests at once](https://github.com/aman1117/math/blob/main/inference/README.md#many-tests-at-once) (trying many prompts) · [Covariance and correlation](https://github.com/aman1117/math/blob/main/expectation/README.md#covariance-and-correlation) (questions that belong together) · [Comparing answers and texts](https://github.com/aman1117/math/blob/main/metrics/README.md#comparing-answers-and-texts) (comparing texts). [Every section, with the lessons that explain it](https://github.com/aman1117/math/blob/main/where_used/ml.md#evals).
<!-- /maths -->

## Files

| File | What it teaches |
|------|-----------------|
| `metrics.hpp`, `metrics.cpp` | Per-example metrics from scratch: exact match, SQuAD normalization, token F1, the unbiased **pass@k** estimator (Chen et al. 2021) and pass^k, perplexity / bits per char / bits per byte, ECE (equal-width and equal-mass bins), reliability-diagram data, Brier, temperature scaling with a hand-derived gradient and Hessian, Cohen's kappa, accuracy SE and Wilson interval. `metrics.cpp` prints worked examples. |
| `eval_stats.hpp`, `eval_stats.cpp` | Is the difference real? CLT and percentile-bootstrap CIs, clustered SE and the cluster bootstrap, paired bootstrap, paired permutation test, McNemar (exact and $\chi^2$), unpaired tests for contrast, minimum detectable effect, required sample size (paired and unpaired), Bonferroni and Holm. |
| `models.hpp`, `models.cpp` | The models under evaluation: `../transformer/` GPT and `../rnn/` RNN trained on demand on the **train split** of the story (plus `gpt-full`, trained on everything = contaminated, and a bigram baseline), behind one `generate / logprobs / next_char_logits` interface. |
| `harness.hpp`, `harness.cpp` | The eval harness: `Task` (JSONL examples, prompt template, call type, scorer, aggregation), deterministic per-example seeds, a response cache keyed on the weight fingerprint, per-example JSONL logs with latency, summary JSON with bootstrap and clustered error bars, and `compare`: a paired test against a baseline that **exits 1 on a significant regression**. |
| `tasks/*.jsonl` | The eval sets: `bpc` (79 sentences), `next_word` (755 words), `calibration` (856 next characters), built from `../rnn/input.txt` by `./run evals/harness build-tasks`; `mc` (42 hand-written multiple-choice items) and `judge_pairs` (40 answer pairs with human verdicts), hand-written. |
| `eval_visual.cpp` | Step-by-step terminal walkthrough: one example from prompt to score (greedy decoding with probabilities, normalization, EM/F1, the log line), the run accumulating its error bar, the bootstrap as a text histogram, and the paired comparison that the CI gate makes. |
| `metrics_check.cpp` | The check program: 46 checks of every metric and test against brute force, simulation or known values (pass@k vs enumerating all subsets, bootstrap coverage $\approx$ 95%, permutation p-values uniform under $H_0$, McNemar on known tables, ECE of a calibrated simulator $\approx 0$, the temperature fit against known answers, kappa on textbook tables, power at the computed $n \approx$ 80%, ...). |
| `judge.hpp`, `judge.cpp` | LLM-as-a-judge: rubric prompts, pairwise and pointwise grading, position-swap debiasing, majority voting, and judge-vs-human agreement (kappa with bootstrap CIs). A deterministic **simulated judge with known biases** by default; any OpenAI-compatible endpoint with `--real` (skips cleanly if unset). |
| `contamination.hpp`, `contamination.cpp` | 13-gram and 8-gram overlap between eval examples and the training text; flags contaminated examples and measures the score gap clean vs contaminated. |
| `loglikelihood.hpp`, `loglikelihood.cpp` | Batched log-likelihood scoring (the lm-evaluation-harness "loglikelihood" request), verified equal to the harness's one-window-per-character scoring; sum vs length-normalized vs PMI scoring of multiple choice; how the perplexity stride changes the number. |
| `make_figures.cpp` → `images/` | Draws every picture in this README from real runs (a few minutes from scratch, with 15 training runs; seconds once `evals/out/` is filled). |

### Suggested order

1. Read sections 1–4 (why, what kinds, the harness, eval sets).
2. Run `./run evals/eval_visual` and press Enter through one example, a run, the
   bootstrap and the CI gate. (The first run trains two small models, ~20 s.)
3. Read section 5, then `./run evals/metrics`. Read sections 6–7, then
   `./run evals/eval_stats` and `./run evals/metrics_check`.
4. Run the harness yourself:
   `./run evals/harness run --task next_word bpc --model gpt rnn bigram`, then
   `./run evals/harness run --task next_word --model gpt@steps=300` and
   `./run evals/harness compare evals/out/next_word/gpt.summary.json evals/out/next_word/gpt_steps300.summary.json; echo $?`.
5. Read sections 8–10 with `./run evals/harness run --task next_word_sample calibration --model gpt rnn`
   and `./run evals/loglikelihood`.
6. Read section 11 and run `./run evals/judge`. Read section 12 and run
   `./run evals/contamination`.
7. Read sections 13–17 (Goodhart, CI gates, online evals, the production loop), then
   answer the interview questions out loud and do the exercises.

To redraw the pictures: `./run evals/make_figures`.

Run everything from the repo root; `./run` builds the program first if needed. Trained
models, cached responses and run logs go to `evals/out/` (ignored by git); delete it to
start from scratch. Training reacts to the last bit of every sum, so another CPU or
compiler gives slightly different models. Numbers that depend on a trained model can
then differ from this page in the second digit. The lessons stay the same.

---

## 1. Why evals are the job

Training a model, writing a prompt, adding retrieval, fine-tuning on domain data:
each of these is a **change**, and the only way to know whether a change helped is to
measure it. That measurement is an eval: a fixed set of inputs, a way to get the
system's outputs, a rule that scores them, and the statistics that say how much to
trust the score. Without one, "it seems better" is a guess made from the five
examples you happened to try.

**Eval-driven development** treats the eval like a test suite: write the eval
first (what does "good" mean here?), make a change, run the eval, keep the change
only if the score moves in the right direction by more than the noise, and add a
new eval case every time you find a failure. Hamel Husain's "Your AI Product Needs
Evals" makes the case for products; frontier labs make it at scale (every model
release ships with dozens of benchmark numbers, and far more internal ones).

This folder's single most important number is in section 3: our mini-GPT gets
**98.9%** of next words right on text it was trained on and **28.7%** on text it was
not. Same model, same metric, different eval set. Everything else in this README is
about not fooling yourself like that, in subtler ways.

## 2. Kinds of evals

| Kind | How it scores | Example | Cost | Weakness |
|------|---------------|---------|------|----------|
| **Unit-style deterministic checks** | code: assertions, regex, JSON schema, does it compile, did the tool call have the right arguments | "output parses as JSON", unit tests for generated code (HumanEval) | ~free, instant | only checks what you can write a rule for |
| **Reference-based** | compare to a gold answer: exact match, F1, BLEU/ROUGE, log-likelihood of the reference | SQuAD, MMLU (multiple choice), our `next_word`, `mc`, `bpc` | cheap | needs references; penalizes valid paraphrases |
| **Model-graded (LLM-as-judge)** | another model scores with a rubric, pointwise or pairwise | MT-Bench, AlpacaEval, our `judge.hpp` | ~1 model call per item | biased (section 11); must be validated against humans |
| **Human** | people label or compare outputs | Chatbot Arena, annotation teams | expensive, slow | humans disagree too; measure inter-annotator kappa |
| **Online A/B** | real users, real outcomes: thumbs, retention, task success | product experiments | needs traffic | slow, noisy, only for things you can ship |

A good eval stack uses all of them: deterministic checks for everything they can
catch, references where answers are crisp, judges for open-ended quality (validated
on a human-labeled set), and online metrics for what users actually experience.
Section 15 puts them in one loop.

## 3. Anatomy of an eval harness

![The eval pipeline](images/pipeline.svg)

**What to look at:** one real example of the `next_word` task going through
`harness.hpp`. The eval set is a JSONL file; a template turns an example into a
prompt; the model is called (through a cache, with a per-example seed, timed); the
raw output `"sun"` is normalized and scored against `"sun."` (strict exact match 0,
normalized 1); every example becomes one JSON line; the run is aggregated with error
bars (held-out accuracy 0.287, 95% CI [0.227, 0.347], clustered SE 0.076); and a
paired comparison against a stored baseline decides whether the change can ship.
Only the orange boxes change between two runs you compare. (CI is short for **confidence
interval**: if we repeated the whole eval with new questions many times, about 95 of 100
such intervals would contain the true accuracy. Section 6 explains it and the SE.)

The two pieces that everything else is built on (`models.hpp` and `harness.hpp`):

```cpp
class Model {  // anything with these three functions can be evaluated
  public:
    virtual std::vector<std::string> generate(const std::string& prompt, const GenerateOptions& o = {}) = 0;
    /// log p(continuation[i] | prompt + continuation[:i]) for every character i, in nats.
    virtual std::vector<double> logprobs(const std::string& prompt, const std::string& continuation) = 0;
    /// The scores of the character after each prompt: (prompts, V).
    virtual ArrD next_char_logits(const std::vector<std::string>& prompts) = 0;

    std::string name;
    std::string fingerprint;  ///< changes whenever the weights change (cache key)
};

struct Task {
    std::string name, file, description;  // tasks/<file>: one example per line
    std::string prompt;  ///< template: "{context}" is replaced by that field of the example
    Call call;           // generate, logprobs, choices or next_char
    std::function<Json(const Json& example, const Json& response)> scorer;  ///< -> {"score": ..., details}
    std::function<Json(const Records&)> aggregate;                          ///< -> corpus-level metrics
    std::string metric;  ///< what "score" means
    bool higher_is_better = true;
    std::optional<GenerateOptions> sampling;  // e.g. n = 20, temperature = 1.0, stop = " \n"
};
```

Design decisions that matter in real harnesses too:

- **Per-example seeds** `crc32(task | id | run seed)`: an example's samples do not
  change when you add, remove or reorder other examples.
- **A response cache keyed on everything that affects the answer**: weight
  fingerprint, call type, prompt, sampling parameters, seed, and a `CACHE_VERSION`.
  While building this folder, changing the sampler's code silently returned the old
  cached samples, because the weights had not changed. The version constant exists
  because of that bug.
- **Per-example logs** (`evals/out/<task>/<model>.jsonl`: input, output, target,
  score, latency, cached). Aggregates tell you *whether*; examples tell you *why*.
  You will read these more than any summary.
- **The summary records what was evaluated**: model fingerprint, seed, and a hash of
  the task file *and* the task definition (template, call, sampling parameters, split
  filter). `compare` refuses to compare runs on different eval sets. The definition is
  in the hash because of a second bug: restricting `next_word_sample` to held-out words
  left the file unchanged, and a stale 755-example run was silently reused.

### The models and the data in this folder

The story in `../rnn/input.txt` has 24 paragraphs. Paragraphs 0–16 (2,786
characters) are the **train split**; paragraphs 17–23 (1,112 characters) are
**held out**: no model except `gpt-full` ever trains on them. Every task file tags
each example `train` or `heldout`, and the harness reports both.

| model spec | what it is |
|------------|-----------|
| `gpt` | `../transformer/transformer.hpp`, default settings (2 layers, $d = 64$, 107,776 parameters, 2,000 steps), train split |
| `gpt@steps=300`, `gpt@seed=1`, ... | the same recipe with options changed: an under-trained model, another seed |
| `gpt-full` | the same, trained on the **whole** story (identical to `../transformer/model.bin`) |
| `rnn` | the loop and settings of `../rnn/rnn.hpp` ($H = 100$, 10,000 Adagrad steps), train split |
| `bigram` | a smoothed character-bigram table: the "is it better than trivial?" baseline |

`./run evals/harness run --task next_word bpc calibration mc --model gpt rnn bigram gpt-full gpt@steps=300`
(held-out split; `next_word`, `calibration` and `mc` higher is better, `bpc` lower is better):

| model | next_word EM ($n = 216$) | bpc, bits/char (21 sentences) | calibration top-1 ($n = 556$) | ECE | mc acc ($n = 15$) |
|-------|-----------------------|-------------------|------------------|-----|-----|
| `gpt` | **0.287** [0.227, 0.347] | 4.373 | **0.610** | 0.290 | 0.133 |
| `gpt@steps=300` | 0.134 [0.093, 0.181] | **2.656** | 0.473 | 0.049 | 0.133 |
| `rnn` | 0.111 [0.069, 0.153] | 3.089 | 0.478 | 0.129 | 0.200 |
| `bigram` | 0.157 [0.111, 0.208] | 3.225 | 0.340 | **0.026** | 0.133 |
| `gpt-full` (contaminated) | 0.972 | 0.034 | 0.987 | 0.016 | 1.000 |
| uniform guessing | — | $\log_2 44 = 5.459$ | — | — | 0.25 |

On the **train** split `gpt` scores 0.989 next-word accuracy and 0.016 bits/char:
it has memorized its 2,786 training characters. On held-out text it is the most
*accurate* model and simultaneously the *worst* at bits per character but for
uniform guessing, because it is very sure of itself even when it is wrong (mean
confidence 0.90 at an accuracy of 0.61, section 10). Which model is "best" depends on
the metric, which is why you pick the metric that matches the decision you are making,
before you look at the results.

## 4. Building an eval set

The eval set is the specification. Where the examples come from decides what the
number means.

- **Sample from production.** The distribution that matters is your users' inputs.
  Pull a random sample of real logs (stratified by product surface, language,
  customer), strip PII, label it. A benchmark is someone else's distribution.
- **Add edge cases on purpose.** Empty inputs, very long inputs, adversarial and
  ambiguous ones, other languages, the questions where the right answer is "I don't
  know" (our judge set has two: the keeper's name and the girl's age are never given).
  Tag them so you can report them separately: an average hides tails.
- **Golden sets.** A small (50–500), carefully labeled, version-controlled set that
  every change must pass. Labels reviewed by two people, disagreements adjudicated,
  kappa recorded (section 11). Never train or tune prompts on it.
- **Splits.** Like training data: a **dev** set you look at and iterate on, and a
  **test** set you touch rarely (section 13). Split by *group* (user, document,
  conversation), not by example, or near-duplicates leak across (section 12).
- **Size from the math, not from a round number.** To see a 3-point difference
  between two models at ~70% accuracy you need hundreds to thousands of questions
  (section 7: 795 paired questions for our real 3.7-point gap). Decide the smallest
  difference you care about, then compute $n$.
- **Version everything**: the eval file's hash goes into every result (`task_sha1`),
  so a number is always attached to the exact set it was computed on.

How our sets were built: `./run evals/harness build-tasks` cuts the story into sentences
(`bpc`), words (`next_word`: the 64 characters before each word as the prompt, the
next whitespace-delimited token as the target) and characters (`calibration`, every
other held-out character plus 300 random training characters). `mc.jsonl` and
`judge_pairs.jsonl` are hand-written: that is what most real eval sets are.

## 5. Metrics for one example: matching answers

**Exact match** is the strictest reference metric: `pred == gold`. It is almost
always too strict, because of formatting: our GPT answers `sun` where the story has
`sun.`. So everyone normalizes first. The SQuAD normalization (Rajpurkar et al. 2016),
reproduced in `normalize_answer` (`metrics.hpp`):

```
lowercase → remove punctuation → remove the words a / an / the → collapse whitespace
```

**Token F1** gives partial credit for overlapping words (with multiplicity). Example: the
prediction is "a jar of honey", the gold answer is "honey". The article goes first, which
leaves three predicted words (jar, of, honey), and one of them is right: precision $\tfrac{1}{3}$.
The gold answer has one word, and it was found: recall 1.

```math
\begin{aligned}
\text{precision} &= P = \frac{\lvert \text{pred} \cap \text{gold} \rvert}{\lvert \text{pred} \rvert} \qquad \text{recall} = R = \frac{\lvert \text{pred} \cap \text{gold} \rvert}{\lvert \text{gold} \rvert} \\
F_1 &= \frac{2 \cdot P \cdot R}{P + R} && \text{"a jar of honey" vs "honey": } P = \tfrac{1}{3},\ R = 1 \to 0.50
\end{aligned}
```

Why not the ordinary average of $P$ and $R$? A system that returns everything has recall 1
and precision 0.01. The average says 0.505, $F_1$ says 0.02: it is only high if both are.

`./run evals/metrics` prints worked cases. On our runs (held-out `next_word`):

| model | strict EM | normalized EM (ours: no article removal) | SQuAD EM (removes a/an/the) |
|-------|-----------|------------------|----------|
| `gpt` | 0.269 | 0.287 | 0.287 |
| `rnn` | 0.111 | 0.111 | 0.120 |
| `bigram` | 0.139 | 0.157 | **0.190** |

Two lessons, both real. Normalization is worth 1.9 points for `gpt` (4 answers:
`book.`/`book`, `sun`/`sun.`, `book`/`book.`, `village.`/`village,`). And the **article trap**: when
the gold answer is itself an article, SQuAD normalization maps `a` and `the` both to
the empty string and counts them equal. The bigram model, which answers `the` a lot,
gets 7 of its held-out answers "right" that way (+3.2 points); the RNN gets 2. Our
`next_word` task therefore normalizes *without* removing articles. Every
normalization rule is a modeling decision; check it on your own data.

Rules of thumb: use exact match (after normalization) when answers are short and
canonical (a number, a name, a multiple-choice letter), F1 for short spans, and a
deterministic check (parse, execute, compare) whenever the answer can be verified,
which is why pass@k on unit tests (section 8) became the standard for code.

## 6. Error bars: how sure is one number?

An eval score is a **mean over a sample of questions**, so it has sampling error,
exactly like a poll. How big is it? Suppose each question's score $s_i$ (0/1, or any
number) is an independent draw from the "question distribution", and its **variance**
(the average squared distance from the mean) is $\sigma^2$. Independent variances add up, so
the sum of $n$ scores has the variance $n \sigma^2$. Dividing the sum by $n$ divides its variance
by $n^2$. The mean therefore has the variance $\sigma^2 / n$, and its typical error, the
**standard error** (SE), is $\sigma / \sqrt{n}$. The **central limit theorem** (CLT) adds the shape: the
mean of many draws follows a bell curve, and 95% of a bell curve lies within 1.96
standard deviations of its middle.

```math
\begin{aligned}
\text{mean} \quad \bar{s} &= \frac{1}{n} \sum_i s_i && \text{scores } s: (n,) \\
\text{SE} &= \frac{\mathrm{std}(s)}{\sqrt{n}} && \text{for 0/1 scores: } \sqrt{p (1 - p) / n} \\
\text{95\% CI} &\approx \bar{s} \pm 1.96 \cdot \text{SE}
\end{aligned}
```

For 0/1 scores: the score is 1 with chance $p$ and 0 otherwise, so its variance is
$p (1 - p)^2 + (1 - p) p^2 = p (1 - p)$. For `gpt`, $p = 0.287$ and $n = 216$ give
$\text{SE} = \sqrt{0.287 \cdot 0.713 / 216} = 0.031$.

Miller (2024), "Adding Error Bars to Evals", makes the point that most published
eval numbers omit this, and that many leaderboard gaps are inside it.

![CI width vs n](images/ci_width.svg)

**What to look at:** left, the half-width of the 95% CI shrinks like $1/\sqrt{n}$: $4\times$ the
questions for half the width. Black dots are real: bootstrap CIs of random subsets of
our `gpt` held-out `next_word` results (accuracy 0.29) are $\pm 17.1$ points at $n = 25$,
$\pm 12.2$ at 50, $\pm 8.7$ at 100 and $\pm 6.0$ at the full 216. Right: how many questions
you need to *detect* a difference (next section). Paired designs need far fewer. A
difference is harder to see than one score is to measure: our 42-question `mc` set gives
one model $\pm 14$ points at 70% accuracy, but it can only reliably tell apart models that
differ by about 28 points, or by 14 to 24 points in a paired test (if the models disagree
on 10% to 30% of the questions). `./run evals/eval_stats` prints these numbers.

### The bootstrap

When there is no formula (F1, a median, bits/char as a ratio of sums, kappa), the
**bootstrap** (Efron & Tibshirani 1993) estimates how much the statistic would jump around
if we could draw new questions again and again (its **sampling distribution**). We can't
draw new questions, so our sample plays the role of all questions, and we draw from the
sample. With the scores 1, 0, 1, 1, a resample can be (1, 1, 1, 1) with the mean 1, or
(0, 1, 0, 1) with the mean 0.5:

```
for b in 1..B:  draw n examples WITH replacement → compute the statistic → θ_b
```

```math
\text{95\% CI} = \big[\text{2.5th percentile of } \theta,\ \text{97.5th percentile of } \theta\big] \qquad \text{(the percentile bootstrap)}
```

![Bootstrap distribution](images/bootstrap.svg)

**What to look at:** left, 10,000 resamples of the 216 held-out answers of `gpt`:
the percentile CI [0.227, 0.347] matches the CLT interval [0.227, 0.348]
(`eval_visual.cpp` step 3 draws it in the terminal). Right, the catch: our questions
come in **7 paragraphs**, and questions from the same paragraph succeed or fail
together (the last paragraphs repeat the start of the story, section 12).
Resampling *paragraphs* instead of questions gives [0.164, 0.483].

One trap: if all scores are equal, every resample is equal too, and the interval has the
width 0. That is not certainty. Section 9 shows what to use instead.

### Clustered standard errors

Real eval sets are full of groups: several questions per reading passage, several
turns per conversation, several test cases per coding problem. Miller (2024, eq. 4)
gives the cluster-robust SE: sum the deviations inside each cluster before squaring,

```math
\text{SE}_{\text{clustered}} = \frac{1}{n} \sqrt{\sum_{\text{clusters } c} \Big( \sum_{i \in c} (s_i - \bar{s}) \Big)^2}
```

Why before squaring? $(a + b)^2 = a^2 + b^2 + 2ab$. For independent questions the products
$2ab$ average out to 0; for questions that succeed together they are positive. Example:
two groups with the scores (1, 1) and (0, 0). The naive SE is $0.5 / \sqrt{4} = 0.25$, the
clustered one is $\tfrac{1}{4} \sqrt{1^2 + 1^2} = 0.35$. That is the SE of *two* questions, and two is
how many independent pieces of information we have.

The clustered SE equals the ordinary SE when every cluster has one question, and grows when
cluster members are correlated. For `gpt` on held-out `next_word`: naive SE 0.031,
clustered SE **0.076**, $2.5\times$ wider. `metrics_check.cpp` simulates clustered data and
confirms the clustered SE matches the true spread of the mean (ratio 0.97) while the
naive SE underestimates it (ratio 0.73). Honest caveat: with only 7 clusters, any
cluster-based error bar is itself very uncertain; the fix is more groups, not a
better formula. `harness.hpp` reports the clustered SE for every run (`cluster` =
paragraph).

## 7. Comparing two models: paired tests and how many examples you need

The question you actually ask is not "what is A's score?" but "is B better than A?".
Both models answer the **same** questions, and question difficulty is shared: the
hard questions are hard for both. A **paired** analysis looks at the per-question
differences $d_i = s_{B,i} - s_{A,i}$, where that shared difficulty cancels. Four questions as an
example: A = (1, 1, 0, 0), B = (1, 1, 0, 1). Each model's score changes a lot from question
to question, but the differences are (0, 0, 0, 1). The **covariance** measures how much two
scores go up and down together (the **correlation** is the same on a scale from -1 to 1),
and it is subtracted twice:

```math
\mathrm{Var}(\bar{s}_B - \bar{s}_A) = \mathrm{Var}(\bar{s}_A) + \mathrm{Var}(\bar{s}_B) - 2\,\mathrm{Cov}(\bar{s}_A, \bar{s}_B) \qquad \text{the covariance is the gift}
```

Two words first. The **null hypothesis** $H_0$ says: there is no real difference. The
**p-value** $p$ says how often luck alone would then give a difference at least as big as
ours. A small $p$ means that luck is a poor explanation.

Three paired tools, all in `eval_stats.hpp`:

- **Paired bootstrap**: resample questions (keeping each A/B pair together), recompute
  $\mathrm{mean}(d)$. CI of the difference.
- **Paired permutation (sign-flip) test**: under $H_0$ "A and B are exchangeable", each
  $d_i$ could have had either sign; $p$ = fraction of random sign patterns whose
  $\lvert \mathrm{mean} \rvert$ is at least the observed one.
- **McNemar's test** for 0/1 scores: only the **discordant** questions matter.
  With $b$ = "only A right" and $c$ = "only B right", under $H_0$ each discordant question
  is a fair coin: $b \sim \mathrm{Binomial}(b + c, \tfrac{1}{2})$, $p = 2 \cdot P(X \le \min(b, c))$, capped at 1.
  Example: `gpt` and `gpt@seed=2` disagree on 23 questions, 8 against 15. A fair coin
  shows 8 or fewer heads in 23 throws with chance 0.105, and we count both directions: $p = 0.21$.

![Paired vs unpaired](images/paired_power.svg)

**What to look at:** left, four real pairs of models on the same 216 held-out
questions. `gpt@seed=1` vs `gpt`: per-question scores correlate 0.74, and the paired
SE of the difference is 0.022 vs 0.044 unpaired: half the noise, which is like
having $4\times$ the questions. For the very different `gpt@steps=300` (correlation 0.17)
pairing helps much less (0.035 vs 0.039). Right: **power**, the chance to get $p < 0.05$ when
the difference is real. The real difference here is the 3.7-point gap between
`gpt@steps=1500` and `gpt@steps=1000,seed=1`, and we resample their paired results.
McNemar reaches 80% at **$n = 800$** questions. The unpaired z-test (the difference divided
by its unpaired SE, compared with 1.96) has 31% power there, on the very same data, and
needs more than twice as many. `required_n_paired(0.037, 0.139)` predicts 795 from the
formula below, which `metrics_check.cpp` also verifies by simulation. If each model got
its own questions, `required_n_unpaired(0.264, 0.301)` says 2,318 for each of them.

`./run evals/harness compare evals/out/next_word/gpt.summary.json evals/out/next_word/gpt_seed1.summary.json`:

```
compare next_word on split 'heldout': 216 paired examples (metric: exact match (normalized); higher is better)
  base                gpt: 0.2870
  new          gpt@seed=1: 0.2824
  new - base = -0.0046   paired bootstrap 95% CI [-0.0463, +0.0370]
  both right 50, only base right 12, only new right 11, both wrong 143
  McNemar (exact) p = 1   (an unpaired test would give p = 0.915; score correlation 0.74)
  smallest change this comparison can reliably detect (80% power): ±0.0623
  DECISION: NO SIGNIFICANT CHANGE at alpha = 0.05 -> CI gate PASS (exit 0)
```

These two seeds of the same recipe score almost the same, although they disagree on 23
questions. A third one, `gpt@seed=2`, gets 0.319: 3.7 points between the best and the
worst seed, and not even that is significant ($p = 0.15$). Seed noise is a real source of
variance (train several seeds before claiming a training change helped; Madaan et al.
2024 quantify this for LLM benchmarks).

### How many examples?

The idea first. To be significant at the 5% level, the measured gap must be at least
$z_a = 1.96$ standard errors. The measured gap scatters around the true one, so if it should
get there in 80% of all evals, the true gap must be another $z_b = 0.84$ standard errors
larger: $1.96 + 0.84 = 2.8$ in total. With the paired SE, $\mathrm{sd}(d) / \sqrt{n}$, this is the last
line below; solved for $n$ it gives a sample size. The other two lines are the same idea
with more exact variances:

```math
\begin{aligned}
n &= \frac{\big(z_a \sqrt{2 \bar{p} \bar{q}} + z_b \sqrt{p_1 q_1 + p_2 q_2}\big)^2}{(p_1 - p_2)^2} && \text{unpaired, accuracy } p_1 \text{ vs } p_2 \text{, per model} \\
n &= \frac{\big(z_a \sqrt{\psi} + z_b \sqrt{\psi - \delta^2}\big)^2}{\delta^2} && \text{paired (McNemar), gain } \delta \text{, discordant } \psi \text{ (Connor 1987)} \\
\text{MDE} &= \frac{(z_a + z_b) \cdot \mathrm{sd}(d)}{\sqrt{n}} && \text{minimum detectable effect, paired}
\end{aligned}
```

Here $q = 1 - p$, $\bar{p}$ is the average of $p_1$ and $p_2$, $\psi$ is the fraction of questions on which
the models disagree, and $\delta$ is the accuracy gain.

`./run evals/eval_stats`: at 70% accuracy, detecting +5 points takes 1,251 questions
per model unpaired, but 312 paired if the models disagree on 10% of questions. The
`compare` command prints the MDE of every comparison, so "no significant change"
always comes with "...and this test could only have seen changes larger than X".

### Many comparisons

Compare 20 prompt variants at $\alpha = 0.05$ and, on average, one will "win" by chance. The
chance of at least one false win is $1 - 0.95^{20} = 0.64$ (if the tests are independent).
Control this family-wise error: **Bonferroni** rejects $p_i < \alpha / m$. It works because the
chance that at least one of $m$ things happens is at most the sum of their chances,
$m \cdot \alpha / m = \alpha$. **Holm** (1979) sorts the p-values and compares the $i$-th smallest with
$\alpha / (m - i + 1)$, stopping at the first failure. It gives the same guarantee
([proof](https://github.com/aman1117/math/blob/main/inference/README.md#many-tests-at-once)) and is
never less powerful. For $p = [0.01, 0.015, 0.03, 0.2]$,
Bonferroni rejects one, Holm two (`./run evals/eval_stats`). Better still: decide the one primary
metric before running, and treat the rest as exploratory.

## 8. pass@k, pass^k and sampling variance

With sampling (temperature > 0) every run gives different outputs, so a single sample
per question measures a random variable. For tasks with a verifier (unit tests,
exact answers), Chen et al. (2021) define **pass@k** $= P(\text{at least one of } k \text{ samples is correct})$.
Estimating it with exactly $k$ samples is high-variance; instead draw
$n \ge k$ samples and count the $c$ correct ones. Now pick $k$ of the $n$ samples at random: there
are $\binom{n}{k}$ ways, and $\binom{n - c}{k}$ of them contain only failures. This gives an **unbiased**
estimator, one that is right on average:

```math
\text{pass@}k = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} = 1 - \prod_{i = n - c + 1}^{n} \left(1 - \frac{k}{i}\right)
```

Example: $n = 4$, $c = 1$, $k = 2$ gives $1 - \tfrac{3}{6} = 0.5$. The shortcut $1 - (1 - \tfrac{1}{4})^2 = 0.44$ is too low on
average. The product takes the successes out of the pool one by one. For $n = 4$, $c = 2$,
$k = 1$: $(1 - \tfrac{1}{3})(1 - \tfrac{1}{4}) = \tfrac{1}{2}$, the same as $\binom{2}{1} / \binom{4}{1}$.

```cpp
inline double pass_at_k(i64 n, i64 c, i64 k) {  // metrics.hpp
    if (n - c < k) return 1.0;  // every k-subset contains a correct sample
    double all_wrong = 1.0;
    for (i64 i = n - c + 1; i <= n; ++i) all_wrong *= 1.0 - static_cast<double>(k) / static_cast<double>(i);
    return 1.0 - all_wrong;
}
```

The product form never builds $\binom{n}{k}$, which is too large for a `double` at $n = 3{,}000$, $k = 300$.

For agents, the opposite question matters: does it work **every** time? **pass^k**
$= P(\text{all } k \text{ attempts succeed}) = p^k$ (τ-bench, Yao et al. 2024), estimated without bias
by $\binom{c}{k} / \binom{n}{k}$. A 90%-reliable step fails at least once in 10 tries 65% of the
time: $1 - 0.9^{10} = 0.65$, because "at least one failure" is the opposite of "ten successes"
(see [`../agents/`](../agents/)).

![pass@k](images/pass_at_k.svg)

**What to look at:** left, the textbook curves for a single question with success
rate $p$. Right, real: `next_word_sample` draws 20 next words at temperature 1 for each
of the 216 held-out words. `gpt`: pass@1 0.282, pass@5 0.342, pass@20 0.375, while
pass^5 = 0.220 and pass^20 = 0.162. The dotted lines are what you would predict from
pass@1 alone if every word were equally hard, $1 - (1 - 0.282)^{20} = 0.999$: the real
0.375 is far lower because the model's per-word success rates are extreme (it either
knows the word or does not; more samples cannot fix the second kind). An extreme
example: half of the words have $p = 1$ and half have $p = 0$. Then pass@20 is 0.5, but the
average $p = 0.5$ predicts $1 - 0.5^{20} = 0.999999$. The curve bends downwards, so averaging first
and then applying the formula gives too much (Jensen's inequality). `rnn` gains
more from sampling ($0.042 \to 0.194$) because its distribution is flatter.

`metrics_check.cpp` verifies the estimator against enumerating every $k$-subset of $n$
samples ($n \le 8$), against 200,000 Monte Carlo draws, and against exact big-integer
arithmetic at $n = 3{,}000$.

## 9. Likelihood evals: perplexity, bits per byte, multiple choice

A language model assigns a probability to every continuation, so the cheapest eval
needs no generation at all:

```math
\begin{aligned}
\text{NLL} &= -\sum_t \log p(x_t \mid x_{\lt t}) \quad \text{(nats)} & \text{perplexity} &= \exp(\text{NLL} / n_{\text{tokens}}) \\
\text{bits per char} &= \text{NLL} / \ln 2 / n_{\text{chars}} & \text{bits per byte} &= \text{NLL} / \ln 2 / n_{\text{bytes}}
\end{aligned}
```

Dividing by $\ln 2$ only changes the unit, because $\log_2 x = \ln x / \ln 2$. One bit is the answer to
one fair yes/no question; it equals 0.693 nats.

Perplexity per *token* depends on the tokenizer (a model with bigger tokens has fewer,
harder predictions), so it can't compare models with different vocabularies. **Bits
per byte** can: every tokenizer must eventually explain the same UTF-8 bytes. Our
text is ASCII, so bits/char = bits/byte here; `metrics_check.cpp` checks the
conversions, including a per-token perplexity → bits/byte conversion.

`bpc` scores each held-out sentence given the 64 characters before it (with a sliding
32-character window). Results are in section 3: `gpt` 4.373 bits/char, near the
5.459 of uniform guessing, because confident mistakes cost many bits: its worst
held-out sentence, "Rain.", costs 17.04 bits per character.

### Scoring multiple choice by log-likelihood

MMLU, HellaSwag, ARC and most "accuracy" benchmarks of base models are scored without
generating: compute $\log p(\text{choice} \mid \text{context})$ for each choice and pick the max. This is
the lm-evaluation-harness "loglikelihood" request, implemented in
`loglikelihood.hpp` and in the harness `mc` task. The choice of *how* to aggregate
the per-token log-probs changes the answer:

| rule | score of a choice | pitfall |
|------|-------------------|---------|
| sum (lm-eval `acc`) | $\sum \log p$ | every extra token costs probability: long answers lose |
| mean (lm-eval `acc_norm` divides by the length in characters) | $\sum \log p / \text{length}$ | removes the length penalty; favours long fluent wrong answers |
| PMI / unconditional | $\sum \log p(c \mid \text{ctx}) - \sum \log p(c \mid \text{neutral})$ | rewards what the *context* made likely; noisy for short choices |

PMI is short for pointwise mutual information. A difference of logs is the log of a ratio:
it says how many times more likely the context makes the choice.

`./run evals/loglikelihood`, part 3 (42 items; in brackets the 95% Wilson interval):

```
  model                      sum (acc)     mean (acc_norm)                 pmi              greedy
  gpt               0.690 [0.54, 0.81]  0.714 [0.56, 0.83]  0.690 [0.54, 0.81]  0.667 [0.52, 0.79]
  gpt@steps=300     0.286 [0.17, 0.44]  0.524 [0.38, 0.67]  0.405 [0.27, 0.56]  0.000 [0.00, 0.08]
  gpt-full          1.000 [0.92, 1.00]  0.976 [0.88, 1.00]  0.905 [0.78, 0.96]  0.952 [0.84, 0.99]
```

Why not $\pm 1.96 \cdot \text{SE}$? For 0 of 42 right, $\sqrt{p (1 - p) / n}$ is 0, and a bootstrap interval has the
width 0 too. That is not certainty: a model that is right 8.4% of the time still gets 0 of
42 in one of 40 evals ($0.916^{42} = 0.025$). The **Wilson interval** (`wilson_interval` in
`metrics.hpp`) takes this into account. A rule of thumb for 0 of $n$: the true rate is at most
about $3 / n$.

For `gpt@steps=300`, on the 17 questions whose right answer is the longest choice,
sum-scoring gets 0.12 and mean-scoring 0.53. For `gpt-full`, which knows every
answer, mean and PMI scoring *lose* points the sum gets right. No rule is free:
report which one you used, and never compare an `acc` with an `acc_norm`.

**Equivalence check** (part 1): all 168 (context, choice) requests, 1,179 characters, go
through the model as padded batches, one window per character. Every log-prob equals the
one from the harness, which scores one request at a time: the largest difference is
**0**, because the causal mask hides the padding completely. Part 2 implements
lm-eval's request layout (one row per request: the last $T + 1$ characters of context +
continuation, and a mask on the continuation): 168 rows instead of 1,179, identical
results when the request fits the window, but our 48-character contexts don't fit in 33
characters, so the first characters of each choice see less context, and sums differ by up
to 9.60 nats (no decision changed here).

### The stride pitfall

Part 4 of `loglikelihood.cpp` scores the same text with the same weights three ways
(ctx = how many characters a scored character sees on average):

```
  model            text                stride 32           stride 16            stride 1
  gpt              held-out     4.113 (ctx 16.4)    4.467 (ctx 24.5)    4.348 (ctx 32.0)
  gpt              train        0.292 (ctx 16.5)    0.018 (ctx 24.5)    0.016 (ctx 32.0)
  gpt@steps=300    held-out     2.555 (ctx 16.4)    2.544 (ctx 24.5)    2.616 (ctx 32.0)
```

Where the averages come from: in a window of 32, the characters see 1, 2, ..., 32
characters, 16.5 on average. With stride 16 only the second half of each window is
scored, which sees 17 to 32 characters, 24.5 on average.

Non-overlapping windows (stride $= T$, what `evaluate()` in
`../transformer/transformer.hpp` does) give the first characters of each window almost no
context: on training text that makes the number **$18\times$ worse** (0.292 vs 0.016).
On held-out text the memorizing `gpt` is not even monotonic in context. Long-context
models are usually reported with a sliding window; always say which stride you used.

## 10. Calibration: is 90% confident right 90% of the time?

A model is **calibrated** if, among all predictions made with confidence $\approx q$, a
fraction $\approx q$ are correct. It matters whenever a probability is used for a decision:
abstaining when unsure, routing to a human, ranking, or as the judge's confidence.

Reliability diagram: bin predictions by confidence, plot accuracy vs mean confidence per bin.

```math
\begin{aligned}
\text{ECE} &= \sum_{\text{bins } b} \frac{n_b}{N} \cdot \big\lvert \text{accuracy}_b - \text{confidence}_b \big\rvert && \text{(Naeini et al. 2015; Guo et al. 2017)} \\
\text{Brier} &= \mathrm{mean}\big((\text{confidence} - \text{correct})^2\big) && \text{multi-class: }\,\mathrm{mean} \textstyle\sum_{\text{classes } c} (p_c - \mathrm{onehot}_c)^2
\end{aligned}
```

Equal-width bins split $[0, 1]$ into 10 intervals; equal-mass bins put the same number
of predictions in each. When predictions pile up near 1 (as ours do), equal-width
bins are nearly empty except the last; equal-mass bins are less noisy.

![Reliability diagrams](images/reliability.svg)

**What to look at:** next-character predictions on held-out text (the `calibration`
task, split into two halves). Left, `gpt` is wildly overconfident: mean confidence
0.897, accuracy 0.597, ECE 0.300; 198 of 278 predictions sit in the top bin. Both
binnings give the same ECE: when every bin is overconfident, ECE is simply
$\text{mean confidence} - \text{accuracy}$. (Without the absolute values, the sum over the bins is
exactly this difference. If all its terms have the same sign, the absolute values change
nothing: $0.897 - 0.597 = 0.300$.) Middle, **temperature scaling** (Guo et al. 2017): divide the
logits by one scalar $T$ fit on the *other* half by minimizing NLL. $T = 2.77$ cuts ECE
to 0.069 and NLL from 2.95 to 1.65 nats, with the same accuracy (dividing logits by
$T$ never changes the argmax). Right, the under-trained `gpt@steps=300`: less accurate
(0.468) but nearly calibrated (ECE 0.071).

Temperature scaling is one parameter, so `fit_temperature` (`metrics.hpp`) uses **Newton's
method** on $\beta = 1/T$: repeat $\beta \leftarrow \beta - \text{slope} / \text{curvature}$. The slope and the curvature of the
NLL are derived by hand. $\mathrm{logsumexp}(x) = \ln \sum_i e^{x_i}$ is the log of the softmax
denominator. The derivative of $\mathrm{logsumexp}(\beta z)$ with respect to $\beta$ is
$\sum_i z_i e^{\beta z_i} / \sum_j e^{\beta z_j}$: the average of the logits $z$ with the softmax
probabilities $p$ as weights, written $\mathbb{E}_p[z]$. Differentiate once more, and you get
$\mathrm{Var}_p(z)$, the variance of the logits under the same weights:

```math
\begin{aligned}
\mathrm{NLL}(\beta) &= \mathrm{mean}\big[-\beta z_y + \mathrm{logsumexp}(\beta z)\big] \\
\frac{d\,\mathrm{NLL}}{d\beta} &= \mathrm{mean}\big[\mathbb{E}_p[z] - z_y\big] \\
\frac{d^2\,\mathrm{NLL}}{d\beta^2} &= \mathrm{mean}\big[\mathrm{Var}_p(z)\big] \ge 0
\end{aligned}
```

The curvature is never negative, so the NLL is **convex** in $\beta$: there is one valley and no
second one to get stuck in. But a full Newton step can still jump *across* the valley. An
earlier version of `fit_temperature` always took the full step. On exactly these logits it
jumped back and forth between two points for ever, and returned the last one as if nothing
had happened. The fix: halve the step while the loss goes up. `metrics_check.cpp` compares
both derivatives with finite differences (errors below 3e-10), recovers a known $T = 2.0$
(fit: 1.970), and has a case where full steps fail.

Over-training made this model overconfident; large pretrained LLMs are often well
calibrated on next tokens, and RLHF tends to make them overconfident again (the
GPT-4 technical report shows this).

## 11. LLM-as-a-judge, and how to trust it

For open-ended outputs (summaries, chat answers, agent trajectories), you often can't
write a reference or a rule, so you ask a strong model to grade with a rubric
(Zheng et al. 2023, MT-Bench). `judge.hpp` implements the protocol:

- **Pointwise**: "rate this answer 1–10 against the rubric".
- **Pairwise**: "which answer is better, A or B (or tie)?", with a rubric that
  says length and order must not matter, and a parseable verdict `[[A]]` / `[[B]]` /
  `[[C]]` (`./run evals/judge --show-prompt` prints the filled prompt).

Judges have measured biases (Zheng et al. 2023; Wang et al. 2023): **position bias**
(prefer the first answer), **verbosity bias** (prefer longer answers),
**self-enhancement** (prefer their own model family), and **noise** at temperature > 0.
The standard fixes: **swap** the order and only accept a verdict that survives the
swap (MT-Bench's conservative rule: disagreement → tie), and **sample several
verdicts** and vote.

The most important step is the one people skip: **validate the judge against human
labels** before trusting it (Shankar et al. 2024, "Who Validates the Validators?").
`tasks/judge_pairs.jsonl` is that set: 40 questions about the story with a reference
answer, two candidate answers and my verdict (A 19, B 14, tie 7). It is built to
contain what fools judges: 15 pairs of a short right answer vs a long, fluent,
wrong one, 6 ties that differ only in length, and 2 questions whose answer is "the
story doesn't say" vs a confident invention.

The default judge is **simulated** so this runs offline and deterministically:
$\text{appeal} = \text{token F1 vs the reference} + 0.2 \cdot \log_2(\text{length} / \text{reference length})$, plus
0.3 for the answer shown first, plus $0.15 \cdot \mathcal{N}(0, 1)$ noise per sample, where $\mathcal{N}(0, 1)$ is a
random number from the bell curve with mean 0 and standard deviation 1. Known biases,
so we can check that the protocols remove them. `./run evals/judge`:

```
  protocol                kappa  95% CI (bootstrap)  agreement   ties
  single                  0.528  [+0.30, +0.73]         72.5%    10%
  swapped                 0.615  [+0.42, +0.80]         77.5%     0%
  swap-debiased           0.602  [+0.39, +0.78]         75.0%    25%
  majority-5              0.471  [+0.26, +0.69]         70.0%     2%
  swap + majority-5       0.572  [+0.37, +0.77]         75.0%     5%
  pointwise               0.711  [+0.52, +0.87]         82.5%    10%

  position consistency (same verdict after swapping A and B): 75%
  first-shown answer wins 61% of non-tie verdicts (an unbiased judge: ~50%)
  longer answer wins 55% of the judge's decisions vs 46% of the human's
```

**Cohen's kappa** $\kappa = \dfrac{p_o - p_e}{1 - p_e}$ is agreement beyond chance ($p_o$ = the observed
agreement, $p_e$ = the agreement two raters with these label frequencies would reach at
random): 1 is perfect, 0 is chance. For the first row of the table, $p_o = 0.725$ and
$p_e = 0.417$, so $\kappa = 0.308 / 0.583 = 0.53$. Raw agreement looks better than it is; report kappa.

![Judge biases](images/judge.svg)

**What to look at:** left, kappa vs human of each protocol at the default biases,
with bootstrap CIs. Note the CIs: with 40 labels, kappa is known to about $\pm 0.2$, so
none of these protocols is distinguishable from its neighbours. Validating a judge
needs more labels than people expect. Right, the clean signal, averaged over 20 judge
seeds as the position bias grows: single-order kappa falls from 0.60 to 0.27, and
**majority voting in one order falls with it** (voting averages noise, it cannot
average away a bias every vote shares). Swapping the order and voting over both
orders stays at 0.62–0.66 regardless of the bias. Pointwise scoring has no "first"
answer, so it is immune to position bias (but not to verbosity). By pair type, the
single-order judge agrees with the human on 67% of the verbose-wrong pairs and only
17% of the ties.

`./run evals/judge --real` runs the identical protocol against any
OpenAI-compatible `/chat/completions` endpoint (`OPENAI_BASE_URL`, `OPENAI_API_KEY`,
`JUDGE_MODEL`; a local vLLM or llama.cpp server works; an `https` address needs the
`curl` program, version 8.3 or newer). Without them it prints what to
set and exits cleanly. Exercise 7 asks you to measure a real judge on this set.

## 12. Contamination and leakage

If the eval examples were in the training data, the score measures memory, not
skill. With web-scale pretraining this is the default, not the exception: benchmarks
are on GitHub, in papers, in blog posts (Sainz et al. 2023 argue every benchmark
needs a contamination report; Golchin & Surdeanu 2023 detect it by asking the model
to complete benchmark instances verbatim). Leakage also happens in your own data:
near-duplicate support tickets in train and test, a fine-tuning set built from the
same logs as its eval.

Our story has the problem built in: its ending repeats its beginning ("Every morning
she woke before the sun. She climbed the hundred stairs, cleaned the great glass
lens..."), so parts of the "held-out" paragraphs are verbatim training text.
`contamination.hpp` detects it the GPT-3 way (Brown et al. 2020): lowercase words
without punctuation, every n-gram of the training text in a set, an example is
contaminated if any of its n-grams is in the set (examples shorter than $n$ words: if
the whole example appears, given at least 4 words).

```
next_word (exact match, higher is better), model gpt:
  13-gram:   4 of 216 held-out examples flagged (2%)
   8-gram:  24 of 216 held-out examples flagged (11%)
           clean        0.240 [0.185, 0.305]  (n = 192)
           contaminated 0.667 [0.467, 0.820]  (n = 24)
bpc (bits/char, lower is better), model gpt:
  13-gram:   3 of 21 held-out examples flagged (14%)
           clean        5.999 [4.648, 7.753]  (n = 18)
           contaminated 0.308 [0.125, 0.564]  (n = 3)
```

![Contamination](images/contamination.svg)

**What to look at:** left, `next_word` accuracy on three subsets for four models.
`gpt` scores 0.989 on training text, 0.667 on the 8-gram-contaminated held-out words
and 0.240 on the clean ones: the honest number is 0.240, not the 0.287 headline. The
RNN, which memorizes less, shows a smaller gap (0.167 vs 0.104); the bigram, which
can't memorize phrases at all, none (0.125 vs 0.161). `gpt-full`, trained on
everything, is near 1.0 everywhere and would top any leaderboard built on this eval
set. Right, per-sentence bits/char: the 3 contaminated held-out sentences cost 0.31
bits/char on average, the 18 clean ones 6.00. The outlier at 17 bits is "Rain.",
which a 1-word rule would have flagged as contaminated ("the rain beat on the
windows" is in the training text): n-gram detectors have false positives on short
examples and false negatives on paraphrases. The regression gate does not know any of
this: `compare` calls `gpt-full` vs `gpt` a significant IMPROVEMENT (+0.685,
$p = 2 \times 10^{-43}$: 150 words changed, 149 of them in favour of `gpt-full`, and
$2 \cdot (1 + 150) / 2^{150}$ is that small).

Defenses: deduplicate eval against training data (exact and n-gram) before
training; split by source document; keep a private test set that never leaves your
infrastructure; prefer evals built after the model's data cutoff; report clean and
contaminated subsets separately.

## 13. Goodhart: overfitting to the eval

"When a measure becomes a target, it ceases to be a good measure" (Goodhart, in
Strathern's phrasing). Every time you look at a test score and change something
because of it, a little information about the test set leaks into your system. Pick
the best of 12 prompts, checkpoints or seeds by their test score, and the score you
report is the *maximum of 12 noisy numbers*: biased upwards (the winner's curse). Dice
show it: one die gives 3.5 on average, the better of two dice gives 4.47, although no
die is special.
(When Recht et al. (2019) collected a fresh ImageNet test set, accuracies dropped by
11–14 points; they traced most of it to small differences in how the new images were
collected rather than to test reuse, which is its own lesson: "the same benchmark,
re-collected" is a different eval.)

![Goodhart](images/goodhart.svg)

**What to look at:** 12 real training runs of our GPT (600, 1,000, 1,500, 2,000 steps $\times$
3 seeds; held-out accuracy 0.190–0.319 on all 216 words). Left: 2,000 times, pick the
run that scores best on 40 random held-out words ("dev") and also score it on 108
other held-out words ("test"). The picked run averages 0.338 on dev but 0.284 on
test: the reported number is inflated by 5.4 points, and the pick scores on average
3.9 points below the best run on the test words. Right: the inflation shrinks with the size of the
selection set, +12.5 points with 10 dev words, +2.8 with 108, but never reaches zero.

Defenses: a **dev/test split** where test is touched once per decision cycle; report
test numbers only for configurations chosen on dev; refresh the test set periodically
(new production samples); keep a **private holdout** for releases; use the same
statistical care for selection as for reporting (more seeds, bigger dev sets).
Dwork et al. (2015) give a principled "reusable holdout" for adaptive reuse.

## 14. Regression gates in CI

Put the eval in the pipeline like a test: every change to the model, prompt,
retrieval config or decoding code runs the eval set and is compared with the stored
baseline results of the current production version. `./run evals/harness compare` is that
gate: it pairs the two runs by example id, runs McNemar (0/1 scores) or a paired
permutation test, prints the paired bootstrap CI and the MDE, and sets the exit code.

```bash
./run evals/harness run --task next_word --model gpt@steps=300
./run evals/harness compare evals/out/next_word/gpt.summary.json \
                            evals/out/next_word/gpt_steps300.summary.json
```

```
  new - base = -0.1528   paired bootstrap 95% CI [-0.2222, -0.0833]
  both right 14, only base right 48, only new right 15, both wrong 139
  McNemar (exact) p = 3.76e-05   (an unpaired test would give p = 9.87e-05; score correlation 0.17)
  DECISION: REGRESSION at alpha = 0.05 -> CI gate FAIL (exit 1)
```

Things a real gate needs, all visible in our runs:

- **"Not significant" is not "no change".** For `gpt@seed=1` the gate passes ($p = 1$),
  but the CI $[-0.046, +0.037]$ does not rule out a 4-point drop. `--margin 0.02` turns
  the gate into a **non-inferiority** test: pass only if the CI excludes a drop bigger
  than the margin. The same comparison then returns INCONCLUSIVE, exit 1: the eval set
  is too small to promise what you asked.
- **Metrics can disagree.** `gpt@steps=300` is a significant *regression* on
  next_word accuracy but a significant *improvement* on held-out bits/char
  ($5.186 \to 2.845$, permutation $p = 0.0013$), and it is far better calibrated. Gate on the
  metric that matches the product decision; watch the others.
- **Say which average you use.** Those two numbers are 4.373 and 2.656 in section 3. The
  gate gives each of the 21 sentences the same weight; section 3 divides all bits by all
  characters. Example: 10 characters at 10 bits and 100 characters at 1 bit are
  $(10 + 1) / 2 = 5.5$ per sentence, but $200 / 110 = 1.8$ per character.
- **Contamination passes the gate** (section 12). So does over-tuning to the gate's
  eval set (section 13): rotate in fresh examples.
- **Many tasks** = many comparisons: use Holm, or one pre-registered primary metric.
- **Cost and flakiness**: cache responses, fix seeds, use temperature 0 where
  possible, and measure the variance of the eval itself (run the baseline twice).

## 15. Offline vs online evals, and the production eval loop

Offline evals (everything above) run on a fixed set before shipping: cheap,
repeatable, safe, but only as good as the set. **Online** evals measure the
shipped system on live traffic: A/B tests on user outcomes (task success, thumbs,
retention, escalations), shadow deployments, canaries, and LLM judges run on a sample
of production traffic. They see the real distribution but are slow, noisy, and need
the same statistics (Kohavi et al. 2020: sample-size math, guardrail metrics, peeking
problems). Offline evals decide what is worth testing online; online results tell you
what your offline set is missing.

The loop that makes an AI product better over time:

```
production logs ──> sample + read traces ──> failure taxonomy ──> new eval cases (golden set)
       ▲                                     (open coding: label                │
       │                                      what went wrong, group,           ▼
   ship behind  <── CI gate (paired test  <── fix: prompt / retrieval /   <── eval fails
   a canary         vs baseline, margin)      fine-tune / tool                (red test)
```

1. **Read the traces.** Sample real conversations (random + flagged by users or
   monitors). Write down, in free text, what went wrong in each.
2. **Build a failure taxonomy**: group the notes into categories (wrong tool, stale
   retrieval, ignores the format, hallucinated fact). Count them: fix the biggest.
3. **Turn failures into eval cases**: each category gets examples, with a
   deterministic check where possible, a judge with a validated rubric otherwise.
4. **Fix, gate, ship, monitor.** The new cases become regression tests forever.

This is how the eval set grows toward the real distribution, and it is the core of
the RAG and agent evals in [`../rag/`](../rag/) and [`../agents/`](../agents/), and
of the monitoring in [`../serving/`](../serving/).

## 16. Practical tips and debugging

- **Read 20 outputs before computing any metric.** Most "model got worse" bugs are
  scoring bugs: a changed chat template, a stop sequence, a normalization rule.
- **Look at the examples that changed** between two runs (`only base right` /
  `only new right` in `compare`), not just the means.
- **A suspiciously high score is a bug until proven otherwise**: check contamination,
  label leakage, and that the model isn't seeing the answer in the prompt.
- **Report n and a CI with every number.** If the CI is wider than the difference you
  care about, you need more examples, not more decimal places.
- **Pair whenever you can**: same questions, same seeds for both systems.
- **Cache keys must include everything**: weights, prompt template, decoding code
  version, sampling parameters, seed. Our sampler change hit a stale cache.
- **Fix seeds per example**, not per run, so subsets and reorderings are comparable.
- **Log-likelihood evals**: check tokenization at the context/continuation boundary
  (the leading space belongs to the continuation), the stride, and sum vs mean.
- **Judges**: validate on $\ge 100$ human labels, swap positions, use a different model
  family from the one being judged, and re-validate when you change the rubric.
- **Baselines**: always include a trivial one (our bigram). If you can't beat it
  clearly, the eval or the model is broken.
- **Time-box evals** in CI with a stratified subset; run the full set nightly.

## 17. From this folder to production / frontier labs (why this matters for an AI engineer)

Every claim a lab or a product team makes is an eval result: "the new model is
better at code", "the fine-tune reduced hallucinations", "RAG v2 answers more
questions", "the agent is reliable enough to ship". The job is to make those claims
true. What changes at scale is mostly the size and the plumbing, not the ideas:

| | this folder | production / frontier lab |
|---|---|---|
| eval sets | 5 tasks, 42–856 examples, from one story | hundreds of benchmarks + private internal sets, thousands to millions of examples, versioned |
| models | 108k-parameter GPT, char RNN, bigram | API models and checkpoints every few hours of a training run |
| harness | `harness.hpp`, ~660 lines | lm-evaluation-harness, HELM, OpenAI evals, Inspect, internal systems with distributed inference |
| scoring | EM, F1, pass@k, bits/char, ECE | same + unit-test execution sandboxes, judges, human raters |
| statistics | bootstrap, McNemar, clustered SE | the same formulas (Miller 2024), plus multiple seeds of training runs |
| contamination | 8/13-gram vs 2.8 KB | n-gram and embedding dedup against trillions of tokens |
| gate | `compare` exit code | release criteria, safety evals, canaries and online A/B |

- **Training-time evals.** Labs track benchmark curves during pretraining; noisy
  small evals can't distinguish checkpoints, so they prefer likelihood-based or
  bits-per-byte metrics early and generation-based ones late (the "emergence" debate
  is partly about metric choice: discontinuous metrics like exact match can make
  smooth improvements look sudden; Schaeffer et al. 2023).
- **Fine-tuning** ([`../finetuning/`](../finetuning/)): evaluate on held-out data from
  the target domain *and* on general benchmarks (regressions elsewhere are common),
  with several seeds.
- **RAG and agents** ([`../rag/`](../rag/), [`../agents/`](../agents/)): retrieval
  metrics, faithfulness judges, trajectory checks, pass^k for reliability.
- **Interviews**: expect "how would you evaluate X?" for a product feature, and "is
  this difference real?" with numbers. Sections 6–7 are the answer to the second.

## 18. Interview check

Answer each one out loud in under a minute:

1. What are the parts of an eval? Why log per-example results and not just the mean?
2. Compare unit-style checks, reference-based metrics, LLM judges, human evals and
   online A/B tests: when would you use each?
3. How would you build an eval set for a customer-support assistant? How big, from
   where, and how would you split it?
4. Exact match vs normalized EM vs token F1: give an example where each is wrong.
   What is the article trap?
5. Write the standard error of an accuracy. How many questions to know a 70%
   accuracy to $\pm 2$ points?
6. Explain the percentile bootstrap. When do you need it instead of a formula?
7. What are clustered standard errors and when do they matter? What happens with very
   few clusters?
8. Two models answer the same 500 questions. Which test do you use and why is a
   paired test more powerful? What is McNemar's test?
9. How many examples do you need to detect a 2-point improvement? What does it depend
   on?
10. You tried 20 prompts and one is significantly better at $p = 0.04$. What do you
    conclude? Bonferroni vs Holm.
11. Derive the unbiased pass@k estimator. Why not compute $1 - (1 - \hat{p})^k$?
12. What is pass^k and why does it matter for agents?
13. Perplexity vs bits per byte: why can't you compare perplexities across tokenizers?
14. How does lm-evaluation-harness score a multiple-choice question? Sum vs
    length-normalized log-likelihood: what goes wrong with each?
15. What is ECE? Equal-width vs equal-mass bins. How does temperature scaling work,
    and why doesn't it change accuracy?
16. What biases do LLM judges have, and how do you mitigate each?
17. How do you validate an LLM judge? Why kappa and not raw agreement?
18. What is benchmark contamination? How do you detect it and what do you report?
19. Explain the winner's curse in model selection. How do dev/test splits and private
    holdouts help?
20. Design a CI regression gate for a prompt change. What does "not significant" mean,
    and what is a non-inferiority margin?
21. Offline vs online evals: what does each miss? How do production logs turn into
    eval cases?
22. Your new model scores +3 points on the benchmark. List five reasons it might not
    actually be better.

## 19. Exercises

1. Break a line of `pass_at_k` (e.g. start its loop at `n - c` instead of `n - c + 1`)
   or of `mcnemar` (drop the `2 *`), and watch `metrics_check.cpp` catch it. Then make
   `clustered_se` ignore the clusters (key the running sums by `i` instead of
   `clusters[i]`) and see which check notices.
2. Add a **Wilson** or **Clopper-Pearson** interval to the harness summary and compare
   its coverage with the bootstrap at $n = 15$ (the `mc` held-out split) by simulation
   in `metrics_check.cpp`.
3. Add a `next_word_sample` variant with a weaker verifier, "the sampled word is any
   word of the story's vocabulary", and compare its pass@k with exact match. Which
   one measures what?
4. Implement a **clustered paired bootstrap** in `eval_stats.hpp` (resample paragraphs,
   keeping pairs) and use it in `compare` when examples have clusters. How do the
   p-values of section 14 change?
5. Run `compare` for every pair of the 12 sweep models (`gpt@steps=...,seed=...`):
   how many "significant" differences do you get at $\alpha = 0.05$, and how many survive
   Holm?
6. Add a `sequential` option to `compare` that peeks after every 20 examples and stops
   at the first $p < 0.05$. Simulate under $H_0$ (two seeds) and measure the false-alarm
   rate. Then implement a fix (e.g. alpha spending).
7. Run `./run evals/judge --real` against a real model (or a local server). Is
   its position consistency better than the simulated 75%? Add 60 more labeled pairs
   and recompute the kappa CIs.
8. Add **length-controlled** judging: give the simulated judge's verbosity term a
   regression correction (fit $\text{appeal} \sim \log \text{length}$ on the labeled set) and measure
   kappa before/after (cf. length-controlled AlpacaEval).
9. In `contamination.hpp`, add **embedding-free paraphrase detection**: flag examples
   whose 8-gram overlap is above a threshold after removing stopwords. How many more
   held-out examples are flagged, and what is the new clean score?
10. Make the GPT eval **less contaminated by construction**: rebuild the split so
    held-out paragraphs share no 8-grams with training paragraphs, retrain, and
    compare held-out accuracy with section 3.
11. Implement **PMI** with a better neutral context and **byte-length** normalization
    in `loglikelihood.hpp`; on which items do the three rules disagree?
12. Add an HTTP `Model` (OpenAI-compatible `/completions` with `logprobs`) to
    `models.hpp` (`HttpJudge` in `judge.hpp` shows how to talk to such a server), run `mc` on a real small model, and compare sum vs mean scoring.

## 20. Resources

- Chen et al. (2021), *Evaluating Large Language Models Trained on Code* (Codex,
  HumanEval, the unbiased pass@k estimator).
- Miller (2024), *Adding Error Bars to Evals: A Statistical Approach to Language Model
  Evaluations* (Anthropic): CLT error bars, clustered standard errors, paired
  differences, power analysis.
- Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*.
- Liang et al. (2022), *Holistic Evaluation of Language Models* (HELM).
- Gao et al., *A framework for few-shot language model evaluation* (EleutherAI
  lm-evaluation-harness), and Biderman et al. (2024), *Lessons from the Trenches on
  Reproducible Evaluation of Language Models*.
- Guo et al. (2017), *On Calibration of Modern Neural Networks* (ECE, temperature
  scaling); Naeini et al. (2015), *Obtaining Well Calibrated Probabilities Using
  Bayesian Binning*.
- Dietterich (1998), *Approximate Statistical Tests for Comparing Supervised
  Classification Learning Algorithms* (McNemar for classifier comparison).
- Efron & Tibshirani (1993), *An Introduction to the Bootstrap*.
- Sainz et al. (2023), *NLP Evaluation in trouble: On the Need to Measure LLM Data
  Contamination for each Benchmark*; Golchin & Surdeanu (2023), *Time Travel in LLMs:
  Tracing Data Contamination in Large Language Models*; Brown et al. (2020),
  *Language Models are Few-Shot Learners* (the 13-gram contamination analysis).
- Hamel Husain (2024), *Your AI Product Needs Evals* (blog post, hamel.dev).
- Shankar et al. (2024), *Who Validates the Validators? Aligning LLM-Assisted
  Evaluation of LLM Outputs with Human Preferences*.
- Also referenced above: Rajpurkar et al. (2016), *SQuAD* (EM/F1 and normalization);
  Yao et al. (2024), *τ-bench* (pass^k); Wang et al. (2023), *Large Language Models
  are not Fair Evaluators* (position bias); McNemar (1947); Cohen (1960), *A
  Coefficient of Agreement for Nominal Scales*; Holm (1979), *A Simple Sequentially
  Rejective Multiple Test Procedure*; Connor (1987), *Sample Size for Testing
  Differences in Proportions for the Paired-Sample Design*; Recht et al. (2019), *Do
  ImageNet Classifiers Generalize to ImageNet?*; Dwork et al. (2015), *The reusable
  holdout: Preserving validity in adaptive data analysis*; Kohavi, Tang & Xu (2020),
  *Trustworthy Online Controlled Experiments*; Madaan et al. (2024), *Quantifying
  Variance in Evaluation Benchmarks*; Schaeffer et al. (2023), *Are Emergent Abilities
  of Large Language Models a Mirage?*; OpenAI (2023), *GPT-4 Technical Report*
  (calibration before and after RLHF).
