# Tokenization: byte-level BPE from scratch

A hands-on guide to the first and last thing every LLM does: turning text into integer
ids and back. The intuition, Unicode and UTF-8, the byte-pair encoding (BPE) algorithm
of GPT-2/3/4 and LLaMA-3 written from scratch in C++ (training, encoding, decoding, the
pre-tokenization regex, special tokens), a check program that compares it with slow
reference implementations, the same trainer as whole-array operations, and the
experiment that matters: the mini-GPT of [`../transformer/`](../transformer/) trained on
characters vs BPE tokens, compared fairly in **bits per byte**. Along the way: why LLMs
can't count the r's in "strawberry", why they are bad at arithmetic, and why the same
sentence costs 7× more in Hindi.

> **Prerequisite:** [`../transformer/`](../transformer/) (the mini-GPT trained here;
> its section 15 introduces BPE in one paragraph, this folder is the full story) and
> [`../rnn/`](../rnn/) (next-token language models, loss per character, perplexity,
> and `input.txt`, part of the corpus used here). There is no backward pass by hand in this
> folder: a tokenizer has nothing to train by gradient descent, it is counting and merging.

<!-- maths -->
> **Maths for this module:** [Binary, hexadecimal and other bases](https://github.com/aman1117/math/blob/main/number_theory/README.md#binary-hexadecimal-and-other-bases) (bytes and UTF-8) · [Greedy choices](https://github.com/aman1117/math/blob/main/complexity/README.md#greedy-choices) (the merge loop) · [Codes and compression](https://github.com/aman1117/math/blob/main/information/README.md#codes-and-compression) (tokens as a code) · [Cross-entropy and perplexity](https://github.com/aman1117/math/blob/main/information/README.md#cross-entropy-and-perplexity) (bits per byte) · [Zipf, Pareto and the 80/20 rule](https://github.com/aman1117/math/blob/main/distributions/README.md#zipf-pareto-and-the-8020-rule) (word frequencies) · [Overfitting and honest tests](https://github.com/aman1117/math/blob/main/metrics/README.md#overfitting-and-honest-tests) (the held-out text). [Every section, with the lessons that explain it](https://github.com/aman1117/math/blob/main/where_used/ml.md#tokenizer).
<!-- /maths -->

## Files

| File | What it teaches |
|------|-----------------|
| `bpe.hpp`, `bpe.cpp` | Byte-level BPE from scratch: the GPT-2 and GPT-4 pre-tokenization regexes as two small scanners, training with **incremental pair counts** and a heap (3,840 merges from 210 KB in ~0.02 s), encoding by merge rank with a heap over a linked list + a chunk cache, decoding of invalid UTF-8, special tokens (`<\|endoftext\|>`, ChatML), save/load JSON. `bpe.cpp` trains and saves `tokenizer.json`. |
| `unicode.hpp` | Reading UTF-8 one character at a time, and the tables that tell letters, digits and spaces apart in every script. |
| `bpe_visual.cpp` | Step-by-step terminal walkthrough: characters → UTF-8 bytes → regex chunks → 10 merges on a tiny corpus (pair-count table, the winning pair, the new token, the sequence shrinking) → encoding a new word with the learned merges → the real tokenizer on English, numbers, code, French, Chinese, emoji, with coloured token boundaries. |
| `bpe_check.cpp` | The tokenizer's `gradient_check.cpp`: round-trips on random Unicode (emoji, ZWJ, CJK, combining marks, random code points) and on random bytes, fast encoder == naive encoder == replaying the merges, fast trainer == naive trainer (same merges, including ties and `"aaaa"`), determinism, truncation, special tokens never split, vocabulary bookkeeping, JSON. Optional comparison with GPT-2's own merges, if you download them. ~0.2 s. |
| `why_tokenization.hpp`, `why_tokenization.cpp` | The key trade-offs, measured: words vs characters vs bytes vs BPE-256…8317 (compression, `<unk>` rate, embedding cost, data per token), what the regex buys, Zipf's law and never-seen "stepping stone" tokens, and five failure modes (letters, digits, case/leading space, other languages, trailing space). |
| `bpe_autograd.hpp`, `bpe_autograd.cpp` | (1) The same BPE trainer as whole-array operations (one counter per possible pair, a rewrite of the whole array per merge), proven to learn the identical 3,840 merges. (2) The `GPT` of `../transformer/transformer_autograd.hpp` trained on characters, BPE-512 and BPE-4096 with the same model, batch, steps and context, compared in bits per byte on a held-out split (a few minutes). |
| `make_figures.cpp` → `images/` | Draws every picture in this README from real computations (< 1 s once `bpe_autograd.bin` exists, a few minutes from scratch). |

### Suggested order

1. Read sections 1–2 (look closely at the pictures).
2. Run `./run tokenizer/bpe_visual` and press Enter to watch BPE learn its first
   merges. Try `--word " thatch"` and `--merges 15`.
3. Read sections 3–6. Then read `bpe.hpp` top to bottom (it starts with the pre-tokenizer of section 5).
4. Run `./run tokenizer/bpe` (trains in a blink, saves `tokenizer/tokenizer.json`)
   and `./run tokenizer/bpe_check`.
5. Read section 7 with the output of `./run tokenizer/why_tokenization` next to it.
6. Read section 8, then run `./run tokenizer/bpe_autograd` (a few minutes).
7. Read sections 9–10 (failure modes, other tokenizers), then 11–12.
8. Answer the interview questions out loud and do the exercises.

To redraw the pictures: `./run tokenizer/make_figures`.

Run everything from the repo root. `./run` builds the program first if needed. The corpus
is read at run time from `../rnn/input.txt` and the READMEs of `../mlp/`, `../cnn/`,
`../rnn/`, `../lstm/`, `../attention/` and `../transformer/` (234 KB); if those files
change, the tokenizer is retrained automatically and the numbers below shift slightly.

---

## 1. Why tokenize at all?

A language model maps a sequence of integer ids to a probability for the next id
(`../transformer/`). Something has to cut text into those ids, and the choice of the
unit decides how long the sequences are, how big the embedding table is, and what the
model can and can't "see".

| Unit | Vocabulary | Problem |
|------|-----------|---------|
| **Words** | every word you've seen (millions) | Unseen words, typos, names, code → `<unk>`. "run", "runs", "running" share nothing. |
| **Characters** | ~100 (ASCII) to 150k (all of Unicode) | Sequences are long (attention costs $T^2$, the context holds little text); unseen characters → `<unk>`. |
| **Bytes** | exactly 256 | No `<unk>` ever, but even longer sequences (non-ASCII characters are 2–4 bytes). |
| **Subwords (BPE)** | chosen: 32k–200k | Frequent words are one token, rare words are pieces, anything else falls back to bytes. Short sequences **and** no `<unk>`. |

![Compression vs vocabulary size](images/compression.svg)

**What to look at:** `why_tokenization.cpp` measures all of them on our corpus (210,369
training bytes, the held-out set is the last 23,324 bytes):

```
  scheme                             V train tok bytes/tok val b/tok val <unk> 256 tok = 2·V·d d=64   d=768 tok/entry
  words (4095 + <unk>)            4096    57,215      3.68      3.81     18.3%     976 B       524k    6.3M        14
  characters (+ <unk>)             120   209,567      1.00      1.00      0.0%     256 B        15k    184k      1746
  bytes (BPE, 0 merges)            256   210,369      1.00      1.00      0.0%     256 B        33k    393k       822
  BPE 512                          512   115,882      1.82      1.79      0.0%     458 B        66k    786k       226
  BPE 1024                        1024    88,593      2.37      2.29      0.0%     585 B       131k    1.6M        87
  BPE 2048                        2048    72,402      2.91      2.73      0.0%     700 B       262k    3.1M        35
  BPE 4096                        4096    62,598      3.36      3.12      0.0%     799 B       524k    6.3M        15
  BPE 8317 (every chunk merged)   8317    57,215      3.68      3.38      0.0%     864 B       1.1M   12.8M         7
```

Left panel: every doubling of $V$ buys fewer, longer tokens: 1.00 → 3.12 bytes per token
on held-out text from 256 to 4,096 tokens, i.e. a 256-token context window holds 799
bytes instead of 256. But each doubling buys less than the one before: +0.79, +0.50,
+0.44, +0.39 bytes per token. A word vocabulary of the same size looks even better
(3.81), but only because 18.3% of the held-out bytes are thrown away into `<unk>`;
characters need `<unk>` for 0.03% (characters that never occurred in training). Bytes
and BPE never do. Middle: the price is the embedding table and output head,
$2 \cdot V \cdot d$ parameters: 524k at $V = 4096, d = 64$, five times the 100k weights
in the two blocks of our mini-GPT; even in GPT-2 small, the 50k vocabulary is a large
share of the model. Right: the same training text spread over more entries gives each
embedding less data: 822 occurrences per byte, 15 per BPE-4096 token. At $V = 8{,}317$
merging ran out of pairs: every distinct regex chunk of the training text is one token,
and BPE has become a word vocabulary that falls back to pieces for new words.

## 2. Unicode and UTF-8: text is bytes

Unicode gives every character a number, its **code point**: an integer from 0 to
0x10FFFF (é is 233, 世 is 0x4E16). `0x` means base 16: there are 16 digits, 0–9 and A–F,
and two of them write exactly one byte. There are ~150k assigned characters, too many
for a vocabulary, and new ones (emoji) appear every year. On disk, over the network and
in a C++ `std::string`, text is stored as **UTF-8**, a variable-length encoding (so a
string that holds just é has `size()` 2):

| Code points | Bytes | Examples |
|-------------|-------|----------|
| U+0000–U+007F | 1: `0xxxxxxx` | ASCII: English, digits, code |
| U+0080–U+07FF | 2: `110xxxxx 10xxxxxx` | é, ñ, Greek, Cyrillic, Hebrew, Arabic |
| U+0800–U+FFFF | 3: `1110xxxx 10xxxxxx 10xxxxxx` | most CJK, Devanagari, `─`, `→` |
| U+10000–U+10FFFF | 4: `11110xxx 10xxxxxx ×3` | emoji, rare CJK |

Each `x` is one free bit, and the free bits together are the code point. That is where the
limits come from: two bytes have $5 + 6 = 11$ free bits, which can write
$2^{11} = 2048$ numbers, 0 to 7FF in base 16. Three bytes have 16 free bits: up to FFFF.

![UTF-8 bytes](images/utf8_bytes.svg)

**What to look at:** 10 characters become 18 bytes. The red bits say what kind of byte it
is. The lead byte says how many bytes the character has (`E4` = `1110 0100`: three ones, so
three bytes, two of them still to come), continuation bytes all start with `10`, so a
decoder can always find where characters start.

**Byte-level BPE** (GPT-2, Radford et al. 2019) starts from the 256 byte values: any
string in any language, any emoji, even binary junk, has an encoding, so there is no
`<unk>` token. The cost: one non-ASCII character is several base tokens, and a learned
token can contain *part* of a character. Our tokenizer learned
`'────────────────\xe2\x94'`: 16 whole `─` (`E2 94 80`) and the first two bytes of
the next one, because the READMEs draw boxes with them.

## 3. The BPE training algorithm

BPE was a data-compression algorithm (Gage 1994) before Sennrich et al. (2016) used it
for subword vocabularies. Training is a greedy loop:

```
ids = the corpus as bytes                       vocabulary: 256 tokens
repeat V - 256 times:
    count every adjacent pair (a, b) in ids
    (a, b) = the most frequent pair             ties: the smallest (a, b), for determinism
    new id = 256 + number of merges so far
    replace every (a, b) in ids by the new id, left to right
    record merges[(a, b)] = new id
```

The output is just the **ordered list of merges** (GPT-2: 50,000 of them; ours:
3,840). The vocabulary is derived from it: `vocab[new] = vocab[a] + vocab[b]` (bytes
concatenated).

**Worked example** (`./run tokenizer/bpe_visual`) on the 84-byte text
`"the cat sat on the mat. the hat! that cat ate the rat; the rats sat. cats hate hats."`:

| Merge | Most frequent pair | Count | New token | Tokens left |
|-------|--------------------|-------|-----------|-------------|
| — | (bytes) | | | 84 |
| 1 | `'a' + 't'` | 13 | 256 = `at` | 71 |
| 2 | `'t' + 'h'` | 6 | 257 = `th` | 65 |
| 3 | `'␣' + 'th'` | 5 | 258 = `␣th` | 60 |
| 4 | `'␣th' + 'e'` | 4 | 259 = `␣the` | 56 |
| 5 | `'␣' + 'c'` | 3 | 260 = `␣c` | 53 |
| 6 | `'␣' + 'h'` | 3 | 261 = `␣h` | 50 |

Each merge removes exactly `count` tokens, as long as the pair is two *different* tokens
(for two equal ones, see the overlap rule below). After 10 merges the text is 41 tokens
(2.05 bytes per token). Merges build on merges: `␣the` = `␣th` + `e` = (`␣` + `th`) +
`e`.

![BPE merges](images/bpe_merges.svg)

**What to look at:** the first 44 characters of the toy text after each merge, the new
token in green. Note that `the` at the very start stays `th|e` while `␣the` becomes one
token: without a leading space it is a different chunk (section 5) and would need its
own merge.

On the real corpus (`./run tokenizer/bpe`) the first merges are `'th'`, `'␣a'`,
`'er'`, `'␣th'`, `'in'`, `'on'`, `'␣␣'` (1,806 times: indented code and tables in the
READMEs), and merge 8 is already `'␣the'` (1,747). Late merges are rare: merge 2,000 is
`'Many'` (7 occurrences), merge 3,500 `'charac'` (3).

### Making training fast: incremental pair counts

The naive loop recounts every pair of the corpus after every merge. For a corpus of $N$
bytes that is $O(N)$ work per merge (it grows in proportion to $N$) and
$O(N \cdot \text{merges})$ in total: here up to 210,369 × 3,840 ≈ 810 million pair
counts. `train_bpe` in `bpe.hpp` does three things that real trainers (HF `tokenizers`,
SentencePiece) also do:

1. **Count identical chunks once.** The 57,215 regex chunks of the training text are
   only 5,502 distinct strings (`" the"` appears ~1,600 times); each is stored once with
   its frequency, and $\text{count}[\text{pair}] = \sum \text{frequency} \times \text{occurrences}$.
2. **Only touch what changed.** `where[pair]` = the set of chunks that contain the pair.
   A merge of `(a, b)` re-counts only those chunks: subtract their old pairs, add their
   new ones (`delta` in the code).
3. **A heap** finds the most frequent pair. Changed counts are pushed again; stale
   entries are skipped when popped (their count is no longer `count[pair]`).

```cpp
for (const std::size_t w : touched) {  // only the chunks that contain the pair
    const Ids old = std::exchange(words[w], merge(words[w], pair, id));
    each_pair(old, [&](const Pair& p) { delta[p] -= freqs[w], where[p].erase(w); });
    each_pair(words[w], [&](const Pair& p) { delta[p] += freqs[w], where[p].insert(w); });
}
for (const auto& [p, change] : delta) {
    if (change == 0) continue;
    count[p] += change;
    if (count[p] > 0) heap.push({count[p], p});
}
```

Result: 3,840 merges from 210 KB in ~**0.02 s**. `bpe_check.cpp` trains both versions on
four small corpora (including ties and overlapping pairs like `"aaaa"`) and checks they
learn the **same merges** (~0.004 s vs ~0.1 s there). `bpe_autograd.hpp` part 1 writes
the naive full-recount version as whole-array operations (one long array of ids with
`-1` between chunks, one counter per possible pair, a rewrite of the whole array for the
merge) and checks that all 3,840 merges are identical on the full training text (~0.5 s:
recounting everything is simple and parallel, but it does $O(N)$ work per merge).

Two properties fall out of the greedy loop:

- **Prefix property.** The tokenizer with $V = 512$ is exactly the first 256 merges of
  the $V = 4096$ one (`Tokenizer::truncated`, checked by `bpe_check.cpp`). This is how
  `why_tokenization.hpp` gets all vocabulary sizes from one training run.
- **The overlap rule.** In `"aaa"`, the pair `(a, a)` occurs twice but only one merge
  fits; `merge()` goes left to right and gives `aa|a`. The counts include overlaps (like
  minbpe and the original BPE); both trainers agree because they use the same rule. So a
  run of $r$ equal tokens counts as $r - 1$ pairs but loses only $\lfloor r / 2 \rfloor$
  tokens.

## 4. Encoding and decoding

**Encoding new text** must reproduce what training would have done: inside each chunk,
apply the merges **in the order they were learned**. Equivalently (tiktoken, minbpe):
repeatedly find the adjacent pair with the **lowest rank** (= smallest new id) that is in
the merge table, merge it, and stop when no pair is mergeable.

```
' thats' (never seen in training)        merges learned: 0:'at' 1:'th' 2:'␣th' ... 6:'ats'
bytes:   ␣ t h a t s
rank 0:  ␣ t h [at] s          present merges: 'at':0 'th':1
rank 1:  ␣ [th] at s           present merges: 'th':1 'ats':6
rank 2:  [␣th] at s            present merges: '␣th':2 'ats':6
rank 6:  ␣th [ats]             -> [258, 262]
```

`Tokenizer::encode_chunk` implements this with a heap of `(rank, position)` over a
doubly linked list: pop the lowest-ranked pair, merge the two nodes, push the two new
neighbouring pairs, skip stale entries. That is $O(n \log n)$ per chunk instead of the
$O(n^2)$ "recount the pairs after each merge" loop: a chunk of $n$ bytes has at most
$n - 1$ merges, and each step of the heap takes about $\log_2 n$ comparisons. There is
also a cache of already-encoded chunks (natural text repeats chunks constantly), so
encoding all 210 KB takes ~0.006 s. `bpe_check.cpp` checks the heap encoder against both
the naive loop and literally replaying every merge in training order, on random Unicode
strings and real text.

Why lowest rank first is right: a merge of rank $r$ can only create pairs that involve
the new token, and every merge using that token was learned *after* $r$. So applying
merges by rank never needs to go back, exactly like training.

**Decoding** is a lookup and a concatenation: `bytes += vocab[id]` for every id. These bytes
are not always valid text: a model can sample a token sequence that ends in the middle of a
character, or that is invalid UTF-8 altogether. `decode()` writes the replacement character
� (U+FFFD) for such bytes: `decode({0xE4})` gives `�`. Streaming APIs must buffer bytes until
a character is complete.

![Token boundaries](images/token_boundaries.svg)

**What to look at:** the same three lines with 0, 256 and 3,840 merges: 127 → 78 → 50
tokens. With $V = 4096$, frequent words of this corpus are single tokens with their
leading space (`␣keeper`, `␣gradient`, `␣tokens`); a rarer word is split into
meaningful-ish pieces (`␣Backprop|agation`), the number into `12|3|45`, French into
fragments, and the two Chinese characters stay six raw bytes: the training text had
none.

## 5. Pre-tokenization: the regex

GPT-2 does not run BPE on raw text. A regex first cuts the text into **chunks**, and
merges never cross a chunk boundary:

```
GPT-2:  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
GPT-4:  '(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+
```

(`\p{L}` = a letter of any script, `\p{N}` = a number character, `\s` = whitespace, `\S`
= anything else, `?` = optional, `+` = one or more, `(?!...)` = "not followed by".) Read
the GPT-2 one left to right: English contractions; an optional space + letters (a word
*with its leading space*); an optional space + digits; an optional space + punctuation;
whitespace not followed by a non-space (so the last space of a run stays for the next
word); any other whitespace.

| Text | GPT-2 regex | GPT-4 regex |
|------|-------------|-------------|
| `Hello world's  123!!` | `Hello` `␣world` `'s` `␣` `␣123` `!!` | `Hello` `␣world` `'s` `␣` `␣` `123` `!!` |
| `12345678` | `12345678` | `123` `456` `78` |
| `WE'LL` | `WE` `'` `LL` (case-sensitive bug) | `WE` `'LL` |
| `foo_bar(1)\n    x` | `foo` `_` `bar` `(` `1` `)` `\n␣␣␣` `␣x` | `foo` `_bar` `(` `1` `)\n` `␣␣␣` `␣x` |

**Why split at all?** Without it, BPE happily learns `dog.`, `dog!`, `dog?` and
`the␣`, wasting vocabulary on combinations. `why_tokenization.cpp` measures it by
training the same $V = 4096$ BPE on whole lines instead of regex chunks:

```
  Why pre-tokenize? The same V=4096 BPE trained on whole lines (no regex):
     bytes/token train 4.08, val 3.39   (GPT-4 regex: train 3.36, val 3.12)
     1,798 of 3,840 learned tokens glue a word to the next one (GPT-4 regex: 0), e.g. 'e␣', 's␣', 't␣', ',␣', 'the␣', 'd␣', '.␣', 'y␣'
```

Honest result: on this text, no regex compresses *better* (frequent cross-word strings
like `'the␣'` are real patterns). But almost half the vocabulary becomes word-space-punctuation
glue, the same word gets many unrelated tokens depending on its neighbours, and the
model loses the clean "one token ≈ one word piece" structure. GPT-2's paper
(Radford et al. 2019) introduced the regex for exactly this reason. GPT-4's version adds
case-insensitive contractions, splits numbers into chunks of at most 3 digits (section
9), and keeps newlines with punctuation.

**Our version has no regex engine.** C++'s `std::regex` works on bytes and has no `\p{L}`, so
`bpe.hpp` writes each pattern as a small scanner. It gets the place where a chunk starts and
returns the place where it ends. A piece of the pattern that does not match returns the
start, and then the next piece is tried, as in `a|b|c`:

```cpp
inline std::size_t gpt2(std::string_view s, std::size_t i) {
    std::size_t end = contraction(s, i, false);          // 's|'t|'re|'ve|'m|'ll|'d
    if (end == i) end = spaced_run(s, i, Kind::letter);  // " ?\p{L}+": a word with its leading space
    if (end == i) end = spaced_run(s, i, Kind::digit);   // " ?\p{N}+": a number
    if (end == i) end = spaced_run(s, i, Kind::other);   // " ?[^\s\p{L}\p{N}]+": punctuation
    if (end == i) end = whitespace(s, i);                // "\s+(?!\S)|\s+"
    return end;
}
```

`unicode.hpp` holds the tables that say which characters are letters, digits and spaces.
The chunks are the same as with the published patterns, except for rare characters such as
`²` or `Ⅻ`: for Unicode they are numbers, our table counts them as letters (its digits are
only the decimal ones, 0–9 in every script). Production code uses a regex library that knows
Unicode (tiktoken compiles the pattern in Rust).

## 6. Special tokens and chat templates

Special tokens are ids **outside** the BPE vocabulary, added after training:
`<|endoftext|>` (GPT-2 id 50256) separates documents in pretraining. Ours get ids
4096–4098:

```cpp
tok.encode("Hi<|endoftext|>", Special::all);   // {..., 4096}: one token
tok.encode("Hi<|endoftext|>", Special::none);  // the string as ordinary text (7 tokens for it)
tok.encode("Hi<|endoftext|>");                 // throws (the default, like tiktoken)
```

`encode` first splits the text on the special strings (longest first), so a special
token is **never** split or merged with its neighbours, then BPE-encodes the pieces in
between. The default refuses text that contains a special string: if a user can type
`<|im_end|>` and it becomes the real control token, they can close their turn and
impersonate the system (a tokenizer-level prompt injection).

**Chat templates** turn a conversation into one token stream. ChatML (GPT-3.5/4, Qwen and
others), as produced by `render_chat` in `bpe.hpp`:

```
<|im_start|>system
You are terse.<|im_end|>
<|im_start|>user
Hi!<|im_end|>
<|im_start|>assistant
```

`./run tokenizer/bpe` encodes it to 26 tokens, 5 of them special. The model was
fine-tuned to produce `<|im_end|>` when its answer is done, and the server stops there.
LLaMA-3 uses `<|begin_of_text|>`, `<|start_header_id|>`…`<|end_header_id|>` and
`<|eot_id|>` instead; the idea is identical. Using the **wrong template** for a model
is one of the most common causes of mysteriously bad outputs from open models (see
`../finetuning/` and `../serving/`). Note that `system`, `user`, `assistant` and the
newlines are ordinary tokens (`s|ys|tem` with our small vocabulary).

## 7. Vocabulary size: compression vs parameters vs rare tokens

From the table in section 1, a bigger $V$:

- **compresses more** (3.12 held-out bytes per token at 4,096 vs 1.79 at 512): shorter
  sequences, cheaper attention ($T^2$), more text in the context window, fewer decoding
  steps at inference;
- **costs parameters**: `wte` and `lm_head` are $V \times d$ each, and the softmax over $V$
  is computed for every position ($V \cdot d$ multiply-adds per token for the head);
- **thins the data**: the training text is split among more entries (15 occurrences
  per token at 4,096), so rare tokens are poorly trained;
- and **generalizes worse per merge**: held-out compression grows slower than training
  compression (3.36 vs 3.12 at 4,096; 3.68 vs 3.38 at 8,317), because late merges
  memorize strings that are frequent only in the training text.

Production choices: GPT-2 50,257; GPT-4 (`cl100k_base`) ~100k; GPT-4o (`o200k_base`)
~200k; LLaMA-1/2 32k; LLaMA-3 128k. The trend is up: at large $d$ and $L$, the
embedding share is small, and better compression of code and many languages pays for it.

![Zipf](images/zipf.svg)

**What to look at:** left, token counts of the $V = 4096$ tokenizer on its own training
text follow **Zipf's law**: the token of rank $r$ (the $r$-th most frequent one) occurs
about $C / r^{0.95}$ times, for some constant $C$. When both axes are logarithmic this
is a straight line, and the exponent is its slope (fitted slope −0.95 on ranks 10–1000;
a perfect Zipf law has −1): 10 times the rank means about 9 times fewer occurrences. The
top tokens are `␣` (2,080), `␣the` (1,605), `,` (1,456) and `.` (1,312). Right: 2,361 of
the 3,840 learned tokens occur 5 times or fewer, and **394 occur zero times** as
themselves (`'``'`, `'tention'`, `'radient'`, `'␣pa'`, …). Those were **stepping
stones**: `tention` was only a step towards `ttention`, `attention` and `␣attention`,
which then swallowed every occurrence. In a model, such a token's input embedding never
receives a gradient (only weight decay) and its output row is only ever pushed down.
This is the mechanism behind **glitch tokens** (section 9).

## 8. Bits per byte: comparing models across tokenizers

The loss each training run reports is **per token**. That number cannot be compared
across tokenizers: a BPE-4096 token carries about 3.1 bytes of held-out text, so
predicting it is a harder problem than predicting one character, but you need 3.1× fewer
predictions. The fair unit is the cost of the whole text, normalized by something every
tokenizer agrees on, its size in UTF-8 bytes:

```math
\begin{aligned}
\text{bits per byte} &= \frac{\sum_{\text{tokens}} -\ln p(\text{token} \mid \text{context})}{\ln 2 \cdot \text{number of UTF-8 bytes predicted}} \\
&= \frac{(\text{loss per token in nats}) / \ln 2}{\text{bytes per token}}
\end{aligned}
```

**Why divide by ln 2?** It turns nats into bits. Something with a chance of 1/8 costs
$\log_2 8 = 3$ bits, as many as the yes/no questions you need to pick one of 8 equal choices.
With the natural logarithm the same cost is $\ln 8 = 2.08$ nats, and
$2.08 / \ln 2 = 2.08 / 0.693 = 3$.

Shapes: the sum runs over every predicted position $(B \cdot T)$; the denominator sums
`vocab[y].size()` over the same target tokens. A uniform guess over 256 byte values is 8
bits per byte; good compressors and LLMs on English are around 1. (Perplexity has the
same problem; "per-byte" or "per-word" perplexity fixes it. The Pile paper, Gao et al.
2020, reports BPB for this reason.)

`./run tokenizer/bpe_autograd` trains the `GPT` of
`../transformer/transformer_autograd.hpp` (used unchanged: 3 layers,
$d_{\text{model}} = 96$, 4 heads, dropout 0.1, AdamW + warmup + cosine) on the same
210,369 training bytes cut three ways, with the same batch (32), steps (600) and context
(128 **tokens**), so roughly the same compute. The held-out set is the last 10% of the
corpus.

```
               V     params bytes/tok val b/tok ctx bytes val nats/tok train bpb  val bpb best val  uniform   time
chars        122    371,424      1.00     1.002       128        2.332     3.134    3.359    3.359    6.919    51s
BPE-512      515    446,880      1.82     1.792       232        3.325     2.223    2.678    2.678    5.028    51s
BPE-4096    4099  1,135,008      3.36     3.124       430        5.984     0.896    2.764    2.519    3.842    78s
```

`bytes/tok` is measured on the training text and `val b/tok` on the held-out text; the loss of
the held-out text needs the second one. Check the last row: $5.984 / 0.693 = 8.63$ bits per
token, and $8.63 / 3.124 = 2.76$ bits per byte. `uniform` is the score of a model that has
learned nothing and gives each of its $V$ tokens the same chance: $\log_2 V$ bits per token,
divided by `val b/tok`. It is 6.9 for characters but only 3.8 for BPE-4096, because the
tokenizer has already done a part of the compression.

![Bits per byte](images/bpb_curves.svg)

**What to look at:** left, the per-token loss ranks the models backwards: characters
"win" with 2.33 nats per token, BPE-4096 "loses" with 5.98. Middle, in bits per byte,
BPE-512 is best at the end (2.68 vs 3.36 for characters), and BPE-4096 is best of all
early on (2.52 at step 150) but then **overfits**: its training bpb falls to 0.90 while
validation rises to 2.76. Right, per megabyte of text seen, BPE models learn faster:
with the same 128-token context, each step shows them 1.8× (BPE-512) or 3.3×
(BPE-4096) more text, and they see 232 or 430 bytes of context instead of 128.

**Honest caveats.** This corpus is tiny for a 4,096-token vocabulary: 62,598 training
tokens means 15 occurrences per vocabulary entry, and 69% of the BPE-4096 model's
1.1M parameters sit in `wte` + `lm_head`, so it memorizes the training text (train
0.90 vs val 2.76 bits per byte). With early stopping it would still win. The character
model is the opposite: at 600 steps it has seen only 2.5 MB and is still improving;
trained much longer it would close part of the gap, but it would need ~3.3× the steps
to see the same text. With real data (billions of tokens) every entry of a 50k–200k
vocabulary is well trained and the compression advantage dominates, which is why every
frontier LLM uses subword tokens. The samples make the same point: the BPE-4096 model
writes mostly whole words (`"In the light turned away the rocks are computed"`), the
character model is still at the misspelled-word stage. Run-to-run, the table above is
reproducible on this machine (fixed seeds); timings vary with load.

## 9. Tokenization failure modes

Many "LLMs are dumb at X" stories are tokenization stories. `why_tokenization.cpp`
measures each with our tokenizer:

![Failure modes](images/failure_modes.svg)

**What to look at:** panel a: the model only receives the ids on the right. Panel b:
how our two $V = 4096$ tokenizers split the 9,000 numbers 1000–9999. Panel c: the same
sentence in ten languages (plus code and emoji).

- **Counting and spelling.** `" strawberry"` is `␣st|raw|ber|ry` = `[365, 1232, 524,
  948]`. Asking "how many r's?" requires the model to have memorized the spelling of
  each token inside its embedding; the letters are not in the input. Same for
  reversing a word, rhyming, or character-level edits. (Large models mostly can spell
  their tokens, because spelling appears in training data, but it's indirect.)
- **Arithmetic.** With the GPT-2 regex, all digits of a number form one chunk and BPE
  splits it however its merges happen to fall: 8 different split shapes for 4-digit
  numbers (`1|01|0`, `10|11`, `2|3|00`, …). That is every possible shape: each of the 3
  gaps between the digits is cut or not, and $2^3 = 8$. The same digit position lands in
  a different token from one number to the next, so column-wise addition has to be
  relearned for every alignment. The GPT-4 regex caps chunks at 3 digits, so the gap
  before the fourth digit is always cut: $2^2 = 4$ shapes are left, and all 4 occur
  here, because our small vocabulary lacks many 2- and 3-digit tokens (a 100k vocabulary
  makes it consistent); LLaMA-1/2 split every digit; splitting right-to-left (aligned to
  the ones' place) helps further (Singh & Strouse 2024).
- **Same word, different tokens.** `the`, `␣the`, `The`, `␣The` are four unrelated ids
  (481, 263, 523, 407) and `␣THE` is three pieces. 457 words of our vocabulary exist both
  with and without a leading space. The model must learn from data that they mean the
  same thing.
- **Other languages cost more.** Our English-trained tokenizer needs 20 tokens for the
  English sentence, 30–36 for German, Spanish and French, 51–66 for Chinese, Korean and
  Japanese, 86–94 for Arabic and Russian, and 141 (7×) for Hindi, where every byte is
  a token. Real tokenizers are trained on multilingual data, but the imbalance remains:
  Petrov et al. (2023) find up to ~15× differences in tokenized length for the same text
  across languages, which means higher API prices, a shorter effective context, and less
  training signal per idea for those languages.
- **Trailing whitespace.** `"The answer is "` ends with a lone `␣` token. In the
  training text the lone `␣` (id 32) appears 2,080 times and is followed by a digit
  1,783 times (86%), by whitespace 287 times (14%), and by a letter only three times
  (0.1%), because the regex glues a space to the following word (`␣answer`). A prompt
  ending in a space puts the model in a state it has barely seen: completions get worse.
  Strip trailing spaces, or use **token healing** (back up one token and constrain the
  next one to start with the removed text, as the `guidance` library does).
- **Glitch tokens.** Rumbelow & Watkins (2023) found GPT-2/3 tokens such as
  `SolidGoldMagikarp` (a Reddit username from r/counting) that existed in the
  tokenizer's training data but almost never in the model's: asked to repeat them, the
  models evaded, insulted the user or said something else entirely. It's the
  zero-count effect of section 7 at scale: an untrained embedding sitting in the
  vocabulary. Land & Bartolo (2024) detect such under-trained tokens automatically in
  many open models. Fix: train the tokenizer on the same distribution as the model.
- **Prompt boundaries.** A prompt `"https:"` followed by a model continuation `"//"` is
  tokenized differently than the full string `"https://"`; constrained decoding and
  "stop sequences" must handle token boundaries that don't match string boundaries.

## 10. Other tokenizers

| Algorithm | Used in | Training | Encoding |
|-----------|---------|----------|----------|
| **Byte-level BPE** (this folder) | GPT-2/3/4, LLaMA-3, Qwen, … | merge the most frequent pair | apply merges by rank |
| **WordPiece** (Schuster & Nakajima 2012; Wu et al. 2016) | BERT (30,522 tokens) | merge the pair with the highest score $\dfrac{\mathrm{count}(ab)}{\mathrm{count}(a) \cdot \mathrm{count}(b)}$: how much more often $a$ and $b$ meet than chance would predict | greedy longest-match from the left; continuation pieces marked `##ing` |
| **Unigram LM** (Kudo 2018) | T5, ALBERT, XLNet | start from a huge candidate set, repeatedly **remove** the pieces whose loss hurts the corpus likelihood least | the most probable split, where the chance of a split is the product of the chances of its pieces (a unigram model); the Viterbi algorithm finds it from left to right without trying all of them; can also **sample** splits (subword regularization) |
| **SentencePiece** (Kudo & Richardson 2018) | LLaMA-1/2 (BPE, 32k), T5 (Unigram), Gemma | a library implementing BPE and Unigram on raw text, with spaces as `▁` (no pre-tokenizer needed, works for languages without spaces) | |

- **Byte fallback** (SentencePiece, used by LLaMA-1/2): the vocabulary is characters
  and merges of characters; a character that isn't in it is encoded as `<0xE4><0xB8>…`
  byte tokens instead of `<unk>`. Same guarantee as byte-level BPE, different base.
- **tiktoken** (OpenAI) is an encoder only (no training), written in Rust: the regex
  split, then the rank-based merge loop of section 4 on each chunk, with a cache.
  `bpe_check.cpp` can put GPT-2's own 50,000 merges into our encoder and check that the
  ids are those of tiktoken. That is optional: the merges are a 456 KB file that you
  download first (the command is at the top of `bpe_check.cpp`). GPT-2's original code
  maps the 256 bytes to printable Unicode characters so the BPE could run on strings;
  that's why GPT-2 vocab files show `Ġthe` for `␣the`.
- **Tokenizer-free models** operate on bytes directly: ByT5 (Xue et al. 2022), and
  hierarchical models such as MEGABYTE (Yu et al. 2023) and the Byte Latent
  Transformer (Pagnoni et al. 2024) that group bytes into dynamic patches. They avoid
  every failure mode above but must deal with 3–4× longer sequences, which is exactly
  the trade-off measured in section 8.

## 11. Practical tips and debugging

- **Always round-trip.** `decode(encode(s)) == s` on weird inputs (emoji with ZWJ, flags,
  combining accents, `\r\n`, tabs, NUL, random code points) is the first test of any
  tokenizer (`bpe_check.cpp`).
- **Look at the tokens**, not just the ids: print `tok.token_str(i)` for a sample of
  your data (`bpe_visual.cpp` step 6). Surprises (code indentation as a dozen `␣`
  tokens, a domain term split into five pieces) show up immediately.
- **Train the tokenizer on data like your model's**, with the same mix of languages and
  code. Mismatch causes under-trained tokens (section 7) and poor compression.
- **Measure compression** (bytes per token) on held-out data for each domain/language
  you care about; it directly sets cost and context length.
- **Compare models in bits per byte** (or per character/word), never in per-token loss
  or perplexity, when tokenizers differ.
- **Never let user text produce special tokens**: encode untrusted input with special
  handling off (`Special::none` or the default `Special::refuse`), insert control
  tokens only from your own template code.
- **Use the model's own tokenizer and chat template**, byte for byte. A different
  whitespace convention or a missing BOS token silently degrades an open model.
- **Count tokens with the real tokenizer** for budgets (context limits, API cost); the
  "4 characters per token" rule of thumb holds only for English prose.
- **Strip trailing whitespace** from prompts, and be careful when a prompt ends in the
  middle of what would be one token.
- **Streaming decode**: emit text only when the accumulated bytes form complete UTF-8
  characters, otherwise you print `�` in the middle of a CJK character or an emoji.

## 12. From this folder to production / frontier labs (why this matters for an AI engineer)

Every system you will build sits on a tokenizer: pretraining data pipelines (tokenize
trillions of tokens once, store the ids), fine-tuning (chat templates, loss masks on
assistant tokens only, see `../finetuning/`), evals (comparing models with different
vocabularies needs bits per byte, see `../evals/`), RAG (chunk sizes are in tokens, see
`../rag/`), agents (tool-call formats are special-token templates, see `../agents/`),
and serving (stop sequences, streaming UTF-8, token-based billing and rate limits, see
`../serving/`).

| | this folder | GPT-2 (2019) | GPT-4o / LLaMA-3 class |
|---|---|---|---|
| Algorithm | byte-level BPE | byte-level BPE | byte-level BPE (tiktoken) |
| Training text | 210 KB English Markdown | WebText (~40 GB) | multilingual web + code, many TB |
| Merges | 3,840 | 50,000 | ~128k–200k vocabulary |
| Regex | GPT-4 style (a small scanner) | GPT-2 | GPT-4 style and newer |
| Special tokens | `<\|endoftext\|>`, ChatML | `<\|endoftext\|>` | chat roles, tools, end-of-turn, fill-in-the-middle |
| Speed | ~0.006 s for 210 KB (one thread, cached) | — | Rust, multi-threaded, GB/s |

What changes at scale is engineering, not the algorithm: the trainer runs over
deduplicated chunk counts from a huge sample (exactly our tally of chunks), encoding
runs in Rust in parallel over shards, and the vocabulary is designed together with the
model (size divisible by 64/128 for GPU efficiency, reserved special-token slots for
future chat/tool formats). Tokenizer changes are expensive: a new vocabulary means new
embeddings, so models keep their tokenizer for a whole family.

## 13. Interview check

Answer each one out loud in under a minute:

1. Why not use words as tokens? Why not characters? Why not raw bytes?
2. What is UTF-8? How many bytes for `a`, `é`, `世`, `🙂`, and how does a decoder know
   where a character starts?
3. Write the BPE training loop. What is the output of training?
4. How do you make BPE training fast? What do you count incrementally, and why does a
   heap need lazy deletion?
5. How does BPE encode a word it has never seen? Why "lowest rank first"?
6. Why must decoding replace invalid bytes (or buffer them), and when does it matter?
7. What does the pre-tokenization regex do, and what goes wrong without it?
8. What did GPT-4's regex change compared with GPT-2's, and why does the 3-digit rule
   matter?
9. What are special tokens? How do you stop users from injecting `<|im_end|>`?
10. What is a chat template? What happens if you use the wrong one?
11. How does vocabulary size trade off compression, parameters and compute? Estimate
    the embedding + head parameters of a 128k vocabulary at $d = 4096$.
12. What is the prefix property of BPE merges?
13. Why can't you compare per-token losses of two models with different tokenizers?
    Define bits per byte and convert a loss of 2.0 nats/token at 4 bytes/token.
14. Why might BPE-4096 lose to characters on a tiny corpus, and win at scale?
15. Why do LLMs struggle to count letters or reverse words?
16. Why are LLMs bad at arithmetic, and what tokenizer choices help?
17. What are glitch tokens (SolidGoldMagikarp)? Where do they come from and how do you
    detect them?
18. Why does the same text cost more tokens in Hindi than in English? Why does that
    matter commercially and for model quality?
19. Why can a trailing space in a prompt hurt the completion? What is token healing?
20. Byte-level BPE vs WordPiece vs Unigram/SentencePiece: how do training and
    encoding differ?
21. What is byte fallback?
22. Why do models keep the same tokenizer across versions? What does changing it cost?

## 14. Exercises

1. In `train_bpe` (`bpe.hpp`), delete `delta[p] -= freqs[w],` (forget to subtract the old
   pairs). Run `./run tokenizer/bpe_check` and watch the four "same merges" checks (and two
   more) FAIL. Then break
   `encode_chunk` by pushing only the right-hand new
   pair (delete `push(prev[i]),`) and watch both encoder checks catch it.
2. In `Tokenizer::encode`, cut the text into chunks first (`split_text`) and look for the
   special tokens inside every chunk. Which checks fail, and why do the special tokens
   disappear?
3. Change `best_pair` to break ties by the *largest* pair (`>=` instead of `>`). The naive
   trainer in `bpe_check.cpp` uses `best_pair`, but the heap in `train_bpe` has its own
   tie-break (`Candidate::operator<`), so the "same merges" checks fail on ties. Make the heap
   agree again and explain why a deterministic tie-break matters
   for reproducible tokenizers.
4. Train with `--pattern gpt2` and compare the number splits and compression with the
   default (`why_tokenization.cpp` does part of this; add bytes/token to the table).
5. Implement decoding for streaming: a class with `std::string push(i64 id)` that returns text
   only when the bytes form complete UTF-8 characters, and keeps the rest for the next call.
   Test it on emoji.
6. Add a **right-to-left 3-digit** split for numbers (e.g. pre-process `1234567` into
   `1|234|567`), retrain, and redo the digit-shape histogram of `why_tokenization.cpp`.
7. Implement WordPiece encoding (greedy longest match with `##` continuation) on top of
   our vocabulary, and compare its token counts with BPE on the held-out text.
8. Implement **BPE-dropout** (Provilkov et al. 2020): during encoding, skip each
   possible merge with probability $p$. Train the BPE-4096 model of `bpe_autograd.cpp`
   with it ($p = 0.1$): does the overfitting in section 8 shrink?
9. Find the zero-count tokens of section 7 in a trained BPE-4096 model from
   `bpe_autograd.cpp`: compare the norms of their `wte` rows with the others.
10. Run `./run tokenizer/bpe_autograd --vocabs 256 1024 2048` and plot best val bits
    per byte vs vocabulary size. Where is the optimum for this corpus? Try
    `--steps 1500`: does it move?
11. Download GPT-2's merges (the command is at the top of `bpe_check.cpp`), run
    `./run tokenizer/bpe_check` again and confirm our encoder reproduces GPT-2's ids. Then count
    how many GPT-2 tokens our 210 KB corpus needs vs our tokenizer.
12. Add a byte-fallback character tokenizer (characters seen $\ge N$ times + 256 byte
    tokens) and compare its compression and `<unk>`-free guarantee with byte-level BPE.

## 15. Resources

- Sennrich, Haddow & Birch (2016), *Neural Machine Translation of Rare Words with
  Subword Units* (BPE for NLP).
- Gage (1994), *A New Algorithm for Data Compression* (the original byte-pair encoding).
- Radford et al. (2019), *Language Models are Unsupervised Multitask Learners* (GPT-2:
  byte-level BPE and the pre-tokenization regex).
- Kudo (2018), *Subword Regularization: Improving Neural Network Translation Models
  with Multiple Subword Candidates* (the Unigram LM tokenizer).
- Kudo & Richardson (2018), *SentencePiece: A simple and language independent subword
  tokenizer and detokenizer for Neural Text Processing*.
- Andrej Karpathy, the `minbpe` repository and the video *Let's build the GPT Tokenizer*
  (2024): the rank-based encoder and the GPT-4 regex here follow the same design.
- Rumbelow & Watkins (2023), *SolidGoldMagikarp (plus, prompt generation)*, LessWrong
  (glitch tokens).
- Petrov, La Malfa, Torr & Bibi (2023), *Language Model Tokenizers Introduce Unfairness
  Between Languages* (NeurIPS 2023).
- Land & Bartolo (2024), *Fishing for Magikarp: Automatically Detecting Under-trained
  Tokens in Large Language Models*.
- Singh & Strouse (2024), *Tokenization counts: the impact of tokenization on
  arithmetic in frontier LLMs*.
- Schuster & Nakajima (2012), *Japanese and Korean Voice Search* (WordPiece); Wu et al.
  (2016), *Google's Neural Machine Translation System* (WordPiece in NMT).
- Provilkov, Emelianenko & Voita (2020), *BPE-Dropout: Simple and Effective Subword
  Regularization*.
- Gao et al. (2020), *The Pile: An 800GB Dataset of Diverse Text for Language Modeling*
  (reports bits per byte).
- Xue et al. (2022), *ByT5: Towards a token-free future with pre-trained byte-to-byte
  models*; Yu et al. (2023), *MEGABYTE*; Pagnoni et al. (2024), *Byte Latent
  Transformer: Patches Scale Better Than Tokens*.
- OpenAI `tiktoken` (GitHub) and Hugging Face `tokenizers` (GitHub): production
  encoders/trainers, written in Rust.
- The Unicode Standard and RFC 3629 (*UTF-8, a transformation format of ISO 10646*).
