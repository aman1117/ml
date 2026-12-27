/// Watch LoRA, the SFT loss mask and one DPO pair, step by step, in your terminal.
///
/// With the real models of lora.hpp (base, LoRA SFT, LoRA DPO):
///   1. a frozen W0 (d x d) next to the adapter A (d x r) and B (r x d): shapes, parameter counts,
///      and why B starts at zero,
///   2. one token through a LoRA layer: x W0, the r-number bottleneck x A, and the correction
///      (alpha/r)(x A) B,
///   3. the trained update ΔW = (alpha/r) A B of a real layer as a heatmap, and its singular values:
///      exactly r of them are non-zero,
///   4. merging: W0 + ΔW gives the same outputs with zero extra cost,
///   5. the SFT loss mask on a chat: which characters are trained, and the loss on each of them
///      before and after fine-tuning,
///   6. one DPO preference pair: log-probs under the policy and the frozen reference, the implicit
///      rewards, the margin and the loss.
///
/// Uses finetuning/base.bin + lora.bin if they exist (made by ./run finetuning/lora), otherwise
/// trains them first.
///
///     ./run finetuning/lora_visual                     (press Enter for the next step)
///     ./run finetuning/lora_visual --no-pause
///     ./run finetuning/lora_visual --layer h.1.mlp.c_proj
#include "common/args.hpp"
#include "common/linalg.hpp"
#include "common/parallel.hpp"
#include "common/term.hpp"
#include "finetuning/lora.hpp"

using namespace finetuning;

namespace {

void next_step() {
    pause("\n  [Enter] next step ");
    print("\n" + repeat("=", 78) + "\n");
}

/// The first n numbers of v: "[+0.05 -0.08 …]".
std::string vec(const ArrF& v, i64 n = 6) {
    std::vector<std::string> s;
    for (i64 i = 0; i < std::min(n, v.size()); ++i) s.push_back(f("{:+.2f}", v[i]));
    return "[" + join(s, " ") + (v.size() > n ? " …]" : "]");
}
std::string values(const ArrD& s, i64 first, i64 last, const std::string& spec) {
    std::vector<std::string> out;
    for (i64 i = first; i < std::min(last, s.size()); ++i) out.push_back(format_one(s[i], spec));
    return join(out, " ");
}

/// |M| as shades, averaged over blocks so that the picture has at most max_rows x max_cols cells.
void heatmap(const ArrF& M, const std::string& title, i64 max_rows = 16, i64 max_cols = 64) {
    const std::vector<std::string> shades = {" ", "░", "▒", "▓", "█"};
    const i64 r = std::max<i64>(1, (M.dim(0) + max_rows - 1) / max_rows), c = std::max<i64>(1, (M.dim(1) + max_cols - 1) / max_cols);
    ArrD cells({M.dim(0) / r, M.dim(1) / c});
    for (i64 i = 0; i < cells.dim(0) * r; ++i)
        for (i64 j = 0; j < cells.dim(1) * c; ++j) cells(i / r, j / c) += std::fabs(M(i, j)) / static_cast<double>(r * c);
    const double scale = max(cells) + 1e-12;
    print("  {}  ({}x{}, |values| averaged over {}x{} blocks; █ = {:.3f})", title, M.dim(0), M.dim(1), r, c, scale);
    for (i64 i = 0; i < cells.dim(0); ++i) {
        std::string line = "   │";
        for (i64 j = 0; j < cells.dim(1); ++j) line += shades[std::min(4, static_cast<int>(cells(i, j) / scale * 4.999))];
        print("{}│", line);
    }
}

/// The layer on show, and the first of its adapters (q for the fused q/k/v matrix).
struct View {
    std::string name;
    LoRALinear<float>& layer;
    const LoRALinear<float>::Adapter& adapter;
    ArrF W0;  ///< the columns of the frozen weight that the adapter changes
};
View view(GPT<float>& model, const std::string& name) {
    std::vector<std::string> names;
    for (auto& [n, layer] : lora_layers(model)) {
        const auto& a = layer->adapters[0];
        if (n == name) return {name, *layer, a, layer->W.slice(a.columns.begin, a.columns.end, 1)};
        names.push_back(n);
    }
    print("--layer must be one of: {}", join(names, ", "));
    std::exit(2);
}

// ---------------------------------------------------------------- the steps

void step1(const View& v, GPT<float>& adapted, GPT<float>& base) {
    const auto& [columns, A, B, dA, dB, h] = v.adapter;
    const i64 n_in = v.W0.dim(0), n_out = v.layer.W.dim(1), r = v.layer.r;
    print("{}", cyan("Step 1: a frozen weight and a tiny adapter next to it"));
    print("\n  Layer {} of the trained mini-GPT. Full fine-tuning would change\n"
          "  every entry of W0. LoRA freezes W0 and learns ΔW = (alpha/r)·A·B instead:\n",
          v.name);
    print("      {}  ({} x {}) = {:6,} numbers   frozen", cyan("W0"), n_in, n_out, v.layer.W.size());
    print("      {}   ({} x {})  = {:6,} numbers   trained, starts random  N(0, 1/{})", yellow("A"), A.dim(0), r, A.size(), n_in);
    print("      {}   ({} x {})  = {:6,} numbers   trained, starts at ZERO", yellow("B"), r, B.dim(1), B.size());
    print("      alpha = {:g}, r = {}  ->  scale alpha/r = {:g}\n", v.layer.alpha, r, v.layer.scale);
    print("  Why B = 0: then ΔW = A·B = 0, so the adapted model starts EXACTLY equal to the\n"
          "  pretrained one (no random damage), while dL/dB = s·(xA)ᵀ·dy is not zero, so\n"
          "  training can start. (If both were 0, both gradients would be 0 forever.)\n");
    print("  parameter count for one d x d matrix (LoRA: r·(d + d)):");
    const std::vector<i64> ranks = {1, 8, 64};
    std::string line = f("  {:>6s}{:>14s}", "d", "full d²");
    for (const i64 k : ranks) line += f("{:>12s}", f("r={}", k));
    print("{}", line);
    for (const i64 d : {64, 768, 4096, 8192}) {
        line = f("  {:6d}{:14,}", d, d * d);
        for (const i64 k : ranks) line += f("{:12,}", lora_param_count(d, d, k));
        print("{}", line);
    }
    const i64 n_lora = n_params(lora_params(adapted)), n_all = base.n_params();
    print("\n  The whole model: {:,} adapter numbers on q,k,v,o,fc,proj of both layers = {:.1%} of {:,}.\n"
          "  (At d = 4096, r = 8 is 0.4% per matrix: that is why a 7B model's LoRA file is ~10-100 MB, not 14 GB.)",
          n_lora, static_cast<double>(n_lora) / static_cast<double>(n_all), n_all);
}

void step2(const View& v, GPT<float>& adapted, const ArrI& chat) {
    print("{}", cyan("Step 2: one token through the LoRA layer"));
    adapted.forward(chat);
    const ArrF x = v.layer.x.row(0).row(-1);  // the input this layer saw at the last position (<|end|>)
    const ArrF frozen = matmul(x, v.W0), h = matmul(x, v.adapter.A), delta = matmul(h, v.adapter.B) * static_cast<float>(v.layer.scale);
    print("\n  x (the input at the last character of a training chat), {} numbers:\n      {}", x.size(), cyan(vec(x)));
    print("  frozen path   x·W0               {} numbers: {}   ‖·‖ = {:.2f}", frozen.size(), vec(frozen), norm(frozen));
    print("  adapter path  h = x·A            {}   <- only {} numbers!", yellow(vec(h, 8)), h.size());
    print("                (alpha/r)·h·B      {} numbers: {}   ‖·‖ = {:.2f}", delta.size(), yellow(vec(delta)), norm(delta));
    print("  output        x·W0 + b + (alpha/r)·(x·A)·B\n");
    print("  Everything the adapter adds has to squeeze through {} numbers per token. The\n"
          "  correction is {:.0%} of the size of the frozen output here.",
          h.size(), norm(delta) / norm(frozen));
    print("  Backward (lora.hpp, checked by gradient_check.cpp):\n"
          "      dB = s·hᵀ·dy     dA = s·xᵀ·(dy·Bᵀ)     dx = dy·W0ᵀ + s·(dy·Bᵀ)·Aᵀ     and no dW0.");
}

void step3(const View& v) {
    print("{}\n", cyan("Step 3: the trained update ΔW = (alpha/r)·A·B is low-rank"));
    const ArrF dW = v.layer.delta_W().slice(v.adapter.columns.begin, v.adapter.columns.end, 1);
    heatmap(v.W0, "W0 (frozen, pretrained)");
    print();
    heatmap(dW, "ΔW after LoRA SFT");
    const ArrD s0 = svd(v.W0.as<double>()).S, s = svd(dW.as<double>()).S;
    const i64 r = v.layer.r;
    // The weights are floats: a singular value below their rounding error counts as zero.
    const double rounding = s0[0] * static_cast<double>(std::max(v.W0.dim(0), v.W0.dim(1))) * std::numeric_limits<float>::epsilon();
    print("\n  singular values of W0: {} …  (rank {})", values(s0, 0, 10, ".2f"), matrix_rank(v.W0.as<double>(), rounding));
    print("  singular values of ΔW: {}  then {} …", yellow(values(s, 0, r, ".2f")), values(s, r, r + 3, ".0e"));
    print("\n  ΔW is a {}x{} matrix but has exactly rank {}: every column is a mix of the {} columns of A.", dW.dim(0), dW.dim(1), matrix_rank(dW.as<double>(), 1e-5), r);
    print("  ‖ΔW‖/‖W0‖ = {:.2f}: a small, structured nudge. The bet of LoRA (Hu et al. 2021): the CHANGE a\n"
          "  fine-tune needs has low 'intrinsic rank', even when W0 itself is full rank.",
          norm(dW) / norm(v.W0));
}

void step4(const View& v, GPT<float>& adapted, const ArrI& chat) {
    print("{}", cyan("Step 4: merging for inference"));
    const ArrF before = adapted.forward(chat);
    v.layer.merge();
    const ArrF after = adapted.forward(chat);
    v.layer.unmerge();
    print("\n  W_merged = W0 + (alpha/r)·A·B  (one {}x{} add, once)", v.W0.dim(0), v.layer.W.dim(1));
    print("  max |logits(merged) - logits(adapter)| over the whole chat = {:.1e}", max_abs_diff(after, before));
    print("  (float32 rounding). After merging, inference costs exactly what the base model\n"
          "  costs: no extra matmuls, no extra latency. Unmerge (W0 -= ΔW) to swap in a\n"
          "  different adapter: one base model in memory, many cheap task adapters.");
}

/// -log p of every character of the text after the first.
std::vector<double> char_losses(GPT<float>& model, const std::vector<i64>& ids) {
    const i64 T = static_cast<i64>(ids.size()) - 1;
    const ArrD p = softmax(model.forward(ArrI({1, T}, {ids.begin(), ids.end() - 1})).as<double>());
    std::vector<double> loss;
    for (i64 t = 0; t < T; ++t) loss.push_back(-std::log(p(0, t, ids[t + 1])));
    return loss;
}

void step5(const Chat& chat, Pipeline& p) {
    print("{}", cyan("Step 5: the SFT loss mask: train on the answer, not on the question"));
    const MaskedText m = render_with_mask(chat.messages);
    const std::vector<std::string> chars = utf8_chars(m.text);
    const std::vector<i64> ids = p.vocab.encode(m.text);
    const std::vector<double> before = char_losses(p.base, ids), after = char_losses(p.sft, ids);
    print("\n  {}\n", show(m.text));
    print("  Each character is a target for the position before it. mask = 1 (green) only\n"
          "  for the assistant's answer and its <|end|>: the prompt is context, not a target.\n");
    print("  {:>13s} {:>5s} {:>10s} {:>9s}", "target", "mask", "loss base", "loss SFT");
    const std::size_t question = utf8_len(chat.question());
    double sum_before = 0, sum_after = 0;
    i64 n = 0;
    for (std::size_t t = 0; t < before.size(); ++t) {
        const bool trained = m.mask[t + 1] > 0;
        if (trained) sum_before += before[t], sum_after += after[t], ++n;
        if (!trained && t > 1 && t != question - 1 && t != question) continue;
        const std::string line = f("  {:>13s} {:5d} {:10.2f} {:9.3f}", chars[t + 1] == " " ? "␣" : show(chars[t + 1]), m.mask[t + 1], before[t], after[t]);
        print("{}", trained ? green(line) : dim(line));
    }
    const double V = static_cast<double>(p.vocab.size()), k = static_cast<double>(n);
    print("\n  masked loss = mean over the {} green rows: base {:.2f} -> SFT {:.3f}  (uniform guessing: ln({}) = {:.2f})", n, sum_before / k, sum_after / k, p.vocab.size(), std::log(V));
    print("  The base model has NEVER seen <|end|> ({:.1f} nats on it): SFT must teach it to STOP.\n"
          "  (Rows of the prompt are skipped above except a few; their loss is computed but multiplied by 0.)",
          before.back());
}

void step6(const Preference& pair, Pipeline& p) {
    print("{}", cyan("Step 6: one DPO preference pair"));
    const auto logp = [&](const std::string& answer, bool policy) {
        set_lora_enabled(p.dpo, policy);  // adapters off = the reference
        std::vector<Message> messages = pair.prompt;
        messages.push_back({"assistant", answer});
        const Encoded e = encode_chat(messages, p.vocab);
        const PaddedBatch b = pad_batch({&e});
        const double lp = sequence_logprob(p.dpo.forward(b.x), b.y, b.mask).logp[0];
        set_lora_enabled(p.dpo, true);
        return lp;
    };
    const double beta = p.config.beta;
    const double ref_w = logp(pair.chosen, false), ref_l = logp(pair.rejected, false), pi_w = logp(pair.chosen, true), pi_l = logp(pair.rejected, true);
    const double z = beta * ((pi_w - ref_w) - (pi_l - ref_l));
    print("\n  prompt    {}\n  chosen    {}\n  rejected  {}   (a confident made-up answer)", repr(pair.prompt[0].content), green(repr(pair.chosen)), red(repr(pair.rejected)));
    print("  (SFT only saw refusal demos for {}; this lighthouse is not one of them)\n", join({LIGHTHOUSES.begin(), LIGHTHOUSES.begin() + 3}, ", "));
    print("  log π(answer | prompt) = sum of the log-probs of the answer's characters + <|end|>\n"
          "                              reference (SFT, frozen)   policy (after DPO)   difference");
    print("  chosen                      {:12.2f}           {:14.2f}     {:+8.2f}", ref_w, pi_w, pi_w - ref_w);
    print("  rejected                    {:12.2f}           {:14.2f}     {:+8.2f}\n", ref_l, pi_l, pi_l - ref_l);
    print("  implicit rewards  β·(log π - log π_ref), β = {}:", beta);
    print("      chosen {}    rejected {}", green(f("{:+.2f}", beta * (pi_w - ref_w))), red(f("{:+.2f}", beta * (pi_l - ref_l))));
    print("  margin  z = {:+.2f}      DPO loss = -log σ(z) = {:.4f}   (log 2 = 0.693 at the start)\n", z, -log_sigmoid(z));
    print("  The reference is the SAME network with its DPO adapter switched off, so DPO\n"
          "  needed no second model in memory. The gradient pushes log π(chosen) up and\n"
          "  log π(rejected) down, weighted by σ(-z): pairs the policy already gets right\n"
          "  (z >> 0) stop contributing. Without the reference term, nothing would stop the\n"
          "  policy from drifting arbitrarily far from the SFT model; β sets how far.");
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "LoRA, the loss mask and a DPO pair, step by step.");
    const std::string name = args.str("--layer", "h.0.attn.c_proj", "which adapted layer to show");
    if (args.flag("--no-pause")) no_pause();
    args.done();
    set_num_threads(4);

    const bool have = file_exists(lora_path()) && file_exists(base_path());
    if (!have) print("No finetuning/lora.bin yet: training base -> LoRA SFT -> DPO first. They are saved, so this happens once.\n");
    Pipeline p = load_pipeline();
    if (have) print("{}", dim("(loaded base.bin and the SFT + DPO adapters from lora.bin)\n"));
    // The SFT model once more, with its adapter still separate, to look at A and B.
    GPT<float> adapted = p.base;
    apply_lora(adapted, p.config.r, p.config.alpha, p.config.targets);
    get_params(p.adapters, "sft.", lora_params(adapted));
    const View v = view(adapted, name);
    const Dataset data = load_data();
    const std::vector<i64> ids = p.vocab.encode(render(data.train[0].messages));
    const ArrI chat({1, static_cast<i64>(ids.size())}, ids);
    // An out-of-scope question about a lighthouse that had NO refusal demo in SFT.
    const Preference pair = *std::find_if(data.prefs.begin(), data.prefs.end(), [](const Preference& q) {
        const auto about = [&](const std::string& place) { return contains(q.prompt[0].content, place); };
        return q.kind == "out_of_scope" && std::none_of(LIGHTHOUSES.begin(), LIGHTHOUSES.begin() + 3, about);
    });

    step1(v, adapted, p.base);
    next_step();
    step2(v, adapted, chat);
    next_step();
    step3(v);
    next_step();
    step4(v, adapted, chat);
    next_step();
    step5(data.train[0], p);
    next_step();
    step6(pair, p);
    next_step();
    print("{} Next: ./run finetuning/finetune (full FT vs LoRA, forgetting, DPO at a bigger scale).", green("Done."));
}
