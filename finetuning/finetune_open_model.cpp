/// LoRA fine-tuning of a real open model on the lighthouse chats, from the downloaded file to the merged
/// weights, all in this repository's own code:
///
///   1. download the model (default HuggingFaceTB/SmolLM2-135M-Instruct, 269 MB, once) and read its
///      weights, tokenizer and chat template (open_model.hpp) into the LLaMA of ../llama/,
///   2. render every chat with the model's own chat template; the loss mask is 1 only on the tokens
///      after the generation prompt (the answer + <|im_end|>),
///   3. evaluate BEFORE: greedy decoding with a KV cache, exact match and format adherence on
///      sft_test.jsonl (same splits as the char-level model),
///   4. put our LoRA (lora_autograd.hpp) on q_proj, k_proj, v_proj, o_proj, every other weight frozen,
///      and train with our loop,
///   5. evaluate AFTER, save ONLY the adapter weights (finetuning/open_lora.bin),
///   6. merge the saved adapters into the base weights, check that the logits are those of the trained
///      model, and evaluate the merged model.
///
/// Without a network (or without the curl program) it says so and stops with exit code 0. The files stay
/// in finetuning/data/, which git ignores.
///
///     ./run finetuning/finetune_open_model
///     ./run finetuning/finetune_open_model --steps 60
///     ./run finetuning/finetune_open_model --targets q_proj,v_proj --rank 4
///     ./run finetuning/finetune_open_model --model HuggingFaceTB/SmolLM2-360M-Instruct
#include <cmath>
#include <filesystem>
#include <numbers>
#include <optional>

#include "common/args.hpp"
#include "common/parallel.hpp"
#include "finetuning/lora_autograd.hpp"
#include "finetuning/open_model.hpp"

using namespace finetuning_autograd;
using finetuning::Chat;
using finetuning::Encoded;

namespace {

struct Options {
    std::string model;
    i64 rank, steps, batch_size;
    double alpha, lr;
};

/// A chat as token ids with its loss mask, using the model's OWN chat template. The mask is 1 on the
/// assistant's answer up to and including the first end-of-turn token; what the template writes after it (a
/// line break) is formatting, not something to generate.
Encoded encode_chat(const OpenModel& m, const std::vector<Message>& messages) {
    const std::string prompt = m.chat.render({messages[0]}, true), full = m.chat.render(messages);
    if (!full.starts_with(prompt)) throw std::logic_error("the prompt is not the beginning of the full chat");
    const std::vector<i64> p = m.tokenizer.encode(prompt);
    Encoded e{m.tokenizer.encode(full), {}};
    if (!std::equal(p.begin(), p.end(), e.ids.begin())) throw std::logic_error("the prompt is tokenized differently inside the full chat");
    const auto is_stop = [&](i64 id) { return std::find(m.stop_ids.begin(), m.stop_ids.end(), id) != m.stop_ids.end(); };
    const auto end = std::find_if(e.ids.begin() + static_cast<i64>(p.size()), e.ids.end(), is_stop);
    if (end != e.ids.end()) e.ids.erase(end + 1, e.ids.end());
    e.mask.assign(p.size(), 0);
    e.mask.resize(e.ids.size(), 1);
    return e;
}

/// Our own decode loop: one pass over the prompt, then one token at a time with the KV cache.
finetuning::Answer greedy(const OpenModel& m, const Message& question, i64 max_new = 24) {
    KVCache cache;
    std::vector<i64> answer;
    ArrF logits = next_logits(*m.llama, m.tokenizer.encode(m.chat.render({question}, true)), cache);
    bool stopped = false;
    while (static_cast<i64>(answer.size()) < max_new) {
        const i64 next = argmax(logits);
        stopped = std::find(m.stop_ids.begin(), m.stop_ids.end(), next) != m.stop_ids.end();
        if (stopped) break;
        answer.push_back(next);
        logits = next_logits(*m.llama, {next}, cache);
    }
    return {strip(m.tokenizer.decode(answer, true)), stopped};
}

/// "exact% / format%" for every split, printed on one line.
void evaluate(const OpenModel& m, const std::vector<Chat>& rows, const std::string& label) {
    const double t0 = now();
    std::vector<finetuning::Answer> answers(rows.size());
    parallel_for(static_cast<i64>(rows.size()), 1, [&](i64 lo, i64 hi) {  // the questions are independent: one thread each
        for (i64 i = lo; i < hi; ++i) answers[i] = greedy(m, rows[i].messages[0]);
    });
    std::vector<std::string> cells;
    for (const auto& [split, s] : finetuning::score(rows, answers)) cells.push_back(f("{} {:5.1f}%/{:5.1f}%", split, 100 * s.exact, 100 * s.format));
    print("  {:22s}{}   ({:.0f} s)", label, join(cells, "  "), now() - t0);
}

/// Our LoRA on every layer of the wanted kinds ("q_proj", ...). The names are those of the hub.
std::unique_ptr<LoRA<float>> inject_lora(LLaMA& llama, const std::vector<std::string>& targets, i64 r, double alpha) {
    auto lora = std::make_unique<LoRA<float>>(llama, r, alpha);
    for (std::size_t i = 0; i < llama.layers.size(); ++i) {
        auto& a = llama.layers[i].attention;
        auto& ffn = llama.layers[i].feed_forward;
        const std::vector<std::pair<std::string, Linear<float>*>> parts = {
            {"self_attn.q_proj", &a.wq}, {"self_attn.k_proj", &a.wk}, {"self_attn.v_proj", &a.wv}, {"self_attn.o_proj", &a.wo},
            {"mlp.gate_proj", &ffn.w1}, {"mlp.up_proj", &*ffn.w3}, {"mlp.down_proj", &ffn.w2}};
        for (const auto& [name, layer] : parts)
            if (std::find(targets.begin(), targets.end(), split(name, ".")[1]) != targets.end()) lora->add(f("model.layers.{}.{}", i, name), *layer);
    }
    return lora;
}

/// Supervised fine-tuning of the adapters, on the masked loss.
void train(const OpenModel& m, LoRA<float>& lora, const std::vector<Encoded>& data, const Options& o) {
    std::vector<Tensor<float>> params;
    for (const auto& [name, p] : lora.named_parameters()) params.push_back(p);
    AdamW<float> opt(params, o.lr, 0.0);
    TorchRng g(0);
    std::vector<i64> order;  // the chats still to use, epoch after epoch
    const double t0 = now();
    for (i64 step = 0; step < o.steps; ++step) {
        if (static_cast<i64>(order.size()) < o.batch_size) {
            const std::vector<i64> epoch = g.randperm(static_cast<i64>(data.size()));
            order.insert(order.end(), epoch.begin(), epoch.end());
        }
        std::vector<const Encoded*> rows;
        for (i64 i = 0; i < o.batch_size; ++i) rows.push_back(&data[order[i]]);
        order.erase(order.begin(), order.begin() + o.batch_size);
        const finetuning::PaddedBatch b = finetuning::pad_batch(rows);

        // The masked loss multiplies the other positions by 0, so their logits (49,152 numbers each) are
        // never needed: compute them for the trained positions only.
        std::vector<i64> trained, targets;
        for (i64 i = 0; i < b.mask.size(); ++i)
            if (b.mask[i] > 0) trained.push_back(i), targets.push_back(b.y[i]);
        lora.attach();
        const Tensor<float> x = hidden(*m.llama, b.x).reshape({b.x.size(), -1}).take(trained);
        const i64 n = static_cast<i64>(trained.size());
        const Tensor<float> loss = masked_ce(unembed(*m.llama, x), ArrI({n}, targets), ArrD({n}, 1.0));

        const i64 warmup = std::max<i64>(1, o.steps / 10);
        const double progress = static_cast<double>(std::max<i64>(0, step - warmup)) / static_cast<double>(std::max<i64>(1, o.steps - warmup));
        opt.set_lr(o.lr * std::min(1.0, static_cast<double>(step + 1) / static_cast<double>(warmup)) * 0.5 * (1 + std::cos(std::numbers::pi * progress)));
        opt.zero_grad();
        loss.backward();
        clip_grad_norm(params, 1.0);
        opt.step();
        if (step % std::max<i64>(1, o.steps / 6) == 0 || step == o.steps - 1)
            print("  step {:3d} | masked loss {:.4f} | lr {:.1e} | {:5.1f} s", step, loss.item(), opt.lr(), now() - t0);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "LoRA fine-tuning of an open model, with everything written in this repository.");
    Options o;
    o.model = args.str("--model", "HuggingFaceTB/SmolLM2-135M-Instruct", "a LLaMA-type model with a ChatML template on huggingface.co");
    std::vector<std::string> targets = finetuning::parse_targets(args.str("--targets", "q_proj,k_proj,v_proj,o_proj", "also possible: gate_proj, up_proj, down_proj"),
                                                                 {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"});
    o.rank = args.integer("--rank", 8);
    o.alpha = args.real("--alpha", 16.0);
    o.steps = args.integer("--steps", 200);
    o.batch_size = args.integer("--batch-size", 8);
    o.lr = args.real("--lr", 1e-3);
    const i64 threads = args.integer("--threads", 8);
    const i64 eval_train = args.integer("--eval-train", 24, "train chats to evaluate on");
    args.done();
    set_num_threads(static_cast<int>(threads));

    double t0 = now();
    const std::string folder = finetuning::data_path("data/" + split(o.model, "/").back());
    print("loading {} (weights, tokenizer and chat template)...", o.model);
    if (const auto problem = download_model(o.model, folder)) {
        print("{}.\nThis program needs the files of an open model once. Everything else in this folder runs without a network. Skipping.", *problem);
        return 0;
    }
    std::optional<OpenModel> loaded;
    try {
        loaded.emplace(load_open_model(o.model, folder));
    } catch (const std::exception& e) {  // another kind of model, a damaged file, ...
        print("could not load {}: {}. Skipping.", o.model, e.what());
        return 0;
    }
    OpenModel& m = *loaded;
    const i64 n_all = m.llama->n_params();
    print("  {:.1f}M params, vocab {}, loaded in {:.0f} s", static_cast<double>(n_all) / 1e6, m.tokenizer.size(), now() - t0);

    const finetuning::Dataset d = finetuning::load_data();
    const Encoded first = encode_chat(m, d.train[0].messages);
    const i64 n_trained = std::count(first.mask.begin(), first.mask.end(), 1);
    print("\nthe chat template renders a training chat as:\n{}", m.chat.render(d.train[0].messages));
    print("-> {} tokens, loss on the last {}: {}\n", first.ids.size(), n_trained, repr(m.tokenizer.decode({first.ids.end() - n_trained, first.ids.end()})));

    std::vector<Chat> rows(d.train.begin(), d.train.begin() + std::min<i64>(eval_train, static_cast<i64>(d.train.size())));
    rows.insert(rows.end(), d.test.begin(), d.test.end());
    print("exact / format per split (greedy decoding):");
    evaluate(m, rows, "before fine-tuning");

    std::sort(targets.begin(), targets.end());
    const std::unique_ptr<LoRA<float>> lora = inject_lora(*m.llama, targets, o.rank, o.alpha);
    i64 n_lora = 0;
    for (const auto& [name, p] : lora->named_parameters()) n_lora += p.size();
    print("\nLoRA r={} alpha={:g} injected into {} Linear layers ({}): {:,} trainable params = {:.2f}% of {:,}", o.rank, o.alpha, lora->layers.size(), join(targets, ","), n_lora,
          100 * static_cast<double>(n_lora) / static_cast<double>(n_all), n_all);

    std::vector<Encoded> data;
    for (const Chat& c : d.train) data.push_back(encode_chat(m, c.messages));
    train(m, *lora, data, o);
    lora->attach();
    print();
    evaluate(m, rows, "after LoRA SFT");

    Archive file;
    file.put_text("config", Json::object({{"model", o.model}, {"r", o.rank}, {"alpha", o.alpha}, {"targets", Json(targets)}}).dump());
    for (const auto& [name, p] : lora->named_parameters()) file.put(name, p.value());
    const std::string path = finetuning::data_path("open_lora.bin");
    file.save(path);
    print("\nsaved ONLY the adapters: {} ({:.1f} MB, vs {:.0f} MB for the float32 model)", shown_path(path), static_cast<double>(std::filesystem::file_size(path)) / 1e6, 4 * static_cast<double>(n_all) / 1e6);

    // The pretrained model and the adapter file must be all that is needed to get the fine-tuned model back.
    const NoGrad no_grad;
    const ArrI probe({1, static_cast<i64>(first.ids.size())}, first.ids);
    const ArrF tuned = (*m.llama)(probe).value();
    const Archive saved = Archive::load(path);
    for (const auto& [name, p] : lora->named_parameters()) p.node()->value = saved.get<float>(name);
    lora->merge();
    print("merged the saved adapters into the base weights: max |logit diff| = {:.1e}", max_abs_diff((*m.llama)(probe).value(), tuned));
    evaluate(m, rows, "merged model");
}
