/// The whole fine-tuning pipeline with every backward pass written by hand (lora.hpp):
///
///   1. pretrain a mini-GPT on ../rnn/input.txt (saved as finetuning/base.bin),
///   2. SFT it on the lighthouse chats with LoRA (only A and B train), then merge the adapters,
///   3. DPO with a fresh LoRA, whose reference model is "the same weights with LoRA switched off",
///   4. evaluate all three models on the held-out questions and on the story (forgetting).
///
/// finetune.cpp does the bigger version (full fine-tuning, replay, plain DPO against DPO + NLL).
///
///     ./run finetuning/lora
///     ./run finetuning/lora --rank 2 --targets q,v
#include "finetuning/lora.hpp"

#include "common/args.hpp"
#include "common/parallel.hpp"

using namespace finetuning;

int main(int argc, char** argv) {
    Args args(argc, argv, "LoRA SFT and LoRA DPO of a mini-GPT, with hand-written backward passes.");
    PipelineOptions o;
    o.rank = args.integer("--rank", o.rank);
    o.alpha = args.real("--alpha", o.alpha);
    o.targets = parse_targets(args.str("--targets", join(ALL_TARGETS, ","), "comma list from q,k,v,o,fc,proj"));
    o.sft_steps = args.integer("--sft-steps", o.sft_steps);
    o.sft_lr = args.real("--sft-lr", o.sft_lr);
    o.dpo_steps = args.integer("--dpo-steps", o.dpo_steps);
    o.dpo_lr = args.real("--dpo-lr", o.dpo_lr);
    o.beta = args.real("--beta", o.beta);
    o.nll = args.real("--nll", o.nll, "NLL weight on the chosen answers");
    args.done();
    set_num_threads(4);

    Pipeline p = run_pipeline(o);
    const Dataset data = load_data();
    std::vector<Chat> rows = data.train;
    rows.insert(rows.end(), data.test.begin(), data.test.end());
    print_table_header();
    print_table_row("base (no chat)", p.base, rows, p);
    print_table_row("LoRA SFT", p.sft, rows, p);
    print_table_row("LoRA SFT + DPO", p.dpo, rows, p);
}
