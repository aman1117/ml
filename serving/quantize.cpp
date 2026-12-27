/// What int8 and int4 weights cost in quality (quantize.hpp), on the trained mini-GPT:
///
///   1. size, largest/mean weight error and loss on held-out text for fp32, fp16, int8 (one scale
///      per tensor or per channel) and int4 (per channel, groups of 64, groups of 32);
///   2. the OUTLIER problem: one column scaled up, without changing what the model computes, ruins
///      per-tensor int8 but not per-channel or group-wise scales;
///   3. KV-cache quantization (int8 / int4 per token and head).
///
///     ./run serving/quantize        (~2 s)
#include "serving/quantize.hpp"

#include "common/args.hpp"

using namespace serving;

int main(int argc, char** argv) {
    Args args(argc, argv, "Quantize the mini-GPT to 8 and 4 bits and measure what it costs.");
    args.done();
    auto [model, vocab, version] = get_model();

    print("\n== Pack/unpack: 4-bit values two per byte ==");
    const Array<i8> q({6, 1}, {-8, 7, -1, 0, 3, -5});
    const Array<u8> packed = pack_int4(q);
    std::vector<std::string> bytes;
    for (const u8 b : packed) bytes.push_back(f("0x{:02x}", b));
    print("  q = {} -> bytes {} -> unpacked {}", q.vec(), bytes, unpack_int4(packed).vec());

    print("\n== One matrix: h.0.mlp.c_fc.W (64 x 256) ==");
    const Linear<float>& layer = *model.blocks[0].mlp.c_fc;
    for (const Variant& v : VARIANTS) {
        if (v.scheme == Scheme::Fp32 || v.scheme == Scheme::Fp16) continue;
        const QLinear<float> small(layer, v.scheme, v.group);
        const Array<float> error = abs(layer.W - small.dequantize());
        print("  {:17s} {:6,d} bytes (fp32: {:,}) | max err {:.5f} <= max scale/2 {:.5f} | mean err {:.6f}", v.label,
              small.weight_bytes(), 4 * layer.W.size(), max(error), small.largest_scale() / 2, mean(error));
    }

    const QuantizationResults r = measure_quantization(model, vocab);
    const VariantResult& fp32 = r.variants[0];
    print("\n== Whole model: every Linear quantized (embeddings, LayerNorms, biases stay fp32) ==");
    print("  held-out text: serving/heldout.txt ({} chars never trained on); train text: ../rnn/input.txt (memorized)",
          heldout_ids(vocab).size());
    print("  {:17s} {:>9s} {:>9s} {:>8s} {:>9s} {:>9s} {:>7s} {:>10s} {:>8s} {:>8s}", "variant", "size", "x smaller",
          "max|dW|", "mean|dW|", "held bpc", "Δ", "train loss", "top-1 =", "KL");
    for (const VariantResult& v : r.variants)
        print("  {:17s} {:9,d} {:9.2f} {:8.5f} {:9.6f} {:9.4f} {:+7.4f} {:10.4f} {:8.1%} {:8.5f}", v.label, v.bytes,
              static_cast<double>(fp32.bytes) / static_cast<double>(v.bytes), v.max_error, v.mean_error, v.held_bits(),
              v.held_bits() - fp32.held_bits(), v.train_loss, v.agreement, v.kl);

    print("\n== The outlier problem: W_v column 5 of layer 0 x50, W_o row 5 / 50 (same function) ==");
    for (const VariantResult& v : r.outlier)
        print(
            "  {:17s} other columns: {:6.1%} rounded to 0, mean rel. error {:6.1%} | train loss {:.4f} | held bpc "
            "{:.4f} | top-1 agreement {:6.1%}",
            v.label, v.zero_fraction, v.relative_error, v.train_loss, v.held_bits(), v.agreement);
    print(
        "  fp32 is unchanged (the transform is exact). The largest weight of the matrix grew {:.1f}x, so\n"
        "  the one scale of per-tensor int8 is now {:.1f}x too coarse for every other weight; per-channel\n"
        "  and group scales are local, so only the outlier column pays. This is why LLM.int8() keeps\n"
        "  outlier features in fp16, SmoothQuant moves activation outliers into the weights, and\n"
        "  GPTQ/AWQ quantize per group with error compensation / activation-aware scaling.",
        r.scale_growth, r.scale_growth);

    print("\n== KV-cache quantization (per token and head, absmax) ==");
    for (const KVResult& k : r.kv)
        print("  {:5s} {:5d} bytes/token | held-out loss {:.4f} ({:+.4f})", k.bits == 32 ? "fp32" : f("int{}", k.bits),
              k.bytes_per_token, k.held_loss, k.held_loss - r.kv[0].held_loss);

    print("\n== Speed of one decode step with QLinear (median of 200) ==");
    for (const Variant& v : {VARIANTS[0], VARIANTS[3], VARIANTS[6]}) {
        GPT<float> small = quantize_model(model, v.scheme, v.group);
        print("  {:17s} {:.3f} ms", v.label, time_decode(small) * 1e3);
    }
    print(
        "  QLinear writes a whole float matrix before it multiplies, so small weights are SLOWER\n"
        "  here. Real kernels (kernels.cpp; bitsandbytes / GPTQ / AWQ / llama.cpp) widen the small\n"
        "  numbers inside the CPU's registers: then a memory-bound decode step moves 4-8x fewer bytes.");
}
