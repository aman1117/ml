/// Measure exact search, IVF and PQ (index.hpp): recall@10, milliseconds per query and bytes per vector, on
/// our corpus and on 100,000 synthetic vectors with and without clusters.
///
///     ./run rag/index
///     ./run rag/index --n 200000
///
/// Saves rag/index_results.bin for make_figures.cpp.
#include "common/args.hpp"
#include "rag/index_benchmark.hpp"

int main(int argc, char** argv) {
    lab::Args args(argc, argv, "Recall, latency and memory of exact search, IVF and product quantization.");
    const lab::i64 n = args.integer("--n", 100000, "synthetic vectors"), dim = args.integer("--dim", 128);
    args.done();
    rag::benchmark::run(n, dim);
}
