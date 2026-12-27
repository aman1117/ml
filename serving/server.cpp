/// Start the inference server (server.hpp) and talk to it with curl.
///
///     ./run serving/server                              (http://127.0.0.1:8000)
///     ./run serving/server --port 8080 --quantize int8
///     curl -s localhost:8000/v1/completions -d '{"prompt": "The keeper", "max_tokens": 60}'
///     curl -sN localhost:8000/v1/completions -d '{"prompt": "The sea", "stream": true}'
///     curl -s localhost:8000/metrics
///
/// Ctrl+C or a TERM signal shuts it down gracefully.
#include "serving/server.hpp"

#include <csignal>

#include "common/args.hpp"

using namespace serving;

namespace {
std::atomic<bool> stop_requested{false};
}

int main(int argc, char** argv) {
    Args args(argc, argv, "An HTTP inference server for the mini-GPT, from sockets and threads.");
    ServerOptions o;
    o.host = args.str("--host", o.host);
    o.port = static_cast<int>(args.integer("--port", o.port));
    o.quantization =
        args.choice("--quantize", "none", {"none", "int8", "int4"}, "serve int8 per-channel or int4 group-32 weights");
    o.engine.max_batch = args.integer("--max-batch", o.engine.max_batch);
    o.engine.kv_blocks = args.integer("--kv-blocks", 0, "blocks of 8 tokens (default: max-batch x 4)");
    o.engine.queue_size = static_cast<std::size_t>(args.integer("--queue-size", 32));
    o.limits.default_timeout =
        args.real("--timeout", o.limits.default_timeout, "seconds per request, if it does not say");
    o.limits.max_prompt_chars = args.integer("--max-prompt-chars", o.limits.max_prompt_chars);
    o.log_file = args.str("--log-file", log_path("server.jsonl"));  // not the log of the load test
    o.log_text = !args.flag("--no-log-text", "log prompt hashes, not text");
    const bool canary = args.choice("--canary", "none", {"none", "draft"},
                                    "also serve the small draft model as a canary version") == "draft";
    const double canary_fraction = args.real("--canary-frac", 0.1, "its share of the traffic");
    args.done();

    const std::unique_ptr<InferenceServer> server = build_server(o, canary);
    server->start();
    if (canary) server->set_canary(canary_fraction);
    const std::string url = server->url();
    print("\nListening on {}  (logs -> {})", url, shown_path(o.log_file));
    print("  curl -s {}/v1/completions -d '{{\"prompt\": \"The keeper\", \"max_tokens\": 60}}'", url);
    print("  curl -sN {}/v1/completions -d '{{\"prompt\": \"The sea\", \"stream\": true}}'", url);
    print("  curl -s {}/metrics     curl -s {}/health", url, url);
    print("Ctrl+C for a graceful shutdown.\n");
    std::fflush(stdout);

    for (const int signal : {SIGINT, SIGTERM}) std::signal(signal, [](int) { stop_requested = true; });
    while (!stop_requested) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    print("\nshutting down gracefully...");
    std::fflush(stdout);
    server->shutdown();
}
