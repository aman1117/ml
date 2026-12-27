/// Load-test the inference server the way real traffic would (load_test.hpp): 20 seconds of random
/// arrivals with every kind of fault, a burst, input drift and a canary rollout. The server's request
/// log is what ./run serving/monitor analyzes.
///
///     ./run serving/load_test                        (~23 s; starts a server in this process)
///     ./run serving/load_test --duration 60 --rate 60 --no-faults
///     ./run serving/load_test --url http://127.0.0.1:8000     (a server that is already running)
#include "serving/load_test.hpp"

#include "common/args.hpp"

using namespace serving;

int main(int argc, char** argv) {
    Args args(argc, argv, "Open-loop load test with injected faults.");
    LoadTest o;
    o.url = args.str("--url", "", "a running server (default: start one in this process)");
    o.traffic.duration = args.real("--duration", o.traffic.duration, "seconds of traffic");
    o.traffic.rate = args.real("--rate", o.traffic.rate, "mean requests per second");
    o.traffic.burst = args.integer("--burst", o.traffic.burst, "requests fired at once at 60% of the run");
    o.traffic.faults = !args.flag("--no-faults", "only normal traffic");
    o.traffic.drift = !args.flag("--no-drift");
    o.traffic.seed = static_cast<u64>(args.integer("--seed", 0));
    o.server.quantization = args.choice("--quantize", "none", {"none", "int8", "int4"}, "weights of our own server");
    o.server.log_file = args.str("--log-file", o.server.log_file, "where our own server logs; overwritten");
    o.canary_fraction = args.real("--canary-frac", o.canary_fraction, "traffic share of the canary model (own server)");
    o.canary_at = args.real("--canary-at", o.canary_at, "when it starts, as a fraction of the run");
    o.canary = !args.flag("--no-canary");
    args.done();
    if (!o.url.empty() && fetch_metrics(o.url).empty()) {
        print("No server at {}. Start one with: ./run serving/server", o.url);
        return 1;
    }
    run_load_test(o);
}
