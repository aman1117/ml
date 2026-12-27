#pragma once
/// @file
/// A real HTTP inference server for the mini-GPT, from sockets and threads only: the moving parts
/// of vLLM / TGI without the framework.
///
///     client ──HTTP──> handler thread ──validate──> bounded queue ──> engine thread
///                      (one per connection)          (429 when full)   (continuous batching
///                      waits on the job's events  <── tokens ─────────  over a paged KV cache)
///                      and writes JSON or SSE
///     every request -> one JSON line in serving/out/requests.jsonl  (monitor.cpp reads it)
///     GET /metrics  -> Prometheus text format, written by hand       (dashboards, alerts)
///
/// Endpoints
///   POST /v1/completions  {"prompt": str, "max_tokens": int, "temperature": float, "top_k": int|null,
///                          "seed": int|null, "stop": str|[str]|null, "stream": bool, "timeout_s": float}
///                         -> {"id", "object", "model", "created", "choices": [{"text", "index",
///                             "finish_reason"}], "usage", "timing", "warnings"}
///                         "stream": true -> server-sent events over chunked transfer encoding
///   GET  /health          is it alive and ready? (503 while it drains on shutdown)
///   GET  /metrics         request counters by status, latency/TTFT histograms, tokens, queue depth,
///                         in-flight requests, batch size, KV blocks in use
///
/// Production behaviour: strict validation (400 with an error type), a longest prompt, a timeout per
/// request (504), a bounded queue with backpressure (429 + Retry-After), slow clients (408), clients
/// that hang up (499 in the logs), and a graceful shutdown (stop accepting, finish the work, flush
/// the logs).

#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <thread>

#include "common/net.hpp"
#include "serving/quantize.hpp"
#include "serving/speculative.hpp"

namespace serving {

/// A queue between threads. push() never waits: it returns false if the queue is full.
template <class T>
class Channel {
  public:
    explicit Channel(std::size_t capacity = SIZE_MAX) : capacity_(capacity) {}
    bool push(T item) {
        {
            const std::lock_guard lock(m_);
            if (items_.size() >= capacity_) return false;
            items_.push_back(std::move(item));
        }
        filled_.notify_one();
        return true;
    }
    /// The oldest item, or nothing if none arrives within `timeout` seconds.
    std::optional<T> pop(double timeout) {
        std::unique_lock lock(m_);
        if (!filled_.wait_for(lock, std::chrono::duration<double>(timeout), [&] { return !items_.empty(); }))
            return std::nullopt;
        T item = std::move(items_.front());
        items_.pop_front();
        return item;
    }
    i64 size() const {
        const std::lock_guard lock(m_);
        return static_cast<i64>(items_.size());
    }

  private:
    std::size_t capacity_;
    std::deque<T> items_;
    mutable std::mutex m_;
    std::condition_variable filled_;
};

// ---------------------------------------------------------------- metrics (Prometheus text format)

using Labels = std::map<std::string, std::string>;
inline std::string label_text(const Labels& labels) {
    std::vector<std::string> parts;
    for (const auto& [key, value] : labels) parts.push_back(key + "=\"" + value + "\"");
    return parts.empty() ? "" : "{" + join(parts, ",") + "}";
}

/// A counter (only goes up) or a gauge (goes up and down), one number per combination of labels.
class Metric {
  public:
    Metric(std::string name, std::string kind, std::string help)
        : name_(std::move(name)), kind_(std::move(kind)), help_(std::move(help)) {}
    void inc(double n = 1, const Labels& labels = {}) {
        const std::lock_guard lock(m_);
        values_[label_text(labels)] += n;
    }
    void set(double v, const Labels& labels = {}) {
        const std::lock_guard lock(m_);
        values_[label_text(labels)] = v;
    }
    std::string render() const {
        const std::lock_guard lock(m_);
        std::string s = f("# HELP {} {}\n# TYPE {} {}\n", name_, help_, name_, kind_);
        for (const auto& [labels, v] : values_) s += f("{}{} {:.10g}\n", name_, labels, v);
        return s;
    }

  private:
    std::string name_, kind_, help_;
    std::map<std::string, double> values_;
    mutable std::mutex m_;
};

/// Counts of observations up to each limit. The buckets are cumulative: _bucket{le="0.1"} counts
/// everything <= 0.1, and le="+Inf" counts everything.
class LatencyHistogram {
  public:
    LatencyHistogram(std::string name, std::string help,
                     std::vector<double> limits = {0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5,
                                                   10})
        : name_(std::move(name)), help_(std::move(help)), limits_(std::move(limits)), counts_(limits_.size() + 1) {}
    void observe(double x) {
        const std::lock_guard lock(m_);
        ++counts_[static_cast<std::size_t>(std::lower_bound(limits_.begin(), limits_.end(), x) - limits_.begin())];
        sum_ += x, ++count_;
    }
    std::string render() const {
        const std::lock_guard lock(m_);
        std::string s = f("# HELP {} {}\n# TYPE {} histogram\n", name_, help_, name_);
        i64 so_far = 0;
        for (std::size_t i = 0; i < counts_.size(); ++i) {
            so_far += counts_[i];
            s += f("{}_bucket{{le=\"{}\"}} {}\n", name_, i < limits_.size() ? f("{:g}", limits_[i]) : "+Inf", so_far);
        }
        return s + f("{}_sum {:.6f}\n{}_count {}\n", name_, sum_, name_, count_);
    }

  private:
    std::string name_, help_;
    std::vector<double> limits_;
    std::vector<i64> counts_;  ///< per bucket; the last one is for everything above the limits
    double sum_ = 0;
    i64 count_ = 0;
    mutable std::mutex m_;
};

struct Metrics {
    Metric requests{"serving_requests_total", "counter", "Completion requests by HTTP status code."};
    Metric errors{"serving_errors_total", "counter", "Failed requests by error type."};
    Metric tokens{"serving_generated_tokens_total", "counter", "Tokens generated."};
    Metric prompt_tokens{"serving_prompt_tokens_total", "counter", "Prompt tokens read."};
    Metric steps{"serving_engine_steps_total", "counter", "Continuous-batching engine steps."};
    Metric queue{"serving_queue_depth", "gauge", "Requests waiting for a batch slot."};
    Metric inflight{"serving_inflight_requests", "gauge", "Accepted requests not finished yet."};
    Metric batch{"serving_batch_size", "gauge", "Sequences in the running batch."};
    Metric kv_used{"serving_kv_blocks_used", "gauge", "Paged KV-cache blocks in use."};
    Metric kv_total{"serving_kv_blocks_total", "gauge", "Paged KV-cache blocks."};
    Metric info{"serving_model_info", "gauge", "The model being served."};
    Metric uptime{"serving_uptime_seconds", "gauge", "Seconds since start."};
    LatencyHistogram latency{"serving_request_latency_seconds", "End-to-end latency of successful completions."};
    LatencyHistogram ttft{"serving_time_to_first_token_seconds", "Arrival to first generated token."};

    std::string render() const {
        std::string s;
        for (const Metric* m : {&requests, &errors, &tokens, &prompt_tokens, &steps, &queue, &inflight, &batch,
                                &kv_used, &kv_total, &info, &uptime})
            s += m->render();
        return s + latency.render() + ttft.render();
    }
};
/// 'name{labels}' -> value, from the text above (for tests and the load tester).
inline std::map<std::string, double> parse_prometheus(const std::string& text) {
    std::map<std::string, double> out;
    for (const std::string& line : split_lines(text)) {
        const std::size_t space = line.rfind(' ');
        if (space != std::string::npos && line[0] != '#')
            out[line.substr(0, space)] = std::stod(line.substr(space + 1));
    }
    return out;
}

// ---------------------------------------------------------------- request validation, response schema

/// A request that cannot be served: an HTTP status and a type that programs can react to.
struct ApiError : std::runtime_error {
    ApiError(int status, std::string type, const std::string& message)
        : std::runtime_error(message), status(status), type(std::move(type)) {}
    int status;
    std::string type;
};
/// Writing failed: nobody is listening any more.
struct ClientGone : std::runtime_error {
    ClientGone() : std::runtime_error("the client closed the connection") {}
};

struct Limits {
    i64 max_prompt_chars = 512, max_tokens_cap = 256, default_max_tokens = 64;
    double default_timeout = 10, max_timeout = 60;
    std::size_t max_body_bytes = 65536;
};
struct CompletionParams {
    std::string prompt;
    i64 max_tokens = 0;
    double temperature = 0.8;
    std::optional<i64> top_k, seed;
    std::vector<std::string> stop;
    bool stream = false;
    double timeout_s = 0;
};

/// The request schema. Returns clean parameters or throws ApiError(400, type, message). It is
/// strict: unknown fields are rejected, so a client's typo ("max_token") fails loudly instead of
/// silently using a default.
inline CompletionParams validate_completion(const Json& body, i64 vocab_size, const Limits& limits = {}) {
    const auto require = [](bool ok, const char* type, const std::string& message) {
        if (!ok) throw ApiError(400, type, message);
    };
    const auto is_real = [](const Json& x) { return x.is_number() && std::isfinite(x.number()); };
    require(body.is_object(), "invalid_body", "the body must be a JSON object");
    std::set<std::string> unknown;
    for (const auto& [key, value] : body.members())
        if (static const std::set<std::string> known = {"prompt", "max_tokens", "temperature", "top_k", "seed", "stop",
                                                        "stream", "timeout_s"};
            !known.count(key))
            unknown.insert(key);
    require(unknown.empty(), "unknown_field",
            "unknown field(s): " + repr(std::vector<std::string>(unknown.begin(), unknown.end())));

    CompletionParams p;
    const Json prompt = body.get("prompt");
    require(prompt.is_string() && !prompt.str().empty(), "invalid_prompt", "'prompt' must be a non-empty string");
    p.prompt = prompt.str();
    const i64 length = static_cast<i64>(utf8_len(p.prompt));
    require(length <= limits.max_prompt_chars, "prompt_too_long",
            f("prompt has {} chars, max {}", length, limits.max_prompt_chars));

    const Json max_tokens = body.get("max_tokens", limits.default_max_tokens);
    require(max_tokens.is_int() && max_tokens.integer() >= 1 && max_tokens.integer() <= limits.max_tokens_cap,
            "invalid_max_tokens", f("'max_tokens' must be an integer in [1, {}]", limits.max_tokens_cap));
    p.max_tokens = max_tokens.integer();

    const Json temperature = body.get("temperature", p.temperature);
    require(is_real(temperature) && temperature.number() >= 0 && temperature.number() <= 2, "invalid_temperature",
            "'temperature' must be a number in [0, 2]");
    p.temperature = temperature.number();

    if (const Json top_k = body.get("top_k"); !top_k.is_null()) {
        require(top_k.is_int() && top_k.integer() >= 1 && top_k.integer() <= vocab_size, "invalid_top_k",
                f("'top_k' must be null or an integer in [1, {}]", vocab_size));
        p.top_k = top_k.integer();
    }
    if (const Json seed = body.get("seed"); !seed.is_null()) {
        require(seed.is_int() && seed.integer() >= 0, "invalid_seed", "'seed' must be null or a non-negative integer");
        p.seed = seed.integer();
    }
    if (Json stop = body.get("stop"); !stop.is_null()) {
        if (stop.is_string()) stop = Json::array({stop});
        bool ok = stop.is_array() && stop.size() <= 4;
        for (std::size_t i = 0; ok && i < stop.size(); ++i) {
            const Json& s = stop.items()[i];
            ok = s.is_string() && !s.str().empty() && utf8_len(s.str()) <= 16;
            if (ok) p.stop.push_back(s.str());
        }
        require(ok, "invalid_stop", "'stop' must be null, a string or a list of <= 4 strings (1-16 chars)");
    }
    const Json stream = body.get("stream", false);
    require(stream.is_bool(), "invalid_stream", "'stream' must be true or false");
    p.stream = stream.boolean();

    const Json timeout = body.get("timeout_s", limits.default_timeout);
    require(is_real(timeout) && timeout.number() > 0 && timeout.number() <= limits.max_timeout, "invalid_timeout",
            f("'timeout_s' must be in (0, {}]", limits.max_timeout));
    p.timeout_s = timeout.number();
    return p;
}

/// What is wrong with a completion response (nothing = it follows the schema).
inline std::vector<std::string> check_response_schema(const Json& r) {
    std::vector<std::string> errors;
    const auto want = [&](const char* key, Json::Type type, const char* name) {
        if (r.get(key).type() != type) errors.push_back(f("{}: expected {}", key, name));
    };
    for (const char* key : {"id", "object", "model"}) want(key, Json::String, "a string");
    want("created", Json::Int, "an integer");
    for (const char* key : {"choices", "warnings"}) want(key, Json::Array, "a list");
    for (const char* key : {"usage", "timing"}) want(key, Json::Object, "an object");
    if (!errors.empty()) return errors;
    const Json &choices = r["choices"], &usage = r["usage"];
    const Json reason = choices.size() == 1 ? choices[0].get("finish_reason") : Json();
    if (choices.size() != 1 || !choices[0].get("text").is_string() ||
        (reason != Json("length") && reason != Json("stop")))
        errors.push_back("choices: expected one {text, index, finish_reason in length|stop}");
    for (const char* key : {"prompt_tokens", "completion_tokens", "total_tokens"})
        if (!usage.get(key).is_int())
            return errors.push_back("usage: expected integer prompt/completion/total_tokens"), errors;
    if (usage["total_tokens"].integer() != usage["prompt_tokens"].integer() + usage["completion_tokens"].integer())
        errors.push_back("usage: total != prompt + completion");
    return errors;
}

// ---------------------------------------------------------------- the engine thread

/// What the engine tells the handler thread of a request.
struct Event {
    enum Kind { Admitted, Token, Done } kind;
    double time;              ///< when it happened (seconds since 1970)
    i64 token = 0;            ///< Token: its id
    std::string reason = "";  ///< Done: "length", "stop", "timeout", "cancelled", "error" or "shutdown"
    i64 preemptions = 0;      ///< Done: how often the request lost its KV blocks
};

class Engine;
/// What a handler thread and the engine thread share for one request. The request belongs to the
/// engine; the handler only reads the events and may set `cancelled`.
struct Job {
    std::string id;
    Request request;
    double deadline = 0;
    Engine* engine = nullptr;
    Channel<Event> events;
    std::atomic<bool> cancelled{false};
};

/// Prints a line to stderr with the time.
inline void note(const std::string& message) { eprint("{} {}", iso_time(wall_clock()), message); }

struct EngineOptions {
    i64 max_batch = 16, kv_blocks = 0, block_size = 8;  ///< 0 blocks: enough for max_batch full windows
    std::size_t queue_size = 32;
};
/// One model + its scheduler + its worker thread. A canary model gets an engine of its own.
class Engine {
  public:
    Engine(GPT<float> model, std::string version, const EngineOptions& o, Metrics& metrics)
        : version(std::move(version)),
          model_(std::move(model)),
          kv_(PagedKVCache<float>::for_model(
              model_, o.kv_blocks ? o.kv_blocks : o.max_batch * ceil_div(model_.config.block_size, o.block_size),
              o.block_size)),
          batcher_(model_, kv_, o.max_batch),
          queue_(o.queue_size),
          metrics_(metrics),
          label_{{"model", this->version}} {
        metrics.kv_total.set(static_cast<double>(kv_.num_blocks), label_);
    }
    ~Engine() { stop(); }
    void start() {
        thread_ = std::thread([this] { loop(); });
    }
    /// Finish the current step and end the thread. Whoever is still waiting gets "shutdown".
    void stop() {
        stopping_ = true;
        if (thread_.joinable()) thread_.join();
        while (!jobs_.empty()) finish(jobs_.begin()->second, "shutdown");
        while (const auto job = queue_.pop(0)) finish(*job, "shutdown");
    }

    /// Backpressure: never queue more than the queue holds. False means 429.
    bool submit(const std::shared_ptr<Job>& job) {
        ++inflight_;
        if (queue_.push(job)) return true;
        --inflight_;
        return false;
    }
    i64 depth() const { return queue_.size() + waiting_; }
    i64 inflight() const { return inflight_; }

    const std::string version;

  private:
    void loop() {
        while (!stopping_) {
            // 1. Pull new requests while the batch has room. The others wait in OUR bounded queue,
            //    not in an unbounded list inside the scheduler.
            while (static_cast<i64>(batcher_.running.size() + batcher_.waiting.size()) < batcher_.max_batch) {
                const auto job = queue_.pop(batcher_.has_work() ? 0 : 0.02);
                if (!job) break;
                jobs_[(*job)->request.rid] = *job;
                batcher_.add((*job)->request);
            }
            // 2. Timeouts and clients that gave up free their KV blocks right away.
            std::vector<std::shared_ptr<Job>> hopeless;
            for (const auto& [rid, job] : jobs_)
                if (job->cancelled || wall_clock() > job->deadline) hopeless.push_back(job);
            for (const auto& job : hopeless) drop(job, job->cancelled ? "cancelled" : "timeout");
            // 3. One engine step.
            if (batcher_.has_work()) step();
            waiting_ = static_cast<i64>(batcher_.waiting.size());
            metrics_.queue.set(static_cast<double>(depth()), label_);
            metrics_.inflight.set(static_cast<double>(inflight_), label_);
            metrics_.batch.set(static_cast<double>(batcher_.running.size()), label_);
            metrics_.kv_used.set(static_cast<double>(kv_.num_blocks) - static_cast<double>(kv_.free.size()), label_);
        }
    }
    void step() {
        const double begin = wall_clock();
        StepResult result;
        try {
            result = batcher_.step();
        } catch (const std::exception& e) {  // never leave handlers waiting for a dead engine
            note(f("ERROR engine step failed: {}", e.what()));
            while (!jobs_.empty()) drop(jobs_.begin()->second, "error");
            return;
        }
        const double end = wall_clock();
        metrics_.steps.inc(1, label_);
        for (const auto& [r, n] : result.prefills)
            if (r->out.size() <= 1)
                jobs_.at(r->rid)->events.push({Event::Admitted, begin});  // its waiting ended when this step began
        for (const auto& [r, token] : result.tokens) jobs_.at(r->rid)->events.push({Event::Token, end, token});
        for (const Request* r : result.finished) finish(jobs_.at(r->rid), r->finish_reason);
    }
    void drop(const std::shared_ptr<Job>& job, const std::string& reason) {
        batcher_.abort(job->request, reason);
        finish(job, reason);
    }
    void finish(const std::shared_ptr<Job> job,
                const std::string& reason) {  // by value: erasing it from jobs_ must not end its life
        job->events.push({Event::Done, wall_clock(), 0, reason, job->request.n_preempted});
        jobs_.erase(job->request.rid);
        --inflight_;
    }

    GPT<float> model_;
    PagedKVCache<float> kv_;
    ContinuousBatcher<float> batcher_;
    Channel<std::shared_ptr<Job>> queue_;
    Metrics& metrics_;
    Labels label_;
    std::map<i64, std::shared_ptr<Job>> jobs_;  // by request id; used by the engine thread only
    std::atomic<i64> inflight_{0}, waiting_{0};
    std::atomic<bool> stopping_{false};
    std::thread thread_;
};

// ---------------------------------------------------------------- HTTP

/// One client connection: reads requests from it and writes responses to it.
///
/// common/net.hpp has a ready HttpServer, but it answers slow, oversized and unfinished requests by
/// itself. Here they must reach the log and the metrics too, so this class reads the bytes.
class Connection {
    Socket socket_;

  public:
    HttpWriter out{socket_};

    Connection(Socket s, const std::atomic<bool>& closing, double read_timeout)
        : socket_(std::move(s)), closing_(closing), read_timeout_(read_timeout) {
        socket_.set_timeout(0.1);  // wake up often enough to notice that the server is closing
        socket_.no_delay();        // send each token at once
    }
    /// The next request, without its body. Nothing if the client has gone or stays silent.
    std::optional<HttpRequest> next_request() {
        const double deadline = now() + read_timeout_;
        std::size_t end;
        while ((end = buffer_.find("\r\n\r\n")) == std::string::npos)
            if (buffer_.size() > 16384 || !fill(deadline)) return std::nullopt;
        const std::vector<std::string> lines = split(std::string_view(buffer_).substr(0, end), "\r\n"),
                                       first = split(lines[0]);
        buffer_.erase(0, end + 4);
        if (first.size() != 3) return std::nullopt;
        HttpRequest q{first[0], first[1], first[2], {}, ""};
        for (std::size_t i = 1; i < lines.size(); ++i)
            if (const std::size_t colon = lines[i].find(':'); colon != std::string::npos)
                q.headers[lower(lines[i].substr(0, colon))] = strip(lines[i].substr(colon + 1));
        out.keep_alive = lower(q.header("connection")) != "close";
        return q;
    }
    /// Exactly Content-Length bytes. The connection cannot be used again after an error, because
    /// the rest of the body may still arrive.
    std::string read_body(const HttpRequest& q, std::size_t max_bytes) {
        const std::string text = q.header("content-length");
        if (text.empty() || text.size() > 12 || text.find_first_not_of("0123456789") != std::string::npos)
            throw broken(411, "missing_content_length", "Content-Length is required");
        const std::size_t n = std::stoull(text);
        if (n > max_bytes) throw broken(413, "body_too_large", f("body is {} bytes", n));
        for (const double deadline = now() + read_timeout_; buffer_.size() < n;)
            if (!fill(deadline)) {
                if (!socket_.timed_out()) throw ClientGone();
                throw broken(408, "slow_client", f("body not received within {:g} s", read_timeout_));
            }
        const std::string body = buffer_.substr(0, n);
        buffer_.erase(0, n);
        return body;
    }
    /// Start a response of unknown length: the pieces follow as "chunks".
    void begin_events(const std::string& id) {
        check(
            socket_.send_all(f("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: "
                               "no-cache\r\nTransfer-Encoding: chunked\r\nX-Request-Id: {}\r\n\r\n",
                               id)));
    }
    /// One server-sent event, as one chunk: <length in hex>\r\n<bytes>\r\n.
    void event(const std::string& data) { check(out.write("data: " + data + "\n\n")); }
    void end_events() { check(out.end_stream()); }
    void send(int status, const Json& body, std::map<std::string, std::string> headers = {}) {
        headers["Content-Type"] = "application/json";
        check(out.send({status, headers, body.dump()}));
    }

  private:
    static void check(bool sent) {
        if (!sent) throw ClientGone();
    }
    ApiError broken(int status, const std::string& type, const std::string& message) {
        out.keep_alive = false;
        return {status, type, message};
    }
    /// Wait for more bytes. False if the client has gone or the deadline has passed.
    bool fill(double deadline) {
        do {
            const std::string more = socket_.receive(65536);
            buffer_ += more;
            if (!more.empty()) return true;
        } while (socket_.timed_out() && now() < deadline && !closing_);
        return false;
    }

    const std::atomic<bool>& closing_;
    double read_timeout_;
    std::string buffer_;
};

// ---------------------------------------------------------------- the application

struct ServerOptions {
    std::string quantization = "none", host = "127.0.0.1";
    int port = 8000;  ///< 0 picks a free one
    EngineOptions engine;
    Limits limits;
    std::string log_file = log_path("requests.jsonl");
    bool log_text = true;     ///< false: log a hash of the prompt, no text
    double read_timeout = 5;  ///< seconds for a request to arrive completely
    bool quiet = false;
};
struct Canary {
    GPT<float> model;
    std::string version;
};

class InferenceServer {
  public:
    /// `canary` is a second model version that gets a share of the traffic (none until set_canary()
    /// is called): the way new versions are rolled out.
    InferenceServer(GPT<float> model, Vocab vocab, const std::string& version, const ServerOptions& o = {},
                    std::optional<Canary> canary = {})
        : options_(o),
          vocab_(std::move(vocab)),
          context_(model.config.block_size),
          // The kernel's queue of connections that were not accepted yet. With a short one a burst of
          // clients gets connection errors before our code ever sees them; we want them inside,
          // where the bounded queue can answer 429 + Retry-After.
          listener_(o.port, o.host, 512) {
        stable_ = std::make_unique<Engine>(std::move(model), version, o.engine, metrics_);
        metrics_.info.set(1, {{"version", version}, {"quantization", o.quantization}, {"role", "stable"}});
        if (canary) {
            canary_ = std::make_unique<Engine>(std::move(canary->model), canary->version, o.engine, metrics_);
            metrics_.info.set(1, {{"version", canary->version}, {"quantization", o.quantization}, {"role", "canary"}});
        }
        std::filesystem::create_directories(std::filesystem::path(o.log_file).parent_path());
        log_.open(o.log_file, std::ios::app | std::ios::binary);
    }
    ~InferenceServer() { shutdown(0); }

    void start() {
        for (Engine* e : engines()) e->start();
        accepting_ = std::thread([this] { accept_loop(); });
        say(f("INFO serving {} ({}) on {}", stable_->version, options_.quantization, url()));
    }
    /// Graceful: refuse new work (503, /health says so), let the requests in flight finish (for up to
    /// `drain` seconds), stop the engines, close the connections, flush the log.
    void shutdown(double drain = 10) {
        if (closing_ || !accepting_.joinable()) return;
        draining_ = true;
        say(f("INFO draining: {} in flight", inflight()));
        for (const double deadline = now() + drain; inflight() > 0 && now() < deadline;)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        for (Engine* e : engines()) e->stop();
        closing_ = true;
        accepting_.join();  // and with it every connection
        log_.close();
        say(f("INFO stopped after {:.1f} s", wall_clock() - started_));
    }

    void set_canary(double fraction) {
        if (!canary_ && fraction > 0) throw std::invalid_argument("there is no canary model");
        canary_fraction_ = fraction;
        say(f("INFO canary {} now gets {:.0%} of traffic", canary_ ? canary_->version : "-", fraction));
    }
    std::string url() const { return f("http://{}:{}", options_.host, listener_.port()); }
    std::string version() const { return stable_->version; }
    std::string canary_version() const { return canary_ ? canary_->version : ""; }

  private:
    std::vector<Engine*> engines() const {
        return canary_ ? std::vector{stable_.get(), canary_.get()} : std::vector{stable_.get()};
    }
    i64 depth() const {
        i64 n = 0;
        for (const Engine* e : engines()) n += e->depth();
        return n;
    }
    i64 inflight() const {
        i64 n = 0;
        for (const Engine* e : engines()) n += e->inflight();
        return n;
    }
    void say(const std::string& message) const {
        if (!options_.quiet) note(message);
    }
    /// Sticky by request id: a hash gives every id a number in [0, 1); the canary gets the ids below
    /// its share.
    Engine& route(const std::string& id) const {
        const double u = static_cast<double>(from_be(sha256(id).substr(0, 4))) / 4294967296.0;
        return canary_ && u < canary_fraction_ ? *canary_ : *stable_;
    }

    /// One handler thread per connection.
    void accept_loop() {
        std::vector<std::future<void>> connections;  // leaving this function waits for all of them
        while (!closing_) {
            std::erase_if(connections, [](const std::future<void>& c) {
                return c.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
            });
            if (std::optional<Socket> s = listener_.accept(0.1))
                connections.push_back(
                    std::async(std::launch::async, [this, s = std::move(*s)]() mutable { serve(std::move(s)); }));
        }
        listener_.close();
    }
    void serve(Socket s) {
        Connection c(std::move(s), closing_, options_.read_timeout);
        try {
            do {
                const std::optional<HttpRequest> q = c.next_request();
                if (!q) return;
                if (q->method == "GET" && q->path() == "/health") health(c);
                else if (q->method == "GET" && q->path() == "/metrics") metrics_page(c);
                else if (q->method == "POST" && q->path() == "/v1/completions") completion(c, *q);
                else c.send(404, error_body("not_found", q->path()));
            } while (c.out.keep_alive);
        } catch (const ClientGone&) {  // nothing left to do
        }
    }

    static Json error_body(const std::string& type, const std::string& message) {
        return Json::object({{"error", Json::object({{"type", type}, {"message", message}})}});
    }
    void health(Connection& c) const {
        c.send(draining_ ? 503 : 200, Json::object({{"status", draining_ ? "draining" : "ok"},
                                                    {"model", stable_->version},
                                                    {"quantization", options_.quantization},
                                                    {"uptime_s", round_to(wall_clock() - started_, 1)},
                                                    {"canary", canary_ ? Json(canary_->version) : Json()},
                                                    {"canary_frac", canary_fraction_.load()},
                                                    {"queue_depth", depth()},
                                                    {"inflight", inflight()}}));
    }
    void metrics_page(Connection& c) {
        metrics_.uptime.set(wall_clock() - started_);
        c.out.send(200, metrics_.render(), "text/plain; version=0.0.4");
    }

    // ---- one completion request

    /// What the handler thread learns about its request, for the response, the metrics and the log.
    struct Progress {
        std::string id;
        double arrival;
        Json log;  ///< the log line, filled in step by step
        std::shared_ptr<Job> job;
        std::optional<double> admitted, first_token, done;
        i64 prompt_tokens = 0, preemptions = 0;
        std::vector<i64> out;
        std::vector<std::string> warnings;
    };
    static std::string new_id() {
        std::random_device entropy;
        const u64 bits = u64{entropy()} << 32 | entropy();
        return f("cmpl-{:012x}", bits >> 16);
    }
    /// Every log line has the same fields in the same order; unknown ones are null.
    Json empty_log(const std::string& id, double arrival) const {
        Json line = Json::object({{"ts", iso_time(arrival)},
                                  {"request_id", id},
                                  {"model_version", stable_->version},
                                  {"quantization", options_.quantization}});
        for (const char* key : {"status",        "error_type",    "error",
                                "params",        "prompt_chars",  "prompt_tokens",
                                "unknown_chars", "unknown_frac",  "prompt_truncated",
                                "max_tokens",    "temperature",   "top_k",
                                "seed",          "stop",          "stream",
                                "timeout_s",     "output_tokens", "finish_reason",
                                "queue_s",       "ttft_s",        "latency_s",
                                "tpot_s",        "queue_depth",   "inflight",
                                "preemptions",   "rep4",          "loop_period",
                                "prompt_sha",    "prompt",        "output"})
            line[key] = Json();
        line["queue_depth"] = depth(), line["inflight"] = inflight();
        return line;
    }

    void completion(Connection& c, const HttpRequest& q) {
        Progress p;
        p.id = new_id(), p.arrival = wall_clock(), p.log = empty_log(p.id, p.arrival);
        const auto failed = [&](int status, const std::string& type, const std::string& message) {
            if (p.job) p.job->cancelled = true;
            p.log["status"] = status, p.log["error_type"] = type, p.log["error"] = message;
        };
        const auto answer = [&](int status, const std::string& type, const std::string& message) {
            std::map<std::string, std::string> headers = {{"X-Request-Id", p.id}};
            if (status == 429) headers["Retry-After"] = "1";
            try {
                c.send(status, error_body(type, message), headers);
            } catch (const ClientGone&) {  // it is in the log anyway
                c.out.keep_alive = false;
            }
        };
        try {
            if (draining_) throw ApiError(503, "shutting_down", "server is shutting down");
            const bool stream = submit(p, c.read_body(q, options_.limits.max_body_bytes));
            if (stream) stream_answer(c, p);
            else whole_answer(c, p);
        } catch (const ApiError& e) {
            failed(e.status, e.type, e.what());
            answer(e.status, e.type, e.what());
        } catch (const ClientGone& e) {
            failed(499, "client_disconnected", e.what());
            c.out.keep_alive = false;
        } catch (const std::exception& e) {
            note(f("ERROR internal error: {}", e.what()));
            failed(500, "internal_error", e.what());
            answer(500, "internal_error", "oops");
        }
        record(p);
    }

    /// Parse, validate, tokenize, and hand the request to an engine. Returns true if the client wants
    /// a stream.
    bool submit(Progress& p, const std::string& raw) {
        if (utf8_encode(utf8_decode(raw)) != raw) throw ApiError(400, "invalid_json", "the body is not valid UTF-8");
        Json body;
        try {
            body = Json::parse(raw);
        } catch (const std::invalid_argument& e) {
            throw ApiError(400, "invalid_json", e.what());
        }
        // Log what we can, even if the request turns out to be invalid.
        if (body.get("prompt").is_string())
            p.log["prompt"] = body["prompt"], p.log["prompt_chars"] = utf8_len(body["prompt"].str());
        if (body.is_object()) {
            Json rest = body;
            rest.erase("prompt");
            p.log["params"] = utf8_prefix(rest.dump(), 200);
        }
        const CompletionParams v = validate_completion(body, vocab_.size(), options_.limits);
        const Tokens tokens = encode(vocab_, v.prompt);
        p.prompt_tokens = static_cast<i64>(tokens.ids.size());
        const bool truncated = p.prompt_tokens > context_;
        const auto or_null = [](const std::optional<i64>& x) { return x ? Json(*x) : Json(); };
        p.log["params"] = Json();  // they get fields of their own
        p.log["prompt_tokens"] = p.prompt_tokens, p.log["unknown_chars"] = tokens.n_unknown,
        p.log["prompt_truncated"] = truncated;
        p.log["unknown_frac"] =
            round_to(static_cast<double>(tokens.n_unknown) / static_cast<double>(utf8_len(v.prompt)), 4);
        p.log["max_tokens"] = v.max_tokens, p.log["temperature"] = v.temperature, p.log["top_k"] = or_null(v.top_k),
        p.log["seed"] = or_null(v.seed);
        p.log["stop"] = v.stop.empty() ? Json() : Json(v.stop), p.log["stream"] = v.stream,
        p.log["timeout_s"] = v.timeout_s;
        if (tokens.ids.empty())
            throw ApiError(400, "no_known_characters", "the prompt has no characters the model knows");

        // Characters without an id are dropped and a long prompt loses its beginning. Silent
        // truncation is a classic production bug: always tell the caller.
        const std::vector<std::string> some(
            tokens.unknown.begin(), tokens.unknown.begin() + std::min<std::ptrdiff_t>(10, std::ssize(tokens.unknown)));
        if (tokens.n_unknown > 0)
            p.warnings.push_back(f("dropped {} unknown character(s): {}", tokens.n_unknown, some));
        if (truncated)
            p.warnings.push_back(
                f("prompt longer than the {}-token context: only the last {} characters are used", context_, context_));

        p.job = std::make_shared<Job>();
        p.job->id = p.id;
        p.job->deadline = p.arrival + v.timeout_s;
        p.job->engine = &route(p.id);
        p.job->request = {.prompt = tokens.ids,
                          .max_tokens = v.max_tokens,
                          .temperature = v.temperature,
                          .top_k = v.top_k.value_or(0),
                          .arrival = p.arrival};
        if (v.seed)
            p.job->request.seed = static_cast<u64>(*v.seed), p.job->request.rng = Generator(*p.job->request.seed);
        for (const std::string& s : v.stop)  // a stop string with unknown characters can never appear
            if (const Tokens t = encode(vocab_, s); t.n_unknown == 0) p.job->request.stop.push_back(t.ids);
        p.log["model_version"] = p.job->engine->version;
        if (!p.job->engine->submit(p.job)) throw ApiError(429, "overloaded", "queue is full, retry later");
        return v.stream;
    }

    /// The next event of the job, or "timeout" when its deadline has passed.
    static Event next_event(Progress& p) {
        for (;;) {
            if (std::optional<Event> e = p.job->events.pop(std::max(p.job->deadline - wall_clock(), 0.0))) {
                if (e->kind == Event::Admitted) p.admitted = p.admitted.value_or(e->time);
                if (e->kind == Event::Token) p.first_token = p.first_token.value_or(e->time), p.out.push_back(e->token);
                if (e->kind == Event::Done) p.done = e->time, p.preemptions = e->preemptions;
                return *e;
            }
            if (wall_clock() < p.job->deadline) continue;
            p.job->cancelled = true;  // the engine will free its memory
            return {Event::Done, wall_clock(), 0, "timeout"};
        }
    }
    static bool success(const std::string& reason) { return reason == "length" || reason == "stop"; }
    static ApiError error_for(const std::string& reason) {
        if (reason == "timeout") return {504, "timeout", "request exceeded its timeout_s"};
        if (reason == "shutdown") return {503, "shutting_down", "server is shutting down"};
        if (reason == "cancelled") return {499, "client_disconnected", "cancelled"};
        return {500, "engine_error", "the engine failed"};
    }
    /// The response body. A stop sequence is not part of the returned text.
    Json result(Progress& p, const std::string& reason) const {
        std::size_t cut = 0;
        if (reason == "stop")
            for (const std::vector<i64>& s : p.job->request.stop)
                if (s.size() <= p.out.size() && std::equal(s.begin(), s.end(), p.out.end() - std::ssize(s)))
                    cut = std::max(cut, s.size());
        p.out.resize(p.out.size() - cut);
        const std::string text = vocab_.decode(p.out);
        const i64 n = static_cast<i64>(p.out.size());
        const auto since_arrival = [&](std::optional<double> t) {
            return round_to(t.value_or(wall_clock()) - p.arrival, 6);
        };
        p.log["finish_reason"] = reason;
        return Json::object(
            {{"id", p.id},
             {"object", "text_completion"},
             {"model", p.job->engine->version},
             {"created", static_cast<i64>(p.arrival)},
             {"choices", Json::array({Json::object({{"text", text}, {"index", 0}, {"finish_reason", reason}})})},
             {"usage", Json::object({{"prompt_tokens", p.prompt_tokens},
                                     {"completion_tokens", n},
                                     {"total_tokens", p.prompt_tokens + n}})},
             {"timing", Json::object({{"queue_s", since_arrival(p.admitted)},
                                      {"ttft_s", since_arrival(p.first_token)},
                                      {"latency_s", since_arrival({})}})},
             {"warnings", Json(p.warnings)}});
    }

    void whole_answer(Connection& c, Progress& p) const {
        Event e = next_event(p);
        while (e.kind != Event::Done) e = next_event(p);
        if (!success(e.reason)) throw error_for(e.reason);
        c.send(200, result(p, e.reason), {{"X-Request-Id", p.id}});
        p.log["status"] = 200;
    }
    /// Server-sent events: one per token, then one with the usage, then [DONE]. The status line is
    /// sent first and cannot be changed, so a later failure is reported as an event.
    void stream_answer(Connection& c, Progress& p) const {
        c.begin_events(p.id);
        p.log["status"] = 200;
        for (Event e = next_event(p);; e = next_event(p)) {
            if (e.kind == Event::Token) {
                const Json choice = Json::object({{"text", vocab_[e.token]}, {"index", 0}, {"finish_reason", nullptr}});
                c.event(Json::object({{"id", p.id}, {"choices", Json::array({choice})}}).dump());
            } else if (e.kind == Event::Done) {
                if (success(e.reason)) {  // the pieces may include the stop text; this one has it cut off
                    c.event(result(p, e.reason).dump());
                } else {
                    const ApiError error = error_for(e.reason);
                    p.log["status"] = error.status, p.log["error_type"] = error.type, p.log["error"] = error.what();
                    c.event(Json::object({{"error", Json::object({{"type", error.type}})}}).dump());
                }
                break;
            }
        }
        c.event("[DONE]");
        c.end_events();
    }

    /// Finish one request: metrics and one JSON log line.
    void record(Progress& p) {
        const int status = static_cast<int>(p.log["status"].integer());
        const bool ok = status == 200;
        const double latency = wall_clock() - p.arrival, n = static_cast<double>(p.out.size());
        metrics_.requests.inc(1, {{"status", std::to_string(status)}});
        if (!ok) metrics_.errors.inc(1, {{"type", p.log["error_type"].str()}});
        if (p.admitted) metrics_.prompt_tokens.inc(static_cast<double>(p.prompt_tokens)), metrics_.tokens.inc(n);
        if (p.first_token) metrics_.ttft.observe(*p.first_token - p.arrival);
        if (ok) metrics_.latency.observe(latency);

        const std::string output = vocab_.decode(p.out),
                          prompt = p.log["prompt"].is_string() ? p.log["prompt"].str() : "";
        const auto rounded = [](double x) { return Json(round_to(x, 6)); };
        p.log["output_tokens"] = p.out.size();
        if (p.admitted) p.log["queue_s"] = rounded(*p.admitted - p.arrival);
        if (p.first_token) p.log["ttft_s"] = rounded(*p.first_token - p.arrival);
        if (p.first_token && p.done && n > 1) p.log["tpot_s"] = rounded((*p.done - *p.first_token) / (n - 1));
        p.log["latency_s"] = rounded(latency);
        p.log["preemptions"] = p.preemptions;
        p.log["rep4"] = round_to(repetition_ratio(output), 4), p.log["loop_period"] = loop_period(output);
        p.log["prompt_sha"] = hex(sha256(prompt)).substr(0, 12);
        // The text itself makes failures debuggable and turns them into eval cases. It can also carry
        // personal data: with log_text = false only the hash stays.
        p.log["prompt"] = options_.log_text ? Json(utf8_prefix(prompt, 300)) : Json();
        p.log["output"] = options_.log_text ? Json(utf8_prefix(output, 300)) : Json();
        const std::string line = p.log.dump({-1, ", ", ": ", false, false}) + "\n";
        const std::lock_guard lock(log_mutex_);
        log_ << line << std::flush;
    }

    ServerOptions options_;
    Vocab vocab_;
    i64 context_;
    Listener listener_;
    Metrics metrics_;
    std::unique_ptr<Engine> stable_, canary_;
    std::atomic<double> canary_fraction_{0};
    std::atomic<bool> draining_{false}, closing_{false};
    double started_ = wall_clock();
    std::thread accepting_;
    std::ofstream log_;
    std::mutex log_mutex_;
};

/// The mini-GPT, optionally with int8 or int4 weights. With `with_canary` the 6 times smaller draft
/// model of speculative.hpp stands ready as a second version (it gets no traffic until set_canary).
inline std::unique_ptr<InferenceServer> build_server(const ServerOptions& o, bool with_canary) {
    Served<float> s = get_model<float>(!o.quiet);
    if (o.quantization == "int8") s.model = quantize_model(s.model, Scheme::Int8Channel);
    if (o.quantization == "int4") s.model = quantize_model(s.model, Scheme::Int4, 32);
    std::optional<Canary> canary;
    if (with_canary) {
        GPT<float> draft = get_draft(s.vocab, !o.quiet);
        const std::string version = model_version(draft);
        canary = Canary{std::move(draft), version};
    }
    return std::make_unique<InferenceServer>(std::move(s.model), std::move(s.vocab), s.version, o, std::move(canary));
}

}  // namespace serving
