#pragma once
/// @file
/// TCP sockets and a small HTTP/1.1 server and client, enough to serve a model on localhost and to
/// connect the processes of a distributed training run. Blocking calls, one thread per connection.

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/fmt.hpp"

namespace lab {

/// One TCP connection. Closes itself.
class Socket {
  public:
    Socket() = default;
    explicit Socket(std::intptr_t fd) : fd_(fd) {}
    Socket(Socket&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }
    Socket& operator=(Socket&& o) noexcept;
    ~Socket() { close(); }

    /// Throws std::runtime_error if nobody answers. Retries until `timeout` seconds have passed.
    static Socket connect(const std::string& host, int port, double timeout = 5);
    bool ok() const { return fd_ >= 0; }
    /// Send everything; false if the peer is gone.
    bool send_all(std::string_view data);
    bool send_all(const void* data, std::size_t n) { return send_all({static_cast<const char*>(data), n}); }
    /// Up to n bytes; empty at end of stream or on error (see timed_out()).
    std::string receive(std::size_t n);
    /// Exactly n bytes; false if the stream ended first.
    bool receive_exact(void* out, std::size_t n);
    /// Give up reading after this many seconds (0 = wait for ever).
    void set_timeout(double seconds);
    bool timed_out() const { return timed_out_; }
    /// Send small messages at once instead of collecting them (Nagle's algorithm off).
    void no_delay();
    void shutdown_write();
    void close();
    std::intptr_t fd() const { return fd_; }

  private:
    std::intptr_t fd_ = -1;
    bool timed_out_ = false;
};

/// A listening socket on 127.0.0.1 (or all interfaces). Port 0 picks a free one.
class Listener {
  public:
    explicit Listener(int port = 0, const std::string& host = "127.0.0.1", int backlog = 128);
    ~Listener() { close(); }
    Listener(const Listener&) = delete;
    Listener& operator=(const Listener&) = delete;
    int port() const { return port_; }
    /// The next connection, or nothing if none arrived within `timeout` seconds.
    std::optional<Socket> accept(double timeout = -1);
    void close();

  private:
    std::intptr_t fd_ = -1;
    int port_ = 0;
};

struct HttpRequest {
    std::string method, target, version;
    std::map<std::string, std::string> headers;  ///< names in lower case
    std::string body;
    std::string path() const { return target.substr(0, target.find('?')); }
    std::map<std::string, std::string> query() const;
    std::string header(const std::string& name, const std::string& other = "") const;
};
struct HttpResponse {
    int status = 200;
    std::map<std::string, std::string> headers;
    std::string body;
};

/// Writes one response: either whole, or piece by piece (chunked) for token streaming.
class HttpWriter {
  public:
    explicit HttpWriter(Socket& s) : s_(s) {}
    bool send(const HttpResponse& r);
    bool send(int status, const std::string& body, const std::string& type = "application/json");
    bool begin_stream(int status, const std::string& type = "text/event-stream");
    bool write(std::string_view piece);
    bool end_stream();
    bool started() const { return started_; }
    bool keep_alive = true;

  private:
    Socket& s_;
    bool started_ = false;
};

struct HttpLimits {
    std::size_t max_header = 16 * 1024, max_body = 1 << 20;
    double read_timeout = 5;  ///< seconds; a client that is too slow gets a 408
};

/// Calls `handler` for every request, in a thread per connection.
class HttpServer {
  public:
    using Handler = std::function<void(const HttpRequest&, HttpWriter&)>;
    HttpServer(int port, Handler handler, HttpLimits limits = {}, const std::string& host = "127.0.0.1");
    ~HttpServer() { stop(); }
    int port() const { return listener_.port(); }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port()); }
    void start();
    /// Stop accepting, then wait for open connections to finish.
    void stop();

  private:
    struct Connection {
        std::thread thread;
        std::shared_ptr<std::atomic<bool>> done;
    };
    void accept_loop();
    void serve(Socket s);
    Listener listener_;
    Handler handler_;
    HttpLimits limits_;
    std::atomic<bool> stopping_{false};
    std::thread thread_;
    std::mutex m_;
    std::vector<Connection> open_;
};

struct Url {
    std::string host, path = "/";
    int port = 80;
    static Url parse(const std::string& url);
};
/// One request on a new connection. `on_piece` receives body data as it arrives (streaming).
/// Throws std::runtime_error when the connection or the response fails.
HttpResponse http_request(const std::string& method, const std::string& url, const std::string& body = "",
                          const std::map<std::string, std::string>& headers = {}, double timeout = 30,
                          const std::function<void(std::string_view)>& on_piece = nullptr);
std::string http_reason(int status);

}  // namespace lab
