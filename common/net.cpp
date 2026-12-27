#include "common/net.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "common/text.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using socklen = int;
#define LAB_CLOSE closesocket
#else
#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
using socklen = socklen_t;
#define LAB_CLOSE ::close
#endif

namespace lab {
namespace {

void start_network() {
    static const bool ready = [] {
#if defined(_WIN32)
        WSADATA d;
        return WSAStartup(MAKEWORD(2, 2), &d) == 0;
#else
        std::signal(SIGPIPE, SIG_IGN);  // writing to a closed connection is an error code, not a crash
        return true;
#endif
    }();
    (void)ready;
}

sockaddr_in address(const std::string& host, int port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<std::uint16_t>(port));
    const std::string h = host == "localhost" ? "127.0.0.1" : host;
    if (inet_pton(AF_INET, h.c_str(), &a.sin_addr) == 1) return a;
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET, hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(h.c_str(), nullptr, &hints, &res) != 0 || !res) throw std::runtime_error("cannot resolve " + host);
    a.sin_addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
    freeaddrinfo(res);
    return a;
}

#if defined(_WIN32)
SOCKET raw(std::intptr_t fd) { return static_cast<SOCKET>(fd); }
bool would_block() { const int e = WSAGetLastError(); return e == WSAETIMEDOUT || e == WSAEWOULDBLOCK; }
#else
int raw(std::intptr_t fd) { return static_cast<int>(fd); }
bool would_block() { return errno == EAGAIN || errno == EWOULDBLOCK; }
#endif

}  // namespace

Socket& Socket::operator=(Socket&& o) noexcept {
    if (this != &o) close(), fd_ = o.fd_, o.fd_ = -1, timed_out_ = o.timed_out_;
    return *this;
}

Socket Socket::connect(const std::string& host, int port, double timeout) {
    start_network();
    const sockaddr_in a = address(host, port);
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const auto fd = static_cast<std::intptr_t>(::socket(AF_INET, SOCK_STREAM, 0));
        if (::connect(raw(fd), reinterpret_cast<const sockaddr*>(&a), sizeof a) == 0) return Socket(fd);
        LAB_CLOSE(raw(fd));
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout)
            throw std::runtime_error("cannot connect to " + host + ":" + std::to_string(port));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

bool Socket::send_all(std::string_view d) {
    while (!d.empty()) {
        const auto n = ::send(raw(fd_), d.data(), static_cast<int>(std::min<std::size_t>(d.size(), 1 << 20)), 0);
        if (n <= 0) return false;
        d.remove_prefix(static_cast<std::size_t>(n));
    }
    return true;
}
std::string Socket::receive(std::size_t n) {
    std::string buf(n, '\0');
    const auto got = ::recv(raw(fd_), buf.data(), static_cast<int>(n), 0);
    timed_out_ = got < 0 && would_block();
    buf.resize(got > 0 ? static_cast<std::size_t>(got) : 0);
    return buf;
}
bool Socket::receive_exact(void* out, std::size_t n) {
    char* p = static_cast<char*>(out);
    while (n > 0) {
        const auto got = ::recv(raw(fd_), p, static_cast<int>(std::min<std::size_t>(n, 1 << 20)), 0);
        if (got <= 0) return false;
        p += got, n -= static_cast<std::size_t>(got);
    }
    return true;
}
void Socket::set_timeout(double seconds) {
#if defined(_WIN32)
    const DWORD ms = static_cast<DWORD>(seconds * 1000);
    setsockopt(raw(fd_), SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms);
#else
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(seconds);
    tv.tv_usec = static_cast<suseconds_t>((seconds - static_cast<double>(tv.tv_sec)) * 1e6);
    setsockopt(raw(fd_), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
}
void Socket::no_delay() {
    const int on = 1;
    setsockopt(raw(fd_), IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on), sizeof on);
}
void Socket::shutdown_write() { ::shutdown(raw(fd_), 1); }
void Socket::close() {
    if (fd_ >= 0) LAB_CLOSE(raw(fd_));
    fd_ = -1;
}

Listener::Listener(int port, const std::string& host, int backlog) {
    start_network();
    fd_ = static_cast<std::intptr_t>(::socket(AF_INET, SOCK_STREAM, 0));
    const int on = 1;
#if !defined(_WIN32)
    setsockopt(raw(fd_), SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
#else
    (void)on;
#endif
    sockaddr_in a = address(host, port);
    if (::bind(raw(fd_), reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0 || ::listen(raw(fd_), backlog) != 0) {
        close();
        throw std::runtime_error("cannot listen on port " + std::to_string(port));
    }
    socklen n = sizeof a;
    getsockname(raw(fd_), reinterpret_cast<sockaddr*>(&a), &n);
    port_ = ntohs(a.sin_port);
}
std::optional<Socket> Listener::accept(double timeout) {
    if (fd_ < 0) return std::nullopt;
#if defined(_WIN32)
    WSAPOLLFD p{raw(fd_), POLLIN, 0};
    if (WSAPoll(&p, 1, timeout < 0 ? -1 : static_cast<int>(timeout * 1000)) <= 0) return std::nullopt;
#else
    pollfd p{raw(fd_), POLLIN, 0};
    if (::poll(&p, 1, timeout < 0 ? -1 : static_cast<int>(timeout * 1000)) <= 0) return std::nullopt;
#endif
    const auto fd = static_cast<std::intptr_t>(::accept(raw(fd_), nullptr, nullptr));
    if (fd < 0) return std::nullopt;
    return Socket(fd);
}
void Listener::close() {
    if (fd_ >= 0) LAB_CLOSE(raw(fd_));
    fd_ = -1;
}

// ---------------------------------------------------------------- HTTP

std::string http_reason(int s) {
    static const std::map<int, std::string> r = {
        {200, "OK"}, {201, "Created"}, {202, "Accepted"}, {204, "No Content"}, {400, "Bad Request"}, {401, "Unauthorized"},
        {403, "Forbidden"}, {404, "Not Found"}, {405, "Method Not Allowed"}, {408, "Request Timeout"}, {411, "Length Required"},
        {413, "Content Too Large"}, {422, "Unprocessable Content"}, {429, "Too Many Requests"}, {431, "Request Header Fields Too Large"},
        {500, "Internal Server Error"}, {502, "Bad Gateway"}, {503, "Service Unavailable"}, {504, "Gateway Timeout"}};
    const auto it = r.find(s);
    return it == r.end() ? "Status" : it->second;
}

std::string HttpRequest::header(const std::string& name, const std::string& other) const {
    const auto it = headers.find(lower(name));
    return it == headers.end() ? other : it->second;
}
std::map<std::string, std::string> HttpRequest::query() const {
    std::map<std::string, std::string> q;
    const auto i = target.find('?');
    if (i == std::string::npos) return q;
    for (const std::string& kv : split(target.substr(i + 1), "&")) {
        const auto e = kv.find('=');
        q[kv.substr(0, e)] = e == std::string::npos ? "" : kv.substr(e + 1);
    }
    return q;
}

bool HttpWriter::send(const HttpResponse& r) {
    started_ = true;
    std::string h = f("HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: {}\r\n", r.status, http_reason(r.status), r.body.size(), keep_alive ? "keep-alive" : "close");
    for (const auto& [k, v] : r.headers) h += k + ": " + v + "\r\n";
    return s_.send_all(h + "\r\n" + r.body);
}
bool HttpWriter::send(int status, const std::string& body, const std::string& type) { return send({status, {{"Content-Type", type}}, body}); }
bool HttpWriter::begin_stream(int status, const std::string& type) {
    started_ = true;
    s_.no_delay();
    return s_.send_all(f("HTTP/1.1 {} {}\r\nContent-Type: {}\r\nTransfer-Encoding: chunked\r\nConnection: {}\r\n\r\n", status, http_reason(status), type, keep_alive ? "keep-alive" : "close"));
}
bool HttpWriter::write(std::string_view piece) {
    if (piece.empty()) return true;
    return s_.send_all(f("{:x}\r\n", piece.size()) + std::string(piece) + "\r\n");
}
bool HttpWriter::end_stream() { return s_.send_all("0\r\n\r\n"); }

HttpServer::HttpServer(int port, Handler handler, HttpLimits limits, const std::string& host)
    : listener_(port, host), handler_(std::move(handler)), limits_(limits) {}

void HttpServer::start() { thread_ = std::thread([this] { accept_loop(); }); }

void HttpServer::stop() {
    if (stopping_.exchange(true)) return;
    if (thread_.joinable()) thread_.join();
    listener_.close();
    std::vector<Connection> rest;
    {
        const std::lock_guard lock(m_);
        rest.swap(open_);
    }
    for (Connection& c : rest) c.thread.join();
}

void HttpServer::accept_loop() {
    while (!stopping_) {
        auto s = listener_.accept(0.05);
        const std::lock_guard lock(m_);
        std::erase_if(open_, [](Connection& c) {  // collect threads that have finished
            if (!*c.done) return false;
            c.thread.join();
            return true;
        });
        if (!s) continue;
        auto done = std::make_shared<std::atomic<bool>>(false);
        open_.push_back({std::thread([this, done, sock = std::make_shared<Socket>(std::move(*s))] {
                             serve(std::move(*sock));
                             *done = true;
                         }),
                         done});
    }
}

void HttpServer::serve(Socket s) {
    s.set_timeout(limits_.read_timeout);
    std::string buf;
    while (!stopping_) {
        HttpWriter w(s);
        w.keep_alive = false;
        // Header block: everything up to the first empty line.
        std::size_t end;
        while ((end = buf.find("\r\n\r\n")) == std::string::npos) {
            if (buf.size() > limits_.max_header) return void(w.send(431, "{\"error\": \"headers too large\"}"));
            const std::string more = s.receive(16384);
            if (more.empty()) {
                if (s.timed_out() && !buf.empty()) w.send(408, "{\"error\": \"request timed out\"}");
                return;
            }
            buf += more;
        }
        HttpRequest q;
        const auto lines = split(std::string_view(buf).substr(0, end), "\r\n");
        const auto first = split(lines[0]);
        if (first.size() != 3 || !first[2].starts_with("HTTP/")) return void(w.send(400, "{\"error\": \"malformed request line\"}"));
        q.method = first[0], q.target = first[1], q.version = first[2];
        for (std::size_t i = 1; i < lines.size(); ++i) {
            const auto c = lines[i].find(':');
            if (c == std::string::npos) return void(w.send(400, "{\"error\": \"malformed header\"}"));
            q.headers[lower(lines[i].substr(0, c))] = strip(lines[i].substr(c + 1));
        }
        buf.erase(0, end + 4);
        const std::string len = q.header("content-length");
        if (!len.empty()) {
            if (len.find_first_not_of("0123456789") != std::string::npos || len.size() > 12) return void(w.send(400, "{\"error\": \"bad Content-Length\"}"));
            const std::size_t n = std::stoull(len);
            if (n > limits_.max_body) return void(w.send(413, "{\"error\": \"body too large\"}"));
            while (buf.size() < n) {
                const std::string more = s.receive(std::min<std::size_t>(65536, n - buf.size()));
                if (more.empty()) {
                    if (s.timed_out()) w.send(408, "{\"error\": \"request body timed out\"}");
                    return;
                }
                buf += more;
            }
            q.body = buf.substr(0, n);
            buf.erase(0, n);
        } else if (q.method == "POST" || q.method == "PUT") {
            return void(w.send(411, "{\"error\": \"Content-Length required\"}"));
        }
        w.keep_alive = lower(q.header("connection", q.version == "HTTP/1.1" ? "keep-alive" : "close")) != "close";
        try {
            handler_(q, w);
            if (!w.started()) w.send(404, "{\"error\": \"not found\"}");
        } catch (const std::exception& e) {
            if (!w.started()) w.send(500, "{\"error\": \"internal error\"}");
            eprint("handler failed: {}", e.what());
            return;
        }
        if (!w.keep_alive) return;
    }
}

Url Url::parse(const std::string& url) {
    Url u;
    std::string s = url;
    if (s.starts_with("http://")) s.erase(0, 7);
    else if (s.find("://") != std::string::npos) throw std::runtime_error("only http:// is supported: " + url);
    if (const auto p = s.find('/'); p != std::string::npos) u.path = s.substr(p), s.resize(p);
    if (const auto c = s.find(':'); c != std::string::npos) u.port = std::stoi(s.substr(c + 1)), s.resize(c);
    u.host = s;
    return u;
}

HttpResponse http_request(const std::string& method, const std::string& url, const std::string& body,
                          const std::map<std::string, std::string>& headers, double timeout,
                          const std::function<void(std::string_view)>& on_piece) {
    const Url u = Url::parse(url);
    Socket s = Socket::connect(u.host, u.port, std::min(timeout, 5.0));
    s.set_timeout(timeout);
    std::string h = f("{} {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n", method, u.path, u.host, u.port);
    if (!body.empty() || method == "POST") h += f("Content-Length: {}\r\n", body.size());
    for (const auto& [k, v] : headers) h += k + ": " + v + "\r\n";
    if (!s.send_all(h + "\r\n" + body)) throw std::runtime_error("connection closed while sending");
    std::string buf;
    const auto fill = [&] {
        const std::string more = s.receive(65536);
        if (more.empty() && s.timed_out()) throw std::runtime_error("timed out waiting for a response");
        buf += more;
        return !more.empty();
    };
    std::size_t end;
    while ((end = buf.find("\r\n\r\n")) == std::string::npos)
        if (!fill()) throw std::runtime_error("connection closed before a response arrived");
    HttpResponse r;
    const auto lines = split(std::string_view(buf).substr(0, end), "\r\n");
    r.status = std::stoi(split(lines[0]).at(1));
    for (std::size_t i = 1; i < lines.size(); ++i)
        if (const auto c = lines[i].find(':'); c != std::string::npos) r.headers[lower(lines[i].substr(0, c))] = strip(lines[i].substr(c + 1));
    buf.erase(0, end + 4);
    const auto deliver = [&](std::string_view p) {
        r.body += p;
        if (on_piece) on_piece(p);
    };
    if (lower(r.headers["transfer-encoding"]) == "chunked") {
        for (;;) {
            std::size_t e;
            while ((e = buf.find("\r\n")) == std::string::npos) if (!fill()) throw std::runtime_error("stream ended early");
            const std::size_t n = std::stoull(buf.substr(0, e), nullptr, 16);
            while (buf.size() < e + 2 + n + 2) if (!fill()) throw std::runtime_error("stream ended early");
            if (n == 0) break;
            deliver(std::string_view(buf).substr(e + 2, n));
            buf.erase(0, e + 2 + n + 2);
        }
    } else if (r.headers.count("content-length")) {
        const std::size_t n = std::stoull(r.headers["content-length"]);
        while (buf.size() < n) if (!fill()) throw std::runtime_error("response body was cut short");
        deliver(std::string_view(buf).substr(0, n));
    } else {
        while (fill()) {}
        deliver(buf);
    }
    return r;
}

}  // namespace lab
