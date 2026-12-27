#include "common/process.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "common/text.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace lab {
namespace {
double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
/// A new process inherits every open handle. If two threads start programs at the same time, one
/// program could inherit the writing end of the other one's pipe, and the reader would wait for
/// both. So only one thread at a time may be between creating a pipe and closing its writing end.
std::mutex starting;
}  // namespace

#if defined(_WIN32)

namespace {
std::string command_line(const std::vector<std::string>& c) {
    std::string s;
    for (const std::string& a : c) s += (s.empty() ? "\"" : " \"") + replace_all(a, "\"", "\\\"") + "\"";
    return s;
}
HANDLE launch(const std::vector<std::string>& c, const std::string& folder, const std::map<std::string, std::string>& env, HANDLE out) {
    std::vector<std::pair<std::string, std::string>> before;  // our own environment stays as it was
    for (const auto& [k, v] : env) {
        char old[32767];
        const DWORD n = GetEnvironmentVariableA(k.c_str(), old, sizeof old);
        before.push_back({k, std::string(old, n)});
        SetEnvironmentVariableA(k.c_str(), v.c_str());
    }
    STARTUPINFOA si{};
    si.cb = sizeof si;
    if (out) si.dwFlags = STARTF_USESTDHANDLES, si.hStdOutput = si.hStdError = out, si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    std::string line = command_line(c);
    const bool ok = CreateProcessA(nullptr, line.data(), nullptr, nullptr, TRUE, 0, nullptr, folder.empty() ? nullptr : folder.c_str(), &si, &pi) != 0;
    for (const auto& [k, v] : before) SetEnvironmentVariableA(k.c_str(), v.empty() ? nullptr : v.c_str());
    if (!ok) throw std::runtime_error("cannot start " + c[0]);
    CloseHandle(pi.hThread);
    return pi.hProcess;
}
}  // namespace

RunResult run_program(const std::vector<std::string>& command, const std::string& folder, double timeout, const std::map<std::string, std::string>& env) {
    const auto t0 = std::chrono::steady_clock::now();
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE r, w, p;
    {
        const std::lock_guard lock(starting);
        CreatePipe(&r, &w, &sa, 0);
        SetHandleInformation(r, HANDLE_FLAG_INHERIT, 0);
        p = launch(command, folder, env, w);
        CloseHandle(w);
    }
    RunResult res;
    std::thread reader([&] {
        char buf[4096];
        DWORD n;
        while (ReadFile(r, buf, sizeof buf, &n, nullptr) && n) res.output.append(buf, n);
    });
    if (WaitForSingleObject(p, static_cast<DWORD>(timeout * 1000)) != WAIT_OBJECT_0) TerminateProcess(p, 124);
    WaitForSingleObject(p, INFINITE);
    reader.join();
    DWORD code = 1;
    GetExitCodeProcess(p, &code);
    CloseHandle(p), CloseHandle(r);
    res.exit_code = static_cast<int>(code), res.seconds = seconds_since(t0);
    res.output = replace_all(res.output, "\r\n", "\n");
    return res;
}
Child::Child(const std::vector<std::string>& command, const std::map<std::string, std::string>& env, bool) {
    const std::lock_guard lock(starting);
    handle_ = reinterpret_cast<std::intptr_t>(launch(command, "", env, nullptr));
}
int Child::wait() {
    HANDLE p = reinterpret_cast<HANDLE>(handle_);
    WaitForSingleObject(p, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(p, &code);
    CloseHandle(p);
    handle_ = -1;
    return static_cast<int>(code);
}
void Child::kill() {
    if (handle_ != -1) TerminateProcess(reinterpret_cast<HANDLE>(handle_), 1), wait();
}
void Child::stop() { kill(); }
std::string self_path() {
    char buf[4096];
    GetModuleFileNameA(nullptr, buf, sizeof buf);
    return buf;
}

#else

}  // namespace lab
extern char** environ;
namespace lab {
namespace {
/// Start a program. Everything that needs memory is prepared before fork(): in a program with
/// several threads, the new process may only make a few simple system calls before exec.
pid_t launch(const std::vector<std::string>& c, const std::string& folder, const std::map<std::string, std::string>& env, int out, bool own_group) {
    std::vector<char*> argv;
    for (const std::string& a : c) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    std::vector<std::string> added;
    for (const auto& [k, v] : env) added.push_back(k + "=" + v);
    std::vector<char*> envp;
    for (char** e = environ; *e; ++e) {
        const std::string entry = *e;
        if (!env.contains(entry.substr(0, entry.find('=')))) envp.push_back(*e);
    }
    for (std::string& a : added) envp.push_back(a.data());
    envp.push_back(nullptr);
    const pid_t p = fork();
    if (p < 0) throw std::runtime_error("cannot start " + c[0]);
    if (p == 0) {
        if (own_group) setpgid(0, 0);
        if (out >= 0) dup2(out, 1), dup2(out, 2), ::close(out);
        if (!folder.empty() && chdir(folder.c_str()) != 0) _exit(127);
        environ = envp.data();
        execvp(argv[0], argv.data());
        _exit(127);
    }
    if (own_group) setpgid(p, p);
    return p;
}
int status_code(int st) { return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st); }
}  // namespace

RunResult run_program(const std::vector<std::string>& command, const std::string& folder, double timeout, const std::map<std::string, std::string>& env) {
    const auto t0 = std::chrono::steady_clock::now();
    int fd[2];
    pid_t p;
    std::fflush(stdout), std::fflush(stderr);  // or the new process would print our unwritten text again
    {
        const std::lock_guard lock(starting);
        if (pipe(fd) != 0) throw std::runtime_error("pipe failed");
        fcntl(fd[0], F_SETFD, FD_CLOEXEC);
        p = launch(command, folder, env, fd[1], true);
        ::close(fd[1]);
    }
    RunResult r;
    bool stopped = false;
    char buf[8192];
    for (;;) {
        const double left = timeout - seconds_since(t0);
        if (left <= 0 && !stopped) kill(-p, SIGKILL), stopped = true;  // the program and everything it started
        if (left <= -2) break;
        pollfd q{fd[0], POLLIN, 0};
        if (poll(&q, 1, stopped ? 200 : static_cast<int>(std::min(left, 1.0) * 1000) + 1) <= 0) continue;
        const ssize_t n = read(fd[0], buf, sizeof buf);
        if (n <= 0) break;
        r.output.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd[0]);
    int st = 0;
    waitpid(p, &st, 0);
    r.exit_code = stopped ? 124 : status_code(st), r.seconds = seconds_since(t0);
    return r;
}
Child::Child(const std::vector<std::string>& command, const std::map<std::string, std::string>& env, bool quiet) {
    std::fflush(stdout), std::fflush(stderr);  // or the new process would print our unwritten text again
    const std::lock_guard lock(starting);
    const int null = quiet ? open("/dev/null", O_WRONLY) : -1;
    handle_ = launch(command, "", env, null, false);
    if (null >= 0) ::close(null);
}
int Child::wait() {
    int st = 0;
    waitpid(static_cast<pid_t>(handle_), &st, 0);
    handle_ = -1;
    return status_code(st);
}
void Child::stop() {
    if (handle_ > 0) ::kill(static_cast<pid_t>(handle_), SIGTERM), wait();
}
void Child::kill() {
    if (handle_ > 0) ::kill(static_cast<pid_t>(handle_), SIGKILL), wait();
}
std::string self_path() {
#if defined(__APPLE__)
    char buf[4096];
    std::uint32_t n = sizeof buf;
    return _NSGetExecutablePath(buf, &n) == 0 ? buf : "";
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf);
    return n > 0 ? std::string(buf, static_cast<std::size_t>(n)) : "";
#endif
}

#endif

Child::~Child() { stop(); }

}  // namespace lab
