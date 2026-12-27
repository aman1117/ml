#include "common/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace lab {
namespace {

thread_local bool inside = false;

/// Tell the CPU that this is a waiting loop (saves power, frees shared resources).
inline void relax() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
    __asm__ volatile("isb");
#endif
}

/// Sleeping threads that help with one job at a time. The caller works too. A job asks for as many
/// helpers as it has pieces; helpers that have not started when the work is done are not waited for.
class Pool {
  public:
    explicit Pool(int workers) {
        for (int i = 0; i < workers; ++i) threads_.emplace_back([this] { loop(); });
    }
    ~Pool() {
        {
            const std::lock_guard lock(m_);
            stop_ = true;
            open_.store(1);
        }
        wake_.notify_all();
        for (std::thread& t : threads_) t.join();
    }

    void run(std::int64_t chunks, const std::function<void(std::int64_t)>& job) {
        const std::lock_guard one_at_a_time(submit_);
        const int helpers = static_cast<int>(std::min<std::int64_t>(chunks - 1, static_cast<std::int64_t>(threads_.size())));
        {
            const std::lock_guard lock(m_);
            job_ = &job, chunks_ = chunks, next_ = 0;
            running_ = 0;
            open_.store(helpers, std::memory_order_release);
        }
        for (int i = 0; i < helpers; ++i) wake_.notify_one();
        work(job, chunks);
        std::unique_lock lock(m_);
        open_.store(0);  // nobody else may join
        done_.wait(lock, [&] { return running_ == 0; });
        job_ = nullptr;
    }

  private:
    void work(const std::function<void(std::int64_t)>& job, std::int64_t chunks) {
        inside = true;
        for (std::int64_t c; (c = next_.fetch_add(1)) < chunks;) job(c);
        inside = false;
    }
    void loop() {
        for (;;) {
            // Jobs often follow each other closely: look out for a few microseconds before sleeping.
            for (int spin = 0; spin < 400 && open_.load(std::memory_order_acquire) <= 0; ++spin) relax();
            const std::function<void(std::int64_t)>* job;
            std::int64_t chunks;
            {
                std::unique_lock lock(m_);
                wake_.wait(lock, [&] { return stop_ || open_.load() > 0; });
                if (stop_) return;
                open_.fetch_sub(1);
                ++running_;
                job = job_, chunks = chunks_;
            }
            work(*job, chunks);
            {
                const std::lock_guard lock(m_);
                if (--running_ > 0) continue;
            }
            done_.notify_one();
        }
    }

    std::vector<std::thread> threads_;
    std::mutex m_, submit_;
    std::condition_variable wake_, done_;
    const std::function<void(std::int64_t)>* job_ = nullptr;
    std::int64_t chunks_ = 0;
    std::atomic<std::int64_t> next_{0};
    std::atomic<int> open_{0};  // helpers still wanted
    int running_ = 0;           // helpers at work
    bool stop_ = false;
};

int wanted = 0;  // 0 = not chosen yet

Pool& pool() {
    static Pool p(std::max(1, static_cast<int>(std::thread::hardware_concurrency())) - 1);
    return p;
}

}  // namespace

int num_threads() {
    if (wanted == 0) wanted = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    return wanted;
}
void set_num_threads(int n) { wanted = std::max(1, n); }

void parallel_for(std::int64_t n, std::int64_t grain, const std::function<void(std::int64_t, std::int64_t)>& body) {
    if (n <= 0) return;
    const std::int64_t pieces = std::min<std::int64_t>(num_threads(), (n + grain - 1) / std::max<std::int64_t>(1, grain));
    if (pieces <= 1 || inside) {
        body(0, n);
        return;
    }
    pool().run(pieces, [&](std::int64_t c) { body(n * c / pieces, n * (c + 1) / pieces); });
}

}  // namespace lab
