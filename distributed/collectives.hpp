#pragma once
/// @file
/// Collectives between real processes, over TCP on this computer: what gloo or NCCL do for PyTorch.
///
/// W processes ("ranks") sit in a ring. Each one sends to rank r+1 and receives from rank r-1, and
/// never talks to anybody else. parallel_training.hpp simulates the same algorithms in one process.
///
///     ProcessGroup g(rank, world, port);   // every process: the same world and port, its own rank
///     g.broadcast(weights);                // everybody gets rank 0's numbers
///     g.all_reduce(gradient);              // everybody gets the sum over all ranks
///     g.barrier();                         // nobody continues before everybody is here
///
/// The one rule: all ranks call the same collectives, in the same order, with the same sizes. TCP
/// delivers bytes, not meanings: if one rank skips a call, its neighbour takes the bytes of the next
/// call for the missing ones. The numbers are garbage, and in the end somebody waits for bytes that
/// never come. `timeout` turns a silent wait into an error; `verify` finds the first call that does
/// not match.

#include <cstddef>
#include <cstring>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/check.hpp"
#include "common/nd.hpp"
#include "common/net.hpp"

namespace distributed {

using namespace lab;

/// A port that nobody uses now, below the range from which the system picks ports for clients.
inline int free_port() {
    std::random_device random;
    for (int tries = 0; tries < 100; ++tries) {
        const int port = 20000 + static_cast<int>(random() % 12000);
        try {
            return Listener(port).port();
        } catch (const std::runtime_error&) {  // taken: try another one
        }
    }
    throw std::runtime_error("no free port found");
}

class ProcessGroup {
  public:
    /// Meet the other ranks. Only rank 0's address (this computer, `port`) is known in advance, so
    /// everybody opens a door of their own at any free port and reports it to rank 0, which sends the
    /// complete list to all. Then each rank connects to its right neighbour.
    ProcessGroup(int rank, int world, int port, double timeout = 120, bool verify = false)
        : rank(rank), world(world), timeout_(timeout), verify_(verify) {
        if (world == 1) return;
        Listener door;
        std::vector<int> ports(static_cast<std::size_t>(world));
        const int hello[2] = {rank, door.port()};
        if (rank == 0) {
            ports[0] = door.port();
            Listener meeting_point(port);
            std::vector<Socket> guests(static_cast<std::size_t>(world));
            for (int arrived = 1; arrived < world; ++arrived) {
                std::optional<Socket> s = meeting_point.accept(timeout);
                if (!s) throw std::runtime_error(f("rank 0: only {} of {} ranks came within {:g} s", arrived, world, timeout));
                int guest[2] = {-1, 0};
                s->receive_exact(guest, sizeof guest);
                if (guest[0] < 1 || guest[0] >= world || guests[guest[0]].ok()) throw std::runtime_error(f("rank 0: rank {} is not expected (now)", guest[0]));
                ports[guest[0]] = guest[1];
                guests[guest[0]] = std::move(*s);
            }
            for (int r = 1; r < world; ++r) guests[r].send_all(ports.data(), ports.size() * sizeof(int));
        } else {
            Socket s = Socket::connect("127.0.0.1", port, timeout);
            s.set_timeout(timeout);
            s.send_all(hello, sizeof hello);
            if (!s.receive_exact(ports.data(), ports.size() * sizeof(int))) throw std::runtime_error(f("rank {}: no answer from rank 0", rank));
        }
        right_ = Socket::connect("127.0.0.1", ports[(rank + 1) % world], timeout);
        std::optional<Socket> s = door.accept(timeout);
        if (!s) throw std::runtime_error(f("rank {}: the left neighbour did not connect", rank));
        left_ = std::move(*s);
        left_.set_timeout(timeout);
        right_.no_delay(), left_.no_delay();
    }

    const int rank, world;
    i64 bytes_sent = 0;  ///< by this rank, so far

    /// Everybody gets root's numbers. They travel once around the ring in small pieces: a rank passes
    /// a piece on before the next one arrives, so W ranks take hardly longer than 2.
    template <class R> void broadcast(Array<R>& x, int root = 0) {
        expect("broadcast", x.size());
        std::span<std::byte> rest = std::as_writable_bytes(std::span(x.vec()));
        while (world > 1 && !rest.empty()) {
            const auto piece = rest.first(std::min(rest.size(), PIECE));
            if (rank != root) receive(piece);
            if ((rank + 1) % world != root) send(piece);
            rest = rest.subspan(piece.size());
        }
    }

    /// The sum over all ranks, in place. A ring: reduce-scatter, then all-gather. Each rank sends
    /// 2(W-1)/W·n numbers, whatever W is.
    template <class R> void all_reduce(Array<R>& x) {
        expect("all_reduce", x.size());
        ring_reduce(x);
        ring_gather(x);
    }

    /// Everybody gives an array of W·n numbers; rank r gets the sum of everybody's part r (n numbers).
    template <class R> Array<R> reduce_scatter(Array<R> x) {
        expect("reduce_scatter", x.size());
        ring_reduce(x);
        return Array<R>::from(std::vector<R>(chunk(x, rank).begin(), chunk(x, rank).end()));
    }

    /// Everybody gives n numbers and gets those of all ranks, in the order of the ranks: W·n numbers.
    template <class R> Array<R> all_gather(const Array<R>& mine) {
        expect("all_gather", mine.size());
        Array<R> all({mine.size() * world});
        std::copy(mine.begin(), mine.end(), chunk(all, rank).begin());
        ring_gather(all);
        return all;
    }

    /// Return when every rank has called barrier(). The sum of one number from everybody cannot be
    /// complete before everybody has sent theirs.
    void barrier() {
        ArrF one({1}, 1.0f);
        all_reduce(one);
    }

  private:
    /// Chunk c (mod W) of an array that is cut into W parts.
    template <class R> std::span<R> chunk(Array<R>& x, i64 c) const {
        c = floormod(c, static_cast<i64>(world));
        const i64 lo = x.size() * c / world, hi = x.size() * (c + 1) / world;
        return std::span<R>(x.vec()).subspan(static_cast<std::size_t>(lo), static_cast<std::size_t>(hi - lo));
    }
    /// Step s: send the partial sum of chunk rank-s-1, add what arrives to our copy of chunk rank-s-2.
    /// At the end this rank has the whole sum of chunk `rank`.
    template <class R> void ring_reduce(Array<R>& x) {
        std::vector<R> got;
        for (i64 s = 0; s < world - 1; ++s) {
            const std::span<R> mine = chunk(x, rank - s - 2);
            got.resize(mine.size());
            exchange(std::as_bytes(chunk(x, rank - s - 1)), std::as_writable_bytes(std::span(got)));
            for (std::size_t i = 0; i < mine.size(); ++i) mine[i] += got[i];
        }
    }
    /// Step s: pass on the finished chunk rank-s, overwrite chunk rank-s-1 with what arrives.
    template <class R> void ring_gather(Array<R>& x) {
        for (i64 s = 0; s < world - 1; ++s) exchange(std::as_bytes(chunk(x, rank - s)), std::as_writable_bytes(chunk(x, rank - s - 1)));
    }

    /// Send to the right and receive from the left at the same time, one small piece each in turn. If
    /// every rank first sent its whole chunk, nobody would be reading: the buffers of the connections
    /// would fill up, and everybody would wait for everybody. One piece always fits into a buffer.
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) {
        while (!out.empty() || !in.empty()) {
            const auto a = out.first(std::min(out.size(), PIECE));
            const auto b = in.first(std::min(in.size(), PIECE));
            send(a), receive(b);
            out = out.subspan(a.size()), in = in.subspan(b.size());
        }
    }
    void send(std::span<const std::byte> b) {
        bytes_sent += std::ssize(b);
        if (!b.empty() && !right_.send_all(b.data(), b.size())) throw std::runtime_error(f("rank {}: rank {} is gone", rank, (rank + 1) % world));
    }
    void receive(std::span<std::byte> b) {
        const double start = now();
        if (b.empty() || left_.receive_exact(b.data(), b.size())) return;
        const int left = (rank + world - 1) % world;
        if (now() - start < timeout_) throw std::runtime_error(f("rank {}: rank {} is gone", rank, left));
        throw std::runtime_error(f("rank {}: waited {:g} s for rank {}: does it call the same collectives?", rank, timeout_, left));
    }

    /// With `verify`: before every collective, compare notes with the left neighbour.
    void expect(const char* name, i64 size) {
        ++calls_;
        if (!verify_ || world == 1) return;
        struct Call {
            char name[24] = {};
            i64 number = 0, size = 0;
        };
        Call mine, theirs;
        std::strncpy(mine.name, name, sizeof mine.name - 1);
        mine.number = calls_, mine.size = size;
        exchange(std::as_bytes(std::span(&mine, 1)), std::as_writable_bytes(std::span(&theirs, 1)));
        const auto text = [](const Call& c) { return f("no. {} is {} of {:,} numbers", c.number, c.name, c.size); };
        const std::string here = text(mine), there = text(theirs);
        if (here == there) return;
        throw std::runtime_error(f("the ranks do not agree: collective {} on rank {}, but {} on rank {}", here, rank, there, (rank + world - 1) % world));
    }

    static constexpr std::size_t PIECE = 1 << 15;  // 32 kB
    Socket left_, right_;
    double timeout_;
    bool verify_;
    i64 calls_ = 0;
};

}  // namespace distributed
