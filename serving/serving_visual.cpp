/// Watch the inference server work, step by step, in your terminal.
///
/// Part 1, the life of ONE request, with the real mini-GPT:
///   raw HTTP bytes -> parse -> validate -> tokenize -> bounded queue -> admission (KV blocks from the
///   free list) -> PREFILL (the prompt's K, V written into paged blocks) -> DECODE steps (one token
///   each; a new block when one fills up) -> server-sent events on the wire -> the JSON log line.
///
/// Part 2, CONTINUOUS BATCHING: six requests arrive at different times; the scheduler admits them as
/// slots and KV blocks free up. You see each request's state per engine step, and which request owns
/// each KV block, side by side with static batching of the same requests.
///
///     ./run serving/serving_visual               (press Enter for the next step)
///     ./run serving/serving_visual --no-pause
///     ./run serving/serving_visual --prompt "She climbed" --tokens 12
#include "common/args.hpp"
#include "common/term.hpp"
#include "serving/server.hpp"

using namespace serving;

namespace {

void next_step() {
    pause(dim("\n  [Enter] next step "));
    print("\n{}\n", repeat("=", 78));
}
/// A visible stand-in for spaces and line breaks.
std::string visible(const std::string& c) { return c == " " ? "␣" : c == "\n" ? "↵" : c; }

/// Each block as [c c c c]: the characters whose K, V sit in its slots.
void show_blocks(const PagedKVCache<float>::Sequence& q, i64 block_size, const std::vector<i64>& ids,
                 const Vocab& vocab) {
    std::vector<std::string> cells;
    for (i64 b = 0; b < std::ssize(q.table); ++b) {
        std::vector<std::string> slots;
        for (i64 p = b * block_size; p < (b + 1) * block_size; ++p)
            slots.push_back(p < q.length ? visible(vocab[ids[p]]) : "·");
        cells.push_back(f("#{:<2d}[{}]", q.table[b], join(slots, " ")));
    }
    print("    req: block table {}   {}", q.table, join(cells, "  "));
}

// ---------------------------------------------------------------- part 1

void arrive(const std::string& raw) {
    print(cyan("Step 1. The bytes that arrive on the socket"));
    print(
        "    POST /v1/completions HTTP/1.1\n    Host: 127.0.0.1:8000\n    Content-Type: application/json\n    "
        "Content-Length: {}",
        raw.size());
    print("    {}\n    {}", dim("(empty line: end of headers)"), raw);
    print(
        dim("\n  A handler thread (one per connection) reads the request line and headers, then\n  exactly "
            "Content-Length bytes of body."));
    next_step();
}

CompletionParams validate(const std::string& raw, const std::string& prompt, const Vocab& vocab) {
    print(cyan("Step 2. Parse + validate (strict schema; 400 with an error type if wrong)"));
    const CompletionParams p = validate_completion(Json::parse(raw), vocab.size());
    const auto or_null = [](const std::optional<i64>& x) { return x ? Json(*x) : Json(); };
    for (const auto& [name, value] : std::vector<Json::Member>{{"prompt", p.prompt},
                                                               {"max_tokens", p.max_tokens},
                                                               {"temperature", p.temperature},
                                                               {"top_k", or_null(p.top_k)},
                                                               {"seed", or_null(p.seed)},
                                                               {"stop", Json(p.stop)},
                                                               {"stream", p.stream},
                                                               {"timeout_s", p.timeout_s}})
        print("    {:12s} = {:28s} {}", name, value.dump(), green("✓"));
    const std::vector<Json> bad = {Json::object({{"prompt", prompt}, {"temperature", -1}}),
                                   Json::object({{"prompt", prompt}, {"max_token", 5}}),
                                   Json::object({{"prompt", repeat("x", 600)}})};
    for (const Json& body : bad) {
        try {
            validate_completion(body, vocab.size());
        } catch (const ApiError& e) {
            Json shown = body;
            if (const std::string text = body["prompt"].str(); text.size() >= 20)
                shown["prompt"] = text.substr(0, 12) + "...";
            print("    {} {} -> {} {}", red("rejected"), shown.dump(), e.status, e.type);
        }
    }
    next_step();
    return p;
}

Tokens tokenize(const std::string& prompt, const Vocab& vocab) {
    print(cyan("Step 3. Tokenize: characters -> ids (unknown characters are dropped + logged)"));
    const Tokens t = encode(vocab, prompt);
    std::vector<std::string> pairs;
    for (const std::string& c : utf8_chars(prompt))
        if (vocab.contains(c)) pairs.push_back(f("{}={}", visible(c), vocab.id(c)));
    print("    {}", join(pairs, "  "));
    print(
        "    (if the client had sent {}: {} is not in the {}-char vocabulary -> dropped, a warning in the response, "
        "unknown_chars=1 in the log)",
        repr(prompt + "!"), encode(vocab, "!").unknown, vocab.size());
    next_step();
    return t;
}

void stream_and_log(const Request& r, const Tokens& tokens, const std::string& prompt, const Vocab& vocab,
                    const std::string& version) {
    print(cyan("Step 7. Streaming: server-sent events in HTTP chunks"));
    print("    HTTP/1.1 200 OK\n    Content-Type: text/event-stream\n    Transfer-Encoding: chunked\n");
    for (std::size_t i = 0; i < std::min<std::size_t>(4, r.out.size()); ++i) {
        const std::string data =
            f("data: {{\"choices\": [{{\"text\": {}, \"index\": 0}}]}}", json_quote(vocab[r.out[i]]));
        print("    {:x}\\r\\n{}\\n\\n\\r\\n", data.size() + 2, data);  // the length counts the two line breaks
    }
    print("    ...\n    e\\r\\ndata: [DONE]\\n\\n\\r\\n\n    0\\r\\n\\r\\n   <- zero-length chunk ends the body");
    next_step();

    print(cyan("Step 8. One structured log line (what monitor.cpp reads later)"));
    const std::string text = vocab.decode(r.out);
    const Json line = Json::object({{"ts", "2026-11-04T10:00:00.000+00:00"},
                                    {"request_id", "cmpl-3f9a1c2b7d10"},
                                    {"model_version", version},
                                    {"status", 200},
                                    {"error_type", nullptr},
                                    {"prompt_chars", utf8_len(prompt)},
                                    {"prompt_tokens", tokens.ids.size()},
                                    {"unknown_chars", tokens.n_unknown},
                                    {"max_tokens", r.max_tokens},
                                    {"temperature", r.temperature},
                                    {"seed", 7},
                                    {"stream", true},
                                    {"output_tokens", r.out.size()},
                                    {"finish_reason", r.finish_reason},
                                    {"queue_s", 0.0001},
                                    {"ttft_s", 0.0003},
                                    {"latency_s", 0.0009},
                                    {"rep4", round_to(repetition_ratio(text), 4)},
                                    {"prompt", prompt},
                                    {"output", text}});
    print("    {}", line.dump());
    print("{}", green("\n    " + prompt + text));
    next_step();
}

void part1(GPT<float>& model, const Vocab& vocab, const std::string& version, const std::string& prompt, i64 n_tokens) {
    const std::string raw =
        Json::object(
            {{"prompt", prompt}, {"max_tokens", n_tokens}, {"temperature", 0.8}, {"seed", 7}, {"stream", true}})
            .dump();
    arrive(raw);
    const CompletionParams p = validate(raw, prompt, vocab);
    const Tokens tokens = tokenize(prompt, vocab);

    print(cyan("Step 4. The bounded queue and admission"));
    print("    queue: {}  2 waiting of 8 allowed; ours is #3", yellow("[■ ■ □ □ □ □ □ □]"));
    print(
        "    (if it were full: 429 Too Many Requests + Retry-After: backpressure, not an\n     ever-growing queue "
        "whose requests would all time out anyway)");
    auto kv = PagedKVCache<float>::for_model(model, 12, 4);
    std::rotate(kv.free.begin(), kv.free.end() - 5, kv.free.end());  // as if other requests had used blocks before
    ContinuousBatcher<float> engine(model, kv, 4);
    Request r{.prompt = tokens.ids, .max_tokens = p.max_tokens, .temperature = p.temperature, .seed = 7};
    print("    free list: {}", kv.free);
    engine.add(r);
    engine.step();  // admission + prefill + first token
    if (r.done()) return print("    (the first token already ended this request: ask for more tokens)");
    print("    admitted: needs ceil({} / {}) = {} blocks -> block table {}; free list now {}", r.cached, kv.block_size,
          kv.sequences.at(r.rid).table.size(), kv.sequences.at(r.rid).table, kv.free);
    next_step();

    print(cyan(f("Step 5. PREFILL: all {} prompt tokens in ONE forward pass", r.cached)));
    print(
        "    Every layer's keys and values for every prompt token go into the request's\n    blocks (2 layers x 4 "
        "heads x 16 dims each, for K and for V):");
    const auto window = [&] { return std::vector<i64>(r.ids.begin() + r.window_start, r.ids.end()); };
    show_blocks(kv.sequences.at(r.rid), kv.block_size, window(), vocab);
    print("    The last position's logits give the first token: {}   (TTFT = queue wait + this one pass)",
          green(repr(vocab[r.out[0]])));
    print(dim("    Prefill is compute-bound: many tokens share each weight read (batching.cpp)."));
    next_step();

    print(cyan("Step 6. DECODE: one token per engine step, reading the whole cache"));
    PagedKVCache<float>::Sequence before;
    for (i64 step = 1; !r.done(); ++step) {
        before = kv.sequences.at(r.rid);
        const bool full = r.cached == model.config.block_size;
        const std::string fed = visible(vocab[r.ids.back()]);
        engine.step();
        const i64 position = r.cached - 1;
        std::string note;
        if (full) note = yellow(f("  window full: its last {} tokens were prefilled again first", position));
        else if (const auto now = kv.sequences.find(r.rid);
                 now != kv.sequences.end() && now->second.table.size() > before.table.size())
            note = yellow(f("  block {} allocated (slot {} starts a new block)", now->second.table.back(), position));
        print("    step {:2d}: feed {:2s} at position {:2d}, attend over {:2d} cached tokens -> {}{}", step, fed,
              position, position + 1, green(repr(vocab[r.out.back()])), note);
    }
    print("    the cache before the last step:");
    show_blocks(before, kv.block_size, window(), vocab);
    print(
        dim(f("    Each decode step reads ALL weights for ONE token: memory-bound. That is why\n    the server batches "
              "many requests into each step (part 2). Window: {}.",
              model.config.block_size)));
    print("    finished ({}): blocks returned to the free list -> {} free", r.finish_reason, kv.free.size());
    next_step();
    stream_and_log(r, tokens, prompt, vocab, version);
}

// ---------------------------------------------------------------- part 2

struct Spec {
    std::string text;
    i64 max_tokens, arrives_at;
};
/// One line per request, one character per engine step; for the paged cache also the owner of every
/// block after each step.
struct Timeline {
    std::vector<std::string> rows, blocks;
};
char letter(i64 rid) { return static_cast<char>('A' + rid); }

std::vector<Request> make_requests(const std::vector<Spec>& specs, const Vocab& vocab) {
    std::vector<Request> out;
    for (i64 i = 0; i < std::ssize(specs); ++i)
        out.push_back(
            {.prompt = vocab.encode(specs[i].text), .max_tokens = specs[i].max_tokens, .temperature = 0, .rid = i});
    return out;
}

Timeline run_continuous(GPT<float>& model, const std::vector<Spec>& specs, const Vocab& vocab, i64 max_batch,
                        i64 num_blocks, i64 block_size) {
    std::vector<Request> requests = make_requests(specs, vocab);
    auto kv = PagedKVCache<float>::for_model(model, num_blocks, block_size);
    ContinuousBatcher<float> engine(model, kv, max_batch);
    Timeline out{std::vector<std::string>(specs.size()), {}};
    const auto in = [](const auto& list, const Request& r) {
        return std::find(list.begin(), list.end(), &r) != list.end();
    };
    i64 last_arrival = 0;
    for (const Spec& s : specs) last_arrival = std::max(last_arrival, s.arrives_at);
    for (i64 step = 0; step <= last_arrival || engine.has_work(); ++step) {
        for (Request& r : requests)
            if (specs[r.rid].arrives_at == step) engine.add(r);
        const StepResult res = engine.step();
        std::vector<std::string> owner(static_cast<std::size_t>(num_blocks), "·");
        for (const auto& [rid, q] : kv.sequences)
            for (const i64 b : q.table) owner[b] = letter(rid);
        out.blocks.push_back(join(owner, " "));
        for (const Request& r : requests) {
            const bool prefilled =
                std::any_of(res.prefills.begin(), res.prefills.end(), [&](const auto& p) { return p.first == &r; });
            out.rows[r.rid] += in(res.preempted, r)    ? "x"
                               : prefilled             ? "P"
                               : in(res.decoded, r)    ? "█"
                               : in(engine.waiting, r) ? "."
                                                       : " ";
        }
    }
    return out;
}

/// Static batching takes up to max_batch waiting requests and runs them until the longest is done.
Timeline run_static(GPT<float>& model, const std::vector<Spec>& specs, const Vocab& vocab, i64 max_batch) {
    std::vector<Request> requests = make_requests(specs, vocab);
    Timeline out{std::vector<std::string>(specs.size()), {}};
    std::deque<Request*> waiting;
    Batch active;
    i64 begin = 0, longest = 0;
    for (std::size_t done = 0, step = 0; done < requests.size(); ++step) {
        for (Request& r : requests)
            if (specs[r.rid].arrives_at == static_cast<i64>(step)) waiting.push_back(&r);
        if (active.empty() && !waiting.empty()) {
            while (!waiting.empty() && std::ssize(active) < max_batch)
                active.push_back(waiting.front()), waiting.pop_front();
            static_generate(model, active);
            begin = static_cast<i64>(step), longest = 0;
            for (const Request* r : active) longest = std::max(longest, r->max_tokens);
        }
        const i64 k = static_cast<i64>(step) - begin;  // steps since this batch started
        for (Request& r : requests) {
            const bool running = std::find(active.begin(), active.end(), &r) != active.end(),
                       queued = std::find(waiting.begin(), waiting.end(), &r) != waiting.end();
            out.rows[r.rid] += running ? (k == 0 ? "P" : k < r.max_tokens ? "█" : "░") : queued ? "." : " ";
        }
        if (!active.empty() && k + 1 >= longest) done += active.size(), active.clear();
    }
    return out;
}

void print_rows(const Timeline& t, std::size_t steps) {
    std::string digits;
    for (std::size_t s = 0; s < steps; ++s) digits += static_cast<char>('0' + s % 10);
    print("        {}", digits);
    for (std::size_t i = 0; i < t.rows.size(); ++i) print("     {}  {}", letter(static_cast<i64>(i)), t.rows[i]);
}

void part2(GPT<float>& model, const Vocab& vocab) {
    const std::vector<Spec> specs = {{"The keeper", 6, 0}, {"She", 14, 0},         {"One winter night", 4, 1},
                                     {"The sea", 10, 2},   {"Good morning", 8, 5}, {"The girl", 5, 6}};
    print(cyan("Part 2. Continuous batching vs static batching, same six requests"));
    for (std::size_t i = 0; i < specs.size(); ++i)
        print("    {}: {:18s} wants {:2d} tokens, arrives at step {}", letter(static_cast<i64>(i)), repr(specs[i].text),
              specs[i].max_tokens, specs[i].arrives_at);
    print("    max batch 3, KV pool of 14 blocks x 4 tokens\n");
    print(
        dim("    legend:  . waiting   P prefill (+ first token)   █ decode step   x preempted\n             ░ static: "
            "finished but its slot still computes"));
    next_step();

    const Timeline c = run_continuous(model, specs, vocab, 3, 14, 4);
    print("{}   step:", cyan("Continuous batching (iteration-level scheduling)"));
    print_rows(c, c.blocks.size());
    print(yellow("\n    KV block owners per step (rows = steps, columns = the 14 physical blocks):"));
    for (std::size_t s = 0; s < c.blocks.size(); s += 2) print("    step {:2d}  {}", s, c.blocks[s]);
    print(
        dim("    Blocks are taken from the free list as a request grows and returned the\n"
            "    moment it finishes; a new arrival starts as soon as a slot AND blocks are\n"
            "    free. When the pool runs dry, the newest request is preempted (x): its\n"
            "    blocks are freed and it is recomputed later (vLLM's recompute policy)."));
    next_step();

    const Timeline s = run_static(model, specs, vocab, 3);
    const std::size_t steps = utf8_len(s.rows[0]);
    print(cyan("Static batching (request-level): a batch runs until its LONGEST request ends"));
    print_rows(s, steps);
    print(
        "\n    Continuous: all done after {} steps. Static: {} steps, and the ░ cells\n    are slots burning compute "
        "on finished requests while others wait (.).",
        c.blocks.size(), steps);
    next_step();
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv, "Follow one request through the server, then six through the scheduler.");
    const std::string prompt = args.str("--prompt", "The keeper");
    const i64 tokens = args.integer("--tokens", 10, "tokens to generate");
    if (args.flag("--no-pause", "print everything at once")) no_pause();
    args.done();
    auto [model, vocab, version] = get_model();
    part1(model, vocab, version, prompt, tokens);
    part2(model, vocab);
    print(green("Done. Next: ./run serving/server, then ./run serving/load_test"));
}
