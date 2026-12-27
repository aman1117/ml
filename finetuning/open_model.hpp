#pragma once
/// @file
/// A published open model in our own code: what lies between the files on the Hugging Face hub and the
/// LLaMA of ../llama/. A model is four files:
///
///   config.json            the sizes of the model
///   model.safetensors      the weights: a JSON table of contents, then the raw numbers
///   tokenizer.json         the byte-level BPE: the vocabulary, the merges in the order they were learned,
///                          and the special tokens
///   tokenizer_config.json  the chat template and the end-of-turn token
///
/// It works for LLaMA-type models with a ChatML template (<|im_start|>role\ntext<|im_end|>), such as
/// SmolLM2 and Qwen2.5. finetune_open_model.cpp fine-tunes one.

#include <algorithm>
#include <bit>
#include <complex>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/dict.hpp"
#include "common/hash.hpp"
#include "common/json.hpp"
#include "common/process.hpp"
#include "common/text.hpp"
#include "finetuning/domain_data.hpp"
#include "llama/llama_autograd.hpp"
#include "tokenizer/bpe.hpp"

namespace finetuning_autograd {

using namespace lab;
using finetuning::Message;
using LLaMA = llama_autograd::LLaMA<float>;

// ---------------------------------------------------------------- 1. the files

/// Fetch the files of a model into `folder` with the curl program, unless they are there. Returns what went
/// wrong, or nothing.
inline std::optional<std::string> download_model(const std::string& model, const std::string& folder) {
    std::filesystem::create_directories(folder);
    for (const std::string file : {"config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"}) {
        const std::string path = folder + "/" + file, part = path + ".part", url = "https://huggingface.co/" + model + "/resolve/main/" + file;
        if (file_exists(path)) continue;
        if (run_program({"curl", "--version"}).exit_code != 0) return "the program curl is not installed";
        const bool large = file == "model.safetensors";
        if (large) print("  downloading {} (once, into {})", url, shown_path(folder));
        std::vector<std::string> command = {"curl", "--fail", "--location", "--connect-timeout", "15", "--output", part, url};
        command.insert(command.begin() + 1, large ? "--progress-bar" : "--silent");
        if (Child(command).wait() != 0) return "could not download " + url;
        std::filesystem::rename(part, path);  // so that an interrupted download is never taken for the file
    }
    return std::nullopt;
}

/// The safetensors format: 8 bytes with the length n of the header, n bytes of JSON that give for every
/// tensor its type, shape and place, then all the numbers, little-endian and row by row.
class SafeTensors {
  public:
    explicit SafeTensors(const std::string& path) : bytes_(read_file(path)) {
        const u64 n = from_le(std::string_view(bytes_).substr(0, 8));
        if (bytes_.size() < 8 + n) throw std::runtime_error(path + " is truncated");
        for (const auto& [name, entry] : Json::parse(std::string_view(bytes_).substr(8, n)).members())
            if (name != "__metadata__") header_[name] = entry;
        data_ = 8 + n;
    }
    bool contains(const std::string& name) const { return header_.contains(name); }
    ArrF get(const std::string& name) const {
        const Json& entry = header_.at(name);
        Shape shape;
        for (const Json& d : entry["shape"].items()) shape.push_back(d.integer());
        ArrF out(shape);
        const std::string type = entry["dtype"].str();
        const auto* p = reinterpret_cast<const unsigned char*>(bytes_.data()) + data_ + entry["data_offsets"][0].integer();
        const std::size_t width = type == "F32" ? 4 : 2;
        if (type != "F32" && type != "BF16") throw std::runtime_error("safetensors: " + name + " has the type " + type + ", which we do not read");
        for (i64 i = 0; i < out.size(); ++i, p += width) {
            u32 bits = 0;
            for (std::size_t k = 0; k < width; ++k) bits |= static_cast<u32>(p[k]) << 8 * (k + 4 - width);  // bf16 = the upper half of a float
            out[i] = std::bit_cast<float>(bits);
        }
        return out;
    }

  private:
    std::string bytes_;
    Dict<std::string, Json> header_;
    std::size_t data_ = 0;
};

// ---------------------------------------------------------------- 2. the tokenizer

/// Qwen's rule for the chunks: the one of GPT-4, but every digit is a chunk of its own. (The published
/// tokenizers also cut out signs such as ½ and Ⅻ like digits. We only do that with decimal digits.)
inline std::size_t qwen_chunk(std::string_view s, std::size_t i) {
    const tokenizer::Glyph g = tokenizer::glyph(s, i);
    return g.kind == tokenizer::Kind::digit ? g.next : tokenizer::scan::gpt4(s, i);
}

/// Byte-level BPE as stored in tokenizer.json. Different from tokenizer/bpe.hpp, the id of a merged token is
/// not its rank: the file lists the merges in order, and the id of each result separately.
class OpenTokenizer {
  public:
    explicit OpenTokenizer(const Json& file) {
        const Json& model = file["model"];
        if (model["type"].str() != "BPE") throw std::runtime_error("tokenizer.json: only byte-level BPE is supported");
        // In the file, every byte is written as a visible character: 'Ġ' is a space, 'Ċ' a line break.
        const std::vector<std::string> letter = byte_letters();
        std::unordered_map<std::string, char> byte;
        for (int b = 0; b < 256; ++b) byte[letter[b]] = static_cast<char>(b);
        std::unordered_map<std::string, i64> id;
        for (const auto& [token, j] : model["vocab"].members()) id[token] = j.integer();
        for (const Json& t : file["added_tokens"].items()) special_.push_back({t["content"].str(), t["id"].integer()}), id[special_.back().first] = special_.back().second;
        for (const auto& [token, i] : id) {
            if (i >= static_cast<i64>(bytes_.size())) bytes_.resize(static_cast<std::size_t>(i) + 1);
            std::string& out = bytes_[i];
            if (is_special(i)) out = token;
            else for (const std::string& c : utf8_chars(token)) out += byte.at(c);
        }
        for (int b = 0; b < 256; ++b) byte_id_.push_back(id.contains(letter[b]) ? id.at(letter[b]) : -1);
        for (i64 rank = 0; const Json& m : model["merges"].items()) {  // "Ġ t", or ["Ġ", "t"] in newer files
            const std::vector<std::string> pair = m.is_string() ? split(m.str(), " ") : std::vector<std::string>{m[0].str(), m[1].str()};
            merges_[{id.at(pair[0]), id.at(pair[1])}] = {rank++, id.at(pair[0] + pair[1])};
        }
        // Before any merge, the text is cut into chunks. The rules of the common open models:
        const std::string rule = file["pre_tokenizer"].dump();
        digits_first_ = contains(rule, "\"Digits\"");
        if (digits_first_) pattern_ = tokenizer::GPT2;                             // SmolLM2: single digits, then GPT-2's rule
        else if (contains(rule, "\\\\p{N}{1,3}")) pattern_ = tokenizer::GPT4;     // LLaMA-3
        else if (contains(rule, "|\\\\p{N}|")) pattern_ = {"qwen", "GPT-4's rule with single digits", qwen_chunk};
        else throw std::runtime_error("tokenizer.json: unknown rule " + rule);
    }

    /// Text -> ids. The special tokens are found first, and never split.
    std::vector<i64> encode(std::string_view text) const {
        std::vector<i64> ids;
        while (!text.empty()) {
            std::size_t at = std::string_view::npos;
            const std::pair<std::string, i64>* found = nullptr;
            for (const auto& s : special_)
                if (const std::size_t p = text.find(s.first); p < at || (found && p == at && s.first.size() > found->first.size())) at = p, found = &s;
            for (const std::string& chunk : chunks(text.substr(0, at))) {
                const std::vector<i64> part = merge(chunk);
                ids.insert(ids.end(), part.begin(), part.end());
            }
            if (!found) break;
            ids.push_back(found->second);
            text.remove_prefix(at + found->first.size());
        }
        return ids;
    }
    std::string decode(const std::vector<i64>& ids, bool skip_special = false) const {
        std::string text;
        for (const i64 i : ids)
            if (!skip_special || !is_special(i)) text += bytes_.at(i);
        return text;
    }
    std::optional<i64> special_id(const std::string& token) const {
        for (const auto& [name, id] : special_)
            if (name == token) return id;
        return std::nullopt;
    }
    bool is_special(i64 id) const {
        return std::any_of(special_.begin(), special_.end(), [&](const auto& s) { return s.second == id; });
    }
    i64 size() const { return static_cast<i64>(bytes_.size()); }

  private:
    /// The 256 bytes as the visible characters of GPT-2's file format: printable bytes stand for
    /// themselves, the others for the characters from U+0100 on.
    static std::vector<std::string> byte_letters() {
        std::vector<std::string> out(256);
        char32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            out[b] = utf8_encode(printable ? static_cast<char32_t>(b) : next++);
        }
        return out;
    }
    std::vector<std::string> chunks(std::string_view text) const {
        if (!digits_first_) return tokenizer::split_text(text, pattern_);
        std::vector<std::string> out;
        const auto add = [&](std::string_view part) {
            for (std::string& c : tokenizer::split_text(part, pattern_)) out.push_back(std::move(c));
        };
        std::size_t start = 0;
        for (std::size_t i = 0; i < text.size(); ++i)
            if (text[i] >= '0' && text[i] <= '9') {
                add(text.substr(start, i - start));
                out.emplace_back(1, text[i]);
                start = i + 1;
            }
        add(text.substr(start));
        return out;
    }
    /// Merge the adjacent pair that was learned first, again and again, until none is left.
    std::vector<i64> merge(const std::string& chunk) const {
        std::vector<i64> ids;
        for (const char c : chunk)
            if (const i64 id = byte_id_[static_cast<unsigned char>(c)]; id >= 0) ids.push_back(id);
        while (ids.size() > 1) {
            std::pair<i64, i64> best = {std::numeric_limits<i64>::max(), 0};  // (rank, new id)
            std::size_t at = 0;
            for (std::size_t i = 0; i + 1 < ids.size(); ++i)
                if (const auto it = merges_.find({ids[i], ids[i + 1]}); it != merges_.end() && it->second.first < best.first) best = it->second, at = i;
            if (best.first == std::numeric_limits<i64>::max()) break;
            ids[at] = best.second;
            ids.erase(ids.begin() + static_cast<i64>(at) + 1);
        }
        return ids;
    }

    std::vector<std::string> bytes_;                                ///< the bytes of every token
    std::vector<i64> byte_id_;                                      ///< the token of each single byte, -1 if the vocabulary has none (dropped)
    std::vector<std::pair<std::string, i64>> special_;
    std::unordered_map<tokenizer::Pair, std::pair<i64, i64>, KeyHash> merges_;  ///< (a, b) -> (rank, id of ab)
    tokenizer::Pattern pattern_;
    bool digits_first_ = false;  ///< cut out every digit before the pattern is applied
};

// ---------------------------------------------------------------- 3. the model

/// The numbers of config.json in the names of ../llama/.
inline llama_autograd::Config config_from(const Json& j) {
    const std::string type = j["model_type"].str();
    const auto refuse = [&](const std::string& why) { throw std::runtime_error("config.json: " + why + "; this program knows LLaMA-type models (llama, qwen2)"); };
    if (type != "llama" && type != "qwen2") refuse("a model of type " + type);
    if (!j.get("rope_scaling").is_null()) refuse("rope_scaling");
    llama_autograd::Config c;
    c.vocab_size = j["vocab_size"].integer(), c.d_model = j["hidden_size"].integer();
    c.n_layer = j["num_hidden_layers"].integer(), c.n_head = j["num_attention_heads"].integer();
    c.n_kv_head = j.get("num_key_value_heads", c.n_head).integer();
    c.ffn_hidden = j["intermediate_size"].integer(), c.block_size = j["max_position_embeddings"].integer();
    c.norm_eps = j["rms_norm_eps"].number(), c.rope_base = j.get("rope_theta", 10000.0).number();
    c.tie_weights = j.get("tie_word_embeddings", false).boolean();
    c.bias = type == "qwen2" || j.get("attention_bias", false).boolean();  // on q, k and v only: see load_weights()
    if (j.get("head_dim", c.d_model / c.n_head).integer() != c.d_model / c.n_head) refuse("head_dim");
    return c;
}

/// Order of the columns of a q or k matrix. The hub's RoPE rotates number i with number i + hs/2 of a head,
/// our (Meta's) RoPE number 2i with 2i + 1; the scores q·k are the same if both change places.
inline std::vector<i64> rope_pairs(i64 heads, i64 hs) {
    std::vector<i64> order(static_cast<std::size_t>(heads * hs));
    for (i64 h = 0; h < heads; ++h)
        for (i64 i = 0; i < hs / 2; ++i) order[h * hs + 2 * i] = h * hs + i, order[h * hs + 2 * i + 1] = h * hs + hs / 2 + i;
    return order;
}
inline void load_weights(LLaMA& m, const SafeTensors& file) {
    const llama_autograd::Config& c = m.config;
    const i64 hs = c.d_model / c.n_head;
    const auto put = [](Tensor<float>& p, ArrF v, const std::string& name) {
        if (p.shape() != v.shape()) shape_error(name, p.shape(), v.shape());
        p.node()->value = std::move(v);
    };
    // The hub stores a matrix as (outputs, inputs); ours are (inputs, outputs).
    const auto linear = [&](Linear<float>& l, const std::string& name, const std::vector<i64>* columns = nullptr) {
        ArrF W = file.get(name + ".weight").t();
        put(l.W, columns ? W.take(*columns, 1) : std::move(W), name);
        if (!l.b.defined()) return;
        ArrF b = file.contains(name + ".bias") ? file.get(name + ".bias") : ArrF({l.W.dim(1)});
        put(l.b, columns ? b.take(*columns) : std::move(b), name);
    };
    const std::vector<i64> q = rope_pairs(c.n_head, hs), k = rope_pairs(c.n_kv_head, hs);
    put(m.tok_embeddings.W, file.get("model.embed_tokens.weight"), "the token table");
    for (std::size_t i = 0; i < m.layers.size(); ++i) {
        auto& blk = m.layers[i];
        const std::string at = f("model.layers.{}.", i);
        put(blk.attention_norm.weight, file.get(at + "input_layernorm.weight"), at);
        put(blk.ffn_norm.weight, file.get(at + "post_attention_layernorm.weight"), at);
        linear(blk.attention.wq, at + "self_attn.q_proj", &q), linear(blk.attention.wk, at + "self_attn.k_proj", &k);
        linear(blk.attention.wv, at + "self_attn.v_proj"), linear(blk.attention.wo, at + "self_attn.o_proj");
        linear(blk.feed_forward.w1, at + "mlp.gate_proj"), linear(blk.feed_forward.w2, at + "mlp.down_proj"), linear(*blk.feed_forward.w3, at + "mlp.up_proj");
    }
    put(m.norm->weight, file.get("model.norm.weight"), "the last norm");
    if (m.output) linear(*m.output, "lm_head");
}

// ---------------------------------------------------------------- 4. chats

/// ChatML with the model's own default system prompt, exactly as its chat template writes it.
struct ChatTemplate {
    std::string system;  ///< written in front of a chat that brings no system message

    /// The template is a program in the Jinja language. We only take its one fixed text from it.
    static ChatTemplate from(const std::string& jinja) {
        const std::string start = "<|im_start|>system", end = "<|im_end|>";
        for (std::size_t at = jinja.find(start); at != std::string::npos; at = jinja.find(start, at + 1)) {
            std::string text = jinja.substr(at + start.size(), jinja.find(end, at) - at - start.size());
            if (text.starts_with("\\n")) text = "\n" + text.substr(2);  // written as an escape inside the program
            if (text.starts_with("\n") && text.find_first_of("'{") == std::string::npos) return {text.substr(1)};
        }
        throw std::runtime_error("the chat template is not ChatML with a fixed system prompt");
    }
    std::string render(const std::vector<Message>& messages, bool add_generation_prompt = false) const {
        const auto turn = [](const std::string& role, const std::string& text) { return "<|im_start|>" + role + "\n" + text + "<|im_end|>\n"; };
        std::string out = messages[0].role == "system" ? "" : turn("system", system);
        for (const Message& m : messages) out += turn(m.role, m.content);
        return add_generation_prompt ? out + "<|im_start|>assistant\n" : out;
    }
};

struct OpenModel {
    std::string name;
    OpenTokenizer tokenizer;
    ChatTemplate chat;
    std::vector<i64> stop_ids;  ///< any of them ends an answer
    std::unique_ptr<LLaMA> llama;
};
inline OpenModel load_open_model(const std::string& name, const std::string& folder) {
    const auto json = [&](const std::string& file) { return Json::parse(read_file(folder + "/" + file)); };
    const Json config = json("tokenizer_config.json"), eos = config["eos_token"];
    OpenModel m{name, OpenTokenizer(json("tokenizer.json")), ChatTemplate::from(config["chat_template"].str()), {}, std::make_unique<LLaMA>(config_from(json("config.json")))};
    for (const std::string& token : {eos.is_string() ? eos.str() : eos["content"].str(), std::string("<|im_end|>"), std::string("<|eot_id|>"), std::string("<|end|>")})
        if (const auto id = m.tokenizer.special_id(token); id && std::find(m.stop_ids.begin(), m.stop_ids.end(), *id) == m.stop_ids.end()) m.stop_ids.push_back(*id);
    load_weights(*m.llama, SafeTensors(folder + "/model.safetensors"));
    return m;
}

// ---------------------------------------------------------------- 5. the forward pass in pieces

/// The features of every token after the last norm, (B, T, d): the model without its output matrix.
inline Tensor<float> hidden(const LLaMA& m, const ArrI& idx) {
    Tensor<float> x = m.tok_embeddings(idx);
    for (const auto& blk : m.layers) x = blk(x, m.freqs_cis);
    return (*m.norm)(x);
}
/// Scores for every token of the vocabulary, for rows of features (n, d).
inline Tensor<float> unembed(const LLaMA& m, const Tensor<float>& x) { return m.output ? (*m.output)(x) : linear(x, m.tok_embeddings.W.t()); }

/// The K and V of all tokens so far, per layer: (1, n_kv_head, t, hs).
struct KVCache {
    std::vector<ArrF> k, v;
    i64 length() const { return k.empty() ? 0 : k[0].dim(2); }
};
/// Run the tokens that follow the ones in the cache: the whole prompt at once, then one token at a time.
/// Returns the scores (V) for the token after them.
inline ArrF next_logits(const LLaMA& m, const std::vector<i64>& ids, KVCache& cache) {
    const NoGrad no_grad;
    const llama_autograd::Config& c = m.config;
    const i64 n = static_cast<i64>(ids.size()), past = cache.length(), hs = c.d_model / c.n_head;
    if (past > 0 && n != 1) throw std::invalid_argument("next_logits: after the prompt, one token at a time");
    cache.k.resize(m.layers.size()), cache.v.resize(m.layers.size());
    const auto angles = std::make_shared<const Array<std::complex<float>>>(m.freqs_cis->slice(past, past + n));  // positions past, past + 1, ...
    std::vector<i64> kv_of;  // query head h reads K/V head h / g
    for (i64 h = 0; h < c.n_head; ++h) kv_of.push_back(h * c.n_kv_head / c.n_head);
    const auto heads = [&](const Tensor<float>& z) { return z.reshape({1, n, -1, hs}).swapaxes(1, 2); };

    Tensor<float> x = m.tok_embeddings(ArrI({1, n}, ids));
    for (std::size_t l = 0; l < m.layers.size(); ++l) {
        const auto& blk = m.layers[l];
        const auto& a = blk.attention;
        const Tensor<float> h = blk.attention_norm(x), q = llama_autograd::apply_rotary_emb(heads(a.wq(h)), angles);
        const ArrF k = llama_autograd::apply_rotary_emb(heads(a.wk(h)), angles).value(), v = heads(a.wv(h)).value();
        ArrF &K = cache.k[l], &V = cache.v[l];
        K = past ? concat<float>({K, k}, 2) : k, V = past ? concat<float>({V, v}, 2) : v;
        // The prompt needs the causal mask. A single new token may look at everything in the cache.
        const Tensor<float> y = attention(q, Tensor<float>(K.take(kv_of, 1)), Tensor<float>(V.take(kv_of, 1)), {.causal = n > 1});
        x = x + a.wo(y.swapaxes(1, 2).reshape({1, n, c.d_model}));
        x = x + blk.feed_forward(blk.ffn_norm(x));
    }
    const ArrF last = (*m.norm)(x).value().reshape({n, c.d_model}).row(-1);
    return m.output ? matmul(last, m.output->W.value()) : matmul(m.tok_embeddings.W.value(), last);
}

}  // namespace finetuning_autograd
