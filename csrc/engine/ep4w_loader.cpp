// SPDX-License-Identifier: Apache-2.0
// Zero-copy mmap reader & double-buffered async HBM streaming loader for `.ep4w` rank weight packs.
#include "ep4w_loader.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <variant>

namespace ep4_direct {

namespace {

// ----------------------------------------------------------------------------- Minimal Zero-Dependency JSON Parser

struct JsonVal {
    using Object = std::map<std::string, JsonVal>;
    using Array = std::vector<JsonVal>;
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> v = nullptr;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_int() const { return std::holds_alternative<int64_t>(v); }
    bool is_double() const { return std::holds_alternative<double>(v); }
    bool is_string() const { return std::holds_alternative<std::string>(v); }
    bool is_array() const { return std::holds_alternative<Array>(v); }
    bool is_object() const { return std::holds_alternative<Object>(v); }

    const std::string& as_str() const { return std::get<std::string>(v); }
    const Array& as_arr() const { return std::get<Array>(v); }
    const Object& as_obj() const { return std::get<Object>(v); }

    int64_t as_i64(int64_t def = 0) const {
        if (auto* p = std::get_if<int64_t>(&v)) return *p;
        if (auto* d = std::get_if<double>(&v)) return static_cast<int64_t>(*d);
        return def;
    }
    uint64_t as_u64(uint64_t def = 0) const {
        const int64_t x = as_i64(-1);
        return x >= 0 ? static_cast<uint64_t>(x) : def;
    }

    const JsonVal* get(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto& obj = as_obj();
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    JsonParser(const char* data, size_t len) : p_(data), end_(data + len) {}

    JsonVal parse() {
        skip_ws();
        JsonVal val = parse_value();
        skip_ws();
        if (p_ != end_) {
            throw std::runtime_error("ep4w_loader: trailing bytes after JSON manifest");
        }
        return val;
    }

private:
    const char* p_;
    const char* end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    char peek() const {
        if (p_ >= end_) throw std::runtime_error("ep4w_loader: unexpected EOF in JSON manifest");
        return *p_;
    }

    char take() {
        char c = peek();
        ++p_;
        return c;
    }

    JsonVal parse_value() {
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonVal{parse_string()};
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("ep4w_loader: unexpected JSON token '") + c + "'");
    }

    JsonVal parse_object() {
        take();  // '{'
        JsonVal::Object obj;
        skip_ws();
        if (peek() == '}') {
            take();
            return JsonVal{std::move(obj)};
        }
        while (true) {
            skip_ws();
            if (peek() != '"') throw std::runtime_error("ep4w_loader: expected string key in JSON object");
            std::string key = parse_string();
            skip_ws();
            if (take() != ':') throw std::runtime_error("ep4w_loader: expected ':' in JSON object");
            JsonVal val = parse_value();
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            const char sep = take();
            if (sep == '}') break;
            if (sep != ',') throw std::runtime_error("ep4w_loader: expected ',' or '}' in JSON object");
        }
        return JsonVal{std::move(obj)};
    }

    JsonVal parse_array() {
        take();  // '['
        JsonVal::Array arr;
        skip_ws();
        if (peek() == ']') {
            take();
            return JsonVal{std::move(arr)};
        }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            const char sep = take();
            if (sep == ']') break;
            if (sep != ',') throw std::runtime_error("ep4w_loader: expected ',' or ']' in JSON array");
        }
        return JsonVal{std::move(arr)};
    }

    std::string parse_string() {
        if (take() != '"') throw std::runtime_error("ep4w_loader: expected '\"'");
        std::string out;
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= end_) throw std::runtime_error("ep4w_loader: truncated string escape in JSON");
            const char e = *p_++;
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (end_ - p_ < 4) throw std::runtime_error("ep4w_loader: truncated \\u escape");
                    uint32_t cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = *p_++;
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= uint32_t(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= uint32_t(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= uint32_t(h - 'A' + 10);
                        else throw std::runtime_error("ep4w_loader: invalid hex in \\u escape");
                    }
                    if (cp < 0x80) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
                    } else {
                        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
                    }
                    break;
                }
                default:
                    throw std::runtime_error(std::string("ep4w_loader: bad JSON escape \\") + e);
            }
        }
        throw std::runtime_error("ep4w_loader: unterminated JSON string");
    }

    JsonVal parse_bool() {
        if (end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            return JsonVal{true};
        }
        if (end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            return JsonVal{false};
        }
        throw std::runtime_error("ep4w_loader: invalid boolean literal in JSON");
    }

    JsonVal parse_null() {
        if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return JsonVal{nullptr};
        }
        throw std::runtime_error("ep4w_loader: invalid null literal in JSON");
    }

    JsonVal parse_number() {
        const char* start = p_;
        if (*p_ == '-') ++p_;
        bool is_float = false;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        std::string num_str(start, static_cast<size_t>(p_ - start));
        if (is_float) {
            return JsonVal{std::stod(num_str)};
        }
        return JsonVal{static_cast<int64_t>(std::stoll(num_str))};
    }
};

DType parse_ep4w_dtype(const std::string& dt) {
    if (dt == "u8" || dt == "uint8") return DType::U8;
    if (dt == "f8_e4m3" || dt == "f8" || dt == "fp8_e4m3") return DType::F8;
    if (dt == "bf16" || dt == "bfloat16") return DType::BF16;
    if (dt == "f16" || dt == "float16") return DType::F16;
    if (dt == "f32" || dt == "float32") return DType::F32;
    if (dt == "i32" || dt == "int32") return DType::I32;
    if (dt == "i64" || dt == "int64") return DType::I64;
    if (dt == "i16" || dt == "int16") return DType::I16;
    if (dt == "i8" || dt == "int8") return DType::I8;
    throw std::runtime_error("ep4w_loader: unsupported dtype '" + dt + "'");
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

uint64_t fnv1a_update(uint64_t h, const uint8_t* data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::vector<int64_t> parse_shape_arr(const JsonVal* v) {
    std::vector<int64_t> out;
    if (!v || !v->is_array()) return out;
    out.reserve(v->as_arr().size());
    for (const auto& elem : v->as_arr()) out.push_back(elem.as_i64());
    return out;
}

uint32_t get_u32(const JsonVal& obj, const std::string& k, uint32_t def) {
    if (const auto* v = obj.get(k)) return static_cast<uint32_t>(v->as_u64(def));
    return def;
}

uint64_t get_u64(const JsonVal& obj, const std::string& k, uint64_t def) {
    if (const auto* v = obj.get(k)) return v->as_u64(def);
    return def;
}

std::string get_str(const JsonVal& obj, const std::string& k, const std::string& def = "") {
    if (const auto* v = obj.get(k); v && v->is_string()) return v->as_str();
    return def;
}

void populate_fp8_view(const Ep4wModelWeights& mw, const std::string& prefix, Fp8WeightView& out) {
    if (const auto* w = mw.find(prefix + ".w")) out.w = *w;
    if (const auto* s = mw.find(prefix + ".s")) out.s = *s;
    if (const auto* si = mw.find(prefix + ".s_interleaved")) out.s_interleaved = *si;
    if (out.w.valid()) {
        if (out.w.shape.size() == 3) {
            out.groups = static_cast<uint32_t>(out.w.shape[0]);
            out.out_features = static_cast<uint32_t>(out.w.shape[1]);
            out.in_features = static_cast<uint32_t>(out.w.shape[2]);
        } else if (out.w.shape.size() == 2) {
            out.groups = 1;
            out.out_features = static_cast<uint32_t>(out.w.shape[0]);
            out.in_features = static_cast<uint32_t>(out.w.shape[1]);
        }
    }
}

void populate_fp4_bank(const Ep4wModelWeights& mw, const std::string& prefix, int32_t start_idx, Fp4BankView& out) {
    out.start_idx = start_idx;
    if (const auto* t = mw.find(prefix + ".pk13")) out.pk13 = *t;
    if (const auto* t = mw.find(prefix + ".st13")) out.st13 = *t;
    if (const auto* t = mw.find(prefix + ".rs13")) out.rs13 = *t;
    if (const auto* t = mw.find(prefix + ".pk2")) out.pk2 = *t;
    if (const auto* t = mw.find(prefix + ".st2")) out.st2 = *t;
    if (const auto* t = mw.find(prefix + ".rs2")) out.rs2 = *t;
    if (const auto* t = mw.find(prefix + ".map")) out.map = *t;

    if (out.pk13.valid() && out.pk13.shape.size() == 3) {
        out.n_experts = static_cast<uint32_t>(out.pk13.shape[0]);
        out.inter_dim = static_cast<uint32_t>(out.pk13.shape[1] / 2);
        out.hidden_dim = static_cast<uint32_t>(out.pk13.shape[2] * 2);
    }
    if (out.st13.valid() && out.st13.shape.size() == 4) {
        out.s13_splits = static_cast<uint32_t>(out.st13.shape[2]);
        out.s13_width = static_cast<uint32_t>(out.st13.shape[3]);
    }
    if (out.st2.valid() && out.st2.shape.size() == 4) {
        out.s2_splits = static_cast<uint32_t>(out.st2.shape[2]);
        out.s2_width = static_cast<uint32_t>(out.st2.shape[3]);
    }
}

void populate_layer_weights(const Ep4wModelWeights& mw,
                            const std::string& p,
                            uint32_t layer_id,
                            int32_t experts_start_idx,
                            LayerWeights& lw) {
    lw.layer_id = layer_id;
    auto bind = [&](const std::string& rel, TensorView& dst) {
        if (const auto* t = mw.find(p + "." + rel)) dst = *t;
    };
    bind("attn_norm.weight", lw.attn_norm);
    bind("ffn_norm.weight", lw.ffn_norm);
    bind("attn.q_norm.weight", lw.q_norm);
    bind("attn.kv_norm.weight", lw.kv_norm);
    bind("attn.attn_sink", lw.attn_sink);
    bind("hc_attn_base", lw.hc_attn_base);
    bind("hc_attn_fn", lw.hc_attn_fn);
    bind("hc_attn_scale", lw.hc_attn_scale);
    bind("hc_ffn_base", lw.hc_ffn_base);
    bind("hc_ffn_fn", lw.hc_ffn_fn);
    bind("hc_ffn_scale", lw.hc_ffn_scale);
    bind("ffn.gate.weight", lw.gate_weight);
    bind("ffn.gate.bias", lw.gate_bias);
    bind("attn.compressor.norm.weight", lw.comp_norm);
    bind("attn.compressor.wkv.weight", lw.comp_wkv);
    bind("attn.compressor.wgate.weight", lw.comp_wgate);
    bind("attn.indexer.weights_proj.weight", lw.idx_weights_proj);
    bind("attn.indexer.wk.weight", lw.idx_wk);
    bind("attn.indexer.k_norm.weight", lw.idx_k_norm);
    bind("engram.q_weight", lw.engram_q);
    bind("engram.k_weight", lw.engram_k);

    populate_fp8_view(mw, p + ".f8.qa_kv", lw.qa_kv);
    populate_fp8_view(mw, p + ".f8.qb", lw.qb);
    populate_fp8_view(mw, p + ".f8.wo_a", lw.wo_a);
    populate_fp8_view(mw, p + ".f8.wo_b", lw.wo_b);
    populate_fp8_view(mw, p + ".f8.w13", lw.w13);
    populate_fp8_view(mw, p + ".f8.w2", lw.w2);
    populate_fp8_view(mw, p + ".f8.engram_wkv", lw.engram_wkv);

    populate_fp4_bank(mw, p + ".ffn.fp4", experts_start_idx, lw.fp4);
    populate_fp4_bank(mw, p + ".ffn.hot_fp4", 0, lw.hot_fp4);
}

// ----------------------------------------------------------------------------- Parallel pread() Pool (Zero mmap Page Faults!)

void pread_full(int fd, void* dst, uint64_t len, uint64_t file_off) {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, p + done, static_cast<size_t>(len - done), static_cast<off_t>(file_off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("ep4w_loader: pread failed errno=" + std::to_string(errno));
        }
        if (r == 0) {
            throw std::runtime_error("ep4w_loader: unexpected EOF during pread");
        }
        done += static_cast<uint64_t>(r);
    }
}

int default_pread_threads() {
    if (const char* env = std::getenv("EP4W_PREAD_THREADS"); env && *env) {
        const int v = std::atoi(env);
        if (v >= 1 && v <= 16) return v;
    }
    return 4;
}

class PreadPool {
public:
    explicit PreadPool(int n_threads = default_pread_threads()) : n_threads_(std::max(1, n_threads)) {
        workers_.reserve(static_cast<size_t>(n_threads_));
        for (int tid = 0; tid < n_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~PreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    PreadPool(const PreadPool&) = delete;
    PreadPool& operator=(const PreadPool&) = delete;

    void read_parallel(int fd, void* dst, uint64_t len, uint64_t file_off) {
        if (len < (4ull << 20) || n_threads_ <= 1) {
            pread_full(fd, dst, len, file_off);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fd_ = fd;
            cur_dst_ = static_cast<uint8_t*>(dst);
            cur_len_ = len;
            cur_off_ = file_off;
            err_ = nullptr;
            remaining_ = n_threads_;
            ++gen_;
        }
        cv_start_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
        if (err_) std::rethrow_exception(err_);
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            int fd = -1;
            uint8_t* dst = nullptr;
            uint64_t len = 0;
            uint64_t off = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen_gen]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stop_) return;
                fd = cur_fd_;
                dst = cur_dst_;
                len = cur_len_;
                off = cur_off_;
            }

            const uint64_t pages = (len + uint64_t(4095)) / uint64_t(4096);
            const uint64_t p0 = (pages * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(n_threads_);
            const uint64_t p1 = (pages * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(n_threads_);
            const uint64_t b0 = std::min<uint64_t>(len, p0 * uint64_t(4096));
            const uint64_t b1 = std::min<uint64_t>(len, p1 * uint64_t(4096));

            std::exception_ptr local_err;
            if (b1 > b0) {
                try {
                    pread_full(fd, dst + b0, b1 - b0, off + b0);
                } catch (...) {
                    local_err = std::current_exception();
                }
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                if (local_err && !err_) err_ = local_err;
                if (--remaining_ == 0) cv_done_.notify_one();
            }
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
    int cur_fd_ = -1;
    uint8_t* cur_dst_ = nullptr;
    uint64_t cur_len_ = 0;
    uint64_t cur_off_ = 0;
    std::exception_ptr err_;
};

}  // namespace

// ----------------------------------------------------------------------------- Ep4wLoader Implementation

Ep4wLoader::Ep4wLoader(const std::string& path, bool sequential_hint) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("ep4w_loader: failed to open '" + path + "'");
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: fstat failed for '" + path + "'");
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    if (file_size_ < kEp4wHeaderSize) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: file too small (< 64 B): '" + path + "'");
    }
    if (sequential_hint) {
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    }

    mapped_ = ::mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_ == MAP_FAILED) {
        mapped_ = nullptr;
        close_mmap();
        throw std::runtime_error("ep4w_loader: mmap failed for '" + path + "'");
    }
    if (sequential_hint) {
        (void)::madvise(mapped_, static_cast<size_t>(file_size_), MADV_SEQUENTIAL);
    }

    std::memcpy(&header_, mapped_, sizeof(Ep4wHeader));
    if (std::memcmp(header_.magic, kEp4wMagic, sizeof(kEp4wMagic)) != 0) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: invalid magic in '" + path + "' (expected EP4W0001)");
    }
    if (header_.version != kEp4wVersion) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: unsupported version " + std::to_string(header_.version));
    }
    if (header_.manifest_offset != kEp4wHeaderSize) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: unexpected manifest_offset " + std::to_string(header_.manifest_offset));
    }
    if (header_.manifest_offset + header_.manifest_len > header_.data_offset ||
        header_.data_offset > file_size_ ||
        header_.data_offset + header_.data_nbytes > file_size_) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: corrupt header offsets in '" + path + "'");
    }
    if ((header_.data_offset % kEp4wAlign) != 0) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: data_offset not 4096-byte aligned");
    }

    const char* json_ptr = static_cast<const char*>(mapped_) + header_.manifest_offset;
    JsonVal root = JsonParser(json_ptr, static_cast<size_t>(header_.manifest_len)).parse();
    if (!root.is_object()) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: manifest root is not a JSON object");
    }

    manifest_.format = get_str(root, "format", "ep4w-1");
    manifest_.version = get_u32(root, "version", header_.version);
    manifest_.rank = get_u32(root, "rank", header_.rank);
    manifest_.world_size = get_u32(root, "world_size", header_.world_size);
    manifest_.align = get_u64(root, "align", kEp4wAlign);
    manifest_.data_offset = get_u64(root, "data_offset", header_.data_offset);
    manifest_.data_nbytes = get_u64(root, "data_nbytes", header_.data_nbytes);
    manifest_.tp_size = get_u32(root, "tp_size", header_.world_size);
    manifest_.ep_size = get_u32(root, "ep_size", header_.world_size);
    manifest_.n_layers = get_u32(root, "n_layers", 40);
    manifest_.packed_layers = get_u32(root, "packed_layers", manifest_.n_layers);
    manifest_.n_mtp_layers = get_u32(root, "n_mtp_layers", 3);
    manifest_.n_routed_experts = get_u32(root, "n_routed_experts", 384);
    manifest_.n_local_experts = get_u32(root, "n_local_experts", 96);
    manifest_.experts_start_idx = get_u32(root, "experts_start_idx", manifest_.rank * manifest_.n_local_experts);
    manifest_.mtp_n_routed_experts = get_u32(root, "mtp_n_routed_experts", 128);
    manifest_.mtp_n_local_experts = get_u32(root, "mtp_n_local_experts", 32);
    manifest_.mtp_experts_start_idx =
        get_u32(root, "mtp_experts_start_idx", manifest_.rank * manifest_.mtp_n_local_experts);
    manifest_.hot_top_r = get_u32(root, "hot_top_r", 0);
    manifest_.draft_vocab_n = get_u32(root, "draft_vocab_n", 32768);
    manifest_.vocab_size = get_u32(root, "vocab_size", 129280);
    if (const auto* sl = root.get("head_vocab_slice"); sl && sl->is_array() && sl->as_arr().size() == 2) {
        manifest_.head_vocab_slice[0] = static_cast<uint32_t>(sl->as_arr()[0].as_u64());
        manifest_.head_vocab_slice[1] = static_cast<uint32_t>(sl->as_arr()[1].as_u64());
    }

    if (const auto* et = root.get("engram_tables"); et && et->is_object()) {
        for (const auto& [name, val] : et->as_obj()) {
            if (!val.is_object()) continue;
            Ep4wEngramTableMeta m;
            m.name = name;
            m.layer_id = get_u32(val, "layer_id", 0);
            m.file = get_str(val, "file");
            m.scale_file = get_str(val, "scale_file", m.file);
            m.shm_json = get_str(val, "shm_json");
            m.rows = get_u64(val, "rows", 0);
            m.weight_offset = get_u64(val, "weight_offset", 0);
            m.weight_shape = parse_shape_arr(val.get("weight_shape"));
            m.scale_offset = get_u64(val, "scale_offset", 0);
            m.scale_shape = parse_shape_arr(val.get("scale_shape"));
            if (m.rows == 0 && !m.weight_shape.empty()) {
                m.rows = static_cast<uint64_t>(m.weight_shape[0]);
            }
            if (m.layer_id == 0) {
                if (name.find("layers.1.") != std::string::npos) m.layer_id = 1;
                else if (name.find("layers.14.") != std::string::npos) m.layer_id = 14;
            }
            manifest_.engram_tables.push_back(std::move(m));
        }
    }

    const auto* tensors_val = root.get("tensors");
    if (!tensors_val || !tensors_val->is_array()) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: manifest missing 'tensors' array");
    }

    manifest_.tensors.reserve(tensors_val->as_arr().size());
    index_.reserve(tensors_val->as_arr().size() * 2);

    for (const auto& item : tensors_val->as_arr()) {
        if (!item.is_object()) continue;
        Ep4wTensorEntry e;
        e.name = get_str(item, "name");
        e.dtype_str = get_str(item, "dtype");
        e.dtype = parse_ep4w_dtype(e.dtype_str);
        e.shape = parse_shape_arr(item.get("shape"));
        e.offset = get_u64(item, "offset", 0);
        e.nbytes = get_u64(item, "nbytes", 0);

        if (e.name.empty()) {
            close_mmap();
            throw std::runtime_error("ep4w_loader: tensor entry with empty name");
        }
        if ((e.offset % manifest_.align) != 0) {
            close_mmap();
            throw std::runtime_error("ep4w_loader: tensor '" + e.name + "' offset not aligned to " +
                                     std::to_string(manifest_.align));
        }
        if (e.offset + e.nbytes > header_.data_nbytes) {
            close_mmap();
            throw std::runtime_error("ep4w_loader: tensor '" + e.name + "' exceeds data_nbytes");
        }
        const uint64_t expected_bytes = e.numel() * dtype_bytes(e.dtype);
        if (!e.shape.empty() && expected_bytes != e.nbytes) {
            close_mmap();
            throw std::runtime_error("ep4w_loader: tensor '" + e.name + "' nbytes=" + std::to_string(e.nbytes) +
                                     " != prod(shape)*elem_size=" + std::to_string(expected_bytes));
        }

        index_[e.name] = manifest_.tensors.size();
        manifest_.tensors.push_back(std::move(e));
    }
}

Ep4wLoader::~Ep4wLoader() { close_mmap(); }

void Ep4wLoader::close_mmap() noexcept {
    if (mapped_) {
        (void)::munmap(mapped_, static_cast<size_t>(file_size_));
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        (void)::close(fd_);
        fd_ = -1;
    }
}

bool Ep4wLoader::has(const std::string& name) const { return index_.find(name) != index_.end(); }

const Ep4wTensorEntry* Ep4wLoader::find_entry(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &manifest_.tensors[it->second];
}

const void* Ep4wLoader::host_ptr(const std::string& name) const {
    const auto* e = find_entry(name);
    if (!e) throw std::out_of_range("ep4w_loader: missing tensor '" + name + "'");
    return static_cast<const uint8_t*>(mapped_) + header_.data_offset + e->offset;
}

Ep4wModelWeights Ep4wLoader::build_weight_views(uint64_t arena_base) const {
    std::unordered_map<std::string, uint64_t> addrs;
    addrs.reserve(manifest_.tensors.size() * 2);
    for (const auto& e : manifest_.tensors) {
        addrs[e.name] = arena_base + e.offset;
    }
    return build_weight_views_from_map(addrs);
}

Ep4wModelWeights Ep4wLoader::build_weight_views_from_map(
    const std::unordered_map<std::string, uint64_t>& addrs) const {
    Ep4wModelWeights mw;
    mw.rank = manifest_.rank;
    mw.world_size = manifest_.world_size;
    mw.by_name.reserve(addrs.size() * 2);

    for (const auto& e : manifest_.tensors) {
        auto it = addrs.find(e.name);
        if (it == addrs.end()) continue;
        TensorView tv;
        tv.addr = it->second;
        tv.nbytes = e.nbytes;
        tv.dtype = e.dtype;
        tv.shape = e.shape;
        mw.by_name.emplace(e.name, std::move(tv));
    }

    if (const auto* t = mw.find("embed.weight")) mw.embed.embed = *t;
    if (const auto* t = mw.find("norm.weight")) mw.embed.final_norm = *t;
    if (const auto* t = mw.find("head.weight")) {
        mw.lm_head.weight = *t;
        mw.lm_head.vocab_size = manifest_.vocab_size;
        mw.lm_head.part_vocab_size = t->shape.empty() ? 0u : static_cast<uint32_t>(t->shape[0]);
    }
    if (const auto* t = mw.find("draft_head_32k.weight")) {
        mw.draft_head.weight = *t;
        mw.draft_head.draft_vocab_n = manifest_.draft_vocab_n;
    }
    if (const auto* t = mw.find("draft_head_32k.vocab_ids")) mw.draft_head.vocab_ids = *t;
    if (const auto* t = mw.find("draft_markov_32k.weight")) mw.draft_head.markov_weight = *t;

    mw.layers.resize(manifest_.packed_layers);
    for (uint32_t li = 0; li < manifest_.packed_layers; ++li) {
        populate_layer_weights(mw,
                               "layers." + std::to_string(li),
                               li,
                               static_cast<int32_t>(manifest_.experts_start_idx),
                               mw.layers[li]);
    }

    mw.mtp.resize(manifest_.n_mtp_layers);
    for (uint32_t mi = 0; mi < manifest_.n_mtp_layers; ++mi) {
        const std::string p = "mtp." + std::to_string(mi);
        mw.mtp[mi].stage_id = mi;
        populate_layer_weights(mw,
                               p,
                               manifest_.n_layers + mi,
                               static_cast<int32_t>(manifest_.mtp_experts_start_idx),
                               mw.mtp[mi].block);
        auto bind = [&](const std::string& rel, TensorView& dst) {
            if (const auto* t = mw.find(p + "." + rel)) dst = *t;
        };
        bind("main_norm.weight", mw.mtp[mi].main_norm);
        bind("main_proj.weight", mw.mtp[mi].main_proj);
        populate_fp8_view(mw, p + ".f8.main_proj", mw.mtp[mi].f8_main_proj);
        bind("norm.weight", mw.mtp[mi].norm);
        bind("confidence_head.proj.weight", mw.mtp[mi].confidence_proj);
        bind("markov_head.embed.weight", mw.mtp[mi].markov_embed);
        bind("markov_head.head.weight", mw.mtp[mi].markov_head);
    }

    return mw;
}

Ep4wVerifyReport Ep4wLoader::verify_cpu(bool sample_payload_checksum) const {
    Ep4wVerifyReport rep;
    rep.file_size = file_size_;
    rep.data_nbytes = header_.data_nbytes;
    rep.tensor_count = manifest_.tensors.size();

    // Check strict non-overlap of tensor payload regions inside [0, data_nbytes)
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(manifest_.tensors.size());
    uint64_t h = 14695981039346656037ull;

    for (const auto& e : manifest_.tensors) {
        spans.emplace_back(e.offset, e.offset + e.nbytes);
        if (e.name.find(".hot_fp4.") != std::string::npos) {
            rep.hot_bytes += e.nbytes;
        } else if (e.name.find(".fp4.") != std::string::npos) {
            rep.fp4_bytes += e.nbytes;
        } else if (e.name.find(".f8.") != std::string::npos) {
            rep.fp8_bytes += e.nbytes;
        } else {
            rep.dense_bytes += e.nbytes;
        }

        if (sample_payload_checksum && e.nbytes > 0) {
            const auto* p = static_cast<const uint8_t*>(mapped_) + header_.data_offset + e.offset;
            const size_t head = std::min<size_t>(e.nbytes, 64);
            h = fnv1a_update(h, p, head);
            if (e.nbytes > 64) {
                const size_t tail = std::min<size_t>(e.nbytes - 64, 64);
                h = fnv1a_update(h, p + e.nbytes - tail, tail);
            }
        }
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second) {
            throw std::runtime_error("ep4w_loader::verify_cpu: overlapping tensor payload offsets detected!");
        }
    }

    // Build mock-base views (offset + 0x10000) to verify typed layer bindings without HPU!
    const Ep4wModelWeights mw = build_weight_views(0x10000ull);
    for (const auto& lw : mw.layers) {
        if (lw.qa_kv.valid() || lw.fp4.valid()) ++rep.backbone_layers;
        if (lw.has_hot_fp4()) ++rep.hot_layers;
    }
    for (const auto& m : mw.mtp) {
        if (m.block.qa_kv.valid() || m.block.fp4.valid()) ++rep.mtp_layers;
    }

    rep.sample_fnv1a = h;
    rep.ok = true;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "EP4W OK [" << path_ << "] r" << manifest_.rank << "/" << manifest_.world_size
        << " file=" << (double(file_size_) / double(1ull << 30)) << " GiB"
        << " payload=" << (double(header_.data_nbytes) / double(1ull << 30)) << " GiB"
        << " tensors=" << rep.tensor_count
        << " layers=" << rep.backbone_layers << " (hot=" << rep.hot_layers << ", mtp=" << rep.mtp_layers << ")"
        << " dense=" << (double(rep.dense_bytes) / double(1ull << 30)) << " GiB"
        << " fp8=" << (double(rep.fp8_bytes) / double(1ull << 30)) << " GiB"
        << " fp4=" << (double(rep.fp4_bytes) / double(1ull << 30)) << " GiB"
        << " hot=" << (double(rep.hot_bytes) / double(1ull << 30)) << " GiB";
    rep.summary = oss.str();
    return rep;
}

Ep4wHbmResident Ep4wLoader::load_to_hbm(synDeviceId dev_id,
                                        size_t staging_chunk_mib,
                                        bool verbose,
                                        bool load_hot_fp4) const {
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t full_bytes = header_.data_nbytes;
    if (full_bytes == 0) {
        throw std::runtime_error("ep4w_loader::load_to_hbm: empty data payload");
    }

    struct CopyRun {
        uint64_t src_off = 0;  // relative to header_.data_offset
        uint64_t dst_off = 0;  // relative to res.hbm_arena.addr()
        uint64_t len = 0;
    };
    std::vector<CopyRun> runs;
    std::unordered_map<std::string, uint64_t> rel_offsets;
    uint64_t total_bytes = full_bytes;
    size_t loaded_tensors = manifest_.tensors.size();

    if (load_hot_fp4) {
        runs.push_back({0ull, 0ull, full_bytes});
    } else {
        // Compact out `.hot_fp4.` tensors (~5.63 GiB HBM + DMA saved when hot_tp4 is disabled!).
        std::vector<const Ep4wTensorEntry*> kept;
        kept.reserve(manifest_.tensors.size());
        for (const auto& e : manifest_.tensors) {
            if (e.name.find(".hot_fp4.") != std::string::npos) continue;
            kept.push_back(&e);
        }
        std::sort(kept.begin(), kept.end(), [](const Ep4wTensorEntry* a, const Ep4wTensorEntry* b) {
            return a->offset < b->offset;
        });
        loaded_tensors = kept.size();
        rel_offsets.reserve(kept.size() * 2u);
        uint64_t dst_cursor = 0;
        for (const Ep4wTensorEntry* ep : kept) {
            const uint64_t e_end = align_up(ep->offset + ep->nbytes, kEp4wAlign);
            if (!runs.empty()) {
                auto& back = runs.back();
                const uint64_t back_src_end = back.src_off + back.len;
                if (ep->offset >= back.src_off && ep->offset <= back_src_end + kEp4wAlign) {
                    const uint64_t new_end = std::max(back_src_end, e_end);
                    const uint64_t added = new_end - back_src_end;
                    back.len += added;
                    dst_cursor += added;
                    rel_offsets[ep->name] = back.dst_off + (ep->offset - back.src_off);
                    continue;
                }
            }
            dst_cursor = align_up(dst_cursor, kEp4wAlign);
            const uint64_t run_len = e_end - ep->offset;
            runs.push_back({ep->offset, dst_cursor, run_len});
            rel_offsets[ep->name] = dst_cursor;
            dst_cursor += run_len;
        }
        total_bytes = align_up(dst_cursor, kEp4wAlign);
        if (total_bytes == 0) {
            throw std::runtime_error("ep4w_loader::load_to_hbm: no non-hot tensors found");
        }
    }

    Ep4wHbmResident res;
    res.hbm_arena = DeviceMem(dev_id, total_bytes);

    const uint64_t chunk_bytes = std::max<uint64_t>(4ull << 20, uint64_t(staging_chunk_mib) << 20);
    const uint64_t stage_sz = std::min(chunk_bytes, total_bytes);

    // Double-buffered pinned host staging overlaps 4-thread pread(fd -> stage[b], zero mmap page faults!)
    // directly with async PCIe DMA (synMemCopyAsync stage[b^1] -> HBM).
    HostMem stage[2] = {HostMem(dev_id, stage_sz), HostMem(dev_id, stage_sz)};
    PreadPool pread_pool;
    synStreamHandle h2d_stream = nullptr;
    synEventHandle ev[2] = {nullptr, nullptr};
    syn_check(synStreamCreateGeneric(&h2d_stream, dev_id, 0), "ep4w: synStreamCreateGeneric");
    syn_check(synEventCreate(&ev[0], dev_id, 0), "ep4w: synEventCreate[0]");
    syn_check(synEventCreate(&ev[1], dev_id, 0), "ep4w: synEventCreate[1]");

    bool ev_pending[2] = {false, false};
    const uint64_t dst_base = res.hbm_arena.addr();

    try {
        int buf = 0;
        for (const auto& run : runs) {
            for (uint64_t off = 0; off < run.len; off += stage_sz) {
                const uint64_t len = std::min(stage_sz, run.len - off);
                if (ev_pending[buf]) {
                    syn_check(synEventSynchronize(ev[buf]), "ep4w: synEventSynchronize");
                    ev_pending[buf] = false;
                }
                pread_pool.read_parallel(fd_, stage[buf].data(), len, header_.data_offset + run.src_off + off);
                syn_check(synMemCopyAsync(h2d_stream,
                                          reinterpret_cast<uint64_t>(stage[buf].data()),
                                          len,
                                          dst_base + run.dst_off + off,
                                          HOST_TO_DRAM),
                          "ep4w: synMemCopyAsync(H2D)");
                syn_check(synEventRecord(ev[buf], h2d_stream), "ep4w: synEventRecord");
                ev_pending[buf] = true;
                buf ^= 1;
            }
        }
        syn_check(synStreamSynchronize(h2d_stream), "ep4w: synStreamSynchronize");
    } catch (...) {
        (void)synEventDestroy(ev[0]);
        (void)synEventDestroy(ev[1]);
        (void)synStreamDestroy(h2d_stream);
        throw;
    }

    (void)synEventDestroy(ev[0]);
    (void)synEventDestroy(ev[1]);
    (void)synStreamDestroy(h2d_stream);

    if (load_hot_fp4) {
        res.weights = build_weight_views(dst_base);
    } else {
        std::unordered_map<std::string, uint64_t> addrs;
        addrs.reserve(rel_offsets.size() * 2u);
        for (const auto& [name, roff] : rel_offsets) {
            addrs.emplace(name, dst_base + roff);
        }
        res.weights = build_weight_views_from_map(addrs);
    }

    const double elapsed_s = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    res.stats.path = path_;
    res.stats.rank = manifest_.rank;
    res.stats.world_size = manifest_.world_size;
    res.stats.total_bytes = total_bytes;
    res.stats.total_gib = double(total_bytes) / double(1ull << 30);
    res.stats.elapsed_s = elapsed_s;
    res.stats.effective_gbps = (double(total_bytes) / 1e9) / elapsed_s;
    res.stats.tensors_loaded = loaded_tensors;
    for (const auto& lw : res.weights.layers) {
        if (lw.qa_kv.valid() || lw.fp4.valid()) ++res.stats.layers_loaded;
        if (lw.has_hot_fp4()) ++res.stats.hot_layers_loaded;
    }
    for (const auto& m : res.weights.mtp) {
        if (m.block.qa_kv.valid() || m.block.fp4.valid()) ++res.stats.mtp_layers_loaded;
    }

    if (verbose) {
        std::printf("[ep4w_loader] r%u/%u loaded %.3f GiB (%zu tensors, %zuL, %zu hotL, %zu MTP) in %.2f s (%.2f GB/s)\n",
                    res.stats.rank,
                    res.stats.world_size,
                    res.stats.total_gib,
                    res.stats.tensors_loaded,
                    res.stats.layers_loaded,
                    res.stats.hot_layers_loaded,
                    res.stats.mtp_layers_loaded,
                    res.stats.elapsed_s,
                    res.stats.effective_gbps);
        std::fflush(stdout);
    }
    return res;
}

Ep4wHbmResident Ep4wLoader::load_subset_to_hbm(synDeviceId dev_id,
                                               const std::vector<std::string>& prefixes,
                                               size_t staging_chunk_mib,
                                               bool verbose) const {
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<const Ep4wTensorEntry*> selected;
    uint64_t packed_total = 0;
    std::vector<uint64_t> local_offs;

    for (const auto& e : manifest_.tensors) {
        bool match = prefixes.empty();
        for (const auto& pre : prefixes) {
            if (e.name.rfind(pre, 0) == 0) {
                match = true;
                break;
            }
        }
        if (!match) continue;
        local_offs.push_back(packed_total);
        selected.push_back(&e);
        packed_total = align_up(packed_total + e.nbytes, kEp4wAlign);
    }
    if (selected.empty() || packed_total == 0) {
        throw std::runtime_error("ep4w_loader::load_subset_to_hbm: no tensors matched requested prefixes");
    }

    Ep4wHbmResident res;
    res.hbm_arena = DeviceMem(dev_id, packed_total);
    const uint64_t dst_base = res.hbm_arena.addr();

    const uint64_t stage_sz = std::min<uint64_t>(std::max<uint64_t>(4ull << 20, uint64_t(staging_chunk_mib) << 20),
                                                 packed_total);
    HostMem stage[2] = {HostMem(dev_id, stage_sz), HostMem(dev_id, stage_sz)};
    PreadPool pread_pool;
    synStreamHandle h2d_stream = nullptr;
    synEventHandle ev[2] = {nullptr, nullptr};
    syn_check(synStreamCreateGeneric(&h2d_stream, dev_id, 0), "ep4w subset: synStreamCreateGeneric");
    syn_check(synEventCreate(&ev[0], dev_id, 0), "ep4w subset: synEventCreate[0]");
    syn_check(synEventCreate(&ev[1], dev_id, 0), "ep4w subset: synEventCreate[1]");

    bool ev_pending[2] = {false, false};
    std::unordered_map<std::string, uint64_t> addr_map;
    addr_map.reserve(selected.size() * 2);

    try {
        int buf = 0;
        for (size_t i = 0; i < selected.size(); ++i) {
            const auto& e = *selected[i];
            const uint64_t dst_off = local_offs[i];
            addr_map[e.name] = dst_base + dst_off;

            for (uint64_t pos = 0; pos < e.nbytes; pos += stage_sz) {
                const uint64_t len = std::min(stage_sz, e.nbytes - pos);
                if (ev_pending[buf]) {
                    syn_check(synEventSynchronize(ev[buf]), "ep4w subset: synEventSynchronize");
                    ev_pending[buf] = false;
                }
                pread_pool.read_parallel(fd_, stage[buf].data(), len, header_.data_offset + e.offset + pos);
                syn_check(synMemCopyAsync(h2d_stream,
                                          reinterpret_cast<uint64_t>(stage[buf].data()),
                                          len,
                                          dst_base + dst_off + pos,
                                          HOST_TO_DRAM),
                          "ep4w subset: synMemCopyAsync");
                syn_check(synEventRecord(ev[buf], h2d_stream), "ep4w subset: synEventRecord");
                ev_pending[buf] = true;
                buf ^= 1;
            }
        }
        syn_check(synStreamSynchronize(h2d_stream), "ep4w subset: synStreamSynchronize");
    } catch (...) {
        (void)synEventDestroy(ev[0]);
        (void)synEventDestroy(ev[1]);
        (void)synStreamDestroy(h2d_stream);
        throw;
    }
    (void)synEventDestroy(ev[0]);
    (void)synEventDestroy(ev[1]);
    (void)synStreamDestroy(h2d_stream);

    res.weights = build_weight_views_from_map(addr_map);
    const double elapsed_s = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    res.stats.path = path_;
    res.stats.rank = manifest_.rank;
    res.stats.world_size = manifest_.world_size;
    res.stats.total_bytes = packed_total;
    res.stats.total_gib = double(packed_total) / double(1ull << 30);
    res.stats.elapsed_s = elapsed_s;
    res.stats.effective_gbps = (double(packed_total) / 1e9) / elapsed_s;
    res.stats.tensors_loaded = selected.size();
    for (const auto& lw : res.weights.layers) {
        if (lw.qa_kv.valid() || lw.fp4.valid()) ++res.stats.layers_loaded;
        if (lw.has_hot_fp4()) ++res.stats.hot_layers_loaded;
    }

    if (verbose) {
        std::printf("[ep4w_loader] r%u subset loaded %.3f GiB (%zu tensors) in %.2f s (%.2f GB/s)\n",
                    res.stats.rank,
                    res.stats.total_gib,
                    res.stats.tensors_loaded,
                    res.stats.elapsed_s,
                    res.stats.effective_gbps);
        std::fflush(stdout);
    }
    return res;
}

void Ep4wLoader::write_synthetic_ep4w(const std::string& out_path,
                                      uint32_t rank,
                                      uint32_t world_size,
                                      uint32_t n_layers,
                                      bool include_hot) {
    struct Spec {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t elem_bytes;
        uint64_t offset = 0;
        uint64_t nbytes = 0;
    };

    std::vector<Spec> specs;
    auto add = [&](const std::string& name, const std::string& dt, std::vector<int64_t> shape, uint64_t eb) {
        Spec s{name, dt, std::move(shape), eb, 0, 0};
        uint64_t n = 1;
        for (int64_t d : s.shape) n *= static_cast<uint64_t>(d);
        s.nbytes = n * eb;
        specs.push_back(std::move(s));
    };

    // Compact valid DSv4.1-Flash schema (tiny E=2 / V=64 dims for instant CPU round-trip unit test)
    add("embed.weight", "bf16", {64, 5120}, 2);
    add("norm.weight", "bf16", {5120}, 2);
    add("head.weight", "bf16", {64, 5120}, 2);
    add("draft_head_32k.weight", "bf16", {64, 5120}, 2);
    add("draft_head_32k.vocab_ids", "i32", {64}, 4);

    for (uint32_t li = 0; li < n_layers; ++li) {
        const std::string p = "layers." + std::to_string(li);
        add(p + ".attn_norm.weight", "bf16", {5120}, 2);
        add(p + ".ffn_norm.weight", "bf16", {5120}, 2);
        add(p + ".attn.q_norm.weight", "bf16", {1280}, 2);
        add(p + ".attn.kv_norm.weight", "bf16", {512}, 2);
        add(p + ".attn.attn_sink", "f32", {16}, 4);
        add(p + ".hc_attn_base", "f32", {24}, 4);
        add(p + ".hc_attn_scale", "f32", {3}, 4);
        add(p + ".hc_ffn_base", "f32", {24}, 4);
        add(p + ".hc_ffn_scale", "f32", {3}, 4);
        add(p + ".ffn.gate.weight", "bf16", {384, 5120}, 2);
        add(p + ".ffn.gate.bias", "f32", {384}, 4);

        auto add_f8 = [&](const std::string& k, std::vector<int64_t> wsh, int64_t sc_len) {
            add(p + ".f8." + k + ".w", "f8_e4m3", std::move(wsh), 1);
            add(p + ".f8." + k + ".s", "f32", {sc_len}, 4);
            add(p + ".f8." + k + ".s_interleaved", "f32", {sc_len}, 4);
        };
        add_f8("qa_kv", {1792, 5120}, 1792);
        add_f8("qb", {8192, 1280}, 8192);
        add_f8("wo_a", {2, 1024, 4096}, 2048);
        add_f8("wo_b", {5120, 2048}, 5120);
        add_f8("w13", {1152, 5120}, 1152);
        add_f8("w2", {5120, 576}, 5120);

        // Minimal 2-expert FP4 bank matching exact 3D/4D layout
        add(p + ".ffn.fp4.pk13", "u8", {2, 4608, 2560}, 1);
        add(p + ".ffn.fp4.st13", "u8", {2, 144, 5, 1024}, 1);
        add(p + ".ffn.fp4.rs13", "f32", {2, 4608}, 4);
        add(p + ".ffn.fp4.pk2", "u8", {2, 5120, 1152}, 1);
        add(p + ".ffn.fp4.st2", "u8", {2, 160, 3, 768}, 1);
        add(p + ".ffn.fp4.rs2", "f32", {2, 5120}, 4);

        if (include_hot) {
            const int64_t ic = (li % world_size == rank) ? 768 : 512;
            add(p + ".ffn.hot_fp4.pk13", "u8", {2, 2 * ic, 2560}, 1);
            add(p + ".ffn.hot_fp4.st13", "u8", {2, (2 * ic) / 32, 5, 1024}, 1);
            add(p + ".ffn.hot_fp4.rs13", "f32", {2, 2 * ic}, 4);
            add(p + ".ffn.hot_fp4.pk2", "u8", {2, 5120, ic / 2}, 1);
            add(p + ".ffn.hot_fp4.st2", "u8", {2, 160, 1, (ic / 256) * 256}, 1);
            add(p + ".ffn.hot_fp4.rs2", "f32", {2, 5120}, 4);
            add(p + ".ffn.hot_fp4.map", "i32", {384}, 4);
        }
    }

    uint64_t cur = 0;
    for (auto& s : specs) {
        s.offset = cur;
        cur = align_up(cur + s.nbytes, kEp4wAlign);
    }
    const uint64_t data_nbytes = cur;

    std::ostringstream js;
    js << "{"
       << "\"format\":\"ep4w-1\","
       << "\"version\":1,"
       << "\"rank\":" << rank << ","
       << "\"world_size\":" << world_size << ","
       << "\"align\":" << kEp4wAlign << ","
       << "\"offset_base\":\"data_offset\","
       << "\"tp_size\":" << world_size << ","
       << "\"ep_size\":" << world_size << ","
       << "\"n_layers\":" << n_layers << ","
       << "\"packed_layers\":" << n_layers << ","
       << "\"n_mtp_layers\":0,"
       << "\"n_routed_experts\":384,"
       << "\"n_local_experts\":96,"
       << "\"experts_start_idx\":" << (rank * 96) << ","
       << "\"hot_top_r\":" << (include_hot ? 2 : 0) << ","
       << "\"draft_vocab_n\":64,"
       << "\"vocab_size\":256,"
       << "\"head_vocab_slice\":[0,64],"
       << "\"data_nbytes\":" << data_nbytes << ","
       << "\"tensors\":[";
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        if (i) js << ",";
        js << "{\"name\":\"" << s.name << "\",\"dtype\":\"" << s.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < s.shape.size(); ++d) {
            if (d) js << ",";
            js << s.shape[d];
        }
        js << "],\"offset\":" << s.offset << ",\"nbytes\":" << s.nbytes << "}";
    }
    js << "]}";
    const std::string manifest_str = js.str();
    const uint64_t data_offset = align_up(kEp4wHeaderSize + manifest_str.size(), kEp4wAlign);

    Ep4wHeader hdr{};
    std::memcpy(hdr.magic, kEp4wMagic, sizeof(kEp4wMagic));
    hdr.manifest_offset = kEp4wHeaderSize;
    hdr.manifest_len = manifest_str.size();
    hdr.data_offset = data_offset;
    hdr.data_nbytes = data_nbytes;
    hdr.version = kEp4wVersion;
    hdr.flags = 0;
    hdr.rank = rank;
    hdr.world_size = world_size;
    hdr.reserved = 0;

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("ep4w_loader::write_synthetic_ep4w: cannot open '" + out_path + "'");
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(manifest_str.data(), static_cast<std::streamsize>(manifest_str.size()));
    const uint64_t pad0 = data_offset - (kEp4wHeaderSize + manifest_str.size());
    std::vector<char> zeros(65536, 0);
    for (uint64_t rem = pad0; rem > 0;) {
        const uint64_t w = std::min<uint64_t>(rem, zeros.size());
        ofs.write(zeros.data(), static_cast<std::streamsize>(w));
        rem -= w;
    }

    // Write deterministic non-zero sentinel pattern at start of each tensor and zero-pad to data_offset + data_nbytes.
    std::vector<uint8_t> chunk(65536);
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        const uint64_t target_pos = data_offset + s.offset;
        ofs.seekp(static_cast<std::streamoff>(target_pos));
        uint8_t pat = static_cast<uint8_t>((i * 37 + 13) & 0xff);
        std::fill(chunk.begin(), chunk.end(), pat);
        for (uint64_t rem = s.nbytes; rem > 0;) {
            const uint64_t w = std::min<uint64_t>(rem, chunk.size());
            ofs.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(w));
            rem -= w;
        }
    }
    // Ensure final file length == data_offset + data_nbytes
    if (data_nbytes > 0) {
        ofs.seekp(static_cast<std::streamoff>(data_offset + data_nbytes - 1));
        char z = 0;
        ofs.write(&z, 1);
    }
    ofs.flush();
    if (!ofs) throw std::runtime_error("ep4w_loader::write_synthetic_ep4w: write failed");
}

}  // namespace ep4_direct
