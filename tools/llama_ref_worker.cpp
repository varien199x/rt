#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Checkpoint {
    uint64_t id = 0;
    std::string label;
    std::vector<llama_token> tokens;
    std::vector<uint8_t> state_bytes;
};

struct WorkerState {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int32_t n_vocab = 0;
    uint32_t n_ctx = 32768;
    int32_t n_batch = 512;
    size_t ckpt_budget_bytes = 2048ULL * 1024ULL * 1024ULL;
    size_t ckpt_used_bytes = 0;
    std::string cache_policy = "checkpoint-aware";
    std::vector<llama_token> active_tokens;
    std::deque<Checkpoint> checkpoints;
};

static size_t lcp_len(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

static bool decode_tokens(WorkerState & st, const std::vector<llama_token> & tokens, int32_t start_pos, size_t from_idx) {
    const size_t total = tokens.size();
    size_t offset = from_idx;
    while (offset < total) {
        size_t chunk = std::min<size_t>(st.n_batch, total - offset);
        llama_batch batch = llama_batch_init((int32_t)chunk, 0, 1);
        for (size_t i = 0; i < chunk; ++i) {
            bool is_last = (offset + i + 1 == total);
            batch.token[i] = tokens[offset + i];
            batch.pos[i] = start_pos + (llama_pos)(offset - from_idx + i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = is_last ? 1 : 0;
        }
        batch.n_tokens = (int32_t)chunk;
        int rc = llama_decode(st.ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            return false;
        }
        offset += chunk;
    }
    return true;
}

static json reconcile_state(WorkerState & st, const std::vector<llama_token> & target, const std::string & policy) {
    const size_t prev_len = st.active_tokens.size();
    const size_t cur_len = target.size();
    const size_t common = lcp_len(st.active_tokens, target);

    double restore_ms = 0.0;
    double replay_ms = 0.0;
    size_t restored_pos = 0;
    bool ckpt_hit = false;
    bool fresh = false;

    auto * mem = llama_get_memory(st.ctx);

    if (policy == "fresh-prefill" || target.empty()) {
        llama_memory_clear(mem, true);
        st.active_tokens.clear();
        restored_pos = 0;
        fresh = true;
    } else if (common == prev_len && prev_len > 0 && cur_len > prev_len) {
        // Pure append: reuse entire active state directly
        restored_pos = prev_len;
    } else if (common == prev_len && prev_len == cur_len && prev_len > 0) {
        // Identical sequence; re-eval last token only if needed for logits
        if (policy == "checkpoint-aware") {
            // Look for exact or earlier checkpoint
            const Checkpoint * best = nullptr;
            for (const auto & ck : st.checkpoints) {
                if (ck.tokens.size() < cur_len && lcp_len(ck.tokens, target) == ck.tokens.size()) {
                    if (!best || ck.tokens.size() > best->tokens.size()) best = &ck;
                }
            }
            if (best) {
                llama_synchronize(st.ctx);
                auto tr0 = Clock::now();
                llama_memory_clear(mem, true);
                size_t got = llama_state_seq_set_data(st.ctx, best->state_bytes.data(), best->state_bytes.size(), 0);
                llama_synchronize(st.ctx);
                restore_ms = ms_since(tr0);
                if (got > 0) {
                    restored_pos = best->tokens.size();
                    st.active_tokens = best->tokens;
                    ckpt_hit = true;
                } else {
                    llama_memory_clear(mem, true);
                    st.active_tokens.clear();
                    restored_pos = 0;
                    fresh = true;
                }
            } else {
                // Already exact — keep active_tokens; logits already valid if last decode matched
                restored_pos = cur_len;
            }
        } else {
            restored_pos = cur_len;
        }
    } else {
        // Prefix diverged or truncated!
        // Note: Qwen4 has 30 recurrent DeltaNet layers + PLE conv, so partial KV truncation without
        // a recurrent snapshot cannot roll back arbitrarily. Try checkpoint restore first.
        const Checkpoint * best = nullptr;
        if (policy == "checkpoint-aware") {
            for (const auto & ck : st.checkpoints) {
                size_t ck_len = ck.tokens.size();
                if (ck_len > 0 && ck_len <= common && ck_len < cur_len) {
                    if (lcp_len(ck.tokens, target) == ck_len) {
                        if (!best || ck_len > best->tokens.size()) best = &ck;
                    }
                }
            }
        }
        if (best) {
            llama_synchronize(st.ctx);
            auto tr0 = Clock::now();
            llama_memory_clear(mem, true);
            size_t got = llama_state_seq_set_data(st.ctx, best->state_bytes.data(), best->state_bytes.size(), 0);
            llama_synchronize(st.ctx);
            restore_ms = ms_since(tr0);
            if (got > 0) {
                restored_pos = best->tokens.size();
                st.active_tokens = best->tokens;
                ckpt_hit = true;
            } else {
                llama_memory_clear(mem, true);
                st.active_tokens.clear();
                restored_pos = 0;
                fresh = true;
            }
        } else {
            // Try llama_memory_seq_rm for ordinary prefix reuse (works if hybrid state supports it,
            // otherwise returns false and we honestly fall back to fresh prefill).
            bool removed = false;
            if (policy != "fresh-prefill" && common > 0 && common < cur_len) {
                removed = llama_memory_seq_rm(mem, 0, (llama_pos)common, -1);
            }
            if (removed) {
                restored_pos = common;
                st.active_tokens.resize(common);
            } else {
                llama_memory_clear(mem, true);
                st.active_tokens.clear();
                restored_pos = 0;
                fresh = true;
            }
        }
    }

    size_t replayed = cur_len > restored_pos ? (cur_len - restored_pos) : 0;
    if (replayed > 0) {
        llama_synchronize(st.ctx);
        auto tp0 = Clock::now();
        if (!decode_tokens(st, target, (int32_t)restored_pos, restored_pos)) {
            return json{{"error", "llama_decode failed during reconcile"}};
        }
        llama_synchronize(st.ctx);
        replay_ms = ms_since(tp0);
        st.active_tokens = target;
    }

    return json{
        {"previous_tokens", prev_len},
        {"current_tokens", cur_len},
        {"common_prefix_tokens", common},
        {"restored_checkpoint_tokens", restored_pos},
        {"replayed_tokens", replayed},
        {"restore_ms", restore_ms},
        {"replay_ms", replay_ms},
        {"checkpoint_hit", ckpt_hit},
        {"fresh_prefill", fresh},
    };
}

static llama_token sample_from_logits(
    const float * logits,
    int32_t n_vocab,
    float temp,
    float top_p,
    int top_k,
    std::mt19937_64 & rng
) {
    if (temp <= 0.0f || top_k == 1) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < n_vocab; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    int k = (top_k <= 0 || top_k > n_vocab) ? n_vocab : top_k;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) cand.emplace_back(logits[i], i);
    std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
        [](const auto & a, const auto & b) { return a.first > b.first; });
    cand.resize(k);
    std::sort(cand.begin(), cand.end(),
        [](const auto & a, const auto & b) { return a.first > b.first; });

    float max_l = cand[0].first;
    float inv_t = 1.0f / temp;
    std::vector<float> probs(k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((cand[i].first - max_l) * inv_t);
        sum += probs[i];
    }

    double cum = 0.0;
    int cutoff = k;
    for (int i = 0; i < k; ++i) {
        cum += probs[i] / sum;
        if (cum >= top_p) {
            cutoff = i + 1;
            break;
        }
    }
    double norm = 0.0;
    for (int i = 0; i < cutoff; ++i) norm += probs[i];
    std::uniform_real_distribution<double> dist(0.0, norm);
    double r = dist(rng);
    for (int i = 0; i < cutoff; ++i) {
        r -= probs[i];
        if (r <= 0.0) return cand[i].second;
    }
    return cand[0].second;
}

static uint64_t query_rss_bytes() {
    std::ifstream f("/proc/self/statm");
    uint64_t size_pages = 0, rss_pages = 0;
    if (f >> size_pages >> rss_pages) {
        long ps = sysconf(_SC_PAGESIZE);
        if (ps > 0) return rss_pages * (uint64_t)ps;
    }
    return 0;
}

static std::string token_to_piece(const llama_vocab * vocab, llama_token id) {
    char buf[256];
    int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string big((size_t)(-n), '\0');
        n = llama_token_to_piece(vocab, id, big.data(), (int)big.size(), 0, true);
        if (n > 0) big.resize((size_t)n);
        return big;
    }
    return std::string(buf, (size_t)n);
}

static void quiet_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    std::string model_path;
    uint32_t ctx_size = 32768;
    int32_t ngl = 999;
    size_t ckpt_budget_mb = 2048;
    bool vocab_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "-c" && i + 1 < argc) ctx_size = (uint32_t)std::stoul(argv[++i]);
        else if (a == "-ngl" && i + 1 < argc) ngl = std::stoi(argv[++i]);
        else if (a == "--ckpt-budget-mb" && i + 1 < argc) ckpt_budget_mb = std::stoull(argv[++i]);
        else if (a == "--vocab-only") vocab_only = true;
    }
    if (model_path.empty()) {
        std::cerr << "usage: llama-ref-worker -m <model.gguf> [-c 32768] [-ngl 999] [--vocab-only]\n";
        return 2;
    }

    if (!std::getenv("QWEN4_VERBOSE_LLAMA")) {
        llama_log_set(quiet_log_cb, nullptr);
    }

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    mparams.vocab_only = vocab_only;
    // Keep the 20B PLE n-gram table lazy-loaded so the 35B trunk fits comfortably in 32GB VRAM
    mparams.lazy_mode = LLAMA_LAZY_MODE_AUTO;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::cerr << "failed to load model: " << model_path << "\n";
        return 1;
    }

    llama_context * ctx = nullptr;
    if (!vocab_only) {
        auto cparams = llama_context_default_params();
        cparams.n_ctx = ctx_size;
        cparams.n_batch = 512;
        cparams.n_ubatch = 512;
        cparams.n_seq_max = 1;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

        ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            std::cerr << "failed to create llama context\n";
            llama_model_free(model);
            return 1;
        }
    }

    WorkerState st;
    st.model = model;
    st.ctx = ctx;
    st.vocab = llama_model_get_vocab(model);
    st.n_vocab = llama_vocab_n_tokens(st.vocab);
    st.n_ctx = ctx ? llama_n_ctx(ctx) : ctx_size;
    st.n_batch = 512;
    st.ckpt_budget_bytes = ckpt_budget_mb * 1024ULL * 1024ULL;

    // Emit ready handshake on stdout
    json ready = {
        {"type", "ready"},
        {"backend", "llama.cpp-ref"},
        {"ctx_size", st.n_ctx},
        {"n_vocab", st.n_vocab},
        {"quant", "Q4_K_M"}
    };
    std::cout << ready.dump() << "\n" << std::flush;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json req;
        try {
            req = json::parse(line);
        } catch (const std::exception & e) {
            std::cout << json{{"type", "error"}, {"error", e.what()}}.dump() << "\n" << std::flush;
            continue;
        }
        std::string cmd = req.value("cmd", "");
        if (cmd == "shutdown") {
            break;
        } else if (cmd == "set_policy") {
            st.cache_policy = req.value("policy", "checkpoint-aware");
            std::cout << json{{"ok", true}}.dump() << "\n" << std::flush;
        } else if (cmd == "reset") {
            llama_memory_clear(llama_get_memory(st.ctx), true);
            st.active_tokens.clear();
            st.checkpoints.clear();
            st.ckpt_used_bytes = 0;
            std::cout << json{{"ok", true}}.dump() << "\n" << std::flush;
        } else if (cmd == "tokenize") {
            std::string text = req.value("text", "");
            bool parse_special = req.value("parse_special", false);
            int32_t cap = (int32_t)text.size() + 32;
            std::vector<llama_token> toks(cap);
            int32_t n = llama_tokenize(st.vocab, text.c_str(), (int32_t)text.size(), toks.data(), cap, false, parse_special);
            if (n < 0) {
                toks.resize((size_t)(-n));
                n = llama_tokenize(st.vocab, text.c_str(), (int32_t)text.size(), toks.data(), (int32_t)toks.size(), false, parse_special);
            }
            toks.resize((size_t)std::max(0, n));
            std::cout << json{{"tokens", toks}}.dump() << "\n" << std::flush;
        } else if (cmd == "prefill") {
            std::vector<llama_token> tokens = req["tokens"].get<std::vector<llama_token>>();
            std::string policy = req.value("policy", st.cache_policy);
            json rec = reconcile_state(st, tokens, policy);
            if (rec.contains("error")) {
                std::cout << json{{"error", rec["error"]}}.dump() << "\n" << std::flush;
            } else {
                std::cout << json{{"reconcile", rec}}.dump() << "\n" << std::flush;
            }
        } else if (cmd == "eval_logits") {
            std::vector<llama_token> tokens = req["tokens"].get<std::vector<llama_token>>();
            std::string policy = req.value("policy", st.cache_policy);
            json rec = reconcile_state(st, tokens, policy);
            if (rec.contains("error")) {
                std::cout << json{{"error", rec["error"]}}.dump() << "\n" << std::flush;
                continue;
            }
            const float * logits = llama_get_logits_ith(st.ctx, -1);
            if (!logits) {
                std::cout << json{{"error", "null logits pointer"}}.dump() << "\n" << std::flush;
                continue;
            }
            std::string out_path = "/tmp/qwen4_ref_logits_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin";
            std::ofstream ofs(out_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char *>(logits), (std::streamsize)st.n_vocab * sizeof(float));
            ofs.close();
            std::cout << json{
                {"reconcile", rec},
                {"logits_bin_path", out_path},
                {"n_vocab", st.n_vocab}
            }.dump() << "\n" << std::flush;
        } else if (cmd == "save_checkpoint") {
            uint64_t id = req.value("id", (uint64_t)0);
            std::string label = req.value("label", "");
            size_t sz = llama_state_seq_get_size(st.ctx, 0);
            if (sz == 0 || sz > st.ckpt_budget_bytes || st.active_tokens.empty()) {
                std::cout << json{{"saved", false}, {"bytes", sz}, {"save_ms", 0.0}, {"evicted_count", 0}, {"evicted_bytes", 0}}.dump() << "\n" << std::flush;
                continue;
            }
            llama_synchronize(st.ctx);
            auto ts0 = Clock::now();
            size_t evicted_count = 0;
            size_t evicted_bytes = 0;
            while (!st.checkpoints.empty() && st.ckpt_used_bytes + sz > st.ckpt_budget_bytes) {
                size_t fsz = st.checkpoints.front().state_bytes.size();
                st.ckpt_used_bytes -= fsz;
                evicted_count++;
                evicted_bytes += fsz;
                st.checkpoints.pop_front();
            }
            Checkpoint ck;
            ck.id = id;
            ck.label = label;
            ck.tokens = st.active_tokens;
            ck.state_bytes.resize(sz);
            size_t got = llama_state_seq_get_data(st.ctx, ck.state_bytes.data(), ck.state_bytes.size(), 0);
            llama_synchronize(st.ctx);
            double save_ms = ms_since(ts0);
            if (got == 0) {
                std::cout << json{{"saved", false}, {"save_ms", save_ms}, {"evicted_count", evicted_count}, {"evicted_bytes", evicted_bytes}}.dump() << "\n" << std::flush;
                continue;
            }
            ck.state_bytes.resize(got);
            st.ckpt_used_bytes += got;
            st.checkpoints.push_back(std::move(ck));
            std::vector<uint64_t> retained;
            for (const auto & c : st.checkpoints) retained.push_back(c.id);
            std::cout << json{
                {"saved", true},
                {"id", id},
                {"token_len", st.active_tokens.size()},
                {"bytes", got},
                {"save_ms", save_ms},
                {"evicted_count", evicted_count},
                {"evicted_bytes", evicted_bytes},
                {"retained_ids", retained}
            }.dump() << "\n" << std::flush;
        } else if (cmd == "generate") {
            auto t_turn0 = Clock::now();
            std::vector<llama_token> tokens = req["tokens"].get<std::vector<llama_token>>();
            std::string policy = req.value("policy", st.cache_policy);
            float temp = req.value("temperature", 1.0f);
            float top_p = req.value("top_p", 0.95f);
            int top_k = req.value("top_k", 20);
            uint64_t seed = req.value("seed", (uint64_t)42);
            int max_tokens = req.value("max_tokens", 1024);

            json rec = reconcile_state(st, tokens, policy);
            if (rec.contains("error")) {
                std::cout << json{{"type", "error"}, {"error", rec["error"]}}.dump() << "\n" << std::flush;
                continue;
            }

            double restore_ms = rec["restore_ms"].get<double>();
            double prefill_ms = rec["replay_ms"].get<double>();
            size_t replayed = rec["replayed_tokens"].get<size_t>();
            size_t cached = rec["restored_checkpoint_tokens"].get<size_t>();

            std::mt19937_64 rng(seed);
            std::vector<double> itl_ms;
            double ttft_ms = 0.0;
            auto t_decode0 = Clock::now();
            auto t_last_tok = Clock::now();
            std::string finish_reason = "length";
            size_t gen_count = 0;
            size_t decode_steps_done = 0;
            double emit_ipc_ms = 0.0;

            for (int step = 0; step < max_tokens; ++step) {
                llama_synchronize(st.ctx);
                const float * logits = llama_get_logits_ith(st.ctx, -1);
                llama_token next = sample_from_logits(logits, st.n_vocab, temp, top_p, top_k, rng);
                auto now = Clock::now();
                if (step == 0) {
                    ttft_ms = std::chrono::duration<double, std::milli>(now - t_turn0).count();
                    t_decode0 = now;
                    t_last_tok = now;
                } else {
                    itl_ms.push_back(std::chrono::duration<double, std::milli>(now - t_last_tok).count());
                    t_last_tok = now;
                }

                if (llama_vocab_is_eog(st.vocab, next) || next == 248046 || next == 248044) {
                    finish_reason = "stop";
                    break;
                }

                auto t_emit0 = Clock::now();
                std::string piece = token_to_piece(st.vocab, next);
                std::cout << json{{"type", "token"}, {"id", next}, {"text", piece}}.dump(-1, ' ', false, json::error_handler_t::replace) << "\n" << std::flush;
                emit_ipc_ms += ms_since(t_emit0);
                gen_count++;

                // Advance inference state by 1 token
                llama_batch batch = llama_batch_init(1, 0, 1);
                batch.token[0] = next;
                batch.pos[0] = (llama_pos)st.active_tokens.size();
                batch.n_seq_id[0] = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0] = 1;
                batch.n_tokens = 1;
                int rc = llama_decode(st.ctx, batch);
                llama_batch_free(batch);
                if (rc != 0) {
                    finish_reason = "error";
                    break;
                }
                llama_synchronize(st.ctx);
                st.active_tokens.push_back(next);
                decode_steps_done++;
                if (st.active_tokens.size() + 2 >= st.n_ctx) {
                    finish_reason = "context_limit";
                    break;
                }
            }

            double raw_decode_ms = decode_steps_done > 0 ? ms_since(t_decode0) : 0.0;
            double decode_ms = std::max(0.0, raw_decode_ms - emit_ipc_ms);
            double prefill_tps = prefill_ms > 0.0 ? (replayed * 1000.0 / prefill_ms) : 0.0;
            double decode_tps = (decode_ms > 0.0 && decode_steps_done > 0) ? (decode_steps_done * 1000.0 / decode_ms) : 0.0;

            json metrics = {
                {"backend", "llama.cpp-ref"},
                {"prompt_tokens", tokens.size()},
                {"cached_prefix_tokens", cached},
                {"replayed_tokens", replayed},
                {"newly_prefilled_tokens", replayed},
                {"generated_tokens", gen_count},
                {"ttft_ms", ttft_ms},
                {"prefill_ms", prefill_ms},
                {"decode_ms", decode_ms},
                {"restore_ms", restore_ms},
                {"ipc_overhead_ms", emit_ipc_ms},
                {"prefill_tok_per_s", prefill_tps},
                {"decode_tok_per_s", decode_tps},
                {"inter_token_latencies_ms", itl_ms},
                {"checkpoint_count", st.checkpoints.size()},
                {"checkpoint_memory_bytes", st.ckpt_used_bytes},
                {"vram_used_bytes", 0},
                {"vram_total_bytes", 0},
                {"ram_rss_bytes", query_rss_bytes()},
            };

            std::cout << json{
                {"type", "done"},
                {"finish_reason", finish_reason},
                {"reconcile", rec},
                {"metrics", metrics}
            }.dump() << "\n" << std::flush;
        }
    }

    if (ctx) llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
