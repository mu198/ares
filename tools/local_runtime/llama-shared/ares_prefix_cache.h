// Prompt-prefix reuse shared by the Android JNI engine and its C-ABI port.
//
// The agent sends the same system prompt and tool list with every request. Keeping the evaluated
// prefix turns minutes of prompt reading on a phone CPU into seconds. Attention caches drop the
// differing tail in place; recurrent/hybrid models (LFM) cannot, so they roll back to a checkpoint.
// The stable prefix can also be stored in app-private storage and survives a process restart.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "common.h"
#include "llama.h"

// Bump when the pinned llama.cpp or the stored layout changes.
#define ARES_PREFIX_STATE_VERSION "ares-prefix-1:1579b025"

struct AresPrefixCache {
    struct Checkpoint {
        size_t n = 0;
        bool stable = false;
        common_prompt_checkpoint data;
    };

    static constexpr size_t kMaxCheckpoints = 4;
    static constexpr size_t kMinDiskTokens = 256;
    static constexpr size_t kMaxDiskBytes = 512u * 1024u * 1024u;

    llama_tokens tokens;  // evaluated tokens at positions [0, size)
    bool can_trim = false;
    int32_t n_swa = 0;  // sliding attention window; older cells may be missing after a restore
    std::vector<Checkpoint> checkpoints;
    std::string disk_path;       // empty: persistence off
    llama_tokens disk_tokens;    // prefix currently stored on disk
    bool disk_checked = false;

    void reset_all() {
        tokens.clear();
        checkpoints.clear();
        disk_path.clear();
        disk_tokens.clear();
        disk_checked = false;
        can_trim = false;
    }

    // Call once after the contexts exist. `identity` must change with weights, context and engine.
    void attach(const llama_model * model, const std::string & identity) {
        reset_all();
        can_trim = !llama_model_is_recurrent(model) && !llama_model_is_hybrid(model);
        n_swa = llama_model_n_swa(model);
        const char * dir = std::getenv("ARES_LLAMA_STATE_DIR");
        if (dir != nullptr && dir[0] != '\0') {
            uint64_t h = 1469598103934665603ull;
            for (unsigned char c : identity) {
                h = (h ^ c) * 1099511628211ull;
            }
            char name[64];
            std::snprintf(name, sizeof(name), "/prefix-%016llx.state", static_cast<unsigned long long>(h));
            disk_path = std::string(dir) + name;
        }
    }

    static size_t common_len(const llama_tokens & a, const llama_tokens & b) {
        const size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && a[i] == b[i]) {
            ++i;
        }
        return i;
    }

    void clear_memory(llama_context * ctx, llama_context * dft) {
        llama_memory_clear(llama_get_memory(ctx), true);
        if (dft != nullptr) {
            llama_memory_clear(llama_get_memory(dft), true);
        }
        tokens.clear();
        checkpoints.clear();
    }

    static bool trim(llama_context * ctx, llama_context * dft, size_t n) {
        const auto pos = static_cast<llama_pos>(n);
        return llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1) &&
            (dft == nullptr || llama_memory_seq_rm(llama_get_memory(dft), 0, pos, -1));
    }

    // Leaves exactly the returned number of prompt tokens evaluated (always < prompt.size()).
    size_t prepare(llama_context * ctx, llama_context * dft, const llama_tokens & prompt) {
        const size_t limit = prompt.size() - 1;  // the last token must be evaluated for its logits
        size_t keep = rollback(ctx, dft, std::min(common_len(tokens, prompt), limit));
        if (!disk_checked && !disk_path.empty()) {
            disk_checked = true;
            const size_t from_disk = load_disk(ctx, dft, prompt, limit, keep);
            keep = std::max(keep, from_disk);
        }
        return keep;
    }

    size_t rollback(llama_context * ctx, llama_context * dft, size_t want) {
        if (want == 0) {
            clear_memory(ctx, dft);
            return 0;
        }
        if (want == tokens.size()) {
            return want;
        }
        if (can_trim) {
            if (trim(ctx, dft, want) &&
                llama_memory_seq_pos_min(llama_get_memory(ctx), 0) <=
                    std::max<llama_pos>(0, static_cast<llama_pos>(want) - n_swa - 1) &&
                llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == static_cast<llama_pos>(want) - 1) {
                tokens.resize(want);
                return want;
            }
            clear_memory(ctx, dft);
            return 0;
        }
        while (!checkpoints.empty() && checkpoints.back().n > want) {
            checkpoints.pop_back();
        }
        if (!checkpoints.empty()) {
            const auto & c = checkpoints.back();
            if (c.data.load_tgt(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) &&
                c.data.load_dft(dft, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && trim(ctx, dft, c.n)) {
                tokens.resize(c.n);
                return c.n;
            }
        }
        clear_memory(ctx, dft);
        return 0;
    }

    void checkpoint(llama_context * ctx, llama_context * dft, bool stable) {
        if (can_trim || tokens.empty()) {
            return;
        }
        if (!checkpoints.empty() && checkpoints.back().n == tokens.size()) {
            checkpoints.back().stable |= stable;
            return;
        }
        if (checkpoints.size() >= kMaxCheckpoints) {
            // Keep the stable prefix; drop the oldest conversation checkpoint.
            auto it = std::find_if(checkpoints.begin(), checkpoints.end(), [](const Checkpoint & c) { return !c.stable; });
            checkpoints.erase(it != checkpoints.end() ? it : checkpoints.begin());
        }
        Checkpoint c;
        c.n = tokens.size();
        c.stable = stable;
        c.data.clear();
        c.data.update_tgt(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        c.data.update_dft(dft, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        checkpoints.push_back(std::move(c));
    }

    // After a failed or aborted batch only `tokens` is known to be good.
    void recover(llama_context * ctx, llama_context * dft) {
        if (!can_trim || tokens.empty() || !trim(ctx, dft, tokens.size())) {
            // A half-evaluated batch cannot be undone in place: fall back to the last checkpoint.
            size_t best = 0;
            for (const auto & c : checkpoints) {
                if (c.n <= tokens.size()) best = std::max(best, c.n);
            }
            if (can_trim || best == 0) {
                clear_memory(ctx, dft);
            } else {
                llama_tokens good(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(best));
                tokens.push_back(LLAMA_TOKEN_NULL);  // force the checkpoint path even when best == size
                if (rollback(ctx, dft, best) != 0) tokens = std::move(good);
            }
        }
    }

    // Call when exactly the stable prefix is evaluated.
    void save_disk(llama_context * ctx, llama_context * dft) {
        dft = own_memory(dft);
        if (disk_path.empty() || tokens.size() < kMinDiskTokens) {
            return;
        }
        // Rewriting tens of megabytes is only worth it when the stored prefix became mostly useless.
        if (common_len(disk_tokens, tokens) * 10 >= tokens.size() * 9 && (can_trim || disk_tokens == tokens)) {
            return;
        }
        if (llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE) > kMaxDiskBytes) {
            return;
        }
        const std::string tmp = disk_path + ".tmp", tmp_dft = disk_path + ".dft.tmp", dft_path = disk_path + ".dft";
        bool ok = llama_state_seq_save_file(ctx, tmp.c_str(), 0, tokens.data(), tokens.size()) > 0;
        if (ok && dft != nullptr) {
            ok = llama_state_seq_save_file(dft, tmp_dft.c_str(), 0, tokens.data(), tokens.size()) > 0;
        }
        std::remove(disk_path.c_str());
        std::remove(dft_path.c_str());
        disk_tokens.clear();
        ok = ok && (dft == nullptr || std::rename(tmp_dft.c_str(), dft_path.c_str()) == 0);
        ok = ok && std::rename(tmp.c_str(), disk_path.c_str()) == 0;
        if (ok) {
            disk_tokens = tokens;
        } else {
            std::remove(tmp.c_str());
            std::remove(tmp_dft.c_str());
        }
    }

private:
    // A Gemma assistant head reads the target cache directly: there is no draft state to store.
    static llama_context * own_memory(llama_context * dft) {
        return dft != nullptr && llama_get_ctx_other(dft) != nullptr ? nullptr : dft;
    }

    size_t load_disk(llama_context * ctx, llama_context * dft, const llama_tokens & prompt, size_t limit, size_t have) {
        llama_context * const all_dft = dft;
        dft = own_memory(dft);
        std::FILE * probe = std::fopen(disk_path.c_str(), "rb");
        if (probe == nullptr) {
            return 0;
        }
        std::fclose(probe);
        if (have != 0) {
            return 0;
        }
        const size_t cap = llama_n_ctx(ctx);
        llama_tokens stored(cap), stored_dft(cap);
        size_t n = 0, n_dft = 0;
        clear_memory(ctx, dft);
        bool ok = llama_state_seq_load_file(ctx, disk_path.c_str(), 0, stored.data(), cap, &n) > 0 && n > 0;
        if (ok && dft != nullptr) {
            ok = llama_state_seq_load_file(dft, (disk_path + ".dft").c_str(), 0, stored_dft.data(), cap, &n_dft) > 0 && n_dft == n;
        }
        stored.resize(ok ? n : 0);
        if (!ok) {
            std::remove(disk_path.c_str());
            std::remove((disk_path + ".dft").c_str());
            clear_memory(ctx, dft);
            return 0;
        }
        disk_tokens = stored;
        tokens = std::move(stored);
        checkpoint(ctx, all_dft, true);
        return rollback(ctx, all_dft, std::min(common_len(tokens, prompt), limit));
    }
};

// Lock-free prompt progress: read by the HTTP server while the engine thread holds its mutex.
struct AresPrefillProgress {
    std::atomic<int32_t> total{0}, cached{0}, done{0};
    std::atomic<int64_t> started_ms{0};

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void begin(int32_t n_total, int32_t n_cached) {
        done.store(n_cached);
        cached.store(n_cached);
        started_ms.store(now_ms());
        total.store(n_total);
    }
    void reset() { total.store(0); }
    std::string json() const {
        const int32_t t = total.load();
        const int64_t ms = t > 0 ? now_ms() - started_ms.load() : 0;
        return "{\"ok\":true,\"total\":" + std::to_string(t) + ",\"cache\":" + std::to_string(cached.load()) +
            ",\"processed\":" + std::to_string(done.load()) + ",\"time_ms\":" + std::to_string(ms) + "}";
    }
};
