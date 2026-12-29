// SPDX-License-Identifier: Apache-2.0
/* eg_core.h -- the host half of the DeepSeek-V4.1 Layer-1 Engram graft (no engine types).
 *
 * The reference is nxtlvltech's run_engram_pytorch.py (Layer1EngramGraftHook / Layer1EngramReader /
 * CausalUtf8Bridge, Apache-2.0); every piece here is checked against vectors that script produced
 * (engram-work/ref/gen_vectors.py, tests/eg_core_test.cpp). Per token position of the recipient
 * (Muse) stream:
 *
 *   bytes  = id2b[token]                      Muse id -> its byte-level bytes (BOS and ids outside
 *                                             model.vocab skipped: the window does not move)
 *   window = Bridge.step(bytes)               causal <= 256-byte UTF-8 suffix, incomplete code
 *                                             points held back, invalid UTF-8 clears it
 *   ids    = donor_tokenizer(window)          DeepSeek-V4.1 tokenizer.json, no specials added
 *   rows   = hash(last 4 donor ids)           24 row ids (8 heads x 2/3/4-grams), wrapping int64,
 *                                             Python floor-mod by 24 primes + cumulative offsets
 *   e      = concat dequant(table[rows])      24 x 256 E4M3 values x UE8M0 scale per 32
 *   y      = bf16(bf16(e_bf * rsqrt(mean(e_bf^2) + eps)) * bf16(norm_e))      e_bf = bf16(e)
 *
 * y is what the device half projects (w_val, w_key). A position with no window has y = 0, which
 * the projections turn into v = k = 0, so the residual is left exactly as it was.
 *
 * WINDOW STATE across steps. The bridge after position p is kept in a snapshot store keyed by
 * (physical KV block holding p, p mod block_size). A sequence's rows that start at p0 > 0 restore
 * the snapshot of p0 - 1. Chunked prefill, decode, a prefix-cache hit (same physical blocks) and a
 * linear speculative rollback all reduce to that lookup. A miss (a block filled without this
 * process computing it) starts the window cold and is counted. */
#ifndef EG_CORE_H
#define EG_CORE_H

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace eg {

constexpr int kDe      = 6144;   /* 24 rows x 256 */
constexpr int kRows    = 24;
constexpr int kHeads   = 8;
constexpr int kRowW    = 256;
constexpr int kRowS    = 8;
constexpr int kWin     = 256;
constexpr int kMetaCols = 5;     /* tok, pos, sequence index, KV block of pos, KV block of pos-1 */

/* ------------------------------------------------------------------ logging */
/* The host's logger once the plugin is handed one (rad_plugin_set_log); stderr before that.
 * level: 0 E, 1 W, 2 I, 3 D. */
using LogFn = void (*)(int level, const char* line);
void set_log(LogFn fn);
void logf(int level, const char* fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

/* ------------------------------------------------------------------ numbers */
uint16_t f32_to_bf16(float f);   /* round to nearest even, NaN kept quiet */
float    bf16_to_f32(uint16_t b);
inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }
const float* e4m3_table();       /* the reference's LUT: 0x7F / 0xFF (NaN) read as 0 */
float ue8m0(uint8_t s);          /* 2^(s-127), 255 -> 0 */
void  dequant_row(const uint8_t w[kRowW], const uint8_t s[kRowS], float out[kRowW]);

/* ------------------------------------------------------------------ the bridge */
struct Bridge {
    /* The reference appends a whole token before trimming to 256 bytes; a token longer than the
     * slack is trimmed early, which cuts at the same final point (the cut only moves forward). */
    static constexpr int kCap = 1024;
    uint8_t  win[kCap];
    uint16_t wlen = 0;
    uint8_t  pend[4];
    uint8_t  plen = 0;
    /* Feed one token's bytes. True when a window is available (nothing pending, window not
     * empty): CausalUtf8Bridge.step returning a string. */
    bool step(const uint8_t* b, size_t n);
    void reset() { wlen = 0; plen = 0; }
    std::string_view window() const { return { (const char*)win, wlen }; }
};

/* ------------------------------------------------------------------ the hash */
struct HashCfg {
    std::array<int64_t, kRows>  primes{};
    std::array<int64_t, kRows>  offsets{};
    std::array<uint64_t, 4>     mult{};
    int32_t                     pad = 2;
    std::vector<int32_t>        token_map;
    /* The 24 row ids of the window whose donor encoding is `ids` (n >= 1). */
    void rows(const int32_t* ids, size_t n, int64_t out[kRows]) const;
};

/* ------------------------------------------------------------------ the table */
struct TableStats {
    std::atomic<uint64_t> rows{0}, hits{0}, reads{0}, read_ns{0};
};

class Table {
public:
    ~Table();
    /* `w_off` / `s_off`: absolute file offsets of layers.1.engram.embed.weight / .scale. */
    int open(const std::string& path, uint64_t w_off, uint64_t s_off, uint64_t rows,
             size_t cache_rows, std::string* err);
    /* Raw records (256 codes + 8 scales) of `ids`, in order, into out[n][264]. Thread-safe. */
    int fetch(const int64_t* ids, size_t n, uint8_t* out, std::string* err);
    uint64_t rows() const { return rows_; }
    /* The shuffled-table control (env EG_SHUFFLE=seed): every row id r is read from row
     * (r * a + b) mod rows, a bijection, so each window gets a real row of the table that is not its
     * own. seed 0 turns it off. Not for production; the A/B's control arm. */
    void set_shuffle(uint64_t seed);
    uint64_t shuffle_a() const { return perm_a_; }
    TableStats stats;
private:
    struct Impl;
    Impl* impl_ = nullptr;
    uint64_t rows_ = 0;
    uint64_t perm_a_ = 0, perm_b_ = 0;
};

/* ------------------------------------------------------------------ the bundle */
struct Bundle;   /* manifest + id2b + donor tokenizer + table + snapshots; see eg_core.cpp */

struct StepStats {
    uint64_t tokens = 0, windows = 0, cold = 0, restored = 0, fresh = 0;
};

/* One per bundle path, shared by every kernel instance in the process. `need_table` false opens
 * the manifest, id2b and the tokenizer only (the tests' bundle, before the table is on disk). */
std::shared_ptr<Bundle> bundle_open(const std::string& dir, std::string* err, bool need_table = true);

/* The rows op for one step. meta: [M][kMetaCols] i32. norm_e: [kDe] f32, null for the bundle's own
 * (engram_graft_l1.safetensors beside the manifest). y: [M][kDe] bf16 bits.
 * block_size: the KV group's (positions per physical block), for the snapshot keys.
 * rid_out, if not null: [M][kRows] row ids, -1 for a row with no window. y null skips the table
 * read and the rows (the tests' path for the window state alone). */
int bundle_rows(Bundle& b, const int32_t* meta, int64_t M, int64_t block_size,
                const float* norm_e, double eps, uint16_t* y, StepStats* st, std::string* err,
                int64_t* rid_out = nullptr);

/* Pieces, for tests. */
int bundle_window_ids(Bundle& b, std::string_view window, std::vector<int32_t>& ids);
const HashCfg& bundle_hash(const Bundle& b);
bool bundle_token_bytes(const Bundle& b, int32_t tok, const uint8_t** p, size_t* n);
Table* bundle_table(Bundle& b);
void bundle_print_stats(Bundle& b, const char* why);
/* The gate statistics of one step (engram_graft_gstat): valid [M] (a window or not), g [M] (the gate).
 * With env EG_GATE_DUMP=<file> it also appends a line a row: "seq pos tok valid g bytes-hex" (tok's
 * Muse bytes), the rows from the same step's bundle_rows call. */
void bundle_gate_stats(Bundle& b, const int32_t* valid, const float* g, int64_t M);

/* bf16 RMSNorm of one gathered row, the reference's rounding (see the header comment). */
void norm_row_bf16(const float e[kDe], const float* norm_e, double eps, uint16_t y[kDe]);

}  /* namespace eg */

#endif /* EG_CORE_H */
