// SPDX-License-Identifier: Apache-2.0
/* eg_core.cpp -- see eg_core.h. */
#include "eg_core.h"

#include "text/tokenizer.h"
#include "util/json.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <cstdarg>
#include <numeric>

namespace eg {

/* ================================================================== logging */
static std::atomic<LogFn> g_log{nullptr};

void set_log(LogFn fn) { g_log.store(fn); }

void logf(int level, const char* fmt, ...) {
    char line[1024];
    std::memcpy(line, "engram_graft: ", 14);
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(line + 14, sizeof line - 14, fmt, ap);
    va_end(ap);
    size_t n = std::strlen(line);
    while (n && line[n - 1] == '\n') line[--n] = '\0';
    if (LogFn f = g_log.load()) f(level, line);
    else std::fprintf(stderr, "%c %s\n", "EWIDT"[level < 0 ? 0 : (level > 4 ? 4 : level)], line);
}

/* ================================================================== numbers */
uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x40);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static std::array<float, 256> make_e4m3() {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
        const int s = (i >> 7) & 1, e = (i >> 3) & 0xF, m = i & 7;
        double d;
        if (e == 15 && m == 7) d = 0.0;
        else if (e == 0) d = (double)m * std::ldexp(1.0, -9);
        else d = (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
        t[(size_t)i] = (float)(s ? -d : d);
    }
    return t;
}
static const std::array<float, 256> g_e4m3 = make_e4m3();
const float* e4m3_table() { return g_e4m3.data(); }

float ue8m0(uint8_t s) { return s == 255 ? 0.0f : std::ldexp(1.0f, (int)s - 127); }

void dequant_row(const uint8_t w[kRowW], const uint8_t s[kRowS], float out[kRowW]) {
    for (int g = 0; g < kRowS; ++g) {
        const float sc = ue8m0(s[g]);
        for (int i = 0; i < 32; ++i) out[g * 32 + i] = g_e4m3[w[g * 32 + i]] * sc;
    }
}

void norm_row_bf16(const float e[kDe], const float* norm_e, double eps, uint16_t y[kDe]) {
    /* e_t = e.to(bf16); xf = e_t.float(); (xf * rsqrt(mean(xf^2) + eps)).to(bf16) * w.to(bf16) */
    float eb[kDe];
    double ss = 0.0;
    for (int i = 0; i < kDe; ++i) {
        eb[i] = round_bf16(e[i]);
        ss += (double)eb[i] * (double)eb[i];
    }
    const float ms = (float)(ss / kDe);
    const float r = 1.0f / std::sqrt(ms + (float)eps);
    for (int i = 0; i < kDe; ++i) {
        const float a = round_bf16(eb[i] * r);
        const float w = round_bf16(norm_e[i]);
        y[i] = f32_to_bf16(a * w);
    }
}

/* ================================================================== the bridge */
static int exp_len(uint8_t lead) {
    if (lead <= 0x7F) return 1;
    if (lead >= 0xC2 && lead <= 0xDF) return 2;
    if (lead >= 0xE0 && lead <= 0xEF) return 3;
    if (lead >= 0xF0 && lead <= 0xF4) return 4;
    return 0;
}

static bool valid_cont(const uint8_t* buf, int len, uint8_t b) {
    if (!(b >= 0x80 && b <= 0xBF)) return false;
    if (len == 1) {
        const uint8_t lead = buf[0];
        if ((lead == 0xE0 && b < 0xA0) || (lead == 0xED && b > 0x9F)) return false;
        if ((lead == 0xF0 && b < 0x90) || (lead == 0xF4 && b > 0x8F)) return false;
    }
    return true;
}

static void trim_to(uint8_t* win, uint16_t& wlen, int max) {
    if (wlen <= max) return;
    int cut = wlen - max;
    while (cut < wlen && (win[cut] & 0xC0) == 0x80) ++cut;
    std::memmove(win, win + cut, (size_t)(wlen - cut));
    wlen = (uint16_t)(wlen - cut);
}

bool Bridge::step(const uint8_t* bytes, size_t n) {
    auto push = [&](uint8_t b) {
        if (wlen >= kCap) trim_to(win, wlen, kWin);   /* early trim: same final cut (eg_core.h) */
        win[wlen++] = b;
    };
    auto start = [&](uint8_t b) {
        const int e = exp_len(b);
        if (e == 1) push(b);
        else if (e > 1) pend[plen++] = b;
        else wlen = 0;
    };
    for (size_t i = 0; i < n; ++i) {
        const uint8_t b = bytes[i];
        if (!plen) {
            start(b);
        } else if (valid_cont(pend, plen, b)) {
            pend[plen++] = b;
            if (plen == exp_len(pend[0])) {
                for (int k = 0; k < plen; ++k) push(pend[k]);
                plen = 0;
            }
        } else {
            plen = 0;
            wlen = 0;
            start(b);
        }
    }
    trim_to(win, wlen, kWin);
    return plen == 0 && wlen > 0;
}

/* ================================================================== the hash */
void HashCfg::rows(const int32_t* ids, size_t n, int64_t out[kRows]) const {
    const int64_t pos = (int64_t)n - 1;
    auto comp = [&](int64_t i) -> int32_t {
        const int32_t t = ids[i];
        return (t >= 0 && (size_t)t < token_map.size()) ? token_map[(size_t)t] : -1;
    };
    uint64_t tok[4];
    bool blocked = false;
    for (int s = 0; s < 4; ++s) {
        const int32_t src = pos >= s ? comp(pos - s) : comp(0);
        blocked = blocked || (pos < s) || (src == -1);
        tok[s] = blocked ? (uint64_t)(int64_t)pad : (uint64_t)(int64_t)src;
    }
    uint64_t rolling = tok[0] * mult[0];
    for (int i = 1; i < 4; ++i) {
        rolling ^= tok[i] * mult[i];
        const int64_t sr = (int64_t)rolling;
        const int b0 = (i - 1) * kHeads;
        for (int h = 0; h < kHeads; ++h) {
            const int64_t p = primes[(size_t)(b0 + h)];
            int64_t r = sr % p;
            if (r < 0) r += p;
            out[b0 + h] = r + offsets[(size_t)(b0 + h)];
        }
    }
}

/* ================================================================== the table */
namespace {
constexpr size_t kRec = kRowW + kRowS;   /* 264: a row's codes then its scales */

struct RowCache {
    /* Row id -> record, FIFO eviction. Rows are 264 bytes; 2^17 of them is 34 MiB. */
    std::mutex m;
    size_t cap = 0;
    std::unordered_map<int64_t, size_t> where;   /* row -> slot */
    std::vector<uint8_t> data;
    std::vector<int64_t> owner;                  /* slot -> row (-1 free) */
    size_t next = 0;
    void init(size_t c) {
        cap = c;
        data.assign(c * kRec, 0);
        owner.assign(c, -1);
        where.reserve(c * 2);
    }
    bool get(int64_t r, uint8_t* out) {
        if (!cap) return false;
        auto it = where.find(r);
        if (it == where.end()) return false;
        std::memcpy(out, &data[it->second * kRec], kRec);
        return true;
    }
    void put(int64_t r, const uint8_t* rec) {
        if (!cap || where.count(r)) return;
        const size_t s = next;
        next = (next + 1) % cap;
        if (owner[s] >= 0) where.erase(owner[s]);
        owner[s] = r;
        where[r] = s;
        std::memcpy(&data[s * kRec], rec, kRec);
    }
};
}  /* namespace */

struct Table::Impl {
    uint64_t w_off = 0, s_off = 0;
    size_t align = 4096;
    RowCache cache;
#if defined(_WIN32)
    HANDLE f = INVALID_HANDLE_VALUE;
    HANDLE iocp = nullptr;
#else
    int fd = -1;
#endif
    std::mutex io;   /* one fetch at a time drives the queue */
};

Table::~Table() {
    if (!impl_) return;
#if defined(_WIN32)
    if (impl_->iocp) CloseHandle(impl_->iocp);
    if (impl_->f != INVALID_HANDLE_VALUE) CloseHandle(impl_->f);
#else
    if (impl_->fd >= 0) ::close(impl_->fd);
#endif
    delete impl_;
}

int Table::open(const std::string& path, uint64_t w_off, uint64_t s_off, uint64_t rows,
                size_t cache_rows, std::string* err) {
    impl_ = new Impl();
    impl_->w_off = w_off;
    impl_->s_off = s_off;
    rows_ = rows;
    impl_->cache.init(cache_rows);
#if defined(_WIN32)
    const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wp((size_t)std::max(wn, 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wp.data(), wn);
    impl_->f = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                           nullptr);
    if (impl_->f == INVALID_HANDLE_VALUE) {
        if (err) *err = "cannot open the Engram table " + path + " (error " +
                        std::to_string(GetLastError()) + ")";
        return -1;
    }
    FILE_STORAGE_INFO si{};
    if (GetFileInformationByHandleEx(impl_->f, FileStorageInfo, &si, sizeof si)) {
        const size_t a = std::max<size_t>(si.LogicalBytesPerSector,
                                          si.FileSystemEffectivePhysicalBytesPerSectorForAtomicity);
        impl_->align = std::max<size_t>(512, a);
    }
    impl_->iocp = CreateIoCompletionPort(impl_->f, nullptr, 0, 1);
    if (!impl_->iocp) {
        if (err) *err = "CreateIoCompletionPort failed";
        return -1;
    }
#else
    impl_->fd = ::open(path.c_str(), O_RDONLY);
    if (impl_->fd < 0) {
        if (err) *err = "cannot open the Engram table " + path;
        return -1;
    }
    impl_->align = 1;
#endif
    return 0;
}

namespace {
struct Span {   /* one aligned read: [off, off + len) of the file into buf */
    uint64_t off = 0;
    uint32_t len = 0;
    uint8_t* buf = nullptr;
#if defined(_WIN32)
    OVERLAPPED ov{};
#endif
};
}  /* namespace */

void Table::set_shuffle(uint64_t seed) {
    perm_a_ = perm_b_ = 0;
    if (!seed || rows_ < 2) return;
    uint64_t a = ((0x9E3779B97F4A7C15ull ^ (seed * 0xBF58476D1CE4E5B9ull)) % rows_) | 1;
    while (std::gcd(a, rows_) != 1) a += 2;
    perm_a_ = a % rows_;
    perm_b_ = (seed * 0x632BE59BD9B4E019ull) % rows_;
}

int Table::fetch(const int64_t* ids_in, size_t n, uint8_t* out, std::string* err) {
    if (!impl_) {
        if (err) *err = "the bundle was opened without its table";
        return -1;
    }
    std::vector<int64_t> mapped;
    const int64_t* ids = ids_in;
    if (perm_a_) {
        mapped.resize(n);
        for (size_t i = 0; i < n; ++i)
            mapped[i] = (ids_in[i] < 0 || (uint64_t)ids_in[i] >= rows_)
                            ? ids_in[i]
                            : (int64_t)(((unsigned __int128)(uint64_t)ids_in[i] * perm_a_ + perm_b_) % rows_);
        ids = mapped.data();
    }
    Impl& I = *impl_;
    std::lock_guard<std::mutex> lk(I.io);
    stats.rows += n;
    /* Unique misses. */
    std::vector<int64_t> miss;
    std::vector<int> need(n, 1);
    {
        std::lock_guard<std::mutex> ck(I.cache.m);
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] < 0 || (uint64_t)ids[i] >= rows_) {
                if (err) *err = "row id " + std::to_string(ids[i]) + " outside the table";
                return -1;
            }
            if (I.cache.get(ids[i], out + i * kRec)) {
                need[i] = 0;
                stats.hits++;
            } else {
                miss.push_back(ids[i]);
            }
        }
    }
    if (miss.empty()) return 0;
    std::sort(miss.begin(), miss.end());
    miss.erase(std::unique(miss.begin(), miss.end()), miss.end());

    const auto t0 = std::chrono::steady_clock::now();
    const size_t A = I.align;
    auto aligned = [&](uint64_t off, uint32_t len, Span& s) {
        s.off = off / A * A;
        const uint64_t end = (off + len + A - 1) / A * A;
        s.len = (uint32_t)(end - s.off);
    };
    std::vector<Span> spans(miss.size() * 2);
    size_t total = 0;
    for (size_t k = 0; k < miss.size(); ++k) {
        aligned(I.w_off + (uint64_t)miss[k] * kRowW, kRowW, spans[2 * k]);
        aligned(I.s_off + (uint64_t)miss[k] * kRowS, kRowS, spans[2 * k + 1]);
        total += spans[2 * k].len + spans[2 * k + 1].len;
    }
#if defined(_WIN32)
    uint8_t* pool = (uint8_t*)_aligned_malloc(total + A, A);
#else
    uint8_t* pool = (uint8_t*)std::malloc(total + 1);
#endif
    if (!pool) {
        if (err) *err = "out of memory for row reads";
        return -1;
    }
    {
        size_t at = 0;
        for (Span& s : spans) {
            s.buf = pool + at;
            at += s.len;
        }
    }
    int rc = 0;
#if defined(_WIN32)
    /* Keep up to kQD reads in flight on the completion port. */
    constexpr size_t kQD = 64;
    size_t issued = 0, done = 0;
    auto issue = [&](Span& s) -> bool {
        std::memset(&s.ov, 0, sizeof s.ov);
        s.ov.Offset = (DWORD)(s.off & 0xFFFFFFFFu);
        s.ov.OffsetHigh = (DWORD)(s.off >> 32);
        if (!ReadFile(I.f, s.buf, s.len, nullptr, &s.ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                if (err) *err = "ReadFile failed (error " + std::to_string(e) + ")";
                return false;
            }
        }
        return true;
    };
    while (done < spans.size() && rc == 0) {
        while (issued < spans.size() && issued - done < kQD) {
            if (!issue(spans[issued])) { rc = -1; break; }
            ++issued;
        }
        if (rc) break;
        OVERLAPPED_ENTRY ent[64];
        ULONG got = 0;
        if (!GetQueuedCompletionStatusEx(I.iocp, ent, 64, &got, INFINITE, FALSE)) {
            if (err) *err = "GetQueuedCompletionStatusEx failed";
            rc = -1;
            break;
        }
        for (ULONG k = 0; k < got; ++k) {
            Span* s = reinterpret_cast<Span*>(reinterpret_cast<uint8_t*>(ent[k].lpOverlapped) -
                                              offsetof(Span, ov));
            if (ent[k].dwNumberOfBytesTransferred < s->len &&
                s->off + ent[k].dwNumberOfBytesTransferred < s->off + s->len) {
                /* A short read at the file's end is fine as long as the record lies inside. */
            }
            ++done;
        }
    }
    /* Drain anything still in flight before freeing the buffers. */
    while (done < issued) {
        OVERLAPPED_ENTRY ent[64];
        ULONG got = 0;
        if (!GetQueuedCompletionStatusEx(I.iocp, ent, 64, &got, INFINITE, FALSE)) break;
        done += got;
    }
#else
    for (Span& s : spans) {
        if (::pread(I.fd, s.buf, s.len, (off_t)s.off) < 0) {
            if (err) *err = "pread failed";
            rc = -1;
            break;
        }
    }
#endif
    if (rc == 0) {
        std::unordered_map<int64_t, size_t> at;
        at.reserve(miss.size() * 2);
        std::vector<uint8_t> rec(miss.size() * kRec);
        for (size_t k = 0; k < miss.size(); ++k) {
            const uint64_t wo = I.w_off + (uint64_t)miss[k] * kRowW;
            const uint64_t so = I.s_off + (uint64_t)miss[k] * kRowS;
            std::memcpy(&rec[k * kRec], spans[2 * k].buf + (wo - spans[2 * k].off), kRowW);
            std::memcpy(&rec[k * kRec + kRowW], spans[2 * k + 1].buf + (so - spans[2 * k + 1].off),
                        kRowS);
            at[miss[k]] = k;
        }
        std::lock_guard<std::mutex> ck(I.cache.m);
        for (size_t k = 0; k < miss.size(); ++k) I.cache.put(miss[k], &rec[k * kRec]);
        for (size_t i = 0; i < n; ++i)
            if (need[i]) std::memcpy(out + i * kRec, &rec[at[ids[i]] * kRec], kRec);
        stats.reads += spans.size();
    }
#if defined(_WIN32)
    _aligned_free(pool);
#else
    std::free(pool);
#endif
    stats.read_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - t0).count();
    return rc;
}

/* ================================================================== a small worker pool */
namespace {
class Pool {
public:
    explicit Pool(int n) {
        for (int i = 0; i < n; ++i) th_.emplace_back([this, i] { loop(i); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return (int)th_.size() + 1; }
    /* fn(worker, begin, end) over [0, n) in `size()` contiguous parts; the caller runs part 0. */
    void run(int64_t n, const std::function<void(int, int64_t, int64_t)>& fn) {
        const int P = size();
        if (n < 32 || P == 1) {
            fn(0, 0, n);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = &fn;
            n_ = n;
            pending_ = P - 1;
            ++gen_;
        }
        cv_.notify_all();
        fn(0, 0, n / P);
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [&] { return pending_ == 0; });
        fn_ = nullptr;
    }
private:
    void loop(int i) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(int, int64_t, int64_t)>* fn;
            int64_t n;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                fn = fn_;
                n = n_;
            }
            const int P = size(), w = i + 1;
            (*fn)(w, n * w / P, n * (w + 1) / P);
            {
                std::lock_guard<std::mutex> lk(m_);
                if (--pending_ == 0) done_cv_.notify_one();
            }
        }
    }
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    int pending_ = 0;
    int64_t n_ = 0;
    const std::function<void(int, int64_t, int64_t)>* fn_ = nullptr;
};
}  /* namespace */

/* ================================================================== the bundle */
struct Snap {
    int32_t  pos = -1;
    uint16_t wlen = 0;
    uint8_t  plen = 0;
    uint8_t  pend[4]{};
    uint8_t  win[kWin]{};
};

struct Bundle {
    std::string dir;
    HashCfg hash;
    /* Muse id -> bytes (muse-id2b.bin). */
    std::vector<uint32_t> id_off;
    std::vector<uint8_t>  id_bytes;
    std::shared_ptr<rad::Vocab> vocab;
    std::vector<std::unique_ptr<rad::Tokenizer>> toks;   /* one per worker */
    Table table;
    std::unique_ptr<Pool> pool;
    std::mutex step_mu;                                  /* one rows op at a time */
    /* Snapshots: key (block << 20 | offset). Block-end positions are kept in `ends`, every other
     * position in `recent` with FIFO eviction. */
    std::unordered_map<uint64_t, Snap> ends, recent;
    std::deque<uint64_t> recent_order;
    /* ~330 B an entry: the block ends of 16 sequences of 256K tokens at block size 16. */
    size_t recent_cap = 65536, ends_cap = 1u << 18;
    std::deque<uint64_t> ends_order;
    /* The adapter's norm_e (engram_graft_l1.safetensors in the bundle): the rows op's own copy. */
    std::vector<float> norm_e;
    StepStats total;
    uint64_t steps = 0;
    int stats_every = 0;
    /* Gate statistics (engram_graft_gstat): rows seen, rows with a window, rows whose gate fired
     * (g > 0, among those with a window), the sum of g over the fired. */
    std::atomic<uint64_t> g_rows{0}, g_valid{0}, g_fired{0};
    std::atomic<uint64_t> g_sum_u{0};   /* sum of g, fixed point 1e-9 */
    FILE* dump = nullptr;
    /* EG_GATE_DUMP=<file>: one line a row, the gate value beside its token (engram_graft_gstat,
     * so only with engram-stats on). The rows op queues each step's (seq, pos, tok); the gstat op of
     * the same step takes the oldest. */
    FILE* gdump = nullptr;
    struct GRow { int32_t seq, pos, tok; };
    std::mutex g_mu;
    std::deque<std::vector<GRow>> g_queue;
};

static int read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return -1;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return 0;
}

static std::string join(const std::string& d, const char* f) {
    if (d.empty()) return f;
    const char last = d.back();
    return (last == '/' || last == '\\') ? d + f : d + "/" + f;
}

static int load_id2b(Bundle& b, std::string* err) {
    std::string raw;
    const std::string p = join(b.dir, "muse-id2b.bin");
    if (read_file(p, raw) < 0 || raw.size() < 12 || raw.compare(0, 8, "MID2B001") != 0) {
        if (err) *err = "cannot read " + p + " (MID2B001)";
        return -1;
    }
    uint32_t n;
    std::memcpy(&n, raw.data() + 8, 4);
    const size_t need = 12 + (size_t)(n + 1) * 4;
    if (raw.size() < need) {
        if (err) *err = p + " is truncated";
        return -1;
    }
    b.id_off.resize(n + 1);
    std::memcpy(b.id_off.data(), raw.data() + 12, (size_t)(n + 1) * 4);
    b.id_bytes.assign(raw.begin() + (ptrdiff_t)need, raw.end());
    if (b.id_off.back() != b.id_bytes.size()) {
        if (err) *err = p + ": offsets do not match the byte count";
        return -1;
    }
    return 0;
}

static int load_manifest(Bundle& b, std::string* table_path, std::string* err) {
    std::string text;
    const std::string p = join(b.dir, "engram-L1.json");
    if (read_file(p, text) < 0) {
        if (err) *err = "cannot read " + p;
        return -1;
    }
    try {
        const rad::Json j = rad::Json::parse(text);
        const auto& pr = j["primes"];
        const auto& mu = j["multipliers"];
        if (pr.size() < (size_t)kRows || mu.size() < 4) throw std::runtime_error("primes/multipliers");
        int64_t run = 0;
        for (int i = 0; i < kRows; ++i) {
            b.hash.primes[(size_t)i] = pr[(size_t)i].get<int64_t>();
            b.hash.offsets[(size_t)i] = run;
            run += b.hash.primes[(size_t)i];
        }
        for (int i = 0; i < 4; ++i) b.hash.mult[(size_t)i] = (uint64_t)mu[(size_t)i].get<int64_t>();
        b.hash.pad = (int32_t)j["pad_id"].get<int64_t>();
        const auto& tm = j["token_map"];
        b.hash.token_map.resize(tm.size());
        for (size_t i = 0; i < tm.size(); ++i) b.hash.token_map[i] = (int32_t)tm[i].get<int64_t>();
        if (j.contains("tables_in_place")) *table_path = j["tables_in_place"]["1"]["path"].get<std::string>();
    } catch (const std::exception& e) {
        if (err) *err = p + ": " + e.what();
        return -1;
    }
    return 0;
}

/* The safetensors header of the table file: the two tensors' absolute offsets and the rows. */
static int table_header(const std::string& path, uint64_t* w_off, uint64_t* s_off, uint64_t* rows,
                        std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open " + path;
        return -1;
    }
    uint64_t hl = 0;
    f.read((char*)&hl, 8);
    if (!f || hl == 0 || hl > (256u << 20)) {
        if (err) *err = path + ": not a safetensors file";
        return -1;
    }
    std::string h(hl, '\0');
    f.read(h.data(), (std::streamsize)hl);
    try {
        const rad::Json j = rad::Json::parse(h);
        const auto& w = j["layers.1.engram.embed.weight"];
        const auto& s = j["layers.1.engram.embed.scale"];
        if (w["dtype"].get<std::string>() != "F8_E4M3") throw std::runtime_error("weight dtype");
        const std::string sd = s["dtype"].get<std::string>();
        if (sd != "F8_E8M0" && sd != "U8") throw std::runtime_error("scale dtype");
        if (w["shape"][1].get<int64_t>() != kRowW || s["shape"][1].get<int64_t>() != kRowS)
            throw std::runtime_error("row width");
        *rows = (uint64_t)w["shape"][0].get<int64_t>();
        if ((uint64_t)s["shape"][0].get<int64_t>() != *rows) throw std::runtime_error("row count");
        *w_off = 8 + hl + (uint64_t)w["data_offsets"][0].get<int64_t>();
        *s_off = 8 + hl + (uint64_t)s["data_offsets"][0].get<int64_t>();
    } catch (const std::exception& e) {
        if (err) *err = path + ": " + e.what();
        return -1;
    }
    return 0;
}

/* engram_graft.l1.norm_e, F32 [kDe], from the adapter tensors in the bundle (ref/build_sidecar.py). */
static int load_norm_e(Bundle& b, std::string* err) {
    const std::string p = join(b.dir, "engram_graft_l1.safetensors");
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open " + p;
        return -1;
    }
    uint64_t hl = 0;
    f.read((char*)&hl, 8);
    if (!f || hl == 0 || hl > (16u << 20)) {
        if (err) *err = p + ": not a safetensors file";
        return -1;
    }
    std::string h(hl, '\0');
    f.read(h.data(), (std::streamsize)hl);
    try {
        const rad::Json j = rad::Json::parse(h);
        const auto& t = j["engram_graft.l1.norm_e"];
        if (t["dtype"].get<std::string>() != "F32" || t["shape"].size() != 1 ||
            t["shape"][0].get<int64_t>() != kDe)
            throw std::runtime_error("engram_graft.l1.norm_e is not F32 [6144]");
        const uint64_t off = 8 + hl + (uint64_t)t["data_offsets"][0].get<int64_t>();
        b.norm_e.resize(kDe);
        f.seekg((std::streamoff)off);
        if (!f.read((char*)b.norm_e.data(), (std::streamsize)(kDe * sizeof(float))))
            throw std::runtime_error("short read");
    } catch (const std::exception& e) {
        if (err) *err = p + ": " + e.what();
        return -1;
    }
    return 0;
}

std::shared_ptr<Bundle> bundle_open(const std::string& dir, std::string* err, bool need_table) {
    static std::mutex mu;
    static std::map<std::string, std::weak_ptr<Bundle>> open;
    std::lock_guard<std::mutex> lk(mu);
    const std::string key = need_table ? dir : dir + "|no-table";
    if (auto p = open[key].lock()) return p;

    auto b = std::make_shared<Bundle>();
    b->dir = dir;
    std::string table_path;
    if (load_manifest(*b, &table_path, err) < 0 || load_id2b(*b, err) < 0) return nullptr;
    if (need_table && load_norm_e(*b, err) < 0) return nullptr;
    size_t cache_rows = 1u << 17;
    uint64_t rows = 0;
    if (need_table) {
    /* A table beside the manifest wins over the path the manifest recorded. */
    for (const char* f : { "model-00047-of-00048.safetensors", "engram-L1.safetensors" }) {
        std::ifstream t(join(dir, f), std::ios::binary);
        if (t) {
            table_path = join(dir, f);
            break;
        }
    }
    if (const char* e = std::getenv("EG_TABLE")) table_path = e;
    uint64_t w_off = 0, s_off = 0;
    if (table_path.empty() || table_header(table_path, &w_off, &s_off, &rows, err) < 0) {
        if (err && err->empty()) *err = "no Engram table found for " + dir;
        return nullptr;
    }
    int64_t want = 0;
    for (int64_t p : b->hash.primes) want += p;
    if ((int64_t)rows != want) {
        if (err) *err = table_path + ": " + std::to_string(rows) + " rows, the manifest's primes sum to " +
                        std::to_string(want);
        return nullptr;
    }
    if (const char* e = std::getenv("EG_CACHE_ROWS")) cache_rows = (size_t)std::strtoull(e, nullptr, 10);
    if (b->table.open(table_path, w_off, s_off, rows, cache_rows, err) < 0) return nullptr;
    } else {
        table_path = "(none)";
        cache_rows = 0;
    }

    rad::VocabBuild vb;
    const std::string tp = join(dir, "tokenizer.json");
    if (rad::parse_tokenizer_json(tp.c_str(), vb) < 0) {
        if (err) *err = "cannot load the donor tokenizer " + tp;
        return nullptr;
    }
    b->vocab = std::make_shared<rad::Vocab>();
    if (b->vocab->load(std::move(vb)) < 0) {
        if (err) *err = "the donor tokenizer did not load";
        return nullptr;
    }
    int nthreads = (int)std::min<unsigned>(8, std::max(1u, std::thread::hardware_concurrency() / 2));
    if (const char* e = std::getenv("EG_THREADS")) nthreads = std::max(1, std::atoi(e));
    b->pool = std::make_unique<Pool>(nthreads - 1);
    for (int i = 0; i < b->pool->size(); ++i) {
        auto t = std::make_unique<rad::Tokenizer>();
        if (t->init(b->vocab) < 0) {
            if (err) *err = "the donor tokenizer did not initialise";
            return nullptr;
        }
        t->set_segment_cache(false);
        b->toks.push_back(std::move(t));
    }
    if (const char* e = std::getenv("EG_STATS")) b->stats_every = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("EG_DUMP")) b->dump = std::fopen(e, "ab");
    if (const char* e = std::getenv("EG_GATE_DUMP")) {
        b->gdump = std::fopen(e, "ab");
        if (b->gdump) logf(2, "EG_GATE_DUMP=%s: a line a token (seq pos tok valid g token-bytes-hex) when engram-stats is on", e);
        else logf(1, "EG_GATE_DUMP=%s: cannot open it; no gate dump", e);
    }
    if (const char* e = std::getenv("EG_SHUFFLE")) {
        b->table.set_shuffle(std::strtoull(e, nullptr, 10));
        if (b->table.shuffle_a())
            logf(1, "EG_SHUFFLE=%s: CONTROL RUN, every row is read from a permuted row id (r * %llu + b) "
                    "mod rows; the graft sees real rows that are not its windows'", e,
                 (unsigned long long)b->table.shuffle_a());
    }
    logf(2, "bundle %s: table %s (%llu rows), %zu donor ids mapped, %zu Muse ids, %d threads, "
            "%zu cached rows",
         dir.c_str(), table_path.c_str(), (unsigned long long)rows, b->hash.token_map.size(),
         b->id_off.size() - 1, b->pool->size(), cache_rows);
    open[key] = b;
    return b;
}

const HashCfg& bundle_hash(const Bundle& b) { return b.hash; }
Table* bundle_table(Bundle& b) { return &b.table; }

bool bundle_token_bytes(const Bundle& b, int32_t tok, const uint8_t** p, size_t* n) {
    if (tok < 0 || (size_t)tok + 1 >= b.id_off.size()) return false;
    const uint32_t a = b.id_off[(size_t)tok], e = b.id_off[(size_t)tok + 1];
    if (e <= a) return false;
    *p = b.id_bytes.data() + a;
    *n = e - a;
    return true;
}

int bundle_window_ids(Bundle& b, std::string_view window, std::vector<int32_t>& ids) {
    ids.clear();
    return b.toks[0]->encode(window, ids, /*add_special=*/false, /*parse_special=*/true);
}

void bundle_print_stats(Bundle& b, const char* why) {
    const StepStats& t = b.total;
    const TableStats& s = b.table.stats;
    const double rows = (double)s.rows.load();
    logf(2, "%s: %llu steps, %llu tokens, %llu windows (%.1f%%), sequences: %llu fresh, "
            "%llu restored, %llu cold; rows %.0f, cache hits %.1f%%, %llu reads, read %.1f ms",
                 why, (unsigned long long)b.steps, (unsigned long long)t.tokens,
                 (unsigned long long)t.windows, t.tokens ? 100.0 * t.windows / t.tokens : 0.0,
                 (unsigned long long)t.fresh, (unsigned long long)t.restored,
                 (unsigned long long)t.cold, rows, rows ? 100.0 * s.hits.load() / rows : 0.0,
                 (unsigned long long)s.reads.load(), s.read_ns.load() / 1e6);
    if (const uint64_t gr = b.g_rows.load()) {
        const uint64_t gv = b.g_valid.load(), gf = b.g_fired.load();
        logf(2, "%s: gate: %llu rows, %llu with a window, fired on %llu (%.2f%% of rows with a window, "
                "%.2f%% of all rows), mean g when fired %.4f",
             why, (unsigned long long)gr, (unsigned long long)gv, (unsigned long long)gf,
             gv ? 100.0 * gf / gv : 0.0, 100.0 * gf / gr, gf ? b.g_sum_u.load() * 1e-9 / gf : 0.0);
    }
}

void bundle_gate_stats(Bundle& b, const int32_t* valid, const float* g, int64_t M) {
    if (b.gdump) {
        std::vector<Bundle::GRow> rows;
        {
            std::lock_guard<std::mutex> lk(b.g_mu);
            if (!b.g_queue.empty()) {
                rows = std::move(b.g_queue.front());
                b.g_queue.pop_front();
            }
        }
        if ((int64_t)rows.size() != M) {
            std::fprintf(b.gdump, "# step of %lld rows without its rows-op record (%zu queued)\n", (long long)M,
                         rows.size());
            std::lock_guard<std::mutex> lk(b.g_mu);
            b.g_queue.clear();
        } else {
            for (int64_t r = 0; r < M; ++r) {
                const Bundle::GRow& w = rows[(size_t)r];
                std::fprintf(b.gdump, "%d %d %d %d %.6g ", w.seq, w.pos, w.tok, valid[r] ? 1 : 0, (double)g[r]);
                if (w.tok >= 0 && (size_t)w.tok + 1 < b.id_off.size())
                    for (uint32_t i = b.id_off[(size_t)w.tok]; i < b.id_off[(size_t)w.tok + 1]; ++i)
                        std::fprintf(b.gdump, "%02x", b.id_bytes[i]);
                std::fputc('\n', b.gdump);
            }
        }
        std::fflush(b.gdump);
    }
    uint64_t v = 0, f = 0;
    double sum = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        if (!valid[r]) continue;
        ++v;
        if (g[r] > 0.0f) {
            ++f;
            sum += g[r];
        }
    }
    b.g_rows += (uint64_t)M;
    b.g_valid += v;
    b.g_fired += f;
    b.g_sum_u += (uint64_t)std::llround(sum * 1e9);
}

static uint64_t snap_key(int32_t block, int64_t off) {
    return ((uint64_t)(uint32_t)block << 20) | (uint64_t)off;
}

int bundle_rows(Bundle& b, const int32_t* meta, int64_t M, int64_t block_size, const float* norm_e,
                double eps, uint16_t* y, StepStats* st, std::string* err, int64_t* rid_out) {
    std::lock_guard<std::mutex> lk(b.step_mu);
    if (!norm_e) norm_e = b.norm_e.empty() ? nullptr : b.norm_e.data();
    if (y && !norm_e) {
        if (err) *err = "no norm_e (the bundle's engram_graft_l1.safetensors)";
        return -1;
    }
    if (block_size <= 0 || block_size >= (1 << 20)) {
        if (err) *err = "block_size out of range";
        return -1;
    }
    StepStats loc;
    /* Phase 1, sequential: the bridge over the step's rows, windows out. */
    std::vector<std::string> win((size_t)M);
    std::vector<uint8_t> valid((size_t)M, 0);
    Bridge br;
    int32_t cur_seq = INT32_MIN;
    for (int64_t r = 0; r < M; ++r) {
        const int32_t* mr = meta + r * kMetaCols;
        const int32_t tok = mr[0], pos = mr[1], sidx = mr[2], blk = mr[3], blkprev = mr[4];
        if (sidx != cur_seq) {
            cur_seq = sidx;
            br.reset();
            if (pos <= 0) {
                loc.fresh++;
            } else {
                const uint64_t k = snap_key(blkprev, (pos - 1) % block_size);
                const bool end = ((pos - 1) % block_size) == block_size - 1;
                auto& map = end ? b.ends : b.recent;
                auto it = map.find(k);
                if (it != map.end() && it->second.pos == pos - 1) {
                    const Snap& s = it->second;
                    br.wlen = s.wlen;
                    br.plen = s.plen;
                    std::memcpy(br.win, s.win, s.wlen);
                    std::memcpy(br.pend, s.pend, 4);
                    loc.restored++;
                } else {
                    loc.cold++;
                }
            }
        }
        const uint8_t* p = nullptr;
        size_t n = 0;
        if (bundle_token_bytes(b, tok, &p, &n) && br.step(p, n)) {
            win[(size_t)r].assign(br.window());
            valid[(size_t)r] = 1;
            loc.windows++;
        }
        loc.tokens++;
        /* The state after this position. */
        const int64_t off = pos % block_size;
        const uint64_t k = snap_key(blk, off);
        const bool end = off == block_size - 1;
        auto& map = end ? b.ends : b.recent;
        auto& order = end ? b.ends_order : b.recent_order;
        const size_t cap = end ? b.ends_cap : b.recent_cap;
        auto ins = map.try_emplace(k);
        if (ins.second) {
            order.push_back(k);
            if (order.size() > cap) {
                map.erase(order.front());
                order.pop_front();
            }
        }
        Snap& s = ins.first->second;
        s.pos = pos;
        s.wlen = br.wlen;
        s.plen = br.plen;
        std::memcpy(s.win, br.win, br.wlen);
        std::memcpy(s.pend, br.pend, 4);
    }

    /* Phase 2, parallel: donor ids and row ids per valid row. */
    std::vector<int64_t> rid((size_t)M * kRows, 0);
    std::atomic<int> bad{0};
    b.pool->run(M, [&](int w, int64_t a, int64_t e) {
        std::vector<int32_t> ids;
        for (int64_t r = a; r < e; ++r) {
            if (!valid[(size_t)r]) continue;
            ids.clear();
            if (b.toks[(size_t)w]->encode(win[(size_t)r], ids, false, true) < 0 || ids.empty()) {
                valid[(size_t)r] = 0;
                bad++;
                continue;
            }
            b.hash.rows(ids.data(), ids.size(), &rid[(size_t)r * kRows]);
        }
    });
    if (bad.load()) logf(1, "%d windows did not tokenize", bad.load());
    if (rid_out)
        for (int64_t r = 0; r < M; ++r)
            for (int k = 0; k < kRows; ++k)
                rid_out[r * kRows + k] = valid[(size_t)r] ? rid[(size_t)r * kRows + k] : -1;

    /* Phase 3: the rows, read once each. */
    std::vector<int64_t> want;
    want.reserve((size_t)M * kRows);
    for (int64_t r = 0; r < M; ++r)
        if (valid[(size_t)r])
            for (int k = 0; k < kRows; ++k) want.push_back(rid[(size_t)r * kRows + k]);
    std::vector<uint8_t> recs(y ? want.size() * kRec : 0);
    if (y && !want.empty() && b.table.fetch(want.data(), want.size(), recs.data(), err) < 0) return -1;

    /* Phase 4, parallel: dequantize, normalize, write y (zeros where invalid). */
    std::vector<int64_t> first((size_t)M, -1);
    {
        int64_t at = 0;
        for (int64_t r = 0; r < M; ++r)
            if (valid[(size_t)r]) {
                first[(size_t)r] = at;
                at += kRows;
            }
    }
    if (y) b.pool->run(M, [&](int, int64_t a, int64_t e) {
        std::vector<float> row(kDe);
        for (int64_t r = a; r < e; ++r) {
            uint16_t* yr = y + r * kDe;
            if (first[(size_t)r] < 0) {
                std::memset(yr, 0, sizeof(uint16_t) * kDe);
                continue;
            }
            for (int k = 0; k < kRows; ++k) {
                const uint8_t* rec = &recs[(size_t)(first[(size_t)r] + k) * kRec];
                dequant_row(rec, rec + kRowW, &row[(size_t)k * kRowW]);
            }
            norm_row_bf16(row.data(), norm_e, eps, yr);
        }
    });

    if (b.dump) {
        for (int64_t r = 0; r < M; ++r) {
            const int32_t* mr = meta + r * kMetaCols;
            std::fprintf(b.dump, "%d %d %d %d", mr[2], mr[1], mr[0], (int)valid[(size_t)r]);
            if (valid[(size_t)r])
                for (int k = 0; k < kRows; ++k) std::fprintf(b.dump, " %lld", (long long)rid[(size_t)r * kRows + k]);
            std::fputc('\n', b.dump);
        }
        std::fflush(b.dump);
    }
    if (b.gdump) {
        std::vector<Bundle::GRow> rows((size_t)M);
        for (int64_t r = 0; r < M; ++r) {
            const int32_t* mr = meta + r * kMetaCols;
            rows[(size_t)r] = { mr[2], mr[1], mr[0] };
        }
        std::lock_guard<std::mutex> lk(b.g_mu);
        if (b.g_queue.size() >= 64) b.g_queue.pop_front();   /* rows without a gstat op (engram-stats off) */
        b.g_queue.push_back(std::move(rows));
    }
    b.steps++;
    b.total.tokens += loc.tokens;
    b.total.windows += loc.windows;
    b.total.cold += loc.cold;
    b.total.restored += loc.restored;
    b.total.fresh += loc.fresh;
    if (st) *st = loc;
    if (b.stats_every && b.steps % (uint64_t)b.stats_every == 0) bundle_print_stats(b, "stats");
    return 0;
}

}  /* namespace eg */
