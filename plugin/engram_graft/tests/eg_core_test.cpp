// SPDX-License-Identifier: Apache-2.0
/* eg_core_test -- the graft's host half against vectors from the Python reference.
 *
 *   eg_core_test VEC_DIR BUNDLE_DIR [--table]
 *
 * VEC_DIR is engram-work/vec (ref/gen_vectors.py): donor_tok.jsonl, pipeline.jsonl. BUNDLE_DIR holds
 * engram-L1.json, the donor tokenizer.json and muse-id2b.bin; with --table it also holds (or names)
 * the table, and rows.jsonl in VEC_DIR (ref/gen_rows.py) is checked too.
 *
 * 1. numbers: bf16 rounding against rad_plugin.h's, the E4M3 table against rad_fp8e4m3_to_f32
 *    (except the two NaN codes, which the reference reads as 0).
 * 2. donor tokenizer: every text of donor_tok.jsonl to the reference ids.
 * 3. pipeline, one row at a time: id2b, the bridge, the tokenizer and the hash against the
 *    reference hook's windows and row ids at every position (BOS and empty tokens included).
 * 4. pipeline through bundle_rows, as the engine calls it: random chunk sizes, a shuffled block
 *    table, two sequences in one step, and a second sequence that reuses the first one's blocks
 *    (a prefix-cache hit) and starts mid-stream from the restored snapshot.
 * 5. (--table) rows: bundle_rows' bf16 rows against the reference reader's for given windows. */
#include "eg_core.h"

#include "rad_plugin.h"
#include "util/json.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                    \
    do {                                                                 \
        if (!(c)) {                                                      \
            if (g_fail < 40) {                                           \
                std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
                std::fprintf(stderr, __VA_ARGS__);                       \
                std::fputc('\n', stderr);                                \
            }                                                            \
            ++g_fail;                                                    \
        }                                                                \
    } while (0)

std::string hex(std::string_view s) {
    static const char* d = "0123456789abcdef";
    std::string o;
    o.reserve(s.size() * 2);
    for (unsigned char c : s) {
        o += d[c >> 4];
        o += d[c & 15];
    }
    return o;
}

/* Elements of a JSON array, by index (Json::arr() is private). */
template <class F>
void each(const rad::Json& a, F f) {
    for (size_t i = 0; i < a.size(); ++i) f(a[i]);
}

std::vector<rad::Json> read_jsonl(const std::string& path) {
    std::vector<rad::Json> out;
    std::ifstream f(path, std::ios::binary);
    std::string line;
    while (std::getline(f, line))
        if (!line.empty()) out.push_back(rad::Json::parse(line));
    return out;
}

struct Case {
    std::string name;
    int32_t bos = -1;
    std::vector<int32_t> tokens;
    std::vector<std::string> w;                 /* hex, "" for none */
    std::vector<std::vector<int64_t>> r;        /* 24 ids, empty for none */
};

std::vector<Case> load_cases(const std::string& path) {
    std::vector<Case> cs;
    for (const rad::Json& j : read_jsonl(path)) {
        Case c;
        c.name = j["name"].get<std::string>();
        c.bos = (int32_t)j["bos"].get<int64_t>();
        each(j["tokens"], [&](const rad::Json& t) { c.tokens.push_back((int32_t)t.get<int64_t>()); });
        each(j["out"], [&](const rad::Json& o) {
            c.w.push_back(o["w"].is_null() ? std::string() : o["w"].get<std::string>());
            std::vector<int64_t> r;
            if (!o["r"].is_null()) each(o["r"], [&](const rad::Json& x) { r.push_back(x.get<int64_t>()); });
            c.r.push_back(std::move(r));
        });
        cs.push_back(std::move(c));
    }
    return cs;
}

void test_numbers() {
    std::mt19937 rng(7);
    std::uniform_int_distribution<uint32_t> u;
    int bad = 0;
    for (int i = 0; i < 2000000; ++i) {
        uint32_t x = u(rng);
        float f;
        std::memcpy(&f, &x, 4);
        if (eg::f32_to_bf16(f) != rad_f32_to_bf16(f)) ++bad;
    }
    CHECK(bad == 0, "bf16 rounding differs on %d of 2M random floats", bad);
    const float* t = eg::e4m3_table();
    for (int c = 0; c < 256; ++c) {
        const float want = (c & 0x7F) == 0x7F ? 0.0f : rad_fp8e4m3_to_f32((uint8_t)c);
        CHECK(t[c] == want || (t[c] == 0.0f && want == 0.0f), "E4M3 code 0x%02x: %g, want %g", c,
              (double)t[c], (double)want);
    }
    std::printf("numbers: ok\n");
}

void test_donor_tok(eg::Bundle& b, const std::string& vec) {
    const auto rows = read_jsonl(vec + "/donor_tok.jsonl");
    size_t n = 0, bad = 0, ids = 0;
    std::vector<int32_t> got;
    const auto t0 = std::chrono::steady_clock::now();
    for (const rad::Json& j : rows) {
        const std::string t = j["t"].get<std::string>();
        std::vector<int32_t> want;
        each(j["ids"], [&](const rad::Json& x) { want.push_back((int32_t)x.get<int64_t>()); });
        eg::bundle_window_ids(b, t, got);
        ++n;
        ids += want.size();
        if (got != want) {
            ++bad;
            CHECK(false, "donor ids differ for text %zu (%zu vs %zu ids)", n - 1, got.size(), want.size());
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("donor tokenizer: %zu texts, %zu ids, %zu differ, %.3f ms a text\n", n, ids, bad,
                n ? ms / n : 0.0);
}

/* 3: the reference hook's loop, one position at a time. */
void test_pipeline_rows(eg::Bundle& b, const std::vector<Case>& cs) {
    size_t pos = 0, wins = 0, bad_w = 0, bad_r = 0;
    std::vector<int32_t> ids;
    for (const Case& c : cs) {
        eg::Bridge br;
        for (size_t i = 0; i < c.tokens.size(); ++i, ++pos) {
            const uint8_t* p = nullptr;
            size_t n = 0;
            std::string w;
            std::vector<int64_t> r;
            if (eg::bundle_token_bytes(b, c.tokens[i], &p, &n) && br.step(p, n)) {
                w = hex(br.window());
                eg::bundle_window_ids(b, br.window(), ids);
                if (!ids.empty()) {
                    r.resize(eg::kRows);
                    eg::bundle_hash(b).rows(ids.data(), ids.size(), r.data());
                }
                ++wins;
            }
            if (w != c.w[i]) {
                ++bad_w;
                CHECK(false, "%s pos %zu: window %s, want %s", c.name.c_str(), i, w.substr(0, 40).c_str(),
                      c.w[i].substr(0, 40).c_str());
            } else if (r != c.r[i]) {
                ++bad_r;
                CHECK(false, "%s pos %zu: row ids differ", c.name.c_str(), i);
            }
        }
    }
    std::printf("pipeline (per position): %zu cases, %zu positions, %zu windows; %zu windows and %zu row "
                "sets differ\n", cs.size(), pos, wins, bad_w, bad_r);
}

/* 4: through bundle_rows as the engine calls it. */
struct Seq {
    const Case* c;
    std::vector<int32_t> bt;   /* physical block of each logical block */
    size_t done = 0;           /* positions computed */
};

void compare(const Case& c, size_t pos, const int64_t* rid, size_t* bad, const char* what) {
    const std::vector<int64_t>& want = c.r[pos];
    bool ok;
    if (want.empty()) ok = rid[0] == -1;
    else ok = std::equal(want.begin(), want.end(), rid);
    if (!ok) {
        ++*bad;
        CHECK(false, "%s: %s pos %zu: row ids differ (got %lld, want %lld)", what, c.name.c_str(), pos,
              (long long)rid[0], want.empty() ? -1LL : (long long)want[0]);
    }
}

void test_pipeline_steps(eg::Bundle& b, const std::vector<Case>& cs) {
    const int64_t bs = 16;
    std::mt19937 rng(11);
    std::vector<int32_t> free_blocks(200000);
    std::iota(free_blocks.begin(), free_blocks.end(), 0);
    std::shuffle(free_blocks.begin(), free_blocks.end(), rng);
    size_t next_free = 0;
    auto take = [&]() { return free_blocks[next_free++ % free_blocks.size()]; };

    size_t steps = 0, rows = 0, bad = 0, prefix_bad = 0, prefix_rows = 0;
    eg::StepStats tot;
    /* Two sequences at a time, chunks of random sizes, one step carries both. */
    for (size_t ci = 0; ci + 1 < cs.size(); ci += 2) {
        Seq s[2] = { { &cs[ci], {}, 0 }, { &cs[ci + 1], {}, 0 } };
        for (Seq& q : s) {
            const size_t nb = (q.c->tokens.size() + bs - 1) / bs;
            for (size_t k = 0; k < nb; ++k) q.bt.push_back(take());
        }
        for (;;) {
            std::vector<int32_t> meta;
            std::vector<std::pair<int, size_t>> who;
            std::uniform_int_distribution<int> chunk(1, 300);
            for (int si = 0; si < 2; ++si) {
                Seq& q = s[si];
                const size_t left = q.c->tokens.size() - q.done;
                if (!left) continue;
                const size_t n = std::min<size_t>(left, (size_t)chunk(rng));
                for (size_t k = 0; k < n; ++k) {
                    const int32_t p = (int32_t)(q.done + k);
                    meta.insert(meta.end(), { q.c->tokens[(size_t)p], p, si, q.bt[(size_t)(p / bs)],
                                              p > 0 ? q.bt[(size_t)((p - 1) / bs)] : -1 });
                    who.push_back({ si, (size_t)p });
                }
                q.done += n;
            }
            if (who.empty()) break;
            const int64_t M = (int64_t)who.size();
            std::vector<int64_t> rid((size_t)M * eg::kRows);
            std::string err;
            eg::StepStats st;
            const int rc = eg::bundle_rows(b, meta.data(), M, bs, nullptr, 1e-5, nullptr, &st, &err, rid.data());
            CHECK(rc == 0, "bundle_rows: %s", err.c_str());
            tot.restored += st.restored;
            tot.cold += st.cold;
            ++steps;
            rows += (size_t)M;
            for (int64_t r = 0; r < M; ++r)
                compare(*s[who[(size_t)r].first].c, who[(size_t)r].second, &rid[(size_t)r * eg::kRows], &bad,
                        "steps");
        }
        /* A prefix-cache hit: a new sequence holding the first k whole blocks of sequence 0 starts
         * at k * bs, from the snapshot at the end of block k - 1. */
        const Case& c0 = cs[ci];
        const size_t nb = c0.tokens.size() / bs;
        if (nb >= 2) {
            const size_t k = 1 + (size_t)(rng() % (nb - 1));
            std::vector<int32_t> bt(s[0].bt.begin(), s[0].bt.begin() + (ptrdiff_t)k);
            for (size_t q = k * bs; q < c0.tokens.size(); q += bs) bt.push_back(take());
            std::vector<int32_t> meta;
            for (size_t p = k * bs; p < c0.tokens.size(); ++p)
                meta.insert(meta.end(), { c0.tokens[p], (int32_t)p, 0, bt[p / bs], bt[(p - 1) / bs] });
            const int64_t M = (int64_t)(c0.tokens.size() - k * bs);
            std::vector<int64_t> rid((size_t)M * eg::kRows);
            std::string err;
            eg::StepStats st;
            eg::bundle_rows(b, meta.data(), M, bs, nullptr, 1e-5, nullptr, &st, &err, rid.data());
            CHECK(st.restored == 1 && st.cold == 0, "prefix hit: restored %llu cold %llu",
                  (unsigned long long)st.restored, (unsigned long long)st.cold);
            for (int64_t r = 0; r < M; ++r)
                compare(c0, k * bs + (size_t)r, &rid[(size_t)r * eg::kRows], &prefix_bad, "prefix");
            prefix_rows += (size_t)M;
        }
    }
    CHECK(tot.cold == 0, "%llu cold starts in the chunked run", (unsigned long long)tot.cold);
    std::printf("pipeline (bundle_rows): %zu steps, %zu rows, %llu restores, %llu cold, %zu differ; "
                "prefix hits: %zu rows, %zu differ\n", steps, rows, (unsigned long long)tot.restored,
                (unsigned long long)tot.cold, bad, prefix_rows, prefix_bad);
}

/* 5: the rows themselves, with the table. rows.jsonl: {"w": hex window, "y": [6144 bf16 bits]}. */
void test_rows(eg::Bundle& b, const std::string& vec) {
    const auto rows = read_jsonl(vec + "/rows.jsonl");
    std::vector<float> norm_e;
    size_t n = 0, bad = 0, diff_el = 0;
    for (const rad::Json& j : rows) {
        if (j.contains("norm_e")) {
            each(j["norm_e"], [&](const rad::Json& x) { norm_e.push_back((float)x.get<double>()); });
            continue;
        }
        /* The window as one token whose bytes are the window: the bridge passes it through. */
        const std::string h = j["w"].get<std::string>();
        std::string w(h.size() / 2, '\0');
        for (size_t i = 0; i < w.size(); ++i) w[i] = (char)std::stoi(h.substr(2 * i, 2), nullptr, 16);
        std::vector<int32_t> ids;
        eg::bundle_window_ids(b, w, ids);
        int64_t rid[eg::kRows];
        eg::bundle_hash(b).rows(ids.data(), ids.size(), rid);
        std::vector<uint8_t> recs((size_t)eg::kRows * 264);
        std::string err;
        CHECK(eg::bundle_table(b)->fetch(rid, eg::kRows, recs.data(), &err) == 0, "fetch: %s", err.c_str());
        std::vector<float> e(eg::kDe);
        for (int k = 0; k < eg::kRows; ++k)
            eg::dequant_row(&recs[(size_t)k * 264], &recs[(size_t)k * 264 + 256], &e[(size_t)k * 256]);
        std::vector<uint16_t> y(eg::kDe);
        eg::norm_row_bf16(e.data(), norm_e.data(), 1e-5, y.data());
        size_t d = 0;
        const rad::Json& want = j["y"];
        for (int i = 0; i < eg::kDe; ++i)
            if (y[(size_t)i] != (uint16_t)want[(size_t)i].get<int64_t>()) ++d;
        ++n;
        diff_el += d;
        if (d) {
            ++bad;
            CHECK(false, "row %zu: %zu of 6144 elements differ", n - 1, d);
        }
    }
    std::printf("rows (table): %zu windows, %zu differ (%zu elements)\n", n, bad, diff_el);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: eg_core_test VEC_DIR BUNDLE_DIR [--table]\n");
        return 2;
    }
    const std::string vec = argv[1], dir = argv[2];
    const bool table = argc > 3 && std::strcmp(argv[3], "--table") == 0;
    test_numbers();
    std::string err;
    auto b = eg::bundle_open(dir, &err, table);
    if (!b) {
        std::fprintf(stderr, "bundle_open: %s\n", err.c_str());
        return 1;
    }
    test_donor_tok(*b, vec);
    const auto cs = load_cases(vec + "/pipeline.jsonl");
    test_pipeline_rows(*b, cs);
    test_pipeline_steps(*b, cs);
    if (table) test_rows(*b, vec);
    std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
