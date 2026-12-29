// SPDX-License-Identifier: Apache-2.0
/* eg_gate_test -- the device gate (eg_gate.hip) and stage against the Python reference, on the card.
 *
 *   eg_gate_test GATE_DIR        (engram-work/vec/gate, from ref/gen_gate_bin.py)
 *
 * gate: x and vk as the engine hands them (vk's rows zero where there is no window), the real
 * adapter's norms and parameters; the output against Layer1EngramGraftHook's bf16 arithmetic at
 * alpha 1.0 and 0.5, and alpha 0 against the input bit for bit. The sums run in another order than
 * torch's, so a few elements may differ by one bf16 step; the test reports them and fails past
 * one step or past 0.1% of the elements.
 * stage: a small batch of three sequences through the device stage, against a host loop. */
#include <hip/hip_runtime_api.h>

#include "rad_abi.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

extern "C" int eg_launch_gate_dev(const RadArgs* a, RadStream stream);
extern "C" int eg_launch_stage_dev(const RadArgs* a, RadStream stream);

namespace {

int g_fail = 0;

template <class T>
std::vector<T> load(const std::string& p, size_t n) {
    std::vector<T> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f.read((char*)v.data(), (std::streamsize)(n * sizeof(T)))) {
        std::fprintf(stderr, "cannot read %s (%zu values)\n", p.c_str(), n);
        std::exit(2);
    }
    return v;
}

#define HIPCHK(x)                                                                        \
    do {                                                                                 \
        hipError_t e_ = (x);                                                             \
        if (e_ != hipSuccess) {                                                          \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); \
            std::exit(3);                                                                \
        }                                                                                \
    } while (0)

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    HIPCHK(hipMalloc((void**)&d, h.size() * sizeof(T) + 16));
    HIPCHK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}

RadTensor ten(void* p, uint32_t dt, std::initializer_list<int64_t> shape) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int i = 0;
    for (int64_t s : shape) t.shape[i++] = s;
    rad_tensor_pack(&t);
    return t;
}

/* One run of the gate at `alpha`; returns the output and the gates. */
void run_gate(const std::vector<uint16_t>& x, const std::vector<uint16_t>& vk, const std::vector<float>& wh,
              const std::vector<float>& wk, const std::vector<float>& gp, int64_t T, int64_t n, double alpha,
              std::vector<uint16_t>* out, std::vector<float>* gates) {
    uint16_t* dx = dev(x);
    uint16_t* dvk = dev(vk);
    float* dwh = dev(wh);
    float* dwk = dev(wk);
    float* dgp = dev(gp);
    std::vector<float> g0((size_t)T, -1.0f);
    float* dg = dev(g0);
    RadTensor t[6] = {
        ten(dx, RAD_BF16, { T, n }),   ten(dvk, RAD_BF16, { T, 2 * n }), ten(dwh, RAD_F32, { n }),
        ten(dwk, RAD_F32, { n }),      ten(dgp, RAD_F32, { 4 }),         ten(dg, RAD_F32, { T }),
    };
    RadParam p[4] = { RAD_INT("M", T), RAD_INT("n", n), RAD_F64("alpha", alpha), RAD_F64("eps", 1e-5) };
    RadArgs a{};
    a.t = t;
    a.n_t = 6;
    a.p = p;
    a.n_p = 4;
    const int rc = eg_launch_gate_dev(&a, nullptr);
    if (rc != RAD_OK) {
        std::fprintf(stderr, "gate launch: %d\n", rc);
        std::exit(4);
    }
    HIPCHK(hipDeviceSynchronize());
    out->resize(x.size());
    gates->resize((size_t)T);
    HIPCHK(hipMemcpy(out->data(), dx, x.size() * 2, hipMemcpyDeviceToHost));
    HIPCHK(hipMemcpy(gates->data(), dg, (size_t)T * 4, hipMemcpyDeviceToHost));
    for (void* q : { (void*)dx, (void*)dvk, (void*)dwh, (void*)dwk, (void*)dgp, (void*)dg }) (void)hipFree(q);
}

/* bf16 steps between two finite values of one sign (or across zero, counted through it). */
int64_t ulps(uint16_t a, uint16_t b) {
    auto key = [](uint16_t v) -> int64_t { return (v & 0x8000) ? -(int64_t)(v & 0x7FFF) : (int64_t)v; };
    const int64_t d = key(a) - key(b);
    return d < 0 ? -d : d;
}

void test_gate(const std::string& dir) {
    int64_t T = 0, n = 0;
    {
        std::ifstream m(dir + "/meta.txt");
        std::string k;
        while (m >> k) {
            if (k == "T") m >> T;
            else if (k == "n") m >> n;
        }
    }
    if (T <= 0 || n <= 0) {
        std::fprintf(stderr, "%s/meta.txt: no T / n\n", dir.c_str());
        std::exit(2);
    }
    const auto x = load<uint16_t>(dir + "/x.bin", (size_t)(T * n));
    const auto vk = load<uint16_t>(dir + "/vk.bin", (size_t)(T * 2 * n));
    const auto wh = load<float>(dir + "/w_h.bin", (size_t)n);
    const auto wk = load<float>(dir + "/w_k.bin", (size_t)n);
    const auto gp = load<float>(dir + "/gp.bin", 4);
    const auto valid = load<int32_t>(dir + "/valid.bin", (size_t)T);

    std::vector<uint16_t> out;
    std::vector<float> gates;
    run_gate(x, vk, wh, wk, gp, T, n, 0.0, &out, &gates);
    const bool same0 = std::memcmp(out.data(), x.data(), x.size() * 2) == 0;
    if (!same0) ++g_fail;
    std::printf("gate alpha 0: output %s the input\n", same0 ? "is bit-identical to" : "DIFFERS from");

    for (int a10 : { 10, 5 }) {
        const auto want = load<uint16_t>(dir + "/out_a" + std::to_string(a10) + ".bin", (size_t)(T * n));
        const auto gw = load<float>(dir + "/g_a" + std::to_string(a10) + ".bin", (size_t)T);
        run_gate(x, vk, wh, wk, gp, T, n, a10 / 10.0, &out, &gates);
        int64_t diff = 0, maxu = 0, changed = 0, fired = 0;
        double gmax = 0.0;
        for (int64_t i = 0; i < T * n; ++i) {
            if (out[(size_t)i] != x[(size_t)i]) ++changed;
            if (out[(size_t)i] != want[(size_t)i]) {
                ++diff;
                maxu = std::max<int64_t>(maxu, ulps(out[(size_t)i], want[(size_t)i]));
            }
        }
        for (int64_t r = 0; r < T; ++r) {
            if (!valid[(size_t)r]) continue;
            gmax = std::max(gmax, (double)std::fabs(gates[(size_t)r] - gw[(size_t)r]));
            if (gw[(size_t)r] > 0) ++fired;
        }
        const bool ok = maxu <= 1 && diff * 1000 <= T * n;
        if (!ok) ++g_fail;
        std::printf("gate alpha %.1f: %lld of %lld elements changed, %lld differ from the reference "
                    "(max %lld bf16 step), gate |diff| max %.3g over %lld valid rows (%lld fired): %s\n",
                    a10 / 10.0, (long long)changed, (long long)(T * n), (long long)diff, (long long)maxu, gmax,
                    (long long)std::count(valid.begin(), valid.end(), 1), (long long)fired,
                    ok ? "ok" : "FAIL");
    }
}

void test_stage() {
    /* Three sequences: 5 rows at 37.., 1 row at 0, 7 rows at 15.. ; block size 16, pitch 4. */
    const std::vector<int32_t> cu = { 0, 5, 6, 13 };
    std::vector<int32_t> pos, tok;
    for (int i = 0; i < 5; ++i) pos.push_back(37 + i);
    pos.push_back(0);
    for (int i = 0; i < 7; ++i) pos.push_back(15 + i);
    for (int i = 0; i < 13; ++i) tok.push_back(1000 + i);
    std::vector<int32_t> bt = { 9, 3, 7, 1,  4, -1, -1, -1,  11, 12, -1, -1 };
    const int64_t M = 13, bs = 16;
    int32_t* dtok = dev(tok);
    int32_t* dpos = dev(pos);
    int32_t* dcu = dev(cu);
    int32_t* dbt = dev(bt);
    int32_t* meta = nullptr;
    HIPCHK(hipHostMalloc((void**)&meta, M * 5 * 4, hipHostMallocMapped));
    std::memset(meta, 0xFF, M * 5 * 4);
    RadTensor t[5] = { ten(dtok, RAD_I32, { M }), ten(dpos, RAD_I32, { M }), ten(dcu, RAD_I32, { 4 }),
                       ten(dbt, RAD_I32, { 3, 4 }), ten(meta, RAD_I32, { M, 5 }) };
    RadParam p[2] = { RAD_INT("M", M), RAD_INT("block_size", bs) };
    RadArgs a{};
    a.t = t;
    a.n_t = 5;
    a.p = p;
    a.n_p = 2;
    const int rc = eg_launch_stage_dev(&a, nullptr);
    HIPCHK(hipDeviceSynchronize());
    int bad = rc != RAD_OK;
    for (int64_t r = 0; r < M; ++r) {
        const int s = r < 5 ? 0 : (r < 6 ? 1 : 2);
        const int q = pos[(size_t)r];
        const int want[5] = { tok[(size_t)r], q, s, bt[(size_t)(s * 4 + q / bs)],
                              q > 0 ? bt[(size_t)(s * 4 + (q - 1) / bs)] : -1 };
        for (int k = 0; k < 5; ++k)
            if (meta[r * 5 + k] != want[k]) {
                if (bad < 5) std::fprintf(stderr, "stage row %lld col %d: %d, want %d\n", (long long)r, k,
                                          meta[r * 5 + k], want[k]);
                ++bad;
            }
    }
    if (bad) ++g_fail;
    std::printf("stage: %lld rows into mapped host memory: %s\n", (long long)M, bad ? "FAIL" : "ok");
    (void)hipHostFree(meta);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: eg_gate_test GATE_DIR\n");
        return 2;
    }
    hipDeviceProp_t pr{};
    HIPCHK(hipGetDeviceProperties(&pr, 0));
    std::printf("device: %s (%s)\n", pr.name, pr.gcnArchName);
    test_gate(argv[1]);
    test_stage();
    std::printf("%s\n", g_fail ? "FAILED" : "PASSED");
    return g_fail ? 1 : 0;
}
