// SPDX-License-Identifier: Apache-2.0
/* eg_plugin.cpp -- the engram_graft kernel plugin: three ops, their rows and the exports.
 *
 * The graft (eg_core.h) runs between Muse's layer 0 and layer 1 when the architecture is given a
 * bundle (museglimmer_ktq's `engram-graft` option). The architecture issues, per step:
 *
 *   engram_graft_stage  device  the step's token ids, positions, sequence index and the KV blocks of
 *                               each position and the one before, into a host-domain i32 [M, 5]
 *   engram_graft_rows   host    bridge, donor tokenizer, hash, table rows, dequant, RMSNorm * norm_e
 *                               into a host-domain bf16 [M, 6144] (zeros where there is no window).
 *                               Its one weight (an anchor it does not read, see kRowsO) has no
 *                               device kernel, so the planner keeps it on the host and the op runs
 *                               there (core/runtime/ctx.cpp, "execution site follows the weights").
 *   cast, gemm_nt       device  stock ops: the rows onto the card, then v|k = rows . [w_val; w_key]^T
 *   engram_graft_gate   device  the gate on the residual (eg_gate.hip)
 *   engram_graft_gstat  host    opt-in gate statistics (rows with a window, rows whose gate fired)
 *
 * The stage and gate ops have host twins, marked reference rows (rad_kernel_reference), as the
 * oracle for their device rows. The rows and gstat ops' host rows are production kernels, not
 * references: there is no device form. */
#include "eg_core.h"

#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef EG_BUILD_TARGET
#define EG_BUILD_TARGET "host"
#endif

#ifdef EG_WITH_DEVICE
extern "C" int eg_launch_stage_dev(const RadArgs* a, RadStream stream);
extern "C" int eg_launch_gate_dev(const RadArgs* a, RadStream stream);
#endif

namespace {

/* ================================================================== schemas */
#define PI(k)  { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define PIO(k) { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define PF(k)  { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define PS(k)  { (k), RAD_P_STR, RAD_REQUIRED, 0 }

const RadParamSpec kStageP[] = { PI("M"), PIO("block_size") };
const RadOperandSpec kStageO[] = {
    { "token_ids",   RAD_OPD_IN,  0 },
    { "positions",   RAD_OPD_IN,  0 },
    { "cu_seqlens",  RAD_OPD_IN,  0 },
    { "block_table", RAD_OPD_IN,  1 },
    { "meta",        RAD_OPD_OUT, 0 },
};

const RadParamSpec kRowsP[] = { PI("M"), PI("n"), PI("block_size"), PF("eps"), PS("bundle") };
/* `anchor` is a host-placed weight the op does not read. It is there for placement: the engine runs an
 * op on the host when every weight it names is on the host (core/runtime/ctx.cpp) and puts a weight no
 * device kernel reads on the host (core/place/planner.cpp, pin_mapped); an op with no weights stays on
 * the device, and a plugin has no other way to ask for the host. A weight-sidecar entry cannot be that
 * weight (core/engine_load.cpp: a sidecar's weight is loaded into a pool, never read in place), so the
 * architecture passes a view of a small tensor of its own container. norm_e comes from the bundle. */
const RadOperandSpec kRowsO[] = {
    { "meta",   RAD_OPD_IN,     0 },
    { "anchor", RAD_OPD_WEIGHT, 0 },
    { "y",      RAD_OPD_OUT,    0 },
    { "valid",  RAD_OPD_OUT,    1 },
};

/* Gate statistics, opt-in (museglimmer_ktq's engram-stats): counts, for the bundle's stats lines,
 * the rows with a window and those whose gate fired. Host; `anchor` as for the rows op. */
const RadParamSpec kGstatP[] = { PI("M"), PS("bundle") };
const RadOperandSpec kGstatO[] = {
    { "valid",  RAD_OPD_IN,     0 },
    { "gates",  RAD_OPD_IN,     0 },
    { "anchor", RAD_OPD_WEIGHT, 0 },
};

const RadParamSpec kGateP[] = { PI("M"), PI("n"), PF("alpha"), PF("eps") };
const RadOperandSpec kGateO[] = {
    { "x",           RAD_OPD_INOUT,  0 },
    { "vk",          RAD_OPD_IN,     0 },
    { "norm_h",      RAD_OPD_WEIGHT, 0 },
    { "norm_k",      RAD_OPD_WEIGHT, 0 },
    { "gate_params", RAD_OPD_WEIGHT, 0 },
    { "gates",       RAD_OPD_OUT,    1 },
};
#undef PI
#undef PIO
#undef PF
#undef PS

const RadOpSchema kSchemas[] = {
    { "engram_graft_stage", kStageP, 2, kStageO, 5,
      "The Engram graft's per-row step metadata into a host-domain buffer: meta [M, 5] i32 = "
      "{ token id, position, sequence index (from cu_seqlens), the physical block of the position "
      "and of the position before in `block_table` ([n_seq, pitch], block_size positions a block; "
      "-1 without it) }." },
    { "engram_graft_rows", kRowsP, 5, kRowsO, 4,
      "The Engram graft's memory rows for each step row (DeepSeek-V4.1 Layer-1 Engram through a "
      "causal 256-byte UTF-8 bridge, nxtlvltech's Muse-Glimmer-1.5-Engram-L1-Graft-V3): y [M, n] "
      "bf16 = RMSNorm(e, eps) * norm_e of the 24 gathered rows, zeros for a row with no window. "
      "`bundle` is the directory holding engram-L1.json, the donor tokenizer.json, muse-id2b.bin, "
      "engram_graft_l1.safetensors (norm_e) and the table. `anchor` is any host-placed weight; it "
      "is not read. valid, if passed, i32 [M] receives 1 for a row with a window, else 0. Host "
      "only; state carries across steps keyed by KV block." },
    { "engram_graft_gate", kGateP, 4, kGateO, 6,
      "The Engram graft's gate on the residual x [M, n] bf16, in place: v = vk[:, :n], "
      "k = vk[:, n:], z = <RMSNorm(x) * norm_h, RMSNorm(k) * norm_k> / sqrt(n) + bias, "
      "g = max(sigmoid(z) - tau, 0), x += bf16(alpha * gamma * g) * v. gate_params f32 [4] = "
      "{ bias, gamma, tau, 0 }; gates, if passed, f32 [M] receives g." },
    { "engram_graft_gstat", kGstatP, 2, kGstatO, 3,
      "The Engram graft's gate statistics: of the step's rows, those with a window (valid [M] i32 "
      "from engram_graft_rows) and those whose gate fired (gates [M] f32 from engram_graft_gate, "
      "g > 0), added to the bundle's stats lines. `anchor` is any host-placed weight, not read." },
};
constexpr int kNSchemas = (int)(sizeof kSchemas / sizeof kSchemas[0]);

const RadConstraint kStageC[] = { RAD_CGE("M", 1) };
const RadConstraint kRowsC[]  = { RAD_CGE("M", 1), RAD_CEQ("n", eg::kDe), RAD_CGE("block_size", 1) };
const RadConstraint kGateC[]  = { RAD_CGE("M", 1), RAD_CGE("n", 1) };
const RadConstraint kGstatC[] = { RAD_CGE("M", 1) };

/* ================================================================== host rows */
int64_t rows_of(const RadTensor* t) { return t && t->rank >= 1 ? t->shape[0] : 0; }

/* engram_graft_stage, host: the same arrays read as host memory. A reference row. */
int stage_host(const RadArgs* a, RadStream) {
    const RadTensor* tok = rad_arg_in(a, 0);
    const RadTensor* pos = rad_arg_in(a, 1);
    const RadTensor* cu = rad_arg_in(a, 2);
    const RadTensor* bt = rad_arg_in(a, 3);
    const RadTensor* meta = rad_arg_in(a, 4);
    if (!tok || !pos || !cu || !meta) return RAD_E_INVAL;
    const int64_t M = rows_of(meta), S = rows_of(cu) - 1;
    if (M <= 0) return RAD_OK;
    if (S < 1) return RAD_E_SHAPE;
    const int64_t bs = rad_args_geti_or(a, "block_size", 0);
    const int64_t pitch = bt && bt->rank == 2 ? bt->shape[1] : 0;
    const int32_t* t = (const int32_t*)tok->data;
    const int32_t* p = (const int32_t*)pos->data;
    const int32_t* c = (const int32_t*)cu->data;
    const int32_t* b = bt ? (const int32_t*)bt->data : nullptr;
    int32_t* m = (int32_t*)meta->data;
    int64_t s = 0;
    for (int64_t r = 0; r < M; ++r) {
        while (s + 1 < S && c[s + 1] <= r) ++s;
        const int32_t q = p[r];
        int32_t blk = -1, prev = -1;
        if (b && bs > 0) {
            if (q / bs < pitch) blk = b[s * pitch + q / bs];
            if (q > 0 && (q - 1) / bs < pitch) prev = b[s * pitch + (q - 1) / bs];
        }
        int32_t* o = m + r * eg::kMetaCols;
        o[0] = t[r];
        o[1] = q;
        o[2] = (int32_t)s;
        o[3] = blk;
        o[4] = prev;
    }
    return RAD_OK;
}

/* engram_graft_gate, host: the device kernel's arithmetic, sequential sums. A reference row. */
int gate_host(const RadArgs* a, RadStream) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* vk = rad_arg_in(a, 1);
    const RadTensor* wh = rad_arg_in(a, 2);
    const RadTensor* wk = rad_arg_in(a, 3);
    const RadTensor* gp = rad_arg_in(a, 4);
    const RadTensor* gates = rad_arg_in(a, 5);
    if (!x || !vk || !wh || !wk || !gp) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", 0);
    const int64_t M = rows_of(x);
    if (M <= 0) return RAD_OK;
    if (n <= 0 || x->rank != 2 || vk->rank != 2 || x->shape[1] != n || vk->shape[1] != 2 * n ||
        rows_of(vk) < M)
        return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || vk->dtype != RAD_BF16 || wh->dtype != RAD_F32 ||
        wk->dtype != RAD_F32 || gp->dtype != RAD_F32)
        return RAD_E_DTYPE;
    const float alpha = (float)rad_args_getf_or(a, "alpha", 1.0);
    const float eps = (float)rad_args_getf_or(a, "eps", 1e-5);
    const float* w_h = (const float*)wh->data;
    const float* w_k = (const float*)wk->data;
    const float* g = (const float*)gp->data;
    auto rb = [](float f) { return eg::round_bf16(f); };
    for (int64_t m = 0; m < M; ++m) {
        uint16_t* h = (uint16_t*)x->data + m * x->stride[0];
        const uint16_t* v = (const uint16_t*)vk->data + m * vk->stride[0];
        const uint16_t* k = v + n;
        float sh2 = 0.0f, sk2 = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float hv = eg::bf16_to_f32(h[i]), kv = eg::bf16_to_f32(k[i]);
            sh2 += hv * hv;
            sk2 += kv * kv;
        }
        const float rh = 1.0f / std::sqrt(sh2 / (float)n + eps);
        const float rk = 1.0f / std::sqrt(sk2 / (float)n + eps);
        float dot = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float hn = rb(rb(eg::bf16_to_f32(h[i]) * rh) * rb(w_h[i]));
            const float kn = rb(rb(eg::bf16_to_f32(k[i]) * rk) * rb(w_k[i]));
            dot += hn * kn;
        }
        const float z = dot * (float)(1.0 / std::sqrt((double)n)) + g[0];
        const float sig = 1.0f / (1.0f + std::exp(-z));
        const float gg = std::fmax(sig - g[2], 0.0f);
        const float c = rb(alpha * g[1] * gg);
        if (gates) ((float*)gates->data)[m] = gg;
        if (c == 0.0f) continue;
        for (int64_t i = 0; i < n; ++i) {
            const float add = rb(c * eg::bf16_to_f32(v[i]));
            if (add != 0.0f) h[i] = eg::f32_to_bf16(eg::bf16_to_f32(h[i]) + add);
        }
    }
    return RAD_OK;
}

/* engram_graft_rows: the production host kernel. One bundle a directory, shared by every
 * instance (bands, ranks) in the process. */
struct RowsInst {
    std::shared_ptr<eg::Bundle> b;
};

int rows_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    (void)rank;
    (void)world_size;
    *out = nullptr;
    const char* dir = rad_param_gets(p, n_p, "bundle", nullptr);
    if (!dir || !*dir) {
        eg::logf(0, "engram_graft_rows: no `bundle` directory");
        return RAD_E_INVAL;
    }
    std::string err;
    auto b = eg::bundle_open(dir, &err);
    if (!b) {
        eg::logf(0, "%s", err.c_str());
        return RAD_E_IO;
    }
    *out = new RowsInst{ std::move(b) };
    return RAD_OK;
}

void rows_fini(void* inst) {
    auto* r = (RowsInst*)inst;
    if (!r) return;
    if (r->b.use_count() == 1) eg::bundle_print_stats(*r->b, "closing");
    delete r;
}

int rows_host(const RadArgs* a, RadStream) {
    auto* inst = (RowsInst*)a->instance;
    const RadTensor* meta = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 2);
    const RadTensor* valid = rad_arg_in(a, 3);
    if (!inst || !inst->b || !meta || !y) return RAD_E_INVAL;
    const int64_t M = rows_of(meta);
    if (M <= 0) return RAD_OK;
    if (meta->dtype != RAD_I32 || meta->rank != 2 || meta->shape[1] != eg::kMetaCols ||
        meta->stride[0] != eg::kMetaCols)
        return RAD_E_SHAPE;
    if (y->dtype != RAD_BF16 || y->rank != 2 || y->shape[1] != eg::kDe || rows_of(y) < M ||
        y->stride[0] != eg::kDe)
        return RAD_E_SHAPE;
    const int64_t bs = rad_args_geti_or(a, "block_size", 0);
    const double eps = rad_args_getf_or(a, "eps", 1e-5);
    if (valid && (valid->dtype != RAD_I32 || rows_of(valid) < M)) return RAD_E_SHAPE;
    std::string err;
    eg::StepStats st;
    std::vector<int64_t> rid;
    if (valid) rid.resize((size_t)M * eg::kRows);
    if (eg::bundle_rows(*inst->b, (const int32_t*)meta->data, M, bs, nullptr, eps,
                        (uint16_t*)y->data, &st, &err, valid ? rid.data() : nullptr) < 0) {
        eg::logf(0, "engram_graft_rows: %s", err.c_str());
        return RAD_E_IO;
    }
    if (valid)
        for (int64_t r = 0; r < M; ++r) ((int32_t*)valid->data)[r] = rid[(size_t)r * eg::kRows] >= 0;
    return RAD_OK;
}

/* engram_graft_gstat: the bundle's gate counters. Shares the rows op's bundle (one a directory). */
int gstat_host(const RadArgs* a, RadStream) {
    auto* inst = (RowsInst*)a->instance;
    const RadTensor* valid = rad_arg_in(a, 0);
    const RadTensor* g = rad_arg_in(a, 1);
    if (!inst || !inst->b || !valid || !g) return RAD_E_INVAL;
    const int64_t M = rows_of(valid);
    if (M <= 0) return RAD_OK;
    if (valid->dtype != RAD_I32 || g->dtype != RAD_F32 || rows_of(g) < M) return RAD_E_SHAPE;
    eg::bundle_gate_stats(*inst->b, (const int32_t*)valid->data, (const float*)g->data, M);
    return RAD_OK;
}

/* ================================================================== rows */
RadKernelInfo row(const char* name, const char* op, const char* computes, const char* shape,
                  const char* dtypes, int domain, const RadConstraint* c, int nc, RadLaunchFn launch) {
    RadKernelInfo r{};
    r.name = name;
    r.op = op;
    r.family = "graft";
    r.computes = computes;
    r.shape = shape;
    r.dtypes = dtypes;
    r.domain = domain;
    r.priority = domain == RAD_DOMAIN_DEVICE ? 100 : 0;
    r.constraints = c;
    r.n_constraints = nc;
    r.launch = launch;
    return r;
}

#define NC(c) (int)(sizeof(c) / sizeof((c)[0]))

#ifdef EG_WITH_DEVICE
constexpr int kNDev = 2;
#else
constexpr int kNDev = 0;
#endif
constexpr int kNHost = 4;   /* rows and gstat (production), stage and gate (reference) */

const RadKernelInfo* host_rows() {
    static RadKernelInfo r[kNHost] = {
        row("eg_rows_host", "engram_graft_rows",
            "bridge, donor tokenizer, hash, direct reads of the table rows through a row cache, "
            "dequant and RMSNorm, the rows split over a worker pool",
            "n = 6144", "i32 meta in, bf16 rows out", RAD_DOMAIN_HOST, kRowsC,
            NC(kRowsC), rows_host),
        row("eg_stage_host", "engram_graft_stage", "the stage, sequential", "any",
            "i32 in, i32 out", RAD_DOMAIN_HOST, kStageC, NC(kStageC), stage_host),
        row("eg_gate_host", "engram_graft_gate", "the gate, sequential sums", "any n",
            "bf16 x and vk, f32 norms and params", RAD_DOMAIN_HOST, kGateC, NC(kGateC), gate_host),
        row("eg_gstat_host", "engram_graft_gstat", "two counters and a sum over the step's rows",
            "any", "i32 valid, f32 gates", RAD_DOMAIN_HOST, kGstatC, NC(kGstatC), gstat_host),
    };
    r[0].init = rows_init;
    r[0].fini = rows_fini;
    r[3].init = rows_init;
    r[3].fini = rows_fini;
    return r;
}

#ifdef EG_WITH_DEVICE
const RadKernelInfo* dev_rows() {
    static const RadKernelInfo r[kNDev] = {
        row("eg_stage", "engram_graft_stage",
            "a thread a row: binary search of cu_seqlens, two block-table reads, five stores into "
            "the mapped host arena", "any", "i32 in, i32 out", RAD_DOMAIN_DEVICE, kStageC,
            NC(kStageC), eg_launch_stage_dev),
        row("eg_gate", "engram_graft_gate",
            "a workgroup a row: two sums of squares and the dot of the normalised h and k, the "
            "gate, the scaled v added in place", "any n", "bf16 x and vk, f32 norms and params",
            RAD_DOMAIN_DEVICE, kGateC, NC(kGateC), eg_launch_gate_dev),
    };
    return r;
}
#endif

const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "engram_graft", "0.1.0",
    "The DeepSeek-V4.1 Layer-1 Engram graft for Muse Glimmer 1.5 (nxtlvltech's Graft-V3 adapter): "
    "host memory rows over a causal UTF-8 bridge and the device gate on the layer-1 residual",
    EG_BUILD_TARGET,
};

void host_log_bridge(int level, const char* line);
RadLogFn g_host_log = nullptr;
void host_log_bridge(int level, const char* line) {
    if (g_host_log) g_host_log(level, line);
}

}  /* namespace */

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 0; }

extern "C" void rad_plugin_set_log(RadLogFn log) {
    g_host_log = log;
    eg::set_log(log ? host_log_bridge : nullptr);
}

extern "C" int rad_kernel_schema_count(void) { return kNSchemas; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < kNSchemas ? &kSchemas[i] : nullptr;
}

extern "C" int rad_kernel_count(void) { return kNDev + kNHost; }

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
#ifdef EG_WITH_DEVICE
    if (i >= 0 && i < kNDev) return &dev_rows()[i];
#endif
    i -= kNDev;
    return i >= 0 && i < kNHost ? &host_rows()[i] : nullptr;
}

/* The device rows are production; of the host rows the rows op is production (it has no device
 * form) and the stage and gate twins are their device rows' oracle. */
extern "C" int rad_kernel_reference(int i) {
    if (i < kNDev) return 0;
    const int h = i - kNDev;
    return (h == 0 || h == 3) ? 0 : 1;
}
