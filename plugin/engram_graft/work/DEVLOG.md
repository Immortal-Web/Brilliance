# Engram graft devlog

Workspace: Brilliance-src branch `engram-graft` (base 1448c21). Live install `Brilliance/` is never modified.

## 2026-12-29 Phase 0
- Read ENGRAM-GRAFT-BRIEF.md. Created branch engram-graft.
- Toolchain: only VS 2022 BuildTools (MSVC 14.44) present; setup.ps1 needs 14.51+ (VS Build Tools 2026).
  Installing `Microsoft.VisualStudio.BuildTools` 18.13.2 via winget (VCTools workload, Win11 SDK 26100, VC.Llvm.Clang).
  Ran `win\setup.ps1 -GpuTarget gfx1201,gfx1200` concurrently to fetch the pinned archives (log: setup-run1.log).
- Python venv `engram-work\.venv` (py3.12): huggingface_hub 0.8 / tokenizers 1.0.1 / safetensors 0.8 / numpy 2.6 / pytest.
- Data (engram-work\data, outside the repo):
  - adapter repo nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3 @33961ea1: muse_engram_l1_graft_v3.safetensors
    163,656,600 B, sha256 4cd01739...88dad4 VERIFIED (matches brief and SHA256SUMS). engram-ref/*.py match SHA256SUMS.
  - donor deepseek-ai/DeepSeek-V4.1-Flash-1214 @8108c1f4: tokenizer.json (sha256 c90dfa01...476b), config.json,
    tokenizer_config.json. Shard model-00047-of-00048.safetensors 101,535,150,936 B (LFS sha256 d2f2b00b...dc7bf)
    downloading in background to data/donor (log shard-download.log). C: free 701 GB before.
- Adapter facts (header + config.json): gamma F32[1] = 0.40613, gate_bias F32[1] = 0.03641 (SCALARS, not vectors),
  norm_e F32[6144], norm_h/norm_k F32[6656], w_key/w_val BF16[6656,6144]; tau 0.4; config eps 1e-5 (runner hard-codes 1e-5).
- Author's own dev calibration (config.json): gate fires on ~8% of tokens at tau 0.4; dev NLL 2.1726 -> ~2.157
  (about -0.7%). Shuffled-table control: zero activation. So expected effect is small; an NLL A/B is the most sensitive test.
- Reference details (run_engram_pytorch.py) that the C++ must copy exactly:
  - bridge state persists across prefill+decode (reset per prompt only); BOS skipped; tokens absent from id2b skipped
    (window not advanced); id2b built from model.vocab strings through the GPT-2 byte map -> special tokens that are in
    model.vocab become their literal text bytes.
  - window: invalid lead byte or bad continuation clears the whole window; trimmed to 256 B on a code-point boundary;
    no output while a code point is pending.
  - hash: donor-encode the window (add_special_tokens=False), tok[0]=last token ... tok[3]; blocked => pad for that
    slot and all older; rolling=tok0*m0, xor tok_i*m_i (mod 2^64), signed, Python floor-mod by prime, + cumulative offset.
  - math in bf16 like torch: e->bf16, RMSNorm in fp32 then cast to bf16 * w, linear bf16, z fp32, g fp32 -> bf16.

## 2026-12-29 Phase 0/2 progress (in parallel while toolchain installs)
- VS Build Tools 2026 18.13.2 installed by winget (MSVC 14.52 default). The catalog has
  `Microsoft.VisualStudio.Component.VC.14.51.x86.x64` (the tested toolset); adding it (elevated modify).
- `win\setup.ps1` downloads: all 11 pinned archives fetched and SHA-256 verified into .toolchain\downloads (~2.4 GB);
  install step waited for MSVC (setup-run1.log).
- Muse tokenizer: OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored @efcdce88 tokenizer.json (+config, template, README).
  README: the uncensored model is Meta's base with ONE direction projected out of o_proj/down_proj of every layer
  (embeddings, norms, lm_head byte-identical; KL drift 0.017/token on harmless prompts). Good sign for transfer.
  Muse vocab: 200000 base tokens all map through the byte map; the 2048 added specials (200000..202047, incl. BOS
  200000) are not in model.vocab, so the reference skips them (window not advanced).
- Manifest parts (ref/build_manifest_parts.py, make-engram-json.py's own functions): raw vocab 129280 -> compressed
  99092 == the author's canonical constant; multipliers == canonical; primes 16000057..16000463; rows 384,006,168
  (x264 B = 101.38 GB, consistent with the shard size). No -1 entries in token_map.
- Python reference + tests (ref/): oracle.py loads the author's scripts unchanged (sha-pinned) with a Windows os shim
  (os.pread missing, os.open needs O_BINARY). test_ref.py: 8 passed -- LUTs and row dequant == reader._read_row
  (incl. NaN/subnormal codes), gather order, hash == hash_window on 3000 corpus windows, bf16 gate math bit-identical to
  Layer1EngramGraftHook.layer1_pre_hook output, f64 ideal close, alpha=0 returns the input object.
- Vectors (ref/gen_vectors.py -> vec/): muse-id2b.bin (reference load_recipient_id_to_bytes), pipeline.jsonl
  (129 cases, 75,844 positions through the hook's own per-token loop), donor_tok.jsonl (20,067 texts), gate.npz.
- Donor tokenizer in C++: the engine's own core/text tokenizer (Split regex compiled to a DFA over Oniguruma's tables)
  run by the INSTALLED rad-tokcheck.exe against HF ids: 467 files (docs, code, CJK, emoji, combining, added-token
  spellings), 738,493 ids, 0 differences, ~0.03 ms per 256-byte window. Plan: compile those core/text sources into
  the graft plugin rather than write a new BPE.
- Shard download ~14 MB/s (12.9 GB after 16 min).

### Engine design (from reading museglimmer_ktq.cpp step(), rad_runtime.h, issue.cpp, ktq_host_table.h)
- Insert between layer 0 and 1: force the unfused end of layer 0 (fpost_add / fpost+fadd) so b_x is the full residual
  (bf16, act_dtype), run the graft on b_x, let layer 1 issue its own input norm (aq_attn / op_norm path).
- Ops: engram_graft_stage (device, new: copy tok/pos/seq-index/KV-block-of-pos/pos-1 into a host-domain i32 buffer;
  raw batch pointers are device memory) -> engram_graft_rows (HOST, new: bridge, donor tokenizer, hash, table read,
  dequant, RMSNorm*norm_e in the reference's bf16 rounding; zero rows for invalid positions) -> cast host->device ->
  gemm_nt (stock, stacked [w_val;w_key] 13312x6144 bf16) -> engram_graft_gate (device, new: RMSNorms of h and k,
  z, sigmoid-tau gate, h += bf16(alpha*gamma*g)*v). Invalid rows have e=0 -> v=0 -> h unchanged exactly (no mask needed).
- Window state: snapshot after every processed position, keyed by (physical KV block of that position, offset).
  A step's sequence starting at p0>0 restores the snapshot of p0-1. Covers chunked prefill, prefix-cache reuse (same
  physical blocks), and linear speculative rollback. Limits: tree verify refused; a block filled without being computed
  in this process (prefix-cache disk tier, not in the user's profile) would read a stale/missing snapshot -> cold window.
- Adapter weights via a weight sidecar (rad-sidecar --add), names blk.1.engram_graft.*; switch via
  plugin-options: museglimmer_ktq: {engram-graft: <bundle dir>, engram-alpha: <f>}.

## 2026-12-29 Phase 1 -- stock-source build path: PASS
- Build: `win\build.ps1 -Flavor hip -Target museglimmer_ktq,libr4d_museglimmer` on branch engram-graft (no source
  changes): exit 0 (build-phase1.log). DLL sizes equal to the installed ones (805,376 / 10,147,840), hashes differ
  (timestamps/paths), as expected. Copied to homes/stocksrc/{architectures,kernels}; RADIANCE_HOME puts it first.
- First server attempt: out of VRAM -- desktop apps held 3.99 GiB of the card, the 10.95 GiB static weights did not
  fit (logs/p1-stock.log of that run, overwritten). The user closed Chrome etc. and OKed an 8k context for testing:
  profiles/muse-p1.yaml = user profile with port 8011 and max-model-len 8192 (KV 113 MiB, other processes 2.12 GiB).
- Stock (installed DLLs) vs source-built (homes/stocksrc, log shows both DLLs "shadowed by" ours): greedy
  (temperature 0, top_k 1, seed 1, 128 tokens) on prompts/phase1.jsonl (5 completions incl. code and Chinese, 3 chats):
  8/8 texts identical (out/p1-stock.jsonl, out/p1-src.jsonl); 26.8 s vs 26.6 s total.
- Brilliance/tools/bench.ps1 (French->English translation, effort low, sampled, 3 runs): stock mean 37.5 tok/s
  (max 37.8), source build mean 37.4 tok/s (max 37.8) (out/p1-*-bench.txt). Same within noise.
- Both servers were started and stopped by this session (pids 19496, 26900) via the install's stop-server.ps1.

## 2026-12-29 Phase 3 -- engine pieces: PASS
Layout (Brilliance-src, branch engram-graft, nothing committed yet):
- plugin/engram_graft/ is a plugin home of its own, like plugin/looper: <build>/radiance_home_engram
  (share\radiance-engram in a package) = kernels/engram_graft.dll + architectures/museglimmer_ktq.dll
  built from the same source with MUSE_ENGRAM_GRAFT=1 (target museglimmer_ktq_engram). The stock
  museglimmer_ktq compiles to its stock text (every hook is under #ifdef). Registered in win/cmake/package.tsv
  (the configure refuses unregistered plugin DLLs) and win/cmake/BrillianceProjects.cmake.
- engram_graft.dll: eg_core.cpp (host half), eg_shim.cpp (rad::log_emit / log_level / read_text_file for the
  engine's own core/text tokenizer sources compiled in, + gguf.cpp, rad_json, rad_simd, rad_vendor_llama),
  eg_plugin.cpp (3 schemas, rows, exports), eg_gate.hip (device stage + gate).
  Rows: eg_stage (device), eg_gate (device), eg_rows_host (host, production), eg_stage_host / eg_gate_host
  (host twins, rad_kernel_reference = 1).
- Why the rows op runs on the host: core/runtime/ctx.cpp places an op on the host when all its weights are on
  the host and it has no device-domain buffers; core/place/planner.cpp pin_mapped puts a weight no device
  kernel reads on the host (mapped tier). So the rows op has one weight and only host-domain buffers (meta
  in, rows out). That weight cannot come from the sidecar: core/engine_load.cpp refuses a sidecar weight on
  the mapped tier ("a sidecar's weight is loaded into a pool"; first integration run failed exactly so). Fix:
  the weight operand is an `anchor` the kernel does not read, a second host-placed view
  (engram_graft.anchor) of the container's own output_norm.weight (13 KiB), and norm_e is read by the
  plugin from bundle/engram_graft_l1.safetensors. Model-level weights are each their own movement unit
  (planner build_units), so the anchor view drags nothing else to the host. The host arena is RAD_MEM_HOST_MAPPED, so the device stage
  writes meta into it and the cast reads rows from it (ctx.cpp checks host and device views share addresses).
  A host op joins on the last device op that touched the host arena (issue.cpp host_join).
- museglimmer_ktq hook (MUSE_ENGRAM_GRAFT): options `engram-graft` (bundle dir, default "" = off) and
  `engram-alpha` (default 1.0; 0 runs every op and the gate adds nothing). declare_graft after the layers:
  refuses tp > 1 and max_spec > 0; weights engram_graft.l1.{w_vk, norm_h, norm_k, gate} (sidecar) + the anchor view;
  buffers eg_meta (host i32 [max_tok,5]), eg_rows (host bf16 [max_tok,6144]), eg_e, eg_vk (device);
  ops engram_graft_stage, engram_graft_rows (bundle, eps 1e-5, KV block size of kv_full), cast bf16->bf16,
  gemm_nt N=13312 K=6144, engram_graft_gate. step(): at li == 0 the junction takes the unfused path
  (op_fpost_add, else op_fpost + op_fadd), then issue_graft(); layer 1 then issues its own input norm.
- Weight sidecar: ref/build_sidecar.py (adapter sha checked) -> bundle/engram_graft_l1.safetensors
  (w_vk = [w_val; w_key] bf16 stacked as stored, norms f32, gate = [gate_bias, gamma, tau 0.4, 0]);
  installed rad-sidecar MODEL.rad -o bundle/muse-engram-l1.sidecar.rad --add it: 5 added entries,
  model-level, 156 MiB (rad-info). The model .rad is only read.
- VRAM cost of the graft (measured): weights 10.95 -> 11.11 GiB (+156 MiB); activation arena unchanged
  (471.98 MiB both: eg_e/eg_vk fit in the plan's existing peak). ~24k tokens of i8 KV at 6.6 KiB a token.
- Gate constant: z uses f32(1/sqrt(n)) computed in double on the host, as torch multiplies by the Python
  float (not 1/sqrtf on the device).
- Tests (EXCLUDE_FROM_ALL): eg_core_test (numbers, donor tokenizer on donor_tok.jsonl, pipeline per position,
  pipeline through bundle_rows with random chunks / shuffled block tables / two sequences a step / a
  prefix-cache hit restored from a block-end snapshot) and eg_gate_test (device gate vs the torch bf16
  reference at alpha 1.0 / 0.5 / 0, device stage into mapped host memory). Vectors: ref/gen_gate_bin.py ->
  vec/gate/.

Results (build-win/hip, `& .\win\build.ps1 -Flavor hip -Target @('engram_graft','museglimmer_ktq_engram',
'museglimmer_ktq','eg_core_test','eg_gate_test')`; link needed rad::fmt in eg_shim.cpp too):
- eg_core_test vec bundle-test: numbers ok; donor tokenizer 20067 texts / 1,481,748 ids, 0 differ; pipeline per
  position 129 cases / 75,844 positions / 72,274 windows, 0 differ; bundle_rows 383 steps / 74,644 rows / 468
  restores / 0 cold, 0 differ; prefix hits 20,928 rows, 0 differ. PASSED.
- eg_gate_test vec/gate on the RX 9070 XT (gfx1201): alpha 0 bit-identical; alpha 1.0 and 0.5: 0 elements
  differ from the torch bf16 hook output (max 0 bf16 steps), gate |diff| <= 1.19e-07; stage ok. PASSED.

## 2026-12-29 Phase 4 -- integration (in progress)
Test home: homes/graft = copies of build-win/hip/radiance_home_engram/{architectures,kernels} (no pdb).
Profiles: profiles/make_variants.py writes muse-eg-*.yaml = muse-p1.yaml + `weight-sidecar:` + `plugin-options:
museglimmer_ktq: {engram-graft: <bundle>, engram-alpha: <a>}`. harness/cmp.py compares greedy outputs.
fake/zero-table.safetensors: the real table header (384,006,168 rows), every row zero, a sparse file
(fake/make_sparse_table.py; Python's truncate() wrote real zeros on Windows -- 81 GB before I stopped it and
deleted it -- so it uses `fsutil file seteof` on the sparse file: 0 B on disk). Used via EG_TABLE. A zero row
gives e = 0, v = 0, so the graft must leave the model's output bit-identical: tests the whole op chain, the
host placement, the sidecar and the unfused layer-0 junction.
- graft home loaded, option off (muse-p1.yaml): 8/8 phase1 greedy texts identical to stock. PASS.
- graft on, alpha 0, zero table: 8/8 identical. Log: "engram-graft on before layer 1 ... KV block 16",
  "host-only ops: engram_graft_rows resolved a host kernel and no device one", sidecar 4 weights 156 MiB,
  kernel selection "engram_graft 2, engram_graft (host) 3". PASS.
- graft on, alpha 1, zero table: 8/8 identical. PASS.
- prompts/p4.jsonl (phase1 + a 14k-char prompt, the same again = full prefix hit, the same + other tail =
  partial hit, emoji/CJK/Cyrillic/Hangul, a chat with emoji), alpha 1, zero table, EG_DUMP: ref/check_dump.py
  recomputes every dumped row's 24 ids with the reference hook's loop: 13 requests (2 with a cached prefix),
  7,915 rows, 7,857 with a window, 0 differ. PASS. Same prompts on stock: 13/13 identical. PASS.
  Stats: 800 steps, 11 fresh sequences, 789 restored, 0 cold.
- Speed (zero table, reads are free): 64-token greedy 1.63-1.75 s stock vs 1.66-1.81 s graft (~2-3%); the
  14k-char prompt 3.65 s vs 4.05 s (+11%, prefill: the host rows op on ~3.5k rows). Real table pending.
- Gate statistics (opt-in, for Phase 5): museglimmer_ktq option `engram-stats` (bool, default false) adds
  eg_valid / eg_gates host buffers, the rows op's optional `valid` output, the gate's `gates` output and a
  host op engram_graft_gstat (anchor weight, like rows) that adds the step's counts to the bundle's stats
  lines. Zero table, alpha 1, stats on: 8/8 greedy identical to stock; "fired on 100% of rows with a
  window, mean g 0.1091" = sigmoid(gate_bias 0.0364) - tau 0.4, exactly what k = 0 gives. PASS.
- Shuffled-table control (Phase 5): env EG_SHUFFLE=seed reads every row id r from row (r*a + b) mod rows
  (a bijection; Table::set_shuffle), logged as a warning "CONTROL RUN".

## 2026-12-29 Phase 5 prep (while the shard downloads)
- eval/make_qa.py -> eval/qa.jsonl (210 items: capitals, science, history, literature, maths, code, CAD,
  misc) and eval/qa-hard.jsonl (206 long-tail items: small-country and regional capitals, years, rarer
  atomic numbers, less-known authors and inventors, rivers/straits). Written for this A/B, not the
  author's set. eval/run_qa.py: 5-shot "Q: ... A:" completion, greedy (temperature 0, top_k 1), stop at
  newline, 16 tokens; correct = an accepted answer as a whole word sequence after folding case, accents
  and punctuation (31 scorer edge cases checked); `pair` gives fixed/broken counts and an exact McNemar p.
  Chat mode was not used: Muse reasons in plain text there (the m1 answer restates the question and
  thinks aloud), which would make scoring a formatting test.
- Stock baseline: qa 209/210 = 99.5% (twice, identical); qa-hard 203/206 = 98.5% (after a key fix: the
  scorer folded "Øresund" to "resund"; added ø/æ/ß/... to the folding, and rewrote the badly worded
  Bolivia item). The model is at its ceiling on closed-book short answers, so QA accuracy can show a
  regression but has almost no room to show a gain (the author's 70 -> 87.5% was on base BF16 Muse and
  their own set).
- So the main measure is likelihood, with the engine's own KLD tool (core/kld.h): eval/make_kld_corpus.py
  -> eval/kld-corpus.jsonl, 474 documents, 87,083 scored positions: the 416 QA items as answer-likelihood
  documents (only the answer's tokens scored: log p(answer | 5-shot prompt), 907 positions), Brilliance
  docs (32 pieces, 50.7k positions), package READMEs from the venv (12, 15.4k), CPython stdlib modules
  (14, 20.1k). All local text. The engine's recorded token counts equal the Muse tokenizer's for all 474
  documents (eval/kld_report.py checks), so the answer offsets are right.
- profiles/kld-*.yaml (radiance takes kld-* keys only from the profile's model entry). The KLD arena was
  1.81 GiB at max-num-batched-tokens 1024 (every position's 202,048 logits) and did not fit beside the
  desktop's 2.3 GiB; all KLD profiles use 512 (arena 1022 MiB), reference and candidates alike.
- Reference (graft off, stock install) recorded: 87,083 positions, top-512 + tail mass, 0.3 GiB, 87 s.
  Stock scored against it: KL 0.000000, top-1 100%, PPL 5.2214 vs 5.2214. The tool is deterministic.
- Source-built stock museglimmer_ktq (no MUSE_ENGRAM_GRAFT, today's tree) + libr4d_museglimmer in homes/stocksrc2:
  8/8 phase1 greedy identical to the installed stock. PASS.
- Speed baseline, stock (harness/speed.py: greedy, a unique prefix a run so no prefix-cache help): prefill of a
  4,854-token prompt 2,427 tok/s (3 runs 2350-2472), decode 39.3 tok/s (256 tokens).

## 2026-12-29 Phase 6 prep -- how the user switches it on
- A YAML `server: radiance-home:` wins over RADIANCE_HOME (core/config.cpp reads the variable only when the
  key is empty), and `server: kernels:` names the libraries: `radiance --config <profile> --check` accepts a
  profile with both, the graft home shadows museglimmer_ktq, engram_graft is loaded, the options resolve.
- But the install's serve.ps1 checks the kernels: list against its own homes before starting ("needs the kernel
  plugin engram_graft ... a start would stop here"); it ignores the YAML key and honours RADIANCE_HOME. With
  RADIANCE_HOME = <graft home>;<stock home> set in the calling process, `serve.ps1 <profile path> -WhatIf`
  passes (it prints a warning that RADIANCE_HOME is set) and would run radiance --config <profile>.
- So: engram-work/Start-Engram.ps1 = Start-Server.ps1 + RADIANCE_HOME for its own process (removed again in a
  finally) + the engram profile (profiles/make_handover.py: the user's profile, read only, plus radiance-home,
  kernels, weight-sidecar and plugin-options lines). Nothing under Brilliance\ is written. The installed
  launcher's own model-plugin catalog (dashboard/model_plugins.py, share\radiance-<name>) would need a new
  package build to know an "engram" home: left out.
- engram-work/radiance-engram/ = the hand-over plugin home (copies of the build's DLLs; byte-identical to the
  tested homes/graft).

## 2026-12-29 Phase 2 completed (shard)
- data/donor/model-00047-of-00048.safetensors: 101,535,150,936 bytes (expected), sha256 d2f2b00b...dc7bf MATCH
  (out/shard-sha256.txt). The download ran ~1 h 45 min (hf_xet, bursty: 67 MB/s down to 5 MB/s).
- make-engram-json.py --table-file <shard> --tokenizer data/donor/tokenizer.json --adapter <adapter> --out
  bundle/engram-L1.json --json-report (read before running; it reads only the table's header): exit 0;
  rows 384,006,168, vocab 129,280 -> 99,092, pad 2, tables_in_place.1.path = the shard; adapter sha 4cd01739...
  The manifest's token_map, 24 primes, 4 multipliers, pad and vocab are identical to data/engram-L1.parts.json
  (mine, built from the reference code before the shard). Its report gives the adapter's eps as 1e-06: the
  adapter has no eps metadata and 1e-6 is make-engram-json.py's fallback (meta.get("eps", "1e-6")); the
  reference hook calls _rms_norm with its default 1e-5, which the engine uses.
- bundle/ = engram-L1.json + donor tokenizer.json + muse-id2b.bin + engram_graft_l1.safetensors (+ the sidecar).
- ref/gen_rows.py (reader_full over the shard: hash_window + gather_6144, then the hook's own e -> bf16 and
  _rms_norm with norm_e in bf16) -> vec/rows.jsonl, 400 windows. eg_core_test vec bundle --table: rows (table):
  400 windows, 0 differ (0 elements); all other checks as before. PASSED. Phase 2 gate met.

## 2026-12-29 Phase 4 -- with the real table
- alpha 0, real bundle: prompts/p4.jsonl 13/13 identical to stock (long prompt, prefix hits, emoji). PASS.
- alpha 1, real bundle, engram-stats: phase1 1/8 identical (c1), p4 4/13; the rest differ and read sanely:
  c3 now answers "chamfer" directly; c4 "aerobic respiration"; c5 a different Tokyo population figure;
  c2 a different but valid main block; m1-m3 small rewordings of the same reasoning. One worse-looking one:
  u1 (an odd emoji/multi-script completion prompt) became a counting list "1. 2. 3. ...", where stock gave a
  version-string continuation. Gate: fired on 210 of 9,219 rows with a window = 2.28% (mean g 0.41 when fired;
  the author's 8.2% was on base BF16 Muse). Table: 211,458 reads, 1.43 s of reads for 9,323 tokens.
- Speed (harness/speed.py, alpha 1, stats off; stock in brackets): decode 37.9 tok/s (39.3), -3.6%; prefill of
  a 4,854-token prompt cold (empty row cache) 1,534 tok/s (2,427), -37%; the same text again with a new prefix
  (rows cached) 2,385 tok/s, -2%. 189,992 reads in 1.27 s of read time.
- VRAM +156 MiB (weights 11.11 GiB vs 10.95), activation arena unchanged; host RAM: a 2^17-row cache (33 MiB)
  and the block snapshots, small.

## 2026-12-29 Phase 5 -- A/B on the user's model (harness/phase5.sh, logs/phase5-run.log)
Conditions: stock (graft off) / alpha 1.0 / alpha 0.5 / alpha 1.0 with the table rows permuted (EG_SHUFFLE=1,
the control). Same greedy settings everywhere. Gate statistics on for the graft arms.

QA accuracy (eval/run_qa.py, 5-shot closed book, greedy):
| set | stock | alpha 1 | alpha 0.5 | alpha 1 shuffled |
|---|---|---|---|---|
| qa (210) | 209 (99.5%) | 210 (100%): 1 fixed, 0 broken, 7 changed | 210: 1 fixed, 0 broken | 209: 2 changed |
| qa-hard (206) | 203 (98.5%) | 203: 0 fixed, 0 broken, 7 changed | 203: 6 changed | 203: 4 changed |
McNemar p = 1.0 everywhere: at the ceiling there is no power. The changed answers at alpha 1 are mostly format
("The Volga" -> "Volga", "Elbrus" -> "Mount Elbrus", "zeros" -> "np.zeros", case). Substantive ones: the fix
(largest shark: "Great white shark" -> "Whale shark"); Burundi "Gitega" (capital since 2019) -> "Bujumbura" (the
former capital; my key accepts both); The Time of the Hero: "I don't know." -> "William Shakespeare" (a
confident hallucination in place of an honest abstention; both scored wrong).
Gate on the QA prompts: fired on 9.41% of rows with a window (mean g 0.515) at alpha 1 and 0.5 (the same: g
at layer 1 depends on layer 0's output, not on alpha); shuffled 39.8% (mean g 0.400).

Likelihood (engine KLD tool, every run against the graft-off reference; eval/kld_report.py, out/kld/report.txt;
dNLL = run - reference in nats a token, 95% bootstrap CI over documents):
| | PPL (ref 5.2214) | mean KL | top-1 | all text dNLL | docs | readme | code |
|---|---|---|---|---|---|---|---|
| alpha 0 | 5.2214 | 0 | 100% | 0 | | | |
| alpha 1 | 5.1733 (x0.9908) | 0.0154 | 96.35% | -0.0084 [-0.019, -0.003] | -0.0096 [-0.027, -0.0004] | -0.0100 [-0.013, -0.006] | -0.0042 [-0.009, +0.0002] |
| alpha 0.5 | 5.2189 (x0.9995) | 0.0028 | 98.37% | -0.0002 [-0.0009, +0.0006] | +0.0001 | -0.0002 | -0.0006 |
| alpha 1 shuffled | 5.2218 (x1.0001) | 0.0038 | 97.82% | +0.0000 [-0.0011, +0.0010] | -0.0003 | +0.0008 | +0.0003 |
- alpha 1 on text: -0.0084 nats a token = -0.5% NLL (the author: -0.8% on their calibration text, -2% on their
  hard eval, on base BF16 Muse). Same direction, smaller. The control is flat: the gain needs the table's own
  rows, so it is not a regularisation or formatting artefact of the gate.
- Tail at alpha 1: KL > 1 nat at 0.12% of text positions; on docs the true token got likelier at 49 of 63 of
  them, on code less likely at 22 of 35 (code is the one group the graft hurts at its large shifts).
- QA answer likelihood (only the answer's tokens scored): alpha 1 qa -0.091 [-0.115, -0.067], qa-hard -0.088
  [-0.117, -0.060]; alpha 0.5 -0.031 / -0.029; shuffled -0.003 / +0.011 (worse). But 74 of the 81 nats gained
  are on the FIRST answer token, and the largest gains are items where stock answers with a full name ("William
  Gibson", "Herman Melville", "Lake Baikal") and my key is the bare form ("Gibson", "Melville", "Baikal"): the
  graft makes the short form likelier, a format shift, not knowledge. The median item's log p(answer) goes down
  slightly (alpha 1: up for 87 + 82, down for 123 + 124). The later answer tokens (given the first):
  alpha 1 -0.014 [-0.027, -0.004], alpha 0.5 -0.009 [-0.016, -0.004], shuffled +0.001 [-0.002, +0.004]
  (out/kld/qa-first-token.txt): a small real effect, the size of the text one.
- Gate on the KLD corpus: fired on 4.06% of rows with a window (mean g 0.44); shuffled 41.9% (mean g 0.40). The
  author's card says a shuffled table gives 0 activation; here it fires often but changes nothing on average.

Verdict: the port works and is exact; the graft has a small, real, table-specific effect on this model (about
-0.5% NLL on text at alpha 1, nothing measurable at 0.5), no measurable knowledge gain on QA (the model is at its
ceiling, and the QA likelihood gain is mostly answer format), a few qualitative regressions (an outdated fact, a
hallucination in place of "I don't know"), and real costs (decode -3.6%, cold prefill -37%, +156 MiB VRAM, a
94.6 GiB table on disk). The author's 70 -> 87.5% QA gain does not reproduce in kind on this model.

## 2026-12-29 Phase 6 -- hand-over
- Final build (help text of engram-graft updated; build-eg9.log): eg_core_test vec bundle --table PASSED;
  eg_gate_test vec/gate PASSED on the card. radiance-engram/ holds the final DLLs (engram_graft.dll byte-identical
  to the tested one; museglimmer_ktq.dll differs only by the help string).
- muse-uncensored-m335-256k-engram.yaml (profiles/make_handover.py, alpha 1.0) + Start-Engram.ps1 (named
  pass-through parameters -Port/-Background/-Log/-WhatIf; splatting a string array did not bind -Port).
- Real start: `Start-Engram.ps1 -Port 8011 -Background -Log logs/handover-start.log` -> serve.ps1 (RADIANCE_HOME
  warning only) -> radiance pid 26352 with the user's full 262,144-token profile: graft on, alpha 1, weights
  11.11 GiB, KV 1.13 GiB = 66% of one full-length session with the desktop holding 2.3 GiB; ready. phase1 greedy:
  8/8 identical to the tested alpha-1 run (out/p4-real-a1.jsonl). Stopped by its pid.
- README.md written (use, off switch, costs, A/B results, limits, layout, rebuild).
- Disk: engram-work ~96 GB (data/ 95 GB: the shard). fake/zero-table.safetensors is sparse (68 KiB on disk).
- Nothing committed in Brilliance-src (branch engram-graft: plugin/engram_graft/ new; museglimmer_ktq.cpp +175
  lines, all under #ifdef MUSE_ENGRAM_GRAFT; BrillianceProjects.cmake +3; package.tsv +2). Nothing pushed.
  Brilliance/ (the install) was only read and run.

## 2026-12-29 Control panel and the one-prompt A/B page (user's request)
- The control panel loads through serve.ps1, which prepends a plugin home for a profile whose `kernels:` list
  names a kernel that a `dll`/`kernels` row of libexec\brilliance\package.tsv places in a non-stock home
  (activation.ps1 Select-BrlActivation; how OpenCast and Q4G are switched on). A `shadow-architecture` row
  takes its project out of that path, so the source catalog's museglimmer_ktq.dll row is now type `dll` too
  (win/cmake/package.tsv; BrilliancePackage.cmake packages both alike).
- Install-Engram.ps1: share\radiance-engram\ (the two DLLs), the two catalog rows (package.tsv.before-engram
  kept), user\profiles\muse-uncensored-m335-256k-engram.yaml (make_handover.py --installed: no radiance-home
  line; first line a title, so the control panel lists it as "Muse Glimmer 1.5 30B Uncensored + Engram graft").
  -Uninstall removes all three; tested: the catalog came back byte-identical, then installed again.
- Checks: the dashboard's own catalog.profile_title gives that title; model_plugins.resolve keeps the
  profile's kernel list ("ktq", no override). `serve.ps1 muse-uncensored-m335-256k-engram -WhatIf` with no
  RADIANCE_HOME: RADIANCE_HOME = share\radiance-engram;share\radiance "from the profile's kernels: list names
  engram_graft". Real start the same way (pid 13868, log logs/installed-start.log): the engine reports
  museglimmer_ktq.dll shadowed by share\radiance-engram's and "engram-graft on before layer 1"; phase1 greedy
  8/8 identical to out/p4-real-a1.jsonl. Not checked: the Desktop window itself (code path only).
- engram_graft.dll: EG_GATE_DUMP=<file> (with engram-stats on) appends a line a row, "seq pos tok valid g
  bytes-hex": the rows op queues each step's (seq, pos, tok), the gstat op of the step writes them with valid and
  g. Rebuilt (logs/build-eg10.log; museglimmer_ktq.dll unchanged): eg_core_test --table and eg_gate_test PASSED.
  On the card (pid 17892, a1 + stats + dump): phase1 8/8 identical to out/p4-real-a1.jsonl; the dump's totals
  equal the closing gate line exactly (1420 rows, 1376 with a window, 66 fired, mean g 0.4297); no warm-up rows.
- compare/ (Engram-Compare.ps1/.cmd, compare/engram_compare.py + index.html, stdlib only, Brilliance's
  runtime\python): a page on 127.0.0.1:8790; per run: off profile (user's, port 8011, chosen context) -> greedy
  answer -> stop; on profile (+ sidecar, alpha, engram-stats, EG_GATE_DUMP) -> same -> stop; gate split into
  prompt (pos < prompt_tokens) and generated tokens, heat map, strongest firings, review prompt (blind option).
  Refuses while any radiance runs; stops only its own pids (Cancel, Ctrl-C, console close via SIGBREAK).
  Test run 20261229-132907 (Everest prompt, 512 tokens, low reasoning): 29 s in all; answers differ from
  character 125 (wording); gate fired on 6.35% of prompt and 3.05% of generated tokens; the page's totals equal
  the engine's closing gate line (464 rows, 451 windows, 20 fired, mean 0.4167). Cancel during the first load:
  its radiance (pid 22016) stopped, nothing left running.

## 2026-12-29 Engram in the user's own control panel (Brilliance\ui, port 8765)
- The panel the user opens from the desktop ("Brilliance Control Panel" -> Brilliance\ui\control.ps1 +
  index.html) is not Brilliance Desktop: it writes user\profiles\muse-uncensored-m335-custom.yaml from its
  context slider and DFlash-2 box and starts serve.ps1 on it, so the installed engram profile never showed there.
- Added (backups *.before-engram): an "Engram graft" checkbox with strength 1.0 / 0.5 and a "256K + Engram"
  preset; Engram and DFlash-2 exclude each other; the memory estimate adds 0.16 GiB; the custom profile gets the
  kernels line (engram_graft), the weight sidecar and plugin-options; state.json and the header carry Engram on;
  a not-installed check (share\radiance-engram, bundle, catalog rows) disables the box with the reason.
- Tested with a second copy of the panel on port 8766 (the user's own on 8765 left alone): 128K + Engram
  started (pid 19364), header "Engram on (strength 1.0)", engine log "engram-graft on before layer 1",
  generated profile has the three graft lines and num-speculative-tokens 0; test translation fine (34 tok/s incl.
  first token); stopped from the panel; test panel quit; state.json and the custom profile restored byte-equal.

## 2026-12-29 Engram with DFlash-2 (chain verify)
- museglimmer_ktq.cpp: refuses only tree drafting (ctx->draft_tree), and fails a step that carries spec_parent.
  logs/build-eg11.log; installed with Install-Engram.ps1.
- harness/dfcheck.py, dfspeed.py: 8K context, headroom 128, batch 128 (512 left no VRAM for KV with the desktop on
  the card), greedy, 256 tokens. Decode tok/s: stock 39.0, stock+DFlash 102.9, graft 37.5 (13 prompts each);
  graft+DFlash 106.8 (the 10 short prompts only: KV had room for ~3K tokens, the ~4.8K prompts were refused).
- Greedy text, DFlash on vs off: stock 8/13 identical (5/10 on the short ones), graft 6/10. The planned
  "must be identical" gate therefore FAILED, but stock fails it too, so it cannot judge the graft.
- Direct check instead: EG_DUMP of the graft+DFlash run (out/df-dump.txt), ref/check_dump.py: 7,789 rows, 385
  restarts, 5,026 rows later overwritten, 0 row ids differ from the Python reference.
- Not tested: long prompts with graft+DFlash, sampling (temperature > 0), answer quality with DFlash.
- Panel (Brilliance\ui): Engram and DFlash-2 may both be ticked; two presets added.

## 2026-12-29 Panel and compare page restyle
- Brilliance\ui\index.html (backup index.html.before-redesign): Server options are two switches (Decoding,
  Engram memory Off/0.5/1.0) and context chips that are dashed when they do not fit; the presets are gone.
  Tested on a second panel (port 8766): Standard + Engram 1.0 + 32K started, log "engram-graft on".
- compare\: same look; Decoding (DFlash-2 allowed), Max new tokens Auto/4K/16K/custom (was 16-32768, default
  1024), context 8K-256K (was 8K-64K), a memory bar per run with the largest context that fits, and per load the
  context limit, KV room (from the engine's "kv: the pool backs" line), VRAM held and context used. Profiles take
  the control panel's Get-Plan batch and headroom. A request error now carries the server's reason.
  Tested on port 8791: 7,397-token prompt, 32K, Standard: both loads 32,768 tokens of KV room, 11.98 / 12.13 GiB,
  68 s in all. DFlash-2 through the page not run (it does not fit with the desktop on the 9070 XT).

## 2026-12-29 Phantom typos at alpha 1 (confirmed)
- Seen first in two A/B audit/review runs (compare/runs/20261229-145641, -152515): with the graft on, the model
  reported three typos that are not in the text ("said ." and "got it ." with a space before the period, "You Can"),
  both times, at the same three tokens. Each of those tokens has a gate of 0.59-0.60 (the maximum is 0.6); only 52 of
  the text's 3,824 tokens gate that high.
- phantom/ (run.sh, prompts.jsonl; not in the repo: the text is a novel chapter): the reviewed text, then one
  question each: copy a named sentence exactly and say whether it has a space before its period (or a capital C in
  "can"). 3 targets, 4 controls (same kind of sentence, gate 0), 1 general proofread. Greedy, low reasoning,
  Standard decoding, 8K context.
- Result: Engram 1.0 copies all 3 targets wrongly ("said .", "got it .", "You  Can") and answers space/space/capital;
  all 4 controls right. Stock, alpha 0.5 and alpha 1.0 with shuffled rows (EG_SHUFFLE=1): all 7 right.
  So the real rows at full strength change what the model reads at a strongly gated token. Proofreading and other
  character-exact work should not use alpha 1.0; alpha 0.5 avoided it here but showed no benefit in Phase 5 either.

## 2026-12-29 Strength sweep (phantom typos vs likelihood)
phantom/sweep.sh: the phantom questions (3 targets, 4 controls) and the Phase 5 KLD run at each alpha.
| alpha | targets misread | controls | all-text dNLL (nats/token) [95% CI] | vs stock |
|---|---|---|---|---|
| 0.5 | 0 of 3 | 4/4 | -0.00015 [-0.00089, +0.00063] | 0.0% |
| 0.6 | 0 of 3 | 4/4 | -0.00165 [-0.00271, -0.00072] | -0.10% |
| 0.7 | 1 ("got it .") | 4/4 | -0.00409 [-0.00854, -0.00133] | -0.25% |
| 0.75 | 2 | 4/4 | -0.00525 [-0.01115, -0.00174] | -0.32% |
| 0.8 | 2 ("got it .", "Can") | 4/4 | -0.00698 [-0.01440, -0.00281] | -0.42% |
| 0.9 | 3 | 4/4 | -0.00731 [-0.01612, -0.00210] | -0.44% |
| 1.0 | 3 | 4/4 | -0.00841 [-0.01886, -0.00256] | -0.51% |
At 0.9 the general proofread question also reported "You Can raise the kid." as a typo. Code gets no
significant gain at any alpha. The highest alpha with no misread here is 0.6 (gain 0.1%); 3 target spots in one
text cannot show it never misreads.

## 2026-12-29 Code test, verdict, panel strength options
- Pelican SVG A/B (compare/runs/20261229-165718; DFlash-2 both runs, 32K, alpha 1.0, reasoning high): 119 and
  115 tok/s; both SVGs valid. Gate: 8 of 154 prompt tokens; 362 firings in the reasoning ("Let's" 152, commas,
  periods, " be"); 0 in the 5,544 SVG tokens. With DFlash-2 the dump counts every verified row, rejected drafts
  included (28,064 rows for 8,417 tokens), so rates are per row.
- Verdict: no use found for translation (Korean is off), code (never fires), proofreading (alpha >= 0.7 misreads)
  or QA (format only). README "What it is good for".
- Brilliance\ui (backups *.before-alpha): Engram choices Off / 0.6 ("safe, tiny gain") / 1.0 ("not for
  proofreading"), with a note under the switches; control.ps1 accepts 0.5, 0.6, 1.0. compare page: 0.6 (default) /
  1.0. Tested on a second panel (port 8766): DFlash-2 + Engram 0.6 at 32K started (13.71 GiB held; the iGPU now
  drives the display), log "alpha 0.6", test translation 94 tok/s. State and custom profile restored.
