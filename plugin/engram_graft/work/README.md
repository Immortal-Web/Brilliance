# Engram graft for Muse Glimmer 1.5 Uncensored in Brilliance

This folder holds a port of nxtlvltech's **Muse-Glimmer-1.5-Engram-L1-Graft-V3** into Brilliance's own engine,
for this PC: Muse Glimmer 1.5 30B Uncensored (KTQ m335) on one RX 9070 XT. The graft looks up DeepSeek-V4.1's
Layer-1 Engram memory (a 94.6 GiB table of n-gram embeddings) for every token and, through a learned gate, adds
it to Muse's hidden state before layer 1.

**Result in one line:** it works and is exact (off, or `engram-alpha: 0`, is bit-identical to stock), but on
your model the benefit is small: about 0.5% lower next-token loss on text at alpha 1, no measurable gain on
factual QA (your model already scores 98-100% there), a few odd answers, ~4% slower decoding and ~37% slower
prefill of new text. Worth trying for curiosity; not a clear win to leave on.

**Verdict after the follow-up tests (see "What it is good for" below):** leave it off for translation, review,
proofreading and code. If you want it on, use alpha 0.6: the highest strength that showed no misreads, for a
0.1% gain you will not notice.

`DEVLOG.md` has the whole story, every test and its numbers.

## Folder layout

Everything here expects one parent folder, `<root>`, holding four folders side by side:

| Folder | What | Where it comes from |
|---|---|---|
| `<root>\Brilliance` | the Brilliance install (its `app\bin\radiance.exe`, `app\serve.ps1`, your profile in `app\user\profiles`, the model in `models`) | the Brilliance release ZIP |
| `<root>\Brilliance-src` | the engine source with this graft (branch `engram-graft`) | this repository |
| `<root>\engram-ref` | the adapter author's `run_engram_pytorch.py` and `make-engram-json.py` (the reference; `ref\oracle.py` pins their sha256) | the adapter's Hugging Face repository, nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3 |
| `<root>\engram-work` | this folder | in the repository it is `plugin\engram_graft\work`: copy it out to `<root>\engram-work` |

The repository copy holds the scripts, the QA sets, the docs and the small result files, but no data. To
rebuild the data, create a venv in `engram-work\.venv` (Python 3.12: torch (CPU), transformers, safetensors,
tokenizers, huggingface_hub, numpy, pytest) and fetch into `engram-work\data`: the adapter
(`data\adapter\muse_engram_l1_graft_v3.safetensors`, sha256 4cd0173955952b1c255659a3a4e07be43a86e44787ba7cffae4ec1268e88dad4),
the donor's `tokenizer.json` and Layer-1 shard (`data\donor\model-00047-of-00048.safetensors` from
deepseek-ai/DeepSeek-V4.1-Flash-1214 at revision 8108c1f477ea07125394e8be834696f6f9b13cfe, 101,535,150,936 bytes,
sha256 d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf) and Muse's tokenizer files
(`data\muse`: tokenizer.json, tokenizer_config.json, config.json, generation_config.json, chat_template.jinja
from OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored at efcdce88). Then, in order: `ref\build_manifest_parts.py`, `ref\gen_vectors.py`, `ref\gen_gate_bin.py`,
`ref\build_sidecar.py` (and `rad-sidecar` from the install to make `bundle\muse-engram-l1.sidecar.rad`),
`make-engram-json.py` for `bundle\engram-L1.json`, `ref\gen_rows.py`; `profiles\make_p1.py`,
`profiles\make_variants.py` and `profiles\make_handover.py` write the profiles. `DEVLOG.md` gives every
command. Not in the repository: `data\`, `bundle\`, `vec\` (generated vectors), `radiance-engram\` and
`homes\` (built DLLs), `logs\`, the KLD reference (`out\kld\ref`), `tokcheck\`, the generated profiles.

## Use it

### In your control panel (the "Brilliance Control Panel" desktop shortcut)

Under **Server**: **Decoding** Standard or DFlash-2, **Engram memory** Off, 0.6 or 1.0 (1.0 is marked "not for proofreading"), then a
**Context** size (the chips are dashed when that size does not fit right now; **Max** is the largest that does), and
**Start server**. With DFlash-2 decoding is about 105 tok/s, without it about 38. The memory bar counts the adapter
(+0.16 GiB), and the header shows "Engram on" while it runs. The panel (`Brilliance\ui`) writes
its `muse-uncensored-m335-custom` profile with the graft's lines; it needs the installer below to have run once.
Its files before this change: `Brilliance\ui\control.ps1.before-engram`, `index.html.before-engram`.

### In Brilliance Desktop

Install it once (and again after a Brilliance update, which unpacks a new app folder without it):

```powershell
& "<root>\engram-work\Install-Engram.ps1"
```

Then in the control panel: **Model profile -> Custom -> Muse Glimmer 1.5 30B Uncensored + Engram graft** (the
file `muse-uncensored-m335-256k-engram`) -> **Load**. Your own `muse-uncensored-m335-256k` stays as it was: load
that one for the graft off. From a console, in `Brilliance\app`: `.\serve.ps1 muse-uncensored-m335-256k-engram`.

The installer adds three things to `Brilliance\app` and changes nothing else:

| Added | What |
|---|---|
| `share\radiance-engram\` | the graft's plugin home: `kernels\engram_graft.dll` and `architectures\museglimmer_ktq.dll` (Muse built with the graft hook) |
| two rows in `libexec\brilliance\package.tsv` | they tell `serve.ps1` that the kernel `engram_graft` lives in that home; a copy of the file as it was is kept as `package.tsv.before-engram` |
| `user\profiles\muse-uncensored-m335-256k-engram.yaml` | your 256k profile with the graft on (`profiles\make_handover.py --installed`) |

`serve.ps1` (and so the control panel) then puts `share\radiance-engram` first only for a profile whose
`kernels:` list names `engram_graft`; every other profile loads exactly as before. `-Alpha 0.5` writes the
profile with alpha 0.5. `Install-Engram.ps1 -Uninstall` removes all three (the catalog comes back byte for byte).

### Compare one prompt with and without it

```powershell
& "<root>\engram-work\Engram-Compare.ps1"
```

(or double-click `Engram-Compare.cmd`). It opens a page on `http://127.0.0.1:8790` (this PC only), in the
control panel's style. Stop any model running in Brilliance first, paste a prompt, pick **Decoding** (Standard or
DFlash-2, used for both runs), **Engram strength**, **Reasoning**, **Max new tokens** (Auto: until the answer ends
or the context is full; or 4K, 16K, a custom number) and a **Context** from 8K to 256K. Two memory bars, one per
run, show what each would hold on the card, and a table says for Standard and DFlash-2, without and with Engram,
whether the chosen context fits and the largest that does (click a row to use that decoding); context chips are
dashed when the run with Engram would not fit. Press **Run A/B**. The page then:

1. loads Muse without the graft (your 256k profile on port 8011, with your context, and the control panel's
   batch and headroom for it), answers greedily, unloads;
2. loads it with the graft, answers the same way, unloads. For each load it shows what the engine really gave it:
   the context limit, how many tokens its KV pool backs, the VRAM held, and after the answer how much of the
   context the run used;
3. shows both answers side by side with **Copy** buttons, and where they first differ;
4. shows how often the memory gate fired, on the prompt's tokens and on the generated ones (reasoning + answer),
   how strongly, and on which tokens: the generated text with each token shaded by its gate value, and a table
   of the strongest firings;
5. writes a **review prompt** for another agent (the setup, the prompt, both answers, what to check), with
   **Copy prompt**. **Blind** hides which answer had the graft (the key stays on the page); **Include the
   reasoning** adds each run's reasoning.

With the model file in Windows' cache, a short prompt takes about 30 s in all (two loads of about 5 s); a
7,400-token prompt took 68 s at 32K. Every run
is kept in `compare\runs\<date-time>\` (prompt, both answers and reasonings, `gate.txt`, `result.json`, the two
profiles and logs) and listed under **Earlier runs**. Cancel, or Ctrl-C in its window, stops the model it started.
The gate numbers come from the plugin's per-token dump (`EG_GATE_DUMP`, with `engram-stats` on); they equal
the engine's own closing gate counters.

### Without installing

`Start-Engram.ps1` serves `muse-uncensored-m335-256k-engram.yaml` from this folder with `radiance-engram\` first
on `RADIANCE_HOME` for that server only (`serve.ps1` then warns that RADIANCE_HOME is set; that is expected).
Stop it with `Brilliance\Stop-Server.cmd`. Extra arguments go to `serve.ps1` (for example `-WhatIf`).

Switch it off: load your own profile as before, or set `engram-alpha: 0.0` in the engram profile (every graft
op still runs and adds nothing; the output is bit-identical to stock).

The profile lines that switch it on (under your model's entry):

```yaml
    weight-sidecar: "<root>/engram-work/bundle/muse-engram-l1.sidecar.rad"
    plugin-options:
      museglimmer_ktq: { engram-graft: "<root>/engram-work/bundle", engram-alpha: 1.0 }
```

and under `server:` the kernel list with `engram_graft` added (`Start-Engram.ps1`'s profile also names the plugin
home there). `engram-alpha` scales the gate (1.0 is the adapter's own strength). `engram-stats: true` adds the
gate's fire rate to the log; with it, the environment variable `EG_GATE_DUMP=<file>` makes the plugin append one
line per token: `seq pos token valid gate token-bytes-hex`.

## What it costs

Measured on this PC (stock in brackets):

- Decode 37.9 tok/s (39.3), -3.6%.
- Prefill of a 4,854-token prompt of new text 1,534 tok/s (2,427), -37%: the table rows are read from disk the
  first time (about 24 reads of 264 bytes a token). Text seen before is cached: 2,385 tok/s.
- VRAM +156 MiB (the adapter's two 6144 x 6656 matrices). With your desktop apps open (2.3 GiB) the 256k profile
  still started, with KV for 66% of one full 262,144-token session (about 173k tokens).
- Disk: the 94.6 GiB table (`data\donor\model-00047-of-00048.safetensors`), read in place. Host RAM: a 33 MiB
  row cache.

## Does it help? (the A/B, `DEVLOG.md` Phase 5 has every number)

Graft off vs alpha 1.0 vs alpha 0.5 vs a control with the table's rows shuffled, same greedy settings:

- **Text likelihood** (the engine's KLD tool over 86k positions of local text: Brilliance docs, READMEs, Python
  code): alpha 1 lowers the loss by 0.0084 nats a token (-0.5%; 95% CI -0.019 to -0.003); docs and READMEs
  improve, code does not. Alpha 0.5: nothing measurable. Shuffled rows: nothing (+0.0000), so the small gain
  really comes from the table's content. The adapter's author reported -0.8% to -2% on base BF16 Muse.
- **Factual QA** (416 short-answer questions written for this test, 5-shot, greedy): stock already gets 99.5%
  and 98.5% (easy / long-tail sets), so there is no room to show a gain. Alpha 1: one answer fixed (largest
  shark), none broken; the other changed answers are mostly format ("The Volga" -> "Volga"). Two worse ones:
  Burundi's capital went from Gitega (current) to Bujumbura (former), and an honest "I don't know." became
  "William Shakespeare". The answers' likelihood rises on average, but mostly through format (short answers on
  the first token); on the rest of the answer the gain is small (-0.014 nats a token), like on text.
- **Gate fire rate**: 2-9% of tokens depending on the text (author: 8.2%).

So the author's QA claim (70% -> 87.5% on base Muse, on their own question set) does not reproduce in kind
here; what does reproduce is a small, real improvement in predicting text.

## Known limits

- At alpha 1.0 a strongly gated token can be misread: in a proofreading test the model saw a space before two
  periods and a capital "Can" that were not in the text (DEVLOG, "Phantom typos"). Stock, alpha 0.5 and the
  shuffled-row control read them correctly. Do not use alpha 1.0 for proofreading or other character-exact work.
  The misreads start at alpha 0.7; 0.6 showed none (DEVLOG, "Strength sweep").
- One card (tp 1). DFlash-2 works in its default chain mode; tree mode (`RADIANCE_MUSE_DRAFT_TREE=1`) is refused.
  With DFlash-2, greedy text can differ from the same setup without it: stock does that on this engine too.
- The byte window of each sequence is kept per KV block (keyed by the block and its position), so prefix-cache
  hits restore it. A prefix that comes back from a disk tier of the prefix cache (not used in your profile)
  would start its window cold for one token run; tested only with the in-VRAM prefix cache.
- The table is read from disk (`data\donor\model-00047-of-00048.safetensors`, 94.6 GiB, must stay where it is:
  `bundle\engram-L1.json` names its path). About 24 rows of 264 bytes per token, through a 2^17-row cache.
- The adapter was trained on base BF16 Muse, not on this uncensored ~3.3 bpw model; see the A/B results.

## What is where

| Path | What |
|---|---|
| `Install-Engram.ps1` | puts the graft into Brilliance for the control panel (`-Uninstall` takes it out) |
| `Engram-Compare.ps1`, `Engram-Compare.cmd`, `compare\` | the one-prompt A/B page (`compare\engram_compare.py`, `compare\index.html`; runs in `compare\runs\`) |
| `Start-Engram.ps1`, `muse-uncensored-m335-256k-engram.yaml` | the launcher and the profile without installing |
| `radiance-engram\` | plugin home: `architectures\museglimmer_ktq.dll` (with the graft hook), `kernels\engram_graft.dll` |
| `bundle\` | `engram-L1.json` (hash manifest, made by `make-engram-json.py`), donor `tokenizer.json`, `muse-id2b.bin` (Muse token bytes), `engram_graft_l1.safetensors` (adapter tensors), `muse-engram-l1.sidecar.rad` (the adapter's device weights as a weight sidecar of your model) |
| `data\` | the donor shard and tokenizer, the adapter, Muse's tokenizer files |
| `ref\` | the Python reference (pinned `run_engram_pytorch.py` + tests) and vector generators |
| `eval\`, `out\` | the A/B: QA sets, KLD corpus, runners and results |
| `harness\`, `profiles\`, `prompts\`, `homes\`, `logs\` | test tooling and test profiles |
| `DEVLOG.md` | every step, test and number |

Source: `Brilliance-src`, branch `engram-graft` (fork: github.com/Immortal-Web/Brilliance): `plugin\engram_graft\` (new),
`plugin\ktq\plugins\museglimmer_ktq\museglimmer_ktq.cpp` (every change under `#ifdef MUSE_ENGRAM_GRAFT`; the
stock build is unchanged), `win\cmake\BrillianceProjects.cmake`, `win\cmake\package.tsv`.

## Rebuild

```powershell
Set-Location "<root>\Brilliance-src"
& .\win\build.ps1 -Flavor hip -Target @('engram_graft','museglimmer_ktq_engram','eg_core_test','eg_gate_test')
```

Then copy `build-win\hip\radiance_home_engram\{architectures,kernels}\*.dll` into `engram-work\radiance-engram\`,
and run `Install-Engram.ps1` again to put them into Brilliance.
Tests: `build-win\hip\bin\eg_core_test.exe <engram-work\vec> <engram-work\bundle> --table` (host half against the
Python reference) and `eg_gate_test.exe <engram-work\vec\gate>` (device gate on the card).

## What it is good for

Measured on this PC (DEVLOG has each run):

| Test | What the graft did |
|---|---|
| English text prediction (docs, READMEs) | 0.5% better at alpha 1.0, 0.1% at 0.6: too small to notice in answers |
| Factual QA | no more right answers; the gains are format (a short "Melville" for "Herman Melville") |
| Korean source text (a translation A/B) | the gate fired on 2 of 3,467 Korean tokens: practically off |
| Code (an SVG drawing, with DFlash-2) | the gate fired 0 times in 5,544 tokens of SVG; all 362 firings were in the English reasoning |
| Where it fires at all | about 2% of tokens, mostly "the", "Let's", "be" and punctuation |
| Proofreading at alpha 1.0 | it changes what the model reads at a few strongly gated tokens: phantom typos |

| alpha | misreads (of 3 known spots) | text prediction vs off |
|---|---|---|
| 0.5 | 0 | no change |
| 0.6 | 0 | 0.10% better |
| 0.7 | 1 | 0.25% better |
| 0.75 | 2 | 0.32% better |
| 0.8 | 2 | 0.42% better |
| 0.9 | 3 | 0.44% better |
| 1.0 | 3 | 0.51% better |

Why so little: Engram is meant to be trained together with its model, so the model learns to rely on the
table. Here DeepSeek's table is grafted onto Muse through a small adapter after the fact; Muse never learned to
lean on it, and the table knows almost nothing about Korean or SVG. The port itself is exact; the idea needs a
model built for it. DFlash-2 is the feature that pays on this card (about 2.6x faster decoding), and the two
run together.

