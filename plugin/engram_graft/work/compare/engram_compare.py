# SPDX-License-Identifier: Apache-2.0
"""Engram A/B for one prompt: paste a prompt, run it without and with the graft, compare.

A local page (http://127.0.0.1:8790, this machine only). Run:
  1. load Muse without the graft (your muse-uncensored-m335-256k profile, test port and context),
     answer the prompt greedily, unload;
  2. load it with the graft (alpha as chosen, engram-stats on, EG_GATE_DUMP into the run folder),
     answer the same prompt the same way, unload;
  3. compare the answers, and read the gate: on which tokens, how often and how strongly the memory
     was added (the dump has one line per token the model read: seq pos tok valid g bytes-hex);
  4. write a review prompt for another agent (both answers, the setup, what to check).
Every run is kept in engram-work/compare/runs/<time>/ (prompt, both answers, gate lines, review
prompt, logs, the two profiles).

It starts only its own radiance processes and refuses while any other radiance runs (your
Brilliance model must be stopped first: one card cannot hold two copies). It stops the ones it
started by their pid, also on Cancel and when you close it (Ctrl-C).

usage: python -I engram_compare.py [--port 8790] [--no-browser]
Standard library only: Brilliance's runtime\\python runs it (Engram-Compare.ps1 does that).
"""
from __future__ import annotations

import argparse
import atexit
import codecs
import json
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "harness"))
import srv  # noqa: E402  (harness/srv.py: start/stop radiance.exe, running_radiance)

ROOT = WORK.parent
APP = ROOT / "Brilliance" / "app"
USER_PROFILE = APP / "user" / "profiles" / "muse-uncensored-m335-256k.yaml"
BUNDLE = WORK / "bundle"
RUNS = HERE / "runs"
MODEL_ID = "muse-glimmer-1.5"
SERVER_PORT = 8011

DEFAULTS = {"max_tokens": 0, "effort": "low", "alpha": "0.6", "ctx": 32768, "dflash": False}   # max_tokens 0: auto
EFFORTS = ("low", "medium", "high")
ALPHAS = ("0.5", "0.6", "1.0")   # the page offers 0.6 and 1.0 (DEVLOG: strength sweep)
ENGRAM_GIB = 0.16   # the adapter's device weights (two 6144 x 6656 bf16 matrices)
# The control panel's memory model (Brilliance/ui/config.json), so both pages agree on what fits.
MEM_DEFAULTS = {"cardTotalGiB": 15.92, "trunkGiB": 10.95, "withDrafterGiB": 12.9, "kvKiBPerToken": 6.6,
                "otherGiB": 0.64, "engineReserveGiB": 1.05}
KV_LINE = re.compile(r"kv: the pool backs (\d+)% of the worst case \((\d+) sequences? all at (\d+) tokens\)")


def mem_cfg() -> dict:
    cfg = dict(MEM_DEFAULTS)
    try:
        got = json.loads((ROOT / "Brilliance" / "ui" / "config.json").read_text(encoding="utf-8-sig"))
        cfg.update({k: float(got[k]) for k in MEM_DEFAULTS if k in got})
    except (OSError, ValueError, TypeError):
        pass
    return cfg


def read_gpu() -> dict:
    """Dedicated VRAM in use on the busiest adapter, and the biggest users (Windows' GPU counters)."""
    ps = ("$s = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Dedicated Usage' "
          "-ErrorAction SilentlyContinue).CounterSamples; "
          "$a = $s | Where-Object { $_.Path -like '*adapter memory*' } | Sort-Object CookedValue -Descending | Select-Object -First 1; "
          "$l = [regex]::Match($a.InstanceName, 'luid_0x[0-9a-f]+_0x[0-9a-f]+').Value; $per = @{}; "
          "foreach ($x in ($s | Where-Object { $_.Path -like '*process memory*' -and $_.InstanceName -like \"*$l*\" })) { "
          "$m = [regex]::Match($x.InstanceName, 'pid_(\\d+)'); if ($m.Success) { $per[[int]$m.Groups[1].Value] += $x.CookedValue } }; "
          "$apps = @($per.Keys | ForEach-Object { [pscustomobject]@{ name = (Get-Process -Id $_ -ErrorAction SilentlyContinue).Name; gib = [math]::Round($per[$_] / 1GB, 2) } } | "
          "Where-Object { $_.name -and $_.name -ne 'dwm' -and $_.gib -ge 0.05 } | Sort-Object gib -Descending | Select-Object -First 5); "
          "[pscustomobject]@{ used = [math]::Round($a.CookedValue / 1GB, 3); apps = $apps } | ConvertTo-Json -Compress -Depth 3")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                           capture_output=True, text=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        d = json.loads(r.stdout.strip() or "{}")
        apps = d.get("apps") or []
        if isinstance(apps, dict):
            apps = [apps]
        return {"usedGiB": float(d.get("used") or 0.0), "apps": apps, "at": time.time()}
    except (subprocess.SubprocessError, ValueError, OSError):
        return {"usedGiB": None, "apps": [], "at": time.time()}


def plan(ctx: int, dflash: bool, used: float | None) -> dict:
    """The control panel's Get-Plan for the run with Engram (the tighter one); both runs use its batch
    and headroom, so prefill is chunked the same way in both."""
    c = mem_cfg()
    used = 1.5 if used is None else used
    w = (c["withDrafterGiB"] if dflash else c["trunkGiB"]) + ENGRAM_GIB
    spare = c["cardTotalGiB"] - used - c["engineReserveGiB"] - w - ctx * c["kvKiBPerToken"] / 1048576 - c["otherGiB"]
    batch, extra = 512, 0.0
    if dflash:
        if spare >= 0.70:
            batch, extra = 1024, 0.13
    else:
        batch = 1024
        if spare >= 1.20:
            batch, extra = 2048, 0.28
    headroom = int(min(640, max(128, ((spare - extra) - 0.15) * 1024)))
    return {"batch": batch, "headroom": headroom, "spareGiB": round(spare - extra, 2)}


def graft_home() -> Path:
    """The installed plugin home (Install-Engram.ps1) if there is one, else engram-work's own."""
    installed = APP / "share" / "radiance-engram"
    if (installed / "kernels" / "engram_graft.dll").is_file():
        return installed
    return WORK / "radiance-engram"


# ------------------------------------------------------------------ profiles

def make_profiles(run: Path, alpha: str, ctx: int, dflash: bool, pl: dict) -> tuple[Path, Path]:
    text = USER_PROFILE.read_text(encoding="utf-8")
    for pat, new in ((r"(?m)^  port: \d+\n", f"  port: {SERVER_PORT}\n"),
                     (r"(?m)^    max-model-len: \d+\n", f"    max-model-len: {ctx}\n"),
                     (r"(?m)^  gpu-headroom-mib: \d+\n", f"  gpu-headroom-mib: {pl['headroom']}\n"),
                     (r"(?m)^    max-num-batched-tokens: \d+\n", f"    max-num-batched-tokens: {pl['batch']}\n"),
                     (r"(?m)^    num-speculative-tokens: \S+\n",
                      f"    num-speculative-tokens: {'auto' if dflash else 0}\n")):
        text, n = re.subn(pat, new, text, count=1)
        if n != 1:
            raise RuntimeError(f"{USER_PROFILE.name}: no single line matching {pat!r}")
    if "radiance-home" in text or re.search(r"(?m)^  kernels:", text):
        raise RuntimeError(f"{USER_PROFILE.name} sets radiance-home or kernels; this tool sets those itself")
    head = (f"# engram-compare test copy of {USER_PROFILE.name}: port {SERVER_PORT}, max-model-len {ctx}, "
            f"DFlash-2 {'on' if dflash else 'off'}, batch {pl['batch']}, headroom {pl['headroom']} MiB\n")
    off = run / "off.yaml"
    off.write_text(head + text, encoding="utf-8", newline="\n")
    model = re.findall(r"(?m)^    model: .*\n", text)
    if len(model) != 1:
        raise RuntimeError(f"{USER_PROFILE.name} needs exactly one model entry")
    side = (BUNDLE / "muse-engram-l1.sidecar.rad").as_posix()
    on_text = text.replace(model[0], model[0]
                           + f"    weight-sidecar: \"{side}\"\n"
                           + "    plugin-options:\n"
                           + f"      museglimmer_ktq: {{ engram-graft: \"{BUNDLE.as_posix()}\", "
                           + f"engram-alpha: {alpha}, engram-stats: true }}\n", 1)
    on = run / "on.yaml"
    on.write_text(head.replace("test copy", "test copy (Engram graft on)") + on_text, encoding="utf-8", newline="\n")
    return off, on


# ------------------------------------------------------------------ the gate dump

def read_gate(path: Path, start: int, prompt_tokens: int) -> tuple[list[str], dict]:
    """The dump's lines from byte `start` on (the request's), and what they say."""
    if not path.is_file():
        return [], {"error": "no gate dump was written (the graft did not run?)"}
    with open(path, "rb") as f:
        f.seek(start)
        raw = f.read().decode("ascii", errors="replace")
    lines = [l for l in raw.splitlines() if l.strip()]
    rows, notes = [], []
    for l in lines:
        if l.startswith("#"):
            notes.append(l[1:].strip())
            continue
        p = l.split(" ", 5)
        if len(p) < 5:
            continue
        rows.append((int(p[0]), int(p[1]), int(p[2]), p[3] == "1", float(p[4]),
                     bytes.fromhex(p[5].strip()) if len(p) > 5 and p[5].strip() else b""))
    rows.sort(key=lambda r: r[1])   # one request at a time (max-num-seqs 1): positions are unique
    tokens = []
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    for seq, pos, tok, valid, g, b in rows:
        tokens.append({"t": dec.decode(b), "g": round(g, 4) if valid else 0.0, "v": valid,
                       "p": 0 if pos < prompt_tokens else 1, "pos": pos})

    def part(sel):
        sel = list(sel)
        win = [t for t in sel if t["v"]]
        fired = [t for t in win if t["g"] > 0]
        return {"rows": len(sel), "windows": len(win), "fired": len(fired),
                "pct": round(100.0 * len(fired) / len(win), 2) if win else 0.0,
                "mean_g": round(sum(t["g"] for t in fired) / len(fired), 4) if fired else 0.0,
                "max_g": round(max((t["g"] for t in fired), default=0.0), 4)}

    # Context for the strongest firings: the text read up to and including that token.
    top = []
    order = sorted((i for i, t in enumerate(tokens) if t["g"] > 0), key=lambda i: -tokens[i]["g"])[:20]
    for i in order:
        ctx = "".join(t["t"] for t in tokens[max(0, i - 12):i])
        top.append({"t": tokens[i]["t"], "g": tokens[i]["g"], "ctx": ctx[-60:],
                     "part": "generated" if tokens[i]["p"] else "prompt", "pos": tokens[i]["pos"]})
    return lines, {"prompt": part(t for t in tokens if t["p"] == 0),
                   "gen": part(t for t in tokens if t["p"] == 1),
                   "all": part(tokens), "tokens": tokens, "top": top, "notes": notes[:5]}


# ------------------------------------------------------------------ one run

class Cancelled(Exception):
    pass


class Job:
    STAGES = ["Check nothing else is running", "Load without Engram", "Answer without Engram",
              "Unload", "Load with Engram", "Answer with Engram", "Unload", "Compare"]

    def __init__(self, settings: dict):
        self.settings = settings
        self.stage = 0
        self.stage_t0 = time.time()
        self.t0 = time.time()
        self.times: list[float] = []
        self.log: list[str] = []
        self.result: dict | None = None
        self.error: str | None = None
        self.done = False
        self.cancel = threading.Event()
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.id = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run = RUNS / self.id
        self.room: dict = {}   # per side: what the engine actually gave this run (context, KV room, VRAM)

    # -- bookkeeping
    def say(self, msg: str) -> None:
        line = f"{time.time() - self.t0:6.1f}s  {msg}"
        print(line, flush=True)
        self.log.append(line)

    def next(self, check: bool = True) -> None:
        if check and self.cancel.is_set():
            raise Cancelled()
        self.times.append(round(time.time() - self.stage_t0, 1))
        self.stage += 1
        self.stage_t0 = time.time()

    def state(self) -> dict:
        return {"id": self.id, "stage": self.stage, "stages": self.STAGES, "times": self.times,
                "stage_secs": round(time.time() - self.stage_t0, 1), "secs": round(time.time() - self.t0, 1),
                "log": self.log[-40:], "done": self.done, "error": self.error, "room": self.room,
                "plan": getattr(self, "plan", None),
                "settings": {k: self.settings[k] for k in ("ctx", "max_tokens", "dflash", "alpha", "effort")},
                "result": self.result}

    # -- server
    def start_server(self, profile: Path, graft: bool, log: Path) -> float:
        t = time.time()
        env, homes, kernels = {}, [], ""
        if graft:
            homes, kernels = [str(graft_home())], "engram_graft"
            env["EG_GATE_DUMP"] = str(self.run / "gate-all.txt")
        # srv.start waits for /v1/models; do the wait here instead, so Cancel can interrupt it.
        self.proc = srv.start(str(profile), homes, SERVER_PORT, str(log), kernels, env, wait=False)
        self.say(f"radiance pid {self.proc.pid} loading ({'with' if graft else 'without'} Engram, log {log.name})")
        while True:
            if self.cancel.is_set():
                raise Cancelled()
            if self.proc.poll() is not None:
                raise RuntimeError(f"radiance exited ({self.proc.returncode}) while loading; see {log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/v1/models", timeout=3) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(1.5)
        secs = time.time() - t
        self.room["on" if graft else "off"] = self.read_room(log)
        rm = self.room["on" if graft else "off"]
        self.say(f"ready after {secs:.0f}s: context {rm.get('ctx')}, KV room {rm.get('kv_tokens')} tokens"
                 f" ({rm.get('kv_pct')}%), {rm.get('vram_gib')} GiB VRAM held")
        return secs

    def read_room(self, log: Path) -> dict:
        """The context the server took, how many tokens its KV pool backs, and what it holds on the card."""
        out: dict = {"ctx": self.settings["ctx"]}
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/v1/models", timeout=5) as r:
                m = (json.loads(r.read()).get("data") or [{}])[0]
            out["ctx"] = m.get("max_model_len") or out["ctx"]
            if m.get("vram_bytes_per_card"):
                out["vram_gib"] = round(m["vram_bytes_per_card"] / 2**30, 2)
        except (OSError, ValueError):
            pass
        try:
            hit = KV_LINE.search(log.read_text(encoding="utf-8", errors="replace"))
            if hit:
                pct, at = min(100, int(hit[1])), int(hit[3])
                out["kv_pct"], out["kv_tokens"] = pct, int(at * pct / 100)
        except OSError:
            pass
        return out

    def stop_server(self) -> None:
        p, self.proc = self.proc, None
        if not p or p.poll() is not None:
            return
        srv.stop(p.pid)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.say(f"radiance pid {p.pid} did not exit after Ctrl-Break; ending it")
            p.kill()
            p.wait(timeout=30)
        self.say(f"radiance pid {p.pid} stopped")

    def ask(self) -> dict:
        s = self.settings
        msgs = ([{"role": "system", "content": s["system"]}] if s["system"].strip() else []) + \
               [{"role": "user", "content": s["prompt"]}]
        body = {"model": MODEL_ID, "messages": msgs, "temperature": 0,
                "top_k": 1, "seed": 1, "reasoning_effort": s["effort"]}
        if s["max_tokens"]:
            body["max_tokens"] = s["max_tokens"]   # else the server's auto: until done or the context is full
        result: dict = {}

        def call():
            try:
                result["r"] = srv.post(SERVER_PORT, "/v1/chat/completions", body, timeout=6 * 3600)
            except BaseException as e:  # noqa: BLE001
                result["e"] = e
        t = time.time()
        th = threading.Thread(target=call, daemon=True)
        th.start()
        while th.is_alive():
            if self.cancel.is_set():
                raise Cancelled()
            th.join(0.5)
        if "e" in result:
            e = result["e"]
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:400]   # an HTTPError carries the server's reason
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"the request failed: {e} {detail}".strip())
        r = result["r"]
        secs = time.time() - t
        ch = r["choices"][0]
        msg = ch.get("message") or {}
        usage = r.get("usage") or {}
        out = {"answer": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
               "finish": ch.get("finish_reason"), "usage": usage, "secs": round(secs, 2)}
        n = usage.get("completion_tokens") or 0
        self.say(f"{usage.get('prompt_tokens')} prompt tokens, {n} generated in {secs:.1f}s "
                 f"({n / secs if secs else 0:.1f} tok/s), finish {out['finish']}")
        return out

    # -- the whole thing
    def go(self) -> None:
        try:
            self._go()
        except Cancelled:
            self.error = "Cancelled."
            self.say("cancelled")
        except BaseException as e:  # noqa: BLE001 (srv.start raises SystemExit)
            self.error = str(e) or type(e).__name__
            self.say("error: " + self.error)
            traceback.print_exc()
        finally:
            try:
                self.stop_server()
            except Exception as e:  # noqa: BLE001
                self.say(f"could not stop radiance: {e}")
            self.done = True

    def _go(self) -> None:
        s = self.settings
        others = srv.running_radiance()
        if others:
            raise RuntimeError(f"A model is already running (radiance pid {', '.join(map(str, others))}). "
                               "Stop it in Brilliance first: the card cannot hold two copies.")
        for need in (USER_PROFILE, BUNDLE / "muse-engram-l1.sidecar.rad", graft_home() / "kernels" / "engram_graft.dll"):
            if not need.is_file():
                raise RuntimeError(f"missing {need}")
        self.run.mkdir(parents=True, exist_ok=True)
        (self.run / "prompt.txt").write_text(s["prompt"], encoding="utf-8")
        if s["system"].strip():
            (self.run / "system.txt").write_text(s["system"], encoding="utf-8")
        self.plan = plan(s["ctx"], s["dflash"], s.get("used"))
        off_yaml, on_yaml = make_profiles(self.run, s["alpha"], s["ctx"], s["dflash"], self.plan)
        self.say(f"plan: context {s['ctx']}, DFlash-2 {'on' if s['dflash'] else 'off'}, batch {self.plan['batch']}, "
                 f"headroom {self.plan['headroom']} MiB (estimated spare with Engram {self.plan['spareGiB']} GiB)")
        self.next()

        off_load = self.start_server(off_yaml, False, self.run / "off.log")
        self.next()
        off = self.ask()
        off["load_secs"] = round(off_load, 1)
        off["room"] = self.room.get("off", {})
        self.next()
        self.stop_server()
        self.next()

        on_load = self.start_server(on_yaml, True, self.run / "on.log")
        dump = self.run / "gate-all.txt"
        start = dump.stat().st_size if dump.is_file() else 0
        self.next()
        on = self.ask()
        on["load_secs"] = round(on_load, 1)
        on["room"] = self.room.get("on", {})
        self.next()
        self.stop_server()
        self.next()

        lines, gate = read_gate(dump, start, (on["usage"] or {}).get("prompt_tokens") or 0)
        (self.run / "gate.txt").write_text(
            "# seq pos tok valid g token-bytes-hex  (the request's lines; gate-all.txt has the server's whole life)\n"
            + "\n".join(lines) + "\n", encoding="utf-8")
        same = off["answer"] == on["answer"]
        div = None
        if not same:
            a, b = off["answer"], on["answer"]
            div = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        self.result = {"id": self.id, "settings": {**{k: s[k] for k in ("max_tokens", "effort", "alpha", "ctx", "dflash")},
                                                   "batch": self.plan["batch"], "headroom": self.plan["headroom"]},
                       "prompt": s["prompt"], "system": s["system"], "off": off, "on": on,
                       "identical": same, "reasoning_identical": off["reasoning"] == on["reasoning"],
                       "diverge_at": div, "gate": gate, "run_dir": str(self.run)}
        (self.run / "off.txt").write_text(off["answer"], encoding="utf-8")
        (self.run / "on.txt").write_text(on["answer"], encoding="utf-8")
        if off["reasoning"] or on["reasoning"]:
            (self.run / "off-reasoning.txt").write_text(off["reasoning"], encoding="utf-8")
            (self.run / "on-reasoning.txt").write_text(on["reasoning"], encoding="utf-8")
        (self.run / "result.json").write_text(json.dumps(self.result, ensure_ascii=False, indent=1), encoding="utf-8")
        g = gate.get("gen") or {}
        self.say(f"answers {'identical' if same else 'differ from character %d' % div}; gate fired on "
                 f"{g.get('pct', 0)}% of generated tokens; saved in {self.run}")
        self.next(check=False)


# ------------------------------------------------------------------ the page

class App:
    def __init__(self):
        self.job: Job | None = None
        self.lock = threading.Lock()
        self.gpu = {"usedGiB": None, "apps": [], "at": 0.0}
        threading.Thread(target=self._watch_gpu, daemon=True).start()

    def _watch_gpu(self) -> None:
        """Read the card every 8 s while no comparison runs (during one, our own model would be counted)."""
        while True:
            if not (self.job and not self.job.done):
                self.gpu = read_gpu()
            time.sleep(8)

    def run(self, body: dict) -> dict:
        prompt = str(body.get("prompt") or "")
        if not prompt.strip():
            raise ValueError("Paste a prompt first.")
        try:
            max_tokens = int(body.get("max_tokens") or 0)
            ctx = int(body.get("ctx") or DEFAULTS["ctx"])
        except (TypeError, ValueError):
            raise ValueError("Max tokens and context must be whole numbers.")
        effort = str(body.get("effort") or DEFAULTS["effort"])
        alpha = str(body.get("alpha") or DEFAULTS["alpha"])
        dflash = bool(body.get("dflash"))
        if not 8192 <= ctx <= 262144 or ctx % 1024:
            raise ValueError("Context: 8K to 256K tokens, in steps of 1K.")
        if max_tokens and not 16 <= max_tokens < ctx:
            raise ValueError("Max tokens: leave it empty for auto, or 16 up to the context size.")
        if effort not in EFFORTS or alpha not in ALPHAS:
            raise ValueError("Unknown reasoning effort or alpha.")
        with self.lock:
            if self.job and not self.job.done:
                raise ValueError("A comparison is already running.")
            self.job = Job({"prompt": prompt, "system": str(body.get("system") or ""), "max_tokens": max_tokens,
                            "effort": effort, "alpha": alpha, "ctx": ctx, "dflash": dflash,
                            "used": self.gpu.get("usedGiB")})
            threading.Thread(target=self.job.go, daemon=True).start()
            return {"ok": True, "id": self.job.id}

    def state(self) -> dict:
        j = self.job
        busy = bool(j and not j.done)
        return {"job": j.state() if j else None, "defaults": DEFAULTS, "efforts": EFFORTS, "alphas": ALPHAS,
                "graft_home": str(graft_home()), "runs": list_runs(),
                "mem": {**self.gpu, "cfg": mem_cfg(), "engramGiB": ENGRAM_GIB, "busy": busy,
                        "others": srv.running_radiance() if not busy else []}}

    def cancel(self) -> dict:
        if self.job and not self.job.done:
            self.job.cancel.set()
        return {"ok": True}

    def shutdown(self) -> None:
        j = self.job
        if j and not j.done:
            j.cancel.set()
            try:
                j.stop_server()
            except Exception:  # noqa: BLE001
                pass


def list_runs() -> list[dict]:
    out = []
    if RUNS.is_dir():
        for d in sorted(RUNS.iterdir(), reverse=True)[:30]:
            if (d / "result.json").is_file():
                try:
                    first = (d / "prompt.txt").read_text(encoding="utf-8").strip().splitlines()[0][:90]
                except (OSError, IndexError):
                    first = ""
                out.append({"id": d.name, "title": first})
    return out


def make_handler(app: App, port: int):
    page = HERE / "index.html"
    origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet
            pass

        def send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj, code: int = 200) -> None:
            self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self.send(200, page.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self.json(app.state())
            m = re.fullmatch(r"/api/run/(\d{8}-\d{6})", self.path)
            if m and (RUNS / m[1] / "result.json").is_file():
                return self.send(200, (RUNS / m[1] / "result.json").read_bytes(), "application/json; charset=utf-8")
            self.send(404, b"not found", "text/plain")

        def do_POST(self):
            # Only this page: a JSON body (other sites cannot send one without a CORS preflight, which
            # this server never answers) and, when the browser says where it comes from, this origin.
            if (self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json"
                    or (self.headers.get("Origin") and self.headers["Origin"] not in origins)):
                return self.json({"error": "refused"}, 403)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                if self.path == "/api/run":
                    return self.json(app.run(body))
                if self.path == "/api/cancel":
                    return self.json(app.cancel())
            except ValueError as e:
                return self.json({"error": str(e)}, 400)
            self.send(404, b"not found", "text/plain")

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    app = App()
    atexit.register(app.shutdown)
    if hasattr(signal, "SIGBREAK"):
        # Closing this console window (or Ctrl-Break) arrives as SIGBREAK: stop the model first.
        def on_break(*_):
            app.shutdown()
            raise SystemExit(0)
        signal.signal(signal.SIGBREAK, on_break)
    httpd = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(app, a.port))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Engram compare: {url}  (Ctrl-C here to close it; it stops any model it started)", flush=True)
    print(f"graft plugin home: {graft_home()}", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("closing", flush=True)
    finally:
        app.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
