# SPDX-License-Identifier: Apache-2.0
"""Start / stop the installed radiance.exe on a test profile, and run greedy prompt sets.

The live install (Brilliance/) is only read and its binaries run: the profile, the plugin homes and
the logs all live under engram-work/. The environment mirrors what `serve.ps1 <profile> -WhatIf`
printed for the user's profile (HIP_VISIBLE_DEVICES, BRILLIANCE_SERVER_*), plus RADIANCE_HOME with
our home(s) first and the stock home last.

  python srv.py start --profile P.yaml --home H1 [--home H2] [--kernels extra] --port 8011 --log L
  python srv.py stop --pid N
  python srv.py greedy --port 8011 --prompts prompts.jsonl --out out.jsonl [--max-tokens 96]
  python srv.py once --profile P.yaml [--home H] [--kernels K] [--env K=V] --log L -- ARGS...
      runs radiance once with --config P.yaml ARGS (e.g. --kld-record DIR --kld-corpus F) and waits
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "Brilliance" / "app"
EXE = APP / "bin" / "radiance.exe"
STOCK_HOME = APP / "share" / "radiance"
KERNELS = "libr4d_museglimmer,ktqi,libr4d,libavx,libgeneric,libref,spechub"


def running_radiance() -> list[int]:
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq radiance.exe", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
    pids = []
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) > 1 and parts[0].lower().startswith("radiance"):
            pids.append(int(parts[1]))
    return pids


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 900.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def start(profile: str, homes: list[str], port: int, log: str, extra_kernels: str = "",
          env_extra: dict | None = None, wait: bool = True, args: list[str] | None = None) -> subprocess.Popen:
    others = running_radiance()
    if others:
        raise SystemExit(f"a radiance is already running (pid {others}); not starting another")
    env = dict(os.environ)
    env.update({
        "HIP_VISIBLE_DEVICES": "0",
        "BRILLIANCE_SERVER_HOST": "127.0.0.1",
        "BRILLIANCE_SERVER_PORT": str(port),
        "BRILLIANCE_SERVER_API_KEY": "off",
        "BRILLIANCE_SERVER_KERNELS": KERNELS + ("," + extra_kernels if extra_kernels else ""),
        "BRILLIANCE_HF_CACHE": str(ROOT / "Brilliance" / "models"),
        "RADIANCE_HOME": ";".join([str(Path(h).resolve()) for h in homes] + [str(STOCK_HOME)]),
    })
    if env_extra:
        env.update(env_extra)
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = 0   # SW_HIDE
    lf = open(log, "ab")
    proc = subprocess.Popen([str(EXE), "--config", str(Path(profile).resolve())] + (args or []),
                            cwd=str(APP), env=env,
                            stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=si)
    print(f"started radiance pid {proc.pid} on port {port}, log {log}", flush=True)
    if wait and not wait_ready(port, proc):
        rc = proc.poll()
        raise SystemExit(f"radiance pid {proc.pid} did not become ready (exit {rc}); see {log}")
    return proc


def stop(pid: int) -> int:
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(APP / "tools" / "stop-server.ps1"), "-ProcessId", str(pid)],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    return r.returncode


def post(port: int, path: str, body: dict, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def greedy(port: int, prompts: list[dict], max_tokens: int) -> list[dict]:
    out = []
    for p in prompts:
        t0 = time.time()
        if "messages" in p:
            body = {"model": "muse-glimmer-1.5", "messages": p["messages"], "max_tokens": max_tokens,
                    "temperature": 0, "top_k": 1, "seed": 1, "reasoning_effort": p.get("effort", "low")}
            r = post(port, "/v1/chat/completions", body)
            msg = r["choices"][0]["message"]
            text = (msg.get("reasoning_content") or "") + "\n<<answer>>\n" + (msg.get("content") or "")
        else:
            body = {"model": "muse-glimmer-1.5", "prompt": p["prompt"], "max_tokens": max_tokens,
                    "temperature": 0, "top_k": 1, "seed": 1}
            r = post(port, "/v1/completions", body)
            text = r["choices"][0]["text"]
        dt = time.time() - t0
        out.append({"id": p.get("id"), "text": text, "usage": r.get("usage"), "secs": round(dt, 3)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--profile", required=True)
    s.add_argument("--home", action="append", default=[])
    s.add_argument("--kernels", default="")
    s.add_argument("--port", type=int, default=8011)
    s.add_argument("--log", required=True)
    s.add_argument("--env", action="append", default=[], help="KEY=VALUE")
    o = sub.add_parser("once")
    o.add_argument("--profile", required=True)
    o.add_argument("--home", action="append", default=[])
    o.add_argument("--kernels", default="")
    o.add_argument("--log", required=True)
    o.add_argument("--env", action="append", default=[], help="KEY=VALUE")
    o.add_argument("args", nargs=argparse.REMAINDER)
    t = sub.add_parser("stop")
    t.add_argument("--pid", type=int, required=True)
    g = sub.add_parser("greedy")
    g.add_argument("--port", type=int, default=8011)
    g.add_argument("--prompts", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--max-tokens", type=int, default=96)
    a = ap.parse_args()
    if a.cmd == "start":
        env = dict(kv.split("=", 1) for kv in a.env)
        p = start(a.profile, a.home, a.port, a.log, a.kernels, env)
        print(f"READY pid={p.pid}", flush=True)
    elif a.cmd == "once":
        env = dict(kv.split("=", 1) for kv in a.env)
        extra = [x for x in a.args if x != "--"]
        t0 = time.time()
        p = start(a.profile, a.home, 8011, a.log, a.kernels, env, wait=False, args=extra)
        rc = p.wait()
        print(f"radiance pid {p.pid} exited {rc} after {time.time() - t0:.0f}s; log {a.log}", flush=True)
        sys.exit(rc)
    elif a.cmd == "stop":
        sys.exit(stop(a.pid))
    elif a.cmd == "greedy":
        prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
        res = greedy(a.port, prompts, a.max_tokens)
        with open(a.out, "w", encoding="utf-8") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{len(res)} prompts -> {a.out}; total {sum(r['secs'] for r in res):.1f}s")


if __name__ == "__main__":
    main()
