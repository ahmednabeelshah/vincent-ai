"""pytest plugin for CI runners: report resource use and stop cleanly before the runner VM thrashes.

Loaded only by the GPT-OSS CI steps (``PYTHONPATH=scripts python -m pytest -p ci_memguard ...``); it changes no test.
At session start it prints the CPU, whether torch's oneDNN has native BF16 GEMM, and total memory. Every
``CI_MEMGUARD_INTERVAL`` seconds (default 30) it prints the process RSS, the system's available memory and swap use,
and the test that is running. If available memory falls below ``CI_MEMGUARD_MIN_AVAIL_MB`` (default 400) it prints
the running test and exits with status 3, so the job fails with a log instead of the hosted runner being lost.
"""
from __future__ import annotations

import os
import sys
import threading
import time

_current = {"test": "<collection>"}
# pytest's fd-level capture redirects fd 2 while tests run; -p plugins are imported before capture starts,
# so keep a duplicate of the real stderr for the reports
try:
    _ERR = os.fdopen(os.dup(2), "w", buffering=1)
except OSError:
    _ERR = sys.__stderr__


def _meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                k, v = ln.split(":", 1)
                out[k] = int(v.split()[0]) // 1024          # MiB
    except OSError:
        pass
    return out


def _rss_mb():
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 2 ** 20
    except OSError:
        return -1


def _say(msg):
    _ERR.write(f"[memguard {time.strftime('%H:%M:%S')}] {msg}\n")
    _ERR.flush()


def _watch(interval, min_avail):
    last = 0.0
    while True:
        time.sleep(1.0)
        m = _meminfo()
        avail = m.get("MemAvailable", 1 << 30)
        swap = m.get("SwapTotal", 0) - m.get("SwapFree", 0)
        line = f"rss={_rss_mb()}MiB avail={avail}MiB swap_used={swap}MiB test={_current['test']}"
        if avail < min_avail:
            _say("LOW MEMORY, stopping before the runner thrashes: " + line)
            os._exit(3)
        if time.monotonic() - last >= interval:
            last = time.monotonic()
            _say(line)


def pytest_configure(config):
    cpu = "?"
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), "?")
    except OSError:
        pass
    try:
        import torch
        bf16 = torch.ops.mkldnn._is_mkldnn_bf16_supported()
    except Exception as e:                                  # diagnostic only
        bf16 = f"unknown ({type(e).__name__})"
    m = _meminfo()
    _say(f"cpu={cpu} cores={os.cpu_count()} native_bf16_gemm={bf16} "
         f"mem_total={m.get('MemTotal')}MiB swap_total={m.get('SwapTotal')}MiB")
    interval = float(os.environ.get("CI_MEMGUARD_INTERVAL", "30"))
    min_avail = int(os.environ.get("CI_MEMGUARD_MIN_AVAIL_MB", "400"))
    threading.Thread(target=_watch, args=(interval, min_avail), daemon=True).start()


def pytest_runtest_logstart(nodeid, location):
    _current["test"] = nodeid
