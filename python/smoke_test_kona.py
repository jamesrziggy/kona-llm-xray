#!/usr/bin/env python3
"""
smoke_test_kona.py - Fast 1-second self-test verifying all C Kona IPC scripts (`kv_scan.k`, `watch_steer.k`, `mask.k`).

No model download or GPU required. Replace `target_placeholder` below with your compiled C Kona binary path
(or pass KONA_BIN=/path/to/k in your environment).
"""
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
from kipc import Kona, KonaError

# target_placeholder: this is where your target compiled C Kona binary (`k` / `k.exe`) path will go
KONA_BIN = Path(os.environ.get("KONA_BIN", "target_placeholder"))

if str(KONA_BIN) == "target_placeholder" or not KONA_BIN.exists():
    raise SystemExit(
        "[ERROR] Set KONA_BIN=/path/to/your/k (or replace `target_placeholder` in python/smoke_test_kona.py)."
    )


def run_server(script_rel: str, port: int):
    script_path = REPO_ROOT / script_rel
    proc = subprocess.Popen(
        [str(KONA_BIN), "-i", str(port), str(script_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(0.35)
    return proc, Kona(port=port)


def test_kv_scan():
    proc, k = run_server("scripts/kv_scan.k", 18511)
    try:
        rng = np.random.default_rng(42)
        M = rng.normal(5.0, 1.0, (32, 6))
        M[:, 1] = M[:, 0] * 1.4 + rng.normal(0.0, 0.08, 32)
        sc = k.get({"do": "scan", "nf": 32, "nc": 6, "mat": M.reshape(-1), "thr": 0.30})
        assert int(sc["wells"]) < 6
        ls = k.get({"do": "lsq", "nf": 32, "nc": 6, "X": M.reshape(-1), "y": 2.0 * M[:, 0] + 0.5})
        assert float(ls["r2"]) > 0.999
        sm = k.get({"do": "sim", "nr": 4, "nc": 6, "mat": M[:4].reshape(-1)})
        assert sm["sim"].shape == (16,)
        cs = k.get({"do": "cas", "n": 64, "m": 4, "p": rng.lognormal(0, 0.3, 64 * 4), "keep": 0.70})
        assert len(cs["keep1"]) == int(64 * 0.70)
        try:
            k.get({"do": "scan", "nf": 32})
            raise AssertionError("Door failed to reject malformed message")
        except KonaError:
            pass
        print("[PASS] scripts/kv_scan.k (scan, cas, lsq, sim + door validation)", flush=True)
    finally:
        k.close()
        proc.terminate()
        proc.wait()


def test_watch_steer():
    proc, k = run_server("scripts/watch_steer.k", 18512)
    try:
        starts = np.array([0, 10, 20, 30], dtype=np.int64)
        W = np.ones(40, dtype=np.float64)
        tg = np.repeat(np.arange(5, dtype=np.int64), 4)
        r0 = k.get({"do": "init", "starts": starts, "w": W, "tg": tg, "nc": 5, "nr": 20})
        assert int(r0["tens"]) == 4
        G = np.zeros(40, dtype=np.float64)
        for s in range(1, 13):
            G[0:10] = 0.5
            G[10:20] = 0.5 if (s % 2 == 1) else -0.5
            G[20:40] = 0.3
            W = W - 0.05 * G
            rs = k.get({"do": "step", "step": s, "w": W, "g": G})
        gm = rs["gmul"]
        assert gm[0] > 1.10 and gm[1] < 0.65, f"Unexpected gmul: {gm}"
        k.get({"do": "check", "loss": np.ones(20), "rt": np.zeros(20)})
        b = k.get({"do": "board", "step": 12, "vr": 0.95})
        assert "ctl" in b and "gmul" in b
        print("[PASS] scripts/watch_steer.k (init, step+gmul, check, board+ctl)", flush=True)
    finally:
        k.close()
        proc.terminate()
        proc.wait()


def test_mask():
    proc, k = run_server("scripts/mask.k", 18513)
    try:
        rng = np.random.default_rng(7)
        res = k.get({"do": "cas", "n": 100, "m": 5, "p": rng.lognormal(0, 0.3, 500), "keep": 0.70})
        assert len(res["keep1"]) == 70
        print("[PASS] scripts/mask.k (5-pass cascading masker)", flush=True)
    finally:
        k.close()
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    test_kv_scan()
    test_watch_steer()
    test_mask()
    print("ALL_SMOKE_TESTS_PASSED", flush=True)
