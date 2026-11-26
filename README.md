# kona-llm-xray

Real **C Kona (`k`)** scripts and a zero-copy Python IPC bridge (`kipc.py`) for live transformer telemetry, KV-cache X-raying, 5-pass cascading fluff masking, and closed-loop training control.

> **Important:** Upstream C Kona source code and compiled binaries (`k` / `k.exe`) are **intentionally NOT included** in this repository. Build C Kona separately from upstream (instructions below) and point `target_placeholder` to your compiled binary.

---

## 1. Building Upstream C Kona (Not Bundled)

These scripts target **real C Kona** (the C implementation of K3, not Rust ports or Python reimplementations):

```bash
# Clone and build upstream C Kona outside this repository
git clone https://github.com/kevinlawler/kona.git
cd kona
make
# Your compiled binary is now at: ./k   (or ./k.exe on Windows/MinGW)
```

Verify it boots:

```bash
./k -e '1+1'
```

Every script in this repository marks paths you must fill in with **`target_placeholder`** (annotated in comments as *where your target goes*). You can either replace `target_placeholder` directly in the script or pass environment variables / CLI flags (`KONA_BIN`, `MODEL_TARGET`, `OUTPUT_DIR`).

---

## 2. How to Use C Kona Properly (Hard-Won Rules)

C Kona is extraordinarily fast on dense numeric arrays (`float64` / `int64`), which makes it ideal as a live sidecar watching PyTorch training or inference. However, C Kona has strict runtime traps that will freeze or corrupt a live IPC session if ignored. **Every `.k` script in `scripts/` follows these 7 rules:**

1. **Run C Kona in localhost IPC server mode (`-i`) and lock down one-way messages (`.m.s`):**
   ```bash
   /path/to/k -i 18442 scripts/kv_scan.k
   ```
   - Always bind/connect on `127.0.0.1` only.
   - Always define `.m.s: {[d] lz: 0; 0}` so one-way (`3:`) messages are ignored rather than executed as raw K commands.

2. **Validate every incoming IPC message at the door with `4:`:**
   - If a runtime error happens deep inside `.m.g`, C Kona drops to its interactive debug prompt and every subsequent IPC call receives `nil` (hanging or aborting your run).
   - Check `5=4:d` (dictionary), `4=4:d[\`do]` (symbol), and every field's exact type (`1` int64 atom, `2` float64 atom, `-1` int64 vector, `-2` float64 vector) + length before touching the data. Refuse malformed payloads cleanly via `.,(\`bad;"reason")`.

3. **Keep EVERY symbol and dictionary key `<= 7` characters:**
   - C Kona reads 8-byte-padded symbols over IPC but writes symbols longer than 7 characters unpadded (`src/0.c`), which breaks binary reply decoding.
   - `kipc.py` enforces `len(sym) <= 7` on send to catch this immediately.

4. **Start every function with `lz: 0;` and avoid `x`, `y`, `z` as local variable names:**
   - Prevents implicit-argument (`x`/`y`/`z`) shadowing bugs inside multi-argument functions.
   - Inside anonymous lambdas, declare an explicit argument name (e.g., `{[a] up@a}`) rather than relying on implicit `x`.
   - Note that nested lambdas inside functions do not capture outer local variables in C Kona; use globals (`::`) or pass values explicitly.

5. **Never write nested `<` comparisons — use `>` instead:**
   - C Kona's vector comparison path (`src/vc.c`) can swap operand sides on nested `<`. Always rewrite `a < b` as `b > a`.

6. **Return numeric columns only — no string building in loops, no functions in lists, inline hot updates:**
   - Building small formatted strings inside repeated IPC checks leaks 64-byte pool blocks in C Kona and can crash long runs. Send raw `int64` / `float64` vectors back to Python and format display strings in Python.
   - Never store functions inside K lists.
   - Keep repeated probe-state updates inline inside `chk` rather than calling a helper closure (avoids ~4 MB/check retention).

7. **Always test structure against a luck-line / shuffled null:**
   - Whenever scanning correlations, gravity wells (`scan`), or linear readouts (`lsq`), run the exact same C Kona verb on a time-shuffled or label-shuffled control to verify real signal vs. chance.

---

## 3. Repository Layout

| File | Role |
|---|---|
| `scripts/kv_scan.k` | Live KV-cache X-ray IPC server (`scan` converge-roll gravity wells + diff-correlation `C`, `cas` 5-pass cascading core/outliers, `lsq` linear readout + `R²`, `sim` cosine matrix). |
| `scripts/watch_steer.k` | Live training watcher + 5-pass cascading fluff masker (`cas`) + closed-loop per-group gradient multipliers (`gmul`) and 9-knob macro controller (`ctl`). |
| `scripts/watch_del.k` | Live training watcher supporting sparse/pruned weight tables (`ri`), softmax push/pull mass, and per-head attention metrics (sink, prev-token, lookback distance, copy/induction, entropy). |
| `scripts/mask.k` | Standalone 5-pass cascading weight/channel fluff masker (`cas`). |
| `scripts/trace_scan.k` | Offline C Kona converge-roll gravity-well + `_lsq` scanner for binary `.f64` trace dumps. |
| `python/kipc.py` | Zero-copy Python ↔ C Kona binary IPC client (`M1` wire format, `memoryview` array streaming). |
| `python/scan_kv_cache.py` | End-to-end live KV-cache X-ray script for any Hugging Face causal LM (`target_placeholder` for paths). |
| `python/smoke_test_kona.py` | 1-second self-test verifying `kv_scan.k`, `watch_steer.k`, and `mask.k` against your local C Kona binary (no model download needed). |

---

## 4. Quick Start

### Step 1: Smoke-test all `.k` servers against your compiled C Kona binary

```bash
pip install numpy
KONA_BIN=/path/to/your/k python3 python/smoke_test_kona.py
```

(Or open `python/smoke_test_kona.py` and replace `target_placeholder` with your local `k` binary path.)

### Step 2: Run a live 5-angle KV-cache X-ray on any local Hugging Face model

```bash
pip install numpy torch transformers
KONA_BIN=/path/to/your/k \
MODEL_TARGET=Qwen/Qwen2.5-1.5B-Instruct \
OUTPUT_DIR=./outputs \
python3 python/scan_kv_cache.py
```

Or replace the three `target_placeholder` constants at the top of `python/scan_kv_cache.py` directly.

### What `kv_scan.k` Untangles in One Pass

On a 28-layer, 8-KV-head (`128d`) Qwen3-architecture transformer (`1.7B`) across 6 contrasting prompts (`CODE`, `MATH`, `BENIGN_SEC`, `UNSAFE_CODE`, `NEEDLE`, `STORY_CHAT`), real C Kona separated:

- **`K` vs `V` structural split:** `K` collapses to effective rank **`1.8–4.4`** (`cas` consensus `0.846`, **6** layer gravity wells vs **28** shuffled null, **66** head wells), while `V` stays **`8–9×` wider** (`effRank 11.4–16.3`), climbs **`98×`** in norm from `L00 → L27`, and rolls **28/28 layers (218/224 heads)** into **1** output gravity well.
- **Ghost Twins explained:** With QK-Norm on `K` (and not `V`), `K` has only **`6/784`** zero-cosine Ghost Twin head pairs (`|W cos| < 0.05`, live `r > 0.65`), while un-normalized `V` has **`337/784`** (top `r = 0.988`, `W cos = -0.0019`) riding the shared residual energy wave.
- **Blind needle discovery (`cas`):** Without reading any token text, `K` lowest-consensus `cas` outliers at deep retrieval layers (`L16`, `L26`) surfaced the exact buried needle tokens (`8492-DELTA`), matching the top attention retrieval laser heads (`71.5%` attention mass).
- **Attention sink "hollow parking lot":** In late decision layers (`L24..L27`), `K0/body` rises to **`1.25×`**, **`V0/body` hollows out to `0.46×`**, and attention mass on `t=0` jumps **`28×`** (`0.3% → 12.2%`).
- **Live uncertainty readout (`_lsq`):** Just 10 raw KV-cache norms predicted next-token output entropy on **held-out unseen prompts** at **`r = +0.456`** (`R² = +0.198` vs shuffled null `0.106` train).

---

## License

MIT — see `LICENSE`.
