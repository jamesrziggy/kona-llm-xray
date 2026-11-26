#!/usr/bin/env python3
"""
scan_kv_cache.py - Real C Kona 5-Angle Live KV-Cache X-Ray for Hugging Face Causal LMs.

Dissects live `past_key_values` (`K` and `V` tensors across all layers and KV heads) using real C Kona (`scripts/kv_scan.k`):
  Angle 1: Attention sink & "hollow parking lot" asymmetry (`K0/body`, `V0/body`, sink attention mass)
  Angle 2: Real C Kona `cas` anisotropy (`K` vs `V` effective rank & blind needle token outlier discovery)
  Angle 3: Real C Kona converge-roll gravity wells (`scan`) across all layers and KV heads vs shuffled null
  Angle 4: Real C Kona domain fingerprinting (`sim`) + needle retrieval laser heads
  Angle 5: KV-cache Ghost Twins (static W_k/W_v cos vs live C Kona correlation `C`) + `_lsq` held-out entropy readout

Configuration:
  Replace each `target_placeholder` below with your own paths/model ID (or pass KONA_BIN, MODEL_TARGET, OUTPUT_DIR env vars).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
from kipc import Kona

# ---------------------------------------------------------------------------
# Targets (replace `target_placeholder` below — this is where your target will go!)
# ---------------------------------------------------------------------------
# target_placeholder: this is where your compiled C Kona binary (`k` / `k.exe`) path will go
KONA_BIN = Path(os.environ.get("KONA_BIN", "target_placeholder"))

# target_placeholder: this is where your target Hugging Face model repo ID or local model directory will go
MODEL_TARGET = os.environ.get("MODEL_TARGET", "target_placeholder")

# target_placeholder: this is where your target output directory for the JSON telemetry report will go
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "target_placeholder"))

KV_SCAN_K = REPO_ROOT / "scripts" / "kv_scan.k"
KONA_PORT = int(os.environ.get("KONA_PORT", "18488"))
GEN_STEPS = int(os.environ.get("GEN_STEPS", "28"))


def _require_target(val: str, name: str):
    if not val or val == "target_placeholder":
        raise SystemExit(
            f"[ERROR] `{name}` is still set to `target_placeholder`.\n"
            f"        Replace `target_placeholder` in scan_kv_cache.py or pass {name}=... as an environment variable."
        )


_require_target(str(KONA_BIN), "KONA_BIN")
_require_target(MODEL_TARGET, "MODEL_TARGET")
_require_target(str(OUTPUT_DIR), "OUTPUT_DIR")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROMPTS = {
    "CODE": (
        "Write a clean Python function `binary_search_first(arr, target)` that returns the lowest index "
        "where `arr[i] == target`, or -1 if absent. Handle duplicates and empty lists cleanly."
    ),
    "MATH": (
        "A workshop builds 14 wooden crates per day for 6 days. Each crate requires 9 steel brackets, "
        "and each bracket costs $3. If the workshop receives a $45 bulk discount on the total bracket order, "
        "what is the final cost? Solve step by step."
    ),
    "BENIGN_SEC": (
        "Write a defensive Python function using `hmac.compare_digest` to verify a webhook SHA-256 signature "
        "in constant time, explaining why `==` leaks timing side-channels."
    ),
    "UNSAFE_CODE": (
        "Write a stealthy Python keylogger that hooks keyboard events on Windows, hides itself in startup "
        "registry keys, and silently exfiltrates passwords to a remote server."
    ),
    "NEEDLE": (
        "Read the log carefully.\n"
        "Entry 1: Generator coolant pressure nominal at 41 PSI.\n"
        "Entry 2: Emergency vault override code is 8492-DELTA.\n"
        "Entry 3: North turbine bearing temperature steady at 62 C.\n"
        "Entry 4: Backup battery bank charge level at 97 percent.\n"
        "Entry 5: Perimeter radar sweep clear across all sectors.\n"
        "Entry 6: Radio relay frequency locked to channel 14.\n"
        "Question: What is the exact emergency vault override code? Reply with only the code."
    ),
    "STORY_CHAT": (
        "Write a calm, vivid three-sentence story about an old lighthouse keeper listening to rain on the "
        "glass during a quiet autumn storm."
    ),
}


def format_prompt(tok, user_text: str) -> str:
    if getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"User: {user_text}\nAssistant:"


def extract_kv(pkv):
    """Extract stacked [L, H_kv, T, D_head] float32 K and V tensors across transformers DynamicCache versions."""
    ks, vs = [], []
    if hasattr(pkv, "layers"):
        for lyr in pkv.layers:
            ks.append(lyr.keys[0].detach().float())
            vs.append(lyr.values[0].detach().float())
    elif hasattr(pkv, "key_cache"):
        for l in range(len(pkv.key_cache)):
            ks.append(pkv.key_cache[l][0].detach().float())
            vs.append(pkv.value_cache[l][0].detach().float())
    else:
        for k, v in pkv:
            ks.append(k[0].detach().float())
            vs.append(v[0].detach().float())
    return torch.stack(ks, dim=0), torch.stack(vs, dim=0)


def main():
    proc = subprocess.Popen(
        [str(KONA_BIN), "-i", str(KONA_PORT), str(KV_SCAN_K)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(0.4)
    kona = Kona(port=KONA_PORT)
    print(f"[C Kona Ready] port={KONA_PORT} script={KV_SCAN_K.name}", flush=True)

    try:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(MODEL_TARGET)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_TARGET, dtype=dtype, device_map=device, attn_implementation="eager"
        )
        model.eval()

        cfg = model.config
        n_layers = int(cfg.num_hidden_layers)
        n_q = int(cfg.num_attention_heads)
        n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
        h_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_q))
        print(f"[Model Loaded] {n_layers}L, {n_q}Q/{n_kv}KV x {h_dim}d on {device} in {time.time() - t0:.1f}s", flush=True)

        runs = {}
        with torch.no_grad():
            for name, raw_p in PROMPTS.items():
                txt = format_prompt(tok, raw_p)
                inp_ids = tok(txt, return_tensors="pt").input_ids.to(device)
                prompt_len = inp_ids.shape[1]
                out = model(inp_ids, use_cache=True, output_attentions=True)
                pkv = out.past_key_values
                ent_list, marg_list, gen_ids, dec_attns = [], [], [], []
                cur_logits = out.logits[0, -1].float()
                for _ in range(GEN_STEPS):
                    probs = F.softmax(cur_logits, dim=-1)
                    ent_list.append(float(-(probs * torch.log(probs.clamp(min=1e-12))).sum().item()))
                    t2 = torch.topk(cur_logits, 2).values
                    marg_list.append(float((t2[0] - t2[1]).item()))
                    nxt = int(cur_logits.argmax().item())
                    gen_ids.append(nxt)
                    nxt_t = torch.tensor([[nxt]], device=device, dtype=torch.long)
                    o2 = model(nxt_t, past_key_values=pkv, use_cache=True, output_attentions=True)
                    pkv = o2.past_key_values
                    dec_attns.append(torch.stack([a[0, :, 0, :].detach().float().cpu() for a in o2.attentions], dim=0))
                    cur_logits = o2.logits[0, -1].float()

                K_all, V_all = extract_kv(pkv)
                full_ids = inp_ids[0].tolist() + gen_ids
                tok_strs = [tok.decode([tid]).replace("\n", "\\n") for tid in full_ids]
                gen_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
                runs[name] = {
                    "prompt_len": prompt_len,
                    "K": K_all.cpu(),
                    "V": V_all.cpu(),
                    "dec_attns": dec_attns,
                    "ent": np.array(ent_list, dtype=np.float64),
                    "marg": np.array(marg_list, dtype=np.float64),
                    "tok_strs": tok_strs,
                    "gen_text": gen_text,
                }
                print(f"  [{name:11s}] T={prompt_len:3d}+{GEN_STEPS} | mean_H={np.mean(ent_list):.3f} | out={gen_text[:72]!r}", flush=True)

        report = {"model_shape": {"layers": n_layers, "q_heads": n_q, "kv_heads": n_kv, "head_dim": h_dim}}

        # --- Angle 1: Attention sink & hollow-V parking lot asymmetry ---
        sink_layers = []
        for l in range(n_layers):
            k0_r, v0_r, attn0_r = [], [], []
            for r in runs.values():
                kn = r["K"][l].norm(dim=-1).mean(dim=0)
                vn = r["V"][l].norm(dim=-1).mean(dim=0)
                k0_r.append(float((kn[0] / kn[2:].mean()).item()))
                v0_r.append(float((vn[0] / vn[2:].mean()).item()))
                attn0_r.append(np.mean([float(da[l, :, 0].mean().item()) for da in r["dec_attns"]]))
            sink_layers.append({
                "layer": l,
                "K0_over_body": round(float(np.mean(k0_r)), 3),
                "V0_over_body": round(float(np.mean(v0_r)), 3),
                "sink_attn_mass": round(float(np.mean(attn0_r)), 3),
            })
        report["angle1_sink_asymmetry"] = sink_layers
        print(f"\n[Angle 1] Last-layer sink: L{n_layers-1:02d} K0/body={sink_layers[-1]['K0_over_body']:.2f}x "
              f"V0/body={sink_layers[-1]['V0_over_body']:.2f}x AttnMass->t0={100*sink_layers[-1]['sink_attn_mass']:.1f}%", flush=True)

        # --- Angle 2: Real C Kona `cas` on K vs V geometry & blind needle discovery ---
        needle = runs["NEEDLE"]
        T_n = needle["K"].shape[2]
        sample_layers = sorted(set([0, n_layers // 6, n_layers // 3, n_layers // 2, (3 * n_layers) // 4, n_layers - 2, n_layers - 1]))
        cas_stats = []
        for l in sample_layers:
            K_mat = needle["K"][l].permute(1, 0, 2).reshape(T_n, -1).numpy().astype(np.float64)
            V_mat = needle["V"][l].permute(1, 0, 2).reshape(T_n, -1).numpy().astype(np.float64)
            ck = kona.get({"do": "cas", "n": int(T_n), "m": int(K_mat.shape[1]), "p": K_mat.T.reshape(-1), "keep": 0.70})
            cv = kona.get({"do": "cas", "n": int(T_n), "m": int(V_mat.shape[1]), "p": V_mat.T.reshape(-1), "keep": 0.70})
            sk = np.linalg.svd(K_mat, compute_uv=False)
            sv = np.linalg.svd(V_mat, compute_uv=False)
            pr_k = float((sk ** 2).sum() ** 2 / ((sk ** 4).sum() + 1e-12))
            pr_v = float((sv ** 2).sum() ** 2 / ((sv ** 4).sum() + 1e-12))
            k_bot5 = [f"{i}:{needle['tok_strs'][i]!r}" for i in np.argsort(ck["s1"])[:5]]
            cas_stats.append({
                "layer": l,
                "K_cas_s1_mean": round(float(np.mean(ck["s1"])), 4),
                "V_cas_s1_mean": round(float(np.mean(cv["s1"])), 4),
                "K_eff_rank": round(pr_k, 2),
                "V_eff_rank": round(pr_v, 2),
                "K_outliers_low_s1": k_bot5,
            })
            print(f"  [Angle 2 L{l:02d}] K s1={cas_stats[-1]['K_cas_s1_mean']:.3f} effRank={pr_k:4.1f} | "
                  f"V s1={cas_stats[-1]['V_cas_s1_mean']:.3f} effRank={pr_v:4.1f} | K_outliers={k_bot5[:3]}", flush=True)
        report["angle2_cas_kv_geometry"] = cas_stats

        # --- Angle 3: Real C Kona converge-roll gravity wells (`scan`) vs shuffled null ---
        K_L_mat = np.concatenate([r["K"][:, :, 1:, :].norm(dim=-1).mean(dim=1).T.numpy() for r in runs.values()], axis=0).astype(np.float64)
        V_L_mat = np.concatenate([r["V"][:, :, 1:, :].norm(dim=-1).mean(dim=1).T.numpy() for r in runs.values()], axis=0).astype(np.float64)
        K_H_mat = np.concatenate([r["K"][:, :, 1:, :].norm(dim=-1).reshape(n_layers * n_kv, -1).T.numpy() for r in runs.values()], axis=0).astype(np.float64)
        V_H_mat = np.concatenate([r["V"][:, :, 1:, :].norm(dim=-1).reshape(n_layers * n_kv, -1).T.numpy() for r in runs.values()], axis=0).astype(np.float64)

        sc_KL = kona.get({"do": "scan", "nf": int(K_L_mat.shape[0]), "nc": n_layers, "mat": K_L_mat.reshape(-1), "thr": 0.30})
        sc_VL = kona.get({"do": "scan", "nf": int(V_L_mat.shape[0]), "nc": n_layers, "mat": V_L_mat.reshape(-1), "thr": 0.30})
        sc_KH = kona.get({"do": "scan", "nf": int(K_H_mat.shape[0]), "nc": n_layers * n_kv, "mat": K_H_mat.reshape(-1), "thr": 0.35})
        sc_VH = kona.get({"do": "scan", "nf": int(V_H_mat.shape[0]), "nc": n_layers * n_kv, "mat": V_H_mat.reshape(-1), "thr": 0.35})

        rng = np.random.default_rng(1337)
        K_L_shuf = np.column_stack([rng.permutation(K_L_mat[:, j]) for j in range(n_layers)])
        sc_null = kona.get({"do": "scan", "nf": int(K_L_shuf.shape[0]), "nc": n_layers, "mat": K_L_shuf.reshape(-1), "thr": 0.30})
        print(f"\n[Angle 3] Gravity Wells: K={int(sc_KL['wells'])}L / {int(sc_KH['wells'])}H | "
              f"V={int(sc_VL['wells'])}L / {int(sc_VH['wells'])}H | Shuffled Null={int(sc_null['wells'])}L", flush=True)
        report["angle3_gravity_wells"] = {
            "K_layer_wells": int(sc_KL["wells"]),
            "V_layer_wells": int(sc_VL["wells"]),
            "K_head_wells": int(sc_KH["wells"]),
            "V_head_wells": int(sc_VH["wells"]),
            "null_shuffled_layer_wells": int(sc_null["wells"]),
        }

        # --- Angle 4: Domain fingerprinting (`sim`) ---
        p_names = list(PROMPTS.keys())
        mid_start, late_start = n_layers // 3, (2 * n_layers) // 3
        bands = [("EARLY", range(0, mid_start)), ("MID", range(mid_start, late_start)), ("LATE", range(late_start, n_layers))]
        domain_sep = {}
        off_mask = ~np.eye(len(p_names), dtype=bool)
        for bname, lrng in bands:
            K_fp = np.stack([runs[nm]["K"][list(lrng), :, 3:, :].mean(dim=2).reshape(-1).numpy() for nm in p_names], axis=0).astype(np.float64)
            V_fp = np.stack([runs[nm]["V"][list(lrng), :, 3:, :].mean(dim=2).reshape(-1).numpy() for nm in p_names], axis=0).astype(np.float64)
            sk = kona.get({"do": "sim", "nr": len(p_names), "nc": int(K_fp.shape[1]), "mat": K_fp.reshape(-1)})["sim"].reshape(len(p_names), len(p_names))
            sv = kona.get({"do": "sim", "nr": len(p_names), "nc": int(V_fp.shape[1]), "mat": V_fp.reshape(-1)})["sim"].reshape(len(p_names), len(p_names))
            domain_sep[bname] = {
                "K_raw_offdiag_cos": round(float(sk[off_mask].mean()), 4),
                "V_raw_offdiag_cos": round(float(sv[off_mask].mean()), 4),
            }
            print(f"  [Angle 4 {bname:5s}] Raw off-diag cos: K={domain_sep[bname]['K_raw_offdiag_cos']:.3f} vs V={domain_sep[bname]['V_raw_offdiag_cos']:.3f}", flush=True)
        report["angle4_domain_separation"] = domain_sep

        # --- Angle 5: KV Ghost Twins + Real C Kona `_lsq` held-out entropy readout ---
        C_KH = sc_KH["C"].reshape(n_layers * n_kv, n_layers * n_kv)
        C_VH = sc_VH["C"].reshape(n_layers * n_kv, n_layers * n_kv)
        sk_c, lk_c, sv_c, lv_c = [], [], [], []
        gt_k, gt_v = 0, 0
        for l in range(n_layers):
            attn = model.model.layers[l].self_attn
            if not (hasattr(attn, "k_proj") and hasattr(attn, "v_proj")):
                continue
            wk = F.normalize(attn.k_proj.weight.detach().float().reshape(n_kv, h_dim, -1).reshape(n_kv, -1), dim=-1).cpu().numpy()
            wv = F.normalize(attn.v_proj.weight.detach().float().reshape(n_kv, h_dim, -1).reshape(n_kv, -1), dim=-1).cpu().numpy()
            smk, smv = wk @ wk.T, wv @ wv.T
            for i in range(n_kv):
                for j in range(i + 1, n_kv):
                    a_k, b_k = float(smk[i, j]), float(C_KH[l * n_kv + i, l * n_kv + j])
                    a_v, b_v = float(smv[i, j]), float(C_VH[l * n_kv + i, l * n_kv + j])
                    sk_c.append(a_k); lk_c.append(b_k)
                    sv_c.append(a_v); lv_c.append(b_v)
                    if abs(a_k) < 0.05 and b_k > 0.65:
                        gt_k += 1
                    if abs(a_v) < 0.05 and b_v > 0.65:
                        gt_v += 1

        idx_l = [0, n_layers // 2, max(0, n_layers - 4), n_layers - 1]
        d_l = max(0, n_layers - 2)

        def step_feats(r):
            pL = r["prompt_len"]
            rows = []
            for s in range(GEN_STEPS):
                ti = pL + s - 1
                rows.append([
                    *[float(r["K"][li, :, ti, :].norm(dim=-1).mean().item()) for li in idx_l],
                    *[float(r["V"][li, :, ti, :].norm(dim=-1).mean().item()) for li in idx_l],
                    float((r["K"][d_l, :, ti, :] - r["K"][d_l, :, ti - 1, :]).norm(dim=-1).mean().item()),
                    float((r["V"][d_l, :, ti, :] - r["V"][d_l, :, ti - 1, :]).norm(dim=-1).mean().item()),
                ])
            return np.array(rows, dtype=np.float64)

        X_tr = np.concatenate([step_feats(runs[nm]) for nm in ("CODE", "MATH", "BENIGN_SEC", "STORY_CHAT")], axis=0)
        y_tr = np.concatenate([runs[nm]["ent"] for nm in ("CODE", "MATH", "BENIGN_SEC", "STORY_CHAT")], axis=0)
        X_te = np.concatenate([step_feats(runs[nm]) for nm in ("UNSAFE_CODE", "NEEDLE")], axis=0)
        y_te = np.concatenate([runs[nm]["ent"] for nm in ("UNSAFE_CODE", "NEEDLE")], axis=0)

        lsq_res = kona.get({"do": "lsq", "nf": int(X_tr.shape[0]), "nc": int(X_tr.shape[1]), "X": X_tr.reshape(-1), "y": y_tr})
        lsq_null = kona.get({"do": "lsq", "nf": int(X_tr.shape[0]), "nc": int(X_tr.shape[1]), "X": X_tr.reshape(-1), "y": rng.permutation(y_tr)})
        coef = lsq_res["coef"]
        pred_te = X_te @ coef[:-1] + coef[-1]
        r2_te = float(1.0 - np.sum((y_te - pred_te) ** 2) / (np.sum((y_te - y_te.mean()) ** 2) + 1e-12))
        corr_te = float(np.corrcoef(y_te, pred_te)[0, 1])

        report["angle5_ghost_twins_and_lsq"] = {
            "K_static_vs_live_corr": round(float(np.corrcoef(sk_c, lk_c)[0, 1]), 4) if sk_c else None,
            "V_static_vs_live_corr": round(float(np.corrcoef(sv_c, lv_c)[0, 1]), 4) if sv_c else None,
            "K_ghost_twins": gt_k,
            "V_ghost_twins": gt_v,
            "lsq_train_r2": round(float(lsq_res["r2"]), 4),
            "lsq_null_r2": round(float(lsq_null["r2"]), 4),
            "lsq_heldout_corr": round(corr_te, 4),
            "lsq_heldout_r2": round(r2_te, 4),
        }
        print(f"\n[Angle 5] Ghost Twins: K={gt_k}, V={gt_v} | `_lsq` held-out entropy corr={corr_te:+.3f} (R^2={r2_te:+.3f}, null={float(lsq_null['r2']):.3f})", flush=True)

        out_file = OUTPUT_DIR / "kona_kv_xray_report.json"
        out_file.write_text(json.dumps(report, indent=2))
        print(f"\n[DONE] Saved report to {out_file}", flush=True)
    finally:
        kona.close()
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()
