#!/usr/bin/env python3
"""
Live End-to-End KV-Cache Eviction Benchmark (Colab / GPU / CPU)
Tests whether using QD_Pool5 as the per-head base + gentle/hinged cross-layer
consensus achieves BOTH 100% Needle EM AND best-in-class Prose PPL.

Zero login required. Just run:
    python3 live_kv_eval_ac1p.py
"""

import math
import random
import subprocess
import sys
import time
import numpy as np


def ensure_packages():
    for pkg in ("torch", "transformers"):
        try:
            __import__(pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


ensure_packages()

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import DynamicCache
except ImportError:
    DynamicCache = None


# ---------------------------------------------------------------------------
# 1. Eviction Policies (pure NumPy, identical contract to AnveshEngine bench)
# ---------------------------------------------------------------------------

def select_indices_from_probs(probs_obs, num_kv_heads, gqa_group_size, budget, method):
    """Selects [N_L, H_kv, budget] KV indices directly from exact prefill attention probs."""
    N_L, H_q, W, L = probs_obs.shape
    H_kv = num_kv_heads

    if method == "h2o":
        out = np.empty((N_L, H_kv, budget), dtype=np.int64)
        for l_i in range(N_L):
            raw_kv = probs_obs[l_i].mean(axis=1).reshape(H_kv, gqa_group_size, L).mean(axis=1)
            for h in range(H_kv):
                out[l_i, h] = np.sort(np.argpartition(-raw_kv[h], budget - 1)[:budget])
        return out

    ker = np.ones(5, dtype=np.float64)
    norm_den = np.convolve(np.ones(L, dtype=np.float64), ker, mode="same")

    if method == "snapkv":
        n_rec = min(W, budget // 2)
        n_mid = budget - n_rec
        recent = np.arange(L - n_rec, L, dtype=np.int64)
        out = np.empty((N_L, H_kv, budget), dtype=np.int64)
        for l_i in range(N_L):
            raw_kv = probs_obs[l_i].mean(axis=1).reshape(H_kv, gqa_group_size, L).mean(axis=1)
            for h in range(H_kv):
                pooled = np.convolve(raw_kv[h], ker, mode="same") / norm_den
                if n_mid > 0:
                    top_mid = np.argpartition(-pooled[: L - n_rec], n_mid - 1)[:n_mid]
                    out[l_i, h] = np.sort(np.concatenate([top_mid, recent]))
                else:
                    out[l_i, h] = recent
        return out

    age = (W - 1) - np.arange(W, dtype=np.float64)
    w = np.exp(-4.0 * age / max(1, W - 1))
    w /= w.sum()

    if method == "qd_pool5":
        out = np.empty((N_L, H_kv, budget), dtype=np.int64)
        for l_i in range(N_L):
            s_q = np.einsum("w,hwl->hl", w, probs_obs[l_i])
            scores_kv = s_q.reshape(H_kv, gqa_group_size, L).mean(axis=1)
            for h in range(H_kv):
                pooled = np.convolve(scores_kv[h], ker, mode="same") / norm_den
                out[l_i, h] = np.sort(np.argpartition(-pooled, budget - 1)[:budget])
        return out

    if method in ("ac1p", "qd_cons_03", "qd_hinge"):
        zs = np.empty((N_L, H_kv, L), dtype=np.float64)
        zu = np.empty((N_L, H_kv, L), dtype=np.float64)
        for l_i in range(N_L):
            s_q = np.einsum("w,hwl->hl", w, probs_obs[l_i])
            scores_kv = s_q.reshape(H_kv, gqa_group_size, L).mean(axis=1)
            raw_kv = probs_obs[l_i].mean(axis=1).reshape(H_kv, gqa_group_size, L).mean(axis=1)
            for h in range(H_kv):
                pooled = np.convolve(scores_kv[h], ker, mode="same") / norm_den
                zs[l_i, h] = pooled / (np.mean(pooled) + 1e-12)
                zu[l_i, h] = raw_kv[h] / (np.mean(raw_kv[h]) + 1e-12)

        donor_idx = N_L // 2
        cons = 0.5 * zs.mean(axis=(0, 1)) + 0.5 * zs[donor_idx].mean(axis=0)

        out = np.empty((N_L, H_kv, budget), dtype=np.int64)
        for l_i in range(N_L):
            for h in range(H_kv):
                if method == "ac1p":
                    score = zu[l_i, h] + cons
                elif method == "qd_cons_03":
                    score = zs[l_i, h] + 0.3 * cons
                else:  # qd_hinge: only boost tokens where cross-layer consensus > 1.5x mean
                    score = zs[l_i, h] + 0.5 * np.maximum(0.0, cons - 1.5)
                out[l_i, h] = np.sort(np.argpartition(-score, budget - 1)[:budget])
        return out

    raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# 2. Prompt Suite (12 Needle-in-a-Haystack + 12 Non-Repeating Prose Prompts)
# ---------------------------------------------------------------------------

PROSE_PARAGRAPHS = [
    "Coastal towns often organize their harbor schedules around tide tables, seasonal wind shifts, and the steady arrival of regional supply vessels carrying grain, timber, and hardware.",
    "In botanical gardens, archivists maintain detailed ledgers of germination rates, soil acidity, and winter frost tolerance across hundreds of perennial plant varieties.",
    "Early mechanical clocks relied on verge escapements and weighted pendulums, requiring regular calibration by municipal timekeepers who adjusted them against solar noon.",
    "Acoustic engineers designing concert halls balance early lateral reflections with controlled reverberation times so string instruments remain clear without sounding dry.",
    "High-altitude weather stations record barometric pressure, wind shear, and cloud-base height every ten minutes to improve short-range aviation forecasts.",
    "Ceramicists firing stoneware in reduction kilns monitor oxygen levels closely because small changes in airflow alter iron-oxide glazes from pale celadon to deep rust.",
    "Urban transit planners study transfer wait times and platform crowding to determine whether express lines or higher-frequency local trains reduce total commute duration.",
    "Cartographers compiling nineteenth-century railway atlases reconciled conflicting county surveys with telegraph distance logs and station elevation markers.",
    "Marine biologists tracking kelp forests measure water clarity and sea urchin density each spring to detect early signs of ecosystem imbalance along rocky coastlines.",
    "Bookbinders restoring seventeenth-century folios test paper pH and linen thread tension before reinforcing spines with archival wheat-starch paste.",
    "Astronomers operating remote mountain observatories schedule mirror recoating during summer monsoon weeks when cloud cover already limits night-sky visibility.",
    "Hydraulic engineers inspecting stone aqueducts look for mineral deposits and hairline mortar cracks that can redirect groundwater pressure during heavy storms.",
    "Violin makers season spruce soundboards for decades in ventilated lofts because gradual moisture loss stabilizes grain stiffness and acoustic resonance.",
    "Archival photographers digitizing glass-plate negatives calibrate flatbed scanners against step-wedge density strips to preserve subtle shadow detail.",
    "Geothermal plant operators monitor brine mineral scaling inside heat exchangers so turbine efficiency stays steady across winter peak demand.",
    "Agronomists studying dryland millet varieties compare root depth and leaf wax thickness across trial plots after late-season rainfall.",
]


def build_needle_prompts(n=12, seed=42):
    rng = random.Random(seed)
    cities = ["Shimoga", "Udupi", "Hubli", "Belgaum", "Bidar", "Gulbarga",
              "Mysuru", "Tumkur", "Raichur", "Bellary", "Hassan", "Mandya"]
    depths = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.20, 0.40, 0.60, 0.70, 0.30, 0.50]
    prompts = []
    for i in range(n):
        code = str(rng.randint(100000, 999999))
        city = cities[i % len(cities)]
        paras = [PROSE_PARAGRAPHS[(i + j) % len(PROSE_PARAGRAPHS)] for j in range(14)]
        pos = max(1, min(len(paras) - 1, int(depths[i] * len(paras))))
        needle = f"Important archive note: the emergency vault passkey for {city} Station is {code}. Keep this number confidential."
        paras.insert(pos, needle)
        text = " ".join(paras) + f"\n\nQuestion: What is the emergency vault passkey for {city} Station?\nAnswer: The passkey is "
        prompts.append({"text": text, "answer": code, "depth": depths[i]})
    return prompts


def build_prose_prompts(n=12):
    """Non-overlapping context (12 paragraphs) and unseen continuation (2 paragraphs)."""
    prompts = []
    m = len(PROSE_PARAGRAPHS)
    for i in range(n):
        ctx_paras = [PROSE_PARAGRAPHS[(i + j) % m] for j in range(12)]
        cont_para = PROSE_PARAGRAPHS[(i + 12) % m] + " " + PROSE_PARAGRAPHS[(i + 13) % m]
        prompts.append({"context": " ".join(ctx_paras) + " ", "continuation": cont_para})
    return prompts


# ---------------------------------------------------------------------------
# 3. HuggingFace Cache Helpers (compatible across transformers 4.40 - 5.x)
# ---------------------------------------------------------------------------

def extract_kv_tensors(past_key_values):
    if hasattr(past_key_values, "key_cache"):
        return list(past_key_values.key_cache), list(past_key_values.value_cache)
    if hasattr(past_key_values, "layers"):
        ks = [layer.keys for layer in past_key_values.layers]
        vs = [layer.values for layer in past_key_values.layers]
        return ks, vs
    return [kv[0] for kv in past_key_values], [kv[1] for kv in past_key_values]


def build_pruned_cache(new_ks, new_vs):
    if DynamicCache is not None:
        cache = DynamicCache()
        for l_idx, (k, v) in enumerate(zip(new_ks, new_vs)):
            cache.update(k, v, l_idx)
        return cache
    return tuple(zip(new_ks, new_vs))


def prefill_and_get_probs(model, input_ids, W=16):
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            use_cache=True,
            output_attentions=True,
            return_dict=True,
        )
    probs_obs = np.stack(
        [att[0, :, -W:, :].detach().float().cpu().numpy() for att in out.attentions],
        axis=0,
    )
    return out.past_key_values, out.logits, probs_obs


def gather_pruned_kv(ks, vs, keep_indices):
    new_ks, new_vs = [], []
    device = ks[0].device
    for l_i, (k, v) in enumerate(zip(ks, vs)):
        H_kv, _, D = k.shape[1], k.shape[2], k.shape[3]
        idx = torch.tensor(keep_indices[l_i], dtype=torch.long, device=device)
        idx_exp = idx.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, -1, D)
        new_ks.append(torch.gather(k, dim=2, index=idx_exp))
        new_vs.append(torch.gather(v, dim=2, index=idx_exp))
    return new_ks, new_vs


def eval_needle_decode(model, tokenizer, device, prompt_item, kv_ratio, methods, W=16):
    enc = tokenizer(prompt_item["text"], return_tensors="pt").to(device)
    input_ids = enc["input_ids"]
    L = input_ids.shape[1]
    budget = max(32, int(round(kv_ratio * L)))

    pkv, first_logits, probs_obs = prefill_and_get_probs(model, input_ids, W=W)
    ks, vs = extract_kv_tensors(pkv)
    H_kv = ks[0].shape[1]
    H_q = model.config.num_attention_heads
    gqa = H_q // H_kv

    results = {}
    for m in methods:
        if m == "full":
            cache = build_pruned_cache(ks, vs)
        else:
            keep = select_indices_from_probs(probs_obs, H_kv, gqa, budget, m)
            nks, nvs = gather_pruned_kv(ks, vs, keep)
            cache = build_pruned_cache(nks, nvs)

        gen_ids = []
        next_tok = torch.argmax(first_logits[:, -1, :], dim=-1, keepdim=True)
        gen_ids.append(int(next_tok.item()))
        cur_cache = cache
        for step in range(7):
            pos_ids = torch.tensor([[L + step]], dtype=torch.long, device=device)
            with torch.no_grad():
                out = model(
                    input_ids=next_tok,
                    position_ids=pos_ids,
                    past_key_values=cur_cache,
                    use_cache=True,
                    return_dict=True,
                )
            cur_cache = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            gen_ids.append(int(next_tok.item()))

        pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
        results[m] = 1.0 if prompt_item["answer"] in pred else 0.0
    return results


def eval_prose_ppl(model, tokenizer, device, prose_item, kv_ratio, methods, W=16):
    ctx_ids = tokenizer(prose_item["context"], return_tensors="pt").to(device)["input_ids"]
    cont_ids = tokenizer(prose_item["continuation"], return_tensors="pt", add_special_tokens=False).to(device)["input_ids"]
    L = ctx_ids.shape[1]
    T = cont_ids.shape[1]
    budget = max(32, int(round(kv_ratio * L)))

    pkv, first_logits, probs_obs = prefill_and_get_probs(model, ctx_ids, W=W)
    ks, vs = extract_kv_tensors(pkv)
    H_kv = ks[0].shape[1]
    H_q = model.config.num_attention_heads
    gqa = H_q // H_kv

    results = {}
    for m in methods:
        if m == "full":
            cache = build_pruned_cache(ks, vs)
        else:
            keep = select_indices_from_probs(probs_obs, H_kv, gqa, budget, m)
            nks, nvs = gather_pruned_kv(ks, vs, keep)
            cache = build_pruned_cache(nks, nvs)

        nll0 = F.cross_entropy(first_logits[:, -1, :].float(), cont_ids[:, 0], reduction="sum").item()
        if T > 1:
            pos_ids = torch.arange(L, L + T - 1, dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                out = model(
                    input_ids=cont_ids[:, :-1],
                    position_ids=pos_ids,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
            nll_rest = F.cross_entropy(out.logits[0].float(), cont_ids[0, 1:], reduction="sum").item()
        else:
            nll_rest = 0.0
        results[m] = (nll0 + nll_rest) / T
    return results


def paired_sign_flip_p(diffs, n_perm=4096, seed=0):
    diffs = np.asarray(diffs, dtype=np.float64)
    obs = diffs.mean()
    if obs <= 0:
        return 1.0
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(diffs))
        if (diffs * signs).mean() >= obs:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def run_model_suite(model_id, kv_ratio, needle_prompts, prose_prompts):
    print(f"\n{'=' * 72}", flush=True)
    print(f"MODEL: {model_id} | KV Budget: {int(kv_ratio * 100)}%", flush=True)
    print(f"{'=' * 72}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, attn_implementation="eager"
    ).to(device)
    model.eval()
    print(f"Loaded on {device} in {time.time() - t0:.1f}s", flush=True)

    methods = ["full", "h2o", "snapkv", "qd_pool5", "ac1p", "qd_cons_03", "qd_hinge"]
    needle_scores = {m: [] for m in methods}
    prose_nlls = {m: [] for m in methods}

    t_n = time.time()
    for i, p in enumerate(needle_prompts, 1):
        res = eval_needle_decode(model, tokenizer, device, p, kv_ratio, methods)
        for m in methods:
            needle_scores[m].append(res[m])
        if i % 4 == 0 or i == len(needle_prompts):
            print(f"  Needle prompts: {i}/{len(needle_prompts)} ({time.time() - t_n:.1f}s)", flush=True)

    t_p = time.time()
    for i, p in enumerate(prose_prompts, 1):
        res = eval_prose_ppl(model, tokenizer, device, p, kv_ratio, methods)
        for m in methods:
            prose_nlls[m].append(res[m])
        if i % 4 == 0 or i == len(prose_prompts):
            print(f"  Prose prompts:  {i}/{len(prose_prompts)} ({time.time() - t_p:.1f}s)", flush=True)

    print(f"\n{'Method':<12} | {'Needle EM':<14} | {'Prose NLL (lower=better)':<26} | {'Prose PPL':<10}")
    print("-" * 72)
    for m in methods:
        em = np.mean(needle_scores[m]) * 100.0
        nll = np.mean(prose_nlls[m])
        ppl = math.exp(nll)
        print(f"{m:<12} | {em:6.1f}% ({int(sum(needle_scores[m]))}/{len(needle_prompts)}) | {nll:8.4f}                   | {ppl:7.3f}")

    print("\nPaired comparisons on Prose NLL (positive = candidate better):")
    for cand in ("qd_cons_03", "qd_hinge"):
        for ctrl in ("h2o", "snapkv", "qd_pool5", "ac1p"):
            diff = np.array(prose_nlls[ctrl]) - np.array(prose_nlls[cand])
            p_val = paired_sign_flip_p(diff)
            wins = int(np.sum(diff > 0))
            print(f"  {cand:<10} vs {ctrl:<9}: {diff.mean():+.4f} NLL ({wins}/{len(diff)} wins, p={p_val:.4f})")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    needle_prompts = build_needle_prompts(n=12, seed=42)
    prose_prompts = build_prose_prompts(n=12)
    run_model_suite("HuggingFaceTB/SmolLM2-360M-Instruct", 0.25, needle_prompts, prose_prompts)
    run_model_suite("Qwen/Qwen2.5-0.5B-Instruct", 0.20, needle_prompts, prose_prompts)


if __name__ == "__main__":
    main()
