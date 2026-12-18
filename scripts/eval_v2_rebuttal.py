#!/usr/bin/env python3
"""
SpineKV v2 Rebuttal Suite (Google Deep Review Empirical Fixes)
Model: Qwen/Qwen2.5-1.5B-Instruct (~2.1K - 2.4K tokens, SDPA O(W*L) wrapper)

Closes EVERY empirical point raised by Google Deep Review in one T4 run:
  1. Unclamped TWO-SIDED paired sign-flip p-values (exact 2^12=4096 for n=12;
     16,384 MC permutations for n=20) across ALL 5 metrics (3-Needle Rec,
     All-3 EM, WikiQA EM, WikiQA F1, Wiki NLL).
  2. Unified single-prefill sweep across 20%, 10%, AND 5% KV budgets (fills
     missing 20% Wiki PPL and eliminates script mismatch).
  3. Fair baseline parity: Full-KV, H2O-Obs, H2O+Rec (with W=16 recent reserve),
     SnapKV, KeyDiff-SnapKV, QD_Pool5, SpineKV.
  4. Unconfounded SINGLE-FACTOR ablations at 5% KV on Qwen2.5-1.5B:
       - ab_pool_local:    Pool5(z_u) + cons        (isolates local pooling)
       - ab_no_donor:      z_u + mean_all(z_s)      (isolates mid-depth donor)
       - ab_lam05:         z_u + 0.5 * cons         (tests consensus weight lambda)
       - ab_causal_renorm: causal-visibility renorm (tests Eq. 1-2 attenuation)
  5. Logs recent-window [L-W, L-1] token survival rate at 5% KV AND full
     policy-only vs end-to-end compression latency (ms) for every baseline.

Run in Colab T4:
    !python3 eval_v2_rebuttal.py
"""

import collections
import itertools
import json
import math
import random
import re
import string
import subprocess
import sys
import time
import urllib.request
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
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

try:
    from transformers import DynamicCache
except ImportError:
    DynamicCache = None


# ---------------------------------------------------------------------------
# 1. Eviction Policies & Single-Factor Ablations
# ---------------------------------------------------------------------------

def select_indices_from_probs(probs_obs, K_all_np, num_kv_heads, gqa_group_size, budget, method):
    N_L, H_q, W, L = probs_obs.shape
    H_kv = num_kv_heads
    budget = min(int(budget), L)

    ker = np.ones(5, dtype=np.float64)
    norm_den = np.convolve(np.ones(L, dtype=np.float64), ker, mode="same")

    if method == "h2o_obs":
        out = np.empty((N_L, H_kv, budget), dtype=np.int64)
        for l_i in range(N_L):
            raw_kv = probs_obs[l_i].mean(axis=1).reshape(H_kv, gqa_group_size, L).mean(axis=1)
            for h in range(H_kv):
                out[l_i, h] = np.sort(np.argpartition(-raw_kv[h], budget - 1)[:budget])
        return out

    if method == "h2o_rec":
        n_rec = min(W, budget // 2)
        n_mid = budget - n_rec
        recent = np.arange(L - n_rec, L, dtype=np.int64)
        out = np.empty((N_L, H_kv, budget), dtype=np.int64)
        for l_i in range(N_L):
            raw_kv = probs_obs[l_i].mean(axis=1).reshape(H_kv, gqa_group_size, L).mean(axis=1)
            for h in range(H_kv):
                if n_mid > 0:
                    top_mid = np.argpartition(-raw_kv[h, : L - n_rec], n_mid - 1)[:n_mid]
                    out[l_i, h] = np.sort(np.concatenate([top_mid, recent]))
                else:
                    out[l_i, h] = recent
        return out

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

    if method == "keydiff_snapkv":
        n_rec = min(W, budget // 2)
        n_mid = budget - n_rec
        recent = np.arange(L - n_rec, L, dtype=np.int64)
        out = np.empty((N_L, H_kv, budget), dtype=np.int64)
        for l_i in range(N_L):
            raw_kv = probs_obs[l_i].mean(axis=1).reshape(H_kv, gqa_group_size, L).mean(axis=1)
            for h in range(H_kv):
                pooled = np.convolve(raw_kv[h], ker, mode="same") / norm_den
                K_h = K_all_np[l_i, h].astype(np.float64)
                K_norm = K_h / (np.linalg.norm(K_h, axis=-1, keepdims=True) + 1e-8)
                anchor = K_norm.mean(axis=0)
                anchor /= (np.linalg.norm(anchor) + 1e-8)
                key_diff = 1.0 - (K_norm @ anchor)
                p_z = pooled / (np.mean(pooled) + 1e-12)
                k_z = key_diff / (np.mean(key_diff) + 1e-12)
                comb = 0.7 * p_z + 0.3 * k_z
                if n_mid > 0:
                    top_mid = np.argpartition(-comb[: L - n_rec], n_mid - 1)[:n_mid]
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

    if method in ("spinekv", "ab_pool_local", "ab_no_donor", "ab_lam05", "ab_causal_renorm"):
        # Optional causal-visibility renormalization denominators for [0..L-1]
        if method == "ab_causal_renorm":
            # Token t is visible to min(W, L - t) queries in the obs window
            vis_count = np.minimum(W, L - np.arange(L, dtype=np.float64))  # [L]
            # Active decay weight sum for token t: sum_{w: L-W+w >= t} w[w]
            w_rev_cumsum = np.cumsum(w[::-1])[::-1]  # suffix sums: idx k -> sum_{w=k}^{W-1} w[w]
            vis_w = np.ones(L, dtype=np.float64)
            tail = min(W, L)
            vis_w[L - tail :] = w_rev_cumsum[:tail]
        else:
            vis_count = None
            vis_w = None

        zs = np.empty((N_L, H_kv, L), dtype=np.float64)
        zu = np.empty((N_L, H_kv, L), dtype=np.float64)
        for l_i in range(N_L):
            s_q = np.einsum("w,hwl->hl", w, probs_obs[l_i])
            scores_kv = s_q.reshape(H_kv, gqa_group_size, L).mean(axis=1)
            if method == "ab_causal_renorm":
                raw_sum = probs_obs[l_i].sum(axis=1).reshape(H_kv, gqa_group_size, L).mean(axis=1)
                raw_kv = raw_sum / vis_count[None, :]
                scores_kv = scores_kv / vis_w[None, :]
            else:
                raw_kv = probs_obs[l_i].mean(axis=1).reshape(H_kv, gqa_group_size, L).mean(axis=1)

            for h in range(H_kv):
                pooled = np.convolve(scores_kv[h], ker, mode="same") / norm_den
                zs[l_i, h] = pooled / (np.mean(pooled) + 1e-12)
                if method == "ab_pool_local":
                    raw_p = np.convolve(raw_kv[h], ker, mode="same") / norm_den
                    zu[l_i, h] = raw_p / (np.mean(raw_p) + 1e-12)
                else:
                    zu[l_i, h] = raw_kv[h] / (np.mean(raw_kv[h]) + 1e-12)

        donor_idx = N_L // 2
        if method == "ab_no_donor":
            cons = zs.mean(axis=(0, 1))
        else:
            cons = 0.5 * zs.mean(axis=(0, 1)) + 0.5 * zs[donor_idx].mean(axis=0)

        lam = 0.5 if method == "ab_lam05" else 1.0
        out = np.empty((N_L, H_kv, budget), dtype=np.int64)
        for l_i in range(N_L):
            for h in range(H_kv):
                score = zu[l_i, h] + lam * cons
                out[l_i, h] = np.sort(np.argpartition(-score, budget - 1)[:budget])
        return out

    raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# 2. SDPA-Compatible O(W*L) Attention Wrapper
# ---------------------------------------------------------------------------

_OBS_CAPTURE = {"active": False, "W": 16, "probs": {}}


def _sdpa_with_obs_capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if _OBS_CAPTURE["active"]:
        L_q, L_k = query.shape[2], key.shape[2]
        W_eff = min(_OBS_CAPTURE["W"], L_q)
        gqa = query.shape[1] // key.shape[1]
        k_rep = key.repeat_interleave(gqa, dim=1) if gqa > 1 else key
        q_obs = query[:, :, -W_eff:, :]
        logits = torch.matmul(q_obs, k_rep.transpose(-1, -2)) * scaling
        if attention_mask is not None:
            logits = logits + attention_mask[:, :, -W_eff:, :L_k]
        else:
            q_pos = torch.arange(L_k - W_eff, L_k, device=query.device).unsqueeze(1)
            k_pos = torch.arange(L_k, device=query.device).unsqueeze(0)
            logits = logits.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), torch.finfo(logits.dtype).min)
        _OBS_CAPTURE["probs"][module.layer_idx] = (
            torch.softmax(logits, dim=-1, dtype=torch.float32)[0].detach().cpu().numpy()
        )
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
    )


ALL_ATTENTION_FUNCTIONS["sdpa_obs"] = _sdpa_with_obs_capture


def extract_kv_tensors(past_key_values):
    if hasattr(past_key_values, "key_cache"):
        return list(past_key_values.key_cache), list(past_key_values.value_cache)
    if hasattr(past_key_values, "layers"):
        return [ly.keys for ly in past_key_values.layers], [ly.values for ly in past_key_values.layers]
    return [kv[0] for kv in past_key_values], [kv[1] for kv in past_key_values]


def build_pruned_cache(new_ks, new_vs):
    if DynamicCache is not None:
        cache = DynamicCache()
        for l_idx, (k, v) in enumerate(zip(new_ks, new_vs)):
            cache.update(k, v, l_idx)
        return cache
    return tuple(zip(new_ks, new_vs))


def prefill_with_obs_probs(model, input_ids, W=16):
    _OBS_CAPTURE["active"] = True
    _OBS_CAPTURE["W"] = W
    _OBS_CAPTURE["probs"] = {}
    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=True, output_attentions=False, return_dict=True)
    finally:
        _OBS_CAPTURE["active"] = False
    ks, vs = extract_kv_tensors(out.past_key_values)
    N_L = len(ks)
    probs_obs = np.stack([_OBS_CAPTURE["probs"][i] for i in range(N_L)], axis=0)
    _OBS_CAPTURE["probs"] = {}
    return out.past_key_values, out.logits, probs_obs, ks, vs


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


def make_chunk_causal_mask(cache_len, q_len, dtype, device):
    mask = torch.zeros((1, 1, q_len, cache_len + q_len), dtype=dtype, device=device)
    tri = torch.triu(torch.ones((q_len, q_len), dtype=torch.bool, device=device), diagonal=1)
    mask[:, :, :, cache_len:] = mask[:, :, :, cache_len:].masked_fill(tri, torch.finfo(dtype).min)
    return mask


# ---------------------------------------------------------------------------
# 3. Real Wikipedia / SQuAD v1.1 Dev Loader
# ---------------------------------------------------------------------------

SQUAD_DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"


def load_squad_articles():
    print("Downloading official SQuAD v1.1 dev Wikipedia articles...", flush=True)
    data = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(SQUAD_DEV_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as e:
            if attempt == 2:
                raise
            print(f"  Retry {attempt + 1}/3: {e}", flush=True)
            time.sleep(2)
    articles = []
    for art in data["data"]:
        paras = [p["context"].strip() for p in art["paragraphs"] if len(p["context"].strip()) > 150]
        qas = []
        for p in art["paragraphs"]:
            for qa in p["qas"]:
                ans = [a["text"].strip() for a in qa["answers"] if a["text"].strip()]
                if ans:
                    qas.append((p["context"].strip(), qa["question"].strip(), ans))
        if len(paras) >= 3 and qas:
            articles.append({"title": art["title"], "paras": paras, "qas": qas})
    print(f"Loaded {len(articles)} real Wikipedia articles.", flush=True)
    return articles


def build_multi_needle_prompts(articles, tokenizer, n=12, target_tokens=2300, seed=42):
    rng = random.Random(seed)
    all_paras = [p for a in articles for p in a["paras"]]
    rng.shuffle(all_paras)
    cities = [
        ("Alpha", "Shimoga", "Udupi", "Hubli"),
        ("Beta", "Belgaum", "Bidar", "Gulbarga"),
        ("Gamma", "Mysuru", "Tumkur", "Raichur"),
        ("Delta", "Bellary", "Hassan", "Mandya"),
    ]
    prompts = []
    p_cursor = 0
    for i in range(n):
        c_grp = cities[i % len(cities)]
        codes = [str(rng.randint(100000, 999999)) for _ in range(3)]
        chunk_paras = []
        tok_count = 0
        while tok_count < target_tokens:
            para = all_paras[p_cursor % len(all_paras)]
            p_cursor += 1
            chunk_paras.append(para)
            tok_count += len(tokenizer.encode(para, add_special_tokens=False))
        L_p = len(chunk_paras)
        chunk_paras.insert(int(0.82 * L_p), f"ARCHIVE RECORD: The vault passkey for {c_grp[3]} Station is {codes[2]}.")
        chunk_paras.insert(int(0.50 * L_p), f"ARCHIVE RECORD: The vault passkey for {c_grp[2]} Station is {codes[1]}.")
        chunk_paras.insert(int(0.15 * L_p), f"ARCHIVE RECORD: The vault passkey for {c_grp[1]} Station is {codes[0]}.")
        text = (
            "\n\n".join(chunk_paras)
            + f"\n\nQuestion: List the three vault passkeys for {c_grp[1]} Station, {c_grp[2]} Station, and {c_grp[3]} Station.\n"
            + f"Answer: {c_grp[1]}: "
        )
        prompts.append({"text": text, "answers": codes})
    return prompts


def build_multidoc_qa_prompts(articles, tokenizer, n=20, target_tokens=2100, seed=123):
    rng = random.Random(seed)
    prompts = []
    for i in range(n):
        gold_art = articles[i % len(articles)]
        gold_para, question, answers = rng.choice(gold_art["qas"])
        distractors = []
        tok_count = len(tokenizer.encode(gold_para, add_special_tokens=False))
        tries = 0
        while tok_count < target_tokens and tries < 200:
            tries += 1
            other = articles[rng.randrange(len(articles))]
            if other["title"] == gold_art["title"]:
                continue
            dp = rng.choice(other["paras"])
            distractors.append(dp)
            tok_count += len(tokenizer.encode(dp, add_special_tokens=False))
        depth = 0.15 + 0.65 * ((i % 5) / 4.0)
        pos = max(1, min(len(distractors), int(depth * len(distractors))))
        docs = distractors[:pos] + [gold_para] + distractors[pos:]
        text = (
            "Read the following Wikipedia excerpts carefully and answer the question concisely.\n\n"
            + "\n\n".join(docs)
            + f"\n\nQuestion: {question}\nShort Answer:"
        )
        prompts.append({"text": text, "answers": answers})
    return prompts


def build_wiki_ppl_prompts(articles, tokenizer, n=12, ctx_tokens=2048, cont_tokens=128):
    prompts = []
    for art in articles:
        ids = tokenizer.encode("\n\n".join(art["paras"]), add_special_tokens=False)
        if len(ids) >= ctx_tokens + cont_tokens:
            prompts.append({"ctx_ids": ids[:ctx_tokens], "cont_ids": ids[ctx_tokens : ctx_tokens + cont_tokens]})
        if len(prompts) >= n:
            break
    return prompts


# ---------------------------------------------------------------------------
# 4. Unclamped TWO-SIDED Paired Sign-Flip Permutation Tests (Exact for n<=14)
# ---------------------------------------------------------------------------

def paired_sign_flip_two_sided(diffs, n_perm=16384, seed=0):
    """
    Unclamped TWO-SIDED paired sign-flip p-value: Pr(|mean(s * d)| >= |mean(d)|).
    Uses exact exhaustive 2^n enumeration when n <= 14; Monte Carlo when n > 14.
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    obs = abs(float(diffs.mean()))
    if obs == 0.0:
        return 1.0, ("exact" if n <= 14 else "MC")
    if n <= 14:
        # Exact exhaustive enumeration over all 2^n sign vectors
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        means = np.abs(signs @ diffs) / n
        ge = int(np.sum(means >= obs - 1e-12))
        return ge / (2 ** n), "exact"
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    means = np.abs(signs @ diffs) / n
    ge = int(np.sum(means >= obs - 1e-12))
    return (ge + 1) / (n_perm + 1), "MC"


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(pred, gold_list):
    pred_toks = normalize_answer(pred).split()
    best = 0.0
    for g in gold_list:
        g_toks = normalize_answer(g).split()
        if not pred_toks or not g_toks:
            continue
        common = collections.Counter(pred_toks) & collections.Counter(g_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        p = num_same / len(pred_toks)
        r = num_same / len(g_toks)
        best = max(best, 2 * p * r / (p + r))
    return best


def qa_sub_em(pred, gold_list):
    p_norm = normalize_answer(pred)
    return 1.0 if any(normalize_answer(g) in p_norm for g in gold_list if normalize_answer(g)) else 0.0


def greedy_decode_from_cache(model, first_logits, cache, L, max_new_tokens, device, stop_id=None):
    gen_ids = []
    next_tok = torch.argmax(first_logits[:, -1, :], dim=-1, keepdim=True)
    gen_ids.append(int(next_tok.item()))
    cur_cache = cache
    for step in range(max_new_tokens - 1):
        if stop_id is not None and gen_ids[-1] == stop_id:
            break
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
    return gen_ids


def score_wiki_ppl_exact(model, first_logits, cache, cache_len, L, cont_ids, dtype, device):
    T = cont_ids.shape[1]
    nll0 = F.cross_entropy(first_logits[:, -1, :].float(), cont_ids[:, 0], reduction="sum").item()
    if T <= 1:
        return nll0
    q_len = T - 1
    pos_ids = torch.arange(L, L + q_len, dtype=torch.long, device=device).unsqueeze(0)
    cache_pos = torch.arange(cache_len, cache_len + q_len, dtype=torch.long, device=device)
    attn_mask = make_chunk_causal_mask(cache_len, q_len, dtype, device)
    with torch.no_grad():
        out = model(
            input_ids=cont_ids[:, :-1],
            position_ids=pos_ids,
            cache_position=cache_pos,
            attention_mask=attn_mask,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
    nll_rest = F.cross_entropy(out.logits[0].float(), cont_ids[0, 1:], reduction="sum").item()
    return (nll0 + nll_rest) / T


# ---------------------------------------------------------------------------
# 5. Unified 20% / 10% / 5% Rebuttal Runner
# ---------------------------------------------------------------------------

def run_v2_rebuttal(model_id="Qwen/Qwen2.5-1.5B-Instruct", kv_ratios=(0.20, 0.10, 0.05), W=16):
    print(f"\n{'=' * 96}", flush=True)
    print(f"SpineKV v2 REBUTTAL SUITE: {model_id} | Budgets: {[int(r*100) for r in kv_ratios]}% | W={W}", flush=True)
    print(f"{'=' * 96}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, attn_implementation="sdpa_obs"
    ).to(device)
    model.eval()
    print(f"Loaded on {device} ({dtype}, sdpa_obs) in {time.time() - t0:.1f}s", flush=True)

    articles = load_squad_articles()
    mn_prompts = build_multi_needle_prompts(articles, tokenizer, n=12, target_tokens=2300)
    qa_prompts = build_multidoc_qa_prompts(articles, tokenizer, n=20, target_tokens=2100)
    ppl_prompts = build_wiki_ppl_prompts(articles, tokenizer, n=12, ctx_tokens=2048, cont_tokens=128)

    core_methods = ["full", "h2o_obs", "h2o_rec", "snapkv", "keydiff_snapkv", "qd_pool5", "spinekv"]
    ab_methods = ["ab_pool_local", "ab_no_donor", "ab_lam05", "ab_causal_renorm"]

    methods_by_r = {r: (core_methods + ab_methods if r == 0.05 else core_methods) for r in kv_ratios}
    res = {
        r: {
            "mn_rec": {m: [] for m in methods_by_r[r]},
            "mn_a3": {m: [] for m in methods_by_r[r]},
            "qa_em": {m: [] for m in methods_by_r[r]},
            "qa_f1": {m: [] for m in methods_by_r[r]},
            "wiki_nll": {m: [] for m in methods_by_r[r]},
        }
        for r in kv_ratios
    }
    policy_ms = {m: [] for m in core_methods[1:]}
    e2e_ms = {m: [] for m in core_methods[1:]}
    recent_surv_5pct = {m: [] for m in ("spinekv", "ab_causal_renorm", "h2o_obs", "qd_pool5")}

    H_q = model.config.num_attention_heads

    # --- [1/3] Multi-Needle ---
    t1 = time.time()
    for i, item in enumerate(mn_prompts, 1):
        input_ids = tokenizer(item["text"], return_tensors="pt").to(device)["input_ids"]
        L = input_ids.shape[1]
        _, first_logits, probs_obs, ks, vs = prefill_with_obs_probs(model, input_ids, W=W)
        H_kv = ks[0].shape[1]
        gqa = H_q // H_kv
        K_np = np.stack([k[0].float().cpu().numpy() for k in ks], axis=0)

        full_cache = build_pruned_cache(ks, vs)
        gen_full = greedy_decode_from_cache(model, first_logits, full_cache, L, 40, device, tokenizer.eos_token_id)
        pred_full = tokenizer.decode(gen_full, skip_special_tokens=True)
        hits_full = sum(1 for c in item["answers"] if c in pred_full)

        for r in kv_ratios:
            res[r]["mn_rec"]["full"].append(hits_full / 3.0)
            res[r]["mn_a3"]["full"].append(1.0 if hits_full == 3 else 0.0)
            budget = max(32, int(round(r * L)))
            for m in methods_by_r[r][1:]:
                if torch.cuda.is_available() and r == 0.20 and m in policy_ms:
                    torch.cuda.synchronize()
                tp0 = time.perf_counter()
                keep = select_indices_from_probs(probs_obs, K_np, H_kv, gqa, budget, m)
                tp1 = time.perf_counter()
                nks, nvs = gather_pruned_kv(ks, vs, keep)
                cache = build_pruned_cache(nks, nvs)
                if torch.cuda.is_available() and r == 0.20 and m in policy_ms:
                    torch.cuda.synchronize()
                tp2 = time.perf_counter()
                if r == 0.20 and m in policy_ms:
                    policy_ms[m].append((tp1 - tp0) * 1000.0)
                    e2e_ms[m].append((tp2 - tp0) * 1000.0)
                if r == 0.05 and m in recent_surv_5pct:
                    # Fraction of last W tokens [L-W, L-1] retained across all layers & KV heads
                    surv = float(np.mean(keep >= (L - W)) * budget / W)
                    recent_surv_5pct[m].append(surv)

                gen_ids = greedy_decode_from_cache(model, first_logits, cache, L, 40, device, tokenizer.eos_token_id)
                pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
                hits = sum(1 for c in item["answers"] if c in pred)
                res[r]["mn_rec"][m].append(hits / 3.0)
                res[r]["mn_a3"][m].append(1.0 if hits == 3 else 0.0)
        if i % 4 == 0 or i == len(mn_prompts):
            print(f"  [1/3] Multi-Needle: {i}/{len(mn_prompts)} ({time.time() - t1:.1f}s)", flush=True)

    # --- [2/3] Multi-Doc WikiQA ---
    t2 = time.time()
    for i, item in enumerate(qa_prompts, 1):
        input_ids = tokenizer(item["text"], return_tensors="pt").to(device)["input_ids"]
        L = input_ids.shape[1]
        _, first_logits, probs_obs, ks, vs = prefill_with_obs_probs(model, input_ids, W=W)
        H_kv = ks[0].shape[1]
        gqa = H_q // H_kv
        K_np = np.stack([k[0].float().cpu().numpy() for k in ks], axis=0)

        full_cache = build_pruned_cache(ks, vs)
        gen_full = greedy_decode_from_cache(model, first_logits, full_cache, L, 20, device, tokenizer.eos_token_id)
        pred_full = tokenizer.decode(gen_full, skip_special_tokens=True).split("\n")[0].strip()
        em_full, f1_full = qa_sub_em(pred_full, item["answers"]), qa_f1(pred_full, item["answers"])

        for r in kv_ratios:
            res[r]["qa_em"]["full"].append(em_full)
            res[r]["qa_f1"]["full"].append(f1_full)
            budget = max(32, int(round(r * L)))
            for m in methods_by_r[r][1:]:
                keep = select_indices_from_probs(probs_obs, K_np, H_kv, gqa, budget, m)
                nks, nvs = gather_pruned_kv(ks, vs, keep)
                cache = build_pruned_cache(nks, nvs)
                gen_ids = greedy_decode_from_cache(model, first_logits, cache, L, 20, device, tokenizer.eos_token_id)
                pred = tokenizer.decode(gen_ids, skip_special_tokens=True).split("\n")[0].strip()
                res[r]["qa_em"][m].append(qa_sub_em(pred, item["answers"]))
                res[r]["qa_f1"][m].append(qa_f1(pred, item["answers"]))
        if i % 5 == 0 or i == len(qa_prompts):
            print(f"  [2/3] Multi-Doc QA: {i}/{len(qa_prompts)} ({time.time() - t2:.1f}s)", flush=True)

    # --- [3/3] Real Wikipedia PPL (Verified 4D Mask across ALL 3 budgets) ---
    t3 = time.time()
    for i, item in enumerate(ppl_prompts, 1):
        ctx_ids = torch.tensor([item["ctx_ids"]], dtype=torch.long, device=device)
        cont_ids = torch.tensor([item["cont_ids"]], dtype=torch.long, device=device)
        L = ctx_ids.shape[1]
        _, first_logits, probs_obs, ks, vs = prefill_with_obs_probs(model, ctx_ids, W=W)
        H_kv = ks[0].shape[1]
        gqa = H_q // H_kv
        K_np = np.stack([k[0].float().cpu().numpy() for k in ks], axis=0)

        full_cache = build_pruned_cache(ks, vs)
        nll_full = score_wiki_ppl_exact(model, first_logits, full_cache, L, L, cont_ids, dtype, device)
        if i == 1:
            print(f"  [WikiPPL sanity check] Full-KV prompt #1 PPL = {math.exp(nll_full):.2f}", flush=True)
        for r in kv_ratios:
            res[r]["wiki_nll"]["full"].append(nll_full)
            budget = max(32, int(round(r * L)))
            for m in methods_by_r[r][1:]:
                keep = select_indices_from_probs(probs_obs, K_np, H_kv, gqa, budget, m)
                nks, nvs = gather_pruned_kv(ks, vs, keep)
                cache = build_pruned_cache(nks, nvs)
                nll = score_wiki_ppl_exact(model, first_logits, cache, budget, L, cont_ids, dtype, device)
                res[r]["wiki_nll"][m].append(nll)
        if i % 4 == 0 or i == len(ppl_prompts):
            print(f"  [3/3] Wiki PPL:     {i}/{len(ppl_prompts)} ({time.time() - t3:.1f}s)", flush=True)

    # --- Print Full Tables + Exact TWO-SIDED Paired Sign-Flip Significance ---
    for r in kv_ratios:
        R = res[r]
        print(f"\n{'=' * 96}")
        print(f"RESULTS: {model_id} @ {int(r * 100)}% KV Budget (~{int(r*2300)} / 2300 tokens)")
        print(f"{'=' * 96}")
        print(f"{'Method':<18} | {'3-Needle Rec':<12} | {'All-3 EM':<9} | {'WikiQA EM':<9} | {'WikiQA F1':<9} | {'Wiki PPL':<9}")
        print("-" * 96)
        for m in methods_by_r[r]:
            rec = np.mean(R["mn_rec"][m]) * 100.0
            a3 = np.mean(R["mn_a3"][m]) * 100.0
            em = np.mean(R["qa_em"][m]) * 100.0
            f1 = np.mean(R["qa_f1"][m]) * 100.0
            ppl = math.exp(np.mean(R["wiki_nll"][m]))
            print(f"{m:<18} | {rec:10.1f}%  | {a3:7.1f}%  | {em:7.1f}%  | {f1:7.1f}%  | {ppl:8.3f}")

        print("\nUNCLAMPED TWO-SIDED Paired Sign-Flip Tests (SpineKV vs Baselines; + = SpineKV better):")
        for ctrl in ("h2o_obs", "h2o_rec", "snapkv", "keydiff_snapkv", "qd_pool5"):
            d_rec = np.array(R["mn_rec"]["spinekv"]) - np.array(R["mn_rec"][ctrl])
            d_a3  = np.array(R["mn_a3"]["spinekv"])  - np.array(R["mn_a3"][ctrl])
            d_em  = np.array(R["qa_em"]["spinekv"])  - np.array(R["qa_em"][ctrl])
            d_f1  = np.array(R["qa_f1"]["spinekv"])  - np.array(R["qa_f1"][ctrl])
            d_nll = np.array(R["wiki_nll"][ctrl])   - np.array(R["wiki_nll"]["spinekv"])
            p_rec, _ = paired_sign_flip_two_sided(d_rec)
            p_a3, _  = paired_sign_flip_two_sided(d_a3)
            p_em, _  = paired_sign_flip_two_sided(d_em)
            p_f1, _  = paired_sign_flip_two_sided(d_f1)
            p_nll, _ = paired_sign_flip_two_sided(d_nll)
            print(
                f"  vs {ctrl:<14} | "
                f"Rec:{d_rec.mean()*100:+5.1f}%(p={p_rec:.4f}) | "
                f"All3:{d_a3.mean()*100:+5.1f}%(p={p_a3:.4f}) | "
                f"QA-EM:{d_em.mean()*100:+5.1f}%(p={p_em:.4f}) | "
                f"QA-F1:{d_f1.mean()*100:+4.1f}%(p={p_f1:.4f}) | "
                f"NLL:{d_nll.mean():+.4f}(p={p_nll:.4f})"
            )

    print(f"\n{'=' * 96}")
    print("DIAGNOSTICS: Timing Breakdown (20% KV, L~2300) & Recent-Window [L-16, L-1] Survival at 5% KV")
    print(f"{'=' * 96}")
    for m in core_methods[1:]:
        print(f"  {m:<16} | CPU Policy: {np.mean(policy_ms[m]):6.1f} ms | End-to-End (Policy+GPU Gather+Cache): {np.mean(e2e_ms[m]):6.1f} ms")
    print("  Recent-window survival rate (fraction of last W=16 prompt tokens kept at 5% KV):")
    for m, vals in recent_surv_5pct.items():
        print(f"    {m:<18}: {np.mean(vals)*100:5.1f}%")


def main():
    run_v2_rebuttal("Qwen/Qwen2.5-1.5B-Instruct", kv_ratios=(0.20, 0.10, 0.05), W=16)


if __name__ == "__main__":
    main()
