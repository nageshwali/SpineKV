#!/usr/bin/env python3
"""
Extreme-Compression Long-Context KV-Cache Sweep (10% & 5% KV Budget)
Model: Qwen/Qwen2.5-1.5B-Instruct (~2.1K - 2.4K tokens, SDPA O(W*L) wrapper)

Benchmarks (all zero-login, auto-downloaded):
  1. 3-Needle Retrieval (RULER-style, ~2.3K tok, n=12): Recall & All-3 EM
  2. Real Multi-Doc Wikipedia QA (SQuAD v1.1 dev, ~2.1K tok, n=20): EM & Token F1
  3. Real Wikipedia Long-Context PPL (2048 ctx + 128 cont, n=12): Verified 4D causal mask

Compares: Full-KV, H2O, SnapKV, KeyDiff-SnapKV, QD_Pool5, AC1P (cleaned)
at BOTH 10% KV (10x compression) and 5% KV (20x compression).
"""

import collections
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
# 1. Eviction Policies (identical budget per layer, pure NumPy)
# ---------------------------------------------------------------------------

def select_indices_from_probs(probs_obs, K_all_np, num_kv_heads, gqa_group_size, budget, method):
    N_L, H_q, W, L = probs_obs.shape
    H_kv = num_kv_heads
    budget = min(budget, L)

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

    if method == "ac1p":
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
                score = zu[l_i, h] + cons
                out[l_i, h] = np.sort(np.argpartition(-score, budget - 1)[:budget])
        return out

    raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# 2. SDPA-Compatible O(W*L) Attention Wrapper
# ---------------------------------------------------------------------------

_OBS_CAPTURE = {"active": False, "W": 16, "probs": {}}


def _sdpa_with_obs_capture(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling,
    dropout=0.0,
    **kwargs,
):
    if _OBS_CAPTURE["active"]:
        L_q = query.shape[2]
        L_k = key.shape[2]
        W_eff = min(_OBS_CAPTURE["W"], L_q)
        gqa = query.shape[1] // key.shape[1]
        k_rep = key.repeat_interleave(gqa, dim=1) if gqa > 1 else key
        q_obs = query[:, :, -W_eff:, :]
        logits = torch.matmul(q_obs, k_rep.transpose(-1, -2)) * scaling
        if attention_mask is not None:
            mask_slice = attention_mask[:, :, -W_eff:, :L_k]
            logits = logits + mask_slice
        else:
            q_pos = torch.arange(L_k - W_eff, L_k, device=query.device).unsqueeze(1)
            k_pos = torch.arange(L_k, device=query.device).unsqueeze(0)
            logits = logits.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), torch.finfo(logits.dtype).min)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)[0].detach().cpu().numpy()
        _OBS_CAPTURE["probs"][module.layer_idx] = probs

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
            out = model(
                input_ids=input_ids,
                use_cache=True,
                output_attentions=False,
                return_dict=True,
            )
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
    """Exact 4D additive causal mask [1, 1, q_len, cache_len + q_len] for SDPA with pre-filled cache."""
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
            print(f"  Download retry {attempt + 1}/3 after: {e}", flush=True)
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
    print(f"Loaded {len(articles)} real Wikipedia articles from SQuAD v1.1 dev.", flush=True)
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
        n1 = f"ARCHIVE RECORD: The vault passkey for {c_grp[1]} Station is {codes[0]}."
        n2 = f"ARCHIVE RECORD: The vault passkey for {c_grp[2]} Station is {codes[1]}."
        n3 = f"ARCHIVE RECORD: The vault passkey for {c_grp[3]} Station is {codes[2]}."
        chunk_paras.insert(int(0.82 * L_p), n3)
        chunk_paras.insert(int(0.50 * L_p), n2)
        chunk_paras.insert(int(0.15 * L_p), n1)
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
            f"Read the following Wikipedia excerpts carefully and answer the question concisely.\n\n"
            f"{chr(10).join(docs)}\n\nQuestion: {question}\nShort Answer:"
        )
        prompts.append({"text": text, "answers": answers})
    return prompts


def build_wiki_ppl_prompts(articles, tokenizer, n=12, ctx_tokens=2048, cont_tokens=128):
    prompts = []
    for art in articles:
        full_text = "\n\n".join(art["paras"])
        ids = tokenizer.encode(full_text, add_special_tokens=False)
        if len(ids) >= ctx_tokens + cont_tokens:
            prompts.append({
                "ctx_ids": ids[:ctx_tokens],
                "cont_ids": ids[ctx_tokens : ctx_tokens + cont_tokens],
            })
        if len(prompts) >= n:
            break
    return prompts


# ---------------------------------------------------------------------------
# 4. Scoring Helpers
# ---------------------------------------------------------------------------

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
    """Exact continuation NLL using an explicit 4D causal mask + cache_position."""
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
# 5. Multi-Budget Sweep Runner (Prefills ONCE, evaluates 10% and 5% together!)
# ---------------------------------------------------------------------------

def run_sweep(model_id="Qwen/Qwen2.5-1.5B-Instruct", kv_ratios=(0.10, 0.05), W=16):
    print(f"\n{'=' * 84}", flush=True)
    print(f"EXTREME-COMPRESSION SWEEP: {model_id} | Budgets: {[int(r*100) for r in kv_ratios]}% | W={W}", flush=True)
    print(f"{'=' * 84}", flush=True)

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
    print(f"Suites ready: Multi-Needle={len(mn_prompts)}, WikiQA={len(qa_prompts)}, WikiPPL={len(ppl_prompts)}", flush=True)

    methods = ["full", "h2o", "snapkv", "keydiff_snapkv", "qd_pool5", "ac1p"]
    res = {
        r: {
            "mn_rec": {m: [] for m in methods},
            "mn_a3": {m: [] for m in methods},
            "qa_em": {m: [] for m in methods},
            "qa_f1": {m: [] for m in methods},
            "wiki_nll": {m: [] for m in methods},
        }
        for r in kv_ratios
    }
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

        # Full-KV once per prompt
        full_cache = build_pruned_cache(ks, vs)
        gen_full = greedy_decode_from_cache(model, first_logits, full_cache, L, 40, device, tokenizer.eos_token_id)
        pred_full = tokenizer.decode(gen_full, skip_special_tokens=True)
        hits_full = sum(1 for c in item["answers"] if c in pred_full)
        for r in kv_ratios:
            res[r]["mn_rec"]["full"].append(hits_full / 3.0)
            res[r]["mn_a3"]["full"].append(1.0 if hits_full == 3 else 0.0)
            budget = max(32, int(round(r * L)))
            for m in methods[1:]:
                keep = select_indices_from_probs(probs_obs, K_np, H_kv, gqa, budget, m)
                nks, nvs = gather_pruned_kv(ks, vs, keep)
                cache = build_pruned_cache(nks, nvs)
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
        em_full = qa_sub_em(pred_full, item["answers"])
        f1_full = qa_f1(pred_full, item["answers"])
        for r in kv_ratios:
            res[r]["qa_em"]["full"].append(em_full)
            res[r]["qa_f1"]["full"].append(f1_full)
            budget = max(32, int(round(r * L)))
            for m in methods[1:]:
                keep = select_indices_from_probs(probs_obs, K_np, H_kv, gqa, budget, m)
                nks, nvs = gather_pruned_kv(ks, vs, keep)
                cache = build_pruned_cache(nks, nvs)
                gen_ids = greedy_decode_from_cache(model, first_logits, cache, L, 20, device, tokenizer.eos_token_id)
                pred = tokenizer.decode(gen_ids, skip_special_tokens=True).split("\n")[0].strip()
                res[r]["qa_em"][m].append(qa_sub_em(pred, item["answers"]))
                res[r]["qa_f1"][m].append(qa_f1(pred, item["answers"]))
        if i % 5 == 0 or i == len(qa_prompts):
            print(f"  [2/3] Multi-Doc QA: {i}/{len(qa_prompts)} ({time.time() - t2:.1f}s)", flush=True)

    # --- [3/3] Real Wikipedia PPL (Verified 4D Mask) ---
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
            for m in methods[1:]:
                keep = select_indices_from_probs(probs_obs, K_np, H_kv, gqa, budget, m)
                nks, nvs = gather_pruned_kv(ks, vs, keep)
                cache = build_pruned_cache(nks, nvs)
                nll = score_wiki_ppl_exact(model, first_logits, cache, budget, L, cont_ids, dtype, device)
                res[r]["wiki_nll"][m].append(nll)
        if i % 4 == 0 or i == len(ppl_prompts):
            print(f"  [3/3] Wiki PPL:     {i}/{len(ppl_prompts)} ({time.time() - t3:.1f}s)", flush=True)

    # --- Print Results for Each Budget ---
    for r in kv_ratios:
        R = res[r]
        print(f"\n{'=' * 84}")
        print(f"RESULTS: {model_id} @ {int(r * 100)}% KV Budget (~{int(r*2300)} / 2300 tokens)")
        print(f"{'=' * 84}")
        print(f"{'Method':<15} | {'3-Needle Rec':<13} | {'All-3 EM':<9} | {'WikiQA EM':<10} | {'WikiQA F1':<9} | {'Wiki PPL':<9}")
        print("-" * 84)
        for m in methods:
            rec = np.mean(R["mn_rec"][m]) * 100.0
            a3 = np.mean(R["mn_a3"][m]) * 100.0
            em = np.mean(R["qa_em"][m]) * 100.0
            f1 = np.mean(R["qa_f1"][m]) * 100.0
            ppl = math.exp(np.mean(R["wiki_nll"][m]))
            print(f"{m:<15} | {rec:11.1f}%  | {a3:7.1f}%  | {em:8.1f}%  | {f1:7.1f}%  | {ppl:8.3f}")

        print("\nPaired Significance (AC1P vs Baselines; positive = AC1P better):")
        for ctrl in ("h2o", "snapkv", "keydiff_snapkv", "qd_pool5"):
            d_mn = np.array(R["mn_rec"]["ac1p"]) - np.array(R["mn_rec"][ctrl])
            d_qa = np.array(R["qa_f1"]["ac1p"]) - np.array(R["qa_f1"][ctrl])
            d_ppl = np.array(R["wiki_nll"][ctrl]) - np.array(R["wiki_nll"]["ac1p"])
            print(
                f"  vs {ctrl:<14} | "
                f"3-Needle: {d_mn.mean()*100:+5.1f}% (p={paired_sign_flip_p(d_mn):.4f}) | "
                f"WikiQA F1: {d_qa.mean()*100:+5.1f}% (p={paired_sign_flip_p(d_qa):.4f}) | "
                f"Wiki NLL: {d_ppl.mean():+.4f} (p={paired_sign_flip_p(d_ppl):.4f})"
            )


def main():
    run_sweep("Qwen/Qwen2.5-1.5B-Instruct", kv_ratios=(0.10, 0.05), W=16)


if __name__ == "__main__":
    main()
