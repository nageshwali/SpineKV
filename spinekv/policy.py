"""
SpineKV (AC1P): Cross-Layer Consensus KV-Cache Eviction Policy
Training-free, post-prefill KV-cache eviction with O(W*L) SDPA-compatible observation capture.
License: Apache-2.0
"""

import numpy as np


def select_spinekv_indices(
    probs_obs: np.ndarray,
    num_kv_heads: int,
    gqa_group_size: int,
    budget: int,
    beta: float = 4.0,
    pool_kernel: int = 5,
) -> np.ndarray:
    """
    Select top-`budget` token indices per layer and KV head using SpineKV (AC1P):
        score_{l,h}(t) = z_u(l, h, t) + 0.5 * mean_{all}(z_s)(t) + 0.5 * mean_{mid_donor}(z_s)(t)

    Args:
        probs_obs: Post-RoPE attention probabilities for the last W prompt tokens,
                   shape [N_L, H_q, W, L].
        num_kv_heads: Number of KV heads (H_kv).
        gqa_group_size: Query heads per KV head (H_q // H_kv).
        budget: Number of KV tokens to retain per layer/head (budget <= L).
        beta: Exponential query decay rate over observation window (default 4.0).
        pool_kernel: Boxcar pooling width for consensus span smoothing (default 5).

    Returns:
        Sorted int64 indices of shape [N_L, H_kv, budget].
    """
    N_L, H_q, W, L = probs_obs.shape
    H_kv = num_kv_heads
    budget = min(int(budget), L)

    age = (W - 1) - np.arange(W, dtype=np.float64)
    w = np.exp(-beta * age / max(1, W - 1))
    w /= w.sum()

    ker = np.ones(pool_kernel, dtype=np.float64)
    norm_den = np.convolve(np.ones(L, dtype=np.float64), ker, mode="same")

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


_OBS_STATE = {"active": False, "W": 16, "probs": {}}


def register_sdpa_obs_attention(name: str = "sdpa_obs") -> str:
    """
    Registers a PyTorch SDPA-compatible attention function in HuggingFace transformers
    that captures exact O(W*L) observation-window attention probabilities without
    materializing the full L x L attention matrix.
    """
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def _sdpa_obs(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        if _OBS_STATE["active"]:
            L_q, L_k = query.shape[2], key.shape[2]
            W_eff = min(_OBS_STATE["W"], L_q)
            gqa = query.shape[1] // key.shape[1]
            k_rep = key.repeat_interleave(gqa, dim=1) if gqa > 1 else key
            q_obs = query[:, :, -W_eff:, :]
            logits = torch.matmul(q_obs, k_rep.transpose(-1, -2)) * scaling
            if attention_mask is not None:
                logits = logits + attention_mask[:, :, -W_eff:, :L_k]
            else:
                q_pos = torch.arange(L_k - W_eff, L_k, device=query.device).unsqueeze(1)
                k_pos = torch.arange(L_k, device=query.device).unsqueeze(0)
                logits = logits.masked_fill(
                    (k_pos > q_pos).unsqueeze(0).unsqueeze(0), torch.finfo(logits.dtype).min
                )
            _OBS_STATE["probs"][module.layer_idx] = (
                torch.softmax(logits, dim=-1, dtype=torch.float32)[0].detach().cpu().numpy()
            )
        return ALL_ATTENTION_FUNCTIONS["sdpa"](
            module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
        )

    ALL_ATTENTION_FUNCTIONS[name] = _sdpa_obs
    return name


def prefill_with_obs_probs(model, input_ids, W: int = 16):
    """Runs SDPA prefill and returns (past_key_values, logits, probs_obs [N_L, H_q, W, L])."""
    import torch

    _OBS_STATE["active"] = True
    _OBS_STATE["W"] = W
    _OBS_STATE["probs"] = {}
    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=True, output_attentions=False, return_dict=True)
    finally:
        _OBS_STATE["active"] = False

    N_L = len(_OBS_STATE["probs"])
    probs_obs = np.stack([_OBS_STATE["probs"][i] for i in range(N_L)], axis=0)
    _OBS_STATE["probs"] = {}
    return out.past_key_values, out.logits, probs_obs
