[[https://zenodo.org/badge/github/1502018490.svg]](https://doi.org/10.5281/zenodo.25389135)
# SpineKV: Cross-Layer Consensus KV-Cache Eviction Under Extreme Compression

**SpineKV** (candidate identifier `AC1P`) is a training-free, post-prefill KV-cache eviction policy with fixed constants (`W=16, beta=4.0, k=5, lambda=1.0`) designed for extreme compression regimes (**5%–10% KV budget**, i.e., **10×–20×** post-prefill decoding KV memory reduction).

It couples two complementary scoring scales:
1. **Sharp per-head unpooled observation attention (`z_u`)** — preserves attention sinks, punctuation, and local syntactic anchors that protect language-modeling perplexity.
2. **Smooth cross-layer consensus (`c`)** — averages the all-layer mean and mid-depth donor layer (`l_mid = floor(N_L / 2)`) of 5-token pooled, exponentially query-decayed observation attention (`z_s`), rescuing multi-token factual spans across all layers.

## Key Verified Results (`Qwen/Qwen2.5-1.5B-Instruct`, ~2.1K–2.4K tokens, SQuAD v1.1 dev)

| KV Budget | Method | 3-Needle Rec | All-3 EM | WikiQA EM | WikiQA F1 | Wiki PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 100% | Full-KV (Reference) | 100.0% | 100.0% | 70.0% | 24.0% | 8.459 |
| 10% (~230 tok) | H2O_obs / H2O+Rec | 2.8% | 0.0% | 65.0% | 21.0% / 21.9% | 8.542 / 8.538 |
| 10% (~230 tok) | SnapKV | 72.2% | 41.7% | **70.0%** | 23.9% | 8.545 |
| 10% (~230 tok) | KeyDiff-SnapKV | 83.3% | 66.7% | 65.0% | 22.7% | 8.547 |
| 10% (~230 tok) | QD_Pool5 | 80.6% | 50.0% | 65.0% | **24.3%** | **8.499** |
| 10% (~230 tok) | **SpineKV (Ours)** | **100.0%** | **100.0%** | 65.0% | 22.1% | 8.509 |
| 5% (~115 tok) | H2O_obs / H2O+Rec | 0.0% | 0.0% | 60.0% | 22.4% / 23.9% | 8.616 / **8.587** |
| 5% (~115 tok) | SnapKV | 13.9% | 0.0% | 65.0% | 24.3% | 8.653 |
| 5% (~115 tok) | KeyDiff-SnapKV | 13.9% | 0.0% | 65.0% | 25.1% | 8.632 |
| 5% (~115 tok) | QD_Pool5 | 55.6% | 25.0% | **70.0%** | **26.0%** | 8.645 |
| 5% (~115 tok) | **SpineKV (Ours)** | **91.7%** | **75.0%** | 60.0% | 22.0% | 8.633 |

* **Statistical Significance (Unclamped Two-Sided Paired Sign-Flip Tests):** At 5% KV, SpineKV beats every baseline on both 3-Needle Recall (`p <= 0.0078`) and All-3 EM (`p <= 0.0312`; `p = 0.0039` vs. H2O, H2O+Rec, SnapKV, and KeyDiff-SnapKV).
* **Documented Trade-Off:** At 5% KV, SpineKV trails pooled layer-local baselines on extractive Multi-Document WikiQA by 5.0–10.0 EM points and 2.3–4.0 F1 points (`p in [0.090, 1.000]` at `n=20`). Single-factor ablations (`ab_pool_local`) show pooling the local term recovers WikiQA (65.0% EM / 24.4% F1) and boosts 5% All-3 EM to 83.3% at a `+0.070` Wiki PPL cost (`8.703` vs. `8.633`).

## Quick Reproduction (Free Colab T4, Zero Login)

```bash
pip install -r requirements.txt
python3 scripts/eval_v2_rebuttal.py
```

## License

Apache-2.0. See `LICENSE`.
