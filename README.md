# CRME: Confidence-Aware Multi-Scale Causal Relational Multi-Path Enhancement for TKGs

PyTorch implementation of **CRME** (*Confidence-Aware Multi-Scale Causal Relational Multi-Path Enhancement*), built on the **TEVA (Tri-Evidence Verify-then-Arbitrate)** paradigm for extrapolative reasoning on Temporal Knowledge Graphs (TKGs).

CRME is **100% strictly causal** ($t' < t_q$ only — independently verified via 3 rounds of adversarial real-data perturbation auditing with `0.0` bitwise logit invariance across both Relation Prediction and Entity Prediction v2) and uses **zero learnable entity-ID embedding tables** (3.73–3.99M parameters for Relation Prediction; 1.02–1.11M parameters for Entity Prediction, independent of graph entity count).

<p align="center">
  <img src="results/crme_v3/figures/fig_paradigm_teva_vector.png" width="96%" alt="TEVA Paradigm"/>
</p>

## The TEVA Paradigm (Tri-Evidence Verify-then-Arbitrate)

1. **Tri-Evidence Decomposition (Strict Causal History $t' < t_q$)**:
   - **Trigger Evidence ($\mathcal{E}_{\text{trig}}$)**: Short-horizon $L$-step multi-hop local paths (`crme/dataset.py`, leak-free Controlled Random Walk R1–R10) capturing acute local triggers.
   - **Inertia Evidence ($\mathcal{E}_{\text{inert}}$)**: Long-horizon multi-scale pairwise causal history (`crme/causal_memory.py`, $\gamma \in \{0.85, 0.97, 0.995\}$) capturing recurrence & reciprocity.
   - **Role Evidence ($\mathcal{E}_{\text{role}}$)**: Zero-entity-ID multi-scale behavioral role profiles ($\gamma \in \{0.95, 0.995\}$) and explicit head-tail role compatibility.
2. **Two-Stage Counterfactual Confidence Arbitration (`crme/model.py`)**:
   - **Stage 1 (Micro-Verify)**: Counterfactual marginal path supervision ($\Delta_k = \log P(\text{with } p_k) - \log P(\text{no path})$, gradient-isolated to `conf_head`) assigns confidence $\hat{c}_k$ to suppress noisy trigger paths.
   - **Stage 2 (Macro-Arbitrate)**: A 14-D reliability profile $\mathbf{e}_{\text{all}}$ dynamically routes weights $w_{\text{src}}$ and non-saturating persistence gate $\gamma_{\text{rec}}$ across four evidence regimes (*Full*, *Pair-Only*, *Path-Only*, *Cold-Start*).

---

## Main Results: 5-Benchmark Relation Prediction (Aligned with HEDRA ICLR '26 Tables 1–3)

All CRME runs were reproduced cleanly on **Linux + PyTorch 2.8.0+cu128 + single RTX 4090 (24 GB)** across **3 seeds (`42, 43, 44`)**, evaluated under unified **Single-Step Rolling Raw** (`query_dir=forward`, $2R$ candidate ranking, fair `average` tie-breaking). Baselines are quoted verbatim from `HEDRA (ICLR 2026)` Tables 1–3 (YAGO omits Hits@10 per HEDRA Table 2 since YAGO has only 10 relation types).

### ICEWS14 & ICEWS18 (Raw %)

| Approach | ICEWS14 MRR | H@1 | H@3 | H@10 | ICEWS18 MRR | H@1 | H@3 | H@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RE-GCN (SIGIR '21) | 40.85 | 28.15 | 45.33 | 68.53 | 40.68 | 27.01 | 46.31 | 69.51 |
| TiRGN (IJCAI '22) | 41.28 | 29.52 | 46.69 | 70.66 | 42.26 | 30.19 | 46.99 | 73.90 |
| DHyper (TOIS '24) | 41.71 | 29.37 | 45.69 | 69.32 | 42.84 | 29.96 | 47.52 | 70.82 |
| DECRL (NeurIPS '24) | 42.90 | 30.49 | 47.06 | 70.01 | 43.36 | 30.64 | 47.96 | 71.12 |
| HEDRA (ICLR '26) | 47.86 | 35.28 | 53.32 | 75.65 | 46.77 | 33.66 | 52.33 | 75.64 |
| **CRME (Ours, 3-Seed)** | **54.90 ± 0.13** | **40.17** | **63.14** | **84.73** | **54.53 ± 0.09** | **39.38** | **63.19** | **85.15** |

### WIKI, YAGO & GDELT (Raw %)

| Approach | WIKI MRR | H@1 | H@3 | H@10 | YAGO MRR | H@1 | H@3 | GDELT MRR | H@1 | H@3 | H@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RE-GCN (SIGIR '21) | 98.24 | 97.60 | 98.68 | 99.41 | 98.45 | 97.75 | 98.89 | 21.35 | 11.20 | 21.73 | 44.53 |
| TiRGN (IJCAI '22) | 99.00 | 98.53 | 99.35 | 99.53 | 98.53 | 97.91 | 98.90 | 22.46 | 12.10 | 22.33 | 45.89 |
| DHyper (TOIS '24) | OOM | OOM | OOM | OOM | 94.38 | 92.03 | 96.01 | OOM | OOM | OOM | OOM |
| DECRL (NeurIPS '24) | 93.20 | 90.91 | 94.33 | 98.14 | 95.84 | 94.15 | 97.09 | 22.74 | 12.56 | 22.57 | 45.07 |
| HEDRA (ICLR '26) | **99.14** | **98.73** | 99.48 | 99.79 | 99.12 | 98.77 | 99.31 | 24.64 | 13.93 | 25.53 | 49.02 |
| **CRME (Ours, 3-Seed)** | 99.02 ± 0.02 | 98.29 | **99.71** | **99.98** | **99.85 ± 0.00** | **99.74** | **99.96** | **36.59 ± 0.04** | **22.38** | **40.76** | **68.75** |

*See [results/crme_v3/EXPERIMENT_SUMMARY.md](results/crme_v3/EXPERIMENT_SUMMARY.md) for full 11-baseline tables, `BCE+R` / `Softmax+R` / `query_dir=both` controls, Few-Shot Relations (ICEWS14 `32.24%` vs. HEDRA `26.68%`; ICEWS18 `21.78%` vs. `17.44%`), Frozen Multi-Step, and Unseen-Entity breakdowns.*

### Efficiency Comparison (CRME on RTX 4090 vs. HEDRA on RTX 5090)

| Dataset | Model (GPU) | Params | Peak VRAM | Extract (Path+Causal) | Train | `total_with_extract` | Process `wall_sec` | Inference (Cold-Start) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ICEWS14** | HEDRA (RTX 5090) | 20.70M | 2.95 GB | — | 1,226.6s | 1,226.6s | — | 195.15s |
| | **CRME (RTX 4090)** | **3.96M (5.2×↓)** | **2.41 GB** | 1.1s + 4.4s | **22.3s** | **28.3s (43.4×↑)** | 32.4s | **0.09s** (5.5s) |
| **GDELT** | HEDRA (RTX 5090) | 22.10M | 9.91 GB | — | 14,274.4s | 14,274.4s | — | — |
| | **CRME (RTX 4090)** | **3.97M (5.6×↓)** | **3.72 GB (2.7×↓)** | 24.4s + 172.2s | **282.6s** | **495.3s (28.8×↑)** | 508.4s | **2.49s** |

---

## Extension: Leak-Free CRME-Entity Suite (Zero Entity-ID Embeddings, 3-Seed RTX 4090)

Using our strictly causal, query-independent **Versioned All-Entity Causal Profile** (`scripts/run_entity_suite.py`, `all_entity_versioned_v2_leakfree`; verified `0.0` bitwise logit invariance under isolated real-data target perturbation on ICEWS14, YAGO, and WIKI for both Single-Step and Frozen Multi-Step):

| Benchmark | Params | Filtered MRR (%) | H@1 (%) | H@3 (%) | H@10 (%) | Raw MRR (%) | Frozen MS Flt (s42) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ICEWS14** | 1.10M | **45.98 ± 0.02** | 36.69 | 51.05 | 63.42 | 44.88 ± 0.01 | 38.10 | 0.94–1.05 GB |
| **ICEWS18** | 1.11M | **34.59 ± 0.10** | 25.14 | 39.11 | 52.97 | 32.71 ± 0.09 | 27.68 | 3.39–3.70 GB |
| **GDELT** | 1.10M | **25.87 ± 0.06** | 17.37 | 28.64 | 42.48 | 25.04 ± 0.05 | 19.97 | 2.35–3.36 GB |
| **YAGO** | 1.02M | **91.42 ± 0.04** | 90.14 | 92.47 | 92.91 | 65.50 ± 0.02 | 81.19 | 1.91–2.00 GB |
| **WIKI** | 1.02M | **80.55 ± 0.17** | 77.53 | 83.10 | 84.20 | 53.88 ± 0.09 | 60.37 | 2.15–2.30 GB |

---

## Project Structure

```text
CRME/
├── LICENSE                                  # MIT License
├── train.py                                 # CRME training & evaluation CLI (atomic resume, deterministic mode)
├── data_manifest.json                       # SHA-256 dataset integrity manifest for all 5 TKG benchmarks
├── requirements.txt                         # Core PyTorch + NumPy dependencies
├── requirements-plot.txt                    # Matplotlib plotting dependencies
├── crme/
│   ├── __init__.py
│   ├── causal_memory.py                     # Strictly causal (t' < t_q) multi-scale memory & CAUSALv1 cache
│   ├── dataset.py                           # Leak-free Controlled Random Walk (R1–R10), GPU CSR & v3 cache
│   ├── evaluate.py                          # Raw & Time-Aware Filtered ranking (average tie policy, NaN guard)
│   └── model.py                             # CRME architecture (Stage-1 Counterfactual + Stage-2 Reliability Fusion)
├── scripts/
│   ├── check_cloud_readiness.py             # Dataset SHA-256 & CUDA preflight verification
│   ├── run_fixed_crme_suite.py              # Full 5-benchmark blank-workspace reproduction runner
│   ├── run_entity_suite.py                  # Leak-free v2 5-benchmark CRME-Entity suite (VersionedAllEntityProfileEncoder)
│   ├── run_entity_probe.py                  # Fast single-dataset leak-free CRME-Entity probe
│   ├── run_fewshot_relations.py             # Few-Shot Relations benchmark (HEDRA Appendix C.5 protocol)
│   ├── run_loss_cand_ablation.py            # Loss (Softmax vs. BCE) x Candidate Space (2R vs. R) control
│   ├── analyze_crme.py                      # Read-only checkpoint diagnostics (Single-Step & Frozen Multi-Step)
│   ├── plot_hedra_comparison_figures.py     # Generates Efficiency Pareto (fig6) & Loss/Few-Shot (fig7)
│   ├── plot_entity_figure.py                # Generates 3-panel CRME-Entity figure (fig8)
│   ├── plot_paradigm_and_sensitivity.py     # Generates TEVA paradigm diagram & clean sensitivity curves (fig5)
│   ├── run_heuristic_baselines.py           # Strictly causal heuristic baselines
│   ├── run_neural_baselines.py              # Same-corpus ConvTransE & RE-GCN baselines
│   └── test_crme.py                         # 23 unit & regression tests (causality, resume, tie-policy, invariants)
├── results/
│   ├── baselines/                           # Heuristic & neural baseline JSONs
│   └── crme_v3/                             # Complete RTX 4090 JSONs, figures, & EXPERIMENT_SUMMARY.md
├── AUDIT_REPORT_CODEX.md                    # Pre-cloud engineering & reproducibility audit report
└── ADVISOR_AUDIT_VERIFICATION_GPT.md        # 3-round adversarial scientific integrity & leakage sign-off
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt -r requirements-plot.txt

# 2. Run all unit, causality, and anti-leakage regression tests (zero dataset downloads required)
PYTHONPATH=. python scripts/test_crme.py
PYTHONPATH=. python scripts/run_entity_suite.py --self_test
PYTHONPATH=. python scripts/run_entity_probe.py --self_test

# 3. Verify dataset integrity (after placing ICEWS14, ICEWS18, GDELT_REGCN, YAGO, WIKI under data/)
python scripts/check_cloud_readiness.py --cuda_smoke --strict

# 4. Train & evaluate CRME on ICEWS14 (Relation Prediction)
python train.py --dataset ICEWS14 --model crme --crme_version v3 --seed 42 --eval_filtered --deterministic

# 5. Run the full 5-benchmark Relation Prediction suite
python scripts/run_fixed_crme_suite.py --skip_existing

# 6. Run the leak-free 5-benchmark CRME-Entity Prediction suite
python scripts/run_entity_suite.py --datasets ICEWS14,YAGO,WIKI,ICEWS18,GDELT --seeds 42,43,44 --skip_existing
```

## Scientific Integrity & Audit Trail

- Full codebase engineering audit & cloud readiness verification: [AUDIT_REPORT_CODEX.md](AUDIT_REPORT_CODEX.md)
- 3-round independent adversarial data-leakage & numerical sign-off (Codex `gpt-6.3-astra`): [ADVISOR_AUDIT_VERIFICATION_GPT.md](ADVISOR_AUDIT_VERIFICATION_GPT.md) — **Relation Prediction: GREEN**, **Entity Prediction v2: GREEN** (`0.0` bitwise real-data target-perturbation invariance on ICEWS14, YAGO, and WIKI).

## License

MIT License — see [LICENSE](LICENSE).
