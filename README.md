# CRME: Confidence-Aware Multi-Scale Causal Relational Multi-Path Enhancement for TKGs

PyTorch implementation of **CRME** (*Confidence-Aware Multi-Scale Causal Relational Multi-Path Enhancement*) for extrapolative relation reasoning on Temporal Knowledge Graphs (TKGs).

CRME is **100% strictly causal** ($t' < t_q$ only — never reading same-timestamp $t' = t_q$, future $t' > t_q$, or evaluation labels) and uses **zero entity-ID embedding tables** (all representations are computed deterministically from historical relation patterns and temporal intervals, generalizing directly to entities never seen during training).

## Architecture Overview

1. **Leak-Free Short-Range Path Extraction & Quality Control (`crme/dataset.py`)**:
   - Multiprocess Controlled Random Walk over strict historical window $[t_q - L, t_q - 1]$ with rules R1–R10 (no inverse backtracking or node ping-pong, unified augmented opposite-direction negative filtering, water-filling per-relation budget cap, deduplicated training weak trajectories, deterministic `blake2b` evaluation seeding invariant to query order/label permutation, and source-level `test`-split exclusion for frozen multi-step forecasting).
   - SHA-256 content-fingerprinted atomic `.npz` caching (`v3`) with strict payload/dtype/range/mask integrity validation.
2. **Strictly Causal Multi-Scale Historical Memory (`crme/causal_memory.py`)**:
   - Single-pass chronological `READ-BEFORE-WRITE` scan over $t = 0 \dots T-1$ extracting strictly earlier ($t' < t_q$) multi-scale pairwise history and entity role profiles with independent SHA-256 `CAUSALv1` atomic caches, strict CSR monotonicity/bounds validation, source-level `exclude_test_history` support for frozen multi-step forecasting, optional horizon-adaptive decay (`--adaptive_gammas`), and optional 2-hop common-neighbor causal bridges (`--use_bridge`).
3. **Multi-Source Neural Architecture (`crme/model.py`)**:
   - **Short-Range Confidence-Weighted H-T Paths (`HTPathEncoder` + `ContextConfidenceHead`)**: Causal dilated TCN + masked intra-path self-attention + context/structure-aware prior-guided unconstrained logit Stage-1 Softmax with counterfactual marginal confidence supervision ($\mathcal{L}_{\text{conf}}$, gradient-isolated to `conf_head`).
   - **Multi-Scale Pairwise Causal History (`CausalPairHistoryEncoder`)**: Top-$K_p=12$ augmented historical relations per `(e_s, e_o)` across 3 decay scales ($\gamma \in \{0.85, 0.97, 0.995\}$) + recency, combined with an inductive relation-level persistence & reciprocity residual.
   - **Multi-Scale Causal Entity Role Profile (`CausalEntityProfileEncoder`)**: Non-persistent GPU CSR tables ($\gamma \in \{0.95, 0.995\}$, top-$K_e=16$) pooled via `EmbeddingBag` and gated-blended with short-range $L=3$ TCN entity representations.
   - **Head-Tail Role Interaction & Stage-2 Gated Fusion (`MultiSourceConfidenceFusion`)**: Explicit head-tail compatibility $\text{MLP}([\tilde{\mathbf{h}}_h \odot \tilde{\mathbf{h}}_t \,\|\, |\tilde{\mathbf{h}}_h - \tilde{\mathbf{h}}_t|])$, residual LayerNorm refinement, and a 5-way bottleneck gate conditioned on a 14-dim evidence reliability summary over $(\mathbf{h}_{\text{ht}}, \mathbf{h}_{\text{pair}}, \tilde{\mathbf{h}}_h, \tilde{\mathbf{h}}_t, \mathbf{h}_{\text{inter}})$ plus a context-conditioned recurrence gate $\gamma_{\text{rec}}$.

## Project Structure

```text
CRME/
├── LICENSE                           # MIT License
├── train.py                          # Standalone CRME training & evaluation CLI
├── requirements.txt                  # PyTorch, NumPy, Matplotlib
├── crme/
│   ├── __init__.py
│   ├── causal_memory.py              # Strictly causal (t' < t_q) multi-scale memory & CAUSALv1 cache
│   ├── dataset.py                    # Leak-free Controlled Random Walk (R1–R10), GPU CSR & v3 cache
│   ├── evaluate.py                   # Raw & Time-Aware Filtered ranking (average tie policy, NaN guard)
│   └── model.py                      # Pure CRME architecture & submodules
├── scripts/
│   ├── run_crme.py                   # Non-destructive 4-benchmark reproduction runner (writes to runs/repro/)
│   ├── run_heuristic_baselines.py    # Strictly causal non-neural baselines (Global-Freq, Pair-Recency, Pair+Entity-Freq)
│   ├── run_neural_baselines.py       # Same-corpus neural baselines (ConvTransE, RE-GCN)
│   ├── analyze_crme.py               # Strict read-only checkpoint verification (Single-Step & Frozen Multi-Step)
│   ├── generate_figures.py           # Reproduces all 4 publication figures from results/
│   └── test_crme.py                  # Unit & regression test suite (causality, frozen multi-step, integrity)
└── results/
    ├── crme_{icews14,yago,wiki,gdelt}.json
    ├── baselines/                    # Same-corpus heuristic & neural baselines (ConvTransE, RE-GCN) across all 4 datasets
    ├── multiseed/                    # 3-seed runs on all 4 datasets (seeds 43, 44)
    ├── ablations/{icews14,yago}/     # Cross-dataset component, Stage-2 & bridge ablations
    ├── sensitivity/                  # K_p, K_e, decay gamma & adaptive-gamma sensitivity runs
    ├── comprehensive_eval_summary.json
    ├── interpretability_summary.json
    └── figures/                      # Publication figures (fig1–fig4)
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run unit & regression tests (strict causality, source-level frozen history, unseen entities, cache integrity)
PYTHONPATH=. python -B scripts/test_crme.py

# 2. Train & evaluate CRME on ICEWS14 (Single-Step Rolling, Raw + Time-Aware Filtered)
python -B train.py --dataset ICEWS14 --epochs 35 --patience 8 --eval_filtered \
  --save_json runs/icews14/crme_icews14.json --save_ckpt checkpoints/crme_icews14.pt

# 3. Reproduce all 4 benchmarks into runs/repro/ (preserves tracked results/)
python -B scripts/run_crme.py --out_dir runs/repro --ckpt_dir checkpoints/repro

# 4. Strict read-only verification of trained checkpoints (Single-Step Rolling)
PYTHONPATH=. python -B scripts/analyze_crme.py \
  --results_dir results --ckpt_dir checkpoints --data_dir data --cache_dir cache

# 5. Zero-shot Frozen Multi-Step evaluation of single-step checkpoints (train+valid history only)
#    5a. Build frozen caches once (explicit --build_cache):
PYTHONPATH=. python -B scripts/analyze_crme.py --multi_step --build_cache \
  --results_dir results --ckpt_dir checkpoints --data_dir data --cache_dir cache
#    5b. Strict read-only frozen verification (default cache_only=True, asserts summary match):
PYTHONPATH=. python -B scripts/analyze_crme.py --multi_step \
  --results_dir results --ckpt_dir checkpoints --data_dir data --cache_dir cache

# 6. Regenerate all 4 figures directly from tracked results/
python -B scripts/generate_figures.py --results_dir results --out_dir results/figures
```

Place standard TKG datasets (`stat.txt`, `train.txt`, `valid.txt`, `test.txt`) under `data/{ICEWS14,YAGO,WIKI,GDELT_REGCN}/`. Evaluation ranks all $2R$ augmented relations on forward queries (`query_dir=forward`) with deterministic average tie-breaking (`1 + N(score > target) + 0.5*(N(score == target) - 1)`).

## Benchmark Results

![Same-Corpus Single-Step & Frozen Multi-Step Comparison](results/figures/fig1_main_and_multistep.png)

### 1. Single-Step Rolling Extrapolation (`seed=42`, Full Same-Corpus Comparison: Raw & Time-Aware Filtered)

All 7 models below are evaluated on the **exact same datasets, splits, $2R$ candidate space, forward query protocol, and deterministic average tie-breaking**:

| Model | ICEWS14 Raw (Filt) | YAGO Raw (Filt) | WIKI Raw (Filt) | GDELT (REGCN) Raw (Filt) |
|---|---:|---:|---:|---:|
| Global-Freq *(non-neural)* | 0.3153 (0.3193) | 0.4533 (0.4533) | 0.3279 (0.3285) | 0.2256 (0.2305) |
| Pair-Recency *(non-neural, $t'<t_q$)* | 0.4444 (0.4674) | 0.9447 (0.9463) | 0.8885 (0.8930) | 0.2779 (0.2952) |
| Pair+Entity-Freq *(non-neural, $t'<t_q$)* | 0.4821 (0.5040) | 0.9867 (0.9868) | 0.9890 (0.9946) | 0.3085 (0.3214) |
| ConvTransE *(static KGE)* | 0.4922 (0.5077) | 0.9318 (0.9318) | 0.9332 (0.9375) | 0.2841 (0.2913) |
| RE-GCN *(evolutionary TKG, $L=3$)* | 0.4987 (0.5141) | 0.9868 (0.9868) | 0.9831 (0.9879) | 0.2838 (0.2909) |
| RME *(Same-Corpus Clean `v3`, $L=3$)* | 0.4580 (0.4735) | 0.9881 (0.9881) | 0.9879 (0.9935) | 0.2605 (0.2666) |
| **CRME (Ours)** | **0.5487** (**0.5679**) | **0.9984** (**0.9984**) | **0.9905** (**0.9960**) | **0.3644** (**0.3764**) |
| **$\Delta$ vs Best Baseline** | **+0.0500** *(vs RE-GCN)* | **+0.0104** *(vs RME)* | **+0.0015** *(vs Pair+Ent)* | **+0.0559** *(vs Pair+Ent)* |
| **$\Delta$ vs Same-Corpus RME** | **+0.0907 (+19.8%)** | **+0.0104 (+1.05%)** | **+0.0025 (+0.26%)** | **+0.1039 (+39.9%)** |

#### Detailed CRME Raw & Filtered Breakdown (`seed=42`)

| Dataset | Scale (E / R / T) | CRME Raw (MRR / H@1 / H@3 / H@10) | CRME Filtered (MRR / H@1 / H@3 / H@10) | RME (CIKM '25 Paper Ref.*) |
|---|---|---|---:|---:|
| **ICEWS14** | 7,128 / 230 / 365 | **0.5487** / **0.4014** / **0.6333** / **0.8455** | **0.5679** / **0.4272** / **0.6482** / **0.8502** | 0.431 |
| **YAGO** | 10,623 / 10 / 189 | **0.9984** / **0.9973** / **0.9996** / **1.0000** | **0.9984** / **0.9973** / **0.9996** / **1.0000** | 0.952 |
| **WIKI** | 12,554 / 24 / 232 | **0.9905** / **0.9832** / **0.9969** / **0.9994** | **0.9960** / **0.9940** / **0.9971** / **0.9994** | 0.983 |
| **GDELT** *(REGCN)* | 7,691 / 240 / 2,751 | **0.3644** / **0.2228** / **0.4047** / **0.6874** | **0.3764** / **0.2380** / **0.4150** / **0.6936** | 0.223* |

> **\*Corpus Note**: All reported $\Delta$ gains compare CRME against strictly matched **Same-Corpus Baselines** under identical splits and protocols. The rightmost column lists the CIKM '25 paper's Table 2–3 RME Raw MRR strictly as a historical reference: ICEWS14, YAGO, and WIKI match CIKM '25 Table 1 identically, whereas CIKM '25 Table 1 lists a 500E/20R GDELT subset while our benchmark evaluates the standard RE-GCN 7,691E/240R `GDELT_REGCN` corpus; no cross-corpus delta is computed against `0.223`.

### 2. Three-Seed Robustness Across All 4 Datasets (Seeds 42, 43, 44; Population Std `ddof=0`)

| Dataset | Val MRR (Mean $\pm$ Std) | Test Raw MRR (Mean $\pm$ Std) | Test H@1 | Test H@3 | Test H@10 |
|---|---:|---:|---:|---:|---:|
| **ICEWS14** | 0.5547 $\pm$ 0.0009 | **0.5501 $\pm$ 0.0011** | 0.4029 | 0.6332 | 0.8457 |
| **YAGO** | 0.9986 $\pm$ 0.0000 | **0.9985 $\pm$ 0.0000** | 0.9974 | 0.9996 | 1.0000 |
| **WIKI** | 0.9873 $\pm$ 0.0000 | **0.9903 $\pm$ 0.0001** | 0.9830 | 0.9969 | 0.9994 |
| **GDELT** | 0.3698 $\pm$ 0.0002 | **0.3649 $\pm$ 0.0003** | 0.2233 | 0.4055 | 0.6874 |

### 3. Zero-Shot Frozen Multi-Step Forecasting (`train + valid` History Only, Zero Test Feedback)

Single-step trained checkpoints evaluated directly on frozen historical graphs constructed strictly from `train + valid` (`exclude_test_history=True`, $t \le \max(t_{\text{valid}})$):

| Dataset | Horizon | Pair+Ent-Freq | ConvTransE | RE-GCN | RME | **CRME Raw** | **CRME Filtered** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ICEWS14** | 31 steps ($t$: 334–364) | 0.4385 | 0.4922 | 0.3323 | 0.3265 | **0.5147** | **0.5301** |
| **YAGO** | 6 steps ($t$: 183–188) | 0.9729 | 0.9318 | 0.7130 | 0.7289 | **0.9958** | **0.9958** |
| **WIKI** | 10 steps ($t$: 222–231) | **0.9750** | 0.9332 | 0.5839 | 0.5114 | 0.9694 | **0.9745** |
| **GDELT** | 348 steps ($t$: 2403–2750) | 0.2696 | 0.2841 | 0.2253 | 0.2218 | **0.2962** | **0.3044** |

### 4. Inductive Generalization on Train-Unseen Entity Queries (Zero Entity ID Table)

![Train-Unseen Generalization & ICEWS14 Evidence Breakdown](results/figures/fig2_inductive_and_regimes.png)

*Operational definition*: `Unseen-Any` / `Unseen-Both` denote test queries where at least one / both endpoint entity IDs never appear in the `train` split. Under **Single-Step Rolling**, such entities can accumulate causal history from `valid` or earlier `test` snapshots; under **Frozen Multi-Step**, no `test` snapshots are ever ingested (only `valid` history if present, or zero-history fallback).

| Dataset | Unseen-Any ($n$, %) | ConvTransE | RE-GCN | RME | **CRME (Single-Step)** | Frozen CRME |
|---|---:|---:|---:|---:|---:|---:|
| **ICEWS14** | 416 (5.64%) | 0.4041 | 0.4161 | 0.4463 | **0.4810** | 0.4366 |
| **YAGO** | 1,609 (8.03%) | 0.5881 | 0.9089 | 0.9110 | **0.9811** | 0.9480 |
| **WIKI** | 27,079 (42.91%) | 0.8569 | 0.9698 | 0.9815 | **0.9858** | 0.9385 |
| **GDELT** | 763 (0.25%) | 0.2479 | 0.2628 | 0.2520 | **0.3844** | 0.2890 |

> On `Unseen-Both` (both head & tail absent from `train`), CRME vs RME achieves: ICEWS14 ($n=26$) `0.6368` vs `0.6257`; YAGO ($n=366$) **`0.9515`** vs `0.7648` (**+0.1867**); WIKI ($n=6,974$) **`0.9691`** vs `0.9634`; GDELT ($n=1$, omitted from Fig. 2a) rank `44` (`0.0227`) vs rank `59` (`0.0169`).

### 5. Complete Component, Stage-2 Fusion & Bridge Ablations + Sensitivity

![Complete Ablations & Sensitivity](results/figures/fig3_ablations_and_sensitivity.png)

![Stage-2 Sigmoid Gate Activations](results/figures/fig4_gate_arbitration.png)

| Variant (`seed=42`, Raw Setting) | ICEWS14 Val MRR | ICEWS14 Test MRR ($\Delta$) | YAGO Test MRR ($\Delta$) |
|---|---:|---:|---:|
| **CRME (Full, `conf_gate`)** | **0.5547** | **0.5487** (—) | **0.9984** (—) |
| Stage-2 Plain Gate (`--stage2_fusion plain_gate`) | 0.5545 | 0.5495 (+0.0008) | — |
| Stage-2 Static Concat (`--stage2_fusion concat`) | 0.5538 | 0.5489 (+0.0001) | — |
| Optional + 2-Hop Causal Bridge (`--use_bridge --max_bridges 8`) | 0.5529 | 0.5478 (-0.0010) | — |
| w/o Stage-1 Path Confidence (`--no_ht_conf`) | 0.5538 | 0.5464 (-0.0023) | 0.9984 (-0.00001) |
| w/o Head-Tail Role Interaction (`--no_inter`) | 0.5512 | 0.5454 (-0.0033) | 0.9985 (+0.0001) |
| Stage-2 Mean Fusion (`--stage2_fusion mean`, fixes $\gamma_{\text{rec}}=1$) | 0.5490 | 0.5409 (-0.0078) | 0.9986 (+0.0001) |
| w/o Persistence & Reciprocity Residual (`--no_recur`) | 0.5423 | 0.5379 (-0.0108) | 0.9986 (+0.0001) |
| w/o Pairwise Causal History (`--no_pair`) | 0.5359 | 0.5268 (-0.0219) | 0.9986 (+0.0001) |
| w/o Multi-Scale Entity Profile (`--no_ent_long`) | 0.5289 | 0.5220 (-0.0267) | **0.9892 (-0.0092)** |

> **Honest Mechanism Summary**: The largest gains stem from **multi-scale strictly causal long-range evidence** (entity role profile `-0.0267` on ICEWS14 / `-0.0092` on YAGO, pairwise causal history `-0.0219`, persistence/reciprocity `-0.0108`) combined with **learned multi-source fusion & recurrence gating** (`conf_gate`/`plain_gate`/`concat` vs un-gated `mean` `-0.0078`). On ICEWS14, Stage-1 path confidence contributes `+0.0023` Test MRR (`+0.0009` Val), while adding the 14-dim reliability vector to Stage-2 improves Val MRR slightly (`0.5545 -> 0.5547`) with single-seed Test variance (`0.5495 -> 0.5487`). The optional 2-hop bridge lowers ICEWS14 Val MRR (`0.5529`) and is disabled by default. Sensitivity on ICEWS14 confirms stability across $K_p \in \{4, \mathbf{12}, 24\}$ (`0.5438 / 0.5487 / 0.5467`), $K_e \in \{8, \mathbf{16}, 32\}$ (`0.5491 / 0.5487 / 0.5480`), and $\gamma \in \{\text{fast}, \mathbf{\text{default}}, \text{slow}, \text{adaptive}\}$ (`0.5446 / 0.5487 / 0.5480 / 0.5464`).

### 6. Model Complexity & Efficiency (RTX 4060 Ti, PyTorch CUDA)

| Dataset | CRME Params | Train Time (`timing.train_sec`) | Full-Test Eval Time* | Peak GPU Memory* |
|---|---:|---:|---:|---:|
| **ICEWS14** (7,371 test) | 3,817,481 (3.82M) | 50.8 s | 0.12 s | 1,250 MiB (1.22 GiB) |
| **YAGO** (20,026 test) | 3,588,681 (3.59M) | 64.9 s | 0.28 s | 2,256 MiB (2.20 GiB) |
| **WIKI** (63,110 test) | 3,603,241 (3.60M) | 139.0 s | 0.68 s | 2,084 MiB (2.04 GiB) |
| **GDELT** (305,241 test) | 3,827,881 (3.83M) | 614.8 s | 3.64 s | 4,016 MiB (3.92 GiB) |

> *Measured with CUDA synchronization over full-test inference batches (`batch_size=10,000`, including batch tensor transfer and Raw+Filtered rank computation); peak memory is `torch.cuda.max_memory_allocated() / 1024^2` (MiB). Training times match `results/crme_*.json` (`timing.train_sec`).
