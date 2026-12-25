"""Generate publication-grade 3-panel Entity Prediction figure (fig8_entity_prediction_unified.{png,pdf,svg}).

Panels:
  (a) Full 5-Benchmark Entity Prediction vs. 2021-2026 SOTA (Time-aware Filtered MRR %):
      RE-GCN, TiRGN, LogCL / TiPNN, MS3M, QTI-MoE (EMNLP '26) vs. Pure-Inductive CRME-Entity (3-seed, Zero EntID)
  (b) ICEWS14 Entity Prediction Component Ablations & Inductive vs. Hybrid Comparison
  (c) Strictly Causal Coverage (exact(s,r) vs. any_pair(s,*,o) vs. union) & Frozen Multi-Step Generalization
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.65,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_fig8(summary: dict, out_dir: Path):
    bm = summary["benchmarks"]
    abl = summary["icews14_ablations"]
    ds_order = ["ICEWS14", "ICEWS18", "GDELT", "WIKI", "YAGO"]

    fig = plt.figure(figsize=(18.4, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.48, 1.05, 1.05], wspace=0.44)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]

    # ==================== Panel (a): 5-Benchmark Entity Prediction vs SOTA ====================
    ax = axes[0]
    x = np.arange(len(ds_order))
    w = 0.17

    regcn = [42.00, 32.62, 19.69, 78.53, 82.30]
    tirgn = [44.04, 33.66, 21.67, 81.65, 87.95]
    # Strongest verified primary-paper SOTA per benchmark (Time-aware Filtered MRR %):
    # ICEWS14: QTI-MoE (EMNLP '26) 51.53; ICEWS18: QTI-MoE 38.45; GDELT: QTI-MoE 27.53 (2,975 snaps; MS3M 24.33);
    # WIKI: MS3M 84.25; YAGO: TiPNN (AIJ '24) 92.06
    best_prior = [51.53, 38.45, 27.53, 84.25, 92.06]
    prior_tag = ["QTI-MoE", "QTI-MoE", "QTI-MoE*", "MS3M", "TiPNN"]

    crme_ss = [bm[d]["inductive_3seed"]["filtered"]["mrr"]["mean"] * 100.0 for d in ds_order]
    crme_sd = [bm[d]["inductive_3seed"]["filtered"]["mrr"]["std"] * 100.0 for d in ds_order]
    crme_ms = [bm[d]["seed42_frozen_multistep"]["filtered"]["mrr"] * 100.0 for d in ds_order]

    ax.bar(x - 1.5 * w, regcn, w, color="#CBD5E1", edgecolor="white", label="RE-GCN (SIGIR '21)")
    ax.bar(x - 0.5 * w, tirgn, w, color="#94A3B8", edgecolor="white", label="TiRGN (IJCAI '22)")
    ax.bar(x + 0.5 * w, best_prior, w, color="#1D4ED8", edgecolor="white", label="Strongest Prior SOTA (2024–26)")
    ax.bar(x + 1.5 * w, crme_ss, w, yerr=crme_sd, capsize=2.5, color="#DC2626", edgecolor="white",
           label="CRME-Entity (Pure Inductive, 3-seed)")
    ax.scatter(x + 1.5 * w, crme_ms, marker="D", s=26, color="#FDE047", edgecolors="#7F1D1D", lw=0.9, zorder=6,
               label="CRME-Entity Frozen Multi-Step")

    for i, d in enumerate(ds_order):
        ax.text(x[i] + 0.5 * w - 0.09, best_prior[i] + 1.4, f"{best_prior[i]:.1f}", ha="center", va="bottom",
                fontsize=6.5, color="#1E3A8A")
        ax.text(x[i] + 1.5 * w + 0.11, crme_ss[i] + crme_sd[i] + 1.4, f"{crme_ss[i]:.1f}", ha="center", va="bottom",
                fontsize=7.1, fontweight="bold", color="#991B1B")
        delta = crme_ss[i] - best_prior[i]
        badge_col = "#047857" if delta >= 0 else "#B45309"
        badge_fc = "#ECFDF5" if delta >= 0 else "#FFFBEB"
        badge_ec = "#6EE7B7" if delta >= 0 else "#FCD34D"
        ax.text(x[i] + 1.15 * w, max(crme_ss[i], best_prior[i]) + 7.6, f"{delta:+.1f}",
                ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=badge_col,
                bbox=dict(boxstyle="round,pad=0.14", fc=badge_fc, ec=badge_ec, lw=0.6))

    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n(vs {prior_tag[i]})" for i, d in enumerate(ds_order)], fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Time-Aware Filtered MRR (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_title("(a) 5-Benchmark Entity Prediction vs. Latest SOTA", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ==================== Panel (b): ICEWS14 Entity Ablations ====================
    ax = axes[1]
    full_v = abl["full_inductive"]["test"]["filtered"]["mrr"] * 100.0
    rows = [
        ("Full (Zero EntID)", full_v, "#DC2626"),
        ("Hybrid (+EntID)", abl["hybrid_ent_emb"]["test"]["filtered"]["mrr"] * 100.0, "#7C3AED"),
        ("w/o 2-Hop Bridge", abl["no_2hop"]["test"]["filtered"]["mrr"] * 100.0, "#64748B"),
        ("w/o Long Role", abl["no_ent_long"]["test"]["filtered"]["mrr"] * 100.0, "#1D4ED8"),
        ("w/o Stage-2 Router", abl["plain_sum"]["test"]["filtered"]["mrr"] * 100.0, "#F59E0B"),
        ("w/o Persistence", abl["no_recur"]["test"]["filtered"]["mrr"] * 100.0, "#2563EB"),
        ("w/o Cross-Rel Pair", abl["no_pair_ctx"]["test"]["filtered"]["mrr"] * 100.0, "#0284C7"),
    ]
    rows.sort(key=lambda r: r[1])
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], height=0.62, color=[r[2] for r in rows], edgecolor="white")
    ax.axvline(full_v, color="#DC2626", ls="--", lw=1.1, alpha=0.8)
    lo_x = max(35.0, min(r[1] for r in rows) - 3.5)
    hi_x = full_v + 7.2
    for i, (lbl, val, _) in enumerate(rows):
        is_full = lbl.startswith("Full")
        txt = f"{val:.2f}%" if is_full else f"{val:.2f}% ({val - full_v:+.2f})"
        ax.text(val + 0.35, i, txt, va="center", ha="left", fontsize=7.6,
                fontweight="bold" if is_full else "normal", color="#0F172A")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.2, fontweight="bold")
    ax.set_xlim(lo_x, hi_x)
    ax.set_xlabel("ICEWS14 Filtered MRR (%, seed=42)", fontsize=9.2, fontweight="bold")
    ax.set_title("(b) Component Ablations & Zero-ID Proof", fontsize=10.3, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ==================== Panel (c): Strictly Causal Coverage Expansion ====================
    ax = axes[2]
    xc = np.arange(len(ds_order))
    wc = 0.26
    cov_sr = [bm[d]["seed42_single_step"]["test"]["causal_coverage"]["exact_sr"] * 100.0 for d in ds_order]
    cov_any = [bm[d]["seed42_single_step"]["test"]["causal_coverage"]["any_pair"] * 100.0 for d in ds_order]
    cov_uni = [bm[d]["seed42_single_step"]["test"]["causal_coverage"]["union_cand"] * 100.0 for d in ds_order]

    ax.bar(xc - wc, cov_sr, wc, color="#94A3B8", edgecolor="white", label="Exact (s,r) Copy Only")
    ax.bar(xc, cov_any, wc, color="#2563EB", edgecolor="white", label="All-Rel Pair (s,*,o)")
    ax.bar(xc + wc, cov_uni, wc, color="#DC2626", edgecolor="white", label="Pair + 2-Hop Union")
    for i in range(len(ds_order)):
        gain = cov_uni[i] - cov_sr[i]
        ax.text(xc[i] + wc, cov_uni[i] + 1.5, f"{cov_uni[i]:.0f}%", ha="center", va="bottom",
                fontsize=7.1, fontweight="bold", color="#991B1B")
        ax.text(xc[i], max(cov_uni[i], cov_any[i]) + 7.5, f"+{gain:.0f}%", ha="center", va="bottom",
                fontsize=6.8, fontweight="bold", color="#047857",
                bbox=dict(boxstyle="round,pad=0.12", fc="#ECFDF5", ec="#6EE7B7", lw=0.6))

    ax.set_xticks(xc)
    ax.set_xticklabels(ds_order, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Strict Causal Test Recall (%)", fontsize=9.2, fontweight="bold")
    ax.set_title("(c) Strict Causal Coverage Expansion", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("CRME-Entity (Leak-Free Purely Inductive, Zero Entity IDs): 5-Benchmark Results, Ablations & Coverage",
                 fontsize=12.0, fontweight="bold", y=1.01, color="#0F172A")

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"fig8_entity_prediction_unified.{ext}", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved {out_dir / 'fig8_entity_prediction_unified'}.{{png,pdf,svg}}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default=str(REPO_ROOT / "results/crme_v3/extended/entity_suite/entity_suite_summary.json"))
    p.add_argument("--output_dir", default=str(REPO_ROOT / "results/crme_v3/figures"))
    args = p.parse_args()
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    build_fig8(summary, Path(args.output_dir))


if __name__ == "__main__":
    main()
