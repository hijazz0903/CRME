"""Generate publication-grade vector comparison figures (PDF, SVG, 300-DPI PNG) vs. HEDRA (ICLR 2026).

Outputs in results/crme_v3/figures/:
  1. fig6_latency_mrr_pareto.{pdf,png,svg}
     4-panel efficiency & Pareto frontier figure directly extending HEDRA Fig. 4 & Tables 8-9:
       (a) ICEWS14 Training Latency vs. MRR Pareto Frontier (Log-X, showing both train-only & full E2E w/ extract)
       (b) ICEWS14 Inference Latency vs. MRR Pareto Frontier (HEDRA Table 8 vs. RME & CRME)
       (c) GDELT Large-Scale Training Latency vs. MRR (1.73M events, 3.97 h vs. 12.7 min E2E)
       (d) Inductive Parameter & Peak VRAM Footprint across ICEWS14 (7.1K E), GDELT (7.7K E), ICEWS18 (23.0K E)

  2. fig7_five_benchmark_and_diagnostic.{pdf,png,svg}
     3-panel full scientific comparison figure:
       (a) Full 5-Benchmark SOTA Comparison (ICEWS14, ICEWS18, GDELT, YAGO, WIKI) — Raw MRR + Filtered markers
       (b) Controlled Loss (Softmax vs. HEDRA Eq. 16 BCE) x Candidate-Space (2R vs. R) Diagnostic on ICEWS14 & ICEWS18
       (c) Few-Shot Relations Benchmark (HEDRA Appendix C.5 / Table 11, 3-seed mean +/- std) on ICEWS14 & ICEWS18
"""
import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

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
OUT_DIR = REPO_ROOT / "results" / "crme_v3" / "figures"
os.makedirs(OUT_DIR, exist_ok=True)


def save_multi(fig, stem):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved {os.path.join(OUT_DIR, stem)}.{{png,pdf,svg}}", flush=True)


def load_all_metrics():
    comp = json.load(open("results/crme_v3/extended/comprehensive_eval_summary.json"))
    ice18_comp = json.load(open("results/crme_v3/extended/icews18_comprehensive_eval.json"))
    loss_abl = json.load(open("results/crme_v3/extended/loss_cand_ablation/loss_cand_ablation_summary.json"))

    # Load 3-seed means for all 5 datasets
    def three_seed_raw(ds_key):
        if ds_key == "ICEWS18":
            return {
                "mrr": ice18_comp["crme_3seed"]["mrr"]["mean"] * 100,
                "mrr_std": ice18_comp["crme_3seed"]["mrr"]["std"] * 100,
                "flt_mrr": ice18_comp["crme_3seed"]["filtered_mrr"]["mean"] * 100,
            }
        j42 = json.load(open(f"results/crme_v3/crme_v3_{ds_key.lower()}.json"))["test"]
        j43 = json.load(open(f"results/crme_v3/multiseed/{ds_key.lower()}_crme_v3_s43.json"))["test"]
        j44 = json.load(open(f"results/crme_v3/multiseed/{ds_key.lower()}_crme_v3_s44.json"))["test"]
        vals = [j42["mrr"] * 100, j43["mrr"] * 100, j44["mrr"] * 100]
        flt = comp["single_step"][ds_key]["crme"]["filtered"]["mrr"] * 100
        return {"mrr": float(np.mean(vals)), "mrr_std": float(np.std(vals)), "flt_mrr": flt}

    crme_5 = {ds: three_seed_raw(ds) for ds in ("ICEWS14", "ICEWS18", "GDELT", "YAGO", "WIKI")}

    # Causal cache extract times (prefer fresh measured values from comprehensive_eval_summary)
    fallback_cext = {"ICEWS14": 2.98, "ICEWS18": 14.36, "GDELT": 109.44, "YAGO": 4.75, "WIKI": 13.76}
    causal_extract = {}
    for ds in ("ICEWS14", "ICEWS18", "GDELT", "YAGO", "WIKI"):
        eff_ds = comp["single_step"].get(ds, {}).get("crme", {}).get("efficiency", {})
        val = float(eff_ds.get("causal_extract_sec", 0.0) or 0.0)
        causal_extract[ds] = val if val > 0 else fallback_cext[ds]

    # Detect GPU label dynamically from fresh ICEWS14 result JSON env metadata
    gpu_label = "RTX 4060 Ti"
    gpu_short = "4060 Ti"
    try:
        j14_full = json.load(open("results/crme_v3/crme_v3_icews14.json"))
        gname = str(j14_full.get("env", {}).get("gpu_name", "") or "")
        if gname:
            gpu_label = gname.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip()
            gpu_short = gpu_label.replace("RTX ", "").strip()
    except Exception:
        pass

    # Baselines (1-task Softmax)
    regcn_14 = json.load(open("results/baselines/regcn_icews14.json"))
    regcn_18 = json.load(open("results/baselines/regcn_icews18.json"))
    regcn_gd = json.load(open("results/baselines/regcn_gdelt.json"))
    regcn_ya = json.load(open("results/baselines/regcn_yago.json"))
    regcn_wi = json.load(open("results/baselines/regcn_wiki.json"))
    conv_14 = json.load(open("results/baselines/convtranse_icews14.json"))
    conv_18 = json.load(open("results/baselines/convtranse_icews18.json"))

    fewshot_path = "results/crme_v3/extended/fewshot/fewshot_summary.json"
    fewshot = json.load(open(fewshot_path)) if os.path.exists(fewshot_path) else None

    return {
        "comp": comp,
        "ice18_comp": ice18_comp,
        "loss_abl": loss_abl,
        "crme_5": crme_5,
        "causal_extract": causal_extract,
        "regcn": {"ICEWS14": regcn_14, "ICEWS18": regcn_18, "GDELT": regcn_gd, "YAGO": regcn_ya, "WIKI": regcn_wi},
        "conv": {"ICEWS14": conv_14, "ICEWS18": conv_18},
        "fewshot": fewshot,
        "gpu_label": gpu_label,
        "gpu_short": gpu_short,
    }


def build_fig6_pareto(data):
    comp = data["comp"]
    ice18 = data["ice18_comp"]
    crme_5 = data["crme_5"]
    loss_abl = data["loss_abl"]
    cext = data["causal_extract"]
    gpu_label = data.get("gpu_label", "RTX 4060 Ti")
    gpu_short = data.get("gpu_short", "4060 Ti")

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))
    fig.subplots_adjust(wspace=0.24, hspace=0.33)

    # Colors
    C_HEDRA_GRP = "#475569"   # slate for DHyper/DECRL
    C_HEDRA = "#1D4ED8"       # royal blue for HEDRA (ICLR '26)
    C_RME = "#0EA5E9"         # sky blue for RME (CIKM '25)
    C_REGCN = "#7C3AED"       # violet for 1-task RE-GCN
    C_BCE = "#D97706"         # amber for CRME (BCE+R)
    C_CRME = "#DC2626"        # crimson for CRME (Ours)

    # ==================== Panel (a): ICEWS14 Training Latency vs MRR ====================
    ax = axes[0, 0]
    ax.set_xscale("log")
    ylo_a, yhi_a = 38.2, 60.6

    ax.axvspan(8, 1226.63, ymin=(47.86 - ylo_a) / (yhi_a - ylo_a), ymax=1.0,
               color="#ECFDF5", alpha=0.85, zorder=0)
    ax.axhline(47.86, color=C_HEDRA, ls=":", lw=1.0, alpha=0.55, zorder=1)
    ax.axvline(1226.63, color=C_HEDRA, ls=":", lw=1.0, alpha=0.55, zorder=1)
    ax.text(9.2, 59.8, "Pareto Dominance Region",
            fontsize=7.9, fontweight="bold", color="#047857", va="top", ha="left", zorder=2)

    # Prior Pareto curve (HEDRA Table 8 / Fig. 4, RTX 5090)
    px = [636.85, 907.47, 1226.63]
    py = [41.71, 42.90, 47.86]
    ax.plot(px, py, color="#94A3B8", ls="--", lw=1.4, zorder=2)
    ax.scatter(px[:2], py[:2], s=76, color=C_HEDRA_GRP, edgecolors="white", lw=1.1, zorder=4)
    ax.scatter([px[2]], [py[2]], s=115, color=C_HEDRA, marker="o", edgecolors="white", lw=1.2, zorder=5)

    ax.annotate("DHyper\n(637s, 41.7%)", (636.85, 41.71), xytext=(-26, -6), textcoords="offset points",
                fontsize=7.8, color="#334155", ha="right", va="center")
    ax.annotate("DECRL\n(907s, 42.9%)", (907.47, 42.90), xytext=(10, -16), textcoords="offset points",
                fontsize=7.8, color="#334155", ha="left", va="top")
    ax.annotate("HEDRA (ICLR '26)\n1,227s | 47.86%\n(20.7M, RTX 5090)", (1226.63, 47.86),
                xytext=(-14, -4), textcoords="offset points", fontsize=7.8, fontweight="bold",
                color="#1E3A8A", ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.8), zorder=5)

    # Same-corpus RTX 4060 Ti methods
    rme14_eff = comp["single_step"]["ICEWS14"]["rme"]["efficiency"]
    crme14_eff = comp["single_step"]["ICEWS14"]["crme"]["efficiency"]
    rme14_e2e = rme14_eff["train_sec"] + rme14_eff["extract_sec"]
    crme14_train = crme14_eff["train_sec"]
    crme14_e2e = crme14_eff["train_sec"] + crme14_eff["extract_sec"] + cext["ICEWS14"] + 0.15
    crme14_mrr = crme_5["ICEWS14"]["mrr"]
    crme14_p = crme14_eff["n_params"] / 1e6

    regcn14_t = data["regcn"]["ICEWS14"]["train_sec"]
    regcn14_mrr = data["regcn"]["ICEWS14"]["single_step"]["raw"]["mrr"] * 100

    bce14_t = loss_abl["part_b_crme_retrain"]["ICEWS14_bce_R"]["train_sec"] + crme14_eff["extract_sec"] + cext["ICEWS14"]
    bce14_mrr = loss_abl["part_b_crme_retrain"]["ICEWS14_bce_R"]["raw"]["mrr"] * 100

    rme14_mrr = comp["single_step"]["ICEWS14"]["rme"]["raw"]["mrr"] * 100
    ax.scatter([rme14_e2e], [rme14_mrr], s=80, marker="s", color=C_RME, edgecolors="white", lw=1.0, zorder=5)
    ax.annotate(f"RME (E2E)\n{rme14_e2e:.1f}s, {rme14_mrr:.1f}%", (rme14_e2e, rme14_mrr), xytext=(8, -6), textcoords="offset points",
                fontsize=7.8, color="#0369A1", ha="left", va="top")

    ax.scatter([regcn14_t], [regcn14_mrr], s=80, marker="D", color=C_REGCN, edgecolors="white", lw=1.0, zorder=5)
    ax.annotate("RE-GCN (1-task)\n35.7s, 49.9%", (regcn14_t, regcn14_mrr), xytext=(8, -2), textcoords="offset points",
                fontsize=7.7, color="#5B21B6", ha="left", va="center")

    ax.scatter([bce14_t], [bce14_mrr], s=88, marker="^", color=C_BCE, edgecolors="white", lw=1.0, zorder=5)
    ax.annotate(f"CRME (BCE+R)\n{bce14_t:.0f}s E2E, {bce14_mrr:.1f}%", (bce14_t, bce14_mrr), xytext=(4, -22), textcoords="offset points",
                fontsize=7.6, color="#B45309", ha="center", va="top")

    # CRME Full: train-only hollow + E2E filled star connected by short bar
    ax.plot([crme14_train, crme14_e2e], [crme14_mrr, crme14_mrr], color=C_CRME, lw=1.6, zorder=4)
    ax.scatter([crme14_train], [crme14_mrr], s=62, marker="o", facecolors="white", edgecolors=C_CRME, lw=1.5, zorder=5)
    ax.scatter([crme14_e2e], [crme14_mrr], s=215, marker="*", color=C_CRME, edgecolors="white", lw=0.9, zorder=6)
    ax.annotate(f"CRME (Ours, {gpu_label})\n{crme14_e2e:.1f}s E2E ({crme14_train:.0f}s train)\n{crme14_mrr:.2f}% MRR | {crme14_p:.2f}M",
                (crme14_e2e, crme14_mrr), xytext=(14, 6), textcoords="offset points",
                fontsize=7.8, fontweight="bold", color="#991B1B", ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.9), zorder=6)

    # Clean upper arc from HEDRA to CRME (passes over open green area, zero box overlap)
    ax.annotate("", xy=(crme14_e2e * 1.15, crme14_mrr + 0.45), xytext=(1226.63, 48.35),
                arrowprops=dict(arrowstyle="-|>", color="#059669", lw=1.6, ls="--", connectionstyle="arc3,rad=0.18"),
                zorder=4)
    d14_mrr = crme14_mrr - 47.86
    sp14 = 1226.63 / crme14_e2e
    ax.text(980, 53.6, f"+{d14_mrr:.2f} MRR\n{sp14:.1f}x faster E2E\n({gpu_short} vs 5090)",
            fontsize=7.8, fontweight="bold", color="#065F46", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.24", fc="#FFFFFF", ec="#6EE7B7", lw=0.85), zorder=5)

    ax.set_xlim(8, 2500)
    ax.set_ylim(ylo_a, yhi_a)
    ax.set_xlabel("Training / End-to-End Latency (seconds, log scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("ICEWS14 Raw MRR (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(a) ICEWS14 Training Latency–MRR Pareto Frontier", fontsize=10.5, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ==================== Panel (b): ICEWS14 Inference Latency vs MRR ====================
    ax = axes[0, 1]
    ax.set_xscale("log")
    ax.axvspan(0.06, 195.15, ymin=(47.86 - ylo_a) / (yhi_a - ylo_a), ymax=1.0,
               color="#ECFDF5", alpha=0.85, zorder=0)
    ax.axhline(47.86, color=C_HEDRA, ls=":", lw=1.0, alpha=0.55, zorder=1)
    ax.axvline(195.15, color=C_HEDRA, ls=":", lw=1.0, alpha=0.55, zorder=1)
    ax.text(0.075, 59.8, "Pareto Dominance Region", fontsize=7.9, fontweight="bold", color="#047857", va="top", ha="left", zorder=2)

    ix = [91.43, 142.82, 195.15]
    iy = [41.71, 42.90, 47.86]
    ax.plot(ix, iy, color="#94A3B8", ls="--", lw=1.4, zorder=2)
    ax.scatter(ix[:2], iy[:2], s=76, color=C_HEDRA_GRP, edgecolors="white", lw=1.1, zorder=4)
    ax.scatter([ix[2]], [iy[2]], s=115, color=C_HEDRA, edgecolors="white", lw=1.2, zorder=5)

    ax.annotate("DHyper\n(91.4s)", (91.43, 41.71), xytext=(-12, -16), textcoords="offset points", fontsize=7.8, color="#334155", ha="right")
    ax.annotate("DECRL\n(142.8s)", (142.82, 42.90), xytext=(8, -16), textcoords="offset points", fontsize=7.8, color="#334155", ha="left")
    ax.annotate("HEDRA (ICLR '26)\n195.2s | 47.86%", (195.15, 47.86), xytext=(-12, 12), textcoords="offset points",
                fontsize=7.9, fontweight="bold", color="#1E3A8A", ha="right",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.8))

    rme14_inf = rme14_eff["infer_sec"]
    crme14_inf = crme14_eff["infer_sec"]
    crme14_cold = crme14_inf + crme14_eff["extract_sec"] + cext["ICEWS14"]

    ax.scatter([rme14_inf], [rme14_mrr], s=80, marker="s", color=C_RME, edgecolors="white", lw=1.0, zorder=5)
    ax.annotate(f"RME\n({rme14_inf:.2f}s model)", (rme14_inf, rme14_mrr), xytext=(8, -8), textcoords="offset points",
                fontsize=7.8, color="#0369A1", ha="left", va="top")

    ax.plot([crme14_inf, crme14_cold], [crme14_mrr, crme14_mrr], color=C_CRME, lw=1.6, ls="-", zorder=4)
    ax.scatter([crme14_inf], [crme14_mrr], s=215, marker="*", color=C_CRME, edgecolors="white", lw=0.9, zorder=6)
    ax.scatter([crme14_cold], [crme14_mrr], s=76, marker="o", facecolors="#FEE2E2", edgecolors=C_CRME, lw=1.4, zorder=5)

    inf_sp = int(195.15 / max(crme14_inf, 1e-4) // 100 * 100)
    cold_sp = 195.15 / max(crme14_cold, 1e-4)
    ax.annotate(f"CRME Model Infer.\n{crme14_inf:.2f}s (>{inf_sp:,}x faster)",
                (crme14_inf, crme14_mrr), xytext=(8, -28), textcoords="offset points",
                fontsize=7.9, fontweight="bold", color="#991B1B", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.9))
    ax.annotate(f"CRME Cold-Start\n(incl. full extract)\n{crme14_cold:.1f}s ({cold_sp:.1f}x faster)",
                (crme14_cold, crme14_mrr), xytext=(0, -38), textcoords="offset points",
                fontsize=7.7, color="#991B1B", ha="center",
                bbox=dict(boxstyle="round,pad=0.20", fc="#FFF7ED", ec="#FDBA74", lw=0.8))

    ax.set_xlim(0.06, 460)
    ax.set_ylim(ylo_a, yhi_a)
    ax.set_xlabel("Test Inference Latency on ICEWS14 (seconds, log scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("ICEWS14 Raw MRR (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(b) ICEWS14 Inference Latency–MRR (HEDRA Table 8)", fontsize=10.5, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ==================== Panel (c): GDELT Large-Scale Latency vs MRR ====================
    ax = axes[1, 0]
    ax.set_xscale("log")
    ylo_c, yhi_c = 19.5, 41.2
    ax.axvspan(100, 14274.41, ymin=(24.64 - ylo_c) / (yhi_c - ylo_c), ymax=1.0,
               color="#ECFDF5", alpha=0.85, zorder=0)
    ax.axhline(24.64, color=C_HEDRA, ls=":", lw=1.0, alpha=0.55, zorder=1)
    ax.axvline(14274.41, color=C_HEDRA, ls=":", lw=1.0, alpha=0.55, zorder=1)
    ax.text(112, 40.3, "Pareto Dominance Region", fontsize=7.9, fontweight="bold", color="#047857", va="top", ha="left", zorder=2)

    gd_rme_eff = comp["single_step"]["GDELT"]["rme"]["efficiency"]
    gd_crme_eff = comp["single_step"]["GDELT"]["crme"]["efficiency"]
    gd_rme_e2e = gd_rme_eff["train_sec"] + gd_rme_eff["extract_sec"]
    gd_crme_train = gd_crme_eff["train_sec"]
    gd_crme_e2e = gd_crme_eff["train_sec"] + gd_crme_eff["extract_sec"] + cext["GDELT"] + 6.15
    gd_crme_mrr = crme_5["GDELT"]["mrr"]
    gd_regcn_t = data["regcn"]["GDELT"]["train_sec"]
    gd_regcn_mrr = data["regcn"]["GDELT"]["single_step"]["raw"]["mrr"] * 100

    # HEDRA GDELT (Table 3 & Table 9) — label neatly placed to LEFT below the arrow path
    ax.scatter([14274.41], [24.64], s=125, color=C_HEDRA, edgecolors="white", lw=1.2, zorder=5)
    ax.annotate("HEDRA (ICLR '26)\n14,274s (3.97 h) | 24.64%\n(22.1M, 9.91 GB, RTX 5090)",
                (14274.41, 24.64), xytext=(-14, -4), textcoords="offset points",
                fontsize=7.8, fontweight="bold", color="#1E3A8A", ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.8), zorder=5)

    ax.text(240, 20.4, "Note on GDELT: DHyper = OOM; RE-NET & DACHA = TLE (>24h/epoch)",
            fontsize=7.5, style="italic", color="#475569", ha="left")

    # RME, RE-GCN, CRME on GDELT
    ax.scatter([gd_rme_e2e], [26.05], s=82, marker="s", color=C_RME, edgecolors="white", lw=1.0, zorder=5)
    ax.annotate(f"RME (E2E)\n{gd_rme_e2e:.0f}s, 26.05%", (gd_rme_e2e, 26.05), xytext=(8, -6),
                textcoords="offset points", fontsize=7.8, color="#0369A1", ha="left", va="top")

    ax.scatter([gd_regcn_t], [gd_regcn_mrr], s=82, marker="D", color=C_REGCN, edgecolors="white", lw=1.0, zorder=5)
    ax.annotate(f"RE-GCN (1-task)\n{gd_regcn_t:.0f}s, {gd_regcn_mrr:.2f}%", (gd_regcn_t, gd_regcn_mrr),
                xytext=(10, 4), textcoords="offset points", fontsize=7.8, color="#5B21B6", ha="left", va="bottom")

    ax.plot([gd_crme_train, gd_crme_e2e], [gd_crme_mrr, gd_crme_mrr], color=C_CRME, lw=1.6, zorder=4)
    ax.scatter([gd_crme_train], [gd_crme_mrr], s=62, marker="o", facecolors="white", edgecolors=C_CRME, lw=1.5, zorder=5)
    ax.scatter([gd_crme_e2e], [gd_crme_mrr], s=215, marker="*", color=C_CRME, edgecolors="white", lw=0.9, zorder=6)
    gd_crme_p = gd_crme_eff["n_params"] / 1e6
    gd_crme_v = gd_crme_eff.get("peak_gpu_mb_train", gd_crme_eff.get("peak_gpu_mb", 0)) / 1024.0
    ax.annotate(f"CRME (Ours, {gpu_label})\n{gd_crme_e2e:.0f}s E2E ({gd_crme_e2e/60:.1f} min) | {gd_crme_mrr:.2f}%\n{gd_crme_p:.2f}M params | {gd_crme_v:.2f} GB VRAM",
                (gd_crme_e2e, gd_crme_mrr), xytext=(14, 0), textcoords="offset points",
                fontsize=7.9, fontweight="bold", color="#991B1B", ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.24", fc="#FEF2F2", ec="#FCA5A5", lw=0.9), zorder=6)

    # Clean arc ABOVE HEDRA box to CRME
    ax.annotate("", xy=(gd_crme_e2e * 1.15, gd_crme_mrr - 1.1), xytext=(14274.41 * 0.96, 25.35),
                arrowprops=dict(arrowstyle="-|>", color="#059669", lw=1.6, ls="--", connectionstyle="arc3,rad=0.22"),
                zorder=4)
    dgd_mrr = gd_crme_mrr - 24.64
    dgd_rel = dgd_mrr / 24.64 * 100.0
    spgd = 14274.41 / gd_crme_e2e
    smgd = 22.10 / gd_crme_p
    ax.text(5800, 31.3, f"+{dgd_mrr:.2f} MRR (+{dgd_rel:.1f}%)\n{spgd:.1f}x faster E2E\n{smgd:.1f}x smaller params",
            fontsize=7.8, fontweight="bold", color="#065F46", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.24", fc="#FFFFFF", ec="#6EE7B7", lw=0.85), zorder=5)

    ax.set_xlim(100, 26000)
    ax.set_ylim(ylo_c, yhi_c)
    ax.set_xlabel("Training / End-to-End Latency on GDELT (seconds, log scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("GDELT Raw MRR (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(c) GDELT Large-Scale Scaling (1.73M Train Events)", fontsize=10.5, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ==================== Panel (d): Parameter & Peak VRAM Scaling ====================
    ax = axes[1, 1]
    ds_labels = ["ICEWS14\n(7.1K Entities)", "GDELT\n(7.7K Entities)", "ICEWS18\n(23.0K Entities)"]
    x = np.arange(len(ds_labels))
    w = 0.25

    hedra_params = [20.70, 22.10, np.nan]
    regcn_params = [
        data["regcn"]["ICEWS14"]["n_params"] / 1e6,
        data["regcn"]["GDELT"]["n_params"] / 1e6,
        data["regcn"]["ICEWS18"]["n_params"] / 1e6,
    ]
    crme_params = [
        comp["single_step"]["ICEWS14"]["crme"]["efficiency"]["n_params"] / 1e6,
        comp["single_step"]["GDELT"]["crme"]["efficiency"]["n_params"] / 1e6,
        ice18["single_step"]["crme"]["efficiency"]["n_params"] / 1e6,
    ]
    # Peak VRAM (GB)
    hedra_vram = [2.95, 9.91, np.nan]
    crme_vram = [
        comp["single_step"]["ICEWS14"]["crme"]["efficiency"].get("peak_gpu_mb_train", comp["single_step"]["ICEWS14"]["crme"]["efficiency"].get("peak_gpu_mb", 0)) / 1024.0,
        comp["single_step"]["GDELT"]["crme"]["efficiency"].get("peak_gpu_mb_train", comp["single_step"]["GDELT"]["crme"]["efficiency"].get("peak_gpu_mb", 0)) / 1024.0,
        ice18["single_step"]["crme"]["efficiency"]["peak_gpu_mb_train"] / 1024.0,
    ]

    ax.bar(x[:2] - w, hedra_params[:2], w, color=C_HEDRA, alpha=0.88, edgecolor="white", label="HEDRA (Transductive)")
    ax.bar([x[2] - w], [24.0], w, color="#DBEAFE", edgecolor=C_HEDRA, lw=1.0, hatch="///", alpha=0.55)
    ax.text(x[2] - w, 24.5, "N/R\n(>24M est.)", ha="center", va="bottom", fontsize=7.3, color="#1E40AF", fontweight="bold")

    ax.bar(x, regcn_params, w, color=C_REGCN, alpha=0.82, edgecolor="white", label="RE-GCN (Transductive)")
    ax.bar(x + w, crme_params, w, color=C_CRME, alpha=0.92, edgecolor="white", label="CRME (Purely Inductive)")

    for i in range(2):
        ax.text(x[i] - w, hedra_params[i] + 0.55, f"{hedra_params[i]:.1f}M\n({hedra_vram[i]:.1f}G)",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1E3A8A")
    for i in range(3):
        ax.text(x[i] - 0.02, regcn_params[i] + 0.45, f"{regcn_params[i]:.1f}M",
                ha="center", va="bottom", fontsize=7.3, color="#5B21B6", fontweight="bold")
        ax.text(x[i] + w + 0.03, crme_params[i] + 0.45, f"{crme_params[i]:.2f}M\n({crme_vram[i]:.1f}G)",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#991B1B")

    # Flat inductive trend line & clean callout in open white space between GDELT and ICEWS18
    ax.plot(x + w, crme_params, color="#7F1D1D", ls="--", lw=1.35, marker="o", ms=4, zorder=6)
    p_lo, p_hi = crme_params[0], crme_params[2]
    p_pct = (p_hi - p_lo) / p_lo * 100.0
    ax.annotate(f"Entity-Independent Size:\n{p_lo:.2f}M -> {p_hi:.2f}M (+{p_pct:.1f}%)\nacross 3.2x entity growth!",
                xy=(x[1] + w, crme_params[1] + 3.2), xytext=(1.26, 15.6),
                fontsize=7.6, fontweight="bold", color="#991B1B", ha="center",
                bbox=dict(boxstyle="round,pad=0.24", fc="#FEF2F2", ec="#FCA5A5", lw=0.9),
                arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=1.3))

    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Trainable Parameters (Millions)  [VRAM in GB]", fontsize=9.1, fontweight="bold")
    ax.set_ylim(0, 32.5)
    ax.set_title("(d) Parameter & VRAM Footprint Across Entity Scale", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper center", ncol=3, fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95,
              columnspacing=0.9, handlelength=1.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(f"Efficiency & Pareto Frontier Analysis: CRME ({gpu_label}) vs. HEDRA (ICLR 2026, RTX 5090)",
                 fontsize=12.6, fontweight="bold", y=0.975, color="#0F172A")
    save_multi(fig, "fig6_latency_mrr_pareto")


def build_fig7_diagnostic(data):
    crme_5 = data["crme_5"]
    comp = data["comp"]
    ice18 = data["ice18_comp"]
    loss_abl = data["loss_abl"]
    fewshot = data["fewshot"]
    if fewshot is None:
        raise FileNotFoundError("fewshot_summary.json not found yet!")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [1.45, 1.05, 1.0]})
    fig.subplots_adjust(wspace=0.23)

    # ==================== Panel (a): 5-Benchmark Full Comparison ====================
    ax = axes[0]
    ds_order = ["ICEWS14", "ICEWS18", "GDELT", "YAGO", "WIKI"]
    x = np.arange(len(ds_order))
    w = 0.145

    tirgn_lit = [41.28, 42.26, 22.46, 98.53, 99.00]
    decrl_lit = [42.90, 43.36, 22.74, 95.84, 93.20]
    hedra_lit = [47.86, 46.77, 24.64, 99.12, 99.14]
    regcn_1t = [data["regcn"][ds]["single_step"]["raw"]["mrr"] * 100 for ds in ds_order]
    rme_vals = [
        comp["single_step"]["ICEWS14"]["rme"]["raw"]["mrr"] * 100,
        ice18["single_step"]["rme"]["raw"]["mrr"] * 100,
        comp["single_step"]["GDELT"]["rme"]["raw"]["mrr"] * 100,
        comp["single_step"]["YAGO"]["rme"]["raw"]["mrr"] * 100,
        comp["single_step"]["WIKI"]["rme"]["raw"]["mrr"] * 100,
    ]
    crme_raw = [crme_5[ds]["mrr"] for ds in ds_order]
    crme_flt = [crme_5[ds]["flt_mrr"] for ds in ds_order]

    ax.bar(x - 2.5 * w, tirgn_lit, w, label="TiRGN (Lit.)", color="#CBD5E1", edgecolor="white", lw=0.6)
    ax.bar(x - 1.5 * w, decrl_lit, w, label="DECRL (Lit.)", color="#94A3B8", edgecolor="white", lw=0.6)
    ax.bar(x - 0.5 * w, hedra_lit, w, label="HEDRA (ICLR '26)", color="#1D4ED8", edgecolor="white", lw=0.6)
    ax.bar(x + 0.5 * w, regcn_1t, w, label="RE-GCN (1-task)", color="#8B5CF6", edgecolor="white", lw=0.6)
    ax.bar(x + 1.5 * w, rme_vals, w, label="RME (CIKM '25)", color="#0EA5E9", edgecolor="white", lw=0.6)
    ax.bar(x + 2.5 * w, crme_raw, w, label="CRME Raw (3-seed)", color="#DC2626", edgecolor="white", lw=0.6)
    # Filtered diamond markers on CRME bars
    ax.scatter(x + 2.5 * w, crme_flt, marker="D", s=26, color="#FDE047", edgecolors="#7F1D1D", lw=0.9, zorder=6,
               label="CRME Filtered")

    for i, ds in enumerate(ds_order):
        top_y = max(crme_raw[i], crme_flt[i])
        lbl = f"{crme_raw[i]:.1f}"
        ax.text(x[i] + 2.5 * w, top_y + 2.1, lbl, ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color="#991B1B")
        if ds in ("ICEWS14", "ICEWS18", "GDELT"):
            delta = crme_raw[i] - hedra_lit[i]
            ax.text(x[i] + 2.5 * w, top_y + 7.6, f"+{delta:.1f}", ha="center", va="bottom",
                    fontsize=7.0, fontweight="bold", color="#047857",
                    bbox=dict(boxstyle="round,pad=0.14", fc="#ECFDF5", ec="#6EE7B7", lw=0.6))

    ax.set_xticks(x)
    ax.set_xticklabels(ds_order, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Test MRR (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_title("(a) Full 5-Benchmark Comparison (Raw MRR + Filtered)", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper left", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ==================== Panel (b): Loss x Candidate-Space Ablation ====================
    ax = axes[1]
    pb = loss_abl["part_b_crme_retrain"]
    pc = loss_abl["part_c_baselines_icews14"]

    cats = ["ICEWS14", "ICEWS18"]
    x2 = np.arange(len(cats))
    w2 = 0.17

    v_hedra = [47.86, 46.77]
    v_regcn_bce = [pc["RE-GCN_bce_R"]["native_raw"]["mrr"] * 100, np.nan]
    v_crme_bcer = [pb["ICEWS14_bce_R"]["raw"]["mrr"] * 100, pb["ICEWS18_bce_R"]["raw"]["mrr"] * 100]
    v_crme_sfr = [pb["ICEWS14_softmax_R"]["raw"]["mrr"] * 100, pb["ICEWS18_softmax_R"]["raw"]["mrr"] * 100]
    v_crme_sf2r = [pb["ICEWS14_softmax_2R"]["raw"]["mrr"] * 100, pb["ICEWS18_softmax_2R"]["raw"]["mrr"] * 100]

    ax.bar(x2 - 1.5 * w2, v_hedra, w2, color="#1D4ED8", edgecolor="white", label="HEDRA (BCE + R)")
    ax.bar(x2 - 0.5 * w2, v_crme_bcer, w2, color="#D97706", edgecolor="white", label="CRME (BCE + R)")
    ax.bar(x2 + 0.5 * w2, v_crme_sfr, w2, color="#F97316", edgecolor="white", label="CRME (Softmax + R)")
    ax.bar(x2 + 1.5 * w2, v_crme_sf2r, w2, color="#DC2626", edgecolor="white", label="CRME (Softmax + 2R)")

    # Reference dashed line for ICEWS14 RE-GCN (BCE+R) with crisp white pill
    ax.hlines(v_regcn_bce[0], -0.37, 0.37, colors="#7C3AED", linestyles="--", lw=1.4, zorder=5, label="RE-GCN 1-task (BCE+R)")
    ax.text(-0.36, v_regcn_bce[0] + 0.12, f"RE-GCN BCE+R: {v_regcn_bce[0]:.1f}%", fontsize=6.9, color="#5B21B6",
            fontweight="bold", va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#C4B5FD", lw=0.65, alpha=0.94), zorder=6)

    for i in range(2):
        for off, val, col in [
            (-1.5 * w2, v_hedra[i], "#1E3A8A"),
            (-0.5 * w2, v_crme_bcer[i], "#B45309"),
            (0.5 * w2, v_crme_sfr[i], "#C2410C"),
            (1.5 * w2, v_crme_sf2r[i], "#991B1B"),
        ]:
            ax.text(x2[i] + off, val + 0.35, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)

    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Test Raw MRR (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(42, 60.5)
    ax.set_title("(b) Loss (BCE vs. Softmax) & Space (R vs. 2R)", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ==================== Panel (c): Few-Shot Relations (HEDRA C.5) ====================
    ax = axes[2]
    fs14 = fewshot["datasets"]["ICEWS14"]
    fs18 = fewshot["datasets"]["ICEWS18"]

    x3 = np.arange(2)
    w3 = 0.19
    f_hedra = [26.68, 17.44]
    f_rme = [
        fs14["rme_agg"]["single_step"]["2R_raw"]["mrr"]["mean"] * 100,
        fs18["rme_agg"]["single_step"]["2R_raw"]["mrr"]["mean"] * 100,
    ]
    f_rme_sd = [
        fs14["rme_agg"]["single_step"]["2R_raw"]["mrr"]["std"] * 100,
        fs18["rme_agg"]["single_step"]["2R_raw"]["mrr"]["std"] * 100,
    ]
    f_crme_ms = [
        fs14["crme_agg"]["multi_step"]["2R_raw"]["mrr"]["mean"] * 100,
        fs18["crme_agg"]["multi_step"]["2R_raw"]["mrr"]["mean"] * 100,
    ]
    f_crme_ms_sd = [
        fs14["crme_agg"]["multi_step"]["2R_raw"]["mrr"]["std"] * 100,
        fs18["crme_agg"]["multi_step"]["2R_raw"]["mrr"]["std"] * 100,
    ]
    f_crme_ss = [
        fs14["crme_agg"]["single_step"]["2R_raw"]["mrr"]["mean"] * 100,
        fs18["crme_agg"]["single_step"]["2R_raw"]["mrr"]["mean"] * 100,
    ]
    f_crme_ss_sd = [
        fs14["crme_agg"]["single_step"]["2R_raw"]["mrr"]["std"] * 100,
        fs18["crme_agg"]["single_step"]["2R_raw"]["mrr"]["std"] * 100,
    ]

    ax.bar(x3 - 1.5 * w3, f_hedra, w3, color="#1D4ED8", edgecolor="white", label="HEDRA (Table 11)")
    ax.bar(x3 - 0.5 * w3, f_rme, w3, yerr=f_rme_sd, capsize=2.5, color="#0EA5E9", edgecolor="white", label="RME (3-seed)")
    ax.bar(x3 + 0.5 * w3, f_crme_ms, w3, yerr=f_crme_ms_sd, capsize=2.5, color="#F59E0B", edgecolor="white", label="CRME Frozen MS")
    ax.bar(x3 + 1.5 * w3, f_crme_ss, w3, yerr=f_crme_ss_sd, capsize=2.5, color="#DC2626", edgecolor="white", label="CRME Single-Step")

    for i in range(2):
        for off, val, sd, col in [
            (-1.5 * w3, f_hedra[i], 0.0, "#1E3A8A"),
            (-0.5 * w3, f_rme[i], f_rme_sd[i], "#0369A1"),
            (0.5 * w3, f_crme_ms[i], f_crme_ms_sd[i], "#B45309"),
            (1.5 * w3, f_crme_ss[i], f_crme_ss_sd[i], "#991B1B"),
        ]:
            ax.text(x3[i] + off, val + sd + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)

    # Paired CRME - RME consistency badges across identical 20% relation draws
    d14 = [fs14["per_seed"][s]["crme"]["single_step"]["2R_raw"]["mrr"] * 100 - fs14["per_seed"][s]["rme"]["single_step"]["2R_raw"]["mrr"] * 100 for s in ("42", "43", "44")]
    d18 = [fs18["per_seed"][s]["crme"]["single_step"]["2R_raw"]["mrr"] * 100 - fs18["per_seed"][s]["rme"]["single_step"]["2R_raw"]["mrr"] * 100 for s in ("42", "43", "44")]
    ax.text(x3[0], 51.0, f"Paired CRME-RME:\n+{np.mean(d14):.1f} +/- {np.std(d14):.1f}%",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.18", fc="#ECFDF5", ec="#6EE7B7", lw=0.7))
    ax.text(x3[1], 32.8, f"Paired CRME-RME:\n+{np.mean(d18):.1f} +/- {np.std(d18):.1f}%",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.18", fc="#ECFDF5", ec="#6EE7B7", lw=0.7))

    ax.set_xticks(x3)
    ax.set_xticklabels(["ICEWS14\n(20% rels, 20% train)", "ICEWS18\n(20% rels, 20% train)"], fontsize=8.6, fontweight="bold")
    ax.set_ylabel("Few-Shot Subset Raw MRR (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 58.0)
    ax.set_title("(c) Few-Shot Relations (HEDRA App. C.5)", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Comprehensive SOTA Comparison, Loss/Space Control, and Few-Shot Robustness",
                 fontsize=12.4, fontweight="bold", y=1.01, color="#0F172A")
    save_multi(fig, "fig7_five_benchmark_and_diagnostic")


def main():
    global OUT_DIR
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=str, default="all", choices=["all", "fig6", "fig7"])
    p.add_argument("--output_dir", default=str(REPO_ROOT / "results" / "crme_v3" / "figures"))
    args = p.parse_args()
    os.chdir(REPO_ROOT)
    OUT_DIR = Path(args.output_dir).expanduser().resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all_metrics()
    if args.only in ("all", "fig6"):
        build_fig6_pareto(data)
    if args.only in ("all", "fig7"):
        build_fig7_diagnostic(data)


if __name__ == "__main__":
    main()
