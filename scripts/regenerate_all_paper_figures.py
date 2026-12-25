"""Regenerate publication-grade Fig 1, Fig 2, Fig 3, Fig 4 from refreshed 5-dataset fixed CRME results.

Outputs in results/crme_v3/figures/ (PNG 300-DPI, PDF, SVG):
  - fig1_main_and_multistep: 5-dataset Single-Step Rolling & Frozen Multi-Step Raw MRR
  - fig2_inductive_and_regimes: 5-dataset Unseen-Entity Inductive Generalization & ICEWS14 Regime Breakdown
  - fig3_ablations_and_sensitivity: Refreshed ICEWS14 Component/Stage-2 Ablations & Sensitivity
  - fig4_gate_arbitration: 3-panel Mechanistic Verification:
        (a) ICEWS14 Stage-2 Source Reliability Router w_src across 4 regimes (exact 0 on missing sources)
        (b) ICEWS18 / GDELT Stage-2 Source Reliability Router w_src across 4 regimes
        (c) Stage-1 Counterfactual Path Confidence Calibration (1-hop vs multi-hop, Pearson r) & Non-Saturating gamma_rec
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
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {os.path.join(OUT_DIR, stem)}.{{png,pdf,svg}}", flush=True)


def build_fig1(comp, hb, hb18, conv, regcn):
    ds_list = ["ICEWS14", "ICEWS18", "YAGO", "WIKI", "GDELT"]
    ms_labels = ["ICEWS14\n(31 steps)", "ICEWS18\n(34 steps)", "YAGO\n(6 steps)", "WIKI\n(10 steps)", "GDELT\n(348 steps)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 4.9))
    fig.subplots_adjust(wspace=0.18)

    x = np.arange(len(ds_list))
    w = 0.165
    colors = ["#94A3B8", "#0EA5E9", "#8B5CF6", "#2563EB", "#DC2626"]
    names = ["Pair+Entity-Freq", "ConvTransE", "RE-GCN", "RME (Clean v3)", "CRME (Ours)"]

    for ax, proto, title, xlabels in [
        (ax1, "single_step", "(a) Single-Step Rolling (Same-Corpus Raw MRR)", ds_list),
        (ax2, "multi_step", "(b) Frozen Multi-Step Forecasting (Zero Test Feedback)", ms_labels),
    ]:
        vals = {n: [] for n in names}
        for ds in ds_list:
            hsrc = hb18[proto] if ds == "ICEWS18" else hb[proto][ds]
            vals["Pair+Entity-Freq"].append(hsrc["Pair+Entity-Freq"]["raw"]["mrr"])
            vals["ConvTransE"].append(conv[ds][proto]["raw"]["mrr"])
            vals["RE-GCN"].append(regcn[ds][proto]["raw"]["mrr"])
            vals["RME (Clean v3)"].append(comp[proto][ds]["rme"]["raw"]["mrr"])
            vals["CRME (Ours)"].append(comp[proto][ds]["crme"]["raw"]["mrr"])

        for idx, (nm, col) in enumerate(zip(names, colors)):
            off = (idx - 2) * w
            ax.bar(x + off, vals[nm], w, color=col, edgecolor="white", lw=0.5, label=nm)

        for i in range(len(ds_list)):
            cv = vals["CRME (Ours)"][i]
            ax.text(x[i] + 2 * w, cv + 0.018, f"{cv:.3f}", ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color="#991B1B")

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9.0, fontweight="bold")
        ax.set_ylim(0, 1.24)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
        ax.legend(loc="upper center", ncol=3, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.set_ylabel("Test Raw MRR", fontsize=10.0, fontweight="bold")
    ax2.set_ylabel("Frozen Multi-Step Raw MRR", fontsize=10.0, fontweight="bold")
    save_multi(fig, "fig1_main_and_multistep")


def build_fig2(comp, interp):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.0), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(wspace=0.20)

    # Panel (a): Unseen-Entity Inductive Generalization across all 5 benchmarks
    u_specs = [
        ("ICEWS14\nUnseen-Any", "ICEWS14", "unseen_any"),
        ("ICEWS18\nUnseen-Any", "ICEWS18", "unseen_any"),
        ("YAGO\nUnseen-Any", "YAGO", "unseen_any"),
        ("YAGO\nUnseen-Both", "YAGO", "unseen_both"),
        ("WIKI\nUnseen-Any", "WIKI", "unseen_any"),
        ("WIKI\nUnseen-Both", "WIKI", "unseen_both"),
        ("GDELT\nUnseen-Any", "GDELT", "unseen_any"),
    ]
    x = np.arange(len(u_specs))
    w = 0.36
    r_vals, c_vals, xlbls = [], [], []
    for lbl, ds, key in u_specs:
        rb = comp["single_step"][ds]["rme"]["unseen_breakdown_raw"][key]
        cb = comp["single_step"][ds]["crme"]["unseen_breakdown_raw"][key]
        r_vals.append(rb["mrr"])
        c_vals.append(cb["mrr"])
        xlbls.append(f"{lbl}\n(n={cb['n']:,})")

    ax1.bar(x - w / 2, r_vals, w, color="#2563EB", edgecolor="white", label="RME (Inductive)")
    ax1.bar(x + w / 2, c_vals, w, color="#DC2626", edgecolor="white", label="CRME (Zero Entity ID Table)")
    for i in range(len(u_specs)):
        ax1.text(x[i] - w / 2 - 0.03, r_vals[i] + 0.015, f"{r_vals[i]:.3f}", ha="center", va="bottom", fontsize=7.4, color="#1D4ED8")
        d = c_vals[i] - r_vals[i]
        y_off = 0.055 if i in (4, 5) else 0.015
        ax1.text(x[i] + w / 2 + 0.03, c_vals[i] + y_off, f"{c_vals[i]:.3f}\n({d:+.3f})", ha="center", va="bottom",
                 fontsize=7.4, fontweight="bold", color="#991B1B")

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlbls, fontsize=7.8, fontweight="bold")
    ax1.set_ylim(0, 1.24)
    ax1.set_ylabel("Single-Step Test MRR (Raw)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) Train-Unseen Entity Subsets Across All 5 Benchmarks", fontsize=10.8, fontweight="bold", pad=8)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.4, frameon=True, facecolor="white", framealpha=0.92)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): ICEWS14 Breakdown by RME L=3 H-T & Pair Availability
    subs = interp["ICEWS14"]["subsets"]
    keys = [("1hop", "RME 1-Hop H-T"), ("multihop", "RME Multi-Hop\nOnly"), ("no_ht_pair", "No RME H-T\n+ Long Pair"), ("cold_start", "No RME H-T\n& No Pair")]
    x2 = np.arange(len(keys))
    r2 = [subs[k]["rme_mrr"] for k, _ in keys]
    c2 = [subs[k]["crme_mrr"] for k, _ in keys]
    xl2 = [f"{lbl}\n({subs[k]['pct']:.1f}%)" for k, lbl in keys]

    ax2.bar(x2 - w / 2, r2, w, color="#2563EB", edgecolor="white", label="RME (L=3 only)")
    ax2.bar(x2 + w / 2, c2, w, color="#DC2626", edgecolor="white", label="CRME (Multi-Scale Causal)")
    for i in range(len(keys)):
        ax2.text(x2[i] - w / 2, r2[i] + 0.014, f"{r2[i]:.3f}", ha="center", va="bottom", fontsize=8.0, color="#1D4ED8")
        d = c2[i] - r2[i]
        ax2.text(x2[i] + w / 2, c2[i] + 0.014, f"{c2[i]:.3f}\n({d:+.3f})", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color="#991B1B")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(xl2, fontsize=8.4, fontweight="bold")
    ax2.set_ylim(0, 0.84)
    ax2.set_ylabel("ICEWS14 Test MRR (Raw)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(b) ICEWS14 Breakdown by Short-Horizon & Pair Regimes", fontsize=10.8, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.92)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    save_multi(fig, "fig2_inductive_and_regimes")


def build_fig3():
    full_mrr = json.load(open("results/crme_v3/crme_v3_icews14.json"))["test"]["mrr"]
    abl_rows = [
        ("CRME (Full, conf_gate)", full_mrr, "#DC2626"),
        ("Stage-2 Plain Gate (no e_all)", json.load(open("results/crme_v3/extended/icews14/s2_plain_gate.json"))["test"]["mrr"], "#94A3B8"),
        ("Stage-2 Concat", json.load(open("results/crme_v3/extended/icews14/s2_concat.json"))["test"]["mrr"], "#94A3B8"),
        ("w/o Stage-1 Conf.", json.load(open("results/crme_v3/ablations/icews14_V3_no_ht_conf.json"))["test"]["mrr"], "#64748B"),
        ("w/o Role Interaction", json.load(open("results/crme_v3/ablations/icews14_V3_no_inter.json"))["test"]["mrr"], "#64748B"),
        ("Stage-2 Mean (gamma=1)", json.load(open("results/crme_v3/extended/icews14/s2_mean.json"))["test"]["mrr"], "#F59E0B"),
        ("w/o Recurrence Resid.", json.load(open("results/crme_v3/ablations/icews14_V3_no_recur.json"))["test"]["mrr"], "#2563EB"),
        ("w/o Pair History", json.load(open("results/crme_v3/ablations/icews14_V3_no_pair.json"))["test"]["mrr"], "#2563EB"),
        ("w/o Long Entity Profile", json.load(open("results/crme_v3/ablations/icews14_V3_no_ent_long.json"))["test"]["mrr"], "#1D4ED8"),
    ]
    abl_rows.sort(key=lambda r: r[1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.1), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.22)

    y = np.arange(len(abl_rows))
    ax1.barh(y, [r[1] for r in abl_rows], height=0.62, color=[r[2] for r in abl_rows], edgecolor="white")
    ax1.axvline(full_mrr, color="#DC2626", ls="--", lw=1.1, alpha=0.8)
    for i, (lbl, val, _) in enumerate(abl_rows):
        if lbl.startswith("CRME (Full"):
            txt = f"{val:.4f}"
            fw = "bold"
        else:
            txt = f"{val:.4f} ({val - full_mrr:+.4f})"
            fw = "normal"
        ax1.text(val + 0.0008, i, txt, va="center", ha="left", fontsize=8.3, fontweight=fw, color="#0F172A")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in abl_rows], fontsize=8.8, fontweight="bold")
    ax1.set_xlim(0.510, 0.568)
    ax1.set_xlabel("ICEWS14 Test MRR (Raw, seed=42)", fontsize=9.6, fontweight="bold")
    ax1.set_title("(a) Component & Stage-2 Fusion Ablations", fontsize=10.8, fontweight="bold", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Hyperparameter Sensitivity (existing sensitivity sweep anchored to fixed default)
    kp_v = [json.load(open("results/crme_v3/extended/icews14/sens_kp4.json"))["test"]["mrr"], full_mrr, json.load(open("results/crme_v3/extended/icews14/sens_kp24.json"))["test"]["mrr"]]
    ke_v = [json.load(open("results/crme_v3/extended/icews14/sens_ke8.json"))["test"]["mrr"], full_mrr, json.load(open("results/crme_v3/extended/icews14/sens_ke32.json"))["test"]["mrr"]]
    gm_v = [json.load(open("results/crme_v3/extended/icews14/sens_gamma_fast.json"))["test"]["mrr"], full_mrr, json.load(open("results/crme_v3/extended/icews14/sens_gamma_slow.json"))["test"]["mrr"]]
    ad_v = json.load(open("results/crme_v3/extended/icews14/cand_adaptive_gamma.json"))["test"]["mrr"]

    xs = [0, 1, 2]
    ax2.plot(xs, kp_v, "-o", color="#DC2626", lw=2.0, ms=6.5, label=r"$K_p \in \{4, \mathbf{12}, 24\}$ (Pair Rels)")
    ax2.plot(xs, ke_v, "--s", color="#2563EB", lw=2.0, ms=6.5, label=r"$K_e \in \{8, \mathbf{16}, 32\}$ (Entity Rels)")
    ax2.plot(xs, gm_v, ":^", color="#0F766E", lw=2.0, ms=6.5, label=r"Decay $\gamma \in \{\mathrm{Fast}, \mathbf{Default}, \mathrm{Slow}\}$")
    ax2.axhline(ad_v, color="#F59E0B", ls="-.", lw=1.6, label=f"Adaptive $\\gamma$ ({ad_v:.4f})")

    ax2.annotate(f"{kp_v[0]:.4f}", (0, kp_v[0]), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8.0, color="#991B1B")
    ax2.annotate(f"{kp_v[1]:.4f}", (1, kp_v[1]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.2, fontweight="bold", color="#991B1B")
    ax2.annotate(f"{kp_v[2]:.4f}", (2, kp_v[2]), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8.0, color="#991B1B")
    ax2.annotate(f"{ke_v[0]:.4f}", (0, ke_v[0]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.0, color="#1D4ED8")
    ax2.annotate(f"{ke_v[2]:.4f}", (2, ke_v[2]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.0, color="#1D4ED8")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Low / Fast", "Default\n(Kp=12, Ke=16)", "High / Slow"], fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0.540, 0.5535)
    ax2.set_ylabel("ICEWS14 Test MRR (Raw, seed=42)", fontsize=9.6, fontweight="bold")
    ax2.set_title("(b) Hyperparameter & Decay Sensitivity Analysis", fontsize=10.8, fontweight="bold", pad=8)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    save_multi(fig, "fig3_ablations_and_sensitivity")


def build_fig4(interp):
    """3-panel Mechanistic Verification:
      (a) ICEWS14 Stage-2 Evidence-Reliability Simplex Weights w_src across 4 regimes
      (b) ICEWS18 Stage-2 Evidence-Reliability Simplex Weights w_src across 4 regimes
      (c) Stage-1 Counterfactual Path Confidence Calibration (1-hop vs multi-hop, Pearson r) & Non-saturating gamma_rec
    """
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), gridspec_kw={"width_ratios": [1.1, 1.1, 1.05]})
    fig.subplots_adjust(wspace=0.24)

    branch_labels = [r"$w_{ht}$" + "\n(L=3 H-T)", r"$w_{pair}$" + "\n(Pair)", r"$w_h$" + "\n(Head)", r"$w_t$" + "\n(Tail)", r"$w_{inter}$" + "\n(Inter.)"]
    regimes = [
        ("HT+Pair", "HT + Pair", "#DC2626"),
        ("HT_only", "HT Only", "#F59E0B"),
        ("NoHT+Pair", "Pair Only", "#2563EB"),
        ("Cold_Start", "Cold Start", "#0F766E"),
    ]
    x = np.arange(len(branch_labels))
    w = 0.19

    for ax, ds, title in [
        (axes[0], "ICEWS14", "(a) ICEWS14 Stage-2 Reliability Weights $w_{src}$"),
        (axes[1], "ICEWS18", "(b) ICEWS18 Stage-2 Reliability Weights $w_{src}$"),
    ]:
        wr = interp[ds]["diagnostics"]["w_src_regimes"]
        for ri, (rk, rlbl, col) in enumerate(regimes):
            vals = wr[rk]["weights"]
            off = (ri - 1.5) * w
            ax.bar(x + off, vals, w, color=col, edgecolor="white", lw=0.5, label=f"{rlbl} (n={wr[rk]['n']:,})")
            for bi, v in enumerate(vals):
                if bi == 4:
                    continue
                if v >= 0.06 or (bi < 2 and v < 0.005):
                    lbl_s = "0" if v < 0.005 else f"{v:.2f}"
                    ax.text(x[bi] + off, v + 0.012, lbl_s, ha="center", va="bottom",
                            fontsize=6.6, fontweight="bold" if v > 0.15 else "normal", color="#1E293B")
        inter_vals = [wr[rk]["weights"][4] for rk, _, _ in regimes]
        lo_i, hi_i = f"{min(inter_vals):.2f}", f"{max(inter_vals):.2f}"
        itxt = f"~{lo_i}" if lo_i == hi_i else f"{lo_i}–{hi_i}"
        ax.text(x[4], max(inter_vals) + 0.016, itxt,
                ha="center", va="bottom", fontsize=6.8, color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels(branch_labels, fontsize=8.4, fontweight="bold")
        ax.set_ylim(0, 0.68)
        ax.set_ylabel("Simplex Reliability Weight ($\\sum_i w_i = 1$)", fontsize=9.2, fontweight="bold")
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel (c): Stage-1 Counterfactual Confidence Calibration + Adaptive gamma_rec across 4 Benchmarks
    ax = axes[2]
    ds_c = ["ICEWS14", "ICEWS18", "GDELT", "WIKI"]
    xc = np.arange(len(ds_c))
    wc = 0.25

    c1h, c2h, c3h, r_vals = [], [], [], []
    for ds in ds_c:
        st1 = interp[ds]["diagnostics"]["stage1_confidence"]
        h = st1["hierarchy"]
        c1h.append(h.get("1-hop", {}).get("c_hat_mean", 0.0))
        c2h.append(h.get("2-hop", {}).get("c_hat_mean", 0.0))
        c3h.append(h.get("3-4hop", {}).get("c_hat_mean", 0.0))
        r_vals.append(st1["pearson_z_delta"])

    ax.bar(xc - wc, c1h, wc, color="#DC2626", edgecolor="white", label=r"1-Hop $\hat{c}_k$")
    ax.bar(xc, c2h, wc, color="#F59E0B", edgecolor="white", label=r"2-Hop $\hat{c}_k$")
    ax.bar(xc + wc, c3h, wc, color="#64748B", edgecolor="white", label=r"3–4-Hop $\hat{c}_k$")

    for i, ds in enumerate(ds_c):
        ax.text(xc[i] - wc, c1h[i] + 0.015, f"{c1h[i]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#991B1B")
        ax.text(xc[i], c2h[i] + 0.015, f"{c2h[i]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#B45309")
        ax.text(xc[i] + wc, c3h[i] + 0.015, f"{c3h[i]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#334155")
        gr = interp[ds]["diagnostics"]["gamma_rec"]
        y_badge = max(c1h[i], c2h[i]) + (0.08 if ds != "WIKI" else 0.07)
        ax.text(xc[i], y_badge,
                f"r={r_vals[i]:.2f}\n$\\gamma$={gr['pair_present_mean']:.1f}$\\pm${gr['pair_present_std']:.1f}",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.15", fc="#ECFDF5", ec="#6EE7B7", lw=0.7))

    ax.set_xticks(xc)
    ax.set_xticklabels(ds_c, fontsize=8.6, fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel(r"Mean Path Confidence $\hat{c}_k = \sigma(z_k)$", fontsize=9.2, fontweight="bold")
    ax.set_title("(c) Stage-1 Calibration & Non-Saturating $\\gamma_{rec}$", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper left", ncol=3, fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92, columnspacing=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Mechanistic Verification: Stage-2 Evidence-Reliability Arbitration & Stage-1 Counterfactual Calibration",
                 fontsize=12.0, fontweight="bold", y=1.01, color="#0F172A")
    save_multi(fig, "fig4_gate_arbitration")


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Regenerate all CRME paper figures")
    parser.add_argument("--output_dir", default=str(REPO_ROOT / "results" / "crme_v3" / "figures"))
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    OUT_DIR = Path(args.output_dir).expanduser().resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comp = json.load(open("results/crme_v3/extended/comprehensive_eval_summary.json"))
    interp = json.load(open("results/crme_v3/extended/interpretability_summary.json"))
    hb = json.load(open("results/baselines/heuristic_baselines.json"))
    hb18 = json.load(open("results/baselines/heuristic_icews18.json"))
    conv = {ds: json.load(open(f"results/baselines/convtranse_{ds.lower()}.json")) for ds in ("ICEWS14", "ICEWS18", "GDELT", "YAGO", "WIKI")}
    regcn = {ds: json.load(open(f"results/baselines/regcn_{ds.lower()}.json")) for ds in ("ICEWS14", "ICEWS18", "GDELT", "YAGO", "WIKI")}

    build_fig1(comp, hb, hb18, conv, regcn)
    build_fig2(comp, interp)
    build_fig3()
    build_fig4(interp)
    print("Regenerated Fig 1-4 successfully!", flush=True)


if __name__ == "__main__":
    main()
