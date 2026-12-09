import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.labelsize": 10.8,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 8.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_RME  = "#3B82F6"
C_CRME = "#DC2626"
C_FILT = "#0F766E"
C_ACC  = "#F59E0B"
C_GRAY = "#64748B"


def generate_all(results_dir="results", out_dir="results/figures"):
    os.makedirs(out_dir, exist_ok=True)
    comp = json.load(open(os.path.join(results_dir, "comprehensive_eval_summary.json")))
    interp = json.load(open(os.path.join(results_dir, "interpretability_summary.json")))

    # =========================================================================
    # FIG 1: 5-Model Same-Corpus Single-Step & Frozen Multi-Step Comparison
    # =========================================================================
    heur = json.load(open(os.path.join(results_dir, "baselines", "heuristic_baselines.json")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.0))

    ds_list = ["ICEWS14", "YAGO", "WIKI", "GDELT"]
    ds_labels = ["ICEWS14", "YAGO", "WIKI", "GDELT\n(REGCN)"]
    ms_labels = ["ICEWS14\n(31 steps)", "YAGO\n(6 steps)", "WIKI\n(10 steps)", "GDELT\n(348 steps)"]

    ct_ss, ct_ms, rg_ss, rg_ms = [], [], [], []
    for d in ds_list:
        ct = json.load(open(os.path.join(results_dir, "baselines", f"convtranse_{d.lower()}.json")))
        rg = json.load(open(os.path.join(results_dir, "baselines", f"regcn_{d.lower()}.json")))
        ct_ss.append(ct["single_step"]["raw"]["mrr"])
        ct_ms.append(ct["multi_step"]["raw"]["mrr"])
        rg_ss.append(rg["single_step"]["raw"]["mrr"])
        rg_ms.append(rg["multi_step"]["raw"]["mrr"])

    ss_series = [
        ("Pair+Entity-Freq", [heur["single_step"][d]["Pair+Entity-Freq"]["raw"]["mrr"] for d in ds_list], "#94A3B8"),
        ("ConvTransE",       ct_ss, "#0EA5E9"),
        ("RE-GCN",           rg_ss, "#8B5CF6"),
        ("RME (Clean v3)",   [comp["single_step"][d]["rme"]["raw"]["mrr"] for d in ds_list], C_RME),
        ("CRME (Ours)",      [comp["single_step"][d]["crme"]["raw"]["mrr"] for d in ds_list], C_CRME),
    ]
    ms_series = [
        ("Pair+Entity-Freq", [heur["multi_step"][d]["Pair+Entity-Freq"]["raw"]["mrr"] for d in ds_list], "#94A3B8"),
        ("ConvTransE",       ct_ms, "#0EA5E9"),
        ("RE-GCN",           rg_ms, "#8B5CF6"),
        ("RME (Clean v3)",   [comp["multi_step"][d]["rme"]["raw"]["mrr"] for d in ds_list], C_RME),
        ("CRME (Ours)",      [comp["multi_step"][d]["crme"]["raw"]["mrr"] for d in ds_list], C_CRME),
    ]

    x = np.arange(len(ds_list))
    w = 0.165
    for ax, series, labels, title, ylabel in (
        (ax1, ss_series, ds_labels, "(a) Single-Step Rolling (Same-Corpus Raw MRR)", "Test Raw MRR"),
        (ax2, ms_series, ms_labels, "(b) Frozen Multi-Step Forecasting (Zero Test Feedback)", "Frozen Multi-Step Raw MRR"),
    ):
        for si, (lbl, vals, col) in enumerate(series):
            off = (si - 2) * w
            bars = ax.bar(x + off, vals, w, color=col, label=lbl)
            if lbl == "CRME (Ours)":
                for b in bars:
                    h = b.get_height()
                    ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.3, color="#B91C1C", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.24)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=8.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_main_and_multistep.png"))
    plt.close(fig)

    # =========================================================================
    # FIG 2: Train-Unseen Generalization + ICEWS14 Evidence-Regime Breakdown
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))

    u_cats = [
        ("ICEWS14\nUnseen-Any\n(n=416)", comp["single_step"]["ICEWS14"]["rme"]["unseen_breakdown_raw"]["unseen_any"]["mrr"], comp["single_step"]["ICEWS14"]["crme"]["unseen_breakdown_raw"]["unseen_any"]["mrr"]),
        ("YAGO\nUnseen-Any\n(n=1,609)", comp["single_step"]["YAGO"]["rme"]["unseen_breakdown_raw"]["unseen_any"]["mrr"], comp["single_step"]["YAGO"]["crme"]["unseen_breakdown_raw"]["unseen_any"]["mrr"]),
        ("YAGO\nUnseen-Both\n(n=366)", comp["single_step"]["YAGO"]["rme"]["unseen_breakdown_raw"]["unseen_both"]["mrr"], comp["single_step"]["YAGO"]["crme"]["unseen_breakdown_raw"]["unseen_both"]["mrr"]),
        ("WIKI\nUnseen-Any\n(n=27,079)", comp["single_step"]["WIKI"]["rme"]["unseen_breakdown_raw"]["unseen_any"]["mrr"], comp["single_step"]["WIKI"]["crme"]["unseen_breakdown_raw"]["unseen_any"]["mrr"]),
        ("WIKI\nUnseen-Both\n(n=6,974)", comp["single_step"]["WIKI"]["rme"]["unseen_breakdown_raw"]["unseen_both"]["mrr"], comp["single_step"]["WIKI"]["crme"]["unseen_breakdown_raw"]["unseen_both"]["mrr"]),
        ("GDELT\nUnseen-Any\n(n=763)", comp["single_step"]["GDELT"]["rme"]["unseen_breakdown_raw"]["unseen_any"]["mrr"], comp["single_step"]["GDELT"]["crme"]["unseen_breakdown_raw"]["unseen_any"]["mrr"]),
    ]
    xu = np.arange(len(u_cats))
    wu = 0.36
    ur = [c[1] for c in u_cats]
    uc = [c[2] for c in u_cats]
    ax1.bar(xu - wu / 2, ur, wu, color=C_RME, label="RME")
    ax1.bar(xu + wu / 2, uc, wu, color=C_CRME, label="CRME (Zero Entity ID Table)")
    for i in range(len(u_cats)):
        # Offset left bar label slightly left on tall WIKI bars to prevent touching right delta label
        dx_l = -0.05 if i in (3, 4) else 0.0
        dx_r = 0.05 if i in (3, 4) else 0.0
        ax1.text(xu[i] - wu / 2 + dx_l, ur[i] + 0.015, f"{ur[i]:.3f}", ha="center", va="bottom", fontsize=7.6, color="#1D4ED8")
        ax1.text(xu[i] + wu / 2 + dx_r, uc[i] + 0.015, f"{uc[i]:.3f}\n({uc[i]-ur[i]:+.3f})", ha="center", va="bottom", fontsize=7.4, color="#B91C1C", fontweight="bold")
    ax1.set_xticks(xu)
    ax1.set_xticklabels([c[0] for c in u_cats], fontsize=8.2)
    ax1.set_ylim(0, 1.26)
    ax1.set_ylabel("Single-Step Test MRR (Raw)")
    ax1.set_title("(a) Train-Unseen Entity Subsets (n>=366; GDELT Both n=1 omitted)", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95)

    sub_i = interp["ICEWS14"]["subsets"]
    r_keys = ["1hop", "multihop", "no_ht_pair", "cold_start"]
    r_labels = [
        f"RME 1-Hop H-T\n({sub_i['1hop']['pct']:.1f}%)",
        f"RME Multi-Hop\nOnly ({sub_i['multihop']['pct']:.1f}%)",
        f"No RME H-T\n+ Long Pair\n({sub_i['no_ht_pair']['pct']:.1f}%)",
        f"No RME H-T\n& No Pair\n({sub_i['cold_start']['pct']:.1f}%)",
    ]
    xr = np.arange(len(r_keys))
    rr_m = [sub_i[k]["rme_mrr"] for k in r_keys]
    rc_m = [sub_i[k]["crme_mrr"] for k in r_keys]
    ax2.bar(xr - wu / 2, rr_m, wu, color=C_RME, label="RME (L=3 only)")
    ax2.bar(xr + wu / 2, rc_m, wu, color=C_CRME, label="CRME (Multi-Scale Causal)")
    for i in range(len(r_keys)):
        ax2.text(xr[i] - wu / 2, rr_m[i] + 0.014, f"{rr_m[i]:.3f}", ha="center", va="bottom", fontsize=8.4, color="#1D4ED8")
        ax2.text(xr[i] + wu / 2, rc_m[i] + 0.014, f"{rc_m[i]:.3f}\n({rc_m[i]-rr_m[i]:+.3f})", ha="center", va="bottom", fontsize=8.2, color="#B91C1C", fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(r_labels, fontsize=8.6)
    ax2.set_ylim(0, 0.85)
    ax2.set_ylabel("ICEWS14 Test MRR (Raw)")
    ax2.set_title("(b) ICEWS14 Breakdown by RME L=3 H-T & Pair Availability", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_inductive_and_regimes.png"))
    plt.close(fig)

    # =========================================================================
    # FIG 3: Complete ICEWS14 Ablations (incl. all Stage-2 & Bridge) + Sensitivity
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.28, 1.0]})

    full_j = json.load(open(os.path.join(results_dir, "crme_icews14.json")))
    base_t = full_j["test"]["mrr"]
    abl_dir = os.path.join(results_dir, "ablations", "icews14")
    abl_rows = [
        ("Stage-2 Plain Gate", json.load(open(os.path.join(abl_dir, "s2_plain_gate.json")))["test"]["mrr"], "#94A3B8"),
        ("Stage-2 Concat", json.load(open(os.path.join(abl_dir, "s2_concat.json")))["test"]["mrr"], "#94A3B8"),
        ("CRME (Full, conf_gate)", base_t, C_CRME),
        ("+ 2-Hop Bridge (K_b=8)", json.load(open(os.path.join(abl_dir, "with_bridge_kb8.json")))["test"]["mrr"], "#94A3B8"),
        ("w/o Stage-1 Conf", json.load(open(os.path.join(abl_dir, "no_ht_conf.json")))["test"]["mrr"], C_GRAY),
        ("w/o Role Interaction", json.load(open(os.path.join(abl_dir, "no_inter.json")))["test"]["mrr"], C_GRAY),
        ("Stage-2 Mean (gamma=1)", json.load(open(os.path.join(abl_dir, "s2_mean.json")))["test"]["mrr"], C_ACC),
        ("w/o Recurrence Resid", json.load(open(os.path.join(abl_dir, "no_recur.json")))["test"]["mrr"], C_RME),
        ("w/o Pair History", json.load(open(os.path.join(abl_dir, "no_pair.json")))["test"]["mrr"], C_RME),
        ("w/o Long Entity Profile", json.load(open(os.path.join(abl_dir, "no_ent_long.json")))["test"]["mrr"], "#1D4ED8"),
    ]
    y_pos = np.arange(len(abl_rows))[::-1]
    ax1.barh(y_pos, [r[1] for r in abl_rows], color=[r[2] for r in abl_rows], height=0.64)
    ax1.axvline(base_t, color=C_CRME, linestyle="--", linewidth=1.0, alpha=0.75)
    for yp, (lbl, val, _) in zip(y_pos, abl_rows):
        delta = val - base_t
        txt = f"{val:.4f}" if lbl.startswith("CRME") else f"{val:.4f} ({delta:+.4f})"
        ax1.text(val + 0.0007, yp, txt, va="center", ha="left", fontsize=8.2, fontweight="bold" if lbl.startswith("CRME") else "normal")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in abl_rows], fontsize=8.9)
    ax1.set_xlim(0.510, 0.567)
    ax1.set_xlabel("ICEWS14 Test MRR (Raw, seed=42)")
    ax1.set_title("(a) Complete Component, Stage-2 & Bridge Ablations", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    sens_dir = os.path.join(results_dir, "sensitivity")
    kp_vals = [
        json.load(open(os.path.join(sens_dir, "sens_kp4.json")))["test"]["mrr"],
        base_t,
        json.load(open(os.path.join(sens_dir, "sens_kp24.json")))["test"]["mrr"],
    ]
    ke_vals = [
        json.load(open(os.path.join(sens_dir, "sens_ke8.json")))["test"]["mrr"],
        base_t,
        json.load(open(os.path.join(sens_dir, "sens_ke32.json")))["test"]["mrr"],
    ]
    gm_vals = [
        json.load(open(os.path.join(sens_dir, "sens_gamma_fast.json")))["test"]["mrr"],
        base_t,
        json.load(open(os.path.join(sens_dir, "sens_gamma_slow.json")))["test"]["mrr"],
    ]
    adapt_val = json.load(open(os.path.join(sens_dir, "adaptive_gamma.json")))["test"]["mrr"]
    xs = [0, 1, 2]
    ax2.plot(xs, kp_vals, "o-", color=C_CRME, linewidth=2.2, markersize=7, label=r"$K_p \in \{4, \mathbf{12}, 24\}$ (Pair Rels)")
    ax2.plot(xs, ke_vals, "s--", color=C_RME, linewidth=2.2, markersize=7, label=r"$K_e \in \{8, \mathbf{16}, 32\}$ (Entity Rels)")
    ax2.plot(xs, gm_vals, "^:", color=C_FILT, linewidth=2.2, markersize=7, label=r"Decay $\gamma \in \{\mathrm{Fast}, \mathbf{Default}, \mathrm{Slow}\}$")
    ax2.axhline(adapt_val, color=C_ACC, linestyle="-.", linewidth=1.6, label=f"Adaptive $\\gamma$ ({adapt_val:.4f})")
    for idx_x in xs:
        dy_kp = -14 if idx_x == 0 else (8 if idx_x == 1 else -14)
        dy_ke = -13 if idx_x != 2 else 8
        ax2.annotate(f"{kp_vals[idx_x]:.4f}", (idx_x, kp_vals[idx_x]), textcoords="offset points", xytext=(0, dy_kp), ha="center", fontsize=8, color=C_CRME)
        ax2.annotate(f"{ke_vals[idx_x]:.4f}", (idx_x, ke_vals[idx_x]), textcoords="offset points", xytext=(0, dy_ke), ha="center", fontsize=8, color=C_RME)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Low / Fast", "Default\n(Kp=12, Ke=16)", "High / Slow"])
    ax2.set_ylim(0.540, 0.553)
    ax2.set_ylabel("ICEWS14 Test MRR (Raw, seed=42)")
    ax2.set_title("(b) Hyperparameter & Decay Sensitivity Analysis", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.4)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_ablations_and_sensitivity.png"))
    plt.close(fig)

    # =========================================================================
    # FIG 4: Stage-2 5-Way Sigmoid Gate Activations by CRME Evidence Mask
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.7), sharey=True)
    gate_names = [r"$g_{ht}$" + "\n(L=3 H-T)", r"$g_{pair}$" + "\n(Long Pair)", r"$g_h$" + "\n(Head Role)", r"$g_t$" + "\n(Tail Role)", r"$g_{inter}$" + "\n(Interaction)"]
    regime_labels = ["Has CRME L=3 H-T", "No CRME H-T + Pair", "No CRME H-T & No Pair"]
    regime_colors = [C_CRME, C_RME, C_FILT]

    for ax, ds in zip(axes, ["ICEWS14", "GDELT"]):
        g_mat = np.array(interp[ds]["gates"])[:, :5]
        xg = np.arange(len(gate_names))
        wg = 0.26
        for ri in range(3):
            vals_r = g_mat[ri]
            bars = ax.bar(xg + (ri - 1) * wg, vals_r, wg, color=regime_colors[ri], label=regime_labels[ri])
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0)
        ax.set_xticks(xg)
        ax.set_xticklabels(gate_names, fontsize=9.8)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{ds}: Mean Stage-2 Sigmoid Gate Activations (CRME Masks)", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Mean Sigmoid Gate Activation")
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_gate_arbitration.png"))
    plt.close(fig)
    print(f"Generated 4 publication figures in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Regenerate CRME publication figures from tracked JSON results")
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--out_dir", type=str, default="results/figures")
    args = p.parse_args()
    generate_all(args.results_dir, args.out_dir)
