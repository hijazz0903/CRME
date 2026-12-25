import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_json_strict(path: str, expected_scope: str) -> dict:
    """
    Load an experiment JSON and strictly enforce its cache scope ('v3' or 'pre-v3').
    Raises FileNotFoundError if missing and ValueError if scope does not match,
    preventing silent fallbacks or cross-version mixing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required {expected_scope} result JSON is missing: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cache_ver = data.get("config", {}).get("cache_version", "")
    if expected_scope == "v3":
        if cache_ver != "v3":
            raise ValueError(
                f"Expected v3 result JSON for {path}, got cache_version={cache_ver!r}"
            )
    elif expected_scope == "pre-v3":
        if cache_ver == "v3":
            raise ValueError(
                f"Expected pre-v3 historical JSON for {path}, but found v3 result (refusing to mix scopes)"
            )
    else:
        raise ValueError(f"Unknown expected_scope: {expected_scope!r}")
    return data


def load_test_strict(path: str, expected_scope: str) -> dict:
    return load_json_strict(path, expected_scope)["test"]


def main():
    os.makedirs("results/figures", exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 160,
    })

    # Fixed, strictly verified v3 main comparison paths (no silent fallback to legacy files)
    v3_rme_paths = {
        "YAGO": "results/yago_main.json",
        "ICEWS14": "results/icews14_main.json",
        "WIKI": "results/wiki_main.json",
        "GDELT": "results/gdelt_tuned.json",
    }
    v3_crme_paths = {
        "YAGO": "results/crme_yago.json",
        "ICEWS14": "results/crme_icews14.json",
        "WIKI": "results/crme_wiki.json",
        "GDELT": "results/crme_gdelt.json",
    }

    ours = {ds: load_test_strict(p, "v3") for ds, p in v3_rme_paths.items()}
    crme = {ds: load_test_strict(p, "v3") for ds, p in v3_crme_paths.items()}

    paper_rme = {
        "YAGO": {"mrr": 0.952, "hits1": 0.944, "hits3": 0.961, "hits10": 0.999},
        "ICEWS14": {"mrr": 0.431, "hits1": 0.301, "hits3": 0.449, "hits10": 0.723},
        "WIKI": {"mrr": 0.983, "hits1": 0.981, "hits3": 0.995, "hits10": 0.998},
        "GDELT": {"mrr": 0.223, "hits1": 0.144, "hits3": 0.236, "hits10": 0.591},
    }
    paper_best_base = {
        "YAGO": {"mrr": 0.945, "hits1": 0.912, "hits3": 0.984, "hits10": 0.999},
        "ICEWS14": {"mrr": 0.426, "hits1": 0.293, "hits3": 0.538, "hits10": 0.710},
        "WIKI": {"mrr": 0.981, "hits1": 0.974, "hits3": 0.995, "hits10": 0.999},
        "GDELT": {"mrr": 0.213, "hits1": 0.112, "hits3": 0.253, "hits10": 0.438},
    }

    metrics = ["mrr", "hits1", "hits3", "hits10"]
    labels = ["MRR", "Hits@1", "Hits@3", "Hits@10"]

    # --- Figure 1: Main Benchmark Comparison across all 4 datasets (clean v3) ---
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    x = np.arange(len(metrics))
    w = 0.26
    for ax, ds in zip(axes, ["YAGO", "ICEWS14", "WIKI", "GDELT"]):
        b_vals = [paper_best_base[ds][m] for m in metrics]
        p_vals = [paper_rme[ds][m] for m in metrics]
        o_vals = [ours[ds][m] for m in metrics]
        ax.bar(x - w, b_vals, w, label="Best Baseline (Paper)", color="#94a3b8")
        ax.bar(x, p_vals, w, label="RME (Paper)", color="#2563eb")
        ax.bar(x + w, o_vals, w, label="RME (Ours, v3)", color="#10b981")
        ax.set_title(f"{ds} (v3)", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.08 if ds in ("YAGO", "WIKI") else 0.85)
        for i in range(len(metrics)):
            ax.text(x[i] + w, o_vals[i] + 0.015, f"{o_vals[i]:.3f}", ha="center", va="bottom", fontsize=7, color="#065f46")
    axes[0].set_ylabel("Score (Raw Setting)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("results/figures/fig_main_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Reproduced Figure 5 (Decay Factor on WIKI, pure pre-v3 historical sweep) ---
    lams = [0.7, 0.8, 0.9, 1.0, 1.1]
    lam_paths = [
        "results/params/wiki_decay_0p7.json",
        "results/params/wiki_decay_0p8.json",
        "results/legacy_pre_v3/wiki_main.json",
        "results/params/wiki_decay_1p0.json",
        "results/params/wiki_decay_1p1.json",
    ]
    lam_mrr = [load_test_strict(p, "pre-v3")["mrr"] for p in lam_paths]
    lam_h1 = [load_test_strict(p, "pre-v3")["hits1"] for p in lam_paths]

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(lams, lam_mrr, marker="o", linewidth=2, color="#2563eb", label="MRR (Ours, pre-v3)")
    ax.plot(lams, lam_h1, marker="s", linewidth=2, color="#f97316", label="Hits@1 (Ours, pre-v3)")
    for lx, ym, yh in zip(lams, lam_mrr, lam_h1):
        ax.annotate(f"{ym:.4f}", (lx, ym), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="#1e40af")
        ax.annotate(f"{yh:.4f}", (lx, yh), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#c2410c")
    ax.set_xticks(lams)
    ax.set_xlabel("Decay Factor (λ)")
    ax.set_ylabel("Metric Value")
    ax.set_title("Reproduced Fig. 5: Impact of Decay Factor on WIKI (pre-v3)", fontweight="bold")
    ax.set_ylim(0.974, 0.992)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("results/figures/fig5_decay_factor.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Reproduced Figure 6 (History Length on WIKI, pure pre-v3 historical sweep) ---
    Ls = [1, 2, 3, 4, 5]
    L_paths = [
        "results/params/wiki_hist_L1.json",
        "results/params/wiki_hist_L2.json",
        "results/legacy_pre_v3/wiki_main.json",
        "results/params/wiki_hist_L4.json",
        "results/params/wiki_hist_L5.json",
    ]
    L_jsons = [load_json_strict(p, "pre-v3") for p in L_paths]
    L_mrr = [j["test"]["mrr"] for j in L_jsons]
    L_time = [j["timing"]["total_with_extract_sec"] for j in L_jsons]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
    ax1.plot(Ls, L_time, marker="o", linewidth=2.2, color="#dc2626", label="Total Time (pre-v3)")
    for lx, yt in zip(Ls, L_time):
        ax1.annotate(f"{yt:.0f}s", (lx, yt), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax1.set_xticks(Ls)
    ax1.set_xlabel("History Length (L)")
    ax1.set_ylabel("Time Cost (s)")
    ax1.set_title("(a) Time Cost vs History Length (WIKI, pre-v3)", fontweight="bold")
    ax1.set_ylim(0, max(L_time) * 1.18)
    ax1.legend(loc="upper left", fontsize=8)

    ax2.plot(Ls, L_mrr, marker="s", linewidth=2.2, color="#2563eb", label="MRR (pre-v3)")
    for lx, ym in zip(Ls, L_mrr):
        ax2.annotate(f"{ym:.4f}", (lx, ym), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax2.set_xticks(Ls)
    ax2.set_xlabel("History Length (L)")
    ax2.set_ylabel("MRR")
    ax2.set_title("(b) MRR vs History Length (WIKI, pre-v3)", fontweight="bold")
    ax2.set_ylim(min(L_mrr) - 0.0015, max(L_mrr) + 0.0015)
    ax2.legend(loc="lower right", fontsize=8)

    fig.suptitle("Reproduced Fig. 6: Effect of History Length on WIKI (pre-v3 historical sweep)", fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig("results/figures/fig6_history_length.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Fusion Ablation (Table 4) on YAGO and ICEWS14 (pure pre-v3 historical sweep) ---
    fusions = ["main", "mean", "concat", "gate"]
    yago_f = [
        load_test_strict("results/ablations/yago_table4_main.json", "pre-v3")["mrr"],
        load_test_strict("results/ablations/yago_table4_mean.json", "pre-v3")["mrr"],
        load_test_strict("results/ablations/yago_table4_concat.json", "pre-v3")["mrr"],
        load_test_strict("results/legacy_pre_v3/yago_main.json", "pre-v3")["mrr"],
    ]
    icews_f = [
        load_test_strict("results/ablations/icews14_fusion_main.json", "pre-v3")["mrr"],
        load_test_strict("results/ablations/icews14_fusion_mean.json", "pre-v3")["mrr"],
        load_test_strict("results/ablations/icews14_fusion_concat.json", "pre-v3")["mrr"],
        load_test_strict("results/legacy_pre_v3/icews14_main.json", "pre-v3")["mrr"],
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
    colors = ["#94a3b8", "#60a5fa", "#f59e0b", "#10b981"]
    ax1.bar(fusions, yago_f, color=colors, width=0.55)
    ax1.set_ylim(0.91, 1.005)
    ax1.set_ylabel("MRR")
    ax1.set_title("Table 4 Ablation on YAGO (MRR, pre-v3)", fontweight="bold")
    for i, v in enumerate(yago_f):
        ax1.text(i, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    ax2.bar(fusions, icews_f, color=colors, width=0.55)
    ax2.set_ylim(0.38, 0.475)
    ax2.set_ylabel("MRR")
    ax2.set_title("Supplementary Fusion Ablation on ICEWS14 (MRR, pre-v3)", fontweight="bold")
    for i, v in enumerate(icews_f):
        ax2.text(i, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Fusion Strategy Ablations (pure pre-v3 historical sweep; anchors from HEAD)", fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig("results/figures/fig_ablations.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 5: RME vs CRME Controlled Comparison (strictly verified v3) ---
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    x = np.arange(4)
    w = 0.34
    for ax, ds in zip(axes, ["YAGO", "ICEWS14", "WIKI", "GDELT"]):
        r_vals = [ours[ds][m] for m in metrics]
        c_vals = [crme[ds][m] for m in metrics]
        ax.bar(x - w / 2, r_vals, w, label="RME (Ours, v3)", color="#2563eb")
        ax.bar(x + w / 2, c_vals, w, label="CRME (Ours, v3)", color="#10b981")
        ax.set_title(f"{ds} (v3)", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.08 if ds in ("YAGO", "WIKI") else 0.85)
        for i in range(4):
            ax.text(x[i] + w / 2, c_vals[i] + 0.015, f"{c_vals[i]:.3f}", ha="center", va="bottom", fontsize=7, color="#065f46")
    axes[0].set_ylabel("Score (Raw Setting)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("results/figures/fig_crme_vs_rme.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved results/figures/fig_crme_vs_rme.png (strict v3)")

    print("Saved all figures to results/figures/ (main & CRME: strict v3; Fig 5/6 & fusion ablations: pure pre-v3)")
    print(f"Verified GDELT v3 baseline: {v3_rme_paths['GDELT']} -> {ours['GDELT']}")


if __name__ == "__main__":
    main()
