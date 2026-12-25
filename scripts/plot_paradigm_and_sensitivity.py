"""Generate two clean, publication-grade ICLR 2026 style vector demo figures:
1. fig_paradigm_scm_vector.{png,pdf,svg}: HEDRA Fig. 2-inspired Structural Causal & Evidence-Arbitration
   Paradigm Graph for CRME ("TEVA: Tri-Evidence Verify-then-Arbitrate").
2. fig5_sensitivity_clean.{png,pdf,svg}: Compact 1-row 3-panel hyperparameter sensitivity plot
   (K_p, K_e, Temporal Decay Scale) directly from verified RTX 4090 ICEWS14 JSONs (zero duplication with Table 3).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "results/crme_v3/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_paradigm_scm_figure():
    """HEDRA Fig. 2 + ICLR 2026 inspired TEVA Paradigm Structural Evidence Graph."""
    fig, ax = plt.subplots(figsize=(10.6, 3.55), dpi=300)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0.10, 3.52)
    ax.axis("off")

    # Background stage zones (ultra-subtle academic tints)
    z1 = FancyBboxPatch((0.15, 0.22), 1.45, 3.10, boxstyle="round,pad=0.05,rounding_size=0.14",
                        fc="#F8FAFC", ec="#CBD5E1", lw=1.0, ls="--")
    z2 = FancyBboxPatch((1.88, 0.22), 3.15, 3.10, boxstyle="round,pad=0.05,rounding_size=0.14",
                        fc="#FFFDF7", ec="#E2E8F0", lw=1.0, ls="--")
    z3 = FancyBboxPatch((5.32, 0.22), 3.18, 3.10, boxstyle="round,pad=0.05,rounding_size=0.14",
                        fc="#F0FDF4", ec="#BBF7D0", lw=1.0, ls="--")
    z4 = FancyBboxPatch((8.78, 0.22), 1.68, 3.10, boxstyle="round,pad=0.05,rounding_size=0.14",
                        fc="#EFF6FF", ec="#BFDBFE", lw=1.0, ls="--")
    for z in (z1, z2, z3, z4):
        ax.add_patch(z)

    # Zone headers
    ax.text(0.875, 3.16, "Causal Input", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#334155")
    ax.text(3.455, 3.16, "Tri-Evidence Decomposition", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#92400E")
    ax.text(6.910, 3.16, "Verify-then-Arbitrate", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#166534")
    ax.text(9.620, 3.16, "Inductive Output", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1E40AF")

    def draw_node(cx, cy, r, label, sub, fc, ec, tc="#0F172A"):
        c = Circle((cx, cy), r, fc=fc, ec=ec, lw=1.6, zorder=4)
        ax.add_patch(c)
        ax.text(cx, cy, label, ha="center", va="center", fontsize=10.5, fontweight="bold", color=tc, zorder=5)
        if sub:
            ax.text(cx, cy - r - 0.12, sub, ha="center", va="top", fontsize=7.5, color="#475569", zorder=5)

    def draw_pill(x, y, w, h, title, desc, fc, ec, tc):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.10",
                             fc=fc, ec=ec, lw=1.3, zorder=4)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc, zorder=5)
        ax.text(x + w / 2, y + h * 0.27, desc, ha="center", va="center", fontsize=7.3, color="#334155", zorder=5)

    def arrow(p1, p2, color="#475569", ls="-", lw=1.35, rad=0.0):
        a = FancyArrowPatch(p1, p2, arrowstyle="-|>,head_length=5.0,head_width=3.2",
                            color=color, linestyle=ls, linewidth=lw,
                            connectionstyle=f"arc3,rad={rad}", zorder=3)
        ax.add_patch(a)

    # Col 1: Causal History & Query (generous vertical separation)
    draw_node(0.875, 2.34, 0.35, r"$\mathcal{H}_{<t_q}$", "Strict history\n" + r"$(t' < t_q)$", "#FFFFFF", "#475569")
    draw_node(0.875, 0.94, 0.29, r"$q$", r"$(s, ?, o, t_q)$", "#FFFFFF", "#2563EB", "#1D4ED8")

    # Col 2: Three Orthogonal Causal Evidences
    draw_pill(2.05, 2.24, 2.82, 0.66,
              r"$\mathcal{E}_{\mathrm{trig}}$: Trigger Evidence",
              r"Short-horizon $L$-step paths (acute, noisy)",
              "#FEF3C7", "#D97706", "#92400E")
    draw_pill(2.05, 1.33, 2.82, 0.66,
              r"$\mathcal{E}_{\mathrm{inert}}$: Inertia Evidence",
              r"Multi-scale pair memory (repeat & recip.)",
              "#F3E8FF", "#9333EA", "#6B21A8")
    draw_pill(2.05, 0.42, 2.82, 0.66,
              r"$\mathcal{E}_{\mathrm{role}}$: Role Evidence",
              r"Zero-ID entity profiles & compatibility",
              "#CCFBF1", "#0D9488", "#115E59")

    # Arrows Col 1 -> Col 2
    arrow((1.24, 2.44), (2.03, 2.57), color="#B45309", rad=-0.04)
    arrow((1.23, 2.26), (2.03, 1.66), color="#7E22CE", rad=0.02)
    arrow((1.18, 2.08), (2.03, 0.86), color="#0F766E", rad=0.08)
    arrow((1.17, 0.94), (2.03, 0.72), color="#2563EB", ls="--", lw=1.0, rad=0.03)

    # Col 3: Verify-then-Arbitrate
    draw_pill(5.50, 2.15, 2.82, 0.78,
              "Stage 1: Micro-Verify",
              r"Counterfactual $\Delta_k \to \hat{c}_k$ (suppress noise)",
              "#DCFCE7", "#16A34A", "#166534")
    draw_pill(5.50, 0.50, 2.82, 1.15,
              "Stage 2: Macro-Arbitrate",
              "14-D reliability " + r"$\mathbf{e}_{\mathrm{all}} \to w_{\mathrm{src}},\,\gamma_{\mathrm{rec}}$"
              + "\n4 regimes: Full | Pair | Path | Cold",
              "#FFFFFF", "#15803D", "#14532D")

    # Arrows Col 2 -> Col 3
    arrow((4.88, 2.57), (5.48, 2.57), color="#D97706")
    arrow((6.91, 2.14), (6.91, 1.67), color="#16A34A", lw=1.6)
    ax.text(7.56, 1.90, r"verified $\mathbf{h}_{\mathrm{ht}}, \hat{c}_k$", ha="center", va="center", fontsize=7.4, color="#166534")
    arrow((4.88, 1.66), (5.48, 1.28), color="#9333EA")
    arrow((4.88, 0.75), (5.48, 0.88), color="#0D9488")
    # Context link from Role -> Stage 1 (dashed conditioning with clean white label halo)
    arrow((4.88, 0.94), (5.48, 2.30), color="#0D9488", ls=":", lw=1.15, rad=-0.10)
    ax.text(5.14, 1.96, r"$q_{\mathrm{ctx}}$", ha="center", va="center", fontsize=7.6, color="#0F766E",
            bbox=dict(fc="white", ec="none", pad=1.2), zorder=6)

    # Col 4: Inductive Output (generous vertical clearance)
    draw_node(9.62, 2.28, 0.39, r"$\mathcal{Y}$", r"$p(r \mid s, o, \mathcal{H}_{<t_q})$", "#DBEAFE", "#2563EB", "#1E3A8A")
    # Two clean property pills
    b1 = FancyBboxPatch((8.93, 0.92), 1.38, 0.34, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#FFFFFF", ec="#93C5FD", lw=1.0)
    b2 = FancyBboxPatch((8.93, 0.44), 1.38, 0.34, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#FFFFFF", ec="#93C5FD", lw=1.0)
    ax.add_patch(b1); ax.add_patch(b2)
    ax.text(9.62, 1.09, "Zero Entity IDs", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1E40AF")
    ax.text(9.62, 0.61, r"$\mathcal{O}(BKD)$ Query-Centric", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1E40AF")

    arrow((8.33, 1.30), (9.22, 2.16), color="#1D4ED8", lw=1.6, rad=-0.08)

    fig.suptitle("CRME Paradigm: Tri-Evidence Verify-then-Arbitrate (TEVA)", fontsize=11.4, fontweight="bold", color="#0F172A", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"fig_paradigm_teva_vector.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_paradigm_teva_vector.png'}")


def make_sensitivity_clean_figure():
    """Compact 1-row 3-panel sensitivity figure (K_p, K_e, Temporal Decay Scale) on ICEWS14 (RTX 4090 verified)."""
    ext_dir = REPO / "results/crme_v3/extended/icews14"
    full = json.loads((REPO / "results/crme_v3/crme_v3_icews14.json").read_text(encoding="utf-8"))

    def load_mrr_h1(path):
        d = json.loads(path.read_text(encoding="utf-8"))
        return d["test"]["mrr"] * 100.0, d["test"]["hits1"] * 100.0

    full_mrr, full_h1 = full["test"]["mrr"] * 100.0, full["test"]["hits1"] * 100.0

    kp_vals = [4, 12, 24]
    kp_data = [load_mrr_h1(ext_dir / "sens_kp4.json"), (full_mrr, full_h1), load_mrr_h1(ext_dir / "sens_kp24.json")]

    ke_vals = [8, 16, 32]
    ke_data = [load_mrr_h1(ext_dir / "sens_ke8.json"), (full_mrr, full_h1), load_mrr_h1(ext_dir / "sens_ke32.json")]

    g_labels = ["Fast\n.75/.92/.98", "Default\n.85/.97/.995", "Slow\n.90/.98/.998", "Adaptive\nHorizon"]
    g_data = [
        load_mrr_h1(ext_dir / "sens_gamma_fast.json"),
        (full_mrr, full_h1),
        load_mrr_h1(ext_dir / "sens_gamma_slow.json"),
        load_mrr_h1(ext_dir / "cand_adaptive_gamma.json"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2), dpi=300)
    panels = [
        (axes[0], [str(x) for x in kp_vals], kp_data, r"(a) Pair Memory Cap $K_p$", "Default $K_p=12$", 1),
        (axes[1], [str(x) for x in ke_vals], ke_data, r"(b) Entity Profile Cap $K_e$", "Default $K_e=16$", 1),
        (axes[2], g_labels, g_data, r"(c) Multi-Scale Decay $\gamma$", "Default", 1),
    ]

    c_mrr = "#2563EB"
    c_h1 = "#EA580C"

    for ax, xlabels, data, title, _, def_idx in panels:
        xs = np.arange(len(xlabels))
        mrrs = [d[0] for d in data]
        h1s = [d[1] for d in data]

        ax.axvspan(def_idx - 0.22, def_idx + 0.22, color="#EFF6FF", zorder=0)
        l1 = ax.plot(xs, mrrs, "-o", color=c_mrr, lw=2.0, ms=6.2, label="Raw MRR (%)", zorder=4)
        for x, y in zip(xs, mrrs):
            ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8.0, fontweight="bold", color="#1E3A8A")

        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=8.2)
        ax.set_xlim(-0.38, len(xs) - 1 + 0.38)
        ax.set_ylim(53.4, 55.6)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8, color="#0F172A")
        ax.grid(axis="y", ls="--", alpha=0.4, color="#94A3B8")
        ax.spines["top"].set_visible(False)

        ax2 = ax.twinx()
        l2 = ax2.plot(xs, h1s, "--s", color=c_h1, lw=1.7, ms=5.5, label="Raw Hits@1 (%)", zorder=3)
        for x, y in zip(xs, h1s):
            ax2.annotate(f"{y:.2f}", (x, y), xytext=(0, -13), textcoords="offset points",
                         ha="center", fontsize=7.8, color="#9A3412")
        ax2.set_ylim(39.0, 42.2)
        ax2.spines["top"].set_visible(False)

        if ax is axes[0]:
            ax.set_ylabel("Raw MRR (%)", fontsize=8.8, fontweight="bold", color=c_mrr)
        if ax is axes[2]:
            ax2.set_ylabel("Raw Hits@1 (%)", fontsize=8.8, fontweight="bold", color=c_h1)
        else:
            ax2.set_yticklabels([])
            ax2.tick_params(axis="y", length=0)

        ax.tick_params(axis="y", colors=c_mrr, labelsize=8.0)
        ax2.tick_params(axis="y", colors=c_h1, labelsize=8.0)

    # Single unified legend
    handles = [
        plt.Line2D([], [], color=c_mrr, marker="o", lw=2.0, ms=6, label="Raw MRR (%) — Left Axis"),
        plt.Line2D([], [], color=c_h1, marker="s", lw=1.7, ls="--", ms=5.5, label="Raw Hits@1 (%) — Right Axis"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"fig5_sensitivity_clean.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig5_sensitivity_clean.png'}")


if __name__ == "__main__":
    make_paradigm_scm_figure()
    make_sensitivity_clean_figure()
