"""Generate publication-grade vector diagrams (PDF, SVG, 300-DPI PNG) for CRME:
1. fig0_motivation: Strictly causal motivation diagram grounded in real ICEWS14 statistics & cases
2. fig_arch_crme: Overall CRME architecture diagram
3. fig5_case_study_attribution: Quantitative attribution chart for the 3 ICEWS14 case studies
"""
import json
import os
import sys
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "crme_v3" / "figures"
os.makedirs(OUT_DIR, exist_ok=True)


def save_multi(fig, stem, also_svg=True):
    for ext in (["png", "pdf", "svg"] if also_svg else ["png", "pdf"]):
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def draw_box(ax, x, y, w, h, title="", body="", fc="#FFFFFF", ec="#334155",
             lw=1.3, title_color="#0F172A", body_color="#334155",
             title_size=9.5, body_size=8.0, radius=0.018, header_h=0.0, header_fc=None,
             zorder=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(box)
    if header_h > 0 and header_fc:
        hdr = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle=f"round,pad=0.0,rounding_size={radius}",
            facecolor=header_fc, edgecolor=ec, linewidth=lw, zorder=zorder + 0.5
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)
        if body:
            ax.text(x + w / 2, y + (h - header_h) / 2, body, ha="center", va="center",
                    fontsize=body_size, color=body_color, linespacing=1.3, zorder=zorder + 1)
    else:
        if title and body:
            ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                    fontsize=body_size, color=body_color, linespacing=1.25, zorder=zorder + 1)
        elif title:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, linespacing=1.2, zorder=zorder + 1)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.4, style="-|>", rad=0.0, ls="-", zorder=5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=12,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(arr)


def build_motivation_figure():
    fig, ax = plt.subplots(figsize=(14.2, 6.0))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 0.52)
    ax.axis("off")

    # Top Title Banner
    ax.text(0.50, 0.495, "Motivation: Short-Horizon Blindness & Entity-ID Dependence vs. CRME Strictly Causal Multi-Scale Reasoning",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0F172A")

    # ================= LEFT PANEL: Limitations of Prior Methods =================
    draw_box(ax, 0.015, 0.02, 0.465, 0.445,
             title="(a) Shared Bottlenecks of Short-Window & Local-Path TKG Methods",
             fc="#FFFBFB", ec="#FCA5A5", lw=1.4, header_h=0.045, header_fc="#FEE2E2",
             title_color="#991B1B", title_size=9.1, radius=0.012, zorder=1)

    # Timeline in Left Panel
    ax.plot([0.04, 0.45], [0.32, 0.32], color="#94A3B8", lw=1.8, zorder=2)
    ts_x = [0.07, 0.14, 0.24, 0.31, 0.37, 0.43]
    ts_l = ["Nov 26\n($t_q{-}16$)", "Nov 29\n($t_q{-}13$)", "...", "Dec 9\n($t_q{-}3$)", "Dec 11\n($t_q{-}1$)", "Dec 12\n($t_q$)"]
    for xi, li in zip(ts_x, ts_l):
        if li != "...":
            ax.scatter([xi], [0.32], s=32, color="#64748B" if xi < 0.40 else "#DC2626", zorder=4)
        ax.text(xi, 0.292, li, ha="center", va="top", fontsize=7.6, color="#334155")

    # Grayed-out long-range history (ignored by L=3)
    draw_box(ax, 0.032, 0.345, 0.225, 0.062,
             title="Long-Range History (Ignored!)",
             body="France $\\rightarrow$ Iraq: Employ aerial weapons",
             fc="#F1F5F9", ec="#94A3B8", lw=1.0, title_color="#64748B", body_color="#64748B",
             title_size=7.6, body_size=7.0, radius=0.008)

    # Dashed red short window L=3
    short_box = FancyBboxPatch((0.285, 0.338), 0.115, 0.076, boxstyle="round,pad=0,rounding_size=0.008",
                               fc="#FEF2F2", ec="#DC2626", lw=1.5, ls="--", zorder=3)
    ax.add_patch(short_box)
    ax.text(0.3425, 0.392, "Short Window L=3", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#B91C1C", zorder=4)
    ax.text(0.3425, 0.360, "NO H-T Path!\n(Broken Link)", ha="center", va="center", fontsize=7.5, color="#DC2626", fontweight="bold", zorder=4)

    # Query node
    draw_box(ax, 0.408, 0.338, 0.060, 0.076,
             title="Query", body="France\n? $\\downarrow$\nIraq",
             fc="#FEF3C7", ec="#D97706", lw=1.2, title_color="#92400E", body_color="#78350F",
             title_size=7.6, body_size=7.1, radius=0.008)

    # Three Empirical Failure Callouts
    draw_box(ax, 0.035, 0.165, 0.425, 0.075,
             title="Bottleneck 1: Short-Window & Local-Path Blindness",
             body="60.4% of ICEWS14 test queries lack connecting paths within L=3.\nShort-window TKG models default to generic diplomatic priors (missing Aerial Weapons).",
             fc="#FFFFFF", ec="#F87171", lw=1.1, title_color="#B91C1C", body_color="#334155",
             title_size=8.2, body_size=7.3, radius=0.008)

    draw_box(ax, 0.035, 0.098, 0.425, 0.056,
             title="Bottleneck 2: Unweighted Local Multi-Path Noise",
             body="Heuristic length/uniform aggregation cannot down-weight noisy local detours.",
             fc="#FFFFFF", ec="#FBBF24", lw=1.1, title_color="#B45309", body_color="#334155",
             title_size=8.2, body_size=7.4, radius=0.008)

    draw_box(ax, 0.035, 0.032, 0.425, 0.056,
             title="Bottleneck 3: Entity-ID Fragility & Zero-Feedback Collapse",
             body="42.9% of WIKI queries have unseen entities; short-window encoders collapse at multi-step.",
             fc="#FFFFFF", ec="#94A3B8", lw=1.1, title_color="#475569", body_color="#334155",
             title_size=8.2, body_size=6.9, radius=0.008)

    # ================= RIGHT PANEL: CRME Solution =================
    draw_box(ax, 0.505, 0.02, 0.480, 0.445,
             title="(b) CRME: Strictly Causal ($t' < t_q$) & Purely Inductive Fusion",
             fc="#F8FAFC", ec="#3B82F6", lw=1.4, header_h=0.045, header_fc="#DBEAFE",
             title_color="#1E3A8A", title_size=9.2, radius=0.012, zorder=1)

    # Causal barrier
    ax.plot([0.855, 0.855], [0.278, 0.414], color="#0F766E", lw=2.0, ls="--", zorder=5)
    ax.text(0.855, 0.273, "Strict Causal Barrier ($t' < t_q$)", ha="center", va="top",
            fontsize=7.1, fontweight="bold", color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.16", fc="#ECFDF5", ec="#10B981", lw=0.7), zorder=6)

    # Timeline in Right Panel
    ax.plot([0.525, 0.960], [0.338, 0.338], color="#0EA5E9", lw=1.8, zorder=2)
    r_tx = [0.555, 0.640, 0.740, 0.810, 0.915]
    r_tl = ["Nov 26\n($t_q{-}16$)", "Nov 29\n($t_q{-}13$)", "Long-Range\nPair & Role", "Dec 9-11\n(L=3)", "Dec 12\n($t_q$)"]
    for xi, li in zip(r_tx, r_tl):
        ax.scatter([xi], [0.338], s=32, color="#0284C7" if xi < 0.85 else "#059669", zorder=4)
        ax.text(xi, 0.323, li, ha="center", va="top", fontsize=7.1, color="#1E293B")

    # Highlighted multi-scale memory arc
    draw_box(ax, 0.525, 0.352, 0.235, 0.056,
             title="Causal Pair Memory (60 events, 3 scales)",
             body="Recalls Employ aerial weapons ($\\Delta t=13, 16$ d)",
             fc="#FEF3C7", ec="#D97706", lw=1.2, title_color="#92400E", body_color="#78350F",
             title_size=7.7, body_size=7.2, radius=0.008)
    draw_box(ax, 0.770, 0.352, 0.075, 0.056,
             title="L=3 Paths", body="Stage-1\nConf.",
             fc="#E0F2FE", ec="#0284C7", lw=1.1, title_color="#0369A1", body_color="#0C4A6E",
             title_size=7.4, body_size=7.0, radius=0.008)
    draw_box(ax, 0.870, 0.352, 0.095, 0.056,
             title="Query $t_q$", body="France $\\rightarrow$ Iraq\nGold: Aerial",
             fc="#DCFCE7", ec="#059669", lw=1.3, title_color="#065F46", body_color="#064E3B",
             title_size=7.6, body_size=7.1, radius=0.008)

    # Three CRME Pillars feeding into Gate
    draw_box(ax, 0.525, 0.155, 0.135, 0.088,
             title="1. Short-Range\nConfidence Paths",
             body="Controlled RW\n+ Counterfactual\nPath Conf. ($\\beta_k$)",
             fc="#EFF6FF", ec="#2563EB", lw=1.1, title_color="#1D4ED8", body_color="#1E3A8A",
             title_size=7.6, body_size=7.0, radius=0.008)
    draw_box(ax, 0.675, 0.155, 0.145, 0.088,
             title="2. Multi-Scale\nCausal Pair Mem.",
             body="READ-BEFORE-WRITE\n$K_p{=}12$, 3 $\\gamma$ scales\n+ Persist./Recip.",
             fc="#FFFBEB", ec="#D97706", lw=1.1, title_color="#B45309", body_color="#78350F",
             title_size=7.6, body_size=7.0, radius=0.008)
    draw_box(ax, 0.835, 0.155, 0.135, 0.088,
             title="3. Inductive\nEntity Profiles",
             body="Zero Entity IDs!\n$K_e{=}16$ Role CSR\n+ Head-Tail Inter.",
             fc="#ECFDF5", ec="#059669", lw=1.1, title_color="#047857", body_color="#064E3B",
             title_size=7.6, body_size=7.0, radius=0.008)

    # Arrows down to Stage-2 Arbitration
    draw_arrow(ax, 0.592, 0.155, 0.690, 0.120, color="#2563EB", lw=1.3)
    draw_arrow(ax, 0.747, 0.155, 0.747, 0.120, color="#D97706", lw=1.3)
    draw_arrow(ax, 0.902, 0.155, 0.805, 0.120, color="#059669", lw=1.3)

    # Stage-2 Arbitration & Verified Outcome Banner
    draw_box(ax, 0.525, 0.032, 0.445, 0.086,
             title="Stage-2 Evidence-Reliability 5-Way Gate + Persistence Residual",
             body="Case 1 (France->Iraq): pair=34.4%, rec=+4.35 -> CRME Rank 1 (p=0.3599, vs. RME #46)\nCase 3 (UK Mil.->Unseen Rebel): h_role=69.5%, inter=12.1% -> CRME Rank 1 (vs. RME #12)",
             fc="#DCFCE7", ec="#16A34A", lw=1.4, title_color="#14532D", body_color="#166534",
             title_size=8.3, body_size=7.4, radius=0.009)

    save_multi(fig, "fig0_motivation", also_svg=True)


def build_architecture_figure():
    fig, ax = plt.subplots(figsize=(15.0, 6.4))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 0.56)
    ax.axis("off")

    ax.text(0.50, 0.538, "Overall Architecture of CRME (Strictly Causal t' < t_q & Purely Inductive — Zero Entity-ID Embedding Table)",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A")

    # ---------------- ZONE 1: Input & Strict Causal Boundary ----------------
    draw_box(ax, 0.012, 0.03, 0.145, 0.48,
             title="Causal Input ($t' < t_q$)",
             fc="#F8FAFC", ec="#64748B", lw=1.3, header_h=0.042, header_fc="#E2E8F0",
             title_color="#0F172A", title_size=8.8, radius=0.010, zorder=1)

    draw_box(ax, 0.024, 0.345, 0.121, 0.105,
             title="Historical TKGs",
             body="$\\mathcal{G}_0, \\dots, \\mathcal{G}_{t_q-1}$\n(Train+Valid only\nin Frozen Multi-Step)",
             fc="#FFFFFF", ec="#475569", lw=1.1, title_size=8.0, body_size=7.2, radius=0.008)

    draw_box(ax, 0.024, 0.215, 0.121, 0.095,
             title="Target Query",
             body="$(e_s, ?, e_o, t_q)$\nForward query over\n$2|\\mathcal{R}|$ rel. space",
             fc="#FEF3C7", ec="#D97706", lw=1.2, title_color="#92400E", body_color="#78350F",
             title_size=8.0, body_size=7.3, radius=0.008)

    draw_box(ax, 0.024, 0.055, 0.121, 0.125,
             title="Shared Relation\nEmbedding Table",
             body="$\\mathbf{R} \\in \\mathbb{R}^{2|\\mathcal{R}| \\times d}$\nZero Entity ID Table!\nParams: $O(|\\mathcal{R}|d)$",
             fc="#ECFDF5", ec="#059669", lw=1.2, title_color="#065F46", body_color="#064E3B",
             title_size=7.9, body_size=7.2, radius=0.008)

    # Dashed causal barrier line
    ax.plot([0.172, 0.172], [0.03, 0.51], color="#0F766E", lw=1.8, ls="--", zorder=4)
    ax.text(0.172, 0.012, "Causal Barrier ($t'<t_q$)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#0F766E")

    # ---------------- ZONE 2: Three Parallel Multi-Scale Branches ----------------
    # Branch 1 (Top): Short-Range H-T Path Encoder + Stage-1 Confidence
    draw_box(ax, 0.190, 0.358, 0.435, 0.152,
             title="Branch 1: Short-Range H-T Paths & Stage-1 Confidence ($L=3$)",
             fc="#EFF6FF", ec="#2563EB", lw=1.3, header_h=0.034, header_fc="#DBEAFE",
             title_color="#1E3A8A", title_size=7.9, radius=0.010, zorder=1)

    draw_box(ax, 0.202, 0.372, 0.122, 0.092,
             title="Controlled RW\n(Rules R1–R10)",
             body="No backtrack/ping-pong\nDeterministic hash\nSHA-256 v3 cache",
             fc="#FFFFFF", ec="#3B82F6", lw=1.0, title_size=7.6, body_size=6.8, radius=0.007)
    draw_box(ax, 0.342, 0.372, 0.125, 0.092,
             title="Path Sequence\nEncoder",
             body="Causal Dilated TCN\n+ Masked Self-Attn\n+ Time Decay $\\lambda^{\\Delta t}$",
             fc="#FFFFFF", ec="#3B82F6", lw=1.0, title_size=7.6, body_size=6.8, radius=0.007)
    draw_box(ax, 0.485, 0.372, 0.128, 0.092,
             title="Stage-1 Conf.\nHead ($\\mathcal{L}_{\\mathrm{conf}}$)",
             body="Prior-guided Softmax $\\beta_k$\nCounterfactual BCE\n(grad-isolated) $\\rightarrow \\mathbf{h}_{ht}$",
             fc="#DBEAFE", ec="#1D4ED8", lw=1.1, title_color="#1E3A8A", title_size=7.6, body_size=6.8, radius=0.007)
    draw_arrow(ax, 0.324, 0.418, 0.342, 0.418, color="#2563EB", lw=1.3)
    draw_arrow(ax, 0.467, 0.418, 0.485, 0.418, color="#2563EB", lw=1.3)

    # Branch 2 (Middle): Strictly Causal Multi-Scale Pair History
    draw_box(ax, 0.190, 0.194, 0.435, 0.146,
             title="Branch 2: Multi-Scale Causal Pair Memory & Persistence/Reciprocity",
             fc="#FFFBEB", ec="#D97706", lw=1.3, header_h=0.034, header_fc="#FEF3C7",
             title_color="#92400E", title_size=7.9, radius=0.010, zorder=1)

    draw_box(ax, 0.202, 0.208, 0.130, 0.088,
             title="READ-BEFORE-WRITE\nChronological Scan",
             body="Single pass $t=0{\\dots}T{-}1$\nTop-$K_p{=}12$ pair rels\n$\\gamma \\in \\{0.85, 0.97, 0.995\\}$",
             fc="#FFFFFF", ec="#F59E0B", lw=1.0, title_size=7.5, body_size=6.8, radius=0.007)
    draw_box(ax, 0.350, 0.208, 0.120, 0.088,
             title="Scale-Aware\nPair Encoder",
             body="2-head scale attention\n(recent + long-term)\n$\\rightarrow \\mathbf{h}_{\\mathrm{pair}}$",
             fc="#FFFFFF", ec="#F59E0B", lw=1.0, title_size=7.5, body_size=6.8, radius=0.007)
    draw_box(ax, 0.488, 0.208, 0.125, 0.088,
             title="Persistence &\nReciprocity Head",
             body="Direct + inverse rel.\nrecurrence residual\n$\\rightarrow \\mathbf{s}_{\\mathrm{rec}} \\in \\mathbb{R}^{2|\\mathcal{R}|}$",
             fc="#FEF3C7", ec="#B45309", lw=1.1, title_color="#92400E", title_size=7.5, body_size=6.8, radius=0.007)
    draw_arrow(ax, 0.332, 0.252, 0.350, 0.252, color="#D97706", lw=1.3)
    draw_arrow(ax, 0.470, 0.252, 0.488, 0.252, color="#D97706", lw=1.3)

    # Branch 3 (Bottom): Purely Inductive Multi-Scale Entity Role Profile + Interaction
    draw_box(ax, 0.190, 0.030, 0.435, 0.146,
             title="Branch 3: Inductive Multi-Scale Entity Role Profiles & Interaction",
             fc="#ECFDF5", ec="#059669", lw=1.3, header_h=0.034, header_fc="#D1FAE5",
             title_color="#065F46", title_size=7.9, radius=0.010, zorder=1)

    draw_box(ax, 0.202, 0.044, 0.130, 0.088,
             title="Multi-Scale Entity\nRole CSR ($K_e{=}16$)",
             body="Medium $\\gamma{=}0.95$\nSlow $\\gamma{=}0.995$\nGPU EmbeddingBag",
             fc="#FFFFFF", ec="#10B981", lw=1.0, title_size=7.5, body_size=6.8, radius=0.007)
    draw_box(ax, 0.350, 0.044, 0.120, 0.088,
             title="Gated Short-Long\nRole Blend",
             body="Blend $L{=}3$ shared\nwith long CSR profiles\n$\\rightarrow \\tilde{\\mathbf{h}}_h, \\tilde{\\mathbf{h}}_t$",
             fc="#FFFFFF", ec="#10B981", lw=1.0, title_size=7.5, body_size=6.8, radius=0.007)
    draw_box(ax, 0.488, 0.044, 0.125, 0.088,
             title="Head-Tail Role\nInteraction MLP",
             body="$[\\tilde{\\mathbf{h}}_h \\odot \\tilde{\\mathbf{h}}_t \\,\\|\\, |\\tilde{\\mathbf{h}}_h - \\tilde{\\mathbf{h}}_t|]$\nCompatibility\n$\\rightarrow \\mathbf{h}_{\\mathrm{inter}}$",
             fc="#D1FAE5", ec="#047857", lw=1.1, title_color="#065F46", title_size=7.5, body_size=6.8, radius=0.007)
    draw_arrow(ax, 0.332, 0.088, 0.350, 0.088, color="#059669", lw=1.3)
    draw_arrow(ax, 0.470, 0.088, 0.488, 0.088, color="#059669", lw=1.3)

    # Arrows from Zone 1 across causal barrier to Zone 2
    draw_arrow(ax, 0.157, 0.418, 0.190, 0.418, color="#475569", lw=1.4)
    draw_arrow(ax, 0.157, 0.252, 0.190, 0.252, color="#475569", lw=1.4)
    draw_arrow(ax, 0.157, 0.088, 0.190, 0.088, color="#475569", lw=1.4)

    # ---------------- ZONE 3: Stage-2 Confidence-Aware Gated Fusion ----------------
    draw_box(ax, 0.650, 0.065, 0.165, 0.415,
             title="Stage-2 Gated Fusion",
             fc="#F5F3FF", ec="#7C3AED", lw=1.4, header_h=0.040, header_fc="#EDE9FE",
             title_color="#4C1D95", title_size=8.8, radius=0.010, zorder=1)

    draw_box(ax, 0.663, 0.355, 0.139, 0.070,
             title="14-d Reliability\nSummary $\\mathbf{e}_{\\mathrm{rel}}$",
             body="H-T stats (6) + Pair (4)\n+ Entity activity (4)",
             fc="#FFFFFF", ec="#8B5CF6", lw=1.0, title_color="#5B21B6", title_size=7.6, body_size=6.9, radius=0.007)

    draw_box(ax, 0.663, 0.195, 0.139, 0.132,
             title="5-Way Bottleneck\nSigmoid Gate",
             body="$g_{ht}, g_{\\mathrm{pair}}, g_h, g_t, g_{\\mathrm{inter}}$\nWeighted sum over\n5 refined streams\n+ LayerNorm $\\rightarrow \\mathbf{h}_{\\mathrm{fused}}$",
             fc="#EDE9FE", ec="#6D28D9", lw=1.2, title_color="#4C1D95", title_size=7.7, body_size=6.9, radius=0.007)

    draw_box(ax, 0.663, 0.085, 0.139, 0.082,
             title="Recurrence Gate\n$\\gamma_{\\mathrm{rec}} \\in (0, 2)$",
             body="Context-conditioned\nscaling for $\\mathbf{s}_{\\mathrm{rec}}$",
             fc="#FFFFFF", ec="#8B5CF6", lw=1.0, title_color="#5B21B6", title_size=7.6, body_size=6.9, radius=0.007)

    draw_arrow(ax, 0.732, 0.355, 0.732, 0.327, color="#7C3AED", lw=1.2)
    draw_arrow(ax, 0.732, 0.195, 0.732, 0.167, color="#7C3AED", lw=1.2)

    # Arrows from Zone 2 to Zone 3
    draw_arrow(ax, 0.625, 0.418, 0.650, 0.310, color="#2563EB", lw=1.4)
    draw_arrow(ax, 0.625, 0.270, 0.650, 0.265, color="#D97706", lw=1.4)
    draw_arrow(ax, 0.625, 0.105, 0.650, 0.220, color="#059669", lw=1.4)

    # ---------------- ZONE 4: Relational Decoder & Training Objective ----------------
    draw_box(ax, 0.840, 0.065, 0.148, 0.415,
             title="Decoding & Loss",
             fc="#F8FAFC", ec="#1E3A8A", lw=1.4, header_h=0.040, header_fc="#1E3A8A",
             title_color="#FFFFFF", title_size=8.8, radius=0.010, zorder=1)

    draw_box(ax, 0.852, 0.295, 0.124, 0.125,
             title="Score over $2|\\mathcal{R}|$",
             body="$\\mathbf{s} = \\frac{\\mathbf{h}_{\\mathrm{fused}}\\mathbf{R}^\\top}{\\sqrt{d}}$\n$+\\; \\gamma_{\\mathrm{rec}} \\cdot \\mathbf{s}_{\\mathrm{rec}}$",
             fc="#FFFFFF", ec="#1E40AF", lw=1.1, title_color="#1E3A8A", title_size=7.9, body_size=7.6, radius=0.008)

    draw_box(ax, 0.852, 0.180, 0.124, 0.088,
             title="Predicted Rel.",
             body="$\\hat{r} = \\arg\\max_{r} s_r$\nRaw & Time-Aware\nFiltered Ranking",
             fc="#DCFCE7", ec="#16A34A", lw=1.2, title_color="#14532D", body_color="#166534",
             title_size=7.8, body_size=7.0, radius=0.008)

    draw_box(ax, 0.852, 0.082, 0.124, 0.076,
             title="Joint Objective",
             body="$\\mathcal{L} = \\mathcal{L}_{\\mathrm{pred}} + \\lambda \\mathcal{L}_{\\mathrm{conf}}$\n(Aug. Neg. Filter)",
             fc="#FEF2F2", ec="#DC2626", lw=1.1, title_color="#991B1B", body_color="#7F1D1D",
             title_size=7.7, body_size=7.0, radius=0.008)

    # Arrows Zone 3 -> Zone 4
    draw_arrow(ax, 0.815, 0.265, 0.852, 0.355, color="#6D28D9", lw=1.5)
    draw_arrow(ax, 0.815, 0.125, 0.852, 0.325, color="#B45309", lw=1.3, ls="--")
    draw_arrow(ax, 0.914, 0.295, 0.914, 0.268, color="#16A34A", lw=1.4)

    save_multi(fig, "fig_arch_crme", also_svg=True)


def build_case_study_figure():
    sel = json.load(open(REPO_ROOT / "results" / "crme_v3" / "extended" / "icews14_case_studies_selected.json", encoding="utf-8"))
    cases = [
        ("Case 1: L=3 Blindness\n(France -> Iraq)\nGold: Employ aerial weapons", sel["case1_long_range_pair"]),
        ("Case 2: Multi-Path Noise\n(UAE -> Qatar)\nGold: Reduce/break dipl. rel.", sel["case2_multipath_conf_arbitration"]),
        ("Case 3: Unseen Tail\n(UK Mil. -> Unseen Rebel)\nGold: Use conv. military force", sel["case3_unseen_inductive_role"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Stacked horizontal bar of effective gated branch norm shares
    y = np.arange(len(cases))[::-1]
    branches = [
        ("ht", "Short-Range H-T ($L=3$)", "#2563EB"),
        ("pair", "Long-Range Pair Memory", "#F59E0B"),
        ("h", "Head Role Profile", "#059669"),
        ("t", "Tail Role Profile", "#14B8A6"),
        ("inter", "Role Interaction", "#8B5CF6"),
    ]
    left = np.zeros(len(cases))
    for key, lbl, col in branches:
        vals = np.array([c[1]["effective_branch_share_pct"][key] for c in cases])
        bars = ax1.barh(y, vals, left=left, height=0.52, color=col, label=lbl, edgecolor="white", linewidth=0.8)
        for yi, v, l0 in zip(y, vals, left):
            if v >= 11.0:
                ax1.text(l0 + v / 2, yi, f"{v:.1f}%", ha="center", va="center",
                         color="white", fontsize=8.3, fontweight="bold")
        left += vals

    for yi, (_, it) in zip(y, cases):
        rec = it["recur_residual_on_gold"]
        rec_txt = f"  $\\Delta s_{{\\mathrm{{rec}}}}={rec:+.2f}$" if rec > 0 else "  $\\Delta s_{\\mathrm{rec}}=0$"
        ax1.text(101.0, yi, rec_txt, ha="left", va="center", fontsize=8.4,
                 color="#B45309" if rec > 0 else "#64748B", fontweight="bold" if rec > 0 else "normal")

    ax1.set_yticks(y)
    ax1.set_yticklabels([c[0] for c in cases], fontsize=8.8)
    ax1.set_xlim(0, 124)
    ax1.set_xlabel("Effective Stage-2 Gated Contribution Share (%)  &  Recurrence Residual")
    ax1.set_title("(a) Adaptive Multi-Source Attribution Across Evidence Regimes", pad=10, fontsize=10.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.45, -0.34), ncol=3, frameon=True, fontsize=8.2)

    # Right: RME vs CRME Gold Probability & Rank Jump
    p_rme = [c[1]["rme"]["gold_prob"] for c in cases]
    p_crme = [c[1]["crme"]["gold_prob"] for c in cases]
    r_rme = [int(c[1]["rme"]["rank"]) for c in cases]
    r_crme = [int(c[1]["crme"]["rank"]) for c in cases]

    h = 0.30
    ax2.barh(y + h / 2, p_rme, height=h, color="#3B82F6", label="RME (Same-Corpus)")
    ax2.barh(y - h / 2, p_crme, height=h, color="#DC2626", label="CRME (Ours)")
    for yi, pr, pc, rr, rc in zip(y, p_rme, p_crme, r_rme, r_crme):
        ax2.text(pr + 0.012, yi + h / 2, f"p={pr:.4f} (Rank #{rr})", va="center", ha="left", fontsize=8.2, color="#1D4ED8")
        ax2.text(pc + 0.012, yi - h / 2, f"p={pc:.4f} (Rank #{rc})", va="center", ha="left", fontsize=8.3, color="#B91C1C", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(["Case 1", "Case 2", "Case 3"], fontsize=9.0)
    ax2.set_xlim(0, 0.72)
    ax2.set_xlabel("Softmax Probability Assigned to Ground-Truth Relation")
    ax2.set_title("(b) Ground-Truth Confidence & Rank Improvement", pad=10, fontsize=10.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.4)

    fig.tight_layout()
    save_multi(fig, "fig5_case_study_attribution", also_svg=False)


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Generate CRME paper diagrams")
    parser.add_argument("--output_dir", default=str(REPO_ROOT / "results" / "crme_v3" / "figures"))
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    OUT_DIR = Path(args.output_dir).expanduser().resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_motivation_figure()
    build_architecture_figure()
    build_case_study_figure()
    print("Generated vector Motivation, Architecture, and Case Study figures in", OUT_DIR)


if __name__ == "__main__":
    main()
