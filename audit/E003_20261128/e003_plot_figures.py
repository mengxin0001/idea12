#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Idea12 E003 论文级 300-DPI 汇总与消融图表绘制脚本（e003_plot_figures.py）
生成 4 张高质量图表：
- Fig1_E003A_Ablation_and_Prefix_Curves.png
- Fig2_E003B_ShortWave_Sparse_Drop.png
- Fig3_E003C_Frozen_Hotspots_Generalization.png
- Fig4_E003D_3D_CrossHeight_and_Deployment.png
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "experiment/E003_持久世界信道场跨热点跨高度迁移与服务价值协同优化_20261125"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_fig1_e003a() -> None:
    with open(os.path.join(OUT_DIR, "E003A_summary.json"), "r", encoding="utf-8") as f:
        d = json.load(f)
    sm = d["summary"]
    ms_all = float(np.mean([x["all_cov"] for x in d["oracles"]["MoveStay"]])) * 100.0
    dp_all = float(np.mean([x["all_cov"] for x in d["oracles"]["ConstrainedDP"]])) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)

    # Panel A: Main comparison bar chart
    order = [
        ("B2_CoarseStatic", "B2 Coarse"),
        ("B3_Reactive", "B3 Reactive\n(Fair M=15)"),
        ("B1_StatModel", "B1 StatModel"),
        ("M_DirectObs_V4", "DirectObs"),
        ("M_SpatialOnly_V4", "SpatialOnly"),
        ("A0_Reset_V3Legacy", "Reset V3\n(Legacy)"),
        ("A1_Persist_E002Legacy", "Persist\n(E002)"),
        ("M_VoxelSpatial_Reset_V4", "VoxelReset\n(V4)"),
        ("Proposed_E003", "Proposed\nE003"),
    ]
    labels = [x[1] for x in order]
    vals_all = [sm[x[0]]["all_cov"] * 100.0 for x in order]
    vals_w23 = [sm[x[0]]["w23_cov"] * 100.0 for x in order]
    x = np.arange(len(order))
    w = 0.38
    axes[0].bar(x - w / 2, vals_all, w, label="All 360s", color="#3b82f6", alpha=0.88)
    axes[0].bar(x + w / 2, vals_w23, w, label="Wave 2&3", color="#f97316", alpha=0.88)
    axes[0].axhline(ms_all, color="#16a34a", linestyle="--", linewidth=1.2, label=f"Oracle MoveStay ({ms_all:.1f}%)")
    axes[0].axhline(dp_all, color="#0f766e", linestyle=":", linewidth=1.2, label=f"Oracle ConstrainedDP ({dp_all:.1f}%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    axes[0].set_ylabel("User-Time Coverage (%)")
    axes[0].set_title("(a) E003-A 30-Run Paired Coverage (Native Midpoint)")
    axes[0].set_ylim(25, 72)
    axes[0].legend(loc="lower right", fontsize=7.5)

    # Panel B: Wave 2&3 prefix curves (10s, 16s, 20s, 30s, 60s, 120s)
    t_pts = [10, 16, 20, 30, 60, 120]
    t_keys = ["w23_p10", "w23_p16", "w23_p20", "w23_p30", "w23_p60", "w23_cov"]
    curves = [
        ("A1_Persist_E002Legacy", "Persist E002 Legacy", "#94a3b8", "--", "o"),
        ("A3_Persist_OnlyUncFix_V3", "Persist + CalibUnc (V3)", "#10b981", "-", "s"),
        ("M_VoxelSpatial_Reset_V4", "VoxelReset (V4)", "#f59e0b", "-.", "^"),
        ("Proposed_E003", "Proposed E003 (V4)", "#2563eb", "-", "D"),
        ("M_SpatialOnly_V4", "SpatialOnly (V4)", "#a855f7", ":", "v"),
    ]
    for k, lbl, col, ls, mk in curves:
        ys = [sm[k][tk] * 100.0 for tk in t_keys]
        axes[1].plot(t_pts, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=1.8, markersize=5)
    axes[1].set_xlabel("Elapsed Time in New Wave (s)")
    axes[1].set_ylabel("Cumulative Wave 2&3 Coverage (%)")
    axes[1].set_title("(b) Cold-Start Prefix Recovery After Wave Switch")
    axes[1].set_ylim(32, 55)
    axes[1].legend(loc="lower right", fontsize=7.8)

    # Panel C: Pareto Frontier (Coverage vs Travel Distance)
    pareto_list = [
        ("B2_CoarseStatic", "B2 Coarse", "#64748b", "s"),
        ("B3_Reactive", "B3 Reactive", "#ef4444", "x"),
        ("M_DirectObs_V4", "DirectObs", "#f59e0b", "^"),
        ("M_SpatialOnly_V4", "SpatialOnly", "#a855f7", "v"),
        ("A0_Reset_V3Legacy", "Reset V3", "#06b6d4", "P"),
        ("A3_Persist_OnlyUncFix_V3", "Persist+Unc V3", "#10b981", "p"),
        ("M_VoxelSpatial_Reset_V4", "Reset V4", "#f97316", "o"),
        ("Proposed_E003", "Proposed E003", "#2563eb", "D"),
    ]
    for k, lbl, col, mk in pareto_list:
        dx = sm[k]["travel_m"]
        dy = sm[k]["all_cov"] * 100.0
        axes[2].scatter(dx, dy, color=col, marker=mk, s=75, label=lbl, zorder=4)
        axes[2].annotate(lbl, (dx, dy), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    axes[2].set_xlabel("Total 3-Wave Travel Distance (m)")
    axes[2].set_ylabel("All-Wave Coverage (%)")
    axes[2].set_title("(c) Service Coverage vs. Mobility Cost Pareto")
    axes[2].set_xlim(300, 3050)
    axes[2].set_ylim(30, 58)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "Fig1_E003A_Ablation_and_Prefix_Curves.png"), dpi=300)
    plt.close(fig)


def plot_fig2_e003b() -> None:
    with open(os.path.join(OUT_DIR, "E003B_summary.json"), "r", encoding="utf-8") as f:
        d = json.load(f)["conditions"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=300)
    methods = [
        ("B2_CoarseStatic", "B2 Coarse", "#64748b", "--", "s"),
        ("B3_Reactive", "B3 Reactive", "#ef4444", ":", "x"),
        ("M_SpatialOnly_V4", "SpatialOnly", "#a855f7", "-.", "v"),
        ("M_VoxelSpatial_Reset_V4", "VoxelReset", "#f97316", "-", "^"),
        ("Proposed_E003", "Proposed E003", "#2563eb", "-", "D"),
    ]

    # Panel A: Wave Duration
    w_conds = ["W20s_15u_drop0", "W40s_15u_drop0", "W60s_15u_drop0", "W120s_15u_drop0"]
    xs = [20, 40, 60, 120]
    for mk_id, lbl, col, ls, mk in methods:
        ys = [d[c]["policies"][mk_id]["all_cov"] * 100.0 for c in w_conds]
        axes[0].plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=1.8)
    axes[0].set_xlabel("Wave Duration (s)")
    axes[0].set_ylabel("All-Wave Coverage (%)")
    axes[0].set_title("(a) Wave Duration Sensitivity (15 users/step)")
    axes[0].set_xticks(xs)
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel B: Feedback Sparsity (40s wave)
    s_conds = ["W40s_2u_drop0", "W40s_4u_drop0", "W40s_8u_drop0", "W40s_15u_drop0"]
    xs2 = [2, 4, 8, 15]
    for mk_id, lbl, col, ls, mk in methods:
        ys = [d[c]["policies"][mk_id]["all_cov"] * 100.0 for c in s_conds]
        axes[1].plot(xs2, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=1.8)
    axes[1].set_xlabel("Reporting Users per 2s Step (Fixed M=15)")
    axes[1].set_ylabel("All-Wave Coverage (%)")
    axes[1].set_title("(b) Feedback Sparsity Sensitivity (40s Wave)")
    axes[1].set_xticks(xs2)
    axes[1].legend(loc="lower right", fontsize=8)

    # Panel C: Packet Drop Rate (40s, 4u)
    p_conds = ["W40s_4u_drop0", "W40s_4u_drop20", "W40s_4u_drop40"]
    xs3 = [0, 20, 40]
    for mk_id, lbl, col, ls, mk in methods:
        ys = [d[c]["policies"][mk_id]["all_cov"] * 100.0 for c in p_conds]
        axes[2].plot(xs3, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=1.8)
    axes[2].set_xlabel("Report Packet Drop Rate (%)")
    axes[2].set_ylabel("All-Wave Coverage (%)")
    axes[2].set_title("(c) Packet Drop Robustness (40s Wave, 4u/step)")
    axes[2].set_xticks(xs3)
    axes[2].legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "Fig2_E003B_ShortWave_Sparse_Drop.png"), dpi=300)
    plt.close(fig)


def plot_fig3_e003c() -> None:
    with open(os.path.join(OUT_DIR, "E003C_summary.json"), "r", encoding="utf-8") as f:
        d = json.load(f)["protocols"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)
    order = [
        ("B2_CoarseStatic", "B2 Coarse"),
        ("B3_Reactive", "B3 Reactive"),
        ("M_DirectObs_V4", "DirectObs"),
        ("M_SpatialOnly_V4", "SpatialOnly"),
        ("M_VoxelSpatial_Reset_V4", "VoxelReset"),
        ("Proposed_E003", "Proposed\nE003"),
    ]
    for idx, (pkey, title) in enumerate([
        ("C1_DevToHotspot_60s_4u", "(a) C1: Dev -> Unseen Hotspots (60s, Sparse 4u/step)"),
        ("C2_DevToHotspot_60s_15u", "(b) C2: Dev -> Unseen Hotspots (60s, Dense 15u/step)"),
    ]):
        pd = d[pkey]["policies"]
        orac = d[pkey]["oracles"]
        x = np.arange(len(order))
        w = 0.36
        all_v = [pd[k]["all_cov"] * 100.0 for k, _ in order]
        w23_v = [pd[k]["w23_cov"] * 100.0 for k, _ in order]
        axes[idx].bar(x - w / 2, all_v, w, label="All 3 Waves", color="#3b82f6", alpha=0.88)
        axes[idx].bar(x + w / 2, w23_v, w, label="Unseen Hotspots (W2&3)", color="#10b981", alpha=0.88)
        axes[idx].axhline(orac["movestay_all"] * 100.0, color="#0f766e", linestyle="--", linewidth=1.2,
                          label=f"Oracle MoveStay All ({orac['movestay_all']*100:.1f}%)")
        axes[idx].axhline(orac["movestay_w23"] * 100.0, color="#15803d", linestyle=":", linewidth=1.2,
                          label=f"Oracle MoveStay W2&3 ({orac['movestay_w23']*100:.1f}%)")
        axes[idx].set_xticks(x)
        axes[idx].set_xticklabels([lbl for _, lbl in order], fontsize=8.5)
        axes[idx].set_ylabel("User-Time Coverage (%)")
        axes[idx].set_title(title)
        axes[idx].set_ylim(35, 78)
        axes[idx].legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "Fig3_E003C_Frozen_Hotspots_Generalization.png"), dpi=300)
    plt.close(fig)


def plot_fig4_e003d() -> None:
    with open(os.path.join(OUT_DIR, "E003D_summary.json"), "r", encoding="utf-8") as f:
        d = json.load(f)
    d1 = d["stage_d1"]
    d2 = d["stage_d2"]["multiwave_180s_summary"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), dpi=300)

    # Panel A: Stage D1 Cross-Height Map Transfer (All3D Predicted-Best True Coverage vs 45m Sampling Budget)
    budgets = [15, 30, 50]
    m_list = [
        ("CoarsePrior", "Coarse Prior", "#64748b", "--", "s"),
        ("SpatialOnly_3D", "3D SpatialOnly", "#a855f7", "-.", "v"),
        ("Voxel2Layer_Legacy", "Legacy 2-Layer Voxel", "#f59e0b", ":", "^"),
        ("Voxel3D_6Layer", "3D 6-Layer Voxel (Reset)", "#10b981", "-", "o"),
        ("Voxel3D_Persist_CrossUser", "3D 6-Layer Persist (Cross-User)", "#2563eb", "-", "D"),
    ]
    for mk_id, lbl, col, ls, mk in m_list:
        ys = [d1[f"budget_{b}"][mk_id]["all3d_best"] * 100.0 for b in budgets]
        axes[0].plot(budgets, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6)
    axes[0].set_xlabel("45m-Only Sampling Budget (Nodes)")
    axes[0].set_ylabel("Predicted 3D Best-Site True Coverage (%)")
    axes[0].set_title("(a) Stage D1: 45m-Only Samples -> 30/45/60/75m 3D Generalization")
    axes[0].set_xticks(budgets)
    axes[0].set_ylim(22, 72)
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel B: Stage D2 3D Joint Horizontal+Vertical Deployment vs Fixed 45m
    order_d2 = [
        ("3D_B2_CoarseStatic", "3D B2\nCoarse"),
        ("3D_B3_Reactive", "3D B3\nReactive"),
        ("3D_SpatialOnly", "3D\nSpatial"),
        ("Fixed45m_Proposed", "Fixed-45m\nProposed"),
        ("3D_Voxel2L_Legacy", "3D 2-Layer\nLegacy"),
        ("3D_Voxel6L_Reset", "3D 6-Layer\nReset"),
        ("3D_Proposed_E003", "3D 6-Layer\nProposed"),
    ]
    x = np.arange(len(order_d2))
    covs = [d2[k]["all_cov"] * 100.0 for k, _ in order_d2]
    colors = ["#64748b", "#ef4444", "#a855f7", "#06b6d4", "#f59e0b", "#10b981", "#2563eb"]
    bars = axes[1].bar(x, covs, color=colors, alpha=0.90, width=0.58)
    for bar, (k, _) in zip(bars, order_d2):
        h = bar.get_height()
        ez = d2[k]["end_z_avg"]
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{h:.1f}%\n({ez:.0f}m)", ha="center", va="bottom", fontsize=7.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in order_d2], fontsize=8.3)
    axes[1].set_ylabel("All-Wave 3D Coverage (%)")
    axes[1].set_title("(b) Stage D2: 3D Joint Deployment (2s Horiz / 3s Vert, Avg End-Z)")
    axes[1].set_ylim(25, 65)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "Fig4_E003D_3D_CrossHeight_and_Deployment.png"), dpi=300)
    plt.close(fig)


def main() -> None:
    plot_fig1_e003a()
    plot_fig2_e003b()
    plot_fig3_e003c()
    plot_fig4_e003d()
    print("All 4 E003 300-DPI figures generated successfully!")


if __name__ == "__main__":
    main()
