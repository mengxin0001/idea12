# -*- coding: utf-8 -*-
"""Idea12 E002 论文级 300-DPI 图表生成脚本。"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/working_dir/c_2b4c441a43b557c8")
E001_DIR = ROOT / "experiment" / "E001_粗先验信道地图持续修正与空中基站部署_20261125"
E002_DIR = ROOT / "experiment" / "E002_跨波次动态用户持续CKM迁移与回传约束闭环_20261125"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def plot_fig1(e001_v2: dict, e002: dict) -> None:
    """绘制 E002 Fig1：(a) E001 V2 vs E002 V3 单波次逐布局提升；(b) 回传容量约束敏感性。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    # (a) 120s_realistic 逐布局 V2 vs V3
    seeds = ["seed_0", "seed_1", "seed_2", "Macro Avg"]
    v2_vals = [e001_v2["conditions"]["120s_realistic"]["layouts"][s]["coverage_pct"] for s in ["seed_0", "seed_1", "seed_2"]]
    v2_vals.append(e001_v2["conditions"]["120s_realistic"]["macro_avg"]["coverage_pct"])
    v3_vals = [e002["E002_A_single_wave_v3"]["120s_realistic"]["layouts"][s]["coverage_pct"] for s in ["seed_0", "seed_1", "seed_2"]]
    v3_vals.append(e002["E002_A_single_wave_v3"]["120s_realistic"]["macro_avg"]["coverage_pct"])

    x = np.arange(len(seeds))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, v2_vals, width=w, color="#66a61e", label="E001 Proposed V2 (290m)")
    b2 = axes[0].bar(x + w / 2, v3_vals, width=w, color="#1b9e77", label="E002 Proposed V3 (283m)")
    for bar, val in zip(b1, v2_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(b2, v3_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0d5c46")
    axes[0].set_title("(a) Single-Wave Upgrade: E001 V2 vs E002 V3 (120s Real., 10-seed)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seeds)
    axes[0].set_ylabel("Coverage (%)")
    axes[0].set_ylim(0, 76)
    axes[0].legend(loc="upper left")

    # (b) 回传容量约束敏感性
    bh_keys = ["Unlimited", "120Mbps", "90Mbps", "60Mbps"]
    bh_x = np.arange(len(bh_keys))
    bh_data = e002["E002_C_backhaul_sensitivity"]
    series = [
        ("B2_CoarseReinit", "B2 CoarseStatic", "#d95f02", "--", "s"),
        ("B3_Reactive_Reset", "B3 Reactive", "#7570b3", "-.", "^"),
        ("Proposed_VoxelSpatial_Persist", "Proposed V3 (Ours)", "#1b9e77", "-", "o"),
        ("Oracle_MultiWave", "Oracle (Move+Stay)", "#e7298a", ":", "D"),
    ]
    for pkey, label, col, ls, mk in series:
        ys = [bh_data[k][pkey]["coverage_pct"] for k in bh_keys]
        lw = 2.4 if pkey == "Proposed_VoxelSpatial_Persist" else 1.7
        axes[1].plot(bh_x, ys, color=col, linestyle=ls, marker=mk, linewidth=lw, label=label)
        if pkey == "Proposed_VoxelSpatial_Persist":
            for xi, yi in zip(bh_x, ys):
                axes[1].text(xi, yi + 1.4, f"{yi:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#0d5c46")
    axes[1].set_title("(b) Backhaul Capacity Sensitivity (120s Real., 5-seed)")
    axes[1].set_xticks(bh_x)
    axes[1].set_xticklabels(bh_keys)
    axes[1].set_xlabel("Single-ABS Backhaul Capacity Cap")
    axes[1].set_ylabel("Coverage (%)")
    axes[1].set_ylim(20, 74)
    axes[1].legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(E002_DIR / "Fig1_E002_V3_and_Backhaul_Sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2(e002: dict) -> None:
    """绘制 E002 Fig2：3-Wave 跨波次动态用户切换（30组闭环）热启动与闭环综合对比。"""
    mw = e002["E002_B_multiwave_360s"]["macro_avg"]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))

    # (a) Wave 2&3 零样本热启动（0条新用户测量！）
    ws_keys = ["B2_CoarseReinit", "M_SpatialOnly", "M_VoxelSpatial_Reset", "Proposed_VoxelSpatial_Persist"]
    ws_labels = ["Coarse\nPrior", "SpatialOnly\n(No X-User)", "Voxel+Spatial\n(Reset)", "Voxel+Spatial\n(Persist)"]
    rhos = [mw[k]["ws23_spearman"] for k in ws_keys]
    bests = [mw[k]["ws23_best_true_cov_pct"] for k in ws_keys]
    x = np.arange(len(ws_keys))
    ax0_r = axes[0].twinx()
    b_rho = axes[0].bar(x - 0.18, rhos, width=0.34, color="#386cb0", label="0-Shot Spearman ρ")
    b_cov = ax0_r.bar(x + 0.18, bests, width=0.34, color="#1b9e77", label="0-Shot Best Cov (%)")
    axes[0].set_title("(a) Wave 2&3 Zero-Shot Warm-Start")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ws_labels, fontsize=8)
    axes[0].set_ylabel("Spearman ρ", color="#386cb0")
    ax0_r.set_ylabel("Pred-Best True Cov (%)", color="#1b9e77")
    axes[0].set_ylim(0.25, 0.62)
    ax0_r.set_ylim(20, 52)
    ax0_r.grid(False)
    for bar, val in zip(b_rho, rhos):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", fontsize=7.5, color="#1f4e79")
    for bar, val in zip(b_cov, bests):
        ax0_r.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", fontsize=7.5, color="#0d5c46")

    # (b) 3-Wave 总覆盖率与平均速率
    p_keys = ["B2_CoarseReinit", "B3_Reactive_Reset", "M_SpatialOnly", "M_VoxelSpatial_Reset", "Proposed_VoxelSpatial_Persist", "Oracle_MultiWave"]
    p_labels = ["B2\nCoarse", "B3\nReactive", "Spatial\nOnly", "Voxel\nReset", "Voxel\nPersist", "Oracle\n3-Wave"]
    covs = [mw[k]["coverage_pct"] for k in p_keys]
    dists = [mw[k]["travel_dist_m"] for k in p_keys]
    colors = ["#d95f02", "#7570b3", "#e6ab02", "#66a61e", "#1b9e77", "#e7298a"]
    x2 = np.arange(len(p_keys))
    bars = axes[1].bar(x2, covs, color=colors, width=0.58)
    for bar, val in zip(bars, covs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", fontsize=7.8, fontweight="bold")
    axes[1].set_title("(b) 3-Wave Overall Coverage (360s, 30 runs)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(p_labels, fontsize=8)
    axes[1].set_ylabel("Coverage (%)")
    axes[1].set_ylim(0, 76)

    # (c) 3-Wave 总移动距离对比
    bars_d = axes[2].bar(x2, dists, color=colors, width=0.58)
    for bar, val in zip(bars_d, dists):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 20, f"{val:.0f}m", ha="center", fontsize=7.8)
    axes[2].set_title("(c) 3-Wave Cumulative Travel Distance")
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels(p_labels, fontsize=8)
    axes[2].set_ylabel("Travel Distance (m)")
    axes[2].set_ylim(0, 1780)

    fig.tight_layout()
    fig.savefig(E002_DIR / "Fig2_E002_MultiWave_Persistent_CKM.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    e001_v2 = json.loads((E001_DIR / "stage4_v2_and_ablation_results.json").read_text(encoding="utf-8"))
    e002 = json.loads((E002_DIR / "E002_all_results.json").read_text(encoding="utf-8"))
    plot_fig1(e001_v2, e002)
    plot_fig2(e002)
    print("E002 figures generated successfully.")


if __name__ == "__main__":
    main()
