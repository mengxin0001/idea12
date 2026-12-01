# -*- coding: utf-8 -*-
"""Idea12 E001 可视化图表生成脚本（4 张 300-DPI 论文级图表）。

生成以下 4 张图表并保存至 E001 实验目录：
1. Fig1_E001_Coverage_and_Travel_Comparison.png : 六组对照（含 V1/V2）多条件覆盖率、平均速率与移动距离对比
2. Fig2_E001_Trajectories_and_CKM_Comparison.png : 三套布局粗糙/更新/精细 CKM 覆盖热力图与实际飞行轨迹对比
3. Fig3_E001_TimeSeries_Rate_and_Outage.png      : 三套布局 120s 现实条件逐时刻覆盖率与平均速率曲线
4. Fig4_E001_Stage2_CKM_Unvisited_and_Ablation.png : 阶段二未测误差/排序演进 + 阶段四模块拆取消融图
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/working_dir/c_2b4c441a43b557c8")
ASSET_DIR = ROOT / "idea12_assets"
DATA_DIR = ASSET_DIR / "data" / "e001"
OUT_DIR = ROOT / "experiment" / "E001_粗先验信道地图持续修正与空中基站部署_20261125"

sys.path.insert(0, str(ASSET_DIR / "scripts" / "e001"))
from numpy_placement import rate_matrix
sys.path.insert(0, str(OUT_DIR))
from e001_stage1_audit import build_adjacency, load_layout
from e001_stage3_closed_loop import precompute_all_pairs_shortest, run_closed_loop_policy, solve_move_and_stay_oracle
from e001_stage4_diagnosis_and_fix import run_proposed_v2

# 统一绘图样式（使用英文字体标签确保跨平台零乱码，图注清晰）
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


def plot_fig1(v1: dict, v2: dict) -> None:
    """绘制 Fig1：多实验条件下各方法覆盖率、移动距离与 GCR 对比。"""
    conds = ["120s_ideal", "120s_realistic", "120s_sparse_8u", "300s_ideal", "300s_realistic"]
    cond_labels = ["120s\nIdeal", "120s\nRealistic\n(10-seed)", "120s\nSparse-8U\n(10-seed)", "300s\nIdeal", "300s\nRealistic\n(10-seed)"]
    methods = [
        ("B1_StatModel", "B1 StatModel", "#9aa0a6"),
        ("B2_CoarseStatic", "B2 CoarseStatic / B4", "#d95f02"),
        ("B3_Reactive", "B3 Reactive", "#7570b3"),
        ("Proposed_V1", "Proposed V1 (Init)", "#66a61e"),
        ("Proposed_V2", "Proposed V2 (Fixed)", "#1b9e77"),
        ("Oracle_MoveStay", "Oracle (Move+Stay)", "#e7298a"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(conds))
    w = 0.13

    for idx, (mkey, label, color) in enumerate(methods):
        covs, dists = [], []
        for ck in conds:
            if mkey == "Proposed_V1":
                entry = v1["conditions"][ck]["macro_avg"]["Proposed_CKM_Rolling"]
            elif mkey == "Proposed_V2":
                entry = v2["conditions"][ck]["macro_avg"]
            else:
                entry = v1["conditions"][ck]["macro_avg"][mkey]
            covs.append(entry["coverage_pct"])
            dists.append(entry["travel_dist_m"])
        offset = (idx - (len(methods) - 1) / 2.0) * w
        bars = axes[0].bar(x + offset, covs, width=w, label=label, color=color, edgecolor="white", linewidth=0.5)
        if mkey == "Proposed_V2":
            for b_i, val in zip(bars, covs):
                axes[0].text(b_i.get_x() + b_i.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0d5c46")
        axes[1].bar(x + offset, dists, width=w, label=label, color=color, edgecolor="white", linewidth=0.5)

    axes[0].set_title("(a) User-Time Rate Coverage (>= 5 Mbps, 3-Layout Avg)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cond_labels)
    axes[0].set_ylabel("Coverage (%)")
    axes[0].set_ylim(0, 82)
    axes[0].legend(loc="upper left", ncol=2, frameon=True)

    axes[1].set_title("(b) Cumulative UAV Travel Distance (Lower is Better)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cond_labels)
    axes[1].set_ylabel("Travel Distance (m)")
    axes[1].set_ylim(0, 980)
    axes[1].legend(loc="upper left", ncol=2, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "Fig1_E001_Coverage_and_Travel_Comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2(meta: dict) -> None:
    """绘制 Fig2：三套布局的粗糙/更新后/精细 CKM 覆盖热力图与实际飞行轨迹对比。"""
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 11.8))
    col_titles = ["Coarse Prior CKM (G0)", "Updated CKM (Proposed V2, t=120s)", "Fine Reference CKM + Trajectories"]

    for seed in [0, 1, 2]:
        d = load_layout(seed)
        adj = build_adjacency(len(d["abs_grid_xyz"]), d["flyable_edges"])
        pmask = d["planning_mask"].astype(bool)
        dist_mat, next_hop = precompute_all_pairs_shortest(adj, pmask)
        start_idx = int(meta["reachable_precheck"][seed]["coarse_idx"])

        out_v2 = run_proposed_v2(d, adj, dist_mat, next_hop, start_idx, 120, rng_seed=1000 * seed + 0)
        out_b3 = run_closed_loop_policy(
            "B3_Reactive", d, adj, dist_mat, next_hop, start_idx, 120,
            rng_seed=1000 * seed + 0, noise_std_db=2.0, report_delay_steps=1, censor_thresh_db=-130.0
        )
        out_or = solve_move_and_stay_oracle(d["fine_gain_db"], dist_mat, next_hop, pmask, start_idx, 120)

        gx, gy = d["abs_grid_x"], d["abs_grid_y"]
        xyz = d["abs_grid_xyz"]
        gt = d["gt_xyz"]

        def grid_cov_map(gain_mg: np.ndarray) -> np.ndarray:
            r = rate_matrix(gain_mg)
            cov = 100.0 * np.mean(r >= 5.0, axis=0)
            img = np.full((len(gx), len(gy)), np.nan)
            for i in range(len(xyz)):
                if not pmask[i]:
                    continue
                ix = int(round((xyz[i, 0] - gx[0]) / 20.0))
                iy = int(round((xyz[i, 1] - gy[0]) / 20.0))
                img[ix, iy] = cov[i]
            return img.T  # transpose so x is horizontal, y is vertical

        maps = [
            grid_cov_map(d["coarse_gain_db"]),
            grid_cov_map(out_v2["pred_gain_final"]),
            grid_cov_map(d["fine_gain_db"]),
        ]

        for col in range(3):
            ax = axes[seed, col]
            im = ax.imshow(
                maps[col],
                origin="lower",
                extent=[-200, 200, -200, 200],
                vmin=0,
                vmax=90,
                cmap="viridis",
                interpolation="nearest",
            )
            ax.scatter(gt[:, 0], gt[:, 1], c="white", edgecolors="black", s=24, marker="^", zorder=5, label="GTs (15)")
            ax.scatter(xyz[start_idx, 0], xyz[start_idx, 1], c="red", s=65, marker="s", edgecolors="white", zorder=7, label="Start (Coarse Opt)")
            if col == 2:
                # 叠加 B3、Proposed V2、Oracle 轨迹
                t_b3 = xyz[out_b3["trajectory"]]
                t_v2 = xyz[out_v2["trajectory"]]
                t_or = xyz[out_or["trajectory"]]
                ax.plot(t_b3[:, 0], t_b3[:, 1], "--", color="#ffb347", lw=1.6, alpha=0.9, zorder=6, label=f"B3 ({out_b3['metrics']['coverage_pct']:.1f}%)")
                ax.plot(t_v2[:, 0], t_v2[:, 1], "-", color="#00ffff", lw=2.2, alpha=0.95, zorder=7, label=f"Prop V2 ({out_v2['metrics']['coverage_pct']:.1f}%)")
                ax.plot(t_or[:, 0], t_or[:, 1], ":", color="#ff4da6", lw=2.0, alpha=0.95, zorder=6, label=f"Oracle ({out_or['metrics']['coverage_pct']:.1f}%)")
                ax.scatter(t_v2[-1, 0], t_v2[-1, 1], c="#00ffff", edgecolors="black", s=70, marker="*", zorder=8)
                ax.legend(loc="lower right", fontsize=7.0, framealpha=0.85)
            if seed == 0:
                ax.set_title(col_titles[col], fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"Layout seed_{seed}\nY (m)")
            if seed == 2:
                ax.set_xlabel("X (m)")
            ax.grid(False)

    cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Predicted / True Rate Coverage (%)")
    fig.subplots_adjust(right=0.90, wspace=0.18, hspace=0.22)
    fig.savefig(OUT_DIR / "Fig2_E001_Trajectories_and_CKM_Comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3(meta: dict) -> None:
    """绘制 Fig3：三套布局 120s 现实条件（seed 0）的逐时刻覆盖率与平均速率曲线。"""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), sharex=True)
    t_axis = np.arange(60) * 2.0

    for seed in [0, 1, 2]:
        d = load_layout(seed)
        adj = build_adjacency(len(d["abs_grid_xyz"]), d["flyable_edges"])
        pmask = d["planning_mask"].astype(bool)
        dist_mat, next_hop = precompute_all_pairs_shortest(adj, pmask)
        start_idx = int(meta["reachable_precheck"][seed]["coarse_idx"])

        runs = {
            "B2 CoarseStatic": run_closed_loop_policy("B2_CoarseStatic", d, adj, dist_mat, next_hop, start_idx, 120, 1000 * seed, 2.0, 1, -130.0),
            "B3 Reactive": run_closed_loop_policy("B3_Reactive", d, adj, dist_mat, next_hop, start_idx, 120, 1000 * seed, 2.0, 1, -130.0),
            "Proposed V2": run_proposed_v2(d, adj, dist_mat, next_hop, start_idx, 120, 1000 * seed, 2.0, 1, -130.0),
            "Oracle (Move+Stay)": solve_move_and_stay_oracle(d["fine_gain_db"], dist_mat, next_hop, pmask, start_idx, 120),
        }
        styles = {
            "B2 CoarseStatic": ("#d95f02", "--", 1.6),
            "B3 Reactive": ("#7570b3", "-.", 1.6),
            "Proposed V2": ("#1b9e77", "-", 2.3),
            "Oracle (Move+Stay)": ("#e7298a", ":", 2.0),
        }
        for name, out in runs.items():
            tl = out["rate_timeline"]  # (15, 600)
            # 按每步 10 个子步求均值
            step_cov = 100.0 * np.mean((tl >= 5.0).reshape(15, 60, 10), axis=(0, 2))
            step_rate = np.mean(tl.reshape(15, 60, 10), axis=(0, 2))
            c, ls, lw = styles[name]
            axes[0, seed].plot(t_axis, step_cov, color=c, linestyle=ls, linewidth=lw, label=name)
            axes[1, seed].plot(t_axis, step_rate, color=c, linestyle=ls, linewidth=lw, label=name)

        axes[0, seed].set_title(f"Layout seed_{seed} (120s Realistic)")
        axes[0, seed].set_ylim(0, 95)
        axes[1, seed].set_ylim(0, 13.5)
        axes[1, seed].set_xlabel("Time (s)")
        if seed == 0:
            axes[0, seed].set_ylabel("Instantaneous Coverage (%)")
            axes[1, seed].set_ylabel("Mean User Rate (Mbps)")
            axes[0, seed].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "Fig3_E001_TimeSeries_Rate_and_Outage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4(s2: dict, v2: dict) -> None:
    """绘制 Fig4：阶段二未测位置预测/排序随预算演进 + 阶段四模块拆取消融。"""
    budgets = [5, 15, 30]
    m_list = [
        ("CoarseStatic", "CoarseStatic", "#9aa0a6", "--"),
        ("DirectObsOnly", "DirectObsOnly", "#d95f02", "-."),
        ("SpatialKernel", "SpatialKernel", "#7570b3", ":"),
        ("GeoAwareKernel", "GeoAwareKernel", "#e6ab02", ":"),
        ("VoxelSLF_Hybrid", "VoxelSLF_Hybrid (Ours)", "#1b9e77", "-"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    for m_key, label, color, ls in m_list:
        d25_vals, rho_vals = [], []
        for b in budgets:
            d25_vals.append(np.mean([s2["layouts"][f"seed_{s}"][f"budget_{b}"][m_key]["unvis_mae_by_dist"]["<=25m"] for s in [0, 1, 2]]))
            rho_vals.append(np.mean([s2["layouts"][f"seed_{s}"][f"budget_{b}"][m_key]["spearman_score"] for s in [0, 1, 2]]))
        lw = 2.4 if m_key == "VoxelSLF_Hybrid" else 1.6
        axes[0].plot(budgets, d25_vals, marker="o", color=color, linestyle=ls, linewidth=lw, label=label)
        axes[1].plot(budgets, rho_vals, marker="s", color=color, linestyle=ls, linewidth=lw, label=label)

    axes[0].set_title("(a) Unvisited Link MAE (<=25m, σ=2dB)")
    axes[0].set_xlabel("Unique Visited Nodes")
    axes[0].set_ylabel("MAE (dB)")
    axes[0].set_xticks(budgets)
    axes[0].legend(loc="upper right", fontsize=7.8)

    axes[1].set_title("(b) Candidate Site Ranking (Spearman ρ)")
    axes[1].set_xlabel("Unique Visited Nodes")
    axes[1].set_ylabel("Spearman Correlation")
    axes[1].set_xticks(budgets)
    axes[1].set_ylim(0.35, 0.56)
    axes[1].legend(loc="lower right", fontsize=7.8)

    # (c) 阶段四闭环模块消融（覆盖率 + 平均速率双柱）
    ab = v2["ablation_120s_realistic"]
    ab_keys = ["DirectObsOnly", "GeoAwareKernel", "SpatialKernel", "VoxelSLF_Hybrid"]
    ab_labels = ["DirectObs\nOnly", "GeoAware\nKernel", "Spatial\nKernel", "VoxelSLF\nHybrid"]
    covs = [ab[k]["coverage_pct"] for k in ab_keys]
    rates = [ab[k]["mean_rate_mbps"] for k in ab_keys]
    x = np.arange(len(ab_keys))
    ax2 = axes[2]
    ax2_r = ax2.twinx()
    b1 = ax2.bar(x - 0.18, covs, width=0.34, color="#1b9e77", label="Coverage (%)")
    b2 = ax2_r.bar(x + 0.18, rates, width=0.34, color="#386cb0", label="Mean Rate (Mbps)")
    ax2.set_title("(c) Closed-Loop Module Ablation (120s Real.)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ab_labels, fontsize=8.5)
    ax2.set_ylabel("Coverage (%)", color="#1b9e77")
    ax2_r.set_ylabel("Mean User Rate (Mbps)", color="#386cb0")
    ax2.set_ylim(45, 62)
    ax2_r.set_ylim(5.5, 8.6)
    for bar, val in zip(b1, covs):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#0d5c46")
    for bar, val in zip(b2, rates):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1f4e79")
    ax2_r.grid(False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "Fig4_E001_Stage2_CKM_Unvisited_and_Ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    meta = json.loads((DATA_DIR / "e001_meta.json").read_text(encoding="utf-8"))
    s2 = json.loads((OUT_DIR / "stage2_ckm_eval_results.json").read_text(encoding="utf-8"))
    v1 = json.loads((OUT_DIR / "stage3_closed_loop_v1_results.json").read_text(encoding="utf-8"))
    v2 = json.loads((OUT_DIR / "stage4_v2_and_ablation_results.json").read_text(encoding="utf-8"))

    plot_fig1(v1, v2)
    plot_fig2(meta)
    plot_fig3(meta)
    plot_fig4(s2, v2)
    print("All 4 figures generated successfully in:", OUT_DIR)


if __name__ == "__main__":
    main()
