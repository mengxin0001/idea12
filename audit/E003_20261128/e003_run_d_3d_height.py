#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Idea12 E003-D：四高度层（30/45/60/75m）跨高度知识迁移与 3D 水平-垂直联合部署实验（e003_run_d_3d_height.py）
严格分两阶段开展：
- 阶段 D1（固定 45m 因果观测轨迹的跨高度地图泛化）：
  无人机仅在 45m 高度层采样（15 / 30 / 60 个节点），评估同高度（45m）与未测高度层（30m、60m、75m）及全 3D 的
  截断 MAE、Spearman 排序相关系数与预测最优点真实覆盖率；对比 CoarsePrior、SpatialOnly_3D、
  Voxel2Layer_Legacy（证明两层硬编码缺陷）、Voxel3D_6Layer（单波次 6 层体素）与 Voxel3D_Persist（跨用户持久 3D 世界场）。
- 阶段 D2（3D 水平+垂直联合闭环部署，明确标注非 45m 边采用保守端点均值近似）：
  使用真实可变边时长（水平 20m/2s，垂直 15m/3s），在 seed_0/1/2 上对比：
  Fixed45m_Proposed（仅限 45m 层）、3D_B2_CoarseStatic、3D_B3_Reactive、3D_SpatialOnly、
  3D_VoxelReset、3D_Proposed_E003，以及同约束 3D_Oracle_MoveStay 与 3D_Oracle_ConstrainedDP（1s 时间轴）。
"""

from __future__ import annotations

import csv
import json
import os
import time
from typing import Dict, List

import numpy as np

from e003_env_and_oracles import (
    evaluate_oracle_constrained_dp,
    evaluate_oracle_move_stay,
    evaluate_oracle_static,
    load_e003_3d_envs,
    load_e003_45m_envs,
)
from e003_policies_and_runner import evaluate_map_metrics, run_multiwave_episode
from e003_world_ckm import WorldFieldCKM, Z_EDGES_3D

OUT_DIR = "experiment/E003_持久世界信道场跨热点跨高度迁移与服务价值协同优化_20261125"
LEGACY_Z_EDGES = np.array([0.0, 20.0, 90.0], dtype=np.float64)


def run_stage_d1_cross_height_map_transfer() -> Dict[str, object]:
    """阶段 D1：仅在 45m 采样，测试对 30m / 60m / 75m 未测高度层的零样本跨高度预测泛化。"""
    envs_3d = load_e003_3d_envs()
    seeds = [0, 1, 2]
    budgets = [15, 30, 50]
    heights = [30, 45, 60, 75]

    methods = [
        ("CoarsePrior", {"mode": "CoarseOnly", "z_edges": Z_EDGES_3D}),
        ("SpatialOnly_3D", {"mode": "SpatialOnly", "z_edges": Z_EDGES_3D}),
        ("Voxel2Layer_Legacy", {"mode": "VoxelSpatial_Reset", "z_edges": LEGACY_Z_EDGES, "censor_mode": "legacy_exact_140"}),
        ("Voxel3D_6Layer", {"mode": "VoxelSpatial_Reset", "z_edges": Z_EDGES_3D, "censor_mode": "tobit_onesided"}),
        ("Voxel3D_Persist_CrossUser", {"mode": "VoxelSpatial_Persist", "z_edges": Z_EDGES_3D, "censor_mode": "tobit_onesided"}),
    ]

    results: Dict[str, Dict[str, object]] = {}
    print("\n=== E003-D Stage D1: Cross-Height Map Transfer (Sample ONLY on 45m -> Predict 30/45/60/75m) ===")

    for budget in budgets:
        b_res = {}
        for mname, mcfg in methods:
            agg: Dict[str, List[float]] = {f"{h}m_mae": [] for h in heights}
            agg.update({f"{h}m_rho": [] for h in heights})
            agg.update({f"{h}m_best": [] for h in heights})
            agg.update({"cross_mae": [], "cross_rho": [], "all3d_rho": [], "all3d_best": []})

            for s_idx in range(3):
                env = envs_3d[f"seed_{s_idx}_3d"]
                zs = env.abs_grid_xyz[:, 2]
                valid_45 = np.flatnonzero(env.planning_mask & np.isclose(zs, 45.0))

                for rs in seeds:
                    rng = np.random.default_rng(6000 + s_idx * 100 + rs)
                    ckm = WorldFieldCKM(
                        mode=mcfg["mode"],
                        eta_mode="adaptive", eta_base=0.45,
                        censor_mode=mcfg.get("censor_mode", "tobit_onesided"),
                        z_edges=mcfg["z_edges"],
                    )
                    # 若为跨用户持久世界场：先在另两套用户的 45m 轨迹上各采样 25 节点沉淀世界场
                    if mname == "Voxel3D_Persist_CrossUser":
                        other_ids = [k for k in range(3) if k != s_idx]
                        for w_prev, o_id in enumerate(other_ids):
                            e_o = envs_3d[f"seed_{o_id}_3d"]
                            ckm.start_wave(w_prev, e_o.public_view())
                            o_45 = np.flatnonzero(e_o.planning_mask & np.isclose(e_o.abs_grid_xyz[:, 2], 45.0))
                            chosen_o = rng.choice(o_45, size=min(25, len(o_45)), replace=False)
                            reps_o = []
                            for t_i, nd in enumerate(chosen_o):
                                reps_o.extend(e_o.sample_causal_reports(
                                    float(t_i * 2), w_prev, int(nd), np.arange(15), rng, noise_std_db=2.0, delay_s=0.0
                                ))
                            ckm.ingest_reports(reps_o)

                    # 目标用户布局：仅在 45m 采样 budget 个节点
                    ckm.start_wave(99, env.public_view())
                    chosen = rng.choice(valid_45, size=min(budget, len(valid_45)), replace=False)
                    reps = []
                    for t_i, nd in enumerate(chosen):
                        reps.extend(env.sample_causal_reports(
                            float(t_i * 2), 99, int(nd), np.arange(15), rng, noise_std_db=2.0, delay_s=0.0
                        ))
                    ckm.ingest_reports(reps)
                    pg, _ = ckm.predict()

                    for h in heights:
                        hm = env.planning_mask & np.isclose(zs, float(h))
                        mt = evaluate_map_metrics(env, pg, eval_mask=hm)
                        agg[f"{h}m_mae"].append(mt["mae_clipped140_db"])
                        agg[f"{h}m_rho"].append(mt["spearman_rho"])
                        agg[f"{h}m_best"].append(mt["pred_best_true_cov"])

                    cross_m = env.planning_mask & (~np.isclose(zs, 45.0))
                    mt_c = evaluate_map_metrics(env, pg, eval_mask=cross_m)
                    mt_all = evaluate_map_metrics(env, pg, eval_mask=env.planning_mask)
                    agg["cross_mae"].append(mt_c["mae_clipped140_db"])
                    agg["cross_rho"].append(mt_c["spearman_rho"])
                    agg["all3d_rho"].append(mt_all["spearman_rho"])
                    agg["all3d_best"].append(mt_all["pred_best_true_cov"])

            b_res[mname] = {k: float(np.mean(v)) for k, v in agg.items()}
            print(f"  [Budget={budget:2d} @45m] {mname:26s} | 45m_MAE={b_res[mname]['45m_mae']:5.2f} | Cross(30/60/75)_MAE={b_res[mname]['cross_mae']:5.2f} | Cross_Rho={b_res[mname]['cross_rho']:.4f} | All3D_Rho={b_res[mname]['all3d_rho']:.4f} | All3D_Best={b_res[mname]['all3d_best']*100:5.2f}%")
        results[f"budget_{budget}"] = b_res
    return results


def run_stage_d2_3d_closed_loop() -> Dict[str, object]:
    """阶段 D2：四高度层 3D 水平-垂直联合闭环部署（120s 单波次 × 3 布局 × 3 种子 + 固定 45m 对照）。"""
    envs_3d = load_e003_3d_envs()
    envs_45 = load_e003_45m_envs()
    seeds = [0, 1, 2]

    print("\n=== E003-D Stage D2: 3D Joint Horizontal+Vertical Closed-Loop (120s, 2s horiz / 3s vert) ===")
    print("注：3D 非 45m 新增边尚无原生中点 RT，采用保守端点速率均值近似（endpoint_rate_avg_approx），45m 边使用原生中点。")

    # 1. 全知参考（3D Static / 3D MoveStay / 3D ConstrainedDP 1s tick）与 45m MoveStay 对照
    orac_3d = {}
    for s_idx in range(3):
        e3 = envs_3d[f"seed_{s_idx}_3d"]
        e45 = envs_45[f"seed_{s_idx}"]
        # 统一从 45m 粗图最优机位出发（在 3D 图中前 259 个节点索引与 45m 完全一致！）
        start_45 = e45.coarse_optimal_node()
        st3 = evaluate_oracle_static(e3)
        ms3 = evaluate_oracle_move_stay(e3, start_45, 120.0)
        dp3 = evaluate_oracle_constrained_dp(e3, start_45, 120, tick_s=1, move_penalty_per_s=0.015)
        ms45 = evaluate_oracle_move_stay(e45, start_45, 120.0)
        orac_3d[f"seed_{s_idx}"] = {
            "start_45_node": int(start_45),
            "45m_movestay": ms45["coverage"],
            "3d_static_opt": st3["coverage"],
            "3d_movestay": ms3["coverage"],
            "3d_movestay_target_z": float(e3.abs_grid_xyz[ms3["target_node"], 2]),
            "3d_movestay_travel_m": ms3["travel_m"],
            "3d_dp_cov": dp3["coverage"],
            "3d_dp_travel_m": dp3["travel_m"],
        }
        print(f"  seed_{s_idx}: 45m_MS={ms45['coverage']*100:.2f}% | 3D_Static={st3['coverage']*100:.2f}% | 3D_MS={ms3['coverage']*100:.2f}% (z*={e3.abs_grid_xyz[ms3['target_node'],2]:.0f}m, {ms3['travel_m']:.0f}m) | 3D_DP={dp3['coverage']*100:.2f}% ({dp3['travel_m']:.0f}m)")

    # 2. 对比各策略（3D 单波次 120s + 3-Wave 180s 跨波次 3D 迁移，60s/波）
    policies_3d = [
        {"name": "3D_B2_CoarseStatic", "type": "B2_CoarseStatic", "controller": "v4"},
        {"name": "3D_B3_Reactive", "type": "B3_Reactive", "controller": "v4"},
        {"name": "3D_SpatialOnly", "type": "SpatialOnly", "controller": "v4"},
        {"name": "3D_Voxel2L_Legacy", "type": "VoxelSpatial_Reset", "controller": "v4", "z_edges": LEGACY_Z_EDGES.tolist(), "censor_mode": "legacy_exact_140"},
        {"name": "3D_Voxel6L_Reset", "type": "VoxelSpatial_Reset", "controller": "v4", "censor_mode": "tobit_onesided"},
        {"name": "3D_Proposed_E003", "type": "VoxelSpatial_Persist", "controller": "v4", "rho_age": 0.90, "eta_mode": "adaptive", "eta_base": 0.45, "censor_mode": "tobit_onesided"},
    ]

    # 3-Wave 3D 多波次（3 组循环排列 × 3 种子 = 9 组配对，60s/波 = 180s，且对比 Fixed45m_Proposed）
    seqs = [
        ("seed_0", "seed_1", "seed_2"),
        ("seed_1", "seed_2", "seed_0"),
        ("seed_2", "seed_0", "seed_1"),
    ]
    rows_3d: List[Dict[str, object]] = []
    # Fixed 45m 对照
    f45_spec = {"name": "Fixed45m_Proposed", "type": "VoxelSpatial_Persist", "controller": "v4", "rho_age": 0.90, "eta_mode": "adaptive", "eta_base": 0.45, "censor_mode": "tobit_onesided"}
    for s_i, seq in enumerate(seqs):
        e45_seq = [envs_45[k] for k in seq]
        e3d_seq = [envs_3d[f"{k}_3d"] for k in seq]
        for rs in seeds:
            run_seed = 7000 + s_i * 100 + rs
            out45 = run_multiwave_episode(e45_seq, f45_spec, wave_dur_s=60.0, users_per_report=15, seed=run_seed, snapshot_times_s=(0.0, 20.0))
            w0, w1, w2 = out45["waves"]
            rows_3d.append({
                "seq": "->".join(seq), "seed": rs, "policy": "Fixed45m_Proposed",
                "all_cov": out45["all_coverage"], "w23_cov": 0.5 * (w1["coverage"] + w2["coverage"]),
                "all_rate": out45["all_mean_rate_mbps"], "travel_m": out45["total_travel_m"],
                "move_s": out45["total_move_time_s"], "end_z_avg": 45.0,
                "z0_rho": 0.5 * (w1["snapshots"]["0s"]["spearman_rho"] + w2["snapshots"]["0s"]["spearman_rho"]),
            })
            for spec in policies_3d:
                out3 = run_multiwave_episode(e3d_seq, spec, wave_dur_s=60.0, users_per_report=15, seed=run_seed, snapshot_times_s=(0.0, 20.0))
                w0, w1, w2 = out3["waves"]
                end_zs = [float(e3d_seq[idx].abs_grid_xyz[w["end_node"], 2]) for idx, w in enumerate(out3["waves"])]
                z0r = np.mean([w["snapshots"]["0s"]["spearman_rho"] for w in (w1, w2) if "0s" in w["snapshots"]]) if "0s" in w1["snapshots"] else None
                rows_3d.append({
                    "seq": "->".join(seq), "seed": rs, "policy": spec["name"],
                    "all_cov": out3["all_coverage"], "w23_cov": 0.5 * (w1["coverage"] + w2["coverage"]),
                    "all_rate": out3["all_mean_rate_mbps"], "travel_m": out3["total_travel_m"],
                    "move_s": out3["total_move_time_s"], "end_z_avg": float(np.mean(end_zs)),
                    "z0_rho": None if z0r is None else float(z0r),
                })

    print("\n--- 3D 3-Wave Closed-Loop Summary (9 Paired Runs, 60s/Wave = 180s) ---")
    all_names = ["Fixed45m_Proposed"] + [p["name"] for p in policies_3d]
    sum_d2 = {}
    for pn in all_names:
        rs = [r for r in rows_3d if r["policy"] == pn]
        z0s = [r["z0_rho"] for r in rs if r["z0_rho"] is not None]
        sum_d2[pn] = {
            "all_cov": float(np.mean([r["all_cov"] for r in rs])),
            "w23_cov": float(np.mean([r["w23_cov"] for r in rs])),
            "all_rate": float(np.mean([r["all_rate"] for r in rs])),
            "travel_m": float(np.mean([r["travel_m"] for r in rs])),
            "move_s": float(np.mean([r["move_s"] for r in rs])),
            "end_z_avg": float(np.mean([r["end_z_avg"] for r in rs])),
            "z0_rho": float(np.mean(z0s)) if z0s else None,
        }
        zr_s = f"{sum_d2[pn]['z0_rho']:.4f}" if z0s else "  -   "
        print(f"  {pn:20s} | All={sum_d2[pn]['all_cov']*100:5.2f}% | W23={sum_d2[pn]['w23_cov']*100:5.2f}% | Rate={sum_d2[pn]['all_rate']:5.2f} | Dist={sum_d2[pn]['travel_m']:6.1f}m | EndZ={sum_d2[pn]['end_z_avg']:4.1f}m | 0sRho={zr_s}")

    with open(os.path.join(OUT_DIR, "E003D_3d_closed_loop_ledger.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_3d[0].keys()))
        w.writeheader()
        w.writerows(rows_3d)

    return {"oracles_120s": orac_3d, "multiwave_180s_summary": sum_d2}


def main() -> None:
    t0 = time.time()
    d1 = run_stage_d1_cross_height_map_transfer()
    d2 = run_stage_d2_3d_closed_loop()
    with open(os.path.join(OUT_DIR, "E003D_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"runtime_s": round(time.time() - t0, 2), "stage_d1": d1, "stage_d2": d2}, f, ensure_ascii=False, indent=2)
    print(f"\nE003-D completed in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
