#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Idea12 E003-B：短波次与稀疏无线反馈、丢包压力测试（e003_run_b_short_sparse.py）
系统验证持久世界信道场在新用户快速切换、在线反馈稀疏与丢包工况下的闭环服务价值：
1. 波次时长敏感性（wave_dur_s in [20, 40, 60, 120]s，15 用户/步，6 排列 × 3 种子 = 18 组配对）
2. 反馈稀疏度敏感性（users_per_report in [2, 4, 8, 15]，40s 波次，6 排列 × 3 种子 = 18 组配对，严格固定 M=15 资源分配）
3. 报告丢包率敏感性（drop_prob in [0.0, 0.2, 0.4]，40s 波次、4 用户/步，18 组配对）
保存逐次原始账本 CSV 与汇总 JSON，报告 0-shot、前 10/20/40s 覆盖率、全段覆盖率、移动距离与配对 95% CI。
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np

from e003_env_and_oracles import evaluate_oracle_move_stay, load_e003_45m_envs
from e003_policies_and_runner import run_multiwave_episode

OUT_DIR = "experiment/E003_持久世界信道场跨热点跨高度迁移与服务价值协同优化_20261125"


def paired_ci95(diffs: List[float]) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    t_crit = 2.110 if len(arr) == 18 else 2.045
    hw = t_crit * sd / np.sqrt(max(len(arr), 1))
    return m, m - hw, m + hw


def _run_condition(args: Tuple[str, float, int, float, List[Dict[str, object]]]) -> Tuple[str, List[Dict[str, object]], float]:
    cond_name, wave_dur_s, users_k, drop_p, policies = args
    envs = load_e003_45m_envs()
    perms = list(itertools.permutations(["seed_0", "seed_1", "seed_2"]))
    seeds = [0, 1, 2]

    # 计算该波次时长下的 Oracle_MoveStay
    ms_all_list = []
    for perm in perms:
        env_seq = [envs[k] for k in perm]
        cur_ms = env_seq[0].coarse_optimal_node()
        covs = []
        for e in env_seq:
            r_ms = evaluate_oracle_move_stay(e, cur_ms, wave_dur_s)
            covs.append(r_ms["coverage"])
            cur_ms = r_ms["end_node"]
        ms_all_list.append(float(np.mean(covs)))
    oracle_ms_cov = float(np.mean(ms_all_list))

    rows: List[Dict[str, object]] = []
    for p_idx, perm in enumerate(perms):
        env_seq = [envs[k] for k in perm]
        perm_str = "->".join(perm)
        for rs in seeds:
            run_seed = 4000 + p_idx * 100 + rs
            for spec in policies:
                out = run_multiwave_episode(
                    env_seq, spec, wave_dur_s=wave_dur_s, users_per_report=users_k,
                    noise_std_db=2.0, detect_thresh_db=-130.0, delay_s=2.0, drop_prob=drop_p,
                    seed=run_seed, clear_queue_on_wave=False, record_trace=False,
                    snapshot_times_s=(0.0, 10.0, 20.0),
                )
                w0, w1, w2 = out["waves"]
                w23_cov = 0.5 * (w1["coverage"] + w2["coverage"])
                w23_p10 = 0.5 * (w1["prefixes"].get("10s", w1["coverage"]) + w2["prefixes"].get("10s", w2["coverage"]))
                w23_p20 = 0.5 * (w1["prefixes"].get("20s", w1["coverage"]) + w2["prefixes"].get("20s", w2["coverage"]))
                z0r = np.mean([w["snapshots"]["0s"]["spearman_rho"] for w in (w1, w2) if "0s" in w["snapshots"]]) if "0s" in w1["snapshots"] else None
                z0b = np.mean([w["snapshots"]["0s"]["pred_best_true_cov"] for w in (w1, w2) if "0s" in w["snapshots"]]) if "0s" in w1["snapshots"] else None
                rows.append({
                    "condition": cond_name, "wave_dur_s": wave_dur_s, "users_per_report": users_k, "drop_prob": drop_p,
                    "perm": perm_str, "seed": rs, "policy": spec["name"],
                    "all_cov": out["all_coverage"], "w1_cov": w0["coverage"], "w23_cov": w23_cov,
                    "w23_p10": w23_p10, "w23_p20": w23_p20,
                    "all_rate": out["all_mean_rate_mbps"], "all_p05": out["all_p05_rate_mbps"],
                    "travel_m": out["total_travel_m"], "w23_travel_m": w1["travel_m"] + w2["travel_m"],
                    "delivered": out["meas_stats"]["delivered"], "dropped": out["meas_stats"]["dropped"],
                    "z0_rho": None if z0r is None else float(z0r),
                    "z0_best_cov": None if z0b is None else float(z0b),
                })
    return cond_name, rows, oracle_ms_cov


def main() -> None:
    t0 = time.time()
    policies = [
        {"name": "B2_CoarseStatic", "type": "B2_CoarseStatic", "controller": "v4"},
        {"name": "B3_Reactive", "type": "B3_Reactive", "controller": "v4"},
        {"name": "M_SpatialOnly_V4", "type": "SpatialOnly", "controller": "v4"},
        {
            "name": "M_VoxelSpatial_Reset_V4", "type": "VoxelSpatial_Reset", "controller": "v4",
            "unc_mode": "decomposed_calibrated", "censor_mode": "tobit_onesided",
        },
        {
            "name": "Proposed_E003", "type": "VoxelSpatial_Persist", "controller": "v4",
            "rho_age": 0.90, "eta_mode": "adaptive", "eta_base": 0.45,
            "unc_mode": "decomposed_calibrated", "censor_mode": "tobit_onesided",
        },
    ]

    # 代表性工况组合（不盲目全笛卡尔积，紧扣时长 / 稀疏度 / 丢包率三轴）
    conditions = [
        ("W20s_15u_drop0", 20.0, 15, 0.0),
        ("W40s_15u_drop0", 40.0, 15, 0.0),
        ("W60s_15u_drop0", 60.0, 15, 0.0),
        ("W120s_15u_drop0", 120.0, 15, 0.0),
        ("W40s_2u_drop0", 40.0, 2, 0.0),
        ("W40s_4u_drop0", 40.0, 4, 0.0),
        ("W40s_8u_drop0", 40.0, 8, 0.0),
        ("W40s_4u_drop20", 40.0, 4, 0.20),
        ("W40s_4u_drop40", 40.0, 4, 0.40),
    ]

    all_rows: List[Dict[str, object]] = []
    summary_by_cond: Dict[str, Dict[str, object]] = {}

    tasks = [(c[0], c[1], c[2], c[3], policies) for c in conditions]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for cond_name, rows, oracle_ms in ex.map(_run_condition, tasks):
            all_rows.extend(rows)
            by_p = {p["name"]: [r for r in rows if r["policy"] == p["name"]] for p in policies}
            b2_c = float(np.mean([r["all_cov"] for r in by_p["B2_CoarseStatic"]]))
            cond_sum = {"oracle_movestay_cov": oracle_ms, "policies": {}, "paired_persist_vs_reset": {}}
            for p in policies:
                pn = p["name"]
                rs = by_p[pn]
                ac = float(np.mean([r["all_cov"] for r in rs]))
                w23 = float(np.mean([r["w23_cov"] for r in rs]))
                p10 = float(np.mean([r["w23_p10"] for r in rs]))
                p20 = float(np.mean([r["w23_p20"] for r in rs]))
                dist = float(np.mean([r["travel_m"] for r in rs]))
                rate = float(np.mean([r["all_rate"] for r in rs]))
                deliv = float(np.mean([r["delivered"] for r in rs]))
                z0r = [r["z0_rho"] for r in rs if r["z0_rho"] is not None]
                z0b = [r["z0_best_cov"] for r in rs if r["z0_best_cov"] is not None]
                cond_sum["policies"][pn] = {
                    "all_cov": ac, "w23_cov": w23, "w23_p10": p10, "w23_p20": p20,
                    "all_rate": rate, "travel_m": dist, "delivered": deliv,
                    "z0_rho": float(np.mean(z0r)) if z0r else None,
                    "z0_best_cov": float(np.mean(z0b)) if z0b else None,
                    "gcr_vs_b2_pct": (ac - b2_c) / max(oracle_ms - b2_c, 1e-9) * 100.0,
                }
            # Paired Persist vs Reset
            d_all = [(a["all_cov"] - b["all_cov"]) * 100.0 for a, b in zip(by_p["Proposed_E003"], by_p["M_VoxelSpatial_Reset_V4"])]
            d_w23 = [(a["w23_cov"] - b["w23_cov"]) * 100.0 for a, b in zip(by_p["Proposed_E003"], by_p["M_VoxelSpatial_Reset_V4"])]
            d_p20 = [(a["w23_p20"] - b["w23_p20"]) * 100.0 for a, b in zip(by_p["Proposed_E003"], by_p["M_VoxelSpatial_Reset_V4"])]
            d_dist = [a["travel_m"] - b["travel_m"] for a, b in zip(by_p["Proposed_E003"], by_p["M_VoxelSpatial_Reset_V4"])]
            m_a, lo_a, hi_a = paired_ci95(d_all)
            m_w, lo_w, hi_w = paired_ci95(d_w23)
            m_p20, lo_p20, hi_p20 = paired_ci95(d_p20)
            cond_sum["paired_persist_vs_reset"] = {
                "all_diff_pp": [m_a, lo_a, hi_a],
                "w23_diff_pp": [m_w, lo_w, hi_w],
                "w23_p20_diff_pp": [m_p20, lo_p20, hi_p20],
                "travel_diff_m": float(np.mean(d_dist)),
                "wins": int(sum(1 for x in d_all if x > 1e-6)),
                "losses": int(sum(1 for x in d_all if x < -1e-6)),
            }
            summary_by_cond[cond_name] = cond_sum

    print("\n=== E003-B Short-Wave, Sparse-Feedback & Packet-Drop Stress Test (18 Paired Runs / Cond) ===")
    hdr = f"{'Condition':17s} | {'OracMS':6s} | {'B2%':5s} | {'B3%':5s} | {'Spat%':5s} | {'Reset%':6s} | {'Prop%':6s} | {'dAll(pp)':15s} | {'dW23(pp)':8s} | {'dDist(m)':8s} | {'0sRho':6s}"
    print(hdr)
    print("-" * len(hdr))
    for cond_name, _, _, _ in conditions:
        cs = summary_by_cond[cond_name]
        ps = cs["policies"]
        pr = cs["paired_persist_vs_reset"]
        da = pr["all_diff_pp"]
        dw = pr["w23_diff_pp"][0]
        print(f"{cond_name:17s} | {cs['oracle_movestay_cov']*100:5.2f}% | {ps['B2_CoarseStatic']['all_cov']*100:4.1f}% | {ps['B3_Reactive']['all_cov']*100:4.1f}% | {ps['M_SpatialOnly_V4']['all_cov']*100:4.1f}% | {ps['M_VoxelSpatial_Reset_V4']['all_cov']*100:5.2f}% | {ps['Proposed_E003']['all_cov']*100:5.2f}% | {da[0]:+5.2f}[{da[1]:+.1f},{da[2]:+.1f}] | {dw:+7.2f} | {pr['travel_diff_m']:+8.1f} | {ps['Proposed_E003']['z0_rho']:.4f}")

    with open(os.path.join(OUT_DIR, "E003B_per_run_ledger.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    with open(os.path.join(OUT_DIR, "E003B_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"runtime_s": round(time.time() - t0, 2), "conditions": summary_by_cond}, f, ensure_ascii=False, indent=2)

    print(f"\nE003-B completed in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
