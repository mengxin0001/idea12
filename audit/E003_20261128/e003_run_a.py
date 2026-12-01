#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Idea12 E003-A：E002 机制修复、原生中点闭环复验与收益传递链条根因消融（e003_run_a.py）
严格按照 6 排列 × 5 噪声种子 = 30 组配对运行（45m 高度、seed_0/1/2、360s 3-Wave、原生中点结算）：
1. 全面对照：B1_StatModel, B2_CoarseStatic, B3_Reactive(公平修复版), M_DirectObs_V4, M_SpatialOnly_V4,
   A0_Reset_V3Legacy, A1_Persist_E002Legacy, A2_Persist_OnlyEtaFix_V3, A3_Persist_OnlyUncFix_V3,
   A4_Persist_EtaAndUnc_V3, M_VoxelSpatial_Reset_V4, Proposed_E003 及三类公平全知参考。
2. 逐次保存全部 30 组配对原始明细、Wave 1 逐拍一致性校验、Wave 2&3 前缀（10s/16s/20s/30s/60s/120s）、
   关键时刻地图快照（0s/10s/20s/40s/118s）与配对置信区间，并导出样例逐拍轨迹供 GPT 独立重放。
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

from e003_env_and_oracles import (
    evaluate_oracle_constrained_dp,
    evaluate_oracle_move_stay,
    evaluate_oracle_static,
    load_e003_45m_envs,
)
from e003_policies_and_runner import run_multiwave_episode

OUT_DIR = "experiment/E003_持久世界信道场跨热点跨高度迁移与服务价值协同优化_20261125"
LEGACY_Z_EDGES = np.array([0.0, 20.0, 90.0], dtype=np.float64)


def paired_ci95(diffs: List[float]) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    hw = 2.045 * sd / np.sqrt(max(len(arr), 1))
    return m, m - hw, m + hw


def _run_one_perm(args: Tuple[int, Tuple[str, str, str], List[int], List[Dict[str, object]]]) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """单进程执行一个排列下全部 5 种子 × 全部策略，支持多核并行。"""
    p_idx, perm, seeds, policies = args
    envs = load_e003_45m_envs()
    env_seq = [envs[k] for k in perm]
    perm_str = "->".join(perm)
    rows: List[Dict[str, object]] = []
    traces: Dict[str, object] = {}

    for rs in seeds:
        run_seed = 3000 + p_idx * 100 + rs
        for spec in policies:
            pname = str(spec["name"])
            rec = (p_idx == 0 and rs == 0 and pname in ("A0_Reset_V3Legacy", "A1_Persist_E002Legacy", "M_VoxelSpatial_Reset_V4", "Proposed_E003", "B3_Reactive"))
            out = run_multiwave_episode(
                env_seq, spec, wave_dur_s=120.0, users_per_report=15,
                noise_std_db=2.0, detect_thresh_db=-130.0, delay_s=2.0, drop_prob=0.0,
                seed=run_seed, clear_queue_on_wave=bool(spec.get("clear_queue", False)),
                record_trace=rec,
            )
            if rec:
                traces[pname] = out.pop("trace")
            w0, w1, w2 = out["waves"]
            w23_cov = 0.5 * (w1["coverage"] + w2["coverage"])
            w23_p10 = 0.5 * (w1["prefixes"]["10s"] + w2["prefixes"]["10s"])
            w23_p16 = 0.5 * (w1["prefixes"]["16s"] + w2["prefixes"]["16s"])
            w23_p20 = 0.5 * (w1["prefixes"]["20s"] + w2["prefixes"]["20s"])
            w23_p30 = 0.5 * (w1["prefixes"]["30s"] + w2["prefixes"]["30s"])
            w23_p60 = 0.5 * (w1["prefixes"]["60s"] + w2["prefixes"]["60s"])

            def _snap_avg(tkey: str, field: str):
                vals = [w["snapshots"][tkey][field] for w in (w1, w2) if tkey in w["snapshots"]]
                return float(np.mean(vals)) if vals else None

            rows.append({
                "perm": perm_str, "seed": rs, "run_seed": run_seed, "policy": pname,
                "all_cov": out["all_coverage"], "w1_cov": w0["coverage"], "w23_cov": w23_cov,
                "w23_p10": w23_p10, "w23_p16": w23_p16, "w23_p20": w23_p20,
                "w23_p30": w23_p30, "w23_p60": w23_p60,
                "all_rate": out["all_mean_rate_mbps"], "all_p05": out["all_p05_rate_mbps"],
                "all_jain": out["all_jain"], "max_outage_s": out["max_outage_streak_s"],
                "travel_m": out["total_travel_m"], "move_s": out["total_move_time_s"],
                "w23_travel_m": w1["travel_m"] + w2["travel_m"],
                "attempted": out["meas_stats"]["attempted"],
                "delivered": out["meas_stats"]["delivered"],
                "detected": out["meas_stats"]["detected"],
                "censored": out["meas_stats"]["censored"],
                "z0_rho": _snap_avg("0s", "spearman_rho"),
                "z0_best_cov": _snap_avg("0s", "pred_best_true_cov"),
                "z0_regret": _snap_avg("0s", "decision_regret_cov"),
                "z0_mae": _snap_avg("0s", "mae_clipped140_db"),
                "s10_rho": _snap_avg("10s", "spearman_rho"),
                "s10_best_cov": _snap_avg("10s", "pred_best_true_cov"),
                "end_rho": _snap_avg("118s", "spearman_rho"),
                "end_best_cov": _snap_avg("118s", "pred_best_true_cov"),
                "end_mae": _snap_avg("118s", "mae_clipped140_db"),
            })
    return rows, traces


def main() -> None:
    t0 = time.time()
    envs = load_e003_45m_envs()
    perms = list(itertools.permutations(["seed_0", "seed_1", "seed_2"]))
    seeds = [0, 1, 2, 3, 4]

    policies = [
        {"name": "B1_StatModel", "type": "B1_StatModel", "controller": "v4"},
        {"name": "B2_CoarseStatic", "type": "B2_CoarseStatic", "controller": "v4"},
        {"name": "B3_Reactive", "type": "B3_Reactive", "controller": "v4"},
        {"name": "M_DirectObs_V4", "type": "DirectObs", "controller": "v4"},
        {"name": "M_SpatialOnly_V4", "type": "SpatialOnly", "controller": "v4"},
        {
            "name": "A0_Reset_V3Legacy",
            "type": "VoxelSpatial_Reset", "controller": "v3_legacy",
            "unc_mode": "legacy_vox_suppress", "censor_mode": "legacy_exact_140",
            "z_edges": LEGACY_Z_EDGES.tolist(), "clear_queue": True,
        },
        {
            "name": "A1_Persist_E002Legacy",
            "type": "VoxelSpatial_Persist", "controller": "v3_legacy",
            "rho_age": 0.85, "eta_mode": "legacy_unscaled",
            "unc_mode": "legacy_vox_suppress", "censor_mode": "legacy_exact_140",
            "z_edges": LEGACY_Z_EDGES.tolist(), "clear_queue": True,
        },
        {
            "name": "A2_Persist_OnlyEtaFix_V3",
            "type": "VoxelSpatial_Persist", "controller": "v3_legacy",
            "rho_age": 0.90, "eta_mode": "adaptive", "eta_base": 0.45,
            "unc_mode": "legacy_vox_suppress", "censor_mode": "tobit_onesided",
            "clear_queue": False,
        },
        {
            "name": "A3_Persist_OnlyUncFix_V3",
            "type": "VoxelSpatial_Persist", "controller": "v3_legacy",
            "rho_age": 0.90, "eta_mode": "legacy_unscaled",
            "unc_mode": "decomposed_calibrated", "censor_mode": "tobit_onesided",
            "clear_queue": False,
        },
        {
            "name": "A4_Persist_EtaAndUnc_V3",
            "type": "VoxelSpatial_Persist", "controller": "v3_legacy",
            "rho_age": 0.90, "eta_mode": "adaptive", "eta_base": 0.45,
            "unc_mode": "decomposed_calibrated", "censor_mode": "tobit_onesided",
            "clear_queue": False,
        },
        {
            "name": "M_VoxelSpatial_Reset_V4",
            "type": "VoxelSpatial_Reset", "controller": "v4",
            "unc_mode": "decomposed_calibrated", "censor_mode": "tobit_onesided",
            "clear_queue": False,
        },
        {
            "name": "Proposed_E003",
            "type": "VoxelSpatial_Persist", "controller": "v4",
            "rho_age": 0.90, "eta_mode": "adaptive", "eta_base": 0.45,
            "unc_mode": "decomposed_calibrated", "censor_mode": "tobit_onesided",
            "clear_queue": False,
        },
    ]

    # 1. 三类公平全知参考
    oracles = {"StaticOpt": [], "MoveStay": [], "ConstrainedDP": []}
    for perm in perms:
        env_seq = [envs[k] for k in perm]
        st_covs = [evaluate_oracle_static(e)["coverage"] for e in env_seq]
        oracles["StaticOpt"].append({"perm": perm, "all_cov": float(np.mean(st_covs)), "w23_cov": float(np.mean(st_covs[1:]))})

        cur_ms = env_seq[0].coarse_optimal_node()
        ms_covs, ms_rs, ms_ds = [], [], []
        for e in env_seq:
            r_ms = evaluate_oracle_move_stay(e, cur_ms, 120.0)
            ms_covs.append(r_ms["coverage"]); ms_rs.append(r_ms["mean_rate_mbps"]); ms_ds.append(r_ms["travel_m"])
            cur_ms = r_ms["end_node"]
        oracles["MoveStay"].append({
            "perm": perm, "all_cov": float(np.mean(ms_covs)), "w1_cov": ms_covs[0],
            "w23_cov": float(np.mean(ms_covs[1:])), "all_rate": float(np.mean(ms_rs)), "travel_m": float(np.sum(ms_ds))
        })

        cur_dp = env_seq[0].coarse_optimal_node()
        dp_covs, dp_rs, dp_ds = [], [], []
        for e in env_seq:
            r_dp = evaluate_oracle_constrained_dp(e, cur_dp, 120, tick_s=2, move_penalty_per_s=0.015)
            dp_covs.append(r_dp["coverage"]); dp_rs.append(r_dp["mean_rate_mbps"]); dp_ds.append(r_dp["travel_m"])
            cur_dp = r_dp["end_node"]
        oracles["ConstrainedDP"].append({
            "perm": perm, "all_cov": float(np.mean(dp_covs)), "w1_cov": dp_covs[0],
            "w23_cov": float(np.mean(dp_covs[1:])), "all_rate": float(np.mean(dp_rs)), "travel_m": float(np.sum(dp_ds))
        })

    # 2. 双核并行跑全量 6 排列 × 5 种子 = 30 组配对实验
    tasks = [(p_idx, perm, seeds, policies) for p_idx, perm in enumerate(perms)]
    per_run_rows: List[Dict[str, object]] = []
    sample_traces: Dict[str, object] = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for rows_p, traces_p in ex.map(_run_one_perm, tasks):
            per_run_rows.extend(rows_p)
            sample_traces.update(traces_p)

    by_policy: Dict[str, List[Dict[str, object]]] = {p["name"]: [] for p in policies}
    for r in per_run_rows:
        by_policy[str(r["policy"])].append(r)

    # 3. 校验 Wave 1 逐次严格一致性（Reset_V4 vs Proposed_E003）
    w1_diffs = [abs(a["w1_cov"] - b["w1_cov"]) for a, b in zip(by_policy["M_VoxelSpatial_Reset_V4"], by_policy["Proposed_E003"])]
    print(f"Wave 1 exact identity check (Reset_V4 vs Proposed_E003): max_diff = {max(w1_diffs):.12f}")

    # 4. 汇总表与配对检验
    ms_all = float(np.mean([x["all_cov"] for x in oracles["MoveStay"]]))
    dp_all = float(np.mean([x["all_cov"] for x in oracles["ConstrainedDP"]]))
    b2_all = float(np.mean([r["all_cov"] for r in by_policy["B2_CoarseStatic"]]))
    b3_all = float(np.mean([r["all_cov"] for r in by_policy["B3_Reactive"]]))

    print("\n=== E003-A 30-Run Paired Summary (Native Midpoint Settlement, 360s 3-Wave) ===")
    print(f"Oracles: StaticOpt={np.mean([x['all_cov'] for x in oracles['StaticOpt']])*100:.2f}% | "
          f"MoveStay={ms_all*100:.2f}% ({np.mean([x['travel_m'] for x in oracles['MoveStay']]):.0f}m) | "
          f"ConstrainedDP={dp_all*100:.2f}% ({np.mean([x['travel_m'] for x in oracles['ConstrainedDP']]):.0f}m)")
    hdr = f"{'Policy':26s} | {'All%':6s} | {'W1%':6s} | {'W23%':6s} | {'P10%':6s} | {'P20%':6s} | {'P30%':6s} | {'Rate':5s} | {'P05':4s} | {'Dist':6s} | {'0sRho':6s} | {'0sBest':6s} | {'GCR/B2':6s}"
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for spec in policies:
        pn = spec["name"]
        rows = by_policy[pn]
        all_c = float(np.mean([r["all_cov"] for r in rows]))
        w1_c = float(np.mean([r["w1_cov"] for r in rows]))
        w23_c = float(np.mean([r["w23_cov"] for r in rows]))
        p10 = float(np.mean([r["w23_p10"] for r in rows]))
        p16 = float(np.mean([r["w23_p16"] for r in rows]))
        p20 = float(np.mean([r["w23_p20"] for r in rows]))
        p30 = float(np.mean([r["w23_p30"] for r in rows]))
        p60 = float(np.mean([r["w23_p60"] for r in rows]))
        rate = float(np.mean([r["all_rate"] for r in rows]))
        p05 = float(np.mean([r["all_p05"] for r in rows]))
        jain = float(np.mean([r["all_jain"] for r in rows]))
        dist = float(np.mean([r["travel_m"] for r in rows]))

        def _opt_mean(k: str):
            vs = [r[k] for r in rows if r[k] is not None]
            return float(np.mean(vs)) if vs else None

        z0r = _opt_mean("z0_rho")
        z0b = _opt_mean("z0_best_cov")
        z0m = _opt_mean("z0_mae")
        end_r = _opt_mean("end_rho")
        end_b = _opt_mean("end_best_cov")
        end_m = _opt_mean("end_mae")
        gcr_b2 = (all_c - b2_all) / max(ms_all - b2_all, 1e-9) * 100.0
        gcr_b3 = (all_c - b3_all) / max(ms_all - b3_all, 1e-9) * 100.0

        summary[pn] = {
            "all_cov": all_c, "w1_cov": w1_c, "w23_cov": w23_c,
            "w23_p10": p10, "w23_p16": p16, "w23_p20": p20, "w23_p30": p30, "w23_p60": p60,
            "all_rate": rate, "all_p05": p05, "all_jain": jain, "travel_m": dist,
            "w23_travel_m": float(np.mean([r["w23_travel_m"] for r in rows])),
            "max_outage_s": float(np.mean([r["max_outage_s"] for r in rows])),
            "attempted": float(np.mean([r["attempted"] for r in rows])),
            "delivered": float(np.mean([r["delivered"] for r in rows])),
            "detected": float(np.mean([r["detected"] for r in rows])),
            "censored": float(np.mean([r["censored"] for r in rows])),
            "z0_rho": z0r, "z0_best_cov": z0b, "z0_mae": z0m,
            "end_rho": end_r, "end_best_cov": end_b, "end_mae": end_m,
            "gcr_vs_b2_ms_pct": gcr_b2, "gcr_vs_b3_ms_pct": gcr_b3,
        }
        z0r_s = f"{z0r:.4f}" if z0r is not None else "  -   "
        z0b_s = f"{z0b*100:5.2f}%" if z0b is not None else "  -   "
        print(f"{pn:26s} | {all_c*100:5.2f}% | {w1_c*100:5.2f}% | {w23_c*100:5.2f}% | {p10*100:5.2f}% | {p20*100:5.2f}% | {p30*100:5.2f}% | {rate:5.2f} | {p05:4.2f} | {dist:6.1f} | {z0r_s} | {z0b_s} | {gcr_b2:5.1f}%")

    paired_tests = {}
    for base_name in ("M_VoxelSpatial_Reset_V4", "A1_Persist_E002Legacy", "A0_Reset_V3Legacy", "M_SpatialOnly_V4", "B3_Reactive"):
        d_all = [(a["all_cov"] - b["all_cov"]) * 100.0 for a, b in zip(by_policy["Proposed_E003"], by_policy[base_name])]
        d_w23 = [(a["w23_cov"] - b["w23_cov"]) * 100.0 for a, b in zip(by_policy["Proposed_E003"], by_policy[base_name])]
        d_p10 = [(a["w23_p10"] - b["w23_p10"]) * 100.0 for a, b in zip(by_policy["Proposed_E003"], by_policy[base_name])]
        d_p20 = [(a["w23_p20"] - b["w23_p20"]) * 100.0 for a, b in zip(by_policy["Proposed_E003"], by_policy[base_name])]
        d_dist = [a["travel_m"] - b["travel_m"] for a, b in zip(by_policy["Proposed_E003"], by_policy[base_name])]
        m_a, lo_a, hi_a = paired_ci95(d_all)
        m_w, lo_w, hi_w = paired_ci95(d_w23)
        m_p10, lo_p10, hi_p10 = paired_ci95(d_p10)
        m_p20, lo_p20, hi_p20 = paired_ci95(d_p20)
        wins = int(sum(1 for x in d_all if x > 1e-6))
        losses = int(sum(1 for x in d_all if x < -1e-6))
        paired_tests[f"Proposed_E003_vs_{base_name}"] = {
            "all_cov_diff_pp": [m_a, lo_a, hi_a],
            "w23_cov_diff_pp": [m_w, lo_w, hi_w],
            "w23_p10_diff_pp": [m_p10, lo_p10, hi_p10],
            "w23_p20_diff_pp": [m_p20, lo_p20, hi_p20],
            "travel_diff_m": float(np.mean(d_dist)),
            "win_tie_loss": [wins, 30 - wins - losses, losses],
        }
        print(f"Paired Proposed_E003 vs {base_name:23s}: All={m_a:+.2f}pp [{lo_a:+.2f},{hi_a:+.2f}], W23={m_w:+.2f}pp [{lo_w:+.2f},{hi_w:+.2f}], P10={m_p10:+.2f}pp, P20={m_p20:+.2f}pp, Dist={np.mean(d_dist):+.1f}m, W/T/L={wins}/{30-wins-losses}/{losses}")

    with open(os.path.join(OUT_DIR, "E003A_30runs_per_run_ledger.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_run_rows[0].keys()))
        w.writeheader()
        w.writerows(per_run_rows)

    with open(os.path.join(OUT_DIR, "E003A_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "runtime_s": round(time.time() - t0, 2),
            "wave1_max_diff_reset_vs_proposed": float(max(w1_diffs)),
            "oracles": oracles,
            "summary": summary,
            "paired_tests": paired_tests,
        }, f, ensure_ascii=False, indent=2)

    with open(os.path.join(OUT_DIR, "E003A_sample_traces.json"), "w", encoding="utf-8") as f:
        json.dump(sample_traces, f, ensure_ascii=False, indent=2)

    print(f"\nE003-A completed in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
