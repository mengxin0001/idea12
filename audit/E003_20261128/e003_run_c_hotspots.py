#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Idea12 E003-C：独立冻结热点场景（seed_3/4/5）跨区域泛化实验（e003_run_c_hotspots.py）
严格遵循“不在测试热点精图上调参”原则，直接冻结 E003 超参，运行两组配对协议（原生中点结算）：
1. Protocol C1（Dev->Hotspot 跨区域迁移，6 序列 × 3 种子 = 18 组，60s/波次，4 用户稀疏反馈）：
   Wave 1 在 seed_0/1/2 积累世界场，Wave 2&3 切换至未见独立热点 seed_3/4/5。
2. Protocol C2（Dev->Hotspot 15 用户密集反馈，18 组，60s/波次）：检验密集反馈下不退化且省里程。
对比：B2_CoarseStatic, B3_Reactive, M_DirectObs_V4, M_SpatialOnly_V4, M_VoxelSpatial_Reset_V4,
Proposed_E003 与 Oracle_MoveStay / Oracle_ConstrainedDP。
"""

from __future__ import annotations

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np

from e003_env_and_oracles import (
    evaluate_oracle_constrained_dp,
    evaluate_oracle_move_stay,
    load_e003_45m_envs,
)
from e003_policies_and_runner import run_multiwave_episode

OUT_DIR = "experiment/E003_持久世界信道场跨热点跨高度迁移与服务价值协同优化_20261125"


def paired_ci95(diffs: List[float]) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    hw = 2.110 * sd / np.sqrt(max(len(arr), 1))
    return m, m - hw, m + hw


def _run_protocol(args: Tuple[str, List[Tuple[str, str, str]], float, int, List[Dict[str, object]]]) -> Tuple[str, List[Dict[str, object]], Dict[str, float]]:
    proto_name, seqs, wave_dur_s, users_k, policies = args
    envs = load_e003_45m_envs()
    seeds = [0, 1, 2]

    ms_all, ms_w23, dp_all = [], [], []
    for seq in seqs:
        eseq = [envs[k] for k in seq]
        cur_m = eseq[0].coarse_optimal_node()
        cm = []
        for e in eseq:
            r = evaluate_oracle_move_stay(e, cur_m, wave_dur_s)
            cm.append(r["coverage"]); cur_m = r["end_node"]
        ms_all.append(float(np.mean(cm))); ms_w23.append(float(np.mean(cm[1:])))

        cur_d = eseq[0].coarse_optimal_node()
        cd = []
        for e in eseq:
            r = evaluate_oracle_constrained_dp(e, cur_d, int(wave_dur_s), tick_s=2, move_penalty_per_s=0.015)
            cd.append(r["coverage"]); cur_d = r["end_node"]
        dp_all.append(float(np.mean(cd)))

    oracle_stats = {
        "movestay_all": float(np.mean(ms_all)),
        "movestay_w23": float(np.mean(ms_w23)),
        "dp_all": float(np.mean(dp_all)),
    }

    rows: List[Dict[str, object]] = []
    for s_idx, seq in enumerate(seqs):
        eseq = [envs[k] for k in seq]
        seq_str = "->".join(seq)
        for rs in seeds:
            run_seed = 5000 + s_idx * 100 + rs
            for spec in policies:
                out = run_multiwave_episode(
                    eseq, spec, wave_dur_s=wave_dur_s, users_per_report=users_k,
                    noise_std_db=2.0, detect_thresh_db=-130.0, delay_s=2.0, drop_prob=0.0,
                    seed=run_seed, clear_queue_on_wave=False, record_trace=False,
                    snapshot_times_s=(0.0, 10.0, 20.0),
                )
                w0, w1, w2 = out["waves"]
                w23_cov = 0.5 * (w1["coverage"] + w2["coverage"])
                w23_p10 = 0.5 * (w1["prefixes"]["10s"] + w2["prefixes"]["10s"])
                w23_p20 = 0.5 * (w1["prefixes"]["20s"] + w2["prefixes"]["20s"])
                z0r = np.mean([w["snapshots"]["0s"]["spearman_rho"] for w in (w1, w2) if "0s" in w["snapshots"]]) if "0s" in w1["snapshots"] else None
                z0b = np.mean([w["snapshots"]["0s"]["pred_best_true_cov"] for w in (w1, w2) if "0s" in w["snapshots"]]) if "0s" in w1["snapshots"] else None
                z0m = np.mean([w["snapshots"]["0s"]["mae_clipped140_db"] for w in (w1, w2) if "0s" in w["snapshots"]]) if "0s" in w1["snapshots"] else None
                rows.append({
                    "protocol": proto_name, "seq": seq_str, "seed": rs, "policy": spec["name"],
                    "all_cov": out["all_coverage"], "w1_cov": w0["coverage"], "w23_cov": w23_cov,
                    "w23_p10": w23_p10, "w23_p20": w23_p20,
                    "all_rate": out["all_mean_rate_mbps"], "all_p05": out["all_p05_rate_mbps"],
                    "travel_m": out["total_travel_m"], "w23_travel_m": w1["travel_m"] + w2["travel_m"],
                    "z0_rho": None if z0r is None else float(z0r),
                    "z0_best_cov": None if z0b is None else float(z0b),
                    "z0_mae": None if z0m is None else float(z0m),
                })
    return proto_name, rows, oracle_stats


def main() -> None:
    t0 = time.time()
    policies = [
        {"name": "B2_CoarseStatic", "type": "B2_CoarseStatic", "controller": "v4"},
        {"name": "B3_Reactive", "type": "B3_Reactive", "controller": "v4"},
        {"name": "M_DirectObs_V4", "type": "DirectObs", "controller": "v4"},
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

    seqs_dev_to_hs = [
        ("seed_0", "seed_3", "seed_5"),
        ("seed_1", "seed_4", "seed_5"),
        ("seed_2", "seed_5", "seed_3"),
        ("seed_0", "seed_5", "seed_4"),
        ("seed_1", "seed_3", "seed_4"),
        ("seed_2", "seed_4", "seed_3"),
    ]
    tasks = [
        ("C1_DevToHotspot_60s_4u", seqs_dev_to_hs, 60.0, 4, policies),
        ("C2_DevToHotspot_60s_15u", seqs_dev_to_hs, 60.0, 15, policies),
    ]

    all_rows: List[Dict[str, object]] = []
    summary = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for pname, rows, orac in ex.map(_run_protocol, tasks):
            all_rows.extend(rows)
            by_p = {p["name"]: [r for r in rows if r["policy"] == p["name"]] for p in policies}
            p_sum = {"oracles": orac, "policies": {}, "paired_tests": {}}
            print(f"\n=== E003-C {pname} (18 Paired Runs, Frozen seed_3/4/5) ===")
            print(f"Oracles: MoveStay All={orac['movestay_all']*100:.2f}% (W23={orac['movestay_w23']*100:.2f}%) | ConstrainedDP All={orac['dp_all']*100:.2f}%")
            for p in policies:
                pn = p["name"]
                rs = by_p[pn]
                ac = float(np.mean([r["all_cov"] for r in rs]))
                w23 = float(np.mean([r["w23_cov"] for r in rs]))
                p10 = float(np.mean([r["w23_p10"] for r in rs]))
                p20 = float(np.mean([r["w23_p20"] for r in rs]))
                dist = float(np.mean([r["travel_m"] for r in rs]))
                w23_d = float(np.mean([r["w23_travel_m"] for r in rs]))
                rate = float(np.mean([r["all_rate"] for r in rs]))
                z0r = [r["z0_rho"] for r in rs if r["z0_rho"] is not None]
                z0b = [r["z0_best_cov"] for r in rs if r["z0_best_cov"] is not None]
                z0m = [r["z0_mae"] for r in rs if r["z0_mae"] is not None]
                p_sum["policies"][pn] = {
                    "all_cov": ac, "w23_cov": w23, "w23_p10": p10, "w23_p20": p20,
                    "all_rate": rate, "travel_m": dist, "w23_travel_m": w23_d,
                    "z0_rho": float(np.mean(z0r)) if z0r else None,
                    "z0_best_cov": float(np.mean(z0b)) if z0b else None,
                    "z0_mae": float(np.mean(z0m)) if z0m else None,
                }
                zr_s = f"{np.mean(z0r):.4f}" if z0r else "  -   "
                zb_s = f"{np.mean(z0b)*100:5.2f}%" if z0b else "  -   "
                zm_s = f"{np.mean(z0m):5.2f}dB" if z0m else "   -   "
                print(f"  {pn:24s} | All={ac*100:5.2f}% | W23={w23*100:5.2f}% | P10={p10*100:5.2f}% | P20={p20*100:5.2f}% | Dist={dist:6.1f}m | 0sRho={zr_s} | 0sBest={zb_s} | 0sMAE={zm_s}")

            for base in ("M_VoxelSpatial_Reset_V4", "M_SpatialOnly_V4", "B2_CoarseStatic", "B3_Reactive"):
                d_w23 = [(a["w23_cov"] - b["w23_cov"]) * 100.0 for a, b in zip(by_p["Proposed_E003"], by_p[base])]
                d_all = [(a["all_cov"] - b["all_cov"]) * 100.0 for a, b in zip(by_p["Proposed_E003"], by_p[base])]
                d_dist = [a["travel_m"] - b["travel_m"] for a, b in zip(by_p["Proposed_E003"], by_p[base])]
                mw, low, hiw = paired_ci95(d_w23)
                ma, loa, hia = paired_ci95(d_all)
                p_sum["paired_tests"][f"Proposed_vs_{base}"] = {
                    "all_diff_pp": [ma, loa, hia], "w23_diff_pp": [mw, low, hiw],
                    "travel_diff_m": float(np.mean(d_dist)),
                }
                print(f"  Paired Proposed vs {base:23s}: All={ma:+.2f}pp [{loa:+.2f},{hia:+.2f}], W23={mw:+.2f}pp [{low:+.2f},{hiw:+.2f}], Dist={np.mean(d_dist):+.1f}m")
            summary[pname] = p_sum

    with open(os.path.join(OUT_DIR, "E003C_hotspots_per_run_ledger.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(os.path.join(OUT_DIR, "E003C_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"runtime_s": round(time.time() - t0, 2), "protocols": summary}, f, ensure_ascii=False, indent=2)

    print(f"\nE003-C completed in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
