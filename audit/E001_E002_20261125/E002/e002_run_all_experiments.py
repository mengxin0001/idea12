# -*- coding: utf-8 -*-
"""Idea12 E002 全量实验主控脚本：
- E002-A: 单波次 Proposed V3 (VoxelSLF + SpatialKernel + Gap-Aware) 对标 E001 V2
- E002-B: 3-Wave 跨波次动态用户群切换 360s 连续闭环（6种全排列 × 5配对种子 = 30组真实 RT 闭环）
- E002-C: 单机总回传容量约束敏感性（C_bh in {inf, 120, 90, 60} Mbps）
"""

from __future__ import annotations

from collections import deque
import csv
from itertools import permutations
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/working_dir/c_2b4c441a43b557c8")
ASSET_DIR = ROOT / "idea12_assets"
DATA_DIR = ASSET_DIR / "data" / "e001"
E001_DIR = ROOT / "experiment" / "E001_粗先验信道地图持续修正与空中基站部署_20261125"
E002_DIR = ROOT / "experiment" / "E002_跨波次动态用户持续CKM迁移与回传约束闭环_20261125"

sys.path.insert(0, str(ASSET_DIR / "scripts" / "e001"))
from numpy_placement import rate_matrix, select_site
sys.path.insert(0, str(E001_DIR))
from e001_stage1_audit import build_adjacency, load_layout
from e001_stage3_closed_loop import (
    calc_gcr,
    compute_episode_metrics,
    precompute_all_pairs_shortest,
    settle_step_subrates,
    soft_site_utility,
)
sys.path.insert(0, str(E002_DIR))
from e002_core_persistent_ckm import (
    PersistentWorldVoxelCKM,
    apply_backhaul_cap,
    select_v3_next_node,
)


def settle_step_with_backhaul(fine_gain_db: np.ndarray, u: int, v: int, backhaul_mbps: float | None = None) -> np.ndarray:
    """连续路径线性功率插值结算，并施加单机总回传容量约束。"""
    sub = settle_step_subrates(fine_gain_db, u, v, n_substeps=10)
    if backhaul_mbps is not None and np.isfinite(backhaul_mbps):
        sub = apply_backhaul_cap(sub, backhaul_mbps=backhaul_mbps)
    return sub


def solve_wave_movestay_oracle(
    fine_gain_db: np.ndarray,
    dist_mat: np.ndarray,
    next_hop: np.ndarray,
    planning_mask: np.ndarray,
    start_idx: int,
    duration_s: int,
    backhaul_mbps: float | None = None,
    threshold_mbps: float = 5.0,
) -> tuple[np.ndarray, list[int], int]:
    """求解单波次内从任意连续起点 start_idx 出发的物理可达赴优悬停全知参考。"""
    n_steps = duration_s // 2
    valid_ids = np.flatnonzero(planning_mask)
    best_cov, best_rate = -1.0, -1.0
    best_pack = None
    for g_t_raw in valid_ids:
        g_t = int(g_t_raw)
        if int(dist_mat[start_idx, g_t]) > n_steps:
            continue
        cur = int(start_idx)
        traj = [cur]
        subs = []
        for _ in range(n_steps):
            nxt = int(next_hop[cur, g_t]) if cur != g_t else cur
            subs.append(settle_step_with_backhaul(fine_gain_db, cur, nxt, backhaul_mbps=backhaul_mbps))
            traj.append(nxt)
            cur = nxt
        tl = np.concatenate(subs, axis=1)
        cov = float(np.mean(tl >= threshold_mbps))
        mr = float(np.mean(tl))
        if (cov > best_cov + 1e-12) or (abs(cov - best_cov) <= 1e-12 and mr > best_rate):
            best_cov, best_rate = cov, mr
            best_pack = (tl, traj, g_t)
    return best_pack


def run_multiwave_episode(
    policy_name: str,
    wave_order: tuple[int, ...],
    layouts_data: dict[int, dict],
    adj: list[list[int]],
    dist_mat: np.ndarray,
    next_hop: np.ndarray,
    start_idx: int,
    wave_duration_s: int,
    rng_seed: int,
    noise_std_db: float = 2.0,
    report_delay_steps: int = 1,
    censor_thresh_db: float = -130.0,
    backhaul_mbps: float | None = None,
) -> dict:
    """运行多波次连续服务闭环（支持单波次 len==1 或三波次 len==3）。"""
    rng = np.random.default_rng(rng_seed)
    wave_steps = wave_duration_s // 2
    pmask = layouts_data[wave_order[0]]["planning_mask"].astype(bool)
    valid_ids = np.flatnonzero(pmask)
    abs_xyz = layouts_data[wave_order[0]]["abs_grid_xyz"]

    ckm_mode_map = {
        "B2_CoarseReinit": "CoarseStatic",
        "M_SpatialOnly": "SpatialOnly",
        "M_VoxelSpatial_Reset": "VoxelSpatial_Reset",
        "Proposed_VoxelSpatial_Persist": "VoxelSpatial_Persist",
    }
    updater = None
    if policy_name in ckm_mode_map:
        updater = PersistentWorldVoxelCKM(ckm_mode_map[policy_name], abs_xyz)

    cur = int(start_idx)
    full_traj = [cur]
    wave_metrics = []
    warm_start_ranks = []
    decision_times_ms = []
    total_meas = 0

    for w_i, layout_id in enumerate(wave_order):
        d = layouts_data[layout_id]
        g_c, g_f = d["coarse_gain_db"], d["fine_gain_db"]
        f_nopath = d["fine_no_path_mask"].astype(bool)
        M = g_c.shape[0]
        u_all = np.arange(M, dtype=int)

        if policy_name == "Oracle_MultiWave":
            tl, w_traj, _ = solve_wave_movestay_oracle(
                g_f, dist_mat, next_hop, pmask, cur, wave_duration_s, backhaul_mbps=backhaul_mbps
            )
            wm = compute_episode_metrics(tl, w_traj, 0, [0.0])
            wave_metrics.append(wm)
            full_traj.extend(w_traj[1:])
            cur = w_traj[-1]
            continue

        # 切换新一波次用户（Persist 模式会自动将上一波次沉淀入世界体素库）
        if updater is not None:
            updater.set_wave_users(g_c, d["gt_xyz"], commit_prev_wave=(w_i > 0))
            # 记录刚切换瞬间（0 条新用户测量！）的零样本热启动候选排序精度
            pred0, _ = updater.predict()
            r_p0 = apply_backhaul_cap(rate_matrix(pred0[:, valid_ids]), backhaul_mbps=backhaul_mbps)
            r_t0 = apply_backhaul_cap(rate_matrix(g_f[:, valid_ids]), backhaul_mbps=backhaul_mbps)
            sc_p0 = np.mean(r_p0 >= 5.0, axis=0) + 1e-3 * np.mean(r_p0, axis=0)
            sc_t0 = np.mean(r_t0 >= 5.0, axis=0) + 1e-3 * np.mean(r_t0, axis=0)
            rho0, _ = spearmanr(sc_p0, sc_t0)
            best_pred_cov0 = 100.0 * float(np.mean(r_t0[:, int(np.argmax(sc_p0))] >= 5.0))
            warm_start_ranks.append({
                "wave": w_i + 1,
                "layout": f"seed_{layout_id}",
                "zero_shot_spearman": round(float(rho0), 4),
                "zero_shot_best_true_cov_pct": round(best_pred_cov0, 2),
            })

        # 每波次重置反应式记忆（因换了全新地面用户）
        gt_center = np.mean(d["gt_xyz"][:, :2], axis=0)
        dist_to_center = np.linalg.norm(abs_xyz[:, :2] - gt_center[None, :], axis=1)
        reactive_scores, reactive_counts = {}, {}
        reactive_best_node, reactive_best_score, reactive_no_improve = cur, -1.0, 0
        reactive_returning = False
        reactive_explore_budget = max(12, wave_steps // 3)

        # 每波次粗图目标（供 B2_CoarseReinit 使用）
        r_c_bh = apply_backhaul_cap(rate_matrix(g_c), backhaul_mbps=backhaul_mbps)
        coarse_target = select_site(r_c_bh, "coverage", allowed=pmask, threshold_mbps=5.0)

        report_queue: deque = deque()
        wave_visited = {cur}
        wave_traj = [cur]
        wave_subs = []
        locked_goal = cur

        for step in range(wave_steps):
            # 1. 因果采样
            raw_true = g_f[:, cur]
            noise = rng.normal(0.0, noise_std_db, size=M) if noise_std_db > 0 else np.zeros(M)
            y_meas = raw_true + noise
            censored = f_nopath[:, cur] | (y_meas < censor_thresh_db)
            y_rep = np.where(censored, -140.0, y_meas)
            total_meas += M
            report_queue.append((step + report_delay_steps, cur, u_all, y_rep, censored))

            # 2. 接收已到达因果报告
            while report_queue and report_queue[0][0] <= step:
                _, m_node, m_uids, m_vals, m_cen = report_queue.popleft()
                if updater is not None and policy_name != "B2_CoarseReinit":
                    updater.add_measurements(m_node, m_uids, m_vals, m_cen)
                r_obs = apply_backhaul_cap(rate_matrix(m_vals[:, None]), backhaul_mbps=backhaul_mbps)
                sc_obs = float(soft_site_utility(r_obs)[0])
                oc = reactive_counts.get(m_node, 0)
                os_v = reactive_scores.get(m_node, 0.0)
                ns = (os_v * oc + sc_obs) / (oc + 1)
                reactive_scores[m_node] = ns
                reactive_counts[m_node] = oc + 1
                if ns > reactive_best_score + 1e-4:
                    reactive_best_score = ns
                    reactive_best_node = m_node
                    reactive_no_improve = 0
                else:
                    reactive_no_improve += 1

            # 3. 决策
            t0 = time.perf_counter()
            rem = wave_steps - step
            if policy_name == "B2_CoarseReinit":
                nxt = int(next_hop[cur, coarse_target]) if cur != coarse_target else cur
            elif policy_name == "B3_Reactive_Reset":
                if (not reactive_returning) and (len(wave_visited) < reactive_explore_budget) and (reactive_no_improve < 8) and (rem > 10):
                    unvis_nbrs = [v for v in adj[cur] if pmask[v] and v not in wave_visited]
                    if unvis_nbrs:
                        unvis_nbrs.sort(key=lambda v: dist_to_center[v])
                        nxt = int(unvis_nbrs[0])
                    else:
                        unvis_all = [int(v) for v in valid_ids if int(v) not in wave_visited]
                        if unvis_all:
                            tgt = min(unvis_all, key=lambda v: dist_mat[cur, v] * 20.0 + 0.5 * dist_to_center[v])
                            nxt = int(next_hop[cur, tgt])
                        else:
                            reactive_returning = True
                            nxt = int(next_hop[cur, reactive_best_node]) if cur != reactive_best_node else cur
                else:
                    reactive_returning = True
                    nxt = int(next_hop[cur, reactive_best_node]) if cur != reactive_best_node else cur
            else:
                nxt, locked_goal = select_v3_next_node(
                    cur, locked_goal, updater, dist_mat, next_hop, valid_ids,
                    wave_visited, rem, step, wave_steps, backhaul_mbps=backhaul_mbps
                )
            decision_times_ms.append((time.perf_counter() - t0) * 1000.0)

            # 4. 真实连续结算
            wave_subs.append(settle_step_with_backhaul(g_f, cur, nxt, backhaul_mbps=backhaul_mbps))
            cur = nxt
            wave_traj.append(cur)
            full_traj.append(cur)
            wave_visited.add(cur)

        tl = np.concatenate(wave_subs, axis=1)
        wm = compute_episode_metrics(tl, wave_traj, M * wave_steps, decision_times_ms[-wave_steps:])
        wave_metrics.append(wm)

    # 聚合整段多波次指标
    overall = {
        "coverage_pct": round(float(np.mean([w["coverage_pct"] for w in wave_metrics])), 3),
        "mean_rate_mbps": round(float(np.mean([w["mean_rate_mbps"] for w in wave_metrics])), 3),
        "p5_user_rate_mbps": round(float(np.mean([w["p5_user_rate_mbps"] for w in wave_metrics])), 3),
        "travel_dist_m": round(float(np.sum([w["travel_dist_m"] for w in wave_metrics])), 1),
        "wave1_cov_pct": wave_metrics[0]["coverage_pct"],
        "wave2_cov_pct": wave_metrics[1]["coverage_pct"] if len(wave_metrics) > 1 else None,
        "wave3_cov_pct": wave_metrics[2]["coverage_pct"] if len(wave_metrics) > 2 else None,
        "wave23_cov_pct": round(float(np.mean([w["coverage_pct"] for w in wave_metrics[1:]])), 3) if len(wave_metrics) > 1 else None,
        "wave23_dist_m": round(float(np.sum([w["travel_dist_m"] for w in wave_metrics[1:]])), 1) if len(wave_metrics) > 1 else None,
        "decision_ms_p95": round(float(np.percentile(decision_times_ms, 95)) if decision_times_ms else 0.0, 3),
        "warm_start": warm_start_ranks,
    }
    return {"overall": overall, "wave_metrics": wave_metrics, "trajectory": full_traj}


def main():
    meta = json.loads((DATA_DIR / "e001_meta.json").read_text(encoding="utf-8"))
    layouts_data = {s: load_layout(s) for s in [0, 1, 2]}
    adj = build_adjacency(len(layouts_data[0]["abs_grid_xyz"]), layouts_data[0]["flyable_edges"])
    pmask = layouts_data[0]["planning_mask"].astype(bool)
    dist_mat, next_hop = precompute_all_pairs_shortest(adj, pmask)
    starts = {s: int(meta["reachable_precheck"][s]["coarse_idx"]) for s in [0, 1, 2]}

    t0 = time.perf_counter()
    out_all = {"E002_A_single_wave_v3": {}, "E002_B_multiwave_360s": {}, "E002_C_backhaul_sensitivity": {}}

    # ==================== E002-A: 单波次 V3 升级验证（120s & 300s realistic, 10 seeds）====================
    for dur in [120, 300]:
        per_layout = {}
        covs, rates, dists = [], [], []
        for s in [0, 1, 2]:
            runs = [
                run_multiwave_episode(
                    "Proposed_VoxelSpatial_Persist", (s,), layouts_data, adj, dist_mat, next_hop,
                    starts[s], dur, rng_seed=2000 * s + rs
                )["overall"]
                for rs in range(10)
            ]
            c_m = round(float(np.mean([x["coverage_pct"] for x in runs])), 3)
            c_sd = round(float(np.std([x["coverage_pct"] for x in runs], ddof=1)), 3)
            r_m = round(float(np.mean([x["mean_rate_mbps"] for x in runs])), 3)
            d_m = round(float(np.mean([x["travel_dist_m"] for x in runs])), 1)
            per_layout[f"seed_{s}"] = {"coverage_pct": c_m, "coverage_sd": c_sd, "mean_rate_mbps": r_m, "travel_dist_m": d_m}
            covs.append(c_m); rates.append(r_m); dists.append(d_m)
        out_all["E002_A_single_wave_v3"][f"{dur}s_realistic"] = {
            "macro_avg": {
                "coverage_pct": round(float(np.mean(covs)), 3),
                "mean_rate_mbps": round(float(np.mean(rates)), 3),
                "travel_dist_m": round(float(np.mean(dists)), 1),
            },
            "layouts": per_layout,
        }

    # ==================== E002-B: 3-Wave 跨波次动态用户切换 360s（6排列 × 5种子 = 30组）====================
    mw_policies = [
        "B2_CoarseReinit",
        "B3_Reactive_Reset",
        "M_SpatialOnly",
        "M_VoxelSpatial_Reset",
        "Proposed_VoxelSpatial_Persist",
        "Oracle_MultiWave",
    ]
    all_perms = list(permutations([0, 1, 2]))  # 6 permutations
    mw_seeds = list(range(5))
    mw_agg = {p: [] for p in mw_policies}
    mw_csv_rows = []

    for perm in all_perms:
        perm_str = "->".join(f"S{i}" for i in perm)
        for p_name in mw_policies:
            seeds_use = [0] if p_name in ("B2_CoarseReinit", "Oracle_MultiWave") else mw_seeds
            runs = [
                run_multiwave_episode(
                    p_name, perm, layouts_data, adj, dist_mat, next_hop,
                    starts[perm[0]], 120, rng_seed=3000 + 100 * all_perms.index(perm) + rs
                )["overall"]
                for rs in seeds_use
            ]
            cov_m = round(float(np.mean([x["coverage_pct"] for x in runs])), 3)
            w1_m = round(float(np.mean([x["wave1_cov_pct"] for x in runs])), 3)
            w23_m = round(float(np.mean([x["wave23_cov_pct"] for x in runs])), 3)
            r_m = round(float(np.mean([x["mean_rate_mbps"] for x in runs])), 3)
            d_m = round(float(np.mean([x["travel_dist_m"] for x in runs])), 1)
            d23_m = round(float(np.mean([x["wave23_dist_m"] for x in runs])), 1)
            # 统计 Wave 2 & 3 零样本热启动排序 Spearman 与最优预测覆盖率
            ws_rho23, ws_best23 = None, None
            if runs[0]["warm_start"]:
                ws_rho23 = round(float(np.mean([w["zero_shot_spearman"] for x in runs for w in x["warm_start"] if w["wave"] >= 2])), 4)
                ws_best23 = round(float(np.mean([w["zero_shot_best_true_cov_pct"] for x in runs for w in x["warm_start"] if w["wave"] >= 2])), 2)

            rec = {
                "perm": perm_str, "policy": p_name,
                "coverage_pct": cov_m, "wave1_cov_pct": w1_m, "wave23_cov_pct": w23_m,
                "mean_rate_mbps": r_m, "travel_dist_m": d_m, "wave23_dist_m": d23_m,
                "ws23_spearman": ws_rho23, "ws23_best_true_cov_pct": ws_best23,
            }
            mw_agg[p_name].append(rec)
            mw_csv_rows.append(rec)

    mw_macro = {}
    b2_w23 = float(np.mean([x["wave23_cov_pct"] for x in mw_agg["B2_CoarseReinit"]]))
    b3_w23 = float(np.mean([x["wave23_cov_pct"] for x in mw_agg["B3_Reactive_Reset"]]))
    or_w23 = float(np.mean([x["wave23_cov_pct"] for x in mw_agg["Oracle_MultiWave"]]))
    b2_all = float(np.mean([x["coverage_pct"] for x in mw_agg["B2_CoarseReinit"]]))
    b3_all = float(np.mean([x["coverage_pct"] for x in mw_agg["B3_Reactive_Reset"]]))
    or_all = float(np.mean([x["coverage_pct"] for x in mw_agg["Oracle_MultiWave"]]))

    for p_name in mw_policies:
        lst = mw_agg[p_name]
        c_all = round(float(np.mean([x["coverage_pct"] for x in lst])), 3)
        c_w23 = round(float(np.mean([x["wave23_cov_pct"] for x in lst])), 3)
        mw_macro[p_name] = {
            "coverage_pct": c_all,
            "wave1_cov_pct": round(float(np.mean([x["wave1_cov_pct"] for x in lst])), 3),
            "wave23_cov_pct": c_w23,
            "mean_rate_mbps": round(float(np.mean([x["mean_rate_mbps"] for x in lst])), 3),
            "travel_dist_m": round(float(np.mean([x["travel_dist_m"] for x in lst])), 1),
            "wave23_dist_m": round(float(np.mean([x["wave23_dist_m"] for x in lst])), 1),
            "ws23_spearman": round(float(np.mean([x["ws23_spearman"] for x in lst])), 4) if lst[0]["ws23_spearman"] is not None else None,
            "ws23_best_true_cov_pct": round(float(np.mean([x["ws23_best_true_cov_pct"] for x in lst])), 2) if lst[0]["ws23_best_true_cov_pct"] is not None else None,
            "gcr_all_vs_b2": calc_gcr(c_all, b2_all, or_all) if p_name != "Oracle_MultiWave" else None,
            "gcr_all_vs_b3": calc_gcr(c_all, b3_all, or_all) if p_name != "Oracle_MultiWave" else None,
            "gcr_w23_vs_b2": calc_gcr(c_w23, b2_w23, or_w23) if p_name != "Oracle_MultiWave" else None,
            "gcr_w23_vs_b3": calc_gcr(c_w23, b3_w23, or_w23) if p_name != "Oracle_MultiWave" else None,
        }
    out_all["E002_B_multiwave_360s"] = {"macro_avg": mw_macro, "per_perm": mw_csv_rows}

    # ==================== E002-C: 回传总容量约束敏感性（120s realistic, 5 seeds）====================
    bh_caps = [None, 120.0, 90.0, 60.0]
    bh_policies = ["B2_CoarseReinit", "B3_Reactive_Reset", "Proposed_VoxelSpatial_Persist", "Oracle_MultiWave"]
    for bh in bh_caps:
        bh_label = "Unlimited" if bh is None else f"{int(bh)}Mbps"
        bh_res = {}
        for p_name in bh_policies:
            covs, rates, dists = [], [], []
            seeds_use = [0] if p_name in ("B2_CoarseReinit", "Oracle_MultiWave") else list(range(5))
            for s in [0, 1, 2]:
                runs = [
                    run_multiwave_episode(
                        p_name, (s,), layouts_data, adj, dist_mat, next_hop,
                        starts[s], 120, rng_seed=5000 * s + rs, backhaul_mbps=bh
                    )["overall"]
                    for rs in seeds_use
                ]
                covs.append(float(np.mean([x["coverage_pct"] for x in runs])))
                rates.append(float(np.mean([x["mean_rate_mbps"] for x in runs])))
                dists.append(float(np.mean([x["travel_dist_m"] for x in runs])))
            bh_res[p_name] = {
                "coverage_pct": round(float(np.mean(covs)), 3),
                "mean_rate_mbps": round(float(np.mean(rates)), 3),
                "travel_dist_m": round(float(np.mean(dists)), 1),
            }
        b2_c = bh_res["B2_CoarseReinit"]["coverage_pct"]
        b3_c = bh_res["B3_Reactive_Reset"]["coverage_pct"]
        or_c = bh_res["Oracle_MultiWave"]["coverage_pct"]
        pr_c = bh_res["Proposed_VoxelSpatial_Persist"]["coverage_pct"]
        bh_res["Proposed_GCR_vs_B2"] = calc_gcr(pr_c, b2_c, or_c)
        bh_res["Proposed_GCR_vs_B3"] = calc_gcr(pr_c, b3_c, or_c)
        out_all["E002_C_backhaul_sensitivity"][bh_label] = bh_res

    out_all["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (E002_DIR / "E002_all_results.json").write_text(json.dumps(out_all, ensure_ascii=False, indent=2), encoding="utf-8")
    with (E002_DIR / "E002_multiwave_30runs_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(mw_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(mw_csv_rows)

    print(f"=== E002 全部实验完成（耗时 {out_all['elapsed_s']}s）===")
    print("\n--- E002-A: 单波次 V3 升级（VoxelSLF + SpatialKernel + Gap-Aware, 10 种子）---")
    for dk, blk in out_all["E002_A_single_wave_v3"].items():
        m = blk["macro_avg"]
        print(f"  [{dk}] MacroAvg: Cov={m['coverage_pct']:.2f}%, Rate={m['mean_rate_mbps']:.3f}Mbps, Dist={m['travel_dist_m']:.1f}m")
        for s in [0, 1, 2]:
            ls = blk["layouts"][f"seed_{s}"]
            print(f"     seed_{s}: Cov={ls['coverage_pct']:.2f}±{ls['coverage_sd']:.2f}%, Rate={ls['mean_rate_mbps']:.3f}Mbps, Dist={ls['travel_dist_m']:.0f}m")

    print("\n--- E002-B: 3-Wave 跨波次动态用户切换（360s, 6排列×5种子=30组真实闭环）---")
    print(f"{'Policy':<30} | {'AllCov%':>7} | {'W1%':>6} | {'W2&3%':>6} | {'Rate':>6} | {'Dist':>6} | {'W23Dist':>7} | {'0ShotRho':>8} | {'0ShotBest':>9} | {'GCR_W23/B3':>10}")
    for p_name in mw_policies:
        m = mw_macro[p_name]
        print(
            f"{p_name:<30} | {m['coverage_pct']:7.2f} | {m['wave1_cov_pct']:6.2f} | {m['wave23_cov_pct']:6.2f} | "
            f"{m['mean_rate_mbps']:6.3f} | {m['travel_dist_m']:6.1f} | {m['wave23_dist_m']:7.1f} | "
            f"{str(m['ws23_spearman'] or '-'):>8} | {str(m['ws23_best_true_cov_pct'] or '-'):>9} | {str(m['gcr_w23_vs_b3'] or '-'):>10}"
        )

    print("\n--- E002-C: 回传容量约束敏感性（120s 现实条件, 5种子）---")
    for bh_label, r in out_all["E002_C_backhaul_sensitivity"].items():
        print(
            f"  [{bh_label:<9}] B2={r['B2_CoarseReinit']['coverage_pct']:.2f}% | "
            f"B3={r['B3_Reactive_Reset']['coverage_pct']:.2f}% | "
            f"PropV3={r['Proposed_VoxelSpatial_Persist']['coverage_pct']:.2f}% ({r['Proposed_VoxelSpatial_Persist']['mean_rate_mbps']:.2f}Mbps, {r['Proposed_VoxelSpatial_Persist']['travel_dist_m']:.0f}m) | "
            f"Oracle={r['Oracle_MultiWave']['coverage_pct']:.2f}% | GCR/B2={r['Proposed_GCR_vs_B2']}%, GCR/B3={r['Proposed_GCR_vs_B3']}%"
        )


if __name__ == "__main__":
    main()
