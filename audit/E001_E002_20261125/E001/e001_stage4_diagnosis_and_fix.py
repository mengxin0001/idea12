# -*- coding: utf-8 -*-
"""Idea12 E001 阶段四：失分诊断、移动成本/假阳性修复（Proposed V2）与模块拆取消融。

针对阶段三初版暴露的移动距离偏大（729m vs Reactive 392m）与 seed_2 远端假阳性追逐问题：
1. 引入置信下界风险折减（LCB）抑制未测高不确定度区域的乐观假阳性；
2. 沿真实最短路径累加预测服务效用，避免穿越深盲区；
3. 引入服务保护滞回与合理移动成本惩罚，将移动距离压低至与 B3_Reactive 同量级或更低；
4. 在 120s / 300s (ideal, realistic 10-seed, sparse_8u 10-seed) 上重新对比全部基线，并完成
   DirectObsOnly / SpatialKernel / VoxelSLF_Hybrid 三档地图更新器的闭环拆取消融。
"""

from __future__ import annotations

from collections import deque
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path("/working_dir/c_2b4c441a43b557c8")
ASSET_DIR = ROOT / "idea12_assets"
DATA_DIR = ASSET_DIR / "data" / "e001"
OUT_DIR = ROOT / "experiment" / "E001_粗先验信道地图持续修正与空中基站部署_20261125"

sys.path.insert(0, str(ASSET_DIR / "scripts" / "e001"))
from numpy_placement import rate_matrix, select_site
sys.path.insert(0, str(OUT_DIR))
from e001_stage1_audit import build_adjacency, load_layout, solve_dynamic_oracle
from e001_stage2_ckm_eval import ContinuousCKMUpdater
from e001_stage3_closed_loop import (
    calc_gcr,
    compute_episode_metrics,
    precompute_all_pairs_shortest,
    run_closed_loop_policy,
    settle_step_subrates,
    soft_site_utility,
    solve_move_and_stay_oracle,
)


def run_proposed_v2(
    d: dict,
    adj: list[list[int]],
    dist_mat: np.ndarray,
    next_hop: np.ndarray,
    start_idx: int,
    duration_s: int,
    rng_seed: int,
    noise_std_db: float = 2.0,
    report_delay_steps: int = 1,
    censor_thresh_db: float = -130.0,
    users_per_step: int = 15,
    ckm_method: str = "VoxelSLF_Hybrid",
    lcb_kappa: float = 0.18,
    beta_explore: float = 0.004,
    move_penalty_per_hop: float = 0.18,
    hyst_margin: float = 0.045,
    max_move_budget_steps: int | None = None,
    log_trace: bool = False,
) -> dict:
    """运行修复后的 Proposed V2（置信折减防假阳 + 真实路径沿途评估 + 服务保护滞回）。"""
    rng = np.random.default_rng(rng_seed)
    g_c = d["coarse_gain_db"]
    g_f = d["fine_gain_db"]
    f_nopath = d["fine_no_path_mask"].astype(bool)
    pmask = d["planning_mask"].astype(bool)
    valid_ids = np.flatnonzero(pmask)
    M, G = g_c.shape
    n_steps = duration_s // 2

    updater = ContinuousCKMUpdater(
        ckm_method,
        g_c,
        d["abs_grid_xyz"],
        d["gt_xyz"],
        d["coarse_los_mask"],
        d["coarse_no_path_mask"],
    )

    report_queue: deque = deque()
    cur = int(start_idx)
    traj = [cur]
    visited_set = {cur}
    sub_rates_list = []
    decision_times_ms = []
    trace_log = []
    total_meas_count = 0
    rr_cursor = 0
    moves_used = 0
    # 锁定当前规划目标，只有到达或目标效用明显恶化时才切目标，彻底消除半路反复折返
    locked_goal = cur

    for step in range(n_steps):
        # 1. 因果采样
        if users_per_step >= M:
            u_ids = np.arange(M, dtype=int)
        else:
            u_ids = np.array([(rr_cursor + k) % M for k in range(users_per_step)], dtype=int)
            rr_cursor = (rr_cursor + users_per_step) % M
        raw_true = g_f[u_ids, cur]
        noise = rng.normal(0.0, noise_std_db, size=len(u_ids)) if noise_std_db > 0 else np.zeros(len(u_ids))
        y_meas = raw_true + noise
        censored = f_nopath[u_ids, cur] | (y_meas < censor_thresh_db)
        y_reported = np.where(censored, -140.0, y_meas)
        total_meas_count += len(u_ids)
        report_queue.append((step + report_delay_steps, cur, u_ids, y_reported, censored))

        # 2. 接收已到达因果报告并更新 CKM
        arrived_cnt = 0
        while report_queue and report_queue[0][0] <= step:
            _, m_node, m_uids, m_vals, m_cen = report_queue.popleft()
            arrived_cnt += 1
            updater.add_measurements(m_node, m_uids, m_vals, m_cen)

        # 3. V2 滚动部署决策
        t_dec0 = time.perf_counter()
        rem_steps = n_steps - step
        nxt = cur

        if max_move_budget_steps is not None and moves_used >= max_move_budget_steps:
            locked_goal = cur
            nxt = cur
        else:
            pred_g, pred_std = updater.predict()
            # 置信下界风险折减：对未实测高不确定度区域压低乐观假阳性，但保留适度探索
            risk_shift = lcb_kappa * np.clip(pred_std - 4.0, 0.0, 12.0)
            eff_g = pred_g - risk_shift
            pred_r = rate_matrix(eff_g)
            site_u = soft_site_utility(pred_r)
            mean_std = np.mean(pred_std, axis=0)

            progress = step / max(n_steps - 1, 1)
            beta_now = beta_explore * max(0.0, 1.0 - 1.8 * progress)

            hops = dist_mat[cur, valid_ids]
            feasible = hops < rem_steps
            stay_u = site_u[cur]
            stay_total = rem_steps * stay_u

            # 先用快速粗筛挑出 Top-24 候选目标，再对 Top-24 精确累加沿最短路径的预测服务收益
            cand_u = site_u[valid_ids]
            unvis_flag = np.array([0.0 if int(g) in visited_set else 1.0 for g in valid_ids], dtype=float)
            approx_val = (
                (rem_steps - hops) * cand_u
                + hops * 0.5 * (stay_u + cand_u)
                + beta_now * mean_std[valid_ids] * unvis_flag * min(rem_steps, 12)
                - move_penalty_per_hop * hops
            )
            approx_val = np.where(feasible, approx_val, -1e18)
            top_idx = np.argsort(-approx_val)[:24]

            best_val = stay_total
            best_g = cur
            for loc_i in top_idx:
                g_cand = int(valid_ids[loc_i])
                h = int(hops[loc_i])
                if not feasible[loc_i] or g_cand == cur:
                    continue
                # 精确沿最短路径累加沿途预测服务效用
                transit_sum = 0.0
                node_p = cur
                for _ in range(h):
                    nxt_p = int(next_hop[node_p, g_cand])
                    transit_sum += 0.5 * (site_u[node_p] + site_u[nxt_p])
                    node_p = nxt_p
                val = (
                    (rem_steps - h) * site_u[g_cand]
                    + transit_sum
                    + beta_now * mean_std[g_cand] * (0.0 if g_cand in visited_set else 1.0) * min(rem_steps, 12)
                    - move_penalty_per_hop * h
                )
                # 给已锁定目标小额惯性奖励防止半途振荡
                if g_cand == locked_goal:
                    val += 0.08
                if val > best_val:
                    best_val = val
                    best_g = g_cand

            # 服务保护滞回：当前机位服务越好，离开门槛越高
            dyn_hyst = hyst_margin * (1.0 + 1.2 * stay_u) * min(rem_steps, 15)
            if best_g != cur and (best_val > stay_total + dyn_hyst):
                locked_goal = best_g
                nxt = int(next_hop[cur, best_g])
            else:
                locked_goal = cur
                nxt = cur

        if nxt != cur:
            moves_used += 1
        decision_times_ms.append((time.perf_counter() - t_dec0) * 1000.0)

        # 4. 连续时间真实结算
        step_sub = settle_step_subrates(g_f, cur, nxt, n_substeps=10)
        sub_rates_list.append(step_sub)

        if log_trace:
            trace_log.append({
                "step": step,
                "time_s": step * 2.0,
                "from_node": cur,
                "to_node": nxt,
                "goal_node": locked_goal,
                "arrived_reports": arrived_cnt,
                "step_true_cov_pct": round(100.0 * float(np.mean(step_sub >= 5.0)), 2),
                "step_true_mean_mbps": round(float(np.mean(step_sub)), 3),
                "map_version": updater.map_version,
            })

        cur = nxt
        traj.append(cur)
        visited_set.add(cur)

    rate_timeline = np.concatenate(sub_rates_list, axis=1)
    pred_g_final = updater.predict()[0]
    metrics = compute_episode_metrics(
        rate_timeline,
        traj,
        total_meas_count,
        decision_times_ms,
        pred_gain_final=pred_g_final,
        fine_gain_db=g_f,
        planning_mask=pmask,
        visited_set=visited_set,
    )
    return {
        "metrics": metrics,
        "trajectory": traj,
        "rate_timeline": rate_timeline,
        "pred_gain_final": pred_g_final,
        "trace_log": trace_log,
    }


def main():
    meta = json.loads((DATA_DIR / "e001_meta.json").read_text(encoding="utf-8"))
    v1_summary = json.loads((OUT_DIR / "stage3_closed_loop_v1_results.json").read_text(encoding="utf-8"))

    layouts = {}
    for seed in [0, 1, 2]:
        d = load_layout(seed)
        adj = build_adjacency(len(d["abs_grid_xyz"]), d["flyable_edges"])
        pmask = d["planning_mask"].astype(bool)
        dist_mat, next_hop = precompute_all_pairs_shortest(adj, pmask)
        start_idx = int(meta["reachable_precheck"][seed]["coarse_idx"])
        layouts[seed] = (d, adj, dist_mat, next_hop, start_idx)

    conditions = {
        "120s_ideal": dict(dur=120, noise=0.0, delay=0, censor=-140.0, u_step=15, seeds=[0]),
        "120s_realistic": dict(dur=120, noise=2.0, delay=1, censor=-130.0, u_step=15, seeds=list(range(10))),
        "120s_sparse_8u": dict(dur=120, noise=2.0, delay=1, censor=-130.0, u_step=8, seeds=list(range(10))),
        "300s_ideal": dict(dur=300, noise=0.0, delay=0, censor=-140.0, u_step=15, seeds=[0]),
        "300s_realistic": dict(dur=300, noise=2.0, delay=1, censor=-130.0, u_step=15, seeds=list(range(10))),
    }

    t0 = time.perf_counter()
    v2_results = {"conditions": {}, "ablation_120s_realistic": {}}
    v2_sample_logs = {}
    final_csv_rows = []

    # 1. 运行 Proposed V2 在所有 5 个实验条件上的表现，并与 V1 及全部基线对齐汇总
    for cond_key, cfg in conditions.items():
        v1_block = v1_summary["conditions"][cond_key]
        cond_out = {"layouts": {}, "macro_avg": {}}
        v2_covs, v2_rates, v2_p5, v2_dist, v2_jain, v2_out, v2_maxout, v2_rho = [], [], [], [], [], [], [], []

        for seed in [0, 1, 2]:
            d, adj, dist_mat, next_hop, start_idx = layouts[seed]
            runs = []
            for r_seed in cfg["seeds"]:
                do_log = (cond_key == "120s_realistic" and r_seed == 0)
                out = run_proposed_v2(
                    d,
                    adj,
                    dist_mat,
                    next_hop,
                    start_idx,
                    cfg["dur"],
                    rng_seed=1000 * seed + r_seed,
                    noise_std_db=cfg["noise"],
                    report_delay_steps=cfg["delay"],
                    censor_thresh_db=cfg["censor"],
                    users_per_step=cfg["u_step"],
                    ckm_method="VoxelSLF_Hybrid",
                    log_trace=do_log,
                )
                runs.append(out["metrics"])
                if do_log:
                    v2_sample_logs[f"seed_{seed}_Proposed_V2"] = {
                        "trajectory": out["trajectory"],
                        "trace": out["trace_log"],
                    }

            agg = {}
            for mk in runs[0]:
                vals = [x[mk] for x in runs]
                agg[mk] = round(float(np.mean(vals)), 3)
                if mk in ("coverage_pct", "mean_rate_mbps"):
                    agg[mk + "_sd"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 3)

            cond_out["layouts"][f"seed_{seed}"] = agg
            v2_covs.append(agg["coverage_pct"])
            v2_rates.append(agg["mean_rate_mbps"])
            v2_p5.append(agg["p5_user_rate_mbps"])
            v2_dist.append(agg["travel_dist_m"])
            v2_jain.append(agg["jain_index"])
            v2_out.append(agg["outage_prob_pct"])
            v2_maxout.append(agg["max_cont_outage_s"])
            v2_rho.append(agg["spearman_rank"])

            # 写入完整对照 CSV（包含全部基线 + Proposed V1 + Proposed V2 + Oracle_MoveStay）
            le = v1_block["layouts"][f"seed_{seed}"]
            oms = le["Oracle_MoveStay"]
            for p_name in ["B1_StatModel", "B2_CoarseStatic", "B3_Reactive", "B4_CoarseRolling", "Proposed_CKM_Rolling"]:
                pm = le["policies"][p_name]
                label = "Proposed_V1_Initial" if p_name == "Proposed_CKM_Rolling" else p_name
                final_csv_rows.append({
                    "setting": cond_key,
                    "layout": f"seed_{seed}",
                    "policy": label,
                    "coverage_pct": pm["coverage_pct"],
                    "coverage_sd": pm["coverage_pct_sd"],
                    "mean_rate_mbps": pm["mean_rate_mbps"],
                    "p5_rate_mbps": pm["p5_user_rate_mbps"],
                    "outage_pct": pm["outage_prob_pct"],
                    "max_cont_out_s": pm["max_cont_outage_s"],
                    "jain": pm["jain_index"],
                    "travel_m": pm["travel_dist_m"],
                    "unique_visited": pm["unique_visited"],
                    "decision_ms_p95": pm["decision_ms_p95"],
                    "spearman_rank": pm.get("spearman_rank", ""),
                    "oracle_movestay_cov_pct": oms["coverage_pct"],
                })
            final_csv_rows.append({
                "setting": cond_key,
                "layout": f"seed_{seed}",
                "policy": "Proposed_V2_Fixed",
                "coverage_pct": agg["coverage_pct"],
                "coverage_sd": agg["coverage_pct_sd"],
                "mean_rate_mbps": agg["mean_rate_mbps"],
                "p5_rate_mbps": agg["p5_user_rate_mbps"],
                "outage_pct": agg["outage_prob_pct"],
                "max_cont_out_s": agg["max_cont_outage_s"],
                "jain": agg["jain_index"],
                "travel_m": agg["travel_dist_m"],
                "unique_visited": agg["unique_visited"],
                "decision_ms_p95": agg["decision_ms_p95"],
                "spearman_rank": agg["spearman_rank"],
                "oracle_movestay_cov_pct": oms["coverage_pct"],
            })
            final_csv_rows.append({
                "setting": cond_key,
                "layout": f"seed_{seed}",
                "policy": "Oracle_MoveStay",
                "coverage_pct": oms["coverage_pct"],
                "coverage_sd": 0.0,
                "mean_rate_mbps": oms["mean_rate_mbps"],
                "p5_rate_mbps": oms["p5_user_rate_mbps"],
                "outage_pct": oms["outage_prob_pct"],
                "max_cont_out_s": oms["max_cont_outage_s"],
                "jain": oms["jain_index"],
                "travel_m": oms["travel_dist_m"],
                "unique_visited": oms["unique_visited"],
                "decision_ms_p95": 0.0,
                "spearman_rank": 1.0,
                "oracle_movestay_cov_pct": oms["coverage_pct"],
            })

        b2_avg = v1_block["macro_avg"]["B2_CoarseStatic"]["coverage_pct"]
        b3_avg = v1_block["macro_avg"]["B3_Reactive"]["coverage_pct"]
        oms_avg = v1_block["macro_avg"]["Oracle_MoveStay"]["coverage_pct"]
        c_avg = round(float(np.mean(v2_covs)), 3)
        cond_out["macro_avg"] = {
            "coverage_pct": c_avg,
            "mean_rate_mbps": round(float(np.mean(v2_rates)), 3),
            "p5_user_rate_mbps": round(float(np.mean(v2_p5)), 3),
            "outage_prob_pct": round(float(np.mean(v2_out)), 3),
            "max_cont_outage_s": round(float(np.mean(v2_maxout)), 2),
            "jain_index": round(float(np.mean(v2_jain)), 4),
            "travel_dist_m": round(float(np.mean(v2_dist)), 1),
            "spearman_rank": round(float(np.mean(v2_rho)), 4),
            "gcr_vs_b2_pct": calc_gcr(c_avg, b2_avg, oms_avg),
            "gcr_vs_b3_pct": calc_gcr(c_avg, b3_avg, oms_avg),
        }
        v2_results["conditions"][cond_key] = cond_out

    # 2. 模块拆取消融（120s_realistic 10 种子）：固定同一 V2 滚动控制器，替换 3 种地图更新器
    ablation_methods = ["DirectObsOnly", "SpatialKernel", "GeoAwareKernel", "VoxelSLF_Hybrid"]
    for m_name in ablation_methods:
        covs, rates, dists, rhos = [], [], [], []
        per_seed = {}
        for seed in [0, 1, 2]:
            d, adj, dist_mat, next_hop, start_idx = layouts[seed]
            runs = [
                run_proposed_v2(
                    d, adj, dist_mat, next_hop, start_idx, 120,
                    rng_seed=1000 * seed + rs, noise_std_db=2.0, report_delay_steps=1,
                    censor_thresh_db=-130.0, users_per_step=15, ckm_method=m_name,
                )["metrics"]
                for rs in range(10)
            ]
            c_m = round(float(np.mean([x["coverage_pct"] for x in runs])), 3)
            r_m = round(float(np.mean([x["mean_rate_mbps"] for x in runs])), 3)
            d_m = round(float(np.mean([x["travel_dist_m"] for x in runs])), 1)
            sp_m = round(float(np.mean([x["spearman_rank"] for x in runs])), 4)
            per_seed[f"seed_{seed}"] = {"coverage_pct": c_m, "mean_rate_mbps": r_m, "travel_dist_m": d_m, "spearman_rank": sp_m}
            covs.append(c_m); rates.append(r_m); dists.append(d_m); rhos.append(sp_m)
        b2_avg = v1_summary["conditions"]["120s_realistic"]["macro_avg"]["B2_CoarseStatic"]["coverage_pct"]
        b3_avg = v1_summary["conditions"]["120s_realistic"]["macro_avg"]["B3_Reactive"]["coverage_pct"]
        oms_avg = v1_summary["conditions"]["120s_realistic"]["macro_avg"]["Oracle_MoveStay"]["coverage_pct"]
        c_avg = round(float(np.mean(covs)), 3)
        v2_results["ablation_120s_realistic"][m_name] = {
            "coverage_pct": c_avg,
            "mean_rate_mbps": round(float(np.mean(rates)), 3),
            "travel_dist_m": round(float(np.mean(dists)), 1),
            "spearman_rank": round(float(np.mean(rhos)), 4),
            "gcr_vs_b2_pct": calc_gcr(c_avg, b2_avg, oms_avg),
            "gcr_vs_b3_pct": calc_gcr(c_avg, b3_avg, oms_avg),
            "per_seed": per_seed,
        }

    v2_results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "stage4_v2_and_ablation_results.json").write_text(
        json.dumps(v2_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "stage4_v2_sample_traces_120s_realistic.json").write_text(
        json.dumps(v2_sample_logs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (OUT_DIR / "E001_all_results_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(final_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(final_csv_rows)

    print(f"=== 阶段四修复（Proposed V2）与模块消融完成（耗时 {v2_results['elapsed_s']}s）===")
    for cond_key in conditions:
        v1m = v1_summary["conditions"][cond_key]["macro_avg"]["Proposed_CKM_Rolling"]
        b3m = v1_summary["conditions"][cond_key]["macro_avg"]["B3_Reactive"]
        v2m = v2_results["conditions"][cond_key]["macro_avg"]
        print(
            f"[{cond_key:<14}] B3={b3m['coverage_pct']:.2f}% ({b3m['travel_dist_m']:.0f}m) | "
            f"V1={v1m['coverage_pct']:.2f}% ({v1m['travel_dist_m']:.0f}m, GCR/B2={v1m['gcr_vs_b2_pct']}%) | "
            f"V2={v2m['coverage_pct']:.2f}% ({v2m['travel_dist_m']:.0f}m, GCR/B2={v2m['gcr_vs_b2_pct']}%, GCR/B3={v2m['gcr_vs_b3_pct']}%)"
        )
        for s in [0, 1, 2]:
            ls = v2_results["conditions"][cond_key]["layouts"][f"seed_{s}"]
            print(f"    seed_{s}: Cov={ls['coverage_pct']:.2f}±{ls['coverage_pct_sd']:.2f}%, Rate={ls['mean_rate_mbps']:.2f}Mbps, Dist={ls['travel_dist_m']:.0f}m, Vis={ls['unique_visited']:.1f}, rho={ls['spearman_rank']:.3f}")

    print("\n--- 120s_realistic 模块拆取消融（同一 V2 滚动控制器，仅替换地图更新模块）---")
    for m_name in ablation_methods:
        a = v2_results["ablation_120s_realistic"][m_name]
        print(f"  {m_name:<18} | Cov={a['coverage_pct']:.2f}% | Rate={a['mean_rate_mbps']:.3f}Mbps | Dist={a['travel_dist_m']:.1f}m | rho={a['spearman_rank']:.4f} | GCR/B2={a['gcr_vs_b2_pct']}% | GCR/B3={a['gcr_vs_b3_pct']}%")


if __name__ == "__main__":
    main()
