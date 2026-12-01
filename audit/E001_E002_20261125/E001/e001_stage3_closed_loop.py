# -*- coding: utf-8 -*-
"""Idea12 E001 阶段三：六组核心对照闭环实验（120s / 300s × 3布局 × 理想/现实带噪时延缺失 × 10配对种子）。

严格信息隔离：
- 普通策略（B1-B4, Proposed）只能通过 `MeasurementInterface` 获取当前已访节点的因果无线反馈；
- 精细信道 `fine_gain_db` 仅由 `EnvironmentSettlement`（连续路径线性功率插值结算）与 `Oracle` 访问；
- 统一从每套布局的粗图初始最优位置起飞（B1 统计模型独立初始化效果同步单独报告）；
- 输出完整指标汇总 JSON/CSV 与逐时刻测量及控制决策日志。
"""

from __future__ import annotations

from collections import deque
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/working_dir/c_2b4c441a43b557c8")
ASSET_DIR = ROOT / "idea12_assets"
DATA_DIR = ASSET_DIR / "data" / "e001"
OUT_DIR = ROOT / "experiment" / "E001_粗先验信道地图持续修正与空中基站部署_20261125"

sys.path.insert(0, str(ASSET_DIR / "scripts" / "e001"))
from numpy_placement import rate_matrix, select_site
sys.path.insert(0, str(OUT_DIR))
from e001_stage1_audit import (
    bfs_shortest_paths,
    build_adjacency,
    load_layout,
    reconstruct_path,
    solve_dynamic_oracle,
)
from e001_stage2_ckm_eval import ContinuousCKMUpdater


def statistical_channel_gain_db(
    gt_xyz: np.ndarray,
    abs_xyz: np.ndarray,
    freq_hz: float = 3.5e9,
    a_urban: float = 9.61,
    b_urban: float = 0.16,
    eta_los_db: float = 1.0,
    eta_nlos_db: float = 20.0,
) -> np.ndarray:
    """Al-Hourani 传统城市统计空地信道模型（仅依赖距离与仰角，无建筑地图先验）。"""
    delta = abs_xyz[None, :, :] - gt_xyz[:, None, :]  # (M, G, 3)
    d_3d = np.maximum(np.linalg.norm(delta, axis=-1), 1.0)
    d_2d = np.maximum(np.linalg.norm(delta[:, :, :2], axis=-1), 1e-3)
    dz = np.maximum(delta[:, :, 2], 0.0)
    elev_deg = np.degrees(np.arctan2(dz, d_2d))
    p_los = 1.0 / (1.0 + a_urban * np.exp(-b_urban * (elev_deg - a_urban)))
    c_light = 299792458.0
    fspl_db = 20.0 * np.log10(4.0 * np.pi * freq_hz * d_3d / c_light)
    pl_db = fspl_db + p_los * eta_los_db + (1.0 - p_los) * eta_nlos_db
    return -pl_db


def precompute_all_pairs_shortest(adj: list[list[int]], planning_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """预计算规划区域内所有节点对之间的最短跳数矩阵与下一步路由表。"""
    n = len(adj)
    dist_mat = np.full((n, n), 9999, dtype=np.int32)
    next_hop = np.full((n, n), -1, dtype=np.int32)
    valid = np.flatnonzero(planning_mask)
    for src in valid:
        s = int(src)
        dist, parent = bfs_shortest_paths(adj, s)
        dist_mat[s] = np.where(dist >= 0, dist, 9999)
        next_hop[s, s] = s
        for dst in valid:
            d = int(dst)
            if d == s or dist[d] < 0:
                continue
            # 回溯找到从 s 到 d 的第一步
            cur = d
            while parent[cur] != s and parent[cur] != -1:
                cur = int(parent[cur])
            next_hop[s, d] = cur
    return dist_mat, next_hop


def settle_step_subrates(
    fine_gain_db: np.ndarray,
    u: int,
    v: int,
    n_substeps: int = 10,
) -> np.ndarray:
    """严格连续结算单步（2s）内各用户的瞬时可达速率，形状 (M, n_substeps)。

    停留时直接读取 fine_gain_db[:, u]；
    沿边移动时采用明确标注的线性功率插值 P(alpha) = (1-alpha)*P1 + alpha*P2。
    """
    if u == v:
        r = rate_matrix(fine_gain_db[:, u : u + 1])  # (M, 1)
        return np.repeat(r, n_substeps, axis=1)
    p1 = 10.0 ** (fine_gain_db[:, u] / 10.0)
    p2 = 10.0 ** (fine_gain_db[:, v] / 10.0)
    alphas = (np.arange(n_substeps, dtype=float) + 0.5) / n_substeps
    p_interp = (1.0 - alphas[None, :]) * p1[:, None] + alphas[None, :] * p2[:, None]
    g_interp_db = 10.0 * np.log10(np.maximum(p_interp, 1e-18))
    return rate_matrix(g_interp_db)


def compute_episode_metrics(
    rate_timeline: np.ndarray,
    traj: list[int],
    n_measurements: int,
    decision_times_ms: list[float],
    threshold_mbps: float = 5.0,
    substep_s: float = 0.2,
    pred_gain_final: np.ndarray | None = None,
    fine_gain_db: np.ndarray | None = None,
    planning_mask: np.ndarray | None = None,
    visited_set: set[int] | None = None,
) -> dict:
    """根据完整时间轴速率矩阵 (M, T_sub) 计算全部 E001 评价指标。"""
    M, T_sub = rate_timeline.shape
    served = rate_timeline >= threshold_mbps
    coverage = float(np.mean(served))
    outage_prob = 1.0 - coverage
    mean_rate = float(np.mean(rate_timeline))
    user_mean_rates = np.mean(rate_timeline, axis=1)
    p5_rate = float(np.percentile(user_mean_rates, 5))
    # Jain 公平性指数（基于各用户平均速率）
    denom = M * float(np.sum(user_mean_rates ** 2))
    jain = float((np.sum(user_mean_rates) ** 2) / denom) if denom > 1e-12 else 0.0

    # 最长连续服务中断时间（所有用户上的最大连续未达标时长，秒）
    max_cont_out_steps = 0
    for m in range(M):
        cur_run = 0
        for t in range(T_sub):
            if not served[m, t]:
                cur_run += 1
                if cur_run > max_cont_out_steps:
                    max_cont_out_steps = cur_run
            else:
                cur_run = 0
    max_cont_out_s = float(max_cont_out_steps * substep_s)

    moves = sum(1 for i in range(len(traj) - 1) if traj[i + 1] != traj[i])
    redeploy_switches = 0
    for i in range(1, len(traj) - 1):
        if traj[i] != traj[i - 1] and traj[i + 1] == traj[i]:
            redeploy_switches += 1
    if moves > 0 and redeploy_switches == 0:
        redeploy_switches = 1

    res = {
        "coverage_pct": round(100.0 * coverage, 3),
        "mean_rate_mbps": round(mean_rate, 3),
        "p5_user_rate_mbps": round(p5_rate, 3),
        "outage_prob_pct": round(100.0 * outage_prob, 3),
        "max_cont_outage_s": round(max_cont_out_s, 2),
        "jain_index": round(jain, 4),
        "travel_dist_m": round(float(moves * 20.0), 1),
        "moves": int(moves),
        "unique_visited": len(set(traj)),
        "measurements_count": int(n_measurements),
        "decision_ms_mean": round(float(np.mean(decision_times_ms)) if decision_times_ms else 0.0, 3),
        "decision_ms_p95": round(float(np.percentile(decision_times_ms, 95)) if decision_times_ms else 0.0, 3),
    }

    # 附加地图预测质量与候选排序指标（针对拥有全图预测能力的策略）
    if pred_gain_final is not None and fine_gain_db is not None and planning_mask is not None:
        valid_ids = np.flatnonzero(planning_mask)
        vis = visited_set if visited_set is not None else set(traj)
        unvis_ids = np.array([g for g in valid_ids if g not in vis], dtype=int)
        p_clip = np.maximum(pred_gain_final, -140.0)
        f_clip = np.maximum(fine_gain_db, -140.0)
        if len(unvis_ids) > 0:
            res["unvis_gain_mae_db"] = round(float(np.mean(np.abs(p_clip[:, unvis_ids] - f_clip[:, unvis_ids]))), 3)
        else:
            res["unvis_gain_mae_db"] = 0.0
        r_p = rate_matrix(pred_gain_final[:, valid_ids])
        r_t = rate_matrix(fine_gain_db[:, valid_ids])
        cov_p = np.mean(r_p >= threshold_mbps, axis=0)
        cov_t = np.mean(r_t >= threshold_mbps, axis=0)
        score_p = cov_p + 1e-3 * np.mean(r_p, axis=0)
        score_t = cov_t + 1e-3 * np.mean(r_t, axis=0)
        rho, _ = spearmanr(score_p, score_t)
        res["site_cov_mae_pp"] = round(100.0 * float(np.mean(np.abs(cov_p - cov_t))), 2)
        res["spearman_rank"] = round(float(rho), 4)
    return res


def soft_site_utility(rates_mg: np.ndarray, threshold_mbps: float = 5.0, temp: float = 0.8) -> np.ndarray:
    """计算每个候选机位的平滑多用户服务效用（软达标覆盖率 + 截断均值防单用户垄断）。"""
    z = np.clip((rates_mg - threshold_mbps) / temp, -20.0, 20.0)
    soft_cov = 1.0 / (1.0 + np.exp(-z))
    capped_rate = np.minimum(rates_mg, 12.0) / 12.0
    return np.mean(soft_cov, axis=0) + 0.08 * np.mean(capped_rate, axis=0)


def solve_move_and_stay_oracle(
    fine_gain_db: np.ndarray,
    dist_mat: np.ndarray,
    next_hop: np.ndarray,
    planning_mask: np.ndarray,
    start_idx: int,
    duration_s: int,
    threshold_mbps: float = 5.0,
) -> dict:
    """物理可达“赴优悬停”动态全知参考：禁止靠反复折返刷线性插值红利。

    枚举规划区内所有目标点 g*，计算从 start_idx 沿最短安全路径飞往 g* 并在剩余时长悬停的真实结算得分，取最优。
    """
    n_steps = duration_s // 2
    valid_ids = np.flatnonzero(planning_mask)
    best_cov = -1.0
    best_rate = -1.0
    best_res = None
    for g_target in valid_ids:
        g_t = int(g_target)
        hops = int(dist_mat[start_idx, g_t])
        if hops > n_steps:
            continue
        traj = [int(start_idx)]
        cur = int(start_idx)
        sub_rates = []
        for _ in range(n_steps):
            nxt = int(next_hop[cur, g_t]) if cur != g_t else cur
            sub_rates.append(settle_step_subrates(fine_gain_db, cur, nxt))
            traj.append(nxt)
            cur = nxt
        tl = np.concatenate(sub_rates, axis=1)
        cov = float(np.mean(tl >= threshold_mbps))
        mr = float(np.mean(tl))
        if (cov > best_cov + 1e-12) or (abs(cov - best_cov) <= 1e-12 and mr > best_rate):
            best_cov = cov
            best_rate = mr
            best_res = (tl, traj, g_t)
    tl, traj, g_t = best_res
    m = compute_episode_metrics(tl, traj, 0, [0.0], threshold_mbps=threshold_mbps)
    m["target_idx"] = g_t
    return {"metrics": m, "trajectory": traj, "rate_timeline": tl}


def run_closed_loop_policy(
    policy_name: str,
    d: dict,
    adj: list[list[int]],
    dist_mat: np.ndarray,
    next_hop: np.ndarray,
    start_idx: int,
    duration_s: int,
    rng_seed: int,
    noise_std_db: float = 0.0,
    report_delay_steps: int = 0,
    censor_thresh_db: float = -135.0,
    users_per_step: int = 15,
    ckm_method: str = "VoxelSLF_Hybrid",
    beta_explore: float = 0.018,
    move_penalty: float = 0.012,
    hyst_margin: float = 0.025,
    log_trace: bool = False,
) -> dict:
    """运行单次闭环实验（严格因果接口，普通策略永不访问 fine_gain_db）。"""
    rng = np.random.default_rng(rng_seed)
    g_c = d["coarse_gain_db"]
    g_f = d["fine_gain_db"]
    f_nopath = d["fine_no_path_mask"].astype(bool)
    pmask = d["planning_mask"].astype(bool)
    valid_ids = np.flatnonzero(pmask)
    M, G = g_c.shape
    n_steps = duration_s // 2

    # B1 统计模型目标点（纯基于几何，不含精细信息）
    stat_gain = statistical_channel_gain_db(d["gt_xyz"], d["abs_grid_xyz"])
    stat_target = select_site(rate_matrix(stat_gain), "coverage", allowed=pmask, threshold_mbps=5.0)

    # 初始化 CKM 更新器（仅用于 B4 与 Proposed）
    updater = None
    if policy_name in ("B4_CoarseRolling", "Proposed_CKM_Rolling"):
        m_used = "CoarseStatic" if policy_name == "B4_CoarseRolling" else ckm_method
        updater = ContinuousCKMUpdater(
            m_used,
            g_c,
            d["abs_grid_xyz"],
            d["gt_xyz"],
            d["coarse_los_mask"],
            d["coarse_no_path_mask"],
        )

    # 延迟报告队列：(deliver_step, meas_node, user_ids, meas_vals, censored_flags)
    report_queue: deque = deque()

    # 反应式基线状态：记忆每个已访节点的实测软服务效用，并按几何中心引导局部探索
    gt_center = np.mean(d["gt_xyz"][:, :2], axis=0)
    dist_to_center = np.linalg.norm(d["abs_grid_xyz"][:, :2] - gt_center[None, :], axis=1)
    reactive_scores: dict[int, float] = {}
    reactive_counts: dict[int, int] = {}
    reactive_no_improve = 0
    reactive_best_node = int(start_idx)
    reactive_best_score = -1.0
    reactive_explore_budget = max(12, n_steps // 3)
    reactive_returning = False

    cur = int(start_idx)
    traj = [cur]
    visited_set = {cur}
    sub_rates_list = []
    decision_times_ms = []
    trace_log = []
    total_meas_count = 0
    rr_cursor = 0  # 稀疏用户轮询指针

    for step in range(n_steps):
        # 1. 环境在当前机位 cur 生成合法无线测量（精细信道仅用于生成带噪观测）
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

        deliver_at = step + report_delay_steps
        report_queue.append((deliver_at, cur, u_ids, y_reported, censored))

        # 2. 控制器仅接收 deliver_step <= step 的已到达因果报告
        arrived_cnt = 0
        while report_queue and report_queue[0][0] <= step:
            d_step, m_node, m_uids, m_vals, m_cen = report_queue.popleft()
            arrived_cnt += 1
            if updater is not None and policy_name == "Proposed_CKM_Rolling":
                updater.add_measurements(m_node, m_uids, m_vals, m_cen)
            # 反应式基线同步更新其节点记忆（相同测量预算与相同报告！）
            r_obs = rate_matrix(m_vals[:, None])[:, 0]
            sc_obs = float(soft_site_utility(r_obs[:, None])[0])
            old_c = reactive_counts.get(m_node, 0)
            old_s = reactive_scores.get(m_node, 0.0)
            new_s = (old_s * old_c + sc_obs) / (old_c + 1)
            reactive_scores[m_node] = new_s
            reactive_counts[m_node] = old_c + 1
            if new_s > reactive_best_score + 1e-4:
                reactive_best_score = new_s
                reactive_best_node = m_node
                reactive_no_improve = 0
            else:
                reactive_no_improve += 1

        # 3. 决策下一步目标节点 nxt（严格受限于邻接边或原地停留）
        t_dec0 = time.perf_counter()
        rem_steps = n_steps - step
        nxt = cur
        goal_chosen = cur

        if policy_name == "B1_StatModel":
            goal_chosen = stat_target
            nxt = int(next_hop[cur, stat_target]) if cur != stat_target else cur
        elif policy_name == "B2_CoarseStatic":
            goal_chosen = cur
            nxt = cur
        elif policy_name == "B3_Reactive":
            # 竞争性纯测量反应式策略：探索未访邻点（向用户群质心偏置），若超探索预算或已连续多步无改善则返回历史实测最优点
            if (not reactive_returning) and (len(visited_set) < reactive_explore_budget) and (reactive_no_improve < 8) and (rem_steps > 10):
                nbrs = [v for v in adj[cur] if pmask[v]]
                unvis_nbrs = [v for v in nbrs if v not in visited_set]
                if unvis_nbrs:
                    # 在未访邻点中选择离用户中心更近的点（少量随机打破局部环）
                    unvis_nbrs.sort(key=lambda v: dist_to_center[v])
                    nxt = int(unvis_nbrs[0])
                    goal_chosen = nxt
                else:
                    # 邻点都已访：若还有更优已访邻点则爬山，否则去最近的未访节点
                    unvis_all = [int(v) for v in valid_ids if int(v) not in visited_set]
                    if unvis_all:
                        # 选择离当前位置近且靠近用户中心的未访点
                        target_u = min(unvis_all, key=lambda v: dist_mat[cur, v] * 20.0 + 0.5 * dist_to_center[v])
                        goal_chosen = target_u
                        nxt = int(next_hop[cur, target_u])
                    else:
                        reactive_returning = True
            else:
                reactive_returning = True
            if reactive_returning:
                goal_chosen = reactive_best_node
                nxt = int(next_hop[cur, reactive_best_node]) if cur != reactive_best_node else cur
        elif policy_name in ("B4_CoarseRolling", "Proposed_CKM_Rolling"):
            pred_g, pred_std = updater.predict()
            pred_r = rate_matrix(pred_g)
            site_u = soft_site_utility(pred_r)
            mean_std = np.mean(pred_std, axis=0)  # (G,)
            # 随时间衰减探索权重（前 45% 探索，后期专心利用）
            progress = step / max(n_steps - 1, 1)
            beta_now = beta_explore * max(0.0, 1.0 - 1.4 * progress) if policy_name == "Proposed_CKM_Rolling" else 0.0

            # 外层全局目标评估（剩余时域折扣收益 + 探索奖励 - 移动代价）
            hops = dist_mat[cur, valid_ids]  # (234,)
            feasible = hops < rem_steps
            stay_u = site_u[cur]
            stay_total = rem_steps * stay_u

            # 近似沿途服务：按起点与目标均值估算（避免枚举全路径开销过大，保证单拍 < 5ms）
            cand_u = site_u[valid_ids]
            transit_u = 0.5 * (stay_u + cand_u)
            unvis_flag = np.array([0.0 if int(g) in visited_set else 1.0 for g in valid_ids], dtype=float)
            explore_bonus = beta_now * mean_std[valid_ids] * unvis_flag * min(rem_steps, 15)
            total_val = (
                (rem_steps - hops) * cand_u
                + hops * transit_u
                + explore_bonus
                - move_penalty * hops * rem_steps * 0.06
            )
            total_val = np.where(feasible, total_val, -1e18)

            best_local = int(np.argmax(total_val))
            best_g = int(valid_ids[best_local])
            # 滞回保护：要求每步平均预期提升超过 hyst_margin 才启动或继续移动
            if best_g != cur and (total_val[best_local] > stay_total + hyst_margin * min(rem_steps, 15)):
                goal_chosen = best_g
                nxt = int(next_hop[cur, best_g])
            else:
                goal_chosen = cur
                nxt = cur

        decision_times_ms.append((time.perf_counter() - t_dec0) * 1000.0)

        # 4. 环境执行动作并做连续时间线性功率插值结算
        step_sub = settle_step_subrates(g_f, cur, nxt, n_substeps=10)
        sub_rates_list.append(step_sub)

        if log_trace:
            trace_log.append({
                "step": step,
                "time_s": step * 2.0,
                "from_node": cur,
                "to_node": nxt,
                "goal_node": goal_chosen,
                "arrived_reports": arrived_cnt,
                "step_true_cov_pct": round(100.0 * float(np.mean(step_sub >= 5.0)), 2),
                "step_true_mean_mbps": round(float(np.mean(step_sub)), 3),
                "map_version": updater.map_version if updater is not None else 0,
            })

        cur = nxt
        traj.append(cur)
        visited_set.add(cur)

    rate_timeline = np.concatenate(sub_rates_list, axis=1)
    pred_g_final = updater.predict()[0] if updater is not None else None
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


def calc_gcr(val: float, base: float, oracle: float) -> float | None:
    """计算差距收拢率 GCR (%)，分母不足 1.0 pp 时返回 None。"""
    gap = oracle - base
    if gap < 1.0:
        return None
    return round(100.0 * (val - base) / gap, 2)


def main():
    meta = json.loads((DATA_DIR / "e001_meta.json").read_text(encoding="utf-8"))
    policies = [
        "B1_StatModel",
        "B2_CoarseStatic",
        "B3_Reactive",
        "B4_CoarseRolling",
        "Proposed_CKM_Rolling",
    ]
    durations = [120, 300]
    conditions = {
        "ideal": dict(noise_std_db=0.0, report_delay_steps=0, censor_thresh_db=-140.0, users_per_step=15, seeds=[0]),
        "realistic": dict(noise_std_db=2.0, report_delay_steps=1, censor_thresh_db=-130.0, users_per_step=15, seeds=list(range(10))),
        "sparse_8u": dict(noise_std_db=2.0, report_delay_steps=1, censor_thresh_db=-130.0, users_per_step=8, seeds=list(range(10))),
    }

    summary = {"conditions": {}, "b1_stat_init_standalone": {}}
    t0 = time.perf_counter()
    csv_rows = []
    sample_logs = {}

    # 预加载 3 套布局及最短路矩阵
    layouts = {}
    for seed in [0, 1, 2]:
        d = load_layout(seed)
        adj = build_adjacency(len(d["abs_grid_xyz"]), d["flyable_edges"])
        pmask = d["planning_mask"].astype(bool)
        dist_mat, next_hop = precompute_all_pairs_shortest(adj, pmask)
        start_idx = int(meta["reachable_precheck"][seed]["coarse_idx"])
        # 单独报告 B1 统计模型直接初始化（静态悬停）的表现
        sg = statistical_channel_gain_db(d["gt_xyz"], d["abs_grid_xyz"])
        s_idx = select_site(rate_matrix(sg), "coverage", allowed=pmask, threshold_mbps=5.0)
        rf = rate_matrix(d["fine_gain_db"])
        summary["b1_stat_init_standalone"][f"seed_{seed}"] = {
            "stat_idx": s_idx,
            "coverage_pct": round(100.0 * float(np.mean(rf[:, s_idx] >= 5.0)), 2),
            "mean_rate_mbps": round(float(np.mean(rf[:, s_idx])), 3),
        }
        layouts[seed] = (d, adj, dist_mat, next_hop, start_idx)

    for dur in durations:
        for cond_name, cfg in conditions.items():
            # 300s 聚焦 ideal + realistic（sparse_8u 在 120s 跑完即可节省冗余）
            if dur == 300 and cond_name == "sparse_8u":
                continue
            key = f"{dur}s_{cond_name}"
            summary["conditions"][key] = {"layouts": {}, "macro_avg": {}}

            all_policy_covs = {p: [] for p in policies + ["Oracle_MoveStay", "Oracle_DP", "Oracle_Static"]}
            all_policy_rates = {p: [] for p in policies + ["Oracle_MoveStay", "Oracle_DP", "Oracle_Static"]}
            all_policy_p5 = {p: [] for p in policies + ["Oracle_MoveStay"]}
            all_policy_dist = {p: [] for p in policies + ["Oracle_MoveStay"]}

            for seed in [0, 1, 2]:
                d, adj, dist_mat, next_hop, start_idx = layouts[seed]
                pmask = d["planning_mask"].astype(bool)
                oracle_ms = solve_move_and_stay_oracle(d["fine_gain_db"], dist_mat, next_hop, pmask, start_idx, dur)
                oracle_dp = solve_dynamic_oracle(d["fine_gain_db"], adj, pmask, start_idx, dur)
                static_best_cov = round(100.0 * float(meta["reachable_precheck"][seed]["fine_coverage"]), 3)
                static_best_rate = round(float(meta["reachable_precheck"][seed]["fine_mean_mbps"]), 3)

                layout_entry = {
                    "Oracle_Static": {"coverage_pct": static_best_cov, "mean_rate_mbps": static_best_rate},
                    "Oracle_MoveStay": oracle_ms["metrics"],
                    "Oracle_DP": {
                        "coverage_pct": round(100.0 * oracle_dp["coverage"], 3),
                        "mean_rate_mbps": round(oracle_dp["mean_rate_mbps"], 3),
                        "travel_dist_m": oracle_dp["travel_dist_m"],
                    },
                    "policies": {},
                }
                all_policy_covs["Oracle_MoveStay"].append(oracle_ms["metrics"]["coverage_pct"])
                all_policy_rates["Oracle_MoveStay"].append(oracle_ms["metrics"]["mean_rate_mbps"])
                all_policy_p5["Oracle_MoveStay"].append(oracle_ms["metrics"]["p5_user_rate_mbps"])
                all_policy_dist["Oracle_MoveStay"].append(oracle_ms["metrics"]["travel_dist_m"])
                all_policy_covs["Oracle_DP"].append(round(100.0 * oracle_dp["coverage"], 3))
                all_policy_rates["Oracle_DP"].append(round(oracle_dp["mean_rate_mbps"], 3))
                all_policy_covs["Oracle_Static"].append(static_best_cov)
                all_policy_rates["Oracle_Static"].append(static_best_rate)

                for p_name in policies:
                    seed_runs = []
                    for r_seed in cfg["seeds"]:
                        do_log = (dur == 120 and cond_name == "realistic" and r_seed == 0)
                        out = run_closed_loop_policy(
                            p_name,
                            d,
                            adj,
                            dist_mat,
                            next_hop,
                            start_idx,
                            dur,
                            rng_seed=1000 * seed + r_seed,
                            noise_std_db=cfg["noise_std_db"],
                            report_delay_steps=cfg["report_delay_steps"],
                            censor_thresh_db=cfg["censor_thresh_db"],
                            users_per_step=cfg["users_per_step"],
                            log_trace=do_log,
                        )
                        seed_runs.append(out["metrics"])
                        if do_log:
                            sample_logs[f"seed_{seed}_{p_name}"] = {
                                "trajectory": out["trajectory"],
                                "trace": out["trace_log"],
                            }

                    # 聚合配对种子均值与标准差
                    agg = {}
                    for mk in seed_runs[0]:
                        vals = [x[mk] for x in seed_runs]
                        agg[mk] = round(float(np.mean(vals)), 3)
                        if mk in ("coverage_pct", "mean_rate_mbps"):
                            agg[mk + "_sd"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 3)
                    layout_entry["policies"][p_name] = agg
                    all_policy_covs[p_name].append(agg["coverage_pct"])
                    all_policy_rates[p_name].append(agg["mean_rate_mbps"])
                    all_policy_p5[p_name].append(agg["p5_user_rate_mbps"])
                    all_policy_dist[p_name].append(agg["travel_dist_m"])

                    csv_rows.append({
                        "setting": key,
                        "layout": f"seed_{seed}",
                        "policy": p_name,
                        "coverage_pct": agg["coverage_pct"],
                        "coverage_sd": agg["coverage_pct_sd"],
                        "mean_rate_mbps": agg["mean_rate_mbps"],
                        "p5_rate_mbps": agg["p5_user_rate_mbps"],
                        "outage_pct": agg["outage_prob_pct"],
                        "max_cont_out_s": agg["max_cont_outage_s"],
                        "jain": agg["jain_index"],
                        "travel_m": agg["travel_dist_m"],
                        "unique_visited": agg["unique_visited"],
                        "unvis_mae_db": agg.get("unvis_gain_mae_db", ""),
                        "spearman_rank": agg.get("spearman_rank", ""),
                        "oracle_movestay_cov_pct": oracle_ms["metrics"]["coverage_pct"],
                    })

                summary["conditions"][key]["layouts"][f"seed_{seed}"] = layout_entry

            # 三套布局宏平均与 GCR
            b2_avg = float(np.mean(all_policy_covs["B2_CoarseStatic"]))
            b3_avg = float(np.mean(all_policy_covs["B3_Reactive"]))
            oms_avg = float(np.mean(all_policy_covs["Oracle_MoveStay"]))
            for p_name in policies + ["Oracle_MoveStay", "Oracle_DP", "Oracle_Static"]:
                c_avg = round(float(np.mean(all_policy_covs[p_name])), 3)
                r_avg = round(float(np.mean(all_policy_rates[p_name])), 3)
                entry = {"coverage_pct": c_avg, "mean_rate_mbps": r_avg}
                if p_name in all_policy_p5:
                    entry["p5_user_rate_mbps"] = round(float(np.mean(all_policy_p5[p_name])), 3)
                    entry["travel_dist_m"] = round(float(np.mean(all_policy_dist[p_name])), 1)
                if p_name in policies:
                    entry["gcr_vs_b2_pct"] = calc_gcr(c_avg, b2_avg, oms_avg)
                    entry["gcr_vs_b3_pct"] = calc_gcr(c_avg, b3_avg, oms_avg)
                summary["conditions"][key]["macro_avg"][p_name] = entry

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "stage3_closed_loop_v1_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "stage3_sample_traces_120s_realistic.json").write_text(
        json.dumps(sample_logs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (OUT_DIR / "stage3_closed_loop_v1_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(f"=== 阶段三初版闭环实验完成（总耗时 {summary['elapsed_s']}s）===")
    print("B1 统计模型独立静态初始化（不从粗图起点出发）：", summary["b1_stat_init_standalone"])
    for key, block in summary["conditions"].items():
        print(f"\n>>> 实验条件: {key} (三套布局均值) <<<")
        print(f"{'Policy':<22} | {'Cov%':>7} | {'MeanMbps':>8} | {'P5Mbps':>6} | {'Dist(m)':>7} | {'GCR/B2%':>7} | {'GCR/B3%':>7}")
        for p_name in policies + ["Oracle_MoveStay", "Oracle_DP", "Oracle_Static"]:
            m = block["macro_avg"][p_name]
            print(
                f"{p_name:<22} | {m['coverage_pct']:7.2f} | {m['mean_rate_mbps']:8.3f} | "
                f"{str(m.get('p5_user_rate_mbps', '-')):>6} | {str(m.get('travel_dist_m', '-')):>7} | "
                f"{str(m.get('gcr_vs_b2_pct', '-')):>7} | {str(m.get('gcr_vs_b3_pct', '-')):>7}"
            )
        # 打印逐布局 Proposed vs B2 vs B3 vs Oracle_MoveStay
        for s in [0, 1, 2]:
            le = block["layouts"][f"seed_{s}"]
            print(
                f"   [seed_{s}] B2={le['policies']['B2_CoarseStatic']['coverage_pct']:.2f}% | "
                f"B3={le['policies']['B3_Reactive']['coverage_pct']:.2f}% (dist={le['policies']['B3_Reactive']['travel_dist_m']:.0f}m) | "
                f"Prop={le['policies']['Proposed_CKM_Rolling']['coverage_pct']:.2f}% "
                f"(dist={le['policies']['Proposed_CKM_Rolling']['travel_dist_m']:.0f}m, vis={le['policies']['Proposed_CKM_Rolling']['unique_visited']:.1f}, "
                f"rho={le['policies']['Proposed_CKM_Rolling'].get('spearman_rank', '-')}) | "
                f"OracleMS={le['Oracle_MoveStay']['coverage_pct']:.2f}%"
            )


if __name__ == "__main__":
    main()
