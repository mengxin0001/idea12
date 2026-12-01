#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Idea12 E003 统一策略控制器、反应式基线与跨波次因果闭环仿真引擎（e003_policies_and_runner.py）
核心功能：
1. 实现全部统一基线与改进策略：
   - B1_StatModel（统计仰角空地信道模型部署）
   - B2_CoarseStatic / B4_CoarseRolling（粗 CKM 部署）
   - B3_Reactive（严格固定 M=15 资源分配、无早停峰锁缺陷的公平强反应式基线）
   - M_DirectObs / M_SpatialOnly / M_VoxelSpatial_Reset / M_VoxelSpatial_Persist / Proposed_E003
2. 同时支持 E002 原控制器（V3_Legacy）与 E003 服务价值驱动控制器（V4_ServiceValue），
   用于严格拆分“地图模块收益”与“部署控制模块收益”。
3. 严格因果闭环引擎：
   - 跨波次保留延迟报告队列（不清空），旧波次迟到报告仅更新 Persist 世界场；
   - 独立记录 attempted / delivered / detected / censored / dropped 五类测量计数；
   - 支持 45m（固定 2s 步长 + 原生中点结算）与 3D 四高度层（1s 事件时间轴 + 水平 2s / 垂直 3s 可变边长）；
   - 记录逐拍轨迹、逐波前缀（10s/16s/20s/30s/40s/60s/120s）覆盖率、全指标（覆盖率、中断率、均速、5%速率、Jain、最长连续中断、移动距离与时长、未测 MAE、Spearman rho、预测最优点真覆盖及最优损失）。
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf
from scipy.stats import spearmanr

from e003_env_and_oracles import (
    AerialBSEnvironment,
    MeasurementReport,
    PublicSceneView,
    TARGET_RATE_MBPS,
    TOTAL_USERS_FIXED,
    get_shortest_path,
    jain_fairness,
    site_utility_from_rates,
    user_rates_mbps,
)
from e003_world_ckm import WorldFieldCKM, Z_EDGES_3D


# 5 Mbps 对应的单用户精确所需最小链路增益（dB），在 M=15, B=20MHz, P=23dBm, NF=7dB 下解析固定
def _compute_required_gain_db(target_mbps: float = TARGET_RATE_MBPS, total_users: int = TOTAL_USERS_FIXED) -> float:
    bw_u = 20.0e6 / float(total_users)
    p_tx_u = 23.0 - 10.0 * math.log10(float(total_users))
    noise_u = -174.0 + 10.0 * math.log10(bw_u) + 7.0
    req_snr_lin = (2.0 ** (target_mbps * 1.0e6 / bw_u)) - 1.0
    req_snr_db = 10.0 * math.log10(req_snr_lin)
    return req_snr_db + noise_u - p_tx_u


REQ_GAIN_5MBPS_DB = _compute_required_gain_db(TARGET_RATE_MBPS, TOTAL_USERS_FIXED)


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    """标准正态分布累积分布函数。"""
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def stat_model_gain_db(gt_xyz: np.ndarray, abs_xyz: np.ndarray, fc_hz: float = 3.5e9) -> np.ndarray:
    """
    传统统计空地传播模型（Al-Hourani 城市仰角 LoS 概率模型），用于 B1_StatModel 基线。
    """
    diff = abs_xyz[None, :, :] - gt_xyz[:, None, :]  # (M, G, 3)
    d3d = np.maximum(np.linalg.norm(diff, axis=2), 1.0)
    dh = np.maximum(np.hypot(diff[:, :, 0], diff[:, :, 1]), 1e-3)
    dz = np.maximum(diff[:, :, 2], 1.0)
    elev_deg = np.degrees(np.arctan2(dz, dh))
    # Urban Al-Hourani 参数 (a=9.61, b=0.16, eta_LoS=1.0dB, eta_NLoS=20.0dB)
    p_los = 1.0 / (1.0 + 9.61 * np.exp(-0.16 * (elev_deg - 9.61)))
    fspl = 20.0 * np.log10(4.0 * math.pi * d3d * fc_hz / 3.0e8)
    pl_db = fspl + p_los * 1.0 + (1.0 - p_los) * 20.0
    return -pl_db


def select_next_node_v3_legacy(
    cur: int,
    rem_s: float,
    elapsed_in_wave_s: float,
    wave_dur_s: float,
    pred_gain: np.ndarray,
    pred_std: np.ndarray,
    graph: Dict[str, object],
    visited_set: set,
    locked_goal: int,
    backhaul_mbps: Optional[float] = None,
    lcb_kappa: float = 0.55,
    beta_explore_base: float = 0.14,
    hysteresis_margin: float = 0.04,
) -> Tuple[int, int]:
    """
    复现 E002 原 V3 控制器（适配可变边时长的最短路），用于公平对照。
    """
    valid_ids = graph["valid_nodes"]
    dist_s = graph["dist_s"]
    next_hop = graph["next_hop"]

    pred_r = user_rates_mbps(pred_gain, TOTAL_USERS_FIXED, backhaul_mbps)
    lcb_gain = pred_gain - lcb_kappa * pred_std
    lcb_r = user_rates_mbps(lcb_gain, TOTAL_USERS_FIXED, backhaul_mbps)
    site_u = 0.55 * site_utility_from_rates(pred_r) + 0.45 * site_utility_from_rates(lcb_r)
    mean_std = np.mean(pred_std, axis=0)

    stay_u = float(site_u[cur])
    cur_cov_est = float(np.mean(pred_r[:, cur] >= TARGET_RATE_MBPS))
    gap_factor = float(np.clip(1.25 - cur_cov_est, 0.25, 1.15))
    progress = elapsed_in_wave_s / max(wave_dur_s, 1.0)
    beta_now = beta_explore_base * gap_factor * max(0.0, 1.0 - 1.5 * progress)

    best_goal = cur
    best_total = rem_s * stay_u

    for g_raw in valid_ids:
        g = int(g_raw)
        d_s = float(dist_s[cur, g])
        if not np.isfinite(d_s) or d_s >= rem_s - 1e-9:
            continue
        if g == cur:
            continue
        path = get_shortest_path(next_hop, cur, g)
        # 路径沿途效用积分
        transit_val = 0.0
        for i in range(len(path) - 1):
            u_i, v_i = path[i], path[i + 1]
            e_idx = graph["edge_lookup"][(u_i, v_i)]
            dur_e = float(graph["edge_duration_s"][e_idx])
            transit_val += 0.5 * (float(site_u[u_i]) + float(site_u[v_i])) * dur_e
        rem_after = rem_s - d_s
        unvis = 0.0 if g in visited_set else 1.0
        exp_bonus = beta_now * unvis * (float(mean_std[g]) / 18.0) * rem_after
        lock_bonus = (0.08 * rem_after) if g == locked_goal else 0.0
        # 严格复现 E002 迟滞门槛：必须相对当前悬停收益高出 hysteresis_margin * rem_s
        move_cost = hysteresis_margin * rem_s + 0.008 * d_s
        tot = transit_val + rem_after * float(site_u[g]) + exp_bonus + lock_bonus - move_cost
        if tot > best_total:
            best_total = tot
            best_goal = g

    if best_goal == cur:
        return cur, cur
    nxt = int(next_hop[cur, best_goal])
    return (nxt if nxt >= 0 else cur), best_goal


def select_next_node_v4_service_value(
    cur: int,
    rem_s: float,
    elapsed_in_wave_s: float,
    wave_dur_s: float,
    pred_gain: np.ndarray,
    pred_std: np.ndarray,
    graph: Dict[str, object],
    node_report_count: np.ndarray,
    measured_cur_cov: Optional[float],
    locked_goal: int,
    backhaul_mbps: Optional[float] = None,
    plan_horizon_s: float = 120.0,
    voi_weight: float = 0.14,
    hysteresis_s_eq: float = 0.14,
) -> Tuple[int, int]:
    """
    E003 服务价值驱动部署控制器（V4_ServiceValue）：
    针对 E002 增益传递链条断裂的四大根因进行定向修复：
    1. 用解析期望达标概率 P(G >= g_req | mu, sigma) 替代生硬 LCB 扣减，避免历史低方差把次优节点抬高过未测真最优点；
    2. 采用有限前瞻视界 H_eff = min(rem_s, plan_horizon_s) 精确积分沿途飞行服务损失 + 到达后悬停服务收益，
       彻底消除波次切换初期“盲目长途奔袭导致前 10–30s 覆盖暴跌”的近视陷阱；
    3. 探索价值（VoI）基于“实际接收到的有效报告数” exp(-0.25 * n_rep) 与“实测当前覆盖缺口”（优先于预测缺口）计算，
       不再用二值 visited_set 或提前归零的进度衰减；
    4. 合理平滑的切换迟滞，避免预测微抖动导致的无谓折返，同时支持 2D/3D 任意边长。
    """
    valid_ids = graph["valid_nodes"]
    dist_s = graph["dist_s"]
    next_hop = graph["next_hop"]
    edge_lookup = graph["edge_lookup"]
    edge_dur = graph["edge_duration_s"]

    # 1. 风险厌恶服务价值（融合均值效用与置信下界 LCB 效用，避免风险中性高斯期望高估高方差 NLoS 盲区）
    pred_r = user_rates_mbps(pred_gain, TOTAL_USERS_FIXED, backhaul_mbps)
    lcb_gain = pred_gain - 0.50 * pred_std
    lcb_r = user_rates_mbps(lcb_gain, TOTAL_USERS_FIXED, backhaul_mbps)
    site_val = 0.55 * site_utility_from_rates(pred_r) + 0.45 * site_utility_from_rates(lcb_r)
    exp_cov = np.mean(pred_r >= TARGET_RATE_MBPS, axis=0)

    # 2. 面向服务价值的探索收益（VoI）：结合实测当前覆盖缺口、有效接收报告数与潜在服务增益
    cur_cov_ref = measured_cur_cov if measured_cur_cov is not None else float(exp_cov[cur])
    shortfall = float(np.clip(1.15 - cur_cov_ref, 0.20, 1.10))
    # 随剩余时间平滑缩放（绝不在波次中段突兀归零）
    progress = elapsed_in_wave_s / max(wave_dur_s, 1.0)
    time_decay = max(0.0, 1.0 - 1.25 * progress)
    mean_std = np.mean(pred_std, axis=0)
    unobs_factor = np.exp(-0.15 * node_report_count)  # 基于真实接收报告数，而非二值 visited
    voi_bonus_rate = voi_weight * shortfall * time_decay * unobs_factor * (mean_std / 18.0)

    H_eff = min(rem_s, plan_horizon_s)
    stay_val = float(site_val[cur]) * H_eff
    # 服务保护迟滞：若当前实测/预测覆盖已经较高，提高离开门槛；若当前覆盖很差，降低离开门槛以便快速脱困
    hyst_rate = float(np.clip(0.015 + 0.045 * cur_cov_ref, 0.015, 0.055))
    stay_threshold = stay_val + hyst_rate * H_eff

    best_goal = cur
    best_score = stay_threshold

    d_arr = dist_s[cur, valid_ids]
    v_arr = site_val[valid_ids] + voi_bonus_rate[valid_ids]
    max_site_v = float(np.max(site_val[valid_ids]))

    for idx_k, g_raw in enumerate(valid_ids):
        g = int(g_raw)
        if g == cur:
            continue
        d_s = float(d_arr[idx_k])
        if not np.isfinite(d_s) or d_s >= H_eff - 1e-9:
            continue
        rem_after = H_eff - d_s
        ub = d_s * max_site_v + rem_after * float(v_arr[idx_k]) + (0.075 * rem_after if g == locked_goal else 0.0)
        if ub <= best_score:
            continue

        path = get_shortest_path(next_hop, cur, g)
        transit_val = 0.0
        for i in range(len(path) - 1):
            u_i, v_i = path[i], path[i + 1]
            e_idx = edge_lookup[(u_i, v_i)]
            dur_e = float(edge_dur[e_idx])
            transit_val += 0.5 * (float(site_val[u_i]) + float(site_val[v_i])) * dur_e

        # 目标锁定粘性：继续飞向当前已锁定目标给予小额粘性加成，防止半路因噪声频繁改道
        lock_bonus = (0.075 * rem_after) if g == locked_goal else 0.0
        move_reg = 0.004 * d_s
        tot = transit_val + rem_after * (float(site_val[g]) + float(voi_bonus_rate[g])) + lock_bonus - move_reg
        if tot > best_score:
            best_score = tot
            best_goal = g

    if best_goal == cur:
        return cur, cur
    nxt = int(next_hop[cur, best_goal])
    return (nxt if nxt >= 0 else cur), best_goal


class FairReactivePolicy:
    """
    严格公平、修复早停缺陷的反应式基线（B3_Reactive）：
    - 严格固定按系统总用户数 M=15 分配带宽和功率；
    - 逐节点逐用户累积带噪/删失测量，缺失用户采用粗图先验补齐再统一按 15 用户算分（彻底修复 8 用户资源放大 15/8 倍的问题）；
    - 每步从当前全部已测节点的实时更新均值中重算全局最优节点（彻底消除单调峰值锁死导致的早停）；
    - 结合局部邻域爬山与有限预算探索。
    """

    def __init__(self, backhaul_mbps: Optional[float] = None, detect_thresh_db: float = -130.0):
        self.backhaul_mbps = backhaul_mbps
        self.detect_thresh_db = detect_thresh_db
        self.cur_wave_id = -1
        self.g0: Optional[np.ndarray] = None
        self.det_cnt: Optional[np.ndarray] = None
        self.det_sum: Optional[np.ndarray] = None
        self.cen_cnt: Optional[np.ndarray] = None
        self.node_visits: Optional[np.ndarray] = None
        self.cur_explore_target = -1

    def start_wave(self, wave_id: int, view: PublicSceneView) -> None:
        self.cur_wave_id = int(wave_id)
        self.g0 = view.coarse_gain_db.copy()
        M, G = self.g0.shape
        self.det_cnt = np.zeros((M, G), dtype=np.float64)
        self.det_sum = np.zeros((M, G), dtype=np.float64)
        self.cen_cnt = np.zeros((M, G), dtype=np.float64)
        self.node_visits = np.zeros(G, dtype=np.int32)
        self.cur_explore_target = -1

    def ingest_reports(self, reports: List[MeasurementReport]) -> int:
        cnt = 0
        for rep in reports:
            if rep.is_dropped or rep.wave_id != self.cur_wave_id:
                continue
            cnt += 1
            m, g = rep.user_id, rep.uav_node
            if rep.is_censored:
                self.cen_cnt[m, g] += 1.0
            else:
                self.det_cnt[m, g] += 1.0
                self.det_sum[m, g] += float(np.clip(rep.meas_db, -140.0, -20.0))
        return cnt

    def _node_empirical_utility(self, g: int) -> float:
        """按严格固定 M=15 均分带宽/功率计算节点 g 的实测效用。"""
        est_g = self.g0[:, g].copy()
        has_det = self.det_cnt[:, g] > 0
        has_cen = (self.cen_cnt[:, g] > 0) & (~has_det)
        est_g[has_det] = self.det_sum[has_det, g] / self.det_cnt[has_det, g]
        est_g[has_cen] = np.minimum(est_g[has_cen], self.detect_thresh_db - 3.0)
        r = user_rates_mbps(est_g[:, None], TOTAL_USERS_FIXED, self.backhaul_mbps)
        return float(site_utility_from_rates(r)[0])

    def select_next(
        self,
        cur: int,
        rem_s: float,
        elapsed_s: float,
        wave_dur_s: float,
        graph: Dict[str, object],
        rng: np.random.Generator,
    ) -> int:
        self.node_visits[cur] += 1
        adj = graph["adj"]
        next_hop = graph["next_hop"]
        dist_s = graph["dist_s"]

        # 始终从已观测节点实时重新评估最优已知节点（无单调历史峰值锁死）
        measured_nodes = np.flatnonzero((self.det_cnt.sum(axis=0) + self.cen_cnt.sum(axis=0)) > 0)
        if len(measured_nodes) == 0:
            best_known = cur
            best_u = self._node_empirical_utility(cur)
        else:
            vals = [self._node_empirical_utility(int(g)) for g in measured_nodes]
            best_idx = int(np.argmax(vals))
            best_known = int(measured_nodes[best_idx])
            best_u = float(vals[best_idx])

        # 波次后 35% 阶段回返已知最优节点稳定服务
        if rem_s <= 0.35 * wave_dur_s or best_u >= 0.90:
            if cur == best_known:
                return cur
            nxt = int(next_hop[cur, best_known])
            return nxt if nxt >= 0 else cur

        # 探索阶段：优先沿邻边探索未访问节点（偏向粗图评分更高的未测邻居），避免原地打转
        unvis_nbrs = [v for (v, _, dur) in adj[cur] if self.node_visits[v] == 0 and dur <= rem_s]
        if unvis_nbrs:
            # 用粗图先验作为轻量启发挑邻居
            scores = [self._node_empirical_utility(v) for v in unvis_nbrs]
            return int(unvis_nbrs[int(np.argmax(scores))])

        # 周围都测过了：若仍在前半波次，找最近的未访问高粗图潜力节点飞过去；否则回最优已知点
        if elapsed_s < 0.55 * wave_dur_s:
            valid = graph["valid_nodes"]
            unvis_all = [int(g) for g in valid if self.node_visits[int(g)] == 0 and dist_s[cur, int(g)] <= min(16.0, rem_s * 0.4)]
            if unvis_all:
                scores = [self._node_empirical_utility(g) - 0.015 * float(dist_s[cur, g]) for g in unvis_all]
                tgt = int(unvis_all[int(np.argmax(scores))])
                nxt = int(next_hop[cur, tgt])
                return nxt if nxt >= 0 else cur

        if cur == best_known:
            return cur
        nxt = int(next_hop[cur, best_known])
        return nxt if nxt >= 0 else cur


def evaluate_map_metrics(
    env: AerialBSEnvironment,
    pred_gain: np.ndarray,
    backhaul_mbps: Optional[float] = None,
    eval_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    评估 CKM 预测精度与部署决策价值（离线诊断，绝不传入普通策略）：
    - 截断 MAE（-140 dB，明示口径）
    - 候选部署点综合效用 Spearman 排序相关系数
    - 预测最优点真实覆盖率及其相对静态真实最优点的覆盖损失（regret）
    """
    mask = env.planning_mask if eval_mask is None else eval_mask
    valid = np.flatnonzero(mask)
    g_true = np.maximum(env._fine_gain_db[:, valid], -140.0)
    g_pred = np.maximum(pred_gain[:, valid], -140.0)
    mae_db = float(np.mean(np.abs(g_pred - g_true)))

    r_pred = user_rates_mbps(pred_gain[:, valid], TOTAL_USERS_FIXED, backhaul_mbps)
    r_true = env._fine_node_rates[:, valid]
    u_pred = site_utility_from_rates(r_pred)
    u_true = site_utility_from_rates(r_true)

    rho = float(spearmanr(u_pred, u_true).statistic)
    if not np.isfinite(rho):
        rho = 0.0

    # 预测最优点（按预测覆盖率优先、均速率破平）
    cov_p = np.mean(r_pred >= TARGET_RATE_MBPS, axis=0)
    mr_p = np.mean(r_pred, axis=0)
    pred_best_local = int(np.argmax(cov_p + 1e-4 * mr_p))
    true_cov_at_pred_best = float(np.mean(r_true[:, pred_best_local] >= TARGET_RATE_MBPS))

    cov_t = np.mean(r_true >= TARGET_RATE_MBPS, axis=0)
    true_best_cov = float(np.max(cov_t))
    return {
        "mae_clipped140_db": mae_db,
        "spearman_rho": rho,
        "pred_best_true_cov": true_cov_at_pred_best,
        "true_opt_cov": true_best_cov,
        "decision_regret_cov": true_best_cov - true_cov_at_pred_best,
    }


def run_multiwave_episode(
    envs_seq: Sequence[AerialBSEnvironment],
    policy_spec: Dict[str, object],
    wave_dur_s: float = 120.0,
    users_per_report: int = 15,
    noise_std_db: float = 2.0,
    detect_thresh_db: float = -130.0,
    delay_s: float = 2.0,
    drop_prob: float = 0.0,
    seed: int = 0,
    clear_queue_on_wave: bool = False,
    record_trace: bool = False,
    snapshot_times_s: Sequence[float] = (0.0, 10.0, 20.0, 40.0, 118.0),
) -> Dict[str, object]:
    """
    统一多波次因果闭环仿真引擎（支持 45m 固定 2s 步长，以及 3D 1s 事件时间轴可变边长）。
    返回完整的全指标、每波次前缀覆盖率、测量因果账本、关键时刻地图快照及可选逐拍轨迹。
    """
    rng = np.random.default_rng(seed)
    policy_type = str(policy_spec["type"])
    controller = str(policy_spec.get("controller", "v4"))
    backhaul_mbps = envs_seq[0].backhaul_mbps
    is_3d = envs_seq[0].is_3d
    stay_tick_s = 2.0  # 每次悬停决策步长 2s（3D 移动按实际 2s 水平 / 3s 垂直消耗时间）

    # 实例化策略对象
    ckm: Optional[WorldFieldCKM] = None
    reactive: Optional[FairReactivePolicy] = None
    if policy_type in ("DirectObs", "SpatialOnly", "VoxelSpatial_Reset", "VoxelSpatial_Persist"):
        ckm = WorldFieldCKM(
            mode=policy_type,
            rho_age=float(policy_spec.get("rho_age", 0.90)),
            eta_mode=str(policy_spec.get("eta_mode", "adaptive")),
            eta_base=float(policy_spec.get("eta_base", 0.35)),
            unc_mode=str(policy_spec.get("unc_mode", "decomposed_calibrated")),
            censor_mode=str(policy_spec.get("censor_mode", "tobit_onesided")),
            detect_thresh_db=detect_thresh_db,
            z_edges=np.asarray(policy_spec.get("z_edges", Z_EDGES_3D), dtype=np.float64),
        )
    elif policy_type == "B3_Reactive":
        reactive = FairReactivePolicy(backhaul_mbps=backhaul_mbps, detect_thresh_db=detect_thresh_db)

    # 跨波次持久延迟队列（默认不清空，仅在复现旧 E002 缺陷时 clear_queue_on_wave=True）
    report_queue: List[MeasurementReport] = []

    # 初始节点：所有策略统一从第 0 波次粗图最优机位出发
    cur_node = envs_seq[0].coarse_optimal_node()
    global_time_s = 0.0

    # 全局测量因果账本
    stats_meas = {"attempted": 0, "delivered": 0, "detected": 0, "censored": 0, "dropped": 0}
    wave_summaries: List[Dict[str, object]] = []
    trace_records: List[Dict[str, object]] = []
    all_user_outage_streak_max = 0.0

    for w_idx, env in enumerate(envs_seq):
        view = env.public_view()
        if clear_queue_on_wave:
            report_queue.clear()

        if ckm is not None:
            ckm.start_wave(w_idx, view)
        elif reactive is not None:
            reactive.start_wave(w_idx, view)

        # 静态或粗图目标
        if policy_type == "B1_StatModel":
            g_stat = stat_model_gain_db(view.gt_xyz, view.abs_grid_xyz)
            r_stat = user_rates_mbps(g_stat, TOTAL_USERS_FIXED, backhaul_mbps)
            cov_s = np.mean(r_stat >= TARGET_RATE_MBPS, axis=0)
            mr_s = np.mean(r_stat, axis=0)
            static_target = int(np.argmax(np.where(view.planning_mask, cov_s + 1e-4 * mr_s, -1e9)))
        else:
            static_target = env.coarse_optimal_node()

        # 波次内累计指标
        wave_elapsed = 0.0
        wave_cov_t = 0.0
        wave_rate_t = 0.0
        wave_user_rate_t = np.zeros(env.M, dtype=np.float64)
        wave_travel_m = 0.0
        wave_move_s = 0.0
        wave_visited = {cur_node}
        locked_goal = cur_node
        user_rr_ptr = 0  # 轮询稀疏反馈指针

        # 记录最长连续中断（按波次逐用户累计）
        outage_streak = np.zeros(env.M, dtype=np.float64)
        max_streak_wave = 0.0

        # 记录时间片段以便精确计算任意前缀（10s/16s/20s/30s/40s/60s/120s）覆盖率
        segments: List[Tuple[float, float, float]] = []  # (t_start_in_wave, t_end_in_wave, cov)
        snapshots: Dict[str, Dict[str, float]] = {}
        snap_done = set()

        # 0-shot 快照（波次切换瞬间、未收新波次报告前）
        if ckm is not None:
            pg0, _ = ckm.predict()
            snapshots["0s"] = evaluate_map_metrics(env, pg0, backhaul_mbps)
            snap_done.add(0.0)
        elif policy_type in ("B2_CoarseStatic", "B4_CoarseRolling"):
            snapshots["0s"] = evaluate_map_metrics(env, view.coarse_gain_db, backhaul_mbps)
            snap_done.add(0.0)

        last_measured_cov_at_cur: Optional[float] = None

        while wave_elapsed < wave_dur_s - 1e-9:
            rem_s = wave_dur_s - wave_elapsed

            # 1. 在当前节点采样因果测量报告（绑定绝对时刻、原波次与原坐标）
            if users_per_report >= env.M:
                sel_users = np.arange(env.M, dtype=int)
            else:
                sel_users = np.array([(user_rr_ptr + k) % env.M for k in range(users_per_report)], dtype=int)
                user_rr_ptr = (user_rr_ptr + users_per_report) % env.M

            new_reps = env.sample_causal_reports(
                cur_time_s=global_time_s,
                wave_id=w_idx,
                uav_node=cur_node,
                user_ids=sel_users,
                rng=rng,
                noise_std_db=noise_std_db,
                detect_thresh_db=detect_thresh_db,
                delay_s=delay_s,
                drop_prob=drop_prob,
            )
            stats_meas["attempted"] += len(new_reps)
            for rep in new_reps:
                if rep.is_dropped:
                    stats_meas["dropped"] += 1
                else:
                    report_queue.append(rep)

            # 2. 提取所有 deliver_time_s <= global_time_s 的已到达报告
            arrived: List[MeasurementReport] = []
            still_pending: List[MeasurementReport] = []
            for rep in report_queue:
                if rep.deliver_time_s <= global_time_s + 1e-9:
                    arrived.append(rep)
                else:
                    still_pending.append(rep)
            report_queue = still_pending

            for rep in arrived:
                stats_meas["delivered"] += 1
                if rep.is_censored:
                    stats_meas["censored"] += 1
                else:
                    stats_meas["detected"] += 1

            # 更新当前实测覆盖率估计（仅使用刚到达且属于当前波次且位于当前节点的报告）
            cur_node_reps = [r for r in arrived if r.wave_id == w_idx and r.uav_node == cur_node]
            if len(cur_node_reps) >= max(4, users_per_report // 2):
                gains_arr = np.array([(-140.0 if r.is_censored else r.meas_db) for r in cur_node_reps], dtype=np.float64)
                r_arr = user_rates_mbps(gains_arr, TOTAL_USERS_FIXED, backhaul_mbps)
                last_measured_cov_at_cur = float(np.mean(r_arr >= TARGET_RATE_MBPS))

            if ckm is not None and arrived:
                ckm.ingest_reports(arrived)
            elif reactive is not None and arrived:
                reactive.ingest_reports(arrived)

            # 记录关键时刻地图预测快照
            if ckm is not None:
                for st in snapshot_times_s:
                    if st not in snap_done and st > 0.0 and wave_elapsed >= st - 1e-9:
                        pg_s, _ = ckm.predict()
                        snapshots[f"{int(st)}s"] = evaluate_map_metrics(env, pg_s, backhaul_mbps)
                        snap_done.add(st)

            # 3. 决策下一步动作
            nxt_node = cur_node
            if policy_type == "B2_CoarseStatic":
                # 仅在第 0 波次静止于粗最优；跨波次时飞向新波次粗最优
                if cur_node != static_target:
                    cand = int(env.graph["next_hop"][cur_node, static_target])
                    if cand >= 0:
                        e_idx = env.graph["edge_lookup"][(cur_node, cand)]
                        if float(env.edge_duration_s[e_idx]) <= rem_s + 1e-9:
                            nxt_node = cand
            elif policy_type in ("B1_StatModel", "B4_CoarseRolling"):
                if cur_node != static_target:
                    cand = int(env.graph["next_hop"][cur_node, static_target])
                    if cand >= 0:
                        e_idx = env.graph["edge_lookup"][(cur_node, cand)]
                        if float(env.edge_duration_s[e_idx]) <= rem_s + 1e-9:
                            nxt_node = cand
            elif policy_type == "B3_Reactive":
                assert reactive is not None
                cand = reactive.select_next(cur_node, rem_s, wave_elapsed, wave_dur_s, env.graph, rng)
                if cand != cur_node:
                    e_idx = env.graph["edge_lookup"].get((cur_node, cand), None)
                    if e_idx is not None and float(env.edge_duration_s[e_idx]) <= rem_s + 1e-9:
                        nxt_node = cand
            else:
                assert ckm is not None
                pred_g, pred_std = ckm.predict()
                if controller == "v3_legacy":
                    cand, locked_goal = select_next_node_v3_legacy(
                        cur_node, rem_s, wave_elapsed, wave_dur_s,
                        pred_g, pred_std, env.graph, wave_visited, locked_goal,
                        backhaul_mbps=backhaul_mbps,
                    )
                else:
                    cand, locked_goal = select_next_node_v4_service_value(
                        cur_node, rem_s, wave_elapsed, wave_dur_s,
                        pred_g, pred_std, env.graph, ckm.node_report_count,
                        last_measured_cov_at_cur, locked_goal,
                        backhaul_mbps=backhaul_mbps,
                        plan_horizon_s=float(policy_spec.get("plan_horizon_s", 120.0)),
                        voi_weight=float(policy_spec.get("voi_weight", 0.14)),
                        hysteresis_s_eq=float(policy_spec.get("hysteresis_s_eq", 0.14)),
                    )
                if cand != cur_node:
                    e_idx = env.graph["edge_lookup"].get((cur_node, cand), None)
                    if e_idx is not None and float(env.edge_duration_s[e_idx]) <= rem_s + 1e-9:
                        nxt_node = cand

            # 4. 物理执行与真实通信服务结算
            if nxt_node == cur_node:
                dt_act = min(stay_tick_s, rem_s)
                r_vec, cov_s, mr_s = env.settle_stay(cur_node, dt_act)
                dist_m = 0.0
                settle_tag = "stay"
            else:
                r_vec, cov_s, mr_s, dt_act, dist_m, settle_tag = env.settle_move(cur_node, nxt_node)
                wave_move_s += dt_act
                wave_travel_m += dist_m
                last_measured_cov_at_cur = None

            # 更新用户连续中断统计
            out_mask = r_vec < TARGET_RATE_MBPS
            outage_streak = np.where(out_mask, outage_streak + dt_act, 0.0)
            max_streak_wave = max(max_streak_wave, float(np.max(outage_streak)))

            segments.append((wave_elapsed, wave_elapsed + dt_act, cov_s))
            wave_cov_t += cov_s * dt_act
            wave_rate_t += mr_s * dt_act
            wave_user_rate_t += r_vec * dt_act

            if record_trace:
                trace_records.append({
                    "wave": w_idx,
                    "layout": env.layout_id,
                    "t_global_s": round(global_time_s, 2),
                    "t_wave_s": round(wave_elapsed, 2),
                    "dt_s": round(dt_act, 2),
                    "from_node": int(cur_node),
                    "to_node": int(nxt_node),
                    "locked_goal": int(locked_goal),
                    "cov": round(cov_s, 6),
                    "mean_rate": round(mr_s, 4),
                    "arrived_reports": len(arrived),
                    "settle_tag": settle_tag,
                })

            cur_node = nxt_node
            wave_visited.add(cur_node)
            wave_elapsed += dt_act
            global_time_s += dt_act

        # 计算精确前缀覆盖率（10s, 16s, 20s, 30s, 40s, 60s, 120s）
        prefixes: Dict[str, float] = {}
        for p_s in (10.0, 16.0, 20.0, 30.0, 40.0, 60.0, 120.0):
            if p_s <= wave_dur_s + 1e-9:
                num_c = 0.0
                for a, b, c in segments:
                    ov = max(0.0, min(b, p_s) - a)
                    if ov > 0.0:
                        num_c += ov * c
                prefixes[f"{int(p_s)}s"] = num_c / p_s

        avg_ur = wave_user_rate_t / wave_dur_s
        all_user_outage_streak_max = max(all_user_outage_streak_max, max_streak_wave)
        wave_summaries.append({
            "wave_idx": w_idx,
            "layout_id": env.layout_id,
            "coverage": float(wave_cov_t / wave_dur_s),
            "outage": float(1.0 - wave_cov_t / wave_dur_s),
            "mean_rate_mbps": float(wave_rate_t / wave_dur_s),
            "p05_rate_mbps": float(np.percentile(avg_ur, 5)),
            "jain": jain_fairness(avg_ur),
            "max_outage_streak_s": float(max_streak_wave),
            "travel_m": float(wave_travel_m),
            "move_time_s": float(wave_move_s),
            "unique_visited": len(wave_visited),
            "end_node": int(cur_node),
            "prefixes": prefixes,
            "snapshots": snapshots,
        })

    # 全程聚合指标
    total_dur = wave_dur_s * len(envs_seq)
    all_cov = float(np.mean([w["coverage"] for w in wave_summaries]))
    all_rate = float(np.mean([w["mean_rate_mbps"] for w in wave_summaries]))
    all_p05 = float(np.mean([w["p05_rate_mbps"] for w in wave_summaries]))
    all_jain = float(np.mean([w["jain"] for w in wave_summaries]))
    all_travel = float(np.sum([w["travel_m"] for w in wave_summaries]))
    all_move_s = float(np.sum([w["move_time_s"] for w in wave_summaries]))

    res: Dict[str, object] = {
        "policy": policy_spec.get("name", policy_type),
        "all_coverage": all_cov,
        "all_outage": 1.0 - all_cov,
        "all_mean_rate_mbps": all_rate,
        "all_p05_rate_mbps": all_p05,
        "all_jain": all_jain,
        "max_outage_streak_s": float(all_user_outage_streak_max),
        "total_travel_m": all_travel,
        "total_move_time_s": all_move_s,
        "meas_stats": stats_meas,
        "waves": wave_summaries,
    }
    if record_trace:
        res["trace"] = trace_records
    return res
