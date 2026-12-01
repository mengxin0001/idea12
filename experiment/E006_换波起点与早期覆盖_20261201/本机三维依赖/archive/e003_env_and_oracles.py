#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Idea12 E003 统一物理环境、因果测量接口与公平全知参考模块（e003_env_and_oracles.py）
核心保障：
1. 严格隔离环境精细信道真值与普通策略公开视图（PublicSceneView 不含任何 fine 数组）。
2. 统一固定系统用户数 M=15 进行正交带宽与发射功率分配，彻底消除稀疏反馈资源放大偏差。
3. 45m 飞行边全部采用原生 Sionna RT 边中点（edge_mid_45m / hotspots_45m）结算，消除旧线性插值套利。
4. 跨波次延迟报告队列不清空，每条报告携带绝对采样时刻、送达时刻、原用户位置与原波次 ID。
5. 并列提供三类公平全知参考：Oracle_StaticOpt、Oracle_MoveStay、Oracle_ConstrainedDP（支持 2D 与 3D 可变边时长）。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# =========================
# 1. 统一物理通信与回传计算
# =========================

BW_TOTAL_HZ = 20.0e6
TX_TOTAL_DBM = 23.0
NOISE_FIG_DB = 7.0
THERMAL_DBM_HZ = -174.0
TARGET_RATE_MBPS = 5.0
TOTAL_USERS_FIXED = 15


def user_rates_mbps(
    gain_db: np.ndarray,
    total_users: int = TOTAL_USERS_FIXED,
    backhaul_mbps: Optional[float] = None,
    target_mbps: float = TARGET_RATE_MBPS,
) -> np.ndarray:
    """
    根据链路增益计算每用户可达速率（Mbps），严格固定按系统总用户数 total_users=15 均分带宽与发射功率。
    支持输入一维 (K,) 或二维 (K, G) 增益矩阵（即使只传入反馈子集 K < 15，也按 total_users=15 分配资源）。
    """
    g = np.asarray(gain_db, dtype=np.float64)
    bw_u = BW_TOTAL_HZ / float(total_users)
    p_tx_u_dbm = TX_TOTAL_DBM - 10.0 * math.log10(float(total_users))
    noise_u_dbm = THERMAL_DBM_HZ + 10.0 * math.log10(bw_u) + NOISE_FIG_DB
    snr_db = p_tx_u_dbm + g - noise_u_dbm
    snr_lin = np.power(10.0, np.clip(snr_db, -120.0, 120.0) / 10.0)
    rates = (bw_u * np.log2(1.0 + snr_lin)) / 1.0e6
    if backhaul_mbps is not None:
        rates = apply_backhaul_cap(rates, backhaul_mbps=backhaul_mbps, target_mbps=target_mbps)
    return rates


def apply_backhaul_cap(
    rates_mbps: np.ndarray,
    backhaul_mbps: Optional[float],
    target_mbps: float = TARGET_RATE_MBPS,
) -> np.ndarray:
    """
    在给定回传总容量约束（Mbps）下，执行“达标优先 + 剩余容量按接入能力比例分配”的理想调度。
    """
    if backhaul_mbps is None:
        return rates_mbps
    r = np.asarray(rates_mbps, dtype=np.float64)
    squeeze = False
    if r.ndim == 1:
        r = r[:, None]
        squeeze = True
    M, G = r.shape
    out = np.zeros_like(r)
    cap = float(backhaul_mbps)
    for g in range(G):
        col = r[:, g]
        s = float(np.sum(col))
        if s <= cap + 1e-12:
            out[:, g] = col
            continue
        alloc = np.zeros(M, dtype=np.float64)
        rem = cap
        qual = np.where(col >= target_mbps)[0]
        if len(qual) > 0:
            order = qual[np.argsort(col[qual])]
            for u in order:
                if rem >= target_mbps - 1e-12:
                    alloc[u] = target_mbps
                    rem -= target_mbps
                else:
                    break
        if rem > 1e-12:
            headroom = np.maximum(col - alloc, 0.0)
            h_sum = float(np.sum(headroom))
            if h_sum > 1e-12:
                alloc += rem * (headroom / h_sum)
        out[:, g] = alloc
    return out[:, 0] if squeeze else out


def site_utility_from_rates(
    rates_mbps: np.ndarray,
    target_mbps: float = TARGET_RATE_MBPS,
    soft_temp: float = 0.85,
) -> np.ndarray:
    """
    面向服务价值的候选机位综合效用：软覆盖率为主项，平均速率与 5% 边缘速率为次项。
    """
    r = np.asarray(rates_mbps, dtype=np.float64)
    if r.ndim == 1:
        r = r[:, None]
    z = np.clip((r - target_mbps) / soft_temp, -30.0, 30.0)
    soft_cov = 1.0 / (1.0 + np.exp(-z))
    mean_cov = np.mean(soft_cov, axis=0)
    mean_r = np.mean(r, axis=0)
    p05_r = np.percentile(r, 5, axis=0)
    return mean_cov + 0.015 * np.tanh(mean_r / 10.0) + 0.010 * np.tanh(p05_r / 5.0)


def jain_fairness(rates: np.ndarray) -> float:
    """计算 Jain 公平性指数。"""
    x = np.asarray(rates, dtype=np.float64)
    s1 = float(np.sum(x))
    s2 = float(np.sum(x * x))
    if s2 <= 1e-12:
        return 0.0
    return (s1 * s1) / (len(x) * s2)


# =========================
# 2. 图结构、最短路与因果数据类
# =========================

def build_graph_structures(
    num_nodes: int,
    edges: np.ndarray,
    planning_mask: np.ndarray,
    edge_duration_s: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    构建安全飞行图邻接表、无向边索引映射、及基于真实飞行时间（秒）的全对最短路矩阵。
    """
    adj: List[List[Tuple[int, int, float]]] = [[] for _ in range(num_nodes)]
    edge_lookup: Dict[Tuple[int, int], int] = {}
    dur = np.full(len(edges), 2.0, dtype=np.float64) if edge_duration_s is None else np.asarray(edge_duration_s, dtype=np.float64)
    for e_idx, (u_raw, v_raw) in enumerate(edges):
        u, v = int(u_raw), int(v_raw)
        if not (planning_mask[u] and planning_mask[v]):
            continue
        d_s = float(dur[e_idx])
        adj[u].append((v, e_idx, d_s))
        adj[v].append((u, e_idx, d_s))
        edge_lookup[(u, v)] = e_idx
        edge_lookup[(v, u)] = e_idx

    valid_nodes = np.flatnonzero(planning_mask).astype(int)
    dist_s = np.full((num_nodes, num_nodes), np.inf, dtype=np.float64)
    next_hop = np.full((num_nodes, num_nodes), -1, dtype=np.int32)
    hop_cnt = np.full((num_nodes, num_nodes), 9999, dtype=np.int32)

    import heapq
    for src in valid_nodes:
        dist_s[src, src] = 0.0
        next_hop[src, src] = src
        hop_cnt[src, src] = 0
        pq = [(0.0, 0, int(src))]
        while pq:
            d_u, h_u, u = heapq.heappop(pq)
            if d_u > dist_s[src, u] + 1e-9:
                continue
            for v, _, w_s in adj[u]:
                nd = d_u + w_s
                nh = h_u + 1
                if nd < dist_s[src, v] - 1e-9 or (abs(nd - dist_s[src, v]) <= 1e-9 and nh < hop_cnt[src, v]):
                    dist_s[src, v] = nd
                    hop_cnt[src, v] = nh
                    next_hop[src, v] = v if u == src else next_hop[src, u]
                    heapq.heappush(pq, (nd, nh, v))

    return {
        "adj": adj,
        "edge_lookup": edge_lookup,
        "valid_nodes": valid_nodes,
        "dist_s": dist_s,
        "hop_cnt": hop_cnt,
        "next_hop": next_hop,
        "edge_duration_s": dur,
    }


def get_shortest_path(next_hop: np.ndarray, src: int, dst: int) -> List[int]:
    """从 next_hop 矩阵还原从 src 到 dst 的最短路径节点序列。"""
    if src == dst:
        return [src]
    if next_hop[src, dst] < 0:
        return [src]
    path = [src]
    cur = src
    for _ in range(2000):
        if cur == dst:
            break
        nxt = int(next_hop[cur, dst])
        if nxt < 0 or nxt == cur:
            break
        path.append(nxt)
        cur = nxt
    return path


@dataclass(frozen=True)
class MeasurementReport:
    """严格因果无线测量报告：绑定采样时刻、送达时刻、用户坐标与无人机坐标。"""
    sample_time_s: float
    deliver_time_s: float
    wave_id: int
    layout_id: str
    uav_node: int
    uav_xyz: Tuple[float, float, float]
    user_id: int
    user_xyz: Tuple[float, float, float]
    meas_db: float
    is_censored: bool
    is_dropped: bool


@dataclass(frozen=True)
class PublicSceneView:
    """普通策略唯一允许读取的公开场景视图（严禁包含任何精细信道或精细几何）。"""
    layout_id: str
    abs_grid_xyz: np.ndarray
    gt_xyz: np.ndarray
    coarse_gain_db: np.ndarray
    coarse_los_mask: np.ndarray
    coarse_no_path_mask: np.ndarray
    planning_mask: np.ndarray
    flyable_edges: np.ndarray
    edge_duration_s: np.ndarray
    coarse_height_map: np.ndarray
    map_bounds: np.ndarray
    is_3d: bool


class AerialBSEnvironment:
    """
    严格隔离的无人机空中基站仿真环境。
    精细信道真值仅存于私有属性，普通策略只能通过公开视图和因果测量接口交互。
    """

    def __init__(
        self,
        layout_id: str,
        abs_grid_xyz: np.ndarray,
        gt_xyz: np.ndarray,
        coarse_gain_db: np.ndarray,
        fine_gain_db: np.ndarray,
        coarse_los_mask: np.ndarray,
        coarse_no_path_mask: np.ndarray,
        fine_no_path_mask: np.ndarray,
        planning_mask: np.ndarray,
        flyable_edges: np.ndarray,
        coarse_height_map: np.ndarray,
        map_bounds: np.ndarray,
        edge_duration_s: Optional[np.ndarray] = None,
        fine_edge_mid_gain_db: Optional[np.ndarray] = None,
        coarse_edge_mid_gain_db: Optional[np.ndarray] = None,
        is_3d: bool = False,
        backhaul_mbps: Optional[float] = None,
    ):
        self.layout_id = layout_id
        self.abs_grid_xyz = np.asarray(abs_grid_xyz, dtype=np.float64)
        self.gt_xyz = np.asarray(gt_xyz, dtype=np.float64)
        self.coarse_gain_db = np.asarray(coarse_gain_db, dtype=np.float64)
        self._fine_gain_db = np.asarray(fine_gain_db, dtype=np.float64)
        self.coarse_los_mask = np.asarray(coarse_los_mask, dtype=bool)
        self.coarse_no_path_mask = np.asarray(coarse_no_path_mask, dtype=bool)
        self._fine_no_path_mask = np.asarray(fine_no_path_mask, dtype=bool)
        self.planning_mask = np.asarray(planning_mask, dtype=bool)
        self.flyable_edges = np.asarray(flyable_edges, dtype=np.int32)
        self.edge_duration_s = (
            np.full(len(self.flyable_edges), 2.0, dtype=np.float64)
            if edge_duration_s is None
            else np.asarray(edge_duration_s, dtype=np.float64)
        )
        self._fine_edge_mid_gain_db = (
            None if fine_edge_mid_gain_db is None else np.asarray(fine_edge_mid_gain_db, dtype=np.float64)
        )
        self.coarse_edge_mid_gain_db = (
            None if coarse_edge_mid_gain_db is None else np.asarray(coarse_edge_mid_gain_db, dtype=np.float64)
        )
        self.coarse_height_map = np.asarray(coarse_height_map, dtype=np.float64)
        self.map_bounds = np.asarray(map_bounds, dtype=np.float64)
        self.is_3d = bool(is_3d)
        self.backhaul_mbps = backhaul_mbps
        self.M, self.G = self.coarse_gain_db.shape

        self.graph = build_graph_structures(self.G, self.flyable_edges, self.planning_mask, self.edge_duration_s)
        self._fine_node_rates = user_rates_mbps(self._fine_gain_db, TOTAL_USERS_FIXED, backhaul_mbps)
        if self._fine_edge_mid_gain_db is not None:
            self._fine_edge_mid_rates = user_rates_mbps(self._fine_edge_mid_gain_db, TOTAL_USERS_FIXED, backhaul_mbps)
        else:
            self._fine_edge_mid_rates = None

    def public_view(self) -> PublicSceneView:
        """返回普通策略可读的只读公开视图（不含任何精细信道）。"""
        return PublicSceneView(
            layout_id=self.layout_id,
            abs_grid_xyz=self.abs_grid_xyz,
            gt_xyz=self.gt_xyz,
            coarse_gain_db=self.coarse_gain_db,
            coarse_los_mask=self.coarse_los_mask,
            coarse_no_path_mask=self.coarse_no_path_mask,
            planning_mask=self.planning_mask,
            flyable_edges=self.flyable_edges,
            edge_duration_s=self.edge_duration_s,
            coarse_height_map=self.coarse_height_map,
            map_bounds=self.map_bounds,
            is_3d=self.is_3d,
        )

    def coarse_optimal_node(self) -> int:
        """基于粗信道地图选择静态初始部署机位（覆盖率优先，平均速率打破并列）。"""
        rc = user_rates_mbps(self.coarse_gain_db, TOTAL_USERS_FIXED, self.backhaul_mbps)
        cov = np.mean(rc >= TARGET_RATE_MBPS, axis=0)
        mr = np.mean(rc, axis=0)
        sc = np.where(self.planning_mask, cov + 1e-4 * mr, -1e9)
        return int(np.argmax(sc))

    def fine_optimal_node(self) -> int:
        """基于精细信道真值返回静态最优机位（仅用于全知参考与离线指标）。"""
        cov = np.mean(self._fine_node_rates >= TARGET_RATE_MBPS, axis=0)
        mr = np.mean(self._fine_node_rates, axis=0)
        sc = np.where(self.planning_mask, cov + 1e-4 * mr, -1e9)
        return int(np.argmax(sc))

    def settle_stay(self, node: int, duration_s: float) -> Tuple[np.ndarray, float, float]:
        """悬停期间的真实通信服务结算：返回 (每用户速率, 覆盖率, 平均速率)。"""
        r = self._fine_node_rates[:, int(node)]
        return r, float(np.mean(r >= TARGET_RATE_MBPS)), float(np.mean(r))

    def settle_move(self, u: int, v: int) -> Tuple[np.ndarray, float, float, float, float, str]:
        """
        沿合法安全边 (u, v) 飞行期间的通信服务结算。
        - 若存在原生 Sionna RT 边中点（45m 全部 383 条边），采用原生中点求积结算（完全消除线性插值套利）。
        - 若为 3D 新增非 45m 边（尚无原生中点），采用两端点速率均值近似（保守线性平均，非凹功率插值，避免套利）并显式标注口径。
        返回：(每用户等效速率, 覆盖率, 平均速率, 边时长s, 边长度m, 结算口径标签)
        """
        u, v = int(u), int(v)
        if u == v:
            r, cov, mr = self.settle_stay(u, 2.0)
            return r, cov, mr, 2.0, 0.0, "stay"
        e_idx = self.graph["edge_lookup"].get((u, v), None)
        if e_idx is None:
            raise ValueError(f"非法飞行边 ({u}, {v})，不在安全邻接图中")
        dur_s = float(self.edge_duration_s[e_idx])
        dist_m = float(np.linalg.norm(self.abs_grid_xyz[v] - self.abs_grid_xyz[u]))
        if self._fine_edge_mid_rates is not None and e_idx < self._fine_edge_mid_rates.shape[1]:
            r_mid = self._fine_edge_mid_rates[:, e_idx]
            return r_mid, float(np.mean(r_mid >= TARGET_RATE_MBPS)), float(np.mean(r_mid)), dur_s, dist_m, "native_midpoint_rt"
        # 3D 新增边：两端点覆盖率与速率均值保守近似（不做线性功率插值，彻底避免插值套利）
        ru = self._fine_node_rates[:, u]
        rv = self._fine_node_rates[:, v]
        r_avg = 0.5 * (ru + rv)
        cov_avg = 0.5 * (float(np.mean(ru >= TARGET_RATE_MBPS)) + float(np.mean(rv >= TARGET_RATE_MBPS)))
        return r_avg, cov_avg, float(np.mean(r_avg)), dur_s, dist_m, "endpoint_rate_avg_approx"

    def sample_causal_reports(
        self,
        cur_time_s: float,
        wave_id: int,
        uav_node: int,
        user_ids: np.ndarray,
        rng: np.random.Generator,
        noise_std_db: float = 2.0,
        detect_thresh_db: float = -130.0,
        delay_s: float = 2.0,
        drop_prob: float = 0.0,
    ) -> List[MeasurementReport]:
        """
        在当前真实位置 uav_node 采样指定用户的因果无线测量报告。
        - 严格区分：丢包（is_dropped=True，不传递任何信息）、低于门限删失（is_censored=True，仅传递 <= detect_thresh_db）、正常检测。
        """
        reports: List[MeasurementReport] = []
        uav_xyz = tuple(float(x) for x in self.abs_grid_xyz[int(uav_node)])
        for uid_raw in user_ids:
            uid = int(uid_raw)
            is_drop = bool(drop_prob > 0.0 and rng.random() < drop_prob)
            raw_true = float(self._fine_gain_db[uid, int(uav_node)])
            no_path = bool(self._fine_no_path_mask[uid, int(uav_node)])
            noise = float(rng.normal(0.0, noise_std_db)) if noise_std_db > 0.0 else 0.0
            y_noisy = raw_true + noise
            is_cen = bool(no_path or (y_noisy < detect_thresh_db))
            meas_val = float(detect_thresh_db) if is_cen else y_noisy
            gt_xyz = tuple(float(x) for x in self.gt_xyz[uid])
            reports.append(
                MeasurementReport(
                    sample_time_s=float(cur_time_s),
                    deliver_time_s=float(cur_time_s + delay_s),
                    wave_id=int(wave_id),
                    layout_id=self.layout_id,
                    uav_node=int(uav_node),
                    uav_xyz=uav_xyz,
                    user_id=uid,
                    user_xyz=gt_xyz,
                    meas_db=meas_val,
                    is_censored=is_cen,
                    is_dropped=is_drop,
                )
            )
        return reports


# =========================
# 3. 公平全知参考策略（StaticOpt / MoveStay / ConstrainedDP）
# =========================

def evaluate_oracle_static(env: AerialBSEnvironment) -> Dict[str, float]:
    """静态精细地图最优机位（不含移动时延）。"""
    opt = env.fine_optimal_node()
    r, cov, mr = env.settle_stay(opt, 1.0)
    return {
        "opt_node": int(opt),
        "coverage": float(cov),
        "mean_rate_mbps": float(mr),
        "p05_rate_mbps": float(np.percentile(r, 5)),
        "jain": jain_fairness(r),
        "travel_m": 0.0,
    }


def evaluate_oracle_move_stay(
    env: AerialBSEnvironment,
    start_node: int,
    horizon_s: float,
) -> Dict[str, object]:
    """
    赴优悬停全知参考（Oracle_MoveStay）：枚举所有可达目标节点，沿最短时延路径飞抵后悬停至周期结束，
    使用与普通策略完全一致的原生中点结算方式。
    """
    valid = env.graph["valid_nodes"]
    dist_s = env.graph["dist_s"]
    next_hop = env.graph["next_hop"]

    best_score = -1e18
    best_res: Dict[str, object] = {}
    for dst in valid:
        d_s = float(dist_s[start_node, dst])
        if not np.isfinite(d_s) or d_s > horizon_s + 1e-9:
            continue
        path = get_shortest_path(next_hop, start_node, int(dst))
        cov_t = 0.0
        rate_t = 0.0
        user_rate_t = np.zeros(env.M, dtype=np.float64)
        travel_m = 0.0
        elapsed = 0.0
        for i in range(len(path) - 1):
            r_e, c_e, mr_e, dur_e, len_e, _ = env.settle_move(path[i], path[i + 1])
            cov_t += c_e * dur_e
            rate_t += mr_e * dur_e
            user_rate_t += r_e * dur_e
            travel_m += len_e
            elapsed += dur_e
        rem = max(0.0, horizon_s - elapsed)
        if rem > 1e-9:
            r_s, c_s, mr_s = env.settle_stay(int(dst), rem)
            cov_t += c_s * rem
            rate_t += mr_s * rem
            user_rate_t += r_s * rem
        avg_cov = cov_t / horizon_s
        avg_rate = rate_t / horizon_s
        score = avg_cov + 1e-4 * avg_rate - 1e-7 * travel_m
        if score > best_score:
            best_score = score
            avg_ur = user_rate_t / horizon_s
            best_res = {
                "target_node": int(dst),
                "end_node": int(dst),
                "path": [int(x) for x in path],
                "coverage": float(avg_cov),
                "mean_rate_mbps": float(avg_rate),
                "p05_rate_mbps": float(np.percentile(avg_ur, 5)),
                "jain": jain_fairness(avg_ur),
                "travel_m": float(travel_m),
                "move_time_s": float(elapsed),
            }
    return best_res


def evaluate_oracle_constrained_dp(
    env: AerialBSEnvironment,
    start_node: int,
    horizon_s: int,
    tick_s: int = 2,
    move_penalty_per_s: float = 1e-4,
) -> Dict[str, object]:
    """
    同约束全知动态规划参考（Oracle_ConstrainedDP）：
    在离散时间轴 t = 0, tick_s, ..., horizon_s 上，使用与普通策略完全一致的合法边、飞行时长与原生中点结算，
    并加入微小移动正则避免等收益无意义折返。支持 45m（tick_s=2）与 3D 可变边长（tick_s=1，水平2s/垂直3s）。
    """
    H = int(round(horizon_s))
    dt = int(tick_s)
    assert H % dt == 0
    T = H // dt
    valid = env.graph["valid_nodes"]
    adj = env.graph["adj"]

    # 预计算所有悬停与边的收益
    stay_cov = np.zeros(env.G, dtype=np.float64)
    stay_mr = np.zeros(env.G, dtype=np.float64)
    for g in valid:
        _, c, mr = env.settle_stay(int(g), dt)
        stay_cov[g] = c * dt
        stay_mr[g] = mr * dt

    edge_cache: Dict[Tuple[int, int], Tuple[float, float, int, float]] = {}
    for u in valid:
        for v, _, dur_s in adj[int(u)]:
            steps_e = int(round(dur_s / dt))
            _, c_e, mr_e, _, len_e, _ = env.settle_move(int(u), int(v))
            edge_cache[(int(u), int(v))] = (c_e * dur_s, mr_e * dur_s, steps_e, len_e)

    # DP[t, u] = 从时刻 t 位于 u 到终点 T 的最大总得分
    dp = np.full((T + 1, env.G), -1e18, dtype=np.float64)
    choice = np.full((T, env.G), -1, dtype=np.int32)
    dp[T, valid] = 0.0

    for t in range(T - 1, -1, -1):
        for u_raw in valid:
            u = int(u_raw)
            # 悬停 1 个 tick
            best_val = (stay_cov[u] + 1e-4 * stay_mr[u]) + dp[t + 1, u]
            best_nxt = u
            # 沿邻边飞行
            for v, _, dur_s in adj[u]:
                c_tot, mr_tot, steps_e, _ = edge_cache[(u, int(v))]
                if t + steps_e <= T:
                    val = (c_tot + 1e-4 * mr_tot - move_penalty_per_s * dur_s) + dp[t + steps_e, int(v)]
                    if val > best_val + 1e-12:
                        best_val = val
                        best_nxt = int(v)
            dp[t, u] = best_val
            choice[t, u] = best_nxt

    # 回溯轨迹
    t = 0
    cur = int(start_node)
    cov_t = 0.0
    rate_t = 0.0
    user_rate_t = np.zeros(env.M, dtype=np.float64)
    travel_m = 0.0
    move_time_s = 0.0
    traj = [cur]
    while t < T:
        nxt = int(choice[t, cur])
        if nxt == cur or nxt < 0:
            r_s, c_s, mr_s = env.settle_stay(cur, dt)
            cov_t += c_s * dt
            rate_t += mr_s * dt
            user_rate_t += r_s * dt
            t += 1
        else:
            r_e, c_e, mr_e, dur_e, len_e, _ = env.settle_move(cur, nxt)
            steps_e = int(round(dur_e / dt))
            cov_t += c_e * dur_e
            rate_t += mr_e * dur_e
            user_rate_t += r_e * dur_e
            travel_m += len_e
            move_time_s += dur_e
            cur = nxt
            t += steps_e
        traj.append(cur)

    avg_ur = user_rate_t / float(H)
    return {
        "end_node": int(cur),
        "coverage": float(cov_t / float(H)),
        "mean_rate_mbps": float(rate_t / float(H)),
        "p05_rate_mbps": float(np.percentile(avg_ur, 5)),
        "jain": jain_fairness(avg_ur),
        "travel_m": float(travel_m),
        "move_time_s": float(move_time_s),
        "traj_len": len(traj),
    }


def load_e003_45m_envs(assets_root: str = "idea12_assets_e003", backhaul_mbps: Optional[float] = None) -> Dict[str, AerialBSEnvironment]:
    """加载全部 6 套 45m 真实原生中点环境（seed_0/1/2 开发集 + seed_3/4/5 冻结热点测试集）。"""
    envs: Dict[str, AerialBSEnvironment] = {}
    em = np.load(f"{assets_root}/data/e003/edge_mid_45m.npz", allow_pickle=False)
    e001_paths = [
        f"{assets_root}/data/e001/e001_scene_data.npz",
        f"{assets_root}/data/e001/seed_1/e001_scene_data.npz",
        f"{assets_root}/data/e001/seed_2/e001_scene_data.npz",
    ]
    for s, p in enumerate(e001_paths):
        d = np.load(p, allow_pickle=False)
        envs[f"seed_{s}"] = AerialBSEnvironment(
            layout_id=f"seed_{s}",
            abs_grid_xyz=d["abs_grid_xyz"],
            gt_xyz=d["gt_xyz"],
            coarse_gain_db=d["coarse_gain_db"],
            fine_gain_db=d["fine_gain_db"],
            coarse_los_mask=d["coarse_los_mask"],
            coarse_no_path_mask=d["coarse_no_path_mask"],
            fine_no_path_mask=d["fine_no_path_mask"],
            planning_mask=d["planning_mask"],
            flyable_edges=d["flyable_edges"],
            coarse_height_map=d["coarse_height_map"],
            map_bounds=d["map_bounds"],
            fine_edge_mid_gain_db=em["fine_edge_mid_gain_db"][s],
            coarse_edge_mid_gain_db=em["coarse_edge_mid_gain_db"][s],
            is_3d=False,
            backhaul_mbps=backhaul_mbps,
        )

    hs = np.load(f"{assets_root}/data/e003/hotspots_45m.npz", allow_pickle=False)
    ref_d = np.load(e001_paths[0], allow_pickle=False)
    for i, sid in enumerate(hs["seed_ids"]):
        lid = f"seed_{int(sid)}"
        envs[lid] = AerialBSEnvironment(
            layout_id=lid,
            abs_grid_xyz=hs["abs_grid_xyz"],
            gt_xyz=hs["gt_xyz"][i],
            coarse_gain_db=hs["coarse_gain_db"][i],
            fine_gain_db=hs["fine_gain_db"][i],
            coarse_los_mask=hs["coarse_los_mask"][i],
            coarse_no_path_mask=hs["coarse_no_path_mask"][i],
            fine_no_path_mask=hs["fine_no_path_mask"][i],
            planning_mask=hs["planning_mask"],
            flyable_edges=hs["flyable_edges"],
            coarse_height_map=ref_d["coarse_height_map"],
            map_bounds=ref_d["map_bounds"],
            fine_edge_mid_gain_db=hs["fine_edge_mid_gain_db"][i],
            coarse_edge_mid_gain_db=hs["coarse_edge_mid_gain_db"][i],
            is_3d=False,
            backhaul_mbps=backhaul_mbps,
        )
    return envs


def load_e003_3d_envs(assets_root: str = "idea12_assets_e003", backhaul_mbps: Optional[float] = None) -> Dict[str, AerialBSEnvironment]:
    """加载 4 高度层（30/45/60/75m）3D 真实环境（seed_0/1/2），前 383 条 45m 边关联原生中点。"""
    g3 = np.load(f"{assets_root}/data/e003/grid_3d.npz", allow_pickle=False)
    em = np.load(f"{assets_root}/data/e003/edge_mid_45m.npz", allow_pickle=False)
    envs: Dict[str, AerialBSEnvironment] = {}
    for s in range(3):
        envs[f"seed_{s}_3d"] = AerialBSEnvironment(
            layout_id=f"seed_{s}_3d",
            abs_grid_xyz=g3["abs_grid_xyz"],
            gt_xyz=g3["gt_xyz"][s],
            coarse_gain_db=g3["coarse_gain_db"][s],
            fine_gain_db=g3["fine_gain_db"][s],
            coarse_los_mask=g3["coarse_los_mask"][s],
            coarse_no_path_mask=g3["coarse_no_path_mask"][s],
            fine_no_path_mask=g3["fine_no_path_mask"][s],
            planning_mask=g3["planning_mask_3d"],
            flyable_edges=g3["flyable_edges_3d"],
            edge_duration_s=g3["edge_duration_s"],
            coarse_height_map=g3["coarse_height_map"],
            map_bounds=g3["map_bounds"],
            fine_edge_mid_gain_db=em["fine_edge_mid_gain_db"][s],  # 前 383 条边对应原 45m 边
            coarse_edge_mid_gain_db=em["coarse_edge_mid_gain_db"][s],
            is_3d=True,
            backhaul_mbps=backhaul_mbps,
        )
    return envs
