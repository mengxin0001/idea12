# -*- coding: utf-8 -*-
"""Idea12 E001 阶段二：持续 CKM 更新模块实现与独立离线评测。

实现并公平对比五类严格因果的在线地图更新方法：
1. CoarseStatic      : 静态粗糙先验 G0(m, g)，不更新
2. DirectObsOnly     : 仅用历史测量更新已访问节点，不向未测点外推
3. SpatialKernel     : 单用户空间距离高斯核残差校准（带先验空槽 lambda_0）
4. GeoAwareKernel    : 空间距离 + 射线方向夹角 + 粗图增益/LoS 结构感知残差核
5. VoxelSLF_Hybrid   : 3D 共享遮挡体素射线反投影（跨用户/跨机位迁移） + 几何核残差融合

评测维度：
- 已测位置 / 未测位置增益 MAE、RMSE
- 按距最近已测点距离分桶（20m / 40m / 60m / >60m）的未测残差改善
- 跨用户迁移专项测试（留出用户测试：仅用其余 14 个用户的测量推断第 15 个用户的未测链路）
- 候选位置服务质量（覆盖率与平均速率）预测 MAE、Spearman 排序相关系数、Top-5 / Top-10 真实最优机位识别率
"""

from __future__ import annotations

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
from numpy_placement import rate_matrix
sys.path.insert(0, str(OUT_DIR))
from e001_stage1_audit import build_adjacency, load_layout


def build_ray_voxel_matrix(
    gt_xyz: np.ndarray,
    abs_xyz: np.ndarray,
    voxel_xy_bins: int = 20,
    z_bins: tuple[float, ...] = (0.0, 20.0, 45.0),
    n_samples: int = 24,
) -> np.ndarray:
    """构建空地链路的 3D 体素射线穿越权重矩阵 A，形状为 (M*G, N_voxels)。

    物理含义：沿每条地面用户 m 到候选空中基站 g 的直达线段均匀采样，
    统计射线在每个 3D 空间体素内的归一化穿越路径长度（米），
    使共享同一未建模建筑物/遮挡区域的跨用户、跨机位链路能够耦合传递残差。
    """
    m_cnt, g_cnt = len(gt_xyz), len(abs_xyz)
    n_z = len(z_bins) - 1
    n_vox = voxel_xy_bins * voxel_xy_bins * n_z
    A = np.zeros((m_cnt * g_cnt, n_vox), dtype=np.float32)

    # 归一化网格范围 [-200, 200]
    ts = (np.arange(n_samples, dtype=np.float32) + 0.5) / n_samples
    # 排除紧贴用户的首段与紧贴高空点的末段，聚焦建筑遮挡高发中段
    for m in range(m_cnt):
        p0 = gt_xyz[m]
        delta = abs_xyz - p0[None, :]  # (G, 3)
        dist = np.linalg.norm(delta, axis=1)  # (G,)
        # (G, S, 3)
        pts = p0[None, None, :] + delta[:, None, :] * ts[None, :, None]
        ix = np.clip(((pts[:, :, 0] + 200.0) / 400.0 * voxel_xy_bins).astype(np.int32), 0, voxel_xy_bins - 1)
        iy = np.clip(((pts[:, :, 1] + 200.0) / 400.0 * voxel_xy_bins).astype(np.int32), 0, voxel_xy_bins - 1)
        iz = np.where(pts[:, :, 2] < z_bins[1], 0, 1).astype(np.int32)
        vox_id = (iz * voxel_xy_bins + ix) * voxel_xy_bins + iy  # (G, S)
        # 权重按射线总长/采样数并做 1/sqrt(dist) 断层缩放（参见 Romero et al. TWC 2024 Eq.4）
        step_w = (np.sqrt(np.maximum(dist, 1.0)) / n_samples).astype(np.float32)
        for g in range(g_cnt):
            row = m * g_cnt + g
            np.add.at(A[row], vox_id[g], step_w[g])
    return A


class ContinuousCKMUpdater:
    """统一接口的持续在线 CKM 更新器，支持多方法切换与版本追踪。"""

    def __init__(
        self,
        method: str,
        coarse_gain_db: np.ndarray,
        abs_xyz: np.ndarray,
        gt_xyz: np.ndarray,
        coarse_los_mask: np.ndarray,
        coarse_no_path_mask: np.ndarray | None = None,
        ell_space: float = 35.0,
        ell_ang_deg: float = 22.0,
        ell_coarse_db: float = 22.0,
        prior_lambda: float = 0.6,
        slf_lambda: float = 15.0,
        clip_gain_floor: float = -180.0,
        censor_db: float = -140.0,
    ):
        self.method = method
        self.g0 = np.asarray(coarse_gain_db, dtype=np.float64).copy()
        self.abs_xyz = np.asarray(abs_xyz, dtype=np.float64)
        self.gt_xyz = np.asarray(gt_xyz, dtype=np.float64)
        self.c_los = np.asarray(coarse_los_mask, dtype=bool)
        self.c_nopath = (
            np.asarray(coarse_no_path_mask, dtype=bool)
            if coarse_no_path_mask is not None
            else (self.g0 <= -179.0)
        )
        self.M, self.G = self.g0.shape
        self.ell_space = ell_space
        self.ell_ang = np.radians(ell_ang_deg)
        self.ell_coarse = ell_coarse_db
        self.prior_lambda = prior_lambda
        self.slf_lambda = slf_lambda
        self.clip_gain_floor = clip_gain_floor
        self.censor_db = censor_db

        # 预计算候选机位间距离矩阵 (G, G)
        diff_g = self.abs_xyz[:, None, :] - self.abs_xyz[None, :, :]
        self.dist_gg = np.linalg.norm(diff_g, axis=-1)
        self.K_sp = np.exp(-0.5 * (self.dist_gg / self.ell_space) ** 2)

        # 预计算按用户的几何结构相似度核 (M, G, G)
        self.K_geo = np.zeros((self.M, self.G, self.G), dtype=np.float64)
        for m in range(self.M):
            vec = self.abs_xyz - self.gt_xyz[m][None, :]
            unit = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9)
            cos_th = np.clip(unit @ unit.T, -1.0, 1.0)
            ang = np.arccos(cos_th)
            k_ang = np.exp(-0.5 * (ang / self.ell_ang) ** 2)
            # 对无路径粗图先验先截断到 -140 dB 再算相似度，避免 -180 dB 悬崖失真
            g0_clip = np.maximum(self.g0[m], self.censor_db)
            dc = g0_clip[:, None] - g0_clip[None, :]
            k_c = np.exp(-0.5 * (dc / self.ell_coarse) ** 2)
            # 同 LoS 状态加权（不同 LoS 状态衰减 0.45，允许弱跨界但不盲目硬涂抹）
            same_los = (self.c_los[m][:, None] == self.c_los[m][None, :]).astype(np.float64)
            los_factor = 0.45 + 0.55 * same_los
            self.K_geo[m] = self.K_sp * k_ang * k_c * los_factor
            np.fill_diagonal(self.K_geo[m], 1.0)

        # 若为体素射线混合法，预计算体素穿越矩阵与在线正则正规方程缓存
        self.A_vox = None
        if self.method in ("VoxelSLF_Only", "VoxelSLF_Hybrid"):
            self.A_vox = build_ray_voxel_matrix(self.gt_xyz, self.abs_xyz)
            self.n_vox = self.A_vox.shape[1]
            self.H_vox = np.eye(self.n_vox, dtype=np.float64) * self.slf_lambda
            self.b_vox = np.zeros(self.n_vox, dtype=np.float64)

        # 持久化节点级测量统计量（同一链路多次测量取加权平均）
        self.obs_count = np.zeros((self.M, self.G), dtype=np.float64)
        self.obs_sum = np.zeros((self.M, self.G), dtype=np.float64)
        self.obs_censored = np.zeros((self.M, self.G), dtype=bool)
        self.map_version = 0
        self._cached_version = -1
        self._pred_gain = self.g0.copy()
        self._pred_std = np.full((self.M, self.G), 18.0, dtype=np.float64)

    def add_measurements(
        self,
        g_idx: int,
        user_indices: np.ndarray | list[int],
        meas_gain_db: np.ndarray,
        censored_mask: np.ndarray | None = None,
        weight: float = 1.0,
    ) -> None:
        """写入当前机位收到的因果测量报告，递增地图版本号。"""
        if self.method == "CoarseStatic":
            return
        u_arr = np.asarray(user_indices, dtype=int)
        y_arr = np.asarray(meas_gain_db, dtype=np.float64)
        c_arr = (
            np.asarray(censored_mask, dtype=bool)
            if censored_mask is not None
            else np.zeros(len(u_arr), dtype=bool)
        )
        for m, y, is_cen in zip(u_arr, y_arr, c_arr):
            y_eff = self.censor_db if is_cen else float(np.clip(y, self.clip_gain_floor, -20.0))
            self.obs_count[m, g_idx] += weight
            self.obs_sum[m, g_idx] += weight * y_eff
            if is_cen:
                self.obs_censored[m, g_idx] = True
            else:
                self.obs_censored[m, g_idx] = False
        self.map_version += 1

    def predict(self) -> tuple[np.ndarray, np.ndarray]:
        """返回最新预测的全图链路增益矩阵 (M, G) 与不确定度矩阵 (M, G)。"""
        if self._cached_version == self.map_version:
            return self._pred_gain, self._pred_std

        if self.method == "CoarseStatic" or self.map_version == 0:
            self._pred_gain = self.g0.copy()
            self._pred_std = np.full((self.M, self.G), 18.0, dtype=np.float64)
            self._cached_version = self.map_version
            return self._pred_gain, self._pred_std

        # 计算各已测链路的样本均值与先验残差（使用截断后的有效粗图基线避免 -180dB 极值爆炸）
        has_obs = self.obs_count > 0
        obs_mean = np.zeros_like(self.g0)
        obs_mean[has_obs] = self.obs_sum[has_obs] / self.obs_count[has_obs]

        g0_eff = np.maximum(self.g0, self.censor_db)
        res_obs = np.zeros_like(self.g0)
        res_obs[has_obs] = np.clip(obs_mean[has_obs] - g0_eff[has_obs], -55.0, 55.0)
        # 有效测量权重随重复观测次数的饱和递增，防止单点无限压倒邻居
        eff_w = self.obs_count / (1.0 + 0.35 * self.obs_count)

        if self.method == "DirectObsOnly":
            pred = self.g0.copy()
            pred[has_obs] = obs_mean[has_obs]
            std = np.where(has_obs, 3.0 / np.sqrt(np.maximum(self.obs_count, 1.0)), 18.0)
            self._pred_gain, self._pred_std = pred, std
            self._cached_version = self.map_version
            return pred, std

        # 第一阶段：若启用体素射线反投影，求解全局跨用户/跨机位体素残差场
        e_slf = np.zeros_like(self.g0)
        if self.method in ("VoxelSLF_Only", "VoxelSLF_Hybrid"):
            obs_flat = np.flatnonzero(has_obs.ravel())
            if len(obs_flat) > 0:
                A_sub = self.A_vox[obs_flat].astype(np.float64)  # (N_obs, N_vox)
                w_sub = eff_w.ravel()[obs_flat]
                y_sub = res_obs.ravel()[obs_flat]
                # 利用 Woodbury / 直接求解（N_vox=800 时在 CPU 上 < 15ms；当 N_obs < N_vox 用对偶形式更快！）
                if len(obs_flat) < self.n_vox:
                    # 对偶岭回归：w = A^T (A A^T + lambda * diag(1/w_sub))^{-1} y
                    G_mat = A_sub @ A_sub.T
                    G_mat[np.diag_indices_from(G_mat)] += self.slf_lambda / np.maximum(w_sub, 1e-6)
                    alpha = np.linalg.solve(G_mat, y_sub)
                    w_vox = A_sub.T @ alpha
                else:
                    Aw = A_sub * w_sub[:, None]
                    H = Aw.T @ A_sub
                    H[np.diag_indices_from(H)] += self.slf_lambda
                    w_vox = np.linalg.solve(H, Aw.T @ y_sub)
                e_slf = np.clip((self.A_vox @ w_vox).reshape(self.M, self.G), -40.0, 40.0)

        if self.method == "VoxelSLF_Only":
            pred = np.clip(g0_eff + e_slf, self.clip_gain_floor, -20.0)
            # 无观测体素处保留原粗图无路径底噪
            pred[has_obs] = 0.85 * obs_mean[has_obs] + 0.15 * pred[has_obs]
            # 用空间近邻权重近似不确定度
            w_tot = eff_w @ self.K_sp
            std = 18.0 * np.sqrt(self.prior_lambda / (self.prior_lambda + w_tot))
            self._pred_gain, self._pred_std = pred, std
            self._cached_version = self.map_version
            return pred, std

        # 第二阶段：核平滑残差回归（SpatialKernel / GeoAwareKernel / VoxelSLF_Hybrid）
        target_res = res_obs - e_slf if self.method == "VoxelSLF_Hybrid" else res_obs
        pred_res = np.zeros_like(self.g0)
        pred_std = np.zeros_like(self.g0)
        for m in range(self.M):
            K_m = self.K_sp if self.method == "SpatialKernel" else self.K_geo[m]
            w_m = eff_w[m]  # (G,)
            num = K_m @ (w_m * target_res[m])
            den = self.prior_lambda + K_m @ w_m
            pred_res[m] = num / den
            pred_std[m] = 18.0 * np.sqrt(self.prior_lambda / den)

        # 融合预测：未观测且无明显支撑的区域平滑回归原始粗图（含 -180dB 无路径特征）
        support = (eff_w @ self.K_sp)
        blend_base = np.where(support > 0.05, g0_eff, self.g0)
        pred = np.clip(blend_base + e_slf + pred_res, self.clip_gain_floor, -20.0)
        # 对已直接观测的点，给高置信度融合（保留抗噪平滑）
        direct_alpha = self.obs_count / (self.obs_count + 0.35)
        pred[has_obs] = direct_alpha[has_obs] * obs_mean[has_obs] + (1.0 - direct_alpha[has_obs]) * pred[has_obs]

        self._pred_gain, self._pred_std = pred, pred_std
        self._cached_version = self.map_version
        return pred, pred_std


def generate_causal_exploration_walk(
    adj: list[list[int]],
    planning_mask: np.ndarray,
    start_idx: int,
    n_unique_target: int,
    seed: int = 0,
) -> list[int]:
    """生成一条从粗图起点出发、沿安全边连续飞行的因果测量轨迹（优先探索未访邻点）。"""
    rng = np.random.default_rng(seed)
    cur = int(start_idx)
    visited = [cur]
    visited_set = {cur}
    while len(visited_set) < n_unique_target:
        nbrs = [v for v in adj[cur] if planning_mask[v]]
        unvisited = [v for v in nbrs if v not in visited_set]
        nxt = int(rng.choice(unvisited)) if unvisited else int(rng.choice(nbrs))
        visited.append(nxt)
        visited_set.add(nxt)
        cur = nxt
    return visited


def evaluate_predictions(
    pred_gain: np.ndarray,
    fine_gain: np.ndarray,
    abs_xyz: np.ndarray,
    planning_mask: np.ndarray,
    visited_nodes: set[int],
    threshold_mbps: float = 5.0,
) -> dict:
    """全面评估预测地图的增益误差、分层距离误差、候选机位覆盖预测误差与排序精度。"""
    valid_ids = np.flatnonzero(planning_mask)
    vis_mask = np.array([g in visited_nodes for g in valid_ids], dtype=bool)
    unvis_ids = valid_ids[~vis_mask]
    vis_ids = valid_ids[vis_mask]

    # 增益误差在 [-140, 0] 有效截断域评估，避免 -180dB 无路径惩罚掩盖真实服务区精度
    p_clip = np.maximum(pred_gain, -140.0)
    f_clip = np.maximum(fine_gain, -140.0)
    err = p_clip - f_clip

    # 分距离桶未测误差（距最近已测点的欧氏距离）
    vis_xyz = abs_xyz[vis_ids]
    unvis_xyz = abs_xyz[unvis_ids]
    d_min = np.min(np.linalg.norm(unvis_xyz[:, None, :] - vis_xyz[None, :, :], axis=-1), axis=1)
    dist_bins = {}
    for name, lo, hi in [("<=25m", 0.0, 25.0), ("25-45m", 25.0, 45.0), ("45-65m", 45.0, 65.0), (">65m", 65.0, 1e9)]:
        m_bin = (d_min > lo) & (d_min <= hi)
        if np.any(m_bin):
            dist_bins[name] = round(float(np.mean(np.abs(err[:, unvis_ids[m_bin]]))), 3)

    # 候选机位服务质量预测与排序评估（在全部 234 个规划点上）
    r_pred = rate_matrix(pred_gain[:, valid_ids])
    r_true = rate_matrix(fine_gain[:, valid_ids])
    cov_pred = np.mean(r_pred >= threshold_mbps, axis=0)
    cov_true = np.mean(r_true >= threshold_mbps, axis=0)
    mean_pred = np.mean(r_pred, axis=0)
    mean_true = np.mean(r_true, axis=0)

    # 排序打分（覆盖率优先 + 平均速率微权重）
    score_pred = cov_pred + 1e-3 * mean_pred
    score_true = cov_true + 1e-3 * mean_true
    rho_cov, _ = spearmanr(score_pred, score_true)
    rho_rate, _ = spearmanr(mean_pred, mean_true)

    # Top-5 / Top-10 识别：预测 Top-K 中包含的真实 Top-10 比例，以及预测最优点的真实覆盖率
    true_top10 = set(np.argsort(-score_true)[:10].tolist())
    pred_top5 = set(np.argsort(-score_pred)[:5].tolist())
    pred_top10 = set(np.argsort(-score_pred)[:10].tolist())
    best_pred_local = int(np.argmax(score_pred))
    best_true_local = int(np.argmax(score_true))

    return {
        "vis_mae_db": round(float(np.mean(np.abs(err[:, vis_ids]))), 3),
        "unvis_mae_db": round(float(np.mean(np.abs(err[:, unvis_ids]))), 3),
        "unvis_rmse_db": round(float(np.sqrt(np.mean(err[:, unvis_ids] ** 2))), 3),
        "unvis_mae_by_dist": dist_bins,
        "site_cov_mae_pp": round(100.0 * float(np.mean(np.abs(cov_pred - cov_true))), 2),
        "site_rate_mae_mbps": round(float(np.mean(np.abs(mean_pred - mean_true))), 3),
        "spearman_score": round(float(rho_cov), 4),
        "spearman_rate": round(float(rho_rate), 4),
        "top5_hit_in_true_top10": len(pred_top5 & true_top10),
        "top10_recall": round(len(pred_top10 & true_top10) / 10.0, 3),
        "pred_best_true_cov_pct": round(100.0 * float(cov_true[best_pred_local]), 2),
        "oracle_best_true_cov_pct": round(100.0 * float(cov_true[best_true_local]), 2),
    }


def run_cross_user_transfer_test(d: dict, visited_nodes: list[int], noise_std: float = 2.0) -> dict:
    """跨用户迁移专项测试：给 14 个用户在已访点上的测量，评估对第 15 个完全未测用户的未测点预测误差。"""
    g_c, g_f = d["coarse_gain_db"], d["fine_gain_db"]
    pmask = d["planning_mask"].astype(bool)
    valid_ids = np.flatnonzero(pmask)
    rng = np.random.default_rng(42)

    coarse_maes, slf_maes = [], []
    for hold_u in range(g_c.shape[0]):
        train_u = [u for u in range(g_c.shape[0]) if u != hold_u]
        up = ContinuousCKMUpdater(
            "VoxelSLF_Only", g_c, d["abs_grid_xyz"], d["gt_xyz"], d["coarse_los_mask"], d["coarse_no_path_mask"]
        )
        for g in visited_nodes:
            meas = g_f[train_u, g] + rng.normal(0.0, noise_std, size=len(train_u))
            cen = d["fine_no_path_mask"][train_u, g]
            up.add_measurements(g, train_u, meas, cen)
        pred, _ = up.predict()
        f_clip = np.maximum(g_f[hold_u, valid_ids], -140.0)
        c_clip = np.maximum(g_c[hold_u, valid_ids], -140.0)
        p_clip = np.maximum(pred[hold_u, valid_ids], -140.0)
        coarse_maes.append(float(np.mean(np.abs(c_clip - f_clip))))
        slf_maes.append(float(np.mean(np.abs(p_clip - f_clip))))

    return {
        "coarse_holdout_user_mae_db": round(float(np.mean(coarse_maes)), 3),
        "voxel_slf_holdout_user_mae_db": round(float(np.mean(slf_maes)), 3),
        "delta_db": round(float(np.mean(slf_maes) - np.mean(coarse_maes)), 3),
    }


def main():
    meta = json.loads((DATA_DIR / "e001_meta.json").read_text(encoding="utf-8"))
    methods = ["CoarseStatic", "DirectObsOnly", "SpatialKernel", "GeoAwareKernel", "VoxelSLF_Only", "VoxelSLF_Hybrid"]
    budgets = [5, 15, 30]
    noise_std = 2.0  # 含噪条件直接检验实用鲁棒性
    results = {"noise_std_db": noise_std, "layouts": {}, "cross_user_transfer": {}}

    t0 = time.perf_counter()
    for seed in [0, 1, 2]:
        d = load_layout(seed)
        adj = build_adjacency(len(d["abs_grid_xyz"]), d["flyable_edges"])
        pmask = d["planning_mask"].astype(bool)
        start_idx = int(meta["reachable_precheck"][seed]["coarse_idx"])

        # 生成 30 个唯一节点的连续因果飞行轨迹（3 条不同随机游走取平均以稳健评估）
        layout_res = {}
        for b in budgets:
            layout_res[f"budget_{b}"] = {m: [] for m in methods}

        for walk_seed in [101, 102, 103]:
            walk = generate_causal_exploration_walk(adj, pmask, start_idx, max(budgets), seed=walk_seed + seed * 10)
            rng_n = np.random.default_rng(walk_seed * 100 + seed)
            # 预先按因果顺序采集带噪测量（所有方法共享完全相同的测量值）
            all_users = np.arange(d["gt_xyz"].shape[0])
            step_meas = []
            for g in walk:
                y = d["fine_gain_db"][:, g] + rng_n.normal(0.0, noise_std, size=len(all_users))
                cen = d["fine_no_path_mask"][:, g] | (y < -140.0)
                step_meas.append((g, y, cen))

            # 找到首次达到各 budget 唯一节点数的步索引
            seen = set()
            cutoffs = {}
            for step_i, (g, _, _) in enumerate(step_meas):
                seen.add(g)
                if len(seen) in budgets and len(seen) not in cutoffs:
                    cutoffs[len(seen)] = step_i

            for m_name in methods:
                up = ContinuousCKMUpdater(
                    m_name,
                    d["coarse_gain_db"],
                    d["abs_grid_xyz"],
                    d["gt_xyz"],
                    d["coarse_los_mask"],
                    d["coarse_no_path_mask"],
                )
                vis_now = set()
                for step_i, (g, y, cen) in enumerate(step_meas):
                    up.add_measurements(g, all_users, y, cen)
                    vis_now.add(g)
                    for b in budgets:
                        if step_i == cutoffs[b]:
                            pred, _ = up.predict()
                            ev = evaluate_predictions(pred, d["fine_gain_db"], d["abs_grid_xyz"], pmask, vis_now)
                            layout_res[f"budget_{b}"][m_name].append(ev)

        # 汇总 3 条轨迹均值
        summary_b = {}
        for b in budgets:
            summary_b[f"budget_{b}"] = {}
            for m_name in methods:
                lst = layout_res[f"budget_{b}"][m_name]
                agg = {}
                for k in lst[0]:
                    if k == "unvis_mae_by_dist":
                        agg[k] = {
                            dk: round(float(np.mean([x[k][dk] for x in lst if dk in x[k]])), 3)
                            for dk in lst[0][k]
                        }
                    else:
                        agg[k] = round(float(np.mean([x[k] for x in lst])), 4)
                summary_b[f"budget_{b}"][m_name] = agg
        results["layouts"][f"seed_{seed}"] = summary_b

        # 跨用户迁移测试（以 30 唯一点轨迹）
        walk30 = list(dict.fromkeys(generate_causal_exploration_walk(adj, pmask, start_idx, 30, seed=101 + seed * 10)))
        results["cross_user_transfer"][f"seed_{seed}"] = run_cross_user_transfer_test(d, walk30, noise_std=noise_std)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = OUT_DIR / "stage2_ckm_eval_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== 阶段二 CKM 更新模块独立对比完成（耗时 {results['elapsed_s']}s，σ={noise_std} dB）===")
    for b in budgets:
        print(f"\n--- 测量预算 = {b} 个唯一已访节点（三套布局均值）---")
        print(f"{'Method':<18} | {'UnvisMAE':>8} | {'<=25m':>6} | {'25-45m':>6} | {'CovMAE%':>7} | {'Spearman':>8} | {'Top5Hit':>7} | {'BestCov%':>8}")
        for m_name in methods:
            u_mae = np.mean([results["layouts"][f"seed_{s}"][f"budget_{b}"][m_name]["unvis_mae_db"] for s in [0, 1, 2]])
            d25 = np.mean([results["layouts"][f"seed_{s}"][f"budget_{b}"][m_name]["unvis_mae_by_dist"].get("<=25m", np.nan) for s in [0, 1, 2]])
            d45 = np.mean([results["layouts"][f"seed_{s}"][f"budget_{b}"][m_name]["unvis_mae_by_dist"].get("25-45m", np.nan) for s in [0, 1, 2]])
            c_mae = np.mean([results["layouts"][f"seed_{s}"][f"budget_{b}"][m_name]["site_cov_mae_pp"] for s in [0, 1, 2]])
            sp = np.mean([results["layouts"][f"seed_{s}"][f"budget_{b}"][m_name]["spearman_score"] for s in [0, 1, 2]])
            t5 = np.mean([results["layouts"][f"seed_{s}"][f"budget_{b}"][m_name]["top5_hit_in_true_top10"] for s in [0, 1, 2]])
            bc = np.mean([results["layouts"][f"seed_{s}"][f"budget_{b}"][m_name]["pred_best_true_cov_pct"] for s in [0, 1, 2]])
            print(f"{m_name:<18} | {u_mae:8.3f} | {d25:6.3f} | {d45:6.3f} | {c_mae:7.2f} | {sp:8.4f} | {t5:7.2f} | {bc:8.2f}")

    print("\n--- 跨用户迁移（留一用户测试，仅用其他 14 用户测量预测未测第 15 用户）---")
    for s in [0, 1, 2]:
        cu = results["cross_user_transfer"][f"seed_{s}"]
        print(f"[seed_{s}] 粗图MAE={cu['coarse_holdout_user_mae_db']} dB -> VoxelSLF={cu['voxel_slf_holdout_user_mae_db']} dB (Δ={cu['delta_db']} dB)")


if __name__ == "__main__":
    main()
