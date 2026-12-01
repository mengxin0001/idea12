# -*- coding: utf-8 -*-
"""Idea12 E002 核心引擎：支持跨波次持久 3D 体素残差场的 CKM 更新器与 V3 缺口感知滚动部署器。

核心升级（相对 E001 V2）：
1. VoxelSLF_SpatialV3：将 E001 中二级核从衰减过快的 GeoAwareKernel 升级为
   “一级 3D 共享遮挡体素岭回归（绑定世界坐标 3D 建筑体素，可跨全新用户持久复用）
    + 二级空间平滑核（对当前波次用户的局部二阶残差精修）”。
2. 跨波次持续学习接口 `switch_users(...)`：当服务切换到全新一批地面用户时，
   保留并衰减（可选遗忘因子 gamma_wave）已学到的世界系 3D 体素权重 w_slf，
   立即为新用户构造新的射线穿越矩阵 A_new 并生成热启动先验 G0_new + A_new @ w_slf！
3. 覆盖缺口驱动探索（Gap-Aware Exploration）：在 V2 的 LCB + 真实路径评估 + 服务保护滞回基础上，
   根据当前实测未达标比例 (1 - cur_cov) 动态调制探索项，解决 E001 中 seed_2 悲观保守停止问题。
4. 支持回传总容量约束 C_bh（Mbps），按比例公平/水注式裁剪分配单站总速率。
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/working_dir/c_2b4c441a43b557c8")
ASSET_DIR = ROOT / "idea12_assets"
E001_DIR = ROOT / "experiment" / "E001_粗先验信道地图持续修正与空中基站部署_20261125"
E002_DIR = ROOT / "experiment" / "E002_跨波次动态用户持续CKM迁移与回传约束闭环_20261125"
E002_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ASSET_DIR / "scripts" / "e001"))
from numpy_placement import rate_matrix
sys.path.insert(0, str(E001_DIR))
from e001_stage2_ckm_eval import build_ray_voxel_matrix
from e001_stage3_closed_loop import soft_site_utility


def apply_backhaul_cap(rates_mg: np.ndarray, backhaul_mbps: float | None = None, threshold_mbps: float = 5.0) -> np.ndarray:
    """在单机总回传容量约束下对多用户可达速率进行最优达标优先/比例分配。

    物理含义：若单站总接入速率 sum_m r_m > C_bh，则优先满足最容易达标的用户（需求 <= r_m 且 >= threshold_mbps）
    的最低门限 R_min，剩余回传按链路容量比例分配（与 Romero et al. TWC 2024 Sec. VI-B 最大化达标用户数思想一致）。
    """
    r = np.asarray(rates_mg, dtype=np.float64)
    if backhaul_mbps is None or not np.isfinite(backhaul_mbps):
        return r
    out = r.copy()
    M, G = out.shape
    for g in range(G):
        col = out[:, g]
        tot = float(np.sum(col))
        if tot <= backhaul_mbps + 1e-12:
            continue
        # 第一步：在能够独自达到 threshold_mbps 的用户中，按贪心优先分配 R_min 以最大化达标人数
        alloc = np.zeros(M, dtype=np.float64)
        rem_bh = float(backhaul_mbps)
        elig = np.flatnonzero(col >= threshold_mbps)
        # 优先给信道更强（或任意顺序，因每名达标成本均为 threshold_mbps）的用户保障 R_min
        elig = elig[np.argsort(-col[elig])]
        for m in elig:
            if rem_bh >= threshold_mbps:
                alloc[m] = threshold_mbps
                rem_bh -= threshold_mbps
            else:
                break
        # 第二步：剩余回传容量按剩余可承载空间 (col - alloc) 比例分配
        if rem_bh > 1e-9:
            room = np.maximum(col - alloc, 0.0)
            s_room = float(np.sum(room))
            if s_room > 1e-9:
                alloc += rem_bh * (room / s_room)
        out[:, g] = np.minimum(alloc, col)
    return out


class PersistentWorldVoxelCKM:
    """支持跨波次持久世界系 3D 体素残差场 + 局部空间核精修的持续 CKM 更新器。"""

    def __init__(
        self,
        mode: str,  # "CoarseStatic", "SpatialOnly", "VoxelSpatial_Reset", "VoxelSpatial_Persist"
        abs_xyz: np.ndarray,
        ell_space: float = 35.0,
        prior_lambda: float = 0.55,
        slf_lambda: float = 18.0,
        voxel_xy_bins: int = 20,
        censor_db: float = -140.0,
        clip_gain_floor: float = -180.0,
        wave_forget: float = 0.85,
    ):
        self.mode = mode
        self.abs_xyz = np.asarray(abs_xyz, dtype=np.float64)
        self.G = len(self.abs_xyz)
        self.ell_space = ell_space
        self.prior_lambda = prior_lambda
        self.slf_lambda = slf_lambda
        self.voxel_xy_bins = voxel_xy_bins
        self.censor_db = censor_db
        self.clip_gain_floor = clip_gain_floor
        self.wave_forget = wave_forget

        # 预计算候选机位空间核
        diff_g = self.abs_xyz[:, None, :] - self.abs_xyz[None, :, :]
        self.K_sp = np.exp(-0.5 * (np.linalg.norm(diff_g, axis=-1) / self.ell_space) ** 2)

        # 世界坐标系 3D 体素持久化正规方程统计量（跨波次、跨全新用户保留！）
        self.n_vox = voxel_xy_bins * voxel_xy_bins * 2
        self.H_world = np.zeros((self.n_vox, self.n_vox), dtype=np.float64)
        self.b_world = np.zeros(self.n_vox, dtype=np.float64)
        self.w_vox = np.zeros(self.n_vox, dtype=np.float64)

        # 当前波次用户状态
        self.M = 0
        self.g0 = None
        self.gt_xyz = None
        self.A_vox = None
        self.obs_count = None
        self.obs_sum = None
        self.map_version = 0
        self._cached_version = -1
        self._pred_gain = None
        self._pred_std = None

    def set_wave_users(
        self,
        coarse_gain_db: np.ndarray,
        gt_xyz: np.ndarray,
        commit_prev_wave: bool = True,
    ) -> None:
        """切换至新一波次地面用户；若为持久模式，将上一波次观测沉淀至世界系 3D 体素场。"""
        # 将上一波次累积的测量正规方程沉淀进持久世界体素库
        if commit_prev_wave and self.A_vox is not None and self.obs_count is not None:
            if self.mode == "VoxelSpatial_Persist":
                has_obs = self.obs_count > 0
                obs_flat = np.flatnonzero(has_obs.ravel())
                if len(obs_flat) > 0:
                    obs_mean = self.obs_sum[has_obs] / self.obs_count[has_obs]
                    g0_eff = np.maximum(self.g0[has_obs], self.censor_db)
                    res_obs = np.clip(obs_mean - g0_eff, -55.0, 55.0)
                    eff_w = self.obs_count[has_obs] / (1.0 + 0.35 * self.obs_count[has_obs])
                    A_sub = self.A_vox[obs_flat].astype(np.float64)
                    Aw = A_sub * eff_w[:, None]
                    self.H_world = self.wave_forget * self.H_world + Aw.T @ A_sub
                    self.b_world = self.wave_forget * self.b_world + Aw.T @ res_obs
            elif self.mode == "VoxelSpatial_Reset":
                self.H_world.fill(0.0)
                self.b_world.fill(0.0)

        self.g0 = np.asarray(coarse_gain_db, dtype=np.float64).copy()
        self.gt_xyz = np.asarray(gt_xyz, dtype=np.float64).copy()
        self.M = len(self.gt_xyz)
        self.obs_count = np.zeros((self.M, self.G), dtype=np.float64)
        self.obs_sum = np.zeros((self.M, self.G), dtype=np.float64)
        if self.mode in ("VoxelSpatial_Reset", "VoxelSpatial_Persist"):
            self.A_vox = build_ray_voxel_matrix(self.gt_xyz, self.abs_xyz, voxel_xy_bins=self.voxel_xy_bins)
        else:
            self.A_vox = None
        self.map_version += 1
        self._cached_version = -1

    def add_measurements(
        self,
        g_idx: int,
        user_indices: np.ndarray,
        meas_gain_db: np.ndarray,
        censored_mask: np.ndarray | None = None,
        weight: float = 1.0,
    ) -> None:
        if self.mode == "CoarseStatic":
            return
        u_arr = np.asarray(user_indices, dtype=int)
        y_arr = np.asarray(meas_gain_db, dtype=np.float64)
        c_arr = np.asarray(censored_mask, dtype=bool) if censored_mask is not None else np.zeros(len(u_arr), dtype=bool)
        for m, y, is_cen in zip(u_arr, y_arr, c_arr):
            y_eff = self.censor_db if is_cen else float(np.clip(y, self.clip_gain_floor, -20.0))
            self.obs_count[m, g_idx] += weight
            self.obs_sum[m, g_idx] += weight * y_eff
        self.map_version += 1

    def predict(self) -> tuple[np.ndarray, np.ndarray]:
        if self._cached_version == self.map_version:
            return self._pred_gain, self._pred_std

        if self.mode == "CoarseStatic":
            self._pred_gain = self.g0.copy()
            self._pred_std = np.full((self.M, self.G), 18.0, dtype=np.float64)
            self._cached_version = self.map_version
            return self._pred_gain, self._pred_std

        has_obs = self.obs_count > 0
        obs_mean = np.zeros_like(self.g0)
        obs_mean[has_obs] = self.obs_sum[has_obs] / self.obs_count[has_obs]
        g0_eff = np.maximum(self.g0, self.censor_db)
        res_obs = np.zeros_like(self.g0)
        res_obs[has_obs] = np.clip(obs_mean[has_obs] - g0_eff[has_obs], -55.0, 55.0)
        eff_w = self.obs_count / (1.0 + 0.35 * self.obs_count)

        # 1. 一级 3D 共享遮挡体素残差（融合历史持久体素统计 + 当前波次实时观测）
        e_slf = np.zeros_like(self.g0)
        vox_support = np.zeros_like(self.g0)
        if self.mode in ("VoxelSpatial_Reset", "VoxelSpatial_Persist"):
            obs_flat = np.flatnonzero(has_obs.ravel())
            has_world = (self.mode == "VoxelSpatial_Persist") and (np.max(np.abs(self.b_world)) > 1e-9)
            if len(obs_flat) > 0 or has_world:
                H = self.H_world.copy() if has_world else np.zeros((self.n_vox, self.n_vox), dtype=np.float64)
                b = self.b_world.copy() if has_world else np.zeros(self.n_vox, dtype=np.float64)
                if len(obs_flat) > 0:
                    A_sub = self.A_vox[obs_flat].astype(np.float64)
                    w_sub = eff_w.ravel()[obs_flat]
                    y_sub = res_obs.ravel()[obs_flat]
                    Aw = A_sub * w_sub[:, None]
                    H += Aw.T @ A_sub
                    b += Aw.T @ y_sub
                H[np.diag_indices_from(H)] += self.slf_lambda
                self.w_vox = np.linalg.solve(H, b)
                e_slf = np.clip((self.A_vox @ self.w_vox).reshape(self.M, self.G), -40.0, 40.0)
                # 体素证据量：衡量每条射线穿过的体素已被校准的程度，用于降低新用户热启动不确定度
                diag_h = np.diag(H) - self.slf_lambda
                vox_support = ((self.A_vox > 0) @ np.minimum(diag_h / 25.0, 1.0)).reshape(self.M, self.G)

        # 2. 二级局部空间核残差精修（使用纯空间核，避免三核过窄衰减）
        target_res = res_obs - e_slf
        num = (eff_w * target_res) @ self.K_sp  # (M, G)
        den = self.prior_lambda + eff_w @ self.K_sp  # (M, G)
        e_sp = num / den
        # 不确定度综合当前波次空间支撑与世界体素历史支撑
        eff_den = den + 0.35 * np.minimum(vox_support, 2.0)
        pred_std = 18.0 * np.sqrt(self.prior_lambda / eff_den)

        # 融合预测
        has_support = (eff_w @ self.K_sp > 0.05) | (vox_support > 0.25)
        blend_base = np.where(has_support, g0_eff, self.g0)
        pred = np.clip(blend_base + e_slf + e_sp, self.clip_gain_floor, -20.0)
        direct_alpha = self.obs_count / (self.obs_count + 0.35)
        pred[has_obs] = direct_alpha[has_obs] * obs_mean[has_obs] + (1.0 - direct_alpha[has_obs]) * pred[has_obs]

        self._pred_gain = pred
        self._pred_std = pred_std
        self._cached_version = self.map_version
        return pred, pred_std


def select_v3_next_node(
    cur: int,
    locked_goal: int,
    updater: PersistentWorldVoxelCKM,
    dist_mat: np.ndarray,
    next_hop: np.ndarray,
    valid_ids: np.ndarray,
    visited_set: set[int],
    rem_steps: int,
    step_in_wave: int,
    wave_steps: int,
    backhaul_mbps: float | None = None,
    lcb_kappa: float = 0.14,
    beta_explore_base: float = 0.010,
    move_penalty_per_hop: float = 0.16,
    hyst_margin: float = 0.038,
) -> tuple[int, int]:
    """V3 覆盖缺口驱动的置信感知滚动部署决策器。"""
    pred_g, pred_std = updater.predict()
    risk_shift = lcb_kappa * np.clip(pred_std - 4.0, 0.0, 12.0)
    eff_g = pred_g - risk_shift
    pred_r = apply_backhaul_cap(rate_matrix(eff_g), backhaul_mbps=backhaul_mbps)
    site_u = soft_site_utility(pred_r)
    mean_std = np.mean(pred_std, axis=0)

    stay_u = site_u[cur]
    # 覆盖缺口驱动探索：若当前机位未达标缺口大（如 < 0.75），给予更强探索动力去打破粗图悲观锁死
    cur_cov_est = float(np.mean(pred_r[:, cur] >= 5.0))
    gap_factor = np.clip(1.25 - cur_cov_est, 0.25, 1.15)
    progress = step_in_wave / max(wave_steps - 1, 1)
    beta_now = beta_explore_base * gap_factor * max(0.0, 1.0 - 1.5 * progress)

    hops = dist_mat[cur, valid_ids]
    feasible = hops < rem_steps
    stay_total = rem_steps * stay_u

    cand_u = site_u[valid_ids]
    unvis_flag = np.array([0.0 if int(g) in visited_set else 1.0 for g in valid_ids], dtype=float)
    approx_val = (
        (rem_steps - hops) * cand_u
        + hops * 0.5 * (stay_u + cand_u)
        + beta_now * mean_std[valid_ids] * unvis_flag * min(rem_steps, 14)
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
        transit_sum = 0.0
        node_p = cur
        for _ in range(h):
            nxt_p = int(next_hop[node_p, g_cand])
            transit_sum += 0.5 * (site_u[node_p] + site_u[nxt_p])
            node_p = nxt_p
        val = (
            (rem_steps - h) * site_u[g_cand]
            + transit_sum
            + beta_now * mean_std[g_cand] * (0.0 if g_cand in visited_set else 1.0) * min(rem_steps, 14)
            - move_penalty_per_hop * h
        )
        if g_cand == locked_goal:
            val += 0.08
        if val > best_val:
            best_val = val
            best_g = g_cand

    dyn_hyst = hyst_margin * (0.8 + 1.0 * stay_u) * min(rem_steps, 14)
    if best_g != cur and (best_val > stay_total + dyn_hyst):
        return int(next_hop[cur, best_g]), best_g
    return cur, cur
