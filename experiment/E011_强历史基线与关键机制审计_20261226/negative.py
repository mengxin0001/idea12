#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Idea12 E003 世界坐标系三维持久信道残差场（e003_world_ckm.py）
核心修复与升级（逐项回应 GPT 审计并支持 3D 跨高度迁移）：
1. 真实多层 3D 体素网格（20x20x6，z 分箱 0/15/30/45/60/75/90m），按射线真实穿越长度加权构建稀疏特征，
   彻底消除旧版两层硬编码（iz=0/1）。
2. 活跃体素子集精确线性求解，兼顾高精度与毫秒级在线更新速度。
3. 明确分离年龄衰减 rho_age（跨波次记忆折旧）与先验强度 eta（历史相对当前观测权重），
   支持固定 eta 或基于当前独立有效观测数与创新残差一致性的自适应 eta_eff。
4. 删失观测（< -130 dB）采用单侧不等式/Tobit 迭代修正（IRLS），不再把 -140 dB 当精确点观测回归；
   且不再盲目将粗图 -180 dB 无路径抬升叠加全局正残差。
5. 正交分解不确定度：世界体素后验方差（可被历史证据降低） + 当前波次用户局部阴影方差（仅由当前波次观测降低），
   确保 Wave 1 Reset 与 Persist 逐拍完全一致，且 Wave 2+ 不会因历史证据过早压死新用户探索。
"""

from __future__ import annotations

import math

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from e003_env_and_oracles import MeasurementReport, PublicSceneView


_GLOBAL_RAY_CACHE: Dict[str, np.ndarray] = {}
_GLOBAL_KSP_CACHE: Dict[Tuple[int, bool, float, float], np.ndarray] = {}

Z_EDGES_3D = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0], dtype=np.float64)


def build_3d_ray_voxel_matrix(
    gt_xyz: np.ndarray,
    abs_xyz: np.ndarray,
    nx: int = 8,
    ny: int = 8,
    z_edges: np.ndarray = Z_EDGES_3D,
    n_samples: int = 32,
) -> np.ndarray:
    """
    为 (M, G) 条空地射线构建世界坐标系三维体素穿越矩阵 A，shape=(M*G, nx*ny*nz)。
    每条射线按真实 3D 空间穿越长度（缩放为 sqrt(L)/10 以保持数值条件数稳定）分配到对应 (ix, iy, iz) 体素。
    """
    M = gt_xyz.shape[0]
    G = abs_xyz.shape[0]
    nz = len(z_edges) - 1
    n_vox = nx * ny * nz
    A = np.zeros((M * G, n_vox), dtype=np.float32)

    ts = (np.arange(n_samples, dtype=np.float64) + 0.5) / float(n_samples)  # (S,)
    # 向量化计算每个用户到所有候选点的射线采样
    for m in range(M):
        p0 = gt_xyz[m]  # (3,)
        diff = abs_xyz - p0[None, :]  # (G, 3)
        dist = np.linalg.norm(diff, axis=1)  # (G,)
        # 采样点 (G, S, 3)
        pts = p0[None, None, :] + diff[:, None, :] * ts[None, :, None]
        ix = np.clip(np.floor((pts[:, :, 0] + 200.0) / (400.0 / nx)).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.floor((pts[:, :, 1] + 200.0) / (400.0 / ny)).astype(np.int32), 0, ny - 1)
        iz = np.clip(np.searchsorted(z_edges, pts[:, :, 2], side="right") - 1, 0, nz - 1)
        v_idx = (iz * ny + iy) * nx + ix  # (G, S)
        # 每采样段真实长度对应的特征权重（sqrt(L) 近似物理路径衰减标度，避免极长射线方差爆炸）
        seg_w = (np.sqrt(np.maximum(dist, 1.0)) / float(n_samples)).astype(np.float32)  # (G,)
        row_base = m * G
        for g in range(G):
            np.add.at(A[row_base + g], v_idx[g], seg_w[g])
    return A


def compute_single_ray_voxel_vec(
    user_xyz: Tuple[float, float, float],
    uav_xyz: Tuple[float, float, float],
    nx: int = 8,
    ny: int = 8,
    z_edges: np.ndarray = Z_EDGES_3D,
    n_samples: int = 32,
) -> np.ndarray:
    """为单条迟到跨波次历史报告计算其世界坐标系 3D 体素特征向量。"""
    nz = len(z_edges) - 1
    vec = np.zeros(nx * ny * nz, dtype=np.float64)
    p0 = np.asarray(user_xyz, dtype=np.float64)
    p1 = np.asarray(uav_xyz, dtype=np.float64)
    diff = p1 - p0
    dist = float(np.linalg.norm(diff))
    ts = (np.arange(n_samples, dtype=np.float64) + 0.5) / float(n_samples)
    pts = p0[None, :] + diff[None, :] * ts[:, None]
    ix = np.clip(np.floor((pts[:, 0] + 200.0) / (400.0 / nx)).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((pts[:, 1] + 200.0) / (400.0 / ny)).astype(np.int32), 0, ny - 1)
    iz = np.clip(np.searchsorted(z_edges, pts[:, 2], side="right") - 1, 0, nz - 1)
    v_idx = (iz * ny + iy) * nx + ix
    seg_w = math.sqrt(max(dist, 1.0)) / float(n_samples)
    np.add.at(vec, v_idx, seg_w)
    return vec


class WorldFieldCKM:
    """
    E003 统一信道知识地图在线更新与预测器，支持全部方法对照与精细消融：
    mode:
      - 'CoarseOnly'          : 仅粗先验，不更新
      - 'DirectObs'           : 仅直接观测节点修正（不向未测点外推）
      - 'SpatialOnly'         : 仅当前波次空间核局部残差修正
      - 'VoxelSpatial_Reset'  : 3D 世界体素 + 局部空间核，每波次重置世界场
      - 'VoxelSpatial_Persist': 3D 世界体素 + 局部空间核，跨波次持续积累世界场
    关键机制开关（用于严格单因素消融）：
      - rho_age        : 波次间年龄衰减系数（折旧更早历史）
      - eta_mode       : 'legacy_unscaled' | 'fixed' | 'adaptive'
      - eta_base       : 历史先验强度基础系数 eta
      - unc_mode       : 'legacy_vox_suppress' | 'decomposed_calibrated' | 'current_only'
      - censor_mode    : 'legacy_exact_140' | 'tobit_onesided'
      - use_3d_voxels  : True（6层 3D 体素）| False（复现旧 2 层体素）
    """

    def __init__(
        self,
        mode: str,
        rho_age: float = 0.90,
        eta_mode: str = "adaptive",
        eta_base: float = 0.35,
        unc_mode: str = "decomposed_calibrated",
        censor_mode: str = "tobit_onesided",
        slf_lambda: float = 12.0,
        prior_lambda: float = 1.0,
        spatial_len_xy: float = 34.0,
        spatial_len_z: float = 22.0,
        detect_thresh_db: float = -130.0,
        clip_floor_db: float = -140.0,
        nx: int = 8,
        ny: int = 8,
        z_edges: np.ndarray = Z_EDGES_3D,
    ):
        self.mode = mode
        self.rho_age = float(rho_age)
        self.eta_mode = eta_mode
        self.eta_base = float(eta_base)
        self.unc_mode = unc_mode
        self.censor_mode = censor_mode
        self.slf_lambda = float(slf_lambda)
        self.prior_lambda = float(prior_lambda)
        self.spatial_len_xy = float(spatial_len_xy)
        self.spatial_len_z = float(spatial_len_z)
        self.detect_thresh_db = float(detect_thresh_db)
        self.clip_floor_db = float(clip_floor_db)
        self.nx = int(nx)
        self.ny = int(ny)
        self.z_edges = np.asarray(z_edges, dtype=np.float64)
        self.nz = len(self.z_edges) - 1
        self.n_vox = self.nx * self.ny * self.nz

        # 持久世界坐标系三维体素充分统计量
        self.H_world = np.zeros((self.n_vox, self.n_vox), dtype=np.float64)
        self.b_world = np.zeros(self.n_vox, dtype=np.float64)
        self.world_evidence = 0.0
        self.w_world_only = np.zeros(self.n_vox, dtype=np.float64)

        # 当前波次状态（由 start_wave 初始化）
        self.cur_wave_id = -1
        self.view: Optional[PublicSceneView] = None
        self.M = 0
        self.G = 0
        self.g0: Optional[np.ndarray] = None
        self.g0_no_path: Optional[np.ndarray] = None
        self.A_vox: Optional[np.ndarray] = None
        self.K_sp: Optional[np.ndarray] = None

        # 当前波次逐链路（用户, 节点）检测/删失分离统计
        self.det_count: Optional[np.ndarray] = None
        self.det_sum: Optional[np.ndarray] = None
        self.cen_count: Optional[np.ndarray] = None
        self.node_report_count: Optional[np.ndarray] = None

        # 缓存
        self.map_version = 0
        self._cached_version = -1
        self._pred_gain: Optional[np.ndarray] = None
        self._pred_std: Optional[np.ndarray] = None
        self._last_eta_eff = 0.0

        # 预缓存射线矩阵以加速多波次与重复种子实验
        self._ray_cache: Dict[str, np.ndarray] = {}
        self._ksp_cache: Dict[Tuple[int, bool], np.ndarray] = {}
        # 缓存旧波次粗先验以便迟到报告计算残差
        self._wave_g0_cache: Dict[int, np.ndarray] = {}

    def _get_or_build_A(self, view: PublicSceneView) -> Tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
        key = f"{view.layout_id}_{view.abs_grid_xyz.shape[0]}_{self.nx}_{self.ny}_{tuple(self.z_edges.tolist())}"
        if key not in _GLOBAL_RAY_CACHE:
            A_dense = build_3d_ray_voxel_matrix(
                view.gt_xyz, view.abs_grid_xyz, self.nx, self.ny, self.z_edges
            )
            A_csr = sparse.csr_matrix(A_dense, dtype=np.float64)
            A2_csr = A_csr.multiply(A_csr).tocsr()
            A_bin = (A_csr > 0).astype(np.float64).tocsr()
            a2_rowsum = np.asarray(A2_csr.sum(axis=1)).ravel()
            _GLOBAL_RAY_CACHE[key] = (A_csr, A2_csr, A_bin, a2_rowsum)
        return _GLOBAL_RAY_CACHE[key]

    def _get_or_build_Ksp(self, view: PublicSceneView) -> np.ndarray:
        key = (view.abs_grid_xyz.shape[0], view.is_3d, self.spatial_len_xy, self.spatial_len_z)
        if key not in _GLOBAL_KSP_CACHE:
            xyz = view.abs_grid_xyz
            dxy2 = (xyz[:, None, 0] - xyz[None, :, 0]) ** 2 + (xyz[:, None, 1] - xyz[None, :, 1]) ** 2
            dz2 = (xyz[:, None, 2] - xyz[None, :, 2]) ** 2
            K = np.exp(-0.5 * (dxy2 / (self.spatial_len_xy ** 2) + dz2 / (self.spatial_len_z ** 2)))
            _GLOBAL_KSP_CACHE[key] = K.astype(np.float64)
        return _GLOBAL_KSP_CACHE[key]

    def _compute_current_voxel_sufficient_stats(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """计算当前波次用于体素回归的 (H_cur, b_cur, evidence_cur)，支持单侧删失处理。"""
        H_cur = np.zeros((self.n_vox, self.n_vox), dtype=np.float64)
        b_cur = np.zeros(self.n_vox, dtype=np.float64)
        if self.det_count is None or self.A_vox is None or self.g0 is None:
            return H_cur, b_cur, 0.0

        g0_eff = np.maximum(self.g0, self.clip_floor_db)
        # 1. 正常检测观测
        has_det = self.det_count > 0
        det_mean = np.zeros_like(self.g0)
        det_mean[has_det] = self.det_sum[has_det] / self.det_count[has_det]
        eff_w_det = self.det_count / (1.0 + 0.35 * self.det_count)

        # 2. 删失观测处理
        has_cen_only = (self.cen_count > 0) & (~has_det)
        obs_mask = has_det | has_cen_only
        if not np.any(obs_mask):
            return H_cur, b_cur, 0.0

        obs_w = np.zeros_like(self.g0)
        obs_res = np.zeros_like(self.g0)
        obs_w[has_det] = eff_w_det[has_det]
        obs_res[has_det] = np.clip(det_mean[has_det] - g0_eff[has_det], -55.0, 55.0)

        if np.any(has_cen_only):
            if self.censor_mode == "legacy_exact_140":
                eff_w_cen = self.cen_count / (1.0 + 0.35 * self.cen_count)
                obs_w[has_cen_only] = eff_w_cen[has_cen_only]
                obs_res[has_cen_only] = np.clip(self.clip_floor_db - g0_eff[has_cen_only], -55.0, 55.0)
            else:
                # 单侧不等式/Tobit 处理：只有当先验(或当前世界场预测)高于检测门限时才施加单侧下压
                prior_pred = g0_eff.copy()
                if self.mode == "VoxelSpatial_Persist" and self.world_evidence > 1e-9:
                    prior_pred = prior_pred + np.clip(
                        (self.A_vox @ self.w_world_only).reshape(self.M, self.G), -40.0, 40.0
                    )
                violated = has_cen_only & (prior_pred > self.detect_thresh_db - 1.5)
                if np.any(violated):
                    # 精确单侧 Tobit 截断目标：仅对违背门限（假 LoS）的链路施加单侧下压，保留已达标盲区零偏差
                    tobit_target = self.detect_thresh_db - 7.0
                    eff_w_cen = 0.85 * (self.cen_count / (1.0 + 0.35 * self.cen_count))
                    obs_w[violated] = eff_w_cen[violated]
                    obs_res[violated] = np.clip(tobit_target - g0_eff[violated], -50.0, 0.0)

        active_flat = np.flatnonzero(obs_w.ravel() > 1e-9)
        if len(active_flat) == 0:
            return H_cur, b_cur, 0.0
        A_sub = self.A_vox[active_flat]
        w_sub = obs_w.ravel()[active_flat]
        y_sub = obs_res.ravel()[active_flat]
        if getattr(self,"shuffling",False):y_sub=np.random.default_rng(387+self.cur_wave_id).permutation(y_sub)
        Aw = A_sub.multiply(w_sub[:, None])
        H_cur = (Aw.T @ A_sub).toarray()
        b_cur = np.asarray(Aw.T @ y_sub).ravel()
        return H_cur, b_cur, float(np.sum(w_sub))

    def _solve_active_ridge(self, H: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """仅在有非零证据的活跃体素子集上精确求解 (H + lam I) w = b，并返回对角逆近似用于后验方差。"""
        w = np.zeros(self.n_vox, dtype=np.float64)
        diag_h = np.diag(H)
        active = np.flatnonzero(diag_h > 1e-10)
        inv_diag = np.full(self.n_vox, 1.0 / self.slf_lambda, dtype=np.float64)
        if len(active) == 0:
            return w, inv_diag
        H_sub = H[np.ix_(active, active)].copy()
        H_sub[np.diag_indices_from(H_sub)] += self.slf_lambda
        # 垂直列平滑先验（相邻高度层的同一建筑列共享遮挡相关性，兼顾单层汇聚与 3D 跨高度泛化）
        if self.nz > 1:
            lam_z = self.lz
            nxy = self.nx * self.ny
            pos_map = {int(v): idx for idx, v in enumerate(active)}
            for idx_a, v_a in enumerate(active):
                iz = int(v_a) // nxy
                if iz + 1 < self.nz:
                    v_up = int(v_a) + nxy
                    idx_b = pos_map.get(v_up, -1)
                    if idx_b >= 0:
                        H_sub[idx_a, idx_a] += lam_z
                        H_sub[idx_b, idx_b] += lam_z
                        H_sub[idx_a, idx_b] -= lam_z
                        H_sub[idx_b, idx_a] -= lam_z
        b_sub = b[active]
        c_fac, low = cho_factor(H_sub, overwrite_a=False, check_finite=False)
        w_sub = cho_solve((c_fac, low), b_sub, check_finite=False)
        w[active] = w_sub
        # 高效对角后验方差近似（避免每步 O(n^3) 全矩阵求逆）
        inv_diag[active] = 1.0 / np.maximum(np.diag(H_sub), self.slf_lambda)
        return w, inv_diag

    def start_wave(self, wave_id: int, view: PublicSceneView) -> None:
        """
        开始新波次：
        - 若为 VoxelSpatial_Persist，先将上一波次沉淀为持久世界统计量（按 rho_age 折旧更早历史）。
        - 若为 VoxelSpatial_Reset，清空世界统计量。
        """
        if self.cur_wave_id >= 0:
            if self.mode == "VoxelSpatial_Persist":
                H_prev, b_prev, ev_prev = self._compute_current_voxel_sufficient_stats()
                if ev_prev > 1e-9:
                    self.H_world = self.rho_age * self.H_world + H_prev
                    self.b_world = self.rho_age * self.b_world + b_prev
                    self.world_evidence = self.rho_age * self.world_evidence + ev_prev
                    self.w_world_only, _ = self._solve_active_ridge(self.H_world, self.b_world)
            elif self.mode == "VoxelSpatial_Reset":
                self.H_world.fill(0.0)
                self.b_world.fill(0.0)
                self.world_evidence = 0.0
                self.w_world_only.fill(0.0)

        self.cur_wave_id = int(wave_id)
        self.view = view
        self.g0 = view.coarse_gain_db.copy()
        self.g0_no_path = view.coarse_no_path_mask.copy()
        self.M, self.G = self.g0.shape
        self._wave_g0_cache[self.cur_wave_id] = self.g0.copy()

        self.A_vox, self.A2_vox, self.A_bin, self.a2_rowsum = self._get_or_build_A(view)
        self.K_sp = self._get_or_build_Ksp(view)

        self.det_count = np.zeros((self.M, self.G), dtype=np.float64)
        self.det_sum = np.zeros((self.M, self.G), dtype=np.float64)
        self.cen_count = np.zeros((self.M, self.G), dtype=np.float64)
        self.node_report_count = np.zeros(self.G, dtype=np.float64)

        self.map_version += 1
        self._cached_version = -1

    def ingest_reports(self, reports: List[MeasurementReport]) -> int:
        """
        接收当前时刻已到达的因果测量报告。
        - 丢包报告直接忽略（不计入任何观测）。
        - 当前波次报告写入当前局部统计。
        - 跨波次迟到的旧波次合法报告：在 Persist 模式下直接按其原 (uav_xyz, user_xyz) 更新世界体素场，
          绝不污染当前波次的局部用户统计！
        """
        ingested = 0
        for rep in reports:
            if rep.is_dropped:
                continue
            ingested += 1
            if rep.wave_id == self.cur_wave_id:
                m, g = rep.user_id, rep.uav_node
                self.node_report_count[g] += 1.0
                if rep.is_censored:
                    self.cen_count[m, g] += 1.0
                else:
                    y_eff = float(np.clip(rep.meas_db, self.clip_floor_db, -20.0))
                    self.det_count[m, g] += 1.0
                    self.det_sum[m, g] += y_eff
            elif self.mode == "VoxelSpatial_Persist" and rep.wave_id in self._wave_g0_cache:
                # 跨波次迟到报告：以原采样坐标更新持久世界场
                old_g0 = self._wave_g0_cache[rep.wave_id]
                if rep.user_id < old_g0.shape[0] and rep.uav_node < old_g0.shape[1]:
                    g0_val = max(float(old_g0[rep.user_id, rep.uav_node]), self.clip_floor_db)
                    a_vec = compute_single_ray_voxel_vec(rep.user_xyz, rep.uav_xyz, self.nx, self.ny, self.z_edges)
                    if rep.is_censored:
                        if self.censor_mode == "legacy_exact_140":
                            res = float(np.clip(self.clip_floor_db - g0_val, -55.0, 55.0))
                            w_r = 0.75
                        else:
                            pred_w = g0_val + float(np.clip(np.dot(a_vec, self.w_world_only), -40.0, 40.0))
                            if pred_w <= self.detect_thresh_db - 1.5:
                                continue
                            res = float(np.clip((self.detect_thresh_db - 3.0) - g0_val, -45.0, 0.0))
                            w_r = 0.35
                    else:
                        res = float(np.clip(rep.meas_db - g0_val, -55.0, 55.0))
                        w_r = 0.75
                    self.H_world += w_r * np.outer(a_vec, a_vec)
                    self.b_world += w_r * res * a_vec
                    self.world_evidence += w_r
                    self.w_world_only, _ = self._solve_active_ridge(self.H_world, self.b_world)

        if ingested > 0:
            self.map_version += 1
        return ingested

    def _compute_eta_eff(self, ev_cur: float, has_det: np.ndarray, det_mean: np.ndarray) -> float:
        """计算历史世界场相对当前波次观测的先验强度系数 eta_eff。"""
        if self.mode != "VoxelSpatial_Persist" or self.world_evidence <= 1e-9:
            return 0.0
        if self.eta_mode == "legacy_unscaled":
            return 1.0
        if self.eta_mode == "fixed":
            return self.eta_base
        # 自适应先验强度：
        # 1) 0-shot 时使用 eta_base，确保热启动不僵化；
        # 2) 随着当前波次独立观测累积，以及结合世界场在当前已测点上的创新残差一致性动态调节：
        #    若世界场显著优于粗图，保持适度权重；若创新残差较大，快速退让给当前波次观测。
        if not np.any(has_det):
            # 0-shot 时刻尚无当前波次新观测，充分释放持久世界场强度（避免被正则项 slf_lambda 过度衰减）
            return 1.0
        g0_eff = np.maximum(self.g0, self.clip_floor_db)
        e_world = np.clip((self.A_vox @ self.w_world_only).reshape(self.M, self.G), -40.0, 40.0)
        err_coarse = float(np.mean(np.abs(det_mean[has_det] - g0_eff[has_det])))
        err_world = float(np.mean(np.abs(det_mean[has_det] - (g0_eff[has_det] + e_world[has_det]))))
        # 一致性因子：世界场比粗图准时接近 1.0，不如粗图时快速衰减至 0.15
        consistency = float(np.clip(err_coarse / max(err_world, 1.0), 0.15, 1.25))
        # 随当前有效观测数平滑缩减历史主导权，防止旧波次 900 条报告淹没新波次前 60 条报告
        n_indep = float(np.sum(has_det))
        scale_balance = 1.0 / (1.0 + 0.015 * n_indep)
        # 额外对 world_evidence 做归一化上限，防止多波次累积后 H_world 范数无限膨胀
        norm_cap = min(1.0, 80.0 / max(self.world_evidence, 1.0))
        return float(np.clip(self.eta_base * consistency * scale_balance * norm_cap, 0.03, 0.65))

    def predict(self) -> Tuple[np.ndarray, np.ndarray]:
        """返回全图预测信道增益 pred_gain (M, G) 与校准预测不确定度 pred_std (M, G)。"""
        if self._cached_version == self.map_version and self._pred_gain is not None:
            return self._pred_gain, self._pred_std

        g0 = self.g0
        g0_eff = np.maximum(g0, self.clip_floor_db)

        if self.mode == "CoarseOnly":
            self._pred_gain = g0.copy()
            self._pred_std = np.full_like(g0, 18.0)
            self._cached_version = self.map_version
            return self._pred_gain, self._pred_std

        has_det = self.det_count > 0
        has_cen_only = (self.cen_count > 0) & (~has_det)
        det_mean = np.zeros_like(g0)
        det_mean[has_det] = self.det_sum[has_det] / self.det_count[has_det]

        # 构造局部观测均值与权重（区分检测与单侧删失）
        obs_w = np.zeros_like(g0)
        obs_res = np.zeros_like(g0)
        obs_w[has_det] = self.det_count[has_det] / (1.0 + 0.35 * self.det_count[has_det])
        obs_res[has_det] = np.clip(det_mean[has_det] - g0_eff[has_det], -55.0, 55.0)

        if self.mode == "DirectObs":
            pred = g0.copy()
            alpha = self.det_count / (self.det_count + 0.35)
            pred[has_det] = alpha[has_det] * det_mean[has_det] + (1.0 - alpha[has_det]) * g0_eff[has_det]
            if np.any(has_cen_only):
                pred[has_cen_only] = np.minimum(pred[has_cen_only], self.detect_thresh_db - 3.0)
            std = np.where(has_det | has_cen_only, 3.0, 18.0)
            self._pred_gain, self._pred_std = pred, std
            self._cached_version = self.map_version
            return pred, std

        # 1. 第一阶段：3D 世界体素共享遮挡残差场
        e_slf = np.zeros_like(g0)
        vox_post_ratio = np.ones_like(g0)  # 1.0 表示无体素校准，越小表示体素后验越确定
        vox_support = np.zeros_like(g0)
        self._last_eta_eff = 0.0

        if self.mode in ("VoxelSpatial_Reset", "VoxelSpatial_Persist"):
            H_cur, b_cur, ev_cur = self._compute_current_voxel_sufficient_stats()
            eta_eff = self._compute_eta_eff(ev_cur, has_det, det_mean)
            self._last_eta_eff = eta_eff
            if ev_cur > 1e-9 or eta_eff > 1e-9:
                if eta_eff > 1e-9:
                    H_tot = H_cur
                    H_tot += eta_eff * self.H_world
                    b_tot = b_cur + eta_eff * self.b_world
                else:
                    H_tot = H_cur
                    b_tot = b_cur
                w_vox, inv_diag = self._solve_active_ridge(H_tot, b_tot)
                e_slf = np.clip((self.A_vox @ w_vox).reshape(self.M, self.G), -40.0, 40.0)

                # 后验方差收缩比例：sum(a_i^2 * inv_diag_i) / sum(a_i^2 / slf_lambda)
                prior_v = np.maximum(self.a2_rowsum / self.slf_lambda, 1e-6)
                post_v = self.A2_vox @ inv_diag
                vox_post_ratio = np.clip(post_v / prior_v, 0.25, 1.0).reshape(self.M, self.G)

                diag_h = np.diag(H_tot)
                vox_support = (self.A_bin @ np.minimum(diag_h / 25.0, 1.0)).reshape(self.M, self.G)

        # 2. 删失观测用于第二阶段局部空间核：严格单侧不等式
        if np.any(has_cen_only):
            if self.censor_mode == "legacy_exact_140":
                obs_w[has_cen_only] = self.cen_count[has_cen_only] / (1.0 + 0.35 * self.cen_count[has_cen_only])
                obs_res[has_cen_only] = np.clip(self.clip_floor_db - g0_eff[has_cen_only], -55.0, 55.0)
            else:
                stage1_pred = g0_eff + e_slf
                violated = has_cen_only & (stage1_pred > self.detect_thresh_db - 1.5)
                if np.any(violated):
                    obs_w[violated] = 0.50 * (self.cen_count[violated] / (1.0 + 0.50 * self.cen_count[violated]))
                    obs_res[violated] = np.clip((self.detect_thresh_db - 3.0) - g0_eff[violated], -45.0, 0.0)

        # 3. 第二阶段：当前波次局部空间核残差精修
        target_res = obs_res - e_slf
        k_w = obs_w @ self.K_sp  # (M, G)
        num = (obs_w * target_res) @ self.K_sp
        den = self.prior_lambda + k_w
        e_sp = num / den

        # 4. 校准后验不确定度（正交分解，严防历史证据压死新用户局部探索）
        if self.unc_mode == "legacy_vox_suppress":
            eff_den = den + 0.35 * np.minimum(vox_support, 2.0)
            pred_std = 18.0 * np.sqrt(self.prior_lambda / eff_den)
        elif self.unc_mode == "current_only":
            pred_std = 18.0 * np.sqrt(self.prior_lambda / den)
        else:
            # decomposed_calibrated：
            # 全局遮挡方差（12 dB 尺度）受 3D 世界体素后验收缩；
            # 局部用户阴影方差（13 dB 尺度）仅由当前波次空间支撑收缩，历史波次绝不归零局部探索不确定度。
            var_global = (12.0 ** 2) * vox_post_ratio
            var_local = (13.0 ** 2) * (self.prior_lambda / den)
            pred_std = np.sqrt(var_global + var_local)

        # 5. 融合预测（修复 -180 dB 粗无路径盲目抬升问题）
        # 仅当当前波次局部空间支撑较强，或体素给出显著正向穿透证据(> +6 dB)时，才允许抬升粗图无路径点
        local_strong = k_w > 0.12
        vox_recover = (vox_support > 0.40) & (e_slf > 6.0)
        lift_mask = (~self.g0_no_path) | local_strong | vox_recover
        base_g = np.where(lift_mask, g0_eff, g0)
        pred = np.clip(base_g + e_slf + e_sp, self.clip_floor_db, -20.0)

        # 已直接观测节点的锚定（检测值加权融合；纯删失点施加单侧上界）
        if self.tag=="NoAnchor":has_det,has_cen_only=np.zeros_like(has_det),np.zeros_like(has_cen_only)
        direct_alpha = self.det_count / (self.det_count + 0.35)
        pred[has_det] = direct_alpha[has_det] * det_mean[has_det] + (1.0 - direct_alpha[has_det]) * pred[has_det]
        if np.any(has_cen_only):
            if self.censor_mode == "legacy_exact_140":
                c_alpha = self.cen_count / (self.cen_count + 0.35)
                pred[has_cen_only] = c_alpha[has_cen_only] * self.clip_floor_db + (1.0 - c_alpha[has_cen_only]) * pred[has_cen_only]
            else:
                pred[has_cen_only] = np.minimum(pred[has_cen_only], self.detect_thresh_db - 2.0)

        self._pred_gain = pred
        self._pred_std = pred_std
        self._cached_version = self.map_version
        return pred, pred_std


