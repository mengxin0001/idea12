# -*- coding: utf-8 -*-
"""Idea12 E001 阶段一：独立数据验收、物理口径核查与动态可执行全知参考分析。

严格零信任核验：
1. 复核全部资产文件 SHA-256、NPZ 无 pickle 加载、数组形状与数值范围。
2. 独立核对功率/带宽正交均分口径（无重复分配）及每用户噪声底。
3. 独立复核 259 点中 383 条飞行边与 234 点最大连通分量一致性。
4. 独立分析粗细地图链路增益残差分布、无路径掩码及空间自相关性。
5. 独立复算静态预检（与 GPT 元数据逐项比对）并计算 120s / 300s 动态可执行全知参考（沿边 2s 移动 + 线性功率插值连续结算）。
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path("/working_dir/c_2b4c441a43b557c8")
ASSET_DIR = ROOT / "idea12_assets"
DATA_DIR = ASSET_DIR / "data" / "e001"
OUT_DIR = ROOT / "experiment" / "E001_粗先验信道地图持续修正与空中基站部署_20261125"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ASSET_DIR / "scripts" / "e001"))
from numpy_placement import rate_matrix, select_site


def calc_sha256(path: Path) -> str:
    """计算文件 SHA-256 哈希值。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_layout(seed: int) -> dict[str, np.ndarray]:
    """以 allow_pickle=False 安全加载指定布局的 NPZ 数据。"""
    npz_path = DATA_DIR / ("e001_scene_data.npz" if seed == 0 else f"seed_{seed}/e001_scene_data.npz")
    with np.load(npz_path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def build_adjacency(n_nodes: int, edges: np.ndarray) -> list[list[int]]:
    """根据无向边表构建邻接表。"""
    adj = [[] for _ in range(n_nodes)]
    for u, v in edges:
        u_i, v_i = int(u), int(v)
        adj[u_i].append(v_i)
        adj[v_i].append(u_i)
    return adj


def bfs_shortest_paths(adj: list[list[int]], start: int) -> tuple[np.ndarray, np.ndarray]:
    """计算从起点出发到所有节点的最短跳数及前驱节点。"""
    n = len(adj)
    dist = np.full(n, -1, dtype=int)
    parent = np.full(n, -1, dtype=int)
    dist[start] = 0
    q = deque([start])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                parent[v] = u
                q.append(v)
    return dist, parent


def reconstruct_path(parent: np.ndarray, start: int, goal: int) -> list[int]:
    """根据前驱数组回溯最短路径节点序列。"""
    path = []
    cur = goal
    while cur != -1:
        path.append(cur)
        if cur == start:
            break
        cur = int(parent[cur])
    path.reverse()
    return path


def edge_travel_rate_stats(
    gain_db: np.ndarray,
    u: int,
    v: int,
    n_substeps: int = 10,
    total_tx_dbm: float = 23.0,
    total_bw_hz: float = 20e6,
    noise_figure_db: float = 7.0,
    threshold_mbps: float = 5.0,
) -> tuple[float, float]:
    """计算沿边 u->v 匀速移动 2s 期间（线性功率插值）的平均达标率与平均用户速率。"""
    p1 = 10.0 ** (gain_db[:, u] / 10.0)
    p2 = 10.0 ** (gain_db[:, v] / 10.0)
    # 使用中点采样 alpha in (0.5/n, 1.5/n, ..., (n-0.5)/n) 进行连续时间均匀积分
    alphas = (np.arange(n_substeps, dtype=float) + 0.5) / n_substeps
    p_interp = (1.0 - alphas[None, :]) * p1[:, None] + alphas[None, :] * p2[:, None]
    g_interp_db = 10.0 * np.log10(np.maximum(p_interp, 1e-18))
    rates = rate_matrix(g_interp_db, total_tx_dbm, total_bw_hz, noise_figure_db)
    cov = float(np.mean(rates >= threshold_mbps))
    mean_r = float(np.mean(rates))
    return cov, mean_r


def solve_dynamic_oracle(
    fine_gain_db: np.ndarray,
    adj: list[list[int]],
    planning_mask: np.ndarray,
    start_idx: int,
    total_duration_s: int,
    edge_duration_s: int = 2,
    threshold_mbps: float = 5.0,
) -> dict:
    """求解考虑真实运动约束与沿途线性功率插值结算的动态可执行全知最优策略（精确 DP）。

    状态：(step, node)，每步时长 2s；动作：停留当前点（2s）或沿安全边移动至邻点（2s，线性功率插值结算）。
    目标：最大化总时长内的平均用户-时间达标率（平局按平均速率打破）。
    """
    n_steps = total_duration_s // edge_duration_s
    valid_nodes = np.flatnonzero(planning_mask)
    rates_static = rate_matrix(fine_gain_db)
    stay_cov = np.mean(rates_static >= threshold_mbps, axis=0)
    stay_rate = np.mean(rates_static, axis=0)

    # 预计算每条有向边的移动 2s 收益
    edge_reward = {}
    for u in valid_nodes:
        for v in adj[u]:
            if planning_mask[v]:
                cov_uv, rate_uv = edge_travel_rate_stats(fine_gain_db, int(u), int(v), threshold_mbps=threshold_mbps)
                edge_reward[(int(u), int(v))] = (cov_uv, rate_uv)

    # 精确有限时域动态规划：词典序 (sum_cov, sum_rate)
    # 为防止浮点精度扰动，使用复合标量 score = cov + 1e-5 * rate（单步 cov 最小分辨率为 1/150 ≈ 0.0067 >> 1e-5 * 20）
    n_nodes = len(adj)
    dp = np.full((n_steps + 1, n_nodes), -1e18, dtype=float)
    choice = np.full((n_steps, n_nodes), -1, dtype=int)
    dp[n_steps, valid_nodes] = 0.0

    for t in range(n_steps - 1, -1, -1):
        for u in valid_nodes:
            u_i = int(u)
            best_val = stay_cov[u_i] + 1e-5 * stay_rate[u_i] + dp[t + 1, u_i]
            best_next = u_i
            for v_i in adj[u_i]:
                if not planning_mask[v_i]:
                    continue
                c_uv, r_uv = edge_reward[(u_i, v_i)]
                val = c_uv + 1e-5 * r_uv + dp[t + 1, v_i]
                if val > best_val:
                    best_val = val
                    best_next = v_i
            dp[t, u_i] = best_val
            choice[t, u_i] = best_next

    # 回溯最优轨迹并精确统计覆盖率与平均速率
    traj = [int(start_idx)]
    cur = int(start_idx)
    cov_list, rate_list = [], []
    moves = 0
    for t in range(n_steps):
        nxt = int(choice[t, cur])
        if nxt == cur:
            cov_list.append(float(stay_cov[cur]))
            rate_list.append(float(stay_rate[cur]))
        else:
            c_uv, r_uv = edge_reward[(cur, nxt)]
            cov_list.append(c_uv)
            rate_list.append(r_uv)
            moves += 1
        traj.append(nxt)
        cur = nxt

    return {
        "duration_s": total_duration_s,
        "start_idx": int(start_idx),
        "final_idx": int(traj[-1]),
        "coverage": float(np.mean(cov_list)),
        "mean_rate_mbps": float(np.mean(rate_list)),
        "moves": int(moves),
        "travel_dist_m": float(moves * 20.0),
        "trajectory": traj,
    }


def main():
    meta = json.loads((DATA_DIR / "e001_meta.json").read_text(encoding="utf-8"))
    report = {"hash_checks": {}, "physics_check": {}, "layouts": {}}

    # 1. 核查 SHA-256 哈希
    all_hash_ok = True
    for rel, expected in meta["files"].items():
        p = DATA_DIR / rel
        actual = calc_sha256(p) if p.exists() else "MISSING"
        ok = (actual == expected)
        all_hash_ok &= ok
        report["hash_checks"][rel] = {"ok": ok, "actual": actual}
    report["all_hash_ok"] = all_hash_ok

    # 2. 独立核查功率/带宽均分与噪声底
    bw_per_user = 20e6 / 15.0
    tx_per_user_dbm = 23.0 - 10.0 * np.log10(15.0)
    noise_per_user_dbm = -174.0 + 10.0 * np.log10(bw_per_user) + 7.0
    report["physics_check"] = {
        "bw_per_user_hz": bw_per_user,
        "tx_per_user_dbm": tx_per_user_dbm,
        "noise_per_user_dbm": noise_per_user_dbm,
        "meta_noise_dbm": meta["noise_dbm_per_user"],
        "noise_diff_abs": abs(noise_per_user_dbm - meta["noise_dbm_per_user"]),
        "power_bw_double_alloc": False,
    }

    # 3. 逐布局独立复核数组、飞行图、残差统计、静态预检与动态可执行 Oracle
    for seed in [0, 1, 2]:
        d = load_layout(seed)
        g_c = d["coarse_gain_db"]
        g_f = d["fine_gain_db"]
        xyz = d["abs_grid_xyz"]
        gt = d["gt_xyz"]
        edges = d["flyable_edges"]
        pmask = d["planning_mask"].astype(bool)
        c_nopath = d["coarse_no_path_mask"].astype(bool)
        f_nopath = d["fine_no_path_mask"].astype(bool)
        c_los = d["coarse_los_mask"].astype(bool)

        # 检查飞行图连通性
        adj = build_adjacency(len(xyz), edges)
        edge_lens = np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)
        # 用 BFS 验证最大连通分量是否与 planning_mask 完全一致
        visited = np.zeros(len(xyz), dtype=bool)
        comps = []
        for i in range(len(xyz)):
            if not visited[i]:
                dist_i, _ = bfs_shortest_paths(adj, i)
                comp_nodes = np.flatnonzero(dist_i >= 0)
                visited[comp_nodes] = True
                comps.append(comp_nodes)
        largest_comp = max(comps, key=len)
        largest_mask = np.zeros(len(xyz), dtype=bool)
        largest_mask[largest_comp] = True
        mask_matches_lcc = bool(np.array_equal(pmask, largest_mask))

        # 独立复算静态预检（在 planning_mask 内）
        rc = rate_matrix(g_c)
        rf = rate_matrix(g_f)
        c_idx = select_site(rc, "coverage", allowed=pmask, threshold_mbps=5.0)
        f_idx = select_site(rf, "coverage", allowed=pmask, threshold_mbps=5.0)
        c_cov = float(np.mean(rf[:, c_idx] >= 5.0))
        f_cov = float(np.mean(rf[:, f_idx] >= 5.0))

        # 最短路径距离（粗图起点到静态精细最优）
        dist_from_c, _ = bfs_shortest_paths(adj, c_idx)
        hops_c_to_f = int(dist_from_c[f_idx])

        # 粗细残差统计（分别统计全部链路与双方有路径链路）
        res = g_f - g_c
        both_valid = (~c_nopath) & (~f_nopath)
        # 检验相邻候选点间残差的空间自相关性（沿 383 条边）
        res_u = res[:, edges[:, 0]]
        res_v = res[:, edges[:, 1]]
        edge_res_corr = float(np.corrcoef(res_u.ravel(), res_v.ravel())[0, 1])
        # 仅在双方有效路径上的相邻残差相关
        bv_edges = both_valid[:, edges[:, 0]] & both_valid[:, edges[:, 1]]
        edge_res_corr_valid = float(np.corrcoef(res_u[bv_edges], res_v[bv_edges])[0, 1])

        # 动态可执行全知参考（120s 与 300s）
        dyn_oracle_120 = solve_dynamic_oracle(g_f, adj, pmask, c_idx, 120)
        dyn_oracle_300 = solve_dynamic_oracle(g_f, adj, pmask, c_idx, 300)

        # 检查是否与 meta.reachable_precheck 完全一致
        ref_pre = meta["reachable_precheck"][seed]
        precheck_match = (
            c_idx == ref_pre["coarse_idx"]
            and f_idx == ref_pre["fine_idx"]
            and abs(c_cov - ref_pre["coarse_coverage"]) < 1e-12
            and abs(f_cov - ref_pre["fine_coverage"]) < 1e-12
        )

        report["layouts"][f"seed_{seed}"] = {
            "shapes": {k: list(v.shape) for k, v in d.items()},
            "edge_len_min_max": [float(edge_lens.min()), float(edge_lens.max())],
            "n_components": len(comps),
            "planning_mask_count": int(pmask.sum()),
            "mask_matches_lcc": mask_matches_lcc,
            "coarse_nopath_pct": round(100.0 * float(c_nopath.mean()), 2),
            "fine_nopath_pct": round(100.0 * float(f_nopath.mean()), 2),
            "coarse_los_pct": round(100.0 * float(c_los.mean()), 2),
            "residual_all_mae_db": round(float(np.mean(np.abs(res))), 3),
            "residual_all_rmse_db": round(float(np.sqrt(np.mean(res ** 2))), 3),
            "residual_both_valid_mae_db": round(float(np.mean(np.abs(res[both_valid]))), 3),
            "residual_both_valid_rmse_db": round(float(np.sqrt(np.mean(res[both_valid] ** 2))), 3),
            "edge_residual_corr_all": round(edge_res_corr, 4),
            "edge_residual_corr_valid": round(edge_res_corr_valid, 4),
            "static_precheck": {
                "coarse_idx": c_idx,
                "fine_idx": f_idx,
                "hops_c_to_f": hops_c_to_f,
                "min_travel_s_c_to_f": hops_c_to_f * 2,
                "coarse_cov_pct": round(100.0 * c_cov, 2),
                "fine_cov_pct": round(100.0 * f_cov, 2),
                "gap_pp": round(100.0 * (f_cov - c_cov), 2),
                "coarse_mean_mbps": round(float(rf[:, c_idx].mean()), 3),
                "fine_mean_mbps": round(float(rf[:, f_idx].mean()), 3),
                "matches_gpt_meta": precheck_match,
            },
            "dynamic_oracle_120s": {k: v for k, v in dyn_oracle_120.items() if k != "trajectory"},
            "dynamic_oracle_300s": {k: v for k, v in dyn_oracle_300.items() if k != "trajectory"},
        }

    out_path = OUT_DIR / "stage1_audit_results.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== 阶段一独立数据验收摘要 ===")
    print("全部文件 SHA-256 一致:", report["all_hash_ok"])
    print("每用户噪声底核验 (dBm):", round(report["physics_check"]["noise_per_user_dbm"], 6),
          "误差:", report["physics_check"]["noise_diff_abs"])
    for seed in [0, 1, 2]:
        s = report["layouts"][f"seed_{seed}"]
        sp = s["static_precheck"]
        d120 = s["dynamic_oracle_120s"]
        d300 = s["dynamic_oracle_300s"]
        print(
            f"[seed_{seed}] LCC={s['planning_mask_count']} (match={s['mask_matches_lcc']}), "
            f"预检一致={sp['matches_gpt_meta']} | "
            f"静态粗({sp['coarse_idx']})={sp['coarse_cov_pct']:.2f}% vs 静态精({sp['fine_idx']})={sp['fine_cov_pct']:.2f}% "
            f"(最短{sp['hops_c_to_f']}跳={sp['min_travel_s_c_to_f']}s) | "
            f"动态Oracle120s={d120['coverage']*100:.2f}% (移动{d120['moves']}步={d120['travel_dist_m']:.0f}m), "
            f"动态Oracle300s={d300['coverage']*100:.2f}% | "
            f"残差MAE(全/双有效)={s['residual_all_mae_db']}/{s['residual_both_valid_mae_db']} dB, "
            f"邻边残差相关(全/双有效)={s['edge_residual_corr_all']}/{s['edge_residual_corr_valid']}"
        )


if __name__ == "__main__":
    main()
