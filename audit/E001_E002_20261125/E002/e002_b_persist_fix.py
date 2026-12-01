# -*- coding: utf-8 -*-
"""Idea12 E002-B 诊断修复验证：解决跨波次持久体素场的“历史惯性阻尼”问题。

根因诊断：
- 初版 Persist (wave_forget=0.85) 虽然在 Wave 2&3 刚切换时实现了极强的 0-shot 热启动
  （Spearman 0.3924 -> 0.5396, 预测最优点真实覆盖率 31.11% -> 43.22%），
  但因历史 H_world 权重过大，在 Wave 2&3 采到新用户直接测量后阻碍了局部快速适应，
  且过早压低了新用户的探索不确定度。

修复方案（Persist_Calibrated）：
- 沉淀历史体素场时采用适度先验权重（wave_forget=0.20），使其在 0-shot 冷启动瞬间提供
  强几何指引，而在新波次获得真实测量后迅速让位于新用户直接观测；
- 同时保持新波次用户自身的探索不确定度不被旧用户支撑过度压低。
"""

from __future__ import annotations

from itertools import permutations
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path("/working_dir/c_2b4c441a43b557c8")
ASSET_DIR = ROOT / "idea12_assets"
DATA_DIR = ASSET_DIR / "data" / "e001"
E001_DIR = ROOT / "experiment" / "E001_粗先验信道地图持续修正与空中基站部署_20261125"
E002_DIR = ROOT / "experiment" / "E002_跨波次动态用户持续CKM迁移与回传约束闭环_20261125"

sys.path.insert(0, str(E001_DIR))
from e001_stage1_audit import build_adjacency, load_layout
from e001_stage3_closed_loop import calc_gcr, precompute_all_pairs_shortest
sys.path.insert(0, str(E002_DIR))
import e002_core_persistent_ckm as core_mod
from e002_run_all_experiments import run_multiwave_episode


def main():
    meta = json.loads((DATA_DIR / "e001_meta.json").read_text(encoding="utf-8"))
    e002_all = json.loads((E002_DIR / "E002_all_results.json").read_text(encoding="utf-8"))
    layouts_data = {s: load_layout(s) for s in [0, 1, 2]}
    adj = build_adjacency(len(layouts_data[0]["abs_grid_xyz"]), layouts_data[0]["flyable_edges"])
    pmask = layouts_data[0]["planning_mask"].astype(bool)
    dist_mat, next_hop = precompute_all_pairs_shortest(adj, pmask)
    starts = {s: int(meta["reachable_precheck"][s]["coarse_idx"]) for s in [0, 1, 2]}

    all_perms = list(permutations([0, 1, 2]))
    mw_seeds = list(range(5))

    # 通过子类覆盖 wave_forget=0.20 且保持新波次探索不确定度不衰减
    OrigCls = core_mod.PersistentWorldVoxelCKM

    class CalibratedPersistCKM(OrigCls):
        def __init__(self, mode, abs_xyz, **kwargs):
            kwargs["wave_forget"] = 0.20
            super().__init__(mode, abs_xyz, **kwargs)

        def predict(self):
            pred, _ = super().predict()
            # 仅基于当前波次空间支撑计算不确定度，保留新波次必要的探索动力
            eff_w = self.obs_count / (1.0 + 0.35 * self.obs_count)
            den = self.prior_lambda + eff_w @ self.K_sp
            pred_std = 18.0 * np.sqrt(self.prior_lambda / den)
            self._pred_std = pred_std
            return pred, pred_std

    import e002_run_all_experiments as run_mod
    run_mod.PersistentWorldVoxelCKM = CalibratedPersistCKM

    t0 = time.perf_counter()
    recs = []
    for perm in all_perms:
        perm_str = "->".join(f"S{i}" for i in perm)
        runs = [
            run_multiwave_episode(
                "Proposed_VoxelSpatial_Persist", perm, layouts_data, adj, dist_mat, next_hop,
                starts[perm[0]], 120, rng_seed=3000 + 100 * all_perms.index(perm) + rs
            )["overall"]
            for rs in mw_seeds
        ]
        ws_rho23 = round(float(np.mean([w["zero_shot_spearman"] for x in runs for w in x["warm_start"] if w["wave"] >= 2])), 4)
        ws_best23 = round(float(np.mean([w["zero_shot_best_true_cov_pct"] for x in runs for w in x["warm_start"] if w["wave"] >= 2])), 2)
        recs.append({
            "perm": perm_str,
            "coverage_pct": round(float(np.mean([x["coverage_pct"] for x in runs])), 3),
            "wave1_cov_pct": round(float(np.mean([x["wave1_cov_pct"] for x in runs])), 3),
            "wave23_cov_pct": round(float(np.mean([x["wave23_cov_pct"] for x in runs])), 3),
            "mean_rate_mbps": round(float(np.mean([x["mean_rate_mbps"] for x in runs])), 3),
            "travel_dist_m": round(float(np.mean([x["travel_dist_m"] for x in runs])), 1),
            "wave23_dist_m": round(float(np.mean([x["wave23_dist_m"] for x in runs])), 1),
            "ws23_spearman": ws_rho23,
            "ws23_best_true_cov_pct": ws_best23,
        })

    mw_macro = e002_all["E002_B_multiwave_360s"]["macro_avg"]
    b2_all = mw_macro["B2_CoarseReinit"]["coverage_pct"]
    b3_all = mw_macro["B3_Reactive_Reset"]["coverage_pct"]
    or_all = mw_macro["Oracle_MultiWave"]["coverage_pct"]
    b2_w23 = mw_macro["B2_CoarseReinit"]["wave23_cov_pct"]
    b3_w23 = mw_macro["B3_Reactive_Reset"]["wave23_cov_pct"]
    or_w23 = mw_macro["Oracle_MultiWave"]["wave23_cov_pct"]

    c_all = round(float(np.mean([x["coverage_pct"] for x in recs])), 3)
    c_w23 = round(float(np.mean([x["wave23_cov_pct"] for x in recs])), 3)
    cal_macro = {
        "coverage_pct": c_all,
        "wave1_cov_pct": round(float(np.mean([x["wave1_cov_pct"] for x in recs])), 3),
        "wave23_cov_pct": c_w23,
        "mean_rate_mbps": round(float(np.mean([x["mean_rate_mbps"] for x in recs])), 3),
        "travel_dist_m": round(float(np.mean([x["travel_dist_m"] for x in recs])), 1),
        "wave23_dist_m": round(float(np.mean([x["wave23_dist_m"] for x in recs])), 1),
        "ws23_spearman": round(float(np.mean([x["ws23_spearman"] for x in recs])), 4),
        "ws23_best_true_cov_pct": round(float(np.mean([x["ws23_best_true_cov_pct"] for x in recs])), 2),
        "gcr_all_vs_b2": calc_gcr(c_all, b2_all, or_all),
        "gcr_all_vs_b3": calc_gcr(c_all, b3_all, or_all),
        "gcr_w23_vs_b2": calc_gcr(c_w23, b2_w23, or_w23),
        "gcr_w23_vs_b3": calc_gcr(c_w23, b3_w23, or_w23),
    }

    e002_all["E002_B_multiwave_360s"]["macro_avg"]["Proposed_Persist_Calibrated"] = cal_macro
    e002_all["E002_B_persist_fix_per_perm"] = recs
    (E002_DIR / "E002_all_results.json").write_text(json.dumps(e002_all, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== E002-B 校准修复完成（耗时 {time.perf_counter()-t0:.1f}s）===")
    for name in ["B3_Reactive_Reset", "M_SpatialOnly", "M_VoxelSpatial_Reset", "Proposed_VoxelSpatial_Persist", "Proposed_Persist_Calibrated", "Oracle_MultiWave"]:
        m = e002_all["E002_B_multiwave_360s"]["macro_avg"][name]
        print(
            f"{name:<30} | All={m['coverage_pct']:6.2f}% | W23={m['wave23_cov_pct']:6.2f}% | "
            f"Rate={m['mean_rate_mbps']:5.3f} | W23Dist={m['wave23_dist_m']:6.1f}m | "
            f"0ShotRho={str(m.get('ws23_spearman') or '-'):>6} | 0ShotBest={str(m.get('ws23_best_true_cov_pct') or '-'):>5} | "
            f"GCR_W23/B3={str(m.get('gcr_w23_vs_b3') or '-'):>6}"
        )


if __name__ == "__main__":
    main()
