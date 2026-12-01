"""以冻结精粗增益计算地图失配和机位排序差异，仅供离线分析。"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from 公平闭环 import write_csv
from 核验与结果汇总 import rates


def compare(directory, nodes, mask, pattern, city):
    """只统计合法候选机位；逐布局报告真值和粗图误差。"""
    rows = []
    for i in range(3):
        with np.load(directory/pattern.format("coarse",i)) as coarse, np.load(directory/pattern.format("fine",i)) as fine:
            assert np.array_equal(coarse["xyz"],fine["xyz"]) and np.array_equal(coarse["users"],fine["users"])
            assert coarse["gain_db"].shape==fine["gain_db"].shape and np.isfinite(fine["gain_db"]).all()
            c,f = coarse["gain_db"][:,:nodes][:,mask], fine["gain_db"][:,:nodes][:,mask]
            early,truth = rates(c),rates(f)
            coarse_cov,truth_cov = (early>=5.).mean(axis=0),(truth>=5.).mean(axis=0)
            best_coarse = int(np.argmax(coarse_cov+1e-4*early.mean(axis=0)))
            rows.append(dict(scene=city,layout=i,valid=int(mask.sum()),
                             mae_db=float(np.abs(np.maximum(c,-140.)-np.maximum(f,-140.)).mean()),
                             rate_rank=float(spearmanr(early.mean(axis=0),truth.mean(axis=0)).statistic),
                             coverage_rank=float(spearmanr(coarse_cov,truth_cov).statistic),
                             coarse_best_true=float(truth_cov[best_coarse]),truth_best=float(truth_cov.max())))
    return rows


def main():
    """合并两城区的失配统计和三维合法机位数。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--boston",type=Path,required=True)
    p.add_argument("--cambridge",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    with np.load(args.assets/"data/e003/grid_3d.npz") as grid, np.load(args.cambridge/"剑桥几何与用户.npz") as cam:
        rows=compare(args.boston,len(grid["abs_grid_xyz"]),grid["planning_mask_3d"],"四高度增强信道_{}_{}.npz","Boston")
        rows+=compare(args.cambridge,len(cam["nodes"]),cam["space"],"剑桥信道_{}_{}.npz","Cambridge")
    write_csv(args.out/"物理失配.csv",rows)
    for r in rows: print(r)


if __name__=="__main__":main()
