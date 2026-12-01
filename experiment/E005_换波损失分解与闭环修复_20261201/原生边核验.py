"""比较冻结端点、增强端点和增强边中点，隔离预算误差与边内变化。"""
import argparse
import json
from pathlib import Path
import numpy as np
from 结果核验 import rates
from 公平闭环 import write_csv


def main():
    """按动作使用秒数汇总精图抽样差异，保留逐条边详情。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    folder = args.out / "本机射线追踪"
    with np.load(args.assets / "data/e003/grid_3d.npz") as data:
        rows = []
        for layout in range(3):
            with np.load(folder / f"常用边精图_{layout}.npz") as result:
                ids = result["edge_ids"]
                endpoints = data["flyable_edges_3d"][ids]
                xyz = data["abs_grid_xyz"][endpoints]
                assert np.array_equal(result["users"], data["gt_xyz"][layout])
                assert np.array_equal(result["xyz"][:, [0, -1]], xyz)
                assert len(set(ids)) == 8 and np.all(ids >= 383)
                frozen = (rates(data["fine_gain_db"][layout][:, endpoints]) >= 5).mean(axis=(0, 2))
                fine = (rates(result["gain_db"]) >= 5).mean(axis=0)
                new_ends = (fine[:, 0] + fine[:, 4]) / 2
                native = fine[:, 2]
                # 三个内点做简明求积比较，完整连续轨迹可另外细分。
                inside = fine[:, 1:4].mean(axis=1)
                for edge, weight, old, new, mid, q in zip(ids, result["seconds"], frozen, new_ends, native, inside):
                    rows.append(dict(layout=layout, edge=int(edge), used_s=int(weight), frozen_ends=float(old),
                                     enhanced_ends=float(new), enhanced_mid=float(mid), enhanced_inner=float(q)))
    write_csv(folder / "常用边覆盖误差.csv", rows)
    weight = np.array([r["used_s"] for r in rows])
    summary = {}
    for a, b in (("enhanced_ends", "frozen_ends"), ("enhanced_mid", "enhanced_ends"),
                 ("enhanced_mid", "frozen_ends"), ("enhanced_mid", "enhanced_inner")):
        diff = 100 * np.array([r[a] - r[b] for r in rows])
        summary[f"{a}-{b}"] = dict(weighted_bias=float(np.average(diff, weights=weight)),
                                   weighted_mae=float(np.average(abs(diff), weights=weight)),
                                   max_abs=float(abs(diff).max()))
    proof = dict(edges=len(rows), selected_actions_seconds=int(weight.sum()), summary=summary)
    (folder / "常用边覆盖误差汇总.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(proof)


if __name__ == "__main__":
    main()
