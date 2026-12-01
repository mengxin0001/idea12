"""用统一重算的端点和所有飞行边中点重跑E004三维协议。"""
import argparse
import gzip
import itertools
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import 公平闭环 as e4
from e003_env_and_oracles import AerialBSEnvironment
from 核对与汇总 import records


class OriginalLaunch(AerialBSEnvironment):
    """对固定高度策略复用原E004起点，便于与重算前对照。"""

    def coarse_optimal_node(self):
        """始终返回同布局原粗图起点，电磁输入使用新资产。"""
        return self.launch


def build(original, name, idx, physical, midpoint_ids, fixed=False):
    """逐行验证节点、用户和边中点坐标后，用同一预算构造精粗环境。"""
    raw = {}
    for kind in ("coarse", "fine"):
        path = physical / f"四高度增强信道_{kind}_{idx}.npz"
        with np.load(path) as data:
            assert np.array_equal(data["users"], original.gt_xyz)
            assert int(data["samples"]) == 1048576 and int(data["capacity"]) == 4194304
            assert int(data["batch"]) == 128
            raw[kind] = {k:data[k] for k in ("xyz","gain_db","los","no_path")}
    assert np.array_equal(raw["coarse"]["xyz"], raw["fine"]["xyz"])
    positions = raw["fine"]["xyz"]
    n = len(positions)-2382
    assert n == 1063 and np.array_equal(positions[:original.G], original.abs_grid_xyz)
    assert np.allclose(positions[n+midpoint_ids], original.abs_grid_xyz[original.flyable_edges].mean(axis=1))
    coarse, fine = raw["coarse"], raw["fine"]
    a = OriginalLaunch if fixed else AerialBSEnvironment
    env = a(layout_id=name, abs_grid_xyz=original.abs_grid_xyz, gt_xyz=original.gt_xyz,
            coarse_gain_db=coarse["gain_db"][:, :original.G], fine_gain_db=fine["gain_db"][:, :original.G],
            coarse_los_mask=coarse["los"][:, :original.G], coarse_no_path_mask=coarse["no_path"][:, :original.G],
            fine_no_path_mask=fine["no_path"][:, :original.G], planning_mask=original.planning_mask,
            flyable_edges=original.flyable_edges, coarse_height_map=original.coarse_height_map,
            map_bounds=original.map_bounds, edge_duration_s=original.edge_duration_s,
            fine_edge_mid_gain_db=fine["gain_db"][:, n+midpoint_ids],
            coarse_edge_mid_gain_db=coarse["gain_db"][:, n+midpoint_ids], is_3d=not fixed)
    if fixed:
        env.launch = original.coarse_optimal_node()
    return env


def replay_frozen(path, revised):
    """固定旧轨迹只替换物理结算，检验旧三维账本对传播数据的敏感性。"""
    runs = {}
    for item in records(path):
        if item["policy"] not in ("mixed_persist", "mixed_reset", "persist3"):
            continue
        label = item["order"][item["w"]]
        env = revised[f"seed_{label}_3d"]
        u, v = item["src"], item["dst"]
        if u == v:
            _, cov, rate = env.settle_stay(u, item["dt"])
        else:
            _, cov, rate, duration, _, tag = env.settle_move(u, v)
            assert item["dt"] == duration and tag == "native_midpoint_rt"
        k = (item["order"],item["replica"],item["policy"])
        total = runs.setdefault(k, np.zeros(5))
        total += item["dt"] * np.array([1., item["cov"], cov,item["rate"],rate])
    return [dict(order=k[0], replica=k[1], policy=k[2], old_cov=v[1]/v[0], new_cov=v[2]/v[0],
                 old_rate=v[3]/v[0], new_rate=v[4]/v[0]) for k,v in runs.items()]


def main():
    """输出旧机动轨迹的物理复算和新物理下的同起点公平闭环。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--physical", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    e4.init_envs(args.assets)
    for idx in range(3):
        flat_name = f"seed_{idx}"
        space_name = f"seed_{idx}_3d"
        old45, old3 = e4.FLAT[flat_name], e4.SPACE[space_name]
        assert np.array_equal(old45.flyable_edges, old3.flyable_edges[:len(old45.flyable_edges)])
        e4.FLAT[flat_name] = build(old45, flat_name, idx, args.physical, np.arange(len(old45.flyable_edges)), fixed=True)
        e4.SPACE[space_name] = build(old3, space_name, idx, args.physical, np.arange(len(old3.flyable_edges)))
    args.out.mkdir(parents=True, exist_ok=True)
    e4.write_csv(args.out/"固定轨迹物理复算.csv", replay_frozen(args.previous, e4.SPACE))
    policies = ("fixed45", "reset3", "persist3", "mixed_reset", "mixed_persist")
    runs = list(itertools.product(e4.SEQUENCES, range(10, 13), policies, (False,)))
    refs = [e4.oracle(seq, fixed)[0] for seq, fixed in itertools.product(e4.SEQUENCES, (False, True))]
    lookup = {(r["order"],r["policy"]): r["cov"] for r in refs}
    rows = []
    with gzip.open(args.out/"原生三维动作.jsonl.gz","wt", encoding="utf-8") as fa, \
         gzip.open(args.out/"原生三维测量.jsonl.gz","wt", encoding="utf-8") as fr, \
         get_context("fork").Pool(4) as pool:
        for row, steps, reports in pool.imap(e4.episode, runs):
            assert row["approx_seconds"] == 0 and row["cov"] <= lookup[row["order"],"oracle45" if row["policy"]=="fixed45" else "oracle3"]+1e-12
            rows.append(row)
            for f, data in ((fa, steps),(fr, reports)):
                for item in data:
                    f.write(json.dumps(item,separators=(",",":"))+"\n")
    e4.write_csv(args.out/"原生三维闭环.csv",rows)
    e4.write_csv(args.out/"原生三维全知.csv",refs)
    for method in policies:
        select = [row for row in rows if row["policy"] == method]
        print(method,{k:np.mean([r[k] for r in select]) for k in ("cov","w23","p10","travel")},flush=True)


if __name__ == "__main__":
    main()
