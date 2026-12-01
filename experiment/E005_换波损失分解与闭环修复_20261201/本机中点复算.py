"""使用现有场景重新计算三维飞行边的原生中点，支持小批量收敛抽查。"""
import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

CAP = 4194304
PILOT_SAMPLES = (65536, 262144, 1048576)
BATCH = 16


def solve_batches(module, scene, users, points, samples, batch):
    """控制接收器批量，并按源用户原顺序拼接增益、直视和无路径掩码。"""
    chunks = []
    for i in range(0, len(points), batch):
        chunks.append(module.solve(scene, users, points[i:i + batch],
                                   samples=samples, chunk=5, cap=CAP))
    return tuple(np.concatenate([result[k] for result in chunks], axis=1) for k in range(3))


def pilot_edges(grid, edges):
    """按端点高度和是否垂直分组，各从整个索引范围抽取四个固定样本。"""
    height = grid[edges, 2]
    classes = np.unique(np.sort(height, axis=1), axis=0)
    ids = []
    for pair in classes:
        members = np.flatnonzero(np.all(np.sort(height, axis=1) == pair, axis=1))
        ids.extend(members[np.linspace(0, len(members) - 1, min(4, len(members)), dtype=int)])
    return np.sort(ids)


def run_pilot(module, data, output):
    """同一组边用三个发射射线预算复算，另查小接收批量敏感性。"""
    grid, edges = data["abs_grid_xyz"], data["flyable_edges_3d"]
    ids = pilot_edges(grid, edges)
    points = grid[edges[ids]].mean(axis=1)
    users = data["gt_xyz"][0]
    results = []
    for label in ("coarse", "fine"):
        scene = module.scene_of(label)
        configs = [(n, BATCH) for n in PILOT_SAMPLES] + [(262144, 8)]
        results.append([solve_batches(module, scene, users, points, n, batch) for n, batch in configs])
    gain, los, missing = (np.array([[x[k] for x in row] for row in results]) for k in range(3))
    np.savez_compressed(output / "三维中点收敛试验.npz", edge_ids=ids, xyz=points, users=users,
                        gain_db=gain, los=los, no_path=missing, configs=configs)
    threshold = 10 * np.log10(2 ** (5 / (20 / 15)) - 1) - 174 + 10 * np.log10(20e6) + 7 - 23
    results = []
    for i, label in enumerate(("coarse", "fine")):
        for a, b in ((0, 1), (1, 2), (1, 3)):
            common = ~(missing[i, a] | missing[i, b])
            err = np.abs(gain[i, a] - gain[i, b])
            results.append(dict(scene=label, a=configs[a], b=configs[b],
                                path_flip=int(np.count_nonzero(missing[i, a] != missing[i, b])),
                                threshold_flip=int(np.count_nonzero((gain[i, a] >= threshold) != (gain[i, b] >= threshold))),
                                common_mae=float(np.mean(err[common])),
                                common_p95=float(np.percentile(err[common], 95))))
    (output / "三维中点收敛汇总.json").write_text(
        json.dumps(dict(edges=len(ids), links_per_config=len(ids) * len(users), results=results), indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results))


def run_full(module, data, output, samples):
    """依次生成两场景三布局的全节点和全边中点信道，每完成一套即落盘。"""
    grid, edges = data["abs_grid_xyz"], data["flyable_edges_3d"]
    points = np.vstack((grid, grid[edges].mean(axis=1)))
    for label in ("coarse", "fine"):
        scene = module.scene_of(label)
        for index, users in enumerate(data["gt_xyz"]):
            path = output / f"四高度增强信道_{label}_{index}.npz"
            if path.exists():
                with np.load(path) as saved:
                    assert int(saved["samples"]) == samples and np.array_equal(saved["xyz"], points)
                    assert np.array_equal(saved["users"], users)
                continue
            gain, los, missing = solve_batches(module, scene, users, points, samples, BATCH)
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(f, xyz=points, users=users, gain_db=gain, los=los,
                                    no_path=missing, samples=samples, cap=CAP, batch=BATCH)
            temp.replace(path)
            print("已生成", path, flush=True)


def run_frequently_used(module, data, spec, output, samples):
    """按已冻结动作的使用时间，重算各布局八条常用边的端点和三个内点。"""
    selected = json.loads(spec.read_text(encoding="utf-8"))
    scene = module.scene_of("fine")
    grid, edges = data["abs_grid_xyz"], data["flyable_edges_3d"]
    fractions = np.linspace(0., 1., 5)
    for name, items in selected.items():
        layout = int(name)
        ids = np.array([item["edge"] for item in items])
        a, b = grid[edges[ids, 0]], grid[edges[ids, 1]]
        points = a[:, None, :] + (b - a)[:, None, :] * fractions[None, :, None]
        users = data["gt_xyz"][layout]
        unique, reverse = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
        gain, los, missing = solve_batches(module, scene, users, unique, samples, BATCH)
        np.savez_compressed(output / f"常用边精图_{layout}.npz", edge_ids=ids, users=users,
                            fractions=fractions, xyz=points, samples=samples, capacity=CAP,
                            seconds=np.array([item["seconds"] for item in items]),
                            gain_db=gain[:, reverse].reshape(len(users), len(ids), len(fractions)),
                            los=los[:, reverse].reshape(len(users), len(ids), len(fractions)),
                            no_path=missing[:, reverse].reshape(len(users), len(ids), len(fractions)))


def main():
    """调用项目已有传播配置，输出到 E005 指定目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--samples", type=int, default=262144)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--frequent-spec", type=Path)
    args = parser.parse_args()
    os.environ["E003_GPU"] = "1" if args.gpu else "0"
    sys.path.insert(0, str(args.project.resolve() / "scripts/e003"))
    import generate_assets as module
    import drjit as dr
    dr.set_thread_count(8)

    args.out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with np.load(args.project / "data/e003/grid_3d.npz") as data:
        if args.frequent_spec:
            run_frequently_used(module, data, args.frequent_spec, args.out, args.samples)
        elif args.full:
            run_full(module, data, args.out, args.samples)
        else:
            run_pilot(module, data, args.out)
    print(f"耗时 {perf_counter() - start:.1f} 秒", flush=True)


if __name__ == "__main__":
    main()
