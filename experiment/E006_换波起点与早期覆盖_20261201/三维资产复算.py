"""校核分批可比性并逐块重算 Sionna RT 的四高度节点、全部原生边中点。"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

CAP = 4194304


def evaluate(solver, scene, users, points, samples, batch):
    """固定发射端分组和射线设置，只改变接收端分批以核对数值稳定性。"""
    blocks = [
        solver.solve(scene, users, points[start:start + batch], samples=samples, chunk=5, cap=CAP)
        for start in range(0, len(points), batch)
    ]
    return [np.concatenate([block[k] for block in blocks], axis=1) for k in range(3)]


def check_batches(solver, xyz, users, out):
    """用同一批 128 个四高度采样点测试大批量接收网格对结果的影响。"""
    rng = np.random.default_rng(12061)
    indices = np.sort(rng.choice(len(xyz), 128, replace=False))
    points = xyz[indices]
    settings = [(262144, 16), (262144, 128), (1048576, 128)]
    gain_threshold = 10 * np.log10(2 ** (5. / (20. / 15)) - 1) - 174 + 10 * np.log10(20e6) + 7 - 23
    summary = []
    for label in ("coarse", "fine"):
        scene = solver.scene_of(label)
        data = []
        elapsed = []
        for samples, batch in settings:
            start = time.perf_counter()
            data.append(evaluate(solver, scene, users, points, samples, batch))
            elapsed.append(time.perf_counter() - start)
            print(label, samples, batch, round(elapsed[-1], 1), flush=True)
        gain, los, missing = [np.array([result[k] for result in data]) for k in range(3)]
        np.savez_compressed(out / f"收敛抽查_{label}.npz", gain_db=gain, los=los, no_path=missing, xyz=points,
                            ids=indices, users=users, settings=settings)
        for a, b in ((0, 1), (1, 2)):
            error = np.abs(gain[a] - gain[b])
            joint = ~(missing[a] | missing[b])
            summary.append(dict(scene=label, first=settings[a], second=settings[b],
                                timings=[elapsed[a], elapsed[b]],
                                path_flip=int(np.sum(missing[a] != missing[b])),
                                coverage_flip=int(np.sum((gain[a] >= gain_threshold) != (gain[b] >= gain_threshold))),
                                gain_mae=float(error[joint].mean()), gain_p95=float(np.percentile(error[joint], 95))))
    (out / "批量与预算抽查.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


def atomic_save(path, **arrays):
    """让每个完成块和拼接文件可独立校验，进程中断时避免误读半份数组。"""
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temporary.replace(path)


def complete_map(solver, xyz, users, out, label, layout, samples, batch):
    """逐块保存一个场景和布局的全部原生增益，重启时核验已有块。"""
    case = out / f"{label}_{layout}"
    case.mkdir(exist_ok=True)
    scene = solver.scene_of(label)
    blocks = []
    for start in range(0, len(xyz), batch):
        block = case / f"{start:04d}.npz"
        points = xyz[start:start + batch]
        if not block.exists():
            gain, los, missing = evaluate(solver, scene, users, points, samples, batch)
            atomic_save(block, xyz=points, users=users, gain_db=gain, los=los, no_path=missing,
                        samples=samples, capacity=CAP, batch=batch)
        with np.load(block) as d:
            assert int(d["samples"]) == samples and int(d["capacity"]) == CAP and int(d["batch"]) == batch
            assert np.array_equal(d["xyz"], points) and np.array_equal(d["users"], users)
            blocks.append([d[k] for k in ("gain_db", "los", "no_path")])
    whole = [np.concatenate([block[k] for block in blocks], axis=1) for k in range(3)]
    atomic_save(out / f"四高度增强信道_{label}_{layout}.npz", xyz=xyz, users=users,
                gain_db=whole[0], los=whole[1], no_path=whole[2], samples=samples, capacity=CAP, batch=batch)
    print("完成", label, layout, len(xyz), "点", flush=True)


def main():
    """从项目原场景取坐标，执行稳定性抽查或单资产重算。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scene", choices=("coarse", "fine"))
    p.add_argument("--layout", type=int, choices=range(3), default=0)
    p.add_argument("--samples", type=int, default=262144)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    os.environ["E003_GPU"] = "1" if args.gpu else "0"
    sys.path.insert(0, str(args.project.resolve() / "scripts" / "e003"))
    import generate_assets as solver
    import drjit
    drjit.set_thread_count(args.threads)
    import mitsuba
    variant = mitsuba.variant()
    if args.gpu:
        assert variant.startswith("cuda_"), variant
    print("backend", sys.platform, variant, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.project / "data/e003/grid_3d.npz") as data:
        nodes = data["abs_grid_xyz"]
        xyz = np.vstack((nodes, nodes[data["flyable_edges_3d"]].mean(axis=1)))
        users = data["gt_xyz"][args.layout]
    if args.smoke:
        scene = solver.scene_of("fine")
        start = time.perf_counter()
        gain, los, missing = evaluate(solver, scene, users, xyz[::27][:128], args.samples, 128)
        print(dict(shape=gain.shape, gain_range=[float(gain.min()), float(gain.max())],
                   established=int((~missing).sum()), seconds=time.perf_counter()-start), flush=True)
    elif args.scene is None:
        check_batches(solver, xyz, users, args.out)
    else:
        complete_map(solver, xyz, users, args.out, args.scene, args.layout, args.samples, args.batch)


if __name__ == "__main__":
    main()
