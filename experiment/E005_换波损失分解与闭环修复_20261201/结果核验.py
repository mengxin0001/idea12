"""独立复核冻结物理资产上的每个动作、每份报告和配对首波。"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from e003_env_and_oracles import load_e003_45m_envs
from 核对与汇总 import key, read_rows, records
from 等反馈复验 import assemble_layouts


def rates(gain):
    """按 15 用户等分带宽和总功率，直接从原始增益计算用户速率。"""
    noise = -174.0 + 10 * np.log10(20e6) + 7
    return (20 / 15) * np.log2(1 + 10 ** (np.clip(23 + gain.astype(float) - noise, -120, 120) / 10))


def check(folder, envs):
    """逐拍校验时钟、节点连续和精细服务结算，逐批校验测量值及送达。"""
    actions, feedback = defaultdict(list), defaultdict(list)
    for row in records(folder / "动作逐拍.jsonl.gz"):
        actions[key(row)].append(row)
    for row in records(folder / "测量逐批.jsonl.gz"):
        feedback[key(row)].append(row)
    ledger = read_rows(folder / "闭环逐次账本.csv")
    assert len(ledger) == len(actions) == len(feedback)
    first = {}
    config = folder / "工况参数.json"
    settings = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else dict(reports_per_batch=15, drop_prob=0.)
    limit, drop = settings["reports_per_batch"], settings["drop_prob"]
    for row in ledger:
        order, replica, policy = run = key(row)
        trace, batches = actions[run], feedback[run]
        assert len(trace) == 90 and len(batches) == 30
        w0 = [(r["src"], r["dst"], r["goal"], r["cov"]) for r in trace[:30]]
        assert first.setdefault((order, replica), w0) == w0
        assert trace[0]["src"] == envs[f"seed_{order[0]}"].coarse_optimal_node()
        previous = trace[0]["src"]
        coverage = distance = rate = 0.
        arrivals = {}
        for step, rec in enumerate(trace):
            tick = 2 * step
            env = envs[f"seed_{order[tick // 60]}"]
            assert rec["t"] == tick and rec["src"] == previous and rec["w"] == tick // 60 and rec["dt"] == 2
            assert rec["due"] == arrivals.pop(tick, 0)
            source, target = rec["src"], rec["dst"]
            gain = env._fine_gain_db[:, source]
            if target != source:
                idx = env.graph["edge_lookup"][source, target]
                gain = env._fine_edge_mid_gain_db[:, idx]
            vec = rates(gain)
            observed = float((vec >= 5).mean())
            length = np.linalg.norm(env.abs_grid_xyz[source] - env.abs_grid_xyz[target])
            assert abs(observed - rec["cov"]) < 1e-12
            assert abs(vec.mean() - rec["rate"]) < 1e-10 and abs(length - rec["m"]) < 1e-12
            coverage += observed
            rate += vec.mean()
            distance += length
            previous = target
            if tick % 6 == 0:
                batch = batches[tick // 6]
                rng = np.random.default_rng(np.random.SeedSequence([replica, tick]))
                selected = ((tick % 60 // 6) * limit + np.arange(limit)) % 15
                assert batch["node"] == source and batch["t"] == tick and batch["delivery"] == tick + 2
                assert batch.get("users", list(range(15))) == selected.tolist()
                delivered, censored, dropped = 0, [], []
                for user, reported in zip(selected, batch["db"]):
                    discarded = drop > 0. and rng.random() < drop
                    raw = env._fine_gain_db[user, source] + rng.normal(0., 2.)
                    if discarded:
                        dropped.append(user)
                        assert reported is None
                    else:
                        delivered += 1
                        clipped = env._fine_no_path_mask[user, source] or raw < -130.
                        if clipped:
                            censored.append(user)
                        assert abs(reported - (-130. if clipped else raw)) < 1e-12
                arrivals[tick + 2] = delivered
                assert dropped == batch.get("dropped", []) and censored == batch["censored"]
        assert abs(coverage / 90 - float(row["cov"])) < 1e-12
        assert abs(distance - float(row["travel"])) < 1e-10 and abs(rate / 90 - float(row["rate"])) < 1e-10
    return dict(runs=len(ledger), actions=len(ledger)*90, reports=len(ledger)*30*limit)


def main():
    """统一复算开发、原热点和重组布局的实验账本。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    envs = load_e003_45m_envs(str(args.assets))
    new, _ = assemble_layouts(envs)
    envs.update(new)
    validations = {f.parent.name: check(f.parent, envs)
                   for f in sorted(args.out.glob("*/闭环逐次账本.csv"))}
    (args.out / "核验回执.json").write_text(json.dumps(validations, ensure_ascii=False, indent=2), encoding="utf-8")
    print(validations)


if __name__ == "__main__":
    main()
