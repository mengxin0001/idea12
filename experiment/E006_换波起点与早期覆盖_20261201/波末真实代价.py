"""用冻结精图量化第2波末段可实现的服务与第3波前缀潜力。"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from 公平闭环 import write_csv
from e003_env_and_oracles import load_e003_45m_envs
from 等反馈复验 import assemble_layouts
from 换波损失 import CoverageGraph
from 核对与汇总 import key, records


def forward(graph, node, steps):
    """保留每个终点的最佳真实末段服务，动作与原仿真相同。"""
    value = np.full(graph.env.G, -np.inf)
    value[node] = 0.
    for _ in range(steps):
        following = value + graph.stay
        np.maximum.at(following, graph.target, graph.reward + value[graph.source])
        value = following
    return value


def evaluate(suite, file, graphs):
    """从共同分支位置推演后续配对，实际尾窗服务按已执行轨迹重算。"""
    paired = defaultdict(list)
    for x in records(file):
        if x["policy"] in ("focus", "reserve8", "reserve8_compact") and 102 <= x["t"] < 130:
            paired[key(x)].append(x)
    rows = []
    for (order, seed, method), trace in paired.items():
        if method == "focus":
            continue
        baseline = paired[order, seed, "focus"]
        assert trace[0]["src"] == baseline[0]["src"]
        prev, nxt = graphs[f"seed_{order[1]}"], graphs[f"seed_{order[2]}"]
        source = baseline[0]["src"]
        scores = forward(prev, source, 9)
        upper_now = scores.max()
        ready = nxt.values[5]/75
        both = ready[scores >= upper_now-.08*15*9-1e-10].max()
        actual_now = sum(x["cov"] for x in trace[:9])/9
        base_now = sum(x["cov"] for x in baseline[:9])/9
        assert actual_now <= upper_now/135 + 1e-12
        current_end = trace[8]["dst"]
        rows.append(dict(suite=suite, order=order, replica=seed, method=method, source_102=source,
                         end_policy=current_end, end_focus=baseline[8]["dst"], actual_tail=actual_now,
                         focus_tail=base_now, true_tail_upper=upper_now/135,
                         policy_early_upper=ready[current_end], focus_early_upper=ready[baseline[8]["dst"]],
                         oracle_tail8_early_upper=both))
    return rows


def main():
    """逐工况保存真实尾窗代价与当前波允许损失时的离线参考。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    envs = load_e003_45m_envs(str(args.assets))
    new, _ = assemble_layouts(envs)
    envs.update(new)
    graphs = {name: CoverageGraph(env) for name, env in envs.items()}
    results = []
    for path in sorted(args.out.glob("*/动作逐拍.jsonl.gz")):
        results.extend(evaluate(path.parent.name,path,graphs))
    write_csv(args.out/"波末真实代价与上限.csv",results)


if __name__ == "__main__":
    main()
