"""同波全知前缀分解，区分上波落点造成的可达差距与当前波决策损失。"""
import argparse
from collections import defaultdict
from pathlib import Path

from e003_env_and_oracles import load_e003_45m_envs
from 等反馈复验 import assemble_layouts
from 公平闭环 import write_csv
from 核对与汇总 import records
from 换波损失 import CoverageGraph


def compare_prefix(path, graphs, label):
    """逐组按原布局顺序与噪声配对，使用同一精图评估两条实际换波机位。"""
    action = defaultdict(list)
    for row in records(path):
        if row["policy"] in ("e004", "focus") and row["w"] > 0 and row["t"] % 60 < 10:
            action[row["order"], row["replica"], row["w"], row["policy"]].append(row)
    result = []
    for order, seed, wave, method in action:
        if method != "focus":
            continue
        old = action[order, seed, wave, "e004"]
        new = action[order, seed, wave, "focus"]
        assert len(old) == len(new) == 5
        graph = graphs[f"seed_{order[wave]}"]
        old_limit = graph.values[5, old[0]["src"]] / 75
        new_limit = graph.values[5, new[0]["src"]] / 75
        old_actual = sum(a["cov"] for a in old) / 5
        new_actual = sum(a["cov"] for a in new) / 5
        assert old_actual <= old_limit + 1e-12 and new_actual <= new_limit + 1e-12
        result.append(dict(suite=label, order=order, seed=seed, wave=wave + 1,
                           old_start=old[0]["src"], new_start=new[0]["src"],
                           old_actual=old_actual, new_actual=new_actual,
                           old_limit=old_limit, new_limit=new_limit,
                           start_effect=new_limit - old_limit,
                           action_effect=(old_limit - old_actual) - (new_limit - new_actual)))
        assert abs(result[-1]["start_effect"] + result[-1]["action_effect"] - (new_actual - old_actual)) < 1e-12
    return result


def main():
    """输出密集和稀疏下每波的起点归因及配对证据。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    envs = load_e003_45m_envs(str(args.assets))
    new, _ = assemble_layouts(envs)
    envs.update(new)
    graphs = {name: CoverageGraph(env) for name, env in envs.items()}
    names = ("热点修复复验", "稀疏热点", "新合成一", "新合成二", "稀疏重组热点", "稀疏重组混合")
    rows = []
    for suite in names:
        rows.extend(compare_prefix(args.previous / suite / "动作逐拍.jsonl.gz", graphs, suite))
    write_csv(args.out / "起点与动作归因.csv", rows)


if __name__ == "__main__":
    main()
