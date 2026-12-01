"""在冻结轨迹的同一机位，用完整当前波信道拆解运动、方向和路径损失。"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from 公平闭环 import TARGET_RATE_MBPS, load_e003_45m_envs, write_csv
from 核对与汇总 import records, key

WAVE_SECONDS = 60
STEP_SECONDS = 2


class CoverageGraph:
    """只在离线评估中读取精细信道，构造两秒动作的真实覆盖收益。"""

    def __init__(self, env):
        """同时保留所有合法移动与悬停动作，用整数达标人数保证平局精确。"""
        self.env = env
        source, target, reward = [], [], []
        self.stay = (env._fine_node_rates >= TARGET_RATE_MBPS).sum(axis=0)
        for node in env.graph["valid_nodes"]:
            for nxt, _, duration in env.graph["adj"][node]:
                _, coverage, _, _, _, tag = env.settle_move(node, nxt)
                assert duration == STEP_SECONDS and tag == "native_midpoint_rt"
                source.append(node)
                target.append(nxt)
                reward.append(round(env.M * coverage))
        self.source = np.array(source)
        self.target = np.array(target)
        self.reward = np.array(reward)
        self.actions = [
            {int(self.target[i]): int(self.reward[i]) for i in np.flatnonzero(self.source == node)}
            for node in range(env.G)
        ]
        self.distance = env.graph["dist_s"] / STEP_SECONDS
        self.values = self.optimal_coverage()

    def optimal_coverage(self, terminal=None):
        """按剩余步数递推全知可达覆盖，无需知道下一波布局。"""
        values = np.zeros((WAVE_SECONDS // STEP_SECONDS + 1, self.env.G), dtype=int)
        if terminal is not None:
            values[0] = terminal
        for remaining, prev in enumerate(values[:-1], start=1):
            values[remaining] = self.stay + prev
            np.maximum.at(values[remaining], self.source, self.reward + prev[self.target])
        return values

    def hop_decomposition(self, remaining, source, action, goal):
        """固定真实起点，把一拍最优后悔拆成移动时机、目标方向和首跳三个非负项。"""
        prev = self.values[remaining - 1]
        stay = self.stay[source] + prev[source]
        if action == source:
            return int(self.values[remaining, source] - stay), 0, 0
        choices = {nxt: gain + prev[nxt] for nxt, gain in self.actions[source].items()}
        best_move = max(choices.values())
        directed = [
            nxt for nxt in choices
            if self.distance[source, goal] == 1 + self.distance[nxt, goal]
            and np.isfinite(self.distance[nxt, goal])
        ]
        assert action in directed
        best_for_goal = max(choices[nxt] for nxt in directed)
        return (int(self.values[remaining, source] - best_move),
                int(best_move - best_for_goal), int(best_for_goal - choices[action]))

    def move_and_stay(self, source, remaining):
        """求每个目标沿最佳同长最短路到达后悬停的真实收益，并保留所有可达候选。"""
        distance = self.distance[source]
        transit = np.full(self.env.G, -np.inf)
        transit[source] = 0
        for steps in range(1, remaining + 1):
            layer = (distance[self.target] == steps) & (distance[self.source] == steps - 1)
            np.maximum.at(transit, self.target[layer], transit[self.source[layer]] + self.reward[layer])
        scores = np.full(self.env.G, -np.inf)
        reachable = (distance <= remaining) & np.isfinite(transit)
        scores[reachable] = transit[reachable] + (remaining - distance[reachable]) * self.stay[reachable]
        return scores


def analyze(path, envs, policies):
    """读取实际动作并重算每波和值，验证后悔逐拍相加等于全波差距。"""
    graphs = {k: CoverageGraph(v) for k, v in envs.items()}
    groups = defaultdict(list)
    for record in records(path):
        if record["policy"] in policies:
            groups[key(record)].append(record)
    summary, decisions = [], []
    for (order, replica, policy), trace in groups.items():
        for wave in (1, 2):
            graph = graphs[f"seed_{order[wave]}"]
            segments = [r for r in trace if r["w"] == wave]
            start = segments[0]["src"]
            totals = np.zeros(3, dtype=int)
            actual = 0
            denominator = graph.env.M * WAVE_SECONDS // STEP_SECONDS
            for rec in segments:
                source, action, goal = rec["src"], rec["dst"], rec["goal"]
                remaining = (WAVE_SECONDS * (wave + 1) - rec["t"]) // STEP_SECONDS
                timing, direction, route = graph.hop_decomposition(remaining, source, action, goal)
                totals += timing, direction, route
                actual += round(rec["cov"] * graph.env.M)
                if remaining in (30, 29, 24, 18):
                    scores = graph.move_and_stay(source, remaining)
                    assert np.isfinite(scores[goal])
                    decisions.append(dict(order=order, replica=replica, wave=wave, policy=policy,
                                          sec=WAVE_SECONDS - STEP_SECONDS * remaining, source=source,
                                          goal=goal, true_best=int(scores.argmax()),
                                          selected_option=float(scores[goal]),
                                          best_option=float(scores.max()),
                                          unrestricted=int(graph.values[remaining, source]),
                                          denom=remaining * graph.env.M))
            upper = int(graph.values[-1, start])
            assert upper - actual == totals.sum(), (order, replica, wave, policy)
            summary.append(dict(order=order, replica=replica, wave=wave, policy=policy, source=start,
                                actual=actual / denominator, upper=upper / denominator,
                                timing=totals[0] / denominator, direction=totals[1] / denominator,
                                route=totals[2] / denominator))
    return summary, decisions


def main():
    """复算固定高度冻结热点后两波，并保留每拍和典型时刻的可核对账本。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    envs = load_e003_45m_envs(str(args.assets))
    groups, decisions = analyze(args.trace, envs, {"mixed_persist", "persist3"})
    assert len(groups) == 72
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "换波逐波损失.csv", groups)
    write_csv(args.out / "换波目标反事实.csv", decisions)
    for policy in ("mixed_persist", "persist3"):
        rows = [r for r in groups if r["policy"] == policy]
        print(policy, {k: round(100 * np.mean([r[k] for r in rows]), 3)
                       for k in ("actual", "upper", "timing", "direction", "route")})


if __name__ == "__main__":
    main()
