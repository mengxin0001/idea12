"""最后一段服务设定覆盖预算，选择方便未知热点转场的波末机位。"""
import numpy as np

from 目标覆盖 import TargetPlanner


class TerminalPlanner:
    """按两秒动作遍历当前波最后若干拍的可达终点。"""

    def __init__(self, view, graph, coarse_mid):
        """波末几何代价只依赖合法飞行图。"""
        self.target = TargetPlanner(view, graph, coarse_mid)
        self.active = view.planning_mask
        d = graph["dist_s"]
        self.readiness = np.zeros(len(d))
        connected = np.flatnonzero(self.active)
        legal_distance = d[np.ix_(connected, connected)]
        assert np.all(np.isfinite(legal_distance))
        self.readiness[connected] = -legal_distance.mean(axis=1)

    def announced_readiness(self):
        """已提前公告当前视图用户坐标时，以粗图计算换波后10秒服务。"""
        site, edge = self.target.forecast(self.target.gain0, np.zeros_like(self.target.gain0), "threshold")
        edge = np.tile(edge, 2)
        value = np.zeros(len(site))
        for _ in range(5):
            current = site + value
            np.maximum.at(current, self.target.src, edge + value[self.target.dst])
            value = current
        return value

    def actions(self, start, steps, gain, std, measured_coverage=None):
        """取给定出发点和剩余拍数下，每个终点的最佳预测覆盖与对应首跳。"""
        site, edge = self.target.forecast(gain, std, "threshold")
        if measured_coverage is not None:
            site[start] = measured_coverage
        u, v = self.target.src, self.target.dst
        edge = np.tile(edge - .004, 2)
        g = len(site)
        coverage = np.full(g, -np.inf)
        coverage[start] = 0.
        first = np.full(g, g, dtype=int)
        first[start] = start
        for k in range(steps):
            best = coverage + site
            hop = first.copy()
            score = coverage[u] + edge
            np.maximum.at(best, v, score)
            improved = best > coverage + site
            hop[improved] = g
            tied = (score == best[v]) & np.isfinite(score)
            candidate = v[tied] if k == 0 else first[u[tied]]
            np.minimum.at(hop, v[tied], candidate)
            coverage, first = best, hop
        return coverage, first

    def select(self, node, steps, gain, std, future, loss, measured):
        """先保留当前预测覆盖接近最优的终点，再按下一波准备度选址。"""
        values, first = self.actions(node, steps, gain, std, measured)
        peak = values.max()
        eligible = self.active & (values >= peak - loss * steps - 1e-10)
        # 准备度相同优先保留更多当前服务，完全同分才使用固定节点索引。
        choices = np.flatnonzero(eligible)
        goal = int(choices[np.lexsort((-values[choices], -future[choices]))[0]])
        return int(first[goal]), goal, float((peak - values[goal]) / steps)


def prefix_choice(view, graph, coarse_mid, node, remaining, gain, std, measured, normal_action):
    """在前缀内比较赴站行为，只在预测的短窗改善超过一个用户时干预。"""
    horizon = min(remaining, 10) // 2
    if horizon <= 0:
        return normal_action
    planner = TerminalPlanner(view, graph, coarse_mid)
    site, edges = planner.target.forecast(gain, std, "threshold")
    if measured is not None:
        site[node] = measured
    edge = np.tile(edges, 2)
    source, target = planner.target.src, planner.target.dst
    value = np.zeros(len(site))
    for _ in range(horizon - 1):
        nxt = site + value
        np.maximum.at(nxt, source, edge + value[target])
        value = nxt
    chosen = source == node
    actions = np.r_[node, target[chosen]]
    scores = np.r_[site[node] + value[node], edge[chosen] + value[target[chosen]]]
    original = scores[actions == normal_action][0]
    frontier = scores.argmax()
    if scores[frontier] > original + horizon / 15:
        return int(actions[frontier])
    return normal_action
