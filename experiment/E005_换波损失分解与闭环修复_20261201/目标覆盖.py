"""将当前地图更新与目标可达覆盖对齐，可单独检验跨用户局部测量支持。"""
import numpy as np
from scipy.special import ndtr

from e003_env_and_oracles import TARGET_RATE_MBPS, user_rates_mbps
from e003_policies_and_runner import REQ_GAIN_5MBPS_DB
from 沿途服务 import risk_utility


class LocalTransfer:
    """按用户与机位的空间邻近程度，重用历史链路级残差。"""

    def __init__(self):
        """保存已送达的正常检测，显式区分历史与当前用户布局。"""
        self.samples = {}

    def ingest(self, reports, public_view):
        """累计同一链路的重复测量，再更新其残差均值，限制重复驻留影响。"""
        for report in reports:
            if report.is_censored:
                continue
            k = (report.wave_id, report.user_id, report.uav_node)
            coarse = max(float(public_view.coarse_gain_db[report.user_id, report.uav_node]), -140.)
            residue = np.clip(report.meas_db - coarse, -45., 45.)
            if k not in self.samples:
                self.samples[k] = (report.user_xyz, report.uav_node, coarse, float(residue), 1)
            else:
                pos, node, base, total, count = self.samples[k]
                self.samples[k] = pos, node, base, total + residue, count + 1

    def anchor(self, field, prediction, wave):
        """链路没有邻近测量支撑时保留粗图权重，抑制远区迁移对目的地排序的扰动。"""
        view = field.view
        coarse = np.maximum(view.coarse_gain_db, -140.)
        effective = np.zeros_like(coarse)
        if self.samples:
            pos, nodes, _, _, _ = map(np.asarray, zip(*self.samples.values()))
            user_diff = view.gt_xyz[:, None] - pos[None, :]
            node_diff = view.abs_grid_xyz[:, None] - view.abs_grid_xyz[nodes][None, :]
            u = np.exp(-np.sum(user_diff ** 2, axis=-1) / (2 * 35. ** 2))
            n = np.exp(-np.sum(node_diff ** 2, axis=-1) / (2 * 45. ** 2))
            ages = np.array([0.9 ** (wave - k[0]) for k in self.samples])
            effective = (u * ages) @ n.T
        strength = 0.25 + 0.75 * effective / (2. + effective)
        strength[(field.det_count > 0) | (field.cen_count > 0)] = 1.
        return coarse + strength * (prediction - coarse)

    def predict(self, field, prediction, wave):
        """融合双端邻近残差，保留当前波直接检测与删失锚点。"""
        if not self.samples:
            return prediction
        view = field.view
        keys = list(self.samples)
        pos, nodes, bases, values, counts = map(np.asarray, zip(*self.samples.values()))
        user_diff = view.gt_xyz[:, None] - pos[None, :]
        node_diff = view.abs_grid_xyz[:, None] - view.abs_grid_xyz[nodes][None, :]
        user_weight = np.exp(-np.sum(user_diff ** 2, axis=-1) / (2 * 35. ** 2))
        node_weight = np.exp(-np.sum(node_diff ** 2, axis=-1) / (2 * 45. ** 2))
        age_weight = np.array([0.9 ** (wave - k[0]) for k in keys])
        base = np.maximum(view.coarse_gain_db, -140.)
        coarse_weight = np.exp(-0.5 * ((base[:, :, None] - bases[None, None, :]) / 12.) ** 2)
        weight = coarse_weight * user_weight[:, None, :] * node_weight[None, :, :] * age_weight
        effective = weight.sum(axis=-1)
        adjustment = np.einsum("mgs,s->mg", weight, values / counts) / np.maximum(effective, 1e-12)
        strength = 0.65 * effective / (2.0 + effective)
        anchored = (field.det_count > 0) | (field.cen_count > 0)
        strength[anchored] = 0.
        return (1. - strength) * prediction + strength * np.clip(base + adjustment, -140., -20.)


class TargetPlanner:
    """枚举合法两秒步长下的全部赴站悬停目标，并保留首个动作。"""

    def __init__(self, view, graph, coarse_mid):
        """建立45米飞行图的有向边和与资产顺序对齐的粗中点数组。"""
        self.gain0 = view.coarse_gain_db
        self.distance = graph["dist_s"] / 2
        self.mask = view.planning_mask
        edges = np.asarray(view.flyable_edges)
        valid = np.all(self.mask[edges], axis=1)
        assert np.all(view.edge_duration_s[valid] == 2)
        self.a, self.b = edges[valid].T
        self.src = np.r_[self.a, self.b]
        self.dst = np.r_[self.b, self.a]
        self.mid = coarse_mid[:, valid]
        self.nearby = (self.distance <= 2) & self.mask[None, :]

    def forecast(self, gain, std, mode):
        """将链路预测转为节点和原生粗中点的服务分数。"""
        def threshold(gain_db):
            """用固定4分贝尺度平滑5兆比特门限，避免方差大时平白加分。"""
            return ndtr((gain_db - REQ_GAIN_5MBPS_DB) / 4.0).mean(axis=0)

        supported = (self.gain0[:, self.a] > -179) & (self.gain0[:, self.b] > -179) & (self.mid > -179)
        residual = gain - self.gain0
        mid = self.mid + np.where(supported, np.clip((residual[:, self.a] + residual[:, self.b]) / 2, -40, 40), 0)
        if mode == "legacy":
            site, _ = risk_utility(gain, std)
            edges, _ = risk_utility(mid, (std[:, self.a] + std[:, self.b]) / 2)
        else:
            site, edges = threshold(gain), threshold(mid)
        return site, edges

    def enumerate(self, node, steps, site, edge):
        """沿所有同长最短路线做分层递推，返回每个目标真实可执行的预测分数。"""
        distance = self.distance[node]
        moving = np.tile(edge - 0.004, 2)
        transit = np.full(len(site), -np.inf)
        first = np.full(len(site), len(site), dtype=int)
        transit[node], first[node] = 0., node
        predecessor_distance, target_distance = distance[self.src], distance[self.dst]
        for level in range(1, min(steps, int(distance[np.isfinite(distance)].max()) + 1)):
            layer = (predecessor_distance == level - 1) & (target_distance == level)
            source, target = self.src[layer], self.dst[layer]
            score = transit[source] + moving[layer]
            np.maximum.at(transit, target, score)
            winner = score == transit[target]
            hop = target if level == 1 else first[source]
            np.minimum.at(first, target[winner], hop[winner])
        remaining = np.where(np.isfinite(transit), steps - distance, 0.)
        return transit, remaining, first

    def select(self, node, since, gain, std, count, measured, lock, mode, region=None):
        """沿用旧版探索、移动代价和迟滞，只切换覆盖计分口径。"""
        site, edge = self.forecast(gain, std, mode)
        steps = (60 - since) // 2
        current = float((user_rates_mbps(gain[:, node]) >= TARGET_RATE_MBPS).mean()) if measured is None else measured
        bonus = (0.14 * np.clip(1.15 - current, .20, 1.10) * max(0., 1. - 1.25 * since / 60)
                 * np.exp(-0.15 * count) * std.mean(axis=0) / 18.)
        transit, remaining, hops = self.enumerate(node, steps, site, edge)
        destination = site + bonus
        destination[lock] += .075
        totals = transit + remaining * destination
        totals[node] = steps * (site[node] + np.clip(.015 + .045 * current, .015, .055))
        if region is not None and np.any(np.isfinite(totals) & region):
            # 仅当热点候选区有能抵达并悬停的机位时，限制本次选址范围。
            totals = np.where(region, totals, -np.inf)
        target = int(totals.argmax())
        return int(hops[target]), target, totals

    def branch(self, node, since, gain, std, count, measured, lock):
        """对比更新图及粗图的赴站分数，优先进入两份地图均有替代机位的初始方向。"""
        _, _, updated = self.select(node, since, gain, std, count, measured, lock, "legacy")
        _, _, coarse = self.select(node, since, self.gain0, std, count, measured, lock, "legacy")
        finite = np.isfinite(updated) & np.isfinite(coarse)
        steps = (60 - since) // 2
        score = np.where(finite, (0.65 * updated + 0.35 * coarse) / steps, -np.inf)
        order = np.argsort(-score, kind="stable")
        shortlisted = order[np.isfinite(score[order])][:10]
        site, edge = self.forecast(gain, std, "legacy")
        _, _, hops = self.enumerate(node, steps, site, edge)
        # 目标附近具备多个次优候选时，允许一次测量后短距离改选。
        fallback = self.nearby[np.ix_(shortlisted, shortlisted)]
        local_peak = np.where(fallback, score[shortlisted][None, :], -np.inf)
        second = np.sort(local_peak, axis=1)[:, -2] if len(shortlisted) > 1 else score[shortlisted]
        second = np.where(np.isfinite(second), second, score[shortlisted] - .08)
        value = 0.7 * score[shortlisted] + 0.3 * second
        value[shortlisted == node] = score[node]
        target = int(shortlisted[int(value.argmax())])
        return int(hops[target]), target
