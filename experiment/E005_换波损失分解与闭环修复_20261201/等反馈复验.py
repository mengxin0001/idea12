"""固定45米、同一反馈预算，配对复验面向达标覆盖的目标排序和历史局部迁移。"""
import argparse
import gzip
import itertools
import json
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from 公平闭环 import CLOCK, WAVE, USERS, noise_rng, summarize, write_csv
from e003_env_and_oracles import AerialBSEnvironment, TARGET_RATE_MBPS, load_e003_45m_envs, user_rates_mbps
from e003_policies_and_runner import select_next_node_v4_service_value
from e003_world_ckm import WorldFieldCKM
from 沿途服务 import RoutePlanner
from 目标覆盖 import LocalTransfer, TargetPlanner
from 换波损失 import CoverageGraph

METHODS = ("e004", "threshold_reset", "threshold", "local_reset", "local", "e004_original", "anchor", "anchor_reset", "coarse_route", "coarse_static", "branch", "branch_reset", "focus", "focus_reset", "geometry_switch", "e004_reset")


def episode(job):
    """模拟三波，普通策略只可见公开地图与按同一时刻配对的已送达测量。"""
    sequence, seed, method = job
    envs = [ENVS[f"seed_{layout}"] for layout in sequence]
    node = envs[0].coarse_optimal_node()
    persist = not method.endswith("_reset")
    field = WorldFieldCKM(mode="VoxelSpatial_Persist" if persist else "VoxelSpatial_Reset", eta_base=.45)
    transfer = LocalTransfer() if method.startswith(("local", "anchor")) else None
    key = dict(order="".join(map(str, sequence)), replica=seed, policy=method)
    trace, reports, qualification = [], [], []
    for wave, env in enumerate(envs):
        view = env.public_view()
        field.start_wave(wave, view)
        if transfer and not persist:
            transfer = LocalTransfer()
        legacy = RoutePlanner(view, env.graph, env.coarse_edge_mid_gain_db)
        planner = TargetPlanner(view, env.graph, env.coarse_edge_mid_gain_db)
        center = view.gt_xyz[:, :2].mean(axis=0)
        spread = np.sqrt(np.mean(np.sum((view.gt_xyz[:, :2] - center) ** 2, axis=1)))
        compact = spread <= 80.0
        anchor = env.coarse_optimal_node()
        region = (env.graph["dist_s"][anchor] <= 6.) & view.planning_mask
        goal, current_cov, pending = node, None, []
        attempted_users = 0
        for since in range(0, WAVE, 2):
            tick = wave * WAVE + since
            if tick % CLOCK == 0:
                assert not pending
                user_ids = USERS[(attempted_users + np.arange(REPORTS_PER_BATCH)) % len(USERS)]
                attempted_users += REPORTS_PER_BATCH
                attempts = env.sample_causal_reports(tick, wave, node, user_ids, noise_rng(seed, tick),
                                                    drop_prob=DROP_PROBABILITY)
                pending = [r for r in attempts if not r.is_dropped]
                reports.append(dict(**key, t=tick, w=wave, node=node, delivery=tick + 2,
                                    users=user_ids.tolist(), db=[None if r.is_dropped else r.meas_db for r in attempts],
                                    dropped=[r.user_id for r in attempts if r.is_dropped],
                                    censored=[r.user_id for r in pending if r.is_censored]))
            delivered = 0
            if pending and pending[0].deliver_time_s == tick:
                assert all(r.sample_time_s == tick - 2 for r in pending)
                field.ingest_reports(pending)
                if transfer:
                    transfer.ingest(pending, view)
                if pending[0].uav_node == node and len(pending) >= 3:
                    gains = np.array([-140.0 if r.is_censored else r.meas_db for r in pending])
                    current_cov = float((user_rates_mbps(gains) >= TARGET_RATE_MBPS).mean())
                delivered, pending = len(pending), []
            gain, std = field.predict()
            if wave == 0 or method == "e004_original":
                nxt, goal = select_next_node_v4_service_value(
                    node, WAVE - since, since, WAVE, gain, std, env.graph,
                    field.node_report_count, current_cov, goal,
                )
            elif method == "coarse_static" or (method == "geometry_switch" and compact):
                nxt, goal = int(env.graph["next_hop"][node, anchor]), anchor
            elif method.startswith("focus") and compact:
                nxt, goal, _ = planner.select(node, since, gain, std, field.node_report_count,
                                                current_cov, goal, "legacy", region)
            elif method in ("e004", "anchor", "anchor_reset", "coarse_route", "focus", "focus_reset", "geometry_switch", "e004_reset"):
                if method.startswith("anchor"):
                    gain = transfer.anchor(field, gain, wave)
                count = field.node_report_count
                if method == "coarse_route":
                    gain = view.coarse_gain_db
                    std = np.zeros_like(gain)
                    current_cov = None
                    count = np.zeros_like(count)
                nxt, goal = legacy.select(
                    node, tick, wave, gain, std, count, current_cov, goal, CLOCK, WAVE,
                )
            elif method.startswith("branch"):
                nxt, goal = planner.branch(node, since, gain, std, field.node_report_count, current_cov, goal)
            else:
                if transfer:
                    gain = transfer.predict(field, gain, wave)
                nxt, goal, _ = planner.select(
                    node, since, gain, std, field.node_report_count, current_cov, goal, "threshold",
                )
            if nxt == node:
                _, coverage, rate = env.settle_stay(node, 2)
                length, tag = 0., "stay"
            else:
                _, coverage, rate, duration, length, tag = env.settle_move(node, nxt)
                assert duration == 2 and tag == "native_midpoint_rt"
                current_cov = None
            trace.append(dict(**key, w=wave, t=tick, dt=2, src=int(node), dst=int(nxt), goal=int(goal),
                              cov=coverage, rate=rate, m=length, tag=tag, due=delivered))
            node = nxt
        assert not pending
        if wave > 0:
            graph = GRAPHS[env.layout_id]
            segments = trace[-30:]
            start = segments[0]["src"]
            total = np.zeros(3, dtype=int)
            for i, rec in enumerate(segments):
                total += graph.hop_decomposition(30 - i, rec["src"], rec["dst"], rec["goal"])
            upper = graph.values[-1, start]
            true = sum(round(rec["cov"] * env.M) for rec in segments)
            assert upper - true == sum(total)
            qualification.append(dict(**key, wave=wave, start=start, upper=upper / 450, actual=true / 450,
                                      timing=total[0] / 450, direction=total[1] / 450, route=total[2] / 450))
    assert len(reports) == 30
    dropped = sum(len(r["dropped"]) for r in reports)
    assert sum(r["due"] for r in trace) == 30 * REPORTS_PER_BATCH - dropped
    row = summarize(key, trace)
    row.update(attempted=30 * REPORTS_PER_BATCH, dropped=dropped)
    return row, trace, reports, qualification


def aggregate(rows, upper_rows, methods, output):
    """报告各策略指标、同控制器持久化消融、噪声配对以及换波机位的损失。"""
    summary, pairs = [], []
    for method in methods:
        local = [r for r in rows if r["policy"] == method]
        losses = [r for r in upper_rows if r["policy"] == method]
        means = {k: float(np.mean([r[k] for r in local])) for k in ("cov", "w1", "w23", "p10", "rate", "travel")}
        loss_means = {k: float(np.mean([r[k] for r in losses])) for k in ("upper", "timing", "direction", "route")}
        summary.append(dict(policy=method, n=len(local), **means, **loss_means))
    keys = {(r["policy"], r["order"], r["replica"]): r for r in rows}
    comparisons = [(name, "e004") for name in methods if name != "e004"]
    comparisons += [("threshold", "threshold_reset"), ("local", "local_reset"), ("local", "threshold"), ("anchor", "anchor_reset"), ("anchor", "coarse_route"), ("branch", "branch_reset"), ("focus", "focus_reset"), ("focus", "geometry_switch")]
    for name, base in comparisons:
        if name not in methods or base not in methods:
            continue
        groups = defaultdict(list)
        for method, order, seed in keys:
            if method == name:
                delta = keys[name, order, seed]["cov"] - keys[base, order, seed]["cov"]
                groups[order].append(100 * delta)
        values = np.concatenate(list(groups.values()))
        seq_means = np.array([np.mean(v) for _, v in sorted(groups.items())])
        half_width = student_t.ppf(.975, len(seq_means) - 1) * np.std(seq_means, ddof=1) / np.sqrt(len(seq_means))
        pairs.append(dict(policy=name, baseline=base, delta=float(values.mean()), lo=float(values.mean()-half_width),
                          hi=float(values.mean()+half_width), wins=int((values>1e-10).sum()),
                          ties=int((abs(values)<=1e-10).sum()), losses=int((values < -1e-10).sum()),
                          by_sequence=seq_means.tolist()))
    write_csv(output / "结果总表.csv", summary)
    write_csv(output / "配对差.csv", pairs)
    for item in summary:
        print(item, flush=True)


def assemble_layouts(envs):
    """在相同地图上按用户坐标拼接六套新需求布局，保留每条链路原生节点和边信道。"""
    sources = [envs[f"seed_{n}"] for n in range(6)]
    reference = sources[0]
    for other in sources[1:]:
        for field in ("abs_grid_xyz", "planning_mask", "flyable_edges", "edge_duration_s"):
            assert np.array_equal(getattr(reference, field), getattr(other, field))
    positions = np.concatenate([env.gt_xyz for env in sources])
    membership = np.repeat(np.arange(6), 15)
    cases = {}
    for old in (3, 4, 5):
        distance = np.linalg.norm(positions[:, :2] - sources[old].gt_xyz[:, :2].mean(axis=0), axis=1)
        order = np.argsort(distance, kind="stable")
        cases[chr(ord("a") + old - 3)] = np.r_[order[membership[order] == old][:11],
                                               order[membership[order] != old][:4]]
    for scenario in range(3):
        rng = np.random.default_rng(9600 + scenario)
        cases[chr(ord("d") + scenario)] = np.r_[*(rng.choice(np.arange(15) + j * 15, 3, replace=False)
                                                  for j in range(6) if j != scenario + 3)]
    new = {}
    layout_list = []
    for name, subset in cases.items():
        assert np.unique(subset).size == 15
        attrs = {field: np.concatenate([getattr(env, field) for env in sources])[subset]
                 for field in ("gt_xyz", "coarse_gain_db", "coarse_los_mask", "coarse_no_path_mask",
                               "coarse_edge_mid_gain_db")}
        currents = {"fine_gain_db": "_fine_gain_db", "fine_no_path_mask": "_fine_no_path_mask",
                    "fine_edge_mid_gain_db": "_fine_edge_mid_gain_db"}
        attrs.update({k: np.concatenate([getattr(env,v) for env in sources])[subset] for k,v in currents.items()})
        common = {field: getattr(reference, field) for field in (
            "abs_grid_xyz", "planning_mask", "flyable_edges", "edge_duration_s", "coarse_height_map", "map_bounds")}
        new[f"seed_{name}"] = AerialBSEnvironment(layout_id=f"seed_{name}", **attrs, **common)
        xy = attrs["gt_xyz"][:, :2]
        spread = float(np.sqrt(np.mean(np.sum((xy - xy.mean(axis=0)) ** 2, axis=1))))
        layout_list.append(dict(layout=name, source_users=[f"{i // 15}:{i % 15}" for i in subset], rms_m=spread))
    return new, layout_list


def main():
    """开发布局、冻结热点和混合顺序独立输出，避免同一组结果兼做选参。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layouts", nargs=3, required=True)
    parser.add_argument("--seed", type=int, default=9200)
    parser.add_argument("--replicas", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--reports", type=int, choices=range(1, 16), default=15)
    parser.add_argument("--drop", type=float, default=0.)
    args = parser.parse_args()
    if not 0. <= args.drop <= 1.:
        parser.error("丢包概率必须介于0和1")
    global ENVS, GRAPHS, REPORTS_PER_BATCH, DROP_PROBABILITY
    REPORTS_PER_BATCH, DROP_PROBABILITY = args.reports, args.drop
    ENVS = load_e003_45m_envs(str(args.assets))
    new, layout_list = assemble_layouts(ENVS) if any(c.isalpha() for c in args.layouts) else ({}, [])
    ENVS.update(new)
    GRAPHS = {name: CoverageGraph(env) for name, env in ENVS.items()}
    args.out.mkdir(exist_ok=True, parents=True)
    if layout_list:
        (args.out / "重组用户坐标来源.json").write_text(json.dumps(layout_list, indent=2), encoding="utf-8")
    jobs = list(itertools.product(itertools.permutations(args.layouts),
                                  range(args.seed, args.seed + args.replicas), args.methods))
    (args.out / "工况参数.json").write_text(
        json.dumps(dict(reports_per_batch=args.reports, drop_prob=args.drop, seed=args.seed,
                        replicas=args.replicas, layouts=args.layouts), indent=2), encoding="utf-8")
    traces_0, all_rows, all_qual = {}, [], []
    with gzip.open(args.out / "动作逐拍.jsonl.gz", "wt", encoding="utf-8") as ft, \
         gzip.open(args.out / "测量逐批.jsonl.gz", "wt", encoding="utf-8") as fm, \
         get_context("fork").Pool(args.workers) as pool:
        for row, trace, reports, qualification in pool.imap(episode, jobs):
            pair = row["order"], row["replica"]
            first = [(r["src"], r["dst"], r["goal"], r["cov"]) for r in trace[:30]]
            assert traces_0.setdefault(pair, first) == first
            all_rows.append(row)
            all_qual.extend(qualification)
            for f, records in ((ft, trace), (fm, reports)):
                for record in records:
                    f.write(json.dumps(record, separators=(",", ":")) + "\n")
    whole_upper = []
    for order in itertools.permutations(args.layouts):
        terminal = None
        for layout in reversed(order):
            graph = GRAPHS[f"seed_{layout}"]
            terminal = graph.optimal_coverage(terminal)[-1]
        start = ENVS[f"seed_{order[0]}"].coarse_optimal_node()
        whole_upper.append(dict(order="".join(order), start=start, cov=terminal[start] / 1350))
    upper_by_order = {r["order"]: r["cov"] for r in whole_upper}
    assert all(r["cov"] <= upper_by_order[r["order"]] + 1e-12 for r in all_rows)
    write_csv(args.out / "三波全知参考.csv", whole_upper)
    write_csv(args.out / "闭环逐次账本.csv", all_rows)
    write_csv(args.out / "逐波损失账本.csv", all_qual)
    aggregate(all_rows, all_qual, args.methods, args.out)


if __name__ == "__main__":
    main()
