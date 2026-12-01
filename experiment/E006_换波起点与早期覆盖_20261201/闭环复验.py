"""配对检验因果波末选址及提前公告条件，用同一反馈时钟重跑早期覆盖。"""
import argparse
import gzip
import itertools
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from 公平闭环 import CLOCK, WAVE, USERS, noise_rng, summarize, write_csv
from 等反馈复验 import assemble_layouts
from e003_env_and_oracles import TARGET_RATE_MBPS, load_e003_45m_envs, user_rates_mbps
from e003_policies_and_runner import select_next_node_v4_service_value
from e003_world_ckm import WorldFieldCKM
from 沿途服务 import RoutePlanner
from 波末选址 import TerminalPlanner, prefix_choice
from 换波损失 import CoverageGraph

METHODS = ("e004", "focus", "focus_reset", "prefix", "tail_service", "reserve3",
           "reserve8", "reserve8_reset", "reserve8_compact", "reserve8_compact_reset", "announce3", "announce8", "announce8_reset")


def episode(job):
    """每次动作只使用当前波公开地图和已送达报告，公告组在规定时刻解锁下波粗图。"""
    order, seed, method, reports_per_batch, drop = job
    envs = [ENVS[f"seed_{layout}"] for layout in order]
    node = envs[0].coarse_optimal_node()
    field = WorldFieldCKM(mode="VoxelSpatial_Reset" if method.endswith("_reset") else "VoxelSpatial_Persist",
                         eta_base=.45)
    key = dict(order="".join(order), replica=seed, policy=method)
    trace, reports = [], []
    samples = np.arange(reports_per_batch)
    remaining_floor = .03 if method.endswith("3") else .08
    for wave, env in enumerate(envs):
        public = env.public_view()
        field.start_wave(wave, public)
        origin = node
        goal, measured, pending = node, None, []
        legacy = RoutePlanner(public, env.graph, env.coarse_edge_mid_gain_db)
        terminal = TerminalPlanner(public, env.graph, env.coarse_edge_mid_gain_db)
        spread = np.sqrt(np.mean(np.sum((public.gt_xyz[:, :2] - public.gt_xyz[:, :2].mean(axis=0)) ** 2, axis=1)))
        compact = spread <= 80.
        anchor = env.coarse_optimal_node()
        region = (env.graph["dist_s"][anchor] <= 6.) & public.planning_mask
        announced = None
        for since in range(0, WAVE, 2):
            tick = wave * WAVE + since
            if tick % CLOCK == 0:
                assert not pending
                selected = USERS[(samples + since // CLOCK * reports_per_batch) % len(USERS)]
                attempted = env.sample_causal_reports(tick, wave, node, selected, noise_rng(seed, tick), drop_prob=drop)
                pending = [r for r in attempted if not r.is_dropped]
                reports.append(dict(**key, t=tick, node=node, delivery=tick+2, users=selected.tolist(),
                                    dropped=[r.user_id for r in attempted if r.is_dropped],
                                    censored=[r.user_id for r in pending if r.is_censored],
                                    db=[None if r.is_dropped else r.meas_db for r in attempted]))
            due = 0
            if pending and pending[0].deliver_time_s == tick:
                field.ingest_reports(pending)
                if pending[0].uav_node == node and len(pending) >= 3:
                    gains = np.array([-140. if r.is_censored else r.meas_db for r in pending])
                    measured = float((user_rates_mbps(gains) >= TARGET_RATE_MBPS).mean())
                due, pending = len(pending), []
            gain, std = field.predict()
            if wave == 0:
                nxt, goal = select_next_node_v4_service_value(node, WAVE-since, since, WAVE, gain, std,
                    env.graph, field.node_report_count, measured, goal)
            elif compact and method != "e004":
                nxt, goal, _ = terminal.target.select(node, since, gain, std, field.node_report_count,
                                                       measured, goal, "legacy", region)
            else:
                nxt, goal = legacy.select(node, tick, wave, gain, std, field.node_report_count, measured,
                                          goal, CLOCK, WAVE)

            status, predicted_cost = "base", None
            if method == "prefix" and wave > 0 and since < 10:
                choice = prefix_choice(public, env.graph, env.coarse_edge_mid_gain_db, node, 10-since,
                                       gain, std, measured, nxt)
                if choice != nxt:
                    nxt, goal, status = choice, choice, "prefix"

            use_tail = method.startswith(("tail_", "reserve", "announce")) and ("_compact" not in method or compact)
            if wave == 1 and since >= 42 and use_tail:
                if method.startswith("announce"):
                    if announced is None:
                        future_env = envs[wave+1]
                        future = TerminalPlanner(future_env.public_view(), future_env.graph,
                                                 future_env.coarse_edge_mid_gain_db)
                        announced = future.announced_readiness()
                    score, status = announced, "announced"
                elif method.startswith("reserve"):
                    score, status = terminal.readiness, "causal"
                else:
                    score, status = np.zeros_like(terminal.readiness), "current_only"
                nxt, goal, predicted_cost = terminal.select(node, (WAVE-since)//2, gain, std, score,
                                                            remaining_floor if status != "current_only" else 0., measured)

            if nxt == node:
                _, coverage, rate = env.settle_stay(node, 2)
                length, tag = 0., "stay"
            else:
                _, coverage, rate, duration, length, tag = env.settle_move(node, nxt)
                assert duration == 2 and tag == "native_midpoint_rt"
                measured = None
            trace.append(dict(**key, w=wave, t=tick, dt=2, src=int(node), dst=int(nxt), goal=int(goal),
                              cov=coverage, rate=rate, m=length, tag=tag, due=due, status=status,
                              predicted_tail_cost=predicted_cost))
            node = nxt
        assert not pending
        assert trace[-30]["src"] == origin
    assert len(reports) == 30
    assert sum(r["due"] for r in trace) == reports_per_batch*30 - sum(len(r["dropped"]) for r in reports)
    row = summarize(key, trace)
    for wave in (1, 2):
        graph = GRAPHS[envs[wave].layout_id]
        wave_trace = trace[wave*30:(wave+1)*30]
        row[f"w{wave+1}"] = float(np.mean([r["cov"] for r in wave_trace]))
        row[f"p10_w{wave+1}"] = float(np.mean([r["cov"] for r in wave_trace[:5]]))
        row[f"p10_limit_w{wave+1}"] = float(graph.values[5, wave_trace[0]["src"]] / 75)
    return row, trace, reports


def run_case(args):
    """保存逐次、逐拍和逐批结果，校验所有策略第一波起点与动作完全一致。"""
    args.out.mkdir(parents=True, exist_ok=True)
    specs = list(itertools.product(itertools.permutations(args.layouts),
                 range(args.seed, args.seed + args.replicas), args.methods, [args.reports], [args.drop]))
    rows = []
    first = {}
    with gzip.open(args.out / "动作逐拍.jsonl.gz", "wt", encoding="utf-8") as ft, \
         gzip.open(args.out / "测量逐批.jsonl.gz", "wt", encoding="utf-8") as fr, \
         get_context("fork").Pool(args.workers) as pool:
        for row, trace, reports in pool.imap(episode, specs):
            rows.append(row)
            pair = row["order"], row["replica"]
            initial = [r["dst"] for r in trace[:30]]
            assert first.setdefault(pair, initial) == initial
            for f, records in ((ft, trace), (fr, reports)):
                for r in records:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
    write_csv(args.out / "逐次覆盖.csv", rows)
    config = dict(layouts=args.layouts, reports=args.reports, drop=args.drop, seed=args.seed,
                  replicas=args.replicas, methods=args.methods)
    (args.out / "实验工况.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for method in args.methods:
        found = [r for r in rows if r["policy"] == method]
        result = {k: round(100 * np.mean([r[k] for r in found]), 3)
                  for k in ("cov", "w23", "p10_w2", "p10_w3", "p10_limit_w3")}
        print(method, result, flush=True)


def main():
    """以明确的工况和种子运行一组配对闭环。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layouts", nargs=3, required=True)
    p.add_argument("--reports", type=int, choices=(4, 15), default=4)
    p.add_argument("--drop", type=float, default=.2)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--replicas", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = p.parse_args()
    global ENVS, GRAPHS
    ENVS = load_e003_45m_envs(str(args.assets))
    new, _ = assemble_layouts(ENVS)
    ENVS.update(new)
    GRAPHS = {name: CoverageGraph(env) for name, env in ENVS.items()}
    run_case(args)


if __name__ == "__main__":
    main()
