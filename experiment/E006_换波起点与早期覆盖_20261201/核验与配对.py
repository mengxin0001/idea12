"""独立复算信道结算、报告时序和配对效应；另核查因果组未读取第三波布局。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

import 闭环复验 as runner
from e003_env_and_oracles import load_e003_45m_envs
from 等反馈复验 import assemble_layouts
from 公平闭环 import write_csv
from 核对与汇总 import key, read_rows, records
from 换波损失 import CoverageGraph
from 结果核验 import rates


def audit(folder, envs, graphs):
    """由数组重算每一拍和每条报告，检查第一波匹配和公告窗口。"""
    spec = json.loads((folder / "实验工况.json").read_text(encoding="utf-8"))
    trace, measures = defaultdict(list), defaultdict(list)
    for item in records(folder / "动作逐拍.jsonl.gz"):
        trace[key(item)].append(item)
    for item in records(folder / "测量逐批.jsonl.gz"):
        measures[key(item)].append(item)
    summary = read_rows(folder / "逐次覆盖.csv")
    assert len(summary) == len(trace) == len(measures)
    w1 = {}
    p_drop = spec["drop"]
    width = spec["reports"]
    total_received = 0
    for row in summary:
        order, seed, method = run = key(row)
        records_a, reports = trace[run], measures[run]
        assert len(records_a) == 90 and len(reports) == 30
        first = tuple((x["src"], x["dst"], x["goal"], x["cov"]) for x in records_a[:30])
        assert w1.setdefault((order, seed), first) == first
        last = envs[f"seed_{order[0]}"].coarse_optimal_node()
        distance = coverage = rate = 0.
        delivered = {}
        for i, x in enumerate(records_a):
            now = i*2
            assert x["t"] == now and x["dt"] == 2 and x["w"] == now//60
            assert x["due"] == delivered.pop(now, 0)
            total_received += x["due"]
            if x["status"] in ("causal", "announced", "current_only"):
                assert 102 <= now < 120
                assert (x["status"] == "announced") == method.startswith("announce")
                assert -1e-10 <= x["predicted_tail_cost"] <= .080000001
            env = envs[f"seed_{order[now//60]}"]
            source, target = x["src"], x["dst"]
            assert last == source
            if source == target:
                channel = env._fine_gain_db[:, source]
                assert x["tag"] == "stay"
            else:
                edge = env.graph["edge_lookup"][(source, target)]
                channel = env._fine_edge_mid_gain_db[:, edge]
                assert x["tag"] == "native_midpoint_rt"
            expected_rate = rates(channel)
            physical_coverage = float(np.mean(expected_rate >= 5.))
            assert abs(x["cov"]-physical_coverage) < 1e-12
            assert abs(x["rate"]-float(expected_rate.mean())) < 1e-10
            distance += np.linalg.norm(env.abs_grid_xyz[source]-env.abs_grid_xyz[target])
            coverage += physical_coverage
            rate += expected_rate.mean()
            last = target
            if now % 6 == 0:
                entry = reports[now//6]
                order_users = (np.arange(width) + ((now % 60)//6)*width) % 15
                assert entry["t"] == now and entry["delivery"] == now+2 and entry["node"] == source
                assert entry["users"] == order_users.tolist()
                rng = np.random.default_rng(np.random.SeedSequence([seed, now]))
                missed, censored, received = [], [], 0
                for u, value in zip(order_users, entry["db"]):
                    lost = p_drop > 0. and rng.random() < p_drop
                    noisy = env._fine_gain_db[u, source] + rng.normal(0., 2.)
                    if lost:
                        missed.append(u)
                        assert value is None
                        continue
                    received += 1
                    clipped = env._fine_no_path_mask[u, source] or noisy < -130.
                    if clipped:
                        censored.append(u)
                    assert abs(value-(-130. if clipped else noisy)) < 1e-12
                assert missed == entry["dropped"] and censored == entry["censored"]
                delivered[now+2] = received
            if now in (60, 120):
                limit = graphs[env.layout_id].values[5, source]/75
                assert abs(limit-float(row[f"p10_limit_w{now//60+1}"])) < 1e-12
        assert not delivered
        assert abs(coverage/90-float(row["cov"])) < 1e-12
        assert abs(rate/90-float(row["rate"])) < 1e-10
        assert abs(distance-float(row["travel"])) < 1e-9
    return summary, dict(runs=len(summary), actions=len(summary)*90,
                         attempts=len(summary)*30*width, delivered=total_received)


def aggregate(suite, rows):
    """对顺序先分组平均，保存描述性区间及全程与前缀的配对差。"""
    metrics = ("cov", "w2", "w3", "p10_w2", "p10_w3", "p10_limit_w3", "rate", "travel")
    grouped = defaultdict(dict)
    for row in rows:
        order, seed, method = key(row)
        grouped[method][order, seed] = row
    averages = [dict(suite=suite, method=method, runs=len(group),
                     **{k: float(np.mean([float(row[k]) for row in group.values()])) for k in metrics})
                for method, group in grouped.items()]
    comparisons = [(method, "focus") for method in grouped if method != "focus"]
    comparisons += [("reserve8", "tail_service"), ("reserve8", "reserve8_reset"),
                    ("reserve8_compact", "reserve8_compact_reset"),
                    ("reserve8_compact", "reserve8"), ("reserve8", "e004")]
    pairs = []
    for method, base in comparisons:
        if method not in grouped or base not in grouped:
            continue
        assert grouped[method].keys() == grouped[base].keys()
        for metric in metrics:
            differences = defaultdict(list)
            scale = 1 if metric in ("rate", "travel") else 100
            for (order, seed), row in grouped[method].items():
                differences[order].append(scale*(float(row[metric])-float(grouped[base][order,seed][metric])))
            by_order = np.array([np.mean(ds) for ds in differences.values()])
            data = np.concatenate(list(differences.values()))
            t_factor = student_t.ppf(.975, len(by_order)-1)
            spread = t_factor*np.std(by_order, ddof=1)/np.sqrt(len(by_order))
            mean = float(np.mean(data))
            pairs.append(dict(suite=suite, method=method, baseline=base, metric=metric, delta=mean,
                              lo=mean-spread, hi=mean+spread,
                              wins=int(np.sum(data>1e-10)), ties=int(np.sum(abs(data)<=1e-10)),
                              losses=int(np.sum(data<-1e-10))))
    return averages, pairs


def audit_causality(envs, graphs):
    """固定前两波、更换第三波，逐拍验证公告前策略完全一致。"""
    runner.ENVS, runner.GRAPHS = envs, graphs
    checks = {}
    seed = 15960
    for policy in ("focus", "reserve8", "reserve8_compact", "announce8"):
        inputs = [((("3","4",label)), seed, policy, 4, .2) for label in ("0", "5", "a")]
        runs = [runner.episode(parameters)[1] for parameters in inputs]
        limit = 51 if policy.startswith("announce") else 60
        signature = lambda rows: [(x["src"],x["dst"],x["goal"],x["cov"],x["status"]) for x in rows[:limit]]
        assert all(signature(x) == signature(runs[0]) for x in runs)
        checks[policy] = dict(compared_runs=len(runs), identical_before_seconds=2*limit)
    return checks


def main():
    """导出逐组核验、同机位及配对统计、因果反事实一致性。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    envs = load_e003_45m_envs(str(args.assets))
    new, _ = assemble_layouts(envs)
    envs.update(new)
    graphs = {name: CoverageGraph(env) for name, env in envs.items()}
    summaries, deltas, receipt = [], [], {}
    for item in sorted(args.out.glob("*/逐次覆盖.csv")):
        suite = item.parent.name
        data, counts = audit(item.parent, envs, graphs)
        means, pairs = aggregate(suite, data)
        receipt[suite] = counts
        summaries.extend(means)
        deltas.extend(pairs)
    write_csv(args.out/"全组结果.csv", summaries)
    write_csv(args.out/"配对效应.csv", deltas)
    receipt["因果反事实"] = audit_causality(envs, graphs)
    (args.out/"核验回执.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(receipt)


if __name__ == "__main__":
    main()
