"""锁定原测量与位置，量化好机位进入全部可达集合后在预测中排到第几。"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from e003_env_and_oracles import TARGET_RATE_MBPS, load_e003_45m_envs, user_rates_mbps
from e003_world_ckm import WorldFieldCKM
from 同轨迹诊断 import batch_reports
from 核对与汇总 import key, records
from 公平闭环 import write_csv
from 换波损失 import CoverageGraph
from 目标覆盖 import LocalTransfer, TargetPlanner


def replay(actions, measurements, envs, graphs, prefix):
    """同一机位、同一报告下比较四种排序及粗图，评估前几名的真实服务上限。"""
    field = WorldFieldCKM(mode="VoxelSpatial_Persist", eta_base=.45)
    transfer = LocalTransfer()
    rows = []
    for wave in range(3):
        name = f"seed_{prefix['order'][wave]}"
        env, graph = envs[name], graphs[name]
        view = env.public_view()
        planner = TargetPlanner(view, env.graph, env.coarse_edge_mid_gain_db)
        field.start_wave(wave, view)
        goal, current_cov = actions[wave * 30]["src"], None
        for index, step in enumerate(actions[wave * 30:(wave + 1) * 30]):
            assert step["w"] == wave
            node, tick = step["src"], step["t"]
            if tick in measurements:
                batch = measurements[tick]
                arrived = batch_reports(batch, env)
                field.ingest_reports(arrived)
                transfer.ingest(arrived, view)
                if batch["node"] == node:
                    db = np.array([-140.0 if r.is_censored else r.meas_db for r in arrived])
                    current_cov = float((user_rates_mbps(db) >= TARGET_RATE_MBPS).mean())
            if wave > 0 and index in (0, 1, 6, 12):
                gain, sigma = field.predict()
                forecasts = [
                    ("旧版", gain, sigma, current_cov, "legacy", field.node_report_count),
                    ("覆盖计分", gain, sigma, current_cov, "threshold", field.node_report_count),
                    ("局部残差", transfer.predict(field, gain, wave), sigma, current_cov, "threshold", field.node_report_count),
                    ("粗图锚定", transfer.anchor(field, gain, wave), sigma, current_cov, "legacy", field.node_report_count),
                    ("粗图", view.coarse_gain_db, np.zeros_like(gain), None, "legacy", np.zeros(env.G)),
                ]
                physical = graph.move_and_stay(node, 30-index)
                denom = (30-index) * env.M
                for method, mean, std, measured, score_mode, observed in forecasts:
                    _, target, score = planner.select(node, 2*index, mean, std, observed, measured, goal, score_mode)
                    if method == "旧版":
                        # 同分目标的首选规则可能不同。只核查原动作所指目标的预测最优分数。
                        assert abs(score[step["goal"]]-score[target]) < 1e-10
                        target = step["goal"]
                    ranked = np.argsort(-score, kind="stable")
                    ranked = ranked[np.isfinite(score[ranked])]
                    peak = physical[ranked].max()
                    best_rank = np.flatnonzero(physical[ranked] == peak)[0] + 1
                    rows.append(dict(**prefix, wave=wave, second=2*index, method=method, node=node,
                                     target=target, candidates=len(ranked),
                                     chosen=(peak-physical[target])/denom, rank=int(best_rank),
                                     top3=(peak-physical[ranked[:3]].max())/denom,
                                     top10=(peak-physical[ranked[:10]].max())/denom))
            goal = step["goal"]
            if step["dst"] != step["src"]:
                current_cov = None
    return rows


def main():
    """核查冻结热点 18 条既有轨迹的 144 个换波决策点。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    envs = load_e003_45m_envs(str(args.assets))
    graphs = {k: CoverageGraph(v) for k,v in envs.items()}
    actions, measurements = defaultdict(list), defaultdict(dict)
    for row in records(args.source / "动作逐拍.jsonl.gz"):
        if row["policy"] == "mixed_persist":
            actions[key(row)].append(row)
    for row in records(args.source / "测量逐批.jsonl.gz"):
        if row["policy"] == "mixed_persist":
            measurements[key(row)][row["delivery"]] = row
    rows = []
    for run, trace in actions.items():
        order, seed, _ = run
        rows.extend(replay(trace, measurements[run], envs, graphs, dict(order=order, replica=seed)))
    assert len(rows) == 720
    write_csv(args.out / "同轨迹候选排名.csv", rows)


if __name__ == "__main__":
    main()
