"""在 E003 冻结信道上检验相同起点、相同反馈时钟和跨波次历史权重。"""
import argparse
import csv
import gzip
import itertools
import json
import multiprocessing
from pathlib import Path

import numpy as np

from e003_env_and_oracles import (
    TARGET_RATE_MBPS, load_e003_3d_envs, load_e003_45m_envs, user_rates_mbps,
)
from e003_policies_and_runner import FairReactivePolicy, select_next_node_v4_service_value
from e003_world_ckm import WorldFieldCKM
from 沿途服务 import RoutePlanner

WAVE = 60
CLOCK = 6
USERS = np.arange(15)
POLICIES = ("coarse3", "reactive3", "spatial3", "reset3", "persist3", "smooth3", "fixed45")
ROUTE_POLICIES = ("route_reset", "route_persist", "mid_reset", "mid_persist", "mid_fixed45")
CONFIRM_POLICIES = ("reset3", "persist3", "mid_persist", "mixed_reset", "mixed_persist")
SEQUENCES = tuple(itertools.permutations(range(3)))


class SmoothField(WorldFieldCKM):
    """同一历史模型上仅改变先验权重，让首批检测逐渐接管先验。"""

    def _compute_eta_eff(self, ev_cur, has_det, det_mean):
        """以一批15条不同链路为过渡尺度，在全历史与原权重之间连续插值。"""
        base = super()._compute_eta_eff(ev_cur, has_det, det_mean)
        if self.world_evidence <= 1e-9:
            return 0.0
        n = np.count_nonzero(has_det)
        return (len(USERS) + n * base) / (len(USERS) + n)


def init_envs(asset_dir):
    """装载同版冻结地图，校验两套图在45米平面具有相同节点与物理信道。"""
    global FLAT, SPACE
    FLAT = load_e003_45m_envs(str(asset_dir))
    SPACE = load_e003_3d_envs(str(asset_dir))
    with np.load(asset_dir / "data/e003/edge_mid_45m.npz") as mid:
        for k in range(3):
            flat, space = FLAT[f"seed_{k}"], SPACE[f"seed_{k}_3d"]
            assert np.array_equal(flat.abs_grid_xyz, space.abs_grid_xyz[:flat.G])
            assert np.array_equal(flat.gt_xyz, space.gt_xyz)
            assert np.array_equal(flat._fine_gain_db, space._fine_gain_db[:, :flat.G])
            assert np.array_equal(flat.coarse_gain_db, space.coarse_gain_db[:, :flat.G])
            edges = mid["flyable_edges"]
            assert np.array_equal(edges, space.flyable_edges[:len(edges)])
            assert np.allclose(space.abs_grid_xyz[edges].mean(axis=1), mid["edge_mid_xyz"])


def noise_rng(seed, tick):
    """按绝对采样时刻产生公共噪声，实现跨策略和跨动作数量的配对。"""
    return np.random.default_rng(np.random.SeedSequence([seed, tick]))


def noise_seed(replica):
    """同一噪声重复号在六个布局顺序中使用同一时间噪声表。"""
    return 9100 + replica


def episode(job):
    """执行三波服务，采样只在固定整6秒发生，节点间飞行期间禁止虚构测量。"""
    sequence, replica, policy, flat_only = job
    fixed = flat_only or policy in ("fixed45", "mid_fixed45")
    envs = [FLAT[f"seed_{k}"] if fixed else SPACE[f"seed_{k}_3d"] for k in sequence]
    node = FLAT[f"seed_{sequence[0]}"].coarse_optimal_node()
    assert envs[0].planning_mask[node] and envs[0].abs_grid_xyz[node, 2] == 45
    key = dict(order="".join(map(str, sequence)), replica=replica, policy=policy)
    mode = {"reset3": "VoxelSpatial_Reset", "spatial3": "SpatialOnly", "route_reset":"VoxelSpatial_Reset", "mid_reset":"VoxelSpatial_Reset", "mixed_reset":"VoxelSpatial_Reset"}.get(policy, "VoxelSpatial_Persist")
    cls = SmoothField if policy == "smooth3" else WorldFieldCKM
    field = None if policy in ("coarse3", "reactive3") else cls(mode=mode, eta_base=0.45)
    reactive = FairReactivePolicy() if policy == "reactive3" else None
    trace, reports, pending = [], [], []
    for wave, env in enumerate(envs):
        view = env.public_view()
        if field is not None:
            field.start_wave(wave, view)
        if reactive is not None:
            reactive.start_wave(wave, view)
        use_mid = policy.startswith("mid_") or (policy.startswith("mixed_") and wave > 0)
        use_route = use_mid or policy.startswith("route_")
        planner = RoutePlanner(view, env.graph, env.coarse_edge_mid_gain_db if use_mid else None) if use_route else None
        target = env.coarse_optimal_node()
        goal, current_cov, t = node, None, wave * WAVE
        while t < (wave + 1) * WAVE:
            since = t - wave * WAVE
            room = CLOCK - t % CLOCK
            if t % CLOCK == 0:
                new = env.sample_causal_reports(t, wave, node, USERS, noise_rng(noise_seed(replica), t), delay_s=2.0)
                pending.extend(new)
                reports.append(dict(**key,t=t,w=wave,node=node,db=[p.meas_db for p in new],
                                    censored=[p.user_id for p in new if p.is_censored],delivery=t+2))
            arrived = [r for r in pending if r.deliver_time_s <= t]
            pending = [r for r in pending if r.deliver_time_s > t]
            if arrived:
                assert all(r.sample_time_s < t and r.deliver_time_s <= t for r in arrived)
                if field is not None:
                    field.ingest_reports(arrived)
                if reactive is not None:
                    reactive.ingest_reports(arrived)
                here = [r for r in arrived if r.wave_id == wave and r.uav_node == node]
                if here:
                    gains = np.array([-140.0 if r.is_censored else r.meas_db for r in here])
                    current_cov = float(np.mean(user_rates_mbps(gains) >= TARGET_RATE_MBPS))
            rem = WAVE-since
            eta = None
            if field is not None:
                gain, std = field.predict()
                eta = float(field._last_eta_eff)
                if planner is None:
                    nxt, goal = select_next_node_v4_service_value(node, rem, since, WAVE, gain, std,
                        env.graph, field.node_report_count, current_cov, goal)
                else:
                    nxt, goal = planner.select(node,t,wave,gain,std,field.node_report_count,current_cov,goal,CLOCK,WAVE)
            elif reactive is not None:
                nxt = reactive.select_next(node, rem, since, WAVE, env.graph, noise_rng(noise_seed(replica), t))
                goal = nxt
            else:
                nxt = int(env.graph["next_hop"][node, target])
                nxt = node if nxt < 0 else nxt
                goal = target
            blocked = False
            if nxt != node:
                e = env.graph["edge_lookup"][(node, nxt)]
                if env.edge_duration_s[e] > room:
                    nxt, blocked = node, True
            if nxt == node:
                dt, dist, tag = min(2, room), 0.0, "stay"
                _, cov, rate = env.settle_stay(node, dt)
            else:
                _, cov, rate, dt, dist, tag = env.settle_move(node, nxt)
                current_cov = None
            trace.append(dict(**key,w=wave,t=t,dt=int(dt),src=int(node),dst=int(nxt),goal=int(goal),
                z=float(env.abs_grid_xyz[node,2]),cov=cov,rate=rate,m=dist,tag=tag,
                due=len(arrived),eta=eta,blocked=blocked))
            node, t = nxt, t+int(dt)
    assert not pending and len(reports)==30 and sum(r["due"] for r in trace)==450
    assert [r["t"] for r in reports]==list(range(0,3*WAVE,CLOCK))
    row = summarize(key, trace)
    row.update(attempts=450,delivered=450,censored=sum(len(r["censored"]) for r in reports))
    return row, trace, reports


def summarize(key, trace):
    """按用户时间与飞行时间积分覆盖、速率、分波覆盖和新增边近似占时。"""
    def integral(metric, start, stop):
        """对指定时间窗求分段常数服务的时长加权平均。"""
        return sum(r[metric]*max(0,min(stop,r["t"]+r["dt"])-max(start,r["t"])) for r in trace)/(stop-start)
    row=dict(**key,start=trace[0]["src"],cov=integral("cov",0,180),w1=integral("cov",0,60),
             w23=integral("cov",60,180),p10=(integral("cov",60,70)+integral("cov",120,130))/2,
             rate=integral("rate",0,180),travel=sum(r["m"] for r in trace),
             approx_seconds=sum(r["dt"] for r in trace if r["tag"]=="endpoint_rate_avg_approx"))
    assert sum(r["dt"] for r in trace)==180
    return row


def oracle(sequence, fixed=False):
    """同起点和同6秒停靠约束下，以全程覆盖为唯一目标，反向求三波联合最优路径。"""
    envs=[FLAT[f"seed_{k}"] if fixed else SPACE[f"seed_{k}_3d"] for k in sequence]
    start=FLAT[f"seed_{sequence[0]}"].coarse_optimal_node()
    g=envs[0].G
    value=np.zeros((181,g))
    future=np.empty((180,g),dtype=np.int32)
    nodes=np.arange(g)
    for w in reversed(range(3)):
        env=envs[w]
        edges=np.array([(u,v) for u,v in env.flyable_edges if env.planning_mask[u] and env.planning_mask[v]],dtype=int)
        rewards=np.array([env.settle_move(int(u),int(v))[1] for u,v in edges])
        durs=np.array([int(env.edge_duration_s[env.graph["edge_lookup"][(int(u),int(v))]]) for u,v in edges])
        stay=(env._fine_node_rates>=TARGET_RATE_MBPS).mean(axis=0)
        for t in range((w+1)*WAVE-1,w*WAVE-1,-1):
            room=CLOCK-t%CLOCK
            h=min(2,room)
            best=h*stay+value[t+h]
            dest=nodes.copy()
            for d in np.unique(durs):
                if d>room:
                    continue
                sub=(durs==d)
                u,v=edges[sub].T
                # 两个方向均允许。对同源多条边求真正的最大值，再选第一条最优边回放。
                src=np.concatenate([u,v]); dst=np.concatenate([v,u])
                score=np.tile(d*rewards[sub],2)+value[t+d,dst]
                old=best.copy()
                np.maximum.at(best,src,score)
                take=(score==best[src]) & (score>old[src])
                dest[src[take]]=dst[take]
            future[t]=dest
            value[t]=best
    node,t=start,0
    trace=[]
    key=dict(order="".join(map(str,sequence)),replica=-1,policy="oracle45" if fixed else "oracle3")
    while t<180:
        env=envs[t//WAVE]; nxt=int(future[t,node])
        if nxt==node:
            dt=min(2,CLOCK-t%CLOCK)
            _,cov,rate=env.settle_stay(node,dt)
            m,tag=0.0,"stay"
        else:
            _,cov,rate,dt,m,tag=env.settle_move(node,nxt)
        trace.append(dict(**key,t=t,dt=int(dt),src=int(node),dst=nxt,cov=cov,rate=rate,m=m,tag=tag))
        t+=int(dt); node=nxt
    row=summarize(key,trace)
    assert abs(row["cov"]-value[0,start]/180)<1e-12
    return row,trace


def write_csv(path, rows):
    """写出可用电子表格直接打开的逐次账本。"""
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    """执行预定六序列配对并保存逐步动作、逐批测量与可回放的全知轨迹。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--replicas",type=int,default=3)
    parser.add_argument("--suite",choices=("base","route","confirm3","confirm45"),default="base")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    init_envs(args.assets)
    policies={"base":POLICIES,"route":ROUTE_POLICIES}.get(args.suite,CONFIRM_POLICIES)
    flat_only=args.suite=="confirm45"
    sequences=tuple(itertools.permutations((3,4,5))) if flat_only else SEQUENCES
    offset=10 if args.suite.startswith("confirm") else 0
    jobs=list(itertools.product(sequences,range(offset,offset+args.replicas),policies,(flat_only,)))
    rows=[]
    traces_first={}
    with gzip.open(args.out/"动作逐拍.jsonl.gz","wt",encoding="utf-8") as ft, gzip.open(args.out/"测量逐批.jsonl.gz","wt",encoding="utf-8") as fm:
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            for row,trace,reports in pool.imap(episode,jobs):
                rows.append(row)
                for f,records in ((ft,trace),(fm,reports)):
                    for r in records:
                        f.write(json.dumps(r,separators=(",",":"))+"\n")
                if row["policy"] in ("reset3","persist3","smooth3","route_reset","route_persist","mid_reset","mid_persist","mixed_reset","mixed_persist"):
                    pos=tuple((r["t"],r["src"],r["dst"],r["goal"],r["cov"]) for r in trace if r["w"]==0)
                    group = ("route" if row["policy"].startswith("route_") else "mid" if row["policy"].startswith("mid_") else "base")
                    pair=(row["order"],row["replica"],group)
                    assert traces_first.setdefault(pair,pos)==pos
        references=[]
        for seq in sequences:
            for fixed in ((True,) if flat_only else (False,True)):
                row,trace=oracle(seq,fixed)
                references.append(row)
                for r in trace:
                    ft.write(json.dumps(r,separators=(",",":"))+"\n")
    write_csv(args.out/"闭环逐次账本.csv",rows)
    write_csv(args.out/"全知逐序列账本.csv",references)
    upper={(r["order"],r["policy"]):r["cov"] for r in references}
    assert all(r["cov"]<=upper[r["order"],"oracle45" if flat_only or r["policy"] in ("fixed45","mid_fixed45") else "oracle3"]+1e-12 for r in rows)
    print("已完成",len(rows),"个闭环，",len(references),"个全知参考。",flush=True)


if __name__=="__main__":
    main()
