"""同噪声、同用户时钟下验证历史场在稀疏反馈和独立城区的作用。"""
import argparse
import gzip
import itertools
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import 公平闭环 as e4
from e003_env_and_oracles import AerialBSEnvironment, TARGET_RATE_MBPS, user_rates_mbps
from e003_policies_and_runner import select_next_node_v4_service_value
from e003_world_ckm import WorldFieldCKM
from 沿途服务 import RoutePlanner
from 原生三维闭环 import build as build_original
from 在线历史检验 import OnlineHistoryCheck, early_action_gate

METHODS = ("mixed_persist", "mixed_reset", "persist3", "reset3", "mixed_coarse", "fixed45")
GUARDS = ("mixed_blend80", "mixed_guard80", "mixed_front_guard")
BUDGETS = {"dense": (15, 0.), "sparse": (4, 0.), "drop": (4, .2), "extreme": (2, .4)}


def load_original(assets, physical):
    """保留E006的共同起点和更新过的原生物理环境。"""
    e4.init_envs(assets)
    flat, space = {}, {}
    for i in range(3):
        key, sp = f"seed_{i}", f"seed_{i}_3d"
        old45, old3 = e4.FLAT[key], e4.SPACE[sp]
        flat[key] = build_original(old45,key,i,physical,np.arange(len(old45.flyable_edges)),fixed=True)
        space[sp] = build_original(old3,sp,i,physical,np.arange(len(old3.flyable_edges)))
    return flat, space


def load_cambridge(physical):
    """核查数值版本与节点和边的坐标后，建立独立城区精粗环境。"""
    flat, space = {}, {}
    with np.load(physical/"剑桥几何与用户.npz") as geom:
        nodes, edges = geom["nodes"], geom["edges"]
        n45, m45 = len(geom["flat"]), int(geom["flat_edges"])
        points = np.vstack((nodes,nodes[edges].mean(axis=1)))
        assert (nodes[:n45,2] == 45.).all()
        assert np.max(edges[:m45]) < n45
        assert (np.max(edges[m45:],axis=1) >= n45).all()
        for i in range(3):
            channel = {}
            for label in ("coarse","fine"):
                with np.load(physical/f"剑桥信道_{label}_{i}.npz") as f:
                    assert np.array_equal(f["xyz"],points) and np.array_equal(f["users"],geom["users"][i])
                    assert (int(f["samples"]),int(f["capacity"]),int(f["batch"])) == (1048576,4194304,128)
                    channel[label] = {k:f[k] for k in ("gain_db","los","no_path")}
                    assert channel[label]["gain_db"].shape == (15,len(points))
            coarse, fine = channel["coarse"], channel["fine"]
            for fixed, table, n, m, mask, suffix in (
                (True,flat,n45,m45,geom["flat"],""),(False,space,len(nodes),len(edges),geom["space"],"_3d"),
            ):
                key = f"seed_{i}{suffix}"
                table[key] = AerialBSEnvironment(
                    layout_id=f"cambridge_{i}{suffix}",abs_grid_xyz=nodes[:n],gt_xyz=geom["users"][i],
                    coarse_gain_db=coarse["gain_db"][:,:n],fine_gain_db=fine["gain_db"][:,:n],
                    coarse_los_mask=coarse["los"][:,:n],coarse_no_path_mask=coarse["no_path"][:,:n],
                    fine_no_path_mask=fine["no_path"][:,:n],planning_mask=mask,flyable_edges=edges[:m],
                    edge_duration_s=geom["duration"][:m],coarse_edge_mid_gain_db=coarse["gain_db"][:,len(nodes):len(nodes)+m],
                    fine_edge_mid_gain_db=fine["gain_db"][:,len(nodes):len(nodes)+m],coarse_height_map=geom["coarse_height"],
                    map_bounds=geom["bounds"],is_3d=not fixed)
    return flat, space


class FeedbackDraw:
    """每一用户的测量噪声和丢包独立配对，反馈人数变化也不会改变随机数。"""

    def __init__(self, seed, tick, users):
        """只返回预抽表中被轮询的用户时刻。"""
        noise = np.random.default_rng(np.random.SeedSequence([seed,tick,0])).standard_normal(15)
        loss = np.random.default_rng(np.random.SeedSequence([seed,tick,1])).random(15)
        self.noise = iter(noise[users])
        self.loss = iter(loss[users])

    def normal(self, mean, std):
        """取这一报告应有的独立测量偏差。"""
        return mean + std * next(self.noise)

    def random(self):
        """取这一报告用于模拟丢包的公共随机数。"""
        return next(self.loss)


def choose(node,t,wave,field,planner,view,env,current,goal,shadow):
    """共享原控制和分阶段控制的入口，不访问真实增益。"""
    gain,std = field.predict() if shadow is None else shadow.predict(field)
    if planner is None:
        return select_next_node_v4_service_value(node,(wave+1)*60-t,t%60,60,gain,std,env.graph,
                                                  field.node_report_count,current,goal)
    return planner.select(node,t,wave,gain,std,field.node_report_count,current,goal,6,60)


def episode(job):
    """固定时钟反馈和公共随机数，运行三波并记录全部动作与报告。"""
    sequence, seed, method, budget = job
    users_per_batch, loss = BUDGETS[budget]
    fixed = method == "fixed45"
    envs = [(FLAT[f"seed_{i}"] if fixed else SPACE[f"seed_{i}_3d"]) for i in sequence]
    node = FLAT[f"seed_{sequence[0]}"].coarse_optimal_node()
    assert envs[0].planning_mask[node] and envs[0].abs_grid_xyz[node,2]==45.
    key = dict(order="".join(map(str,sequence)),replica=seed,policy=method,budget=budget)
    mode = "CoarseOnly" if method.endswith("coarse") else (
           "VoxelSpatial_Reset" if method.endswith("reset") or method=="reset3" else "VoxelSpatial_Persist")
    field = WorldFieldCKM(mode=mode,eta_base=.45)
    front_guard = method == "mixed_front_guard"
    shadow=OnlineHistoryCheck(method=="mixed_guard80") if method in GUARDS else None
    trace, reports = [], []
    for wave, env in enumerate(envs):
        view = env.public_view()
        field.start_wave(wave,view)
        if shadow is not None:
            shadow.start_wave(wave,view)
        planner = RoutePlanner(view,env.graph,env.coarse_edge_mid_gain_db) if method.startswith("mixed") and wave>0 else None
        goal,current,t,pending = node,None,60*wave,[]
        while t < 60*(wave+1):
            if t%6==0:
                batch = (t%60)//6
                users = (batch * users_per_batch + np.arange(users_per_batch)) % 15
                if shadow is not None:
                    shadow.snapshot(field,t,node,users)
                attempted = env.sample_causal_reports(t,wave,node,users,FeedbackDraw(seed,t,users),drop_prob=loss)
                pending.extend(p for p in attempted if not p.is_dropped)
                reports.append(dict(**key,t=t,w=wave,node=node,delivery=t+2,users=users.tolist(),
                                    db=[None if p.is_dropped else p.meas_db for p in attempted],
                                    dropped=[p.user_id for p in attempted if p.is_dropped],
                                    censored=[p.user_id for p in attempted if p.is_censored and not p.is_dropped]))
            arrived = [p for p in pending if p.deliver_time_s<=t]
            pending = [p for p in pending if p.deliver_time_s>t]
            field.ingest_reports(arrived)
            if shadow is not None:
                shadow.ingest(arrived,t)
            here = [p for p in arrived if p.uav_node==node]
            if len(here)>=min(3,users_per_batch):
                gains = np.array([-140. if p.is_censored else p.meas_db for p in here])
                current = float((user_rates_mbps(gains)>=TARGET_RATE_MBPS).mean())
            input_goal = goal
            pick = choose(node,t,wave,field,planner,view,env,current,goal,None if front_guard else shadow)
            early_fallback = False
            if front_guard and wave>0 and t%60<10:
                reset=choose(node,t,wave,shadow.reset,planner,view,env,current,goal,None)
                gain,std=shadow.reset.predict()
                pick,early_fallback=early_action_gate(planner,node,t,pick,reset,gain,std)
            nxt,goal=pick
            room = 6-t%6
            if nxt!=node:
                idx = env.graph["edge_lookup"][node,nxt]
                if env.edge_duration_s[idx]>room:
                    nxt=node
            if nxt==node:
                dt,dist,tag = min(2,room),0.,"stay"
                _,cov,rate = env.settle_stay(node,dt)
                observed=current
            else:
                _,cov,rate,dt,dist,tag = env.settle_move(node,nxt)
                assert tag=="native_midpoint_rt"
                observed,current = current,None
            trace.append(dict(**key,w=wave,t=t,dt=int(dt),src=int(node),dst=int(nxt),goal=int(goal),
                              input_goal=int(input_goal),cov=cov,rate=rate,m=dist,tag=tag,due=len(arrived),
                              measured_coverage=observed,eta=float(field._last_eta_eff),
                              history_weight=shadow.weight if shadow is not None and not front_guard else None,
                              early_fallback=early_fallback))
            node,t=nxt,t+int(dt)
        assert not pending
    row = e4.summarize(key,trace)
    row.update(attempts=30*users_per_batch,delivered=sum(r["due"] for r in trace))
    assert row["delivered"] == row["attempts"]-sum(len(r["dropped"]) for r in reports)
    assert len(reports)==30 and row["approx_seconds"]==0
    return row,trace,reports


def main():
    """以冻结噪声组执行消融并保存全知参考。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--physical",type=Path,required=True)
    p.add_argument("--scene",choices=("boston","cambridge"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--budgets",nargs="+",choices=tuple(BUDGETS),default=list(BUDGETS))
    p.add_argument("--seed",type=int,default=16100)
    p.add_argument("--replicas",type=int,default=4)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--methods",nargs="+",choices=METHODS+GUARDS)
    args=p.parse_args()
    global FLAT,SPACE
    FLAT,SPACE=(load_original(args.assets,args.physical) if args.scene=="boston" else load_cambridge(args.physical))
    e4.FLAT,e4.SPACE=FLAT,SPACE
    args.out.mkdir(parents=True,exist_ok=True)
    seeds=range(args.seed,args.seed+args.replicas)
    jobs=[]
    for budget in args.budgets:
        methods=args.methods or (("mixed_persist","mixed_reset") if budget=="extreme" else METHODS)
        jobs.extend(itertools.product(e4.SEQUENCES,seeds,methods,(budget,)))
    refs=[e4.oracle(seq,fixed)[0] for seq,fixed in itertools.product(e4.SEQUENCES,(False,True))]
    upper={(r["order"],r["policy"]):r["cov"] for r in refs}
    totals, matches = [],{}
    with gzip.open(args.out/"三维动作.jsonl.gz","wt",encoding="utf-8") as steps, \
         gzip.open(args.out/"三维反馈.jsonl.gz","wt",encoding="utf-8") as reports, \
         get_context("fork").Pool(args.workers) as pool:
        for row, trace, measures in pool.imap(episode,jobs):
            oracle="oracle45" if row["policy"]=="fixed45" else "oracle3"
            assert row["cov"] <= upper[row["order"],oracle] + 1e-12
            if row["policy"] not in ("fixed45","mixed_coarse"):
                index=(row["order"],row["replica"],row["budget"])
                phase1=[(x["src"],x["dst"],x["dt"],x["cov"]) for x in trace if x["w"]==0]
                assert matches.setdefault(index,phase1)==phase1
            totals.append(row)
            for f,items in ((steps,trace),(reports,measures)):
                for item in items:
                    f.write(json.dumps(item,separators=(",",":"))+"\n")
    e4.write_csv(args.out/"三维逐次账本.csv",totals)
    e4.write_csv(args.out/"全知参考.csv",refs)
    (args.out/"工况.json").write_text(json.dumps(dict(scene=args.scene,seeds=list(seeds),budgets=args.budgets,methods=args.methods),
                                               indent=2),encoding="utf-8")
    print("完成",args.scene,len(totals),flush=True)


if __name__=="__main__":
    main()
