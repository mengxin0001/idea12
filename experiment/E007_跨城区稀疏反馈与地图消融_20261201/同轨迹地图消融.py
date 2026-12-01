"""沿相同已执行轨迹回放反馈，只切换历史地图或其中均值、不确定性。"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from e003_env_and_oracles import MeasurementReport, TARGET_RATE_MBPS, user_rates_mbps
from e003_policies_and_runner import REQ_GAIN_5MBPS_DB
from e003_world_ckm import WorldFieldCKM
from 公平闭环 import write_csv
from 核对与汇总 import records
from 三维稀疏闭环 import load_original, load_cambridge
from 沿途服务 import RoutePlanner

TRAJECTORIES = ("mixed_reset","mixed_persist")
BUDGETS = ("dense","drop")


class DiagnosticTruth:
    """封装离线节点真值和同动作约束的理想有限窗覆盖。"""

    def __init__(self, env):
        """取精图的节点与原生边中点供离线评估。"""
        self.env = env
        self.valid = env.planning_mask
        self.site = (env._fine_node_rates >= TARGET_RATE_MBPS).mean(axis=0)
        self.gain = np.maximum(env._fine_gain_db[:,self.valid],-140.)
        self.covered = env._fine_node_rates[:,self.valid]>=TARGET_RATE_MBPS
        self.edge = (env._fine_edge_mid_rates>=TARGET_RATE_MBPS).mean(axis=0)
        allowed = self.valid[env.flyable_edges].all(axis=1)
        edges = env.flyable_edges[allowed]
        self.source = np.r_[edges[:,0],edges[:,1]]
        self.target = np.r_[edges[:,1],edges[:,0]]
        self.duration = np.tile(env.edge_duration_s[allowed].astype(int),2)
        self.reward = np.tile(self.edge[allowed],2)
        self.cache = {}

    def future(self, start, horizon=18):
        """动态规划用同一停靠时钟估计首动作后的最优覆盖，真值不传给预测控制器。"""
        if start not in self.cache:
            end = start + horizon
            values = np.zeros((horizon+1,self.env.G))
            for t in reversed(range(start,end)):
                room=min(6-t%6,end-t)
                hold=min(2,room)
                i=t-start
                values[i]=hold*self.site+values[i+hold]
                for d in (2,3):
                    if d<=room:
                        valid=self.duration==d
                        np.maximum.at(values[i],self.source[valid],
                                      d*self.reward[valid]+values[i+d,self.target[valid]])
            self.cache[start]=values
        return self.cache[start]

    def score(self, gain, action, node, tick):
        """输出信道误差、阈值概率误差和同轨迹首动作的理想后缀损失。"""
        predictions=gain[:,self.valid]
        mae=float(np.abs(np.maximum(predictions,-140.)-self.gain).mean())
        brier=float(np.square(ndtr((predictions-REQ_GAIN_5MBPS_DB)/4.)-self.covered).mean())
        room=6-tick%6
        value=self.future(tick%60)
        if action!=node:
            edge=self.env.graph["edge_lookup"][node,action]
            d=int(self.env.edge_duration_s[edge])
            if d<=room:
                realized=d*self.edge[edge]+value[d,action]
                return mae,brier,float((value[0,node]-realized)/18)
        d=min(2,room)
        realized=d*self.site[node]+value[d,node]
        return mae,brier,float((value[0,node]-realized)/18)


def parse_batch(batch, env):
    """从原始反馈账本恢复测量，只生成确实送达的报告。"""
    return [MeasurementReport(sample_time_s=batch["t"],deliver_time_s=batch["delivery"],
               wave_id=batch["w"],layout_id=env.layout_id,uav_node=batch["node"],
               uav_xyz=tuple(env.abs_grid_xyz[batch["node"]]),user_id=user,user_xyz=tuple(env.gt_xyz[user]),
               meas_db=db,is_censored=user in batch["censored"],is_dropped=False)
            for user,db in zip(batch["users"],batch["db"]) if db is not None]


def replay(actions, feedback, envs, truths, run):
    """回放两个地图于完全相同的观测，并在评估时单独互换均值或尺度。"""
    r=WorldFieldCKM(mode="VoxelSpatial_Reset",eta_base=.45)
    p=WorldFieldCKM(mode="VoxelSpatial_Persist",eta_base=.45)
    rows=[]
    for wave in range(3):
        env=envs[f"seed_{run[0][wave]}_3d"]
        truth=truths[env.layout_id]
        view=env.public_view()
        r.start_wave(wave,view)
        p.start_wave(wave,view)
        upcoming=iter(x for x in feedback if x["w"]==wave)
        following=next(upcoming,None)
        planner=RoutePlanner(view,env.graph,env.coarse_edge_mid_gain_db)
        for item in (x for x in actions if x["w"]==wave):
            t=item["t"]
            while following is not None and following["delivery"]<=t:
                got=parse_batch(following,env)
                r.ingest_reports(got)
                p.ingest_reports(got)
                following=next(upcoming,None)
            if wave==0 or t%60 not in (0,12,24):
                continue
            assert np.array_equal(r.node_report_count,p.node_report_count)
            node=item["src"]
            mu_r,std_r=r.predict()
            mu_p,std_p=p.predict()
            for name,gain,scale in (("reset",mu_r,std_r),("persist",mu_p,std_p),
                                    ("history_mean",mu_p,std_r),("history_uncertainty",mu_r,std_p)):
                nxt,goal=planner.select(node,t,wave,gain,scale,r.node_report_count,
                                       item["measured_coverage"],item["input_goal"],6,60)
                mae,brier,loss=truth.score(gain,nxt,node,t)
                rows.append(dict(order=run[0],replica=run[1],budget=run[2],trajectory=run[3],w=wave,
                                 offset=t%60,forecast=name,mae_db=mae,brier=brier,first_action_loss=loss,
                                 node=node,action=nxt,goal=goal))
            corresponding=next(z for z in rows[-4:] if z["forecast"]==("persist" if run[3]=="mixed_persist" else "reset"))
            # 快照都恰好在采样时钟上，任一边都可完整起飞，因而可逐拍对回原动作。
            assert corresponding["action"]==item["dst"]
        assert following is None
    return rows


def main():
    """对密集与4条20%丢包工况，分别用清空和持久策略的原轨迹回放。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--physical",type=Path,required=True)
    p.add_argument("--scene",choices=("boston","cambridge"),required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    _,envs=load_original(args.assets,args.physical) if args.scene=="boston" else load_cambridge(args.physical)
    truths={env.layout_id:DiagnosticTruth(env) for env in envs.values()}
    data=defaultdict(list)
    raw=defaultdict(list)
    for file,table in (("三维动作.jsonl.gz",data),("三维反馈.jsonl.gz",raw)):
        for item in records(args.out/file):
            if item["policy"] in TRAJECTORIES and item["budget"] in BUDGETS:
                run=(item["order"],item["replica"],item["budget"],item["policy"])
                table[run].append(item)
    found=[]
    for run,items in data.items():
        found.extend(replay(items,raw[run],envs,truths,run))
    assert len(found)==len(data)*24
    write_csv(args.out/"同轨迹地图消融.csv",found)
    print("地图回放",args.scene,len(found),flush=True)


if __name__=="__main__":
    main()
