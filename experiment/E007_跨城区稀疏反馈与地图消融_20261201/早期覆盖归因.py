"""区分换波起点变化和当前波策略造成的前十秒覆盖差。"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from 公平闭环 import write_csv
from 核对与汇总 import records
from 同轨迹地图消融 import DiagnosticTruth
from 三维稀疏闭环 import load_original,load_cambridge


def best_prefix(truth):
    """原生边中点下求前10秒可达覆盖，允许边在评价窗结束后按合法时长完成。"""
    nodes=len(truth.site)
    value=np.zeros((11,nodes))
    for tick in reversed(range(10)):
        room=6-tick%6
        wait=min(2,room,10-tick)
        value[tick]=wait*truth.site+value[tick+wait]
        for d in (2,3):
            if d<=room:
                take=truth.duration==d
                interval=min(d,10-tick)
                np.maximum.at(value[tick],truth.source[take],
                               interval*truth.reward[take]+value[tick+interval,truth.target[take]])
    return value[0]/10.


def compare(folder, bounds):
    """以同噪声和同顺序配对，将总差精确分解为起点和动作两项。"""
    early=defaultdict(list)
    for a in records(folder/"三维动作.jsonl.gz"):
        if a["policy"] in ("mixed_persist","mixed_reset") and a["w"]>0 and a["t"]%60<10:
            index=(a["order"],a["replica"],a["budget"],a["w"],a["policy"])
            early[index].append(a)
    result=[]
    for order,seed,budget,w,mode in early:
        if mode!="mixed_persist":
            continue
        reset=early[order,seed,budget,w,"mixed_reset"]
        persist=early[order,seed,budget,w,"mixed_persist"]
        old,new=[sum(a["cov"]*min(a["dt"],10-a["t"]%60) for a in trace)/10 for trace in (reset,persist)]
        x,y=reset[0]["src"],persist[0]["src"]
        ub0,ub1=bounds[f"seed_{order[w]}_3d"][[x,y]]
        assert old<=ub0+1e-12 and new<=ub1+1e-12
        result.append(dict(order=order,replica=seed,budget=budget,w=w+1,start_reset=x,start_persist=y,
                           obs_reset=old,obs_persist=new,upper_reset=ub0,upper_persist=ub1,
                           start_effect=ub1-ub0,action_effect=(ub0-old)-(ub1-new)))
    write_csv(folder/"前十秒覆盖归因.csv",result)


def main():
    """分城区复算四个反馈预算的早期服务归因。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--physical",type=Path,required=True)
    p.add_argument("--scene",choices=("boston","cambridge"),required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    _,space=load_original(args.assets,args.physical) if args.scene=="boston" else load_cambridge(args.physical)
    compare(args.out,{k:best_prefix(DiagnosticTruth(v)) for k,v in space.items()})


if __name__=="__main__":main()
