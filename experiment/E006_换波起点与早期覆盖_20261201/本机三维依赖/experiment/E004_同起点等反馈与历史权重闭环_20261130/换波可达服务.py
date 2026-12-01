"""从在线策略的实际换波机位出发，求前10秒及完整60秒的最高可达覆盖。"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from 公平闭环 import write_csv
from 核对与汇总 import records, physics, key


def best_prefix(physical, horizon, allowed):
    """已知当前波精图，按项目时钟反向规划；窗口末尾可按实际重叠时长计入在途服务。"""
    gain,_,node_rate,mid_rate,edges,xyz=physical
    stay=(node_rate>=5.).mean(axis=0)
    groups=defaultdict(list)
    for (u,v),idx in edges.items():
        if not (allowed[u] and allowed[v]):
            continue
        dur=2 if xyz[u,2]==xyz[v,2] else 3
        cov=float((mid_rate[:,idx]>=5.).mean()) if idx<mid_rate.shape[1] else (stay[u]+stay[v])/2
        groups[dur].extend([(u,v,cov),(v,u,cov)])
    edges_by_dur=[(d,np.asarray(s,int),np.asarray(v,int),np.asarray(c)) for d,entries in groups.items()
                  for s,v,c in [zip(*entries)]]
    value=np.zeros((horizon+1, len(stay)))
    for t in reversed(range(horizon)):
        room=6-t%6
        h=min(2,room,horizon-t)
        value[t]=h*stay+value[t+h]
        for dur,src,dst,c in edges_by_dur:
            if dur<=room:
                step=min(dur,horizon-t)
                np.maximum.at(value[t],src,c*step+value[t+step,dst])
    return value[0]/horizon


def main():
    """在两组换波复验中固定每条轨迹的真实出发点，离线比较不同观测窗口。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    data=physics(args.assets)
    with np.load(args.assets/"data/e003/grid_3d.npz") as g, np.load(args.assets/"data/e003/hotspots_45m.npz") as hot:
        masks={str(i):g["planning_mask_3d"] for i in range(3)}
        masks.update({str(i):hot["planning_mask"] for i in (3,4,5)})
    bounds={(layout,h):best_prefix(d,h,masks[layout]) for layout,d in data.items() for h in (10,60)}
    out=[]
    for suite in ("新噪声三维","冻结热点45米"):
        groups=defaultdict(list)
        for r in records(args.out/suite/"动作逐拍.jsonl.gz"):
            if r["policy"]=="mixed_persist" or r["policy"]=="persist3":
                groups[key(r)].append(r)
        for (order,replica,policy),trace in groups.items():
            for w in (1,2):
                seg=[r for r in trace if w*60<=r["t"]<(w+1)*60]
                start=seg[0]["src"]
                for h in (10,60):
                    real=sum(max(0,min(r["t"]+r["dt"],w*60+h)-r["t"])*r["cov"] for r in seg)/h
                    best=float(bounds[order[w],h][start])
                    assert best>=real-1e-12
                    out.append(dict(suite=suite,order=order,replica=replica,policy=policy,w=w,layout=order[w],
                                    horizon=h,start=start,actual=real,upper=best,gap=best-real))
    write_csv(args.out/"换波同机位可达服务.csv",out)


if __name__=="__main__":
    main()
