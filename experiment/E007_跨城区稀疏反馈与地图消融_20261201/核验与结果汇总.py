"""独立复算动作、反馈及时钟，并按布局顺序报告配对增益。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from 公平闭环 import write_csv
from 核对与汇总 import records, read_rows
from 三维稀疏闭环 import BUDGETS, load_original,load_cambridge


def identity(row):
    """整次运行的唯一索引，用于固定反馈预算的策略配对。"""
    return row["order"], int(row["replica"]), row["budget"], row["policy"]


def rates(db):
    """直接用共同总带宽、功率和固定15用户均分计算速率。"""
    noise=-174.0+10*np.log10(20e6)+7
    return (20/15)*np.log2(1+10**(np.clip(23+db.astype(float)-noise,-120,120)/10))


def inspect_trace(action, reports, row, flat, space):
    """重新结算每条边与节点、采样值、截断状态与送达节点。"""
    order,seed,budget,policy=identity(row)
    envs=[(flat[f"seed_{i}"] if policy=="fixed45" else space[f"seed_{i}_3d"]) for i in order]
    pilot=flat[f"seed_{order[0]}"].coarse_optimal_node()
    width,drop=BUDGETS[budget]
    elapsed,previous=0,pilot
    totals=np.zeros(3)
    arrival={}
    observed=0
    for a in action:
        tick,source,target,dt=a["t"],a["src"],a["dst"],a["dt"]
        env=envs[tick//60]
        assert tick==elapsed and source==previous and dt<=6-tick%6 and a["w"]==tick//60
        observed+=a["due"]
        if tick%6==0:
            packet=reports[tick//6]
            selected=((tick%60//6)*width+np.arange(width))%15
            assert packet["t"]==tick and packet["node"]==source and packet["delivery"]==tick+2
            assert packet["users"]==selected.tolist() and len(packet["db"])==width
            noise=2*np.random.default_rng(np.random.SeedSequence([seed,tick,0])).standard_normal(15)
            loss=np.random.default_rng(np.random.SeedSequence([seed,tick,1])).random(15)
            missed,censored=[],[]
            for user,sample in zip(selected,packet["db"]):
                if loss[user]<drop:
                    assert sample is None
                    missed.append(user)
                    continue
                value=env._fine_gain_db[user,source]+noise[user]
                if env._fine_no_path_mask[user,source] or value < -130.:
                    censored.append(user)
                    value=-130.
                assert abs(sample-value)<=1e-12
            assert packet["dropped"]==missed and packet["censored"]==censored
            arrival[tick+2]=width-len(missed)
        due=[t for t in arrival if t<=tick]
        assert a["due"]==sum(arrival.pop(t) for t in due)
        if source==target:
            channel=env._fine_gain_db[:,source]
            assert dt==min(2,6-tick%6) and a["tag"]=="stay"
        else:
            e=env.graph["edge_lookup"][source,target]
            channel=env._fine_edge_mid_gain_db[:,e]
            assert dt==env.edge_duration_s[e] and a["tag"]=="native_midpoint_rt"
        vec=rates(channel)
        quality=np.mean(vec>=5.)
        mean=vec.mean()
        length=np.linalg.norm(env.abs_grid_xyz[source]-env.abs_grid_xyz[target])
        assert abs(quality-a["cov"])<=1e-12 and abs(mean-a["rate"])<=1e-10 and abs(length-a["m"])<=1e-12
        totals+=np.array([dt*quality,dt*mean,length])
        previous,elapsed=target,elapsed+dt
    assert not arrival and elapsed==180 and len(reports)==30
    assert int(row["attempts"])==30*width and int(row["delivered"])==observed
    assert np.allclose(totals,np.array([180*float(row["cov"]),180*float(row["rate"]),float(row["travel"])]),
                       atol=1e-9,rtol=0.)
    return observed


def verify(folder, flat, space):
    """读取闭环账本并确认报告预算、首波及原生中点结算。"""
    action,measure=defaultdict(list),defaultdict(list)
    for file,target in (("三维动作.jsonl.gz",action),("三维反馈.jsonl.gz",measure)):
        for row in records(folder/file):
            target[identity(row)].append(row)
    ledger=read_rows(folder/"三维逐次账本.csv")
    assert len(ledger)==len(action)==len(measure)
    count=0
    wave1={}
    for row in ledger:
        run=identity(row)
        trace=action[run]
        if run[-1] not in ("fixed45","mixed_coarse"):
            sig=[(t["src"],t["dst"],t["dt"]) for t in trace if t["w"]==0]
            assert wave1.setdefault(run[:3],sig)==sig
        count+=inspect_trace(trace,measure[run],row,flat,space)
    return ledger,dict(runs=len(ledger),actions=sum(map(len,action.values())),
                       attempts=sum(int(x["attempts"]) for x in ledger),received=count)


def score_pair(a,b,field):
    """同种子同顺序求差，再按六顺序组给描述区间。"""
    assert a.keys()==b.keys()
    group=defaultdict(list)
    scale=1 if field in ("rate","travel","delivered") else 100
    for k in a:
        group[k[0]].append(scale*(float(a[k][field])-float(b[k][field])))
    all=np.concatenate(list(group.values()))
    means=np.array([np.mean(x) for x in group.values()])
    half=student.ppf(.975,len(means)-1)*means.std(ddof=1)/np.sqrt(len(means))
    m=float(all.mean())
    return dict(delta=m,lo=m-half,hi=m+half,wins=int(np.sum(all>1e-10)),
                ties=int(np.sum(np.abs(all)<=1e-10)),losses=int(np.sum(all < -1e-10)))


def summarize(ledger, folder):
    """聚合覆盖、最后两波早期覆盖与里程，输出关键消融及交互项。"""
    fields=("cov","w1","w23","p10","rate","travel","delivered")
    results,comparisons=[],[]
    budget_methods=defaultdict(dict)
    for row in ledger:
        order,seed,budget,method=identity(row)
        budget_methods[budget].setdefault(method,{})[order,seed]=row
    for budget,methods in budget_methods.items():
        for name,m in methods.items():
            results.append(dict(budget=budget,policy=name,runs=len(m),
                 **{k:float(np.mean([float(r[k]) for r in m.values()])) for k in fields}))
        for a,b in (("mixed_persist","mixed_reset"),("persist3","reset3"),
                    ("mixed_persist","persist3"),("mixed_reset","reset3"),
                    ("mixed_persist","mixed_coarse"),("mixed_persist","fixed45"),
                    ("mixed_guard80","mixed_persist"),("mixed_blend80","mixed_persist"),
                    ("mixed_guard80","mixed_blend80"),("mixed_front_guard","mixed_persist")):
            if a not in methods or b not in methods:
                continue
            for k in fields:
                comparisons.append(dict(budget=budget,policy=a,reference=b,metric=k,
                                        **score_pair(methods[a],methods[b],k)))
        if "persist3" in methods:
            matched={k:{"cov":float(v["cov"])-float(methods["mixed_reset"][k]["cov"])}
                      for k,v in methods["mixed_persist"].items()}
            legacy={k:{"cov":float(v["cov"])-float(methods["reset3"][k]["cov"])}
                    for k,v in methods["persist3"].items()}
            comparisons.append(dict(budget=budget,policy="history_by_controller",reference="interaction",
                                    metric="cov",**score_pair(matched,legacy,"cov")))
    write_csv(folder/"结果总表.csv",results)
    write_csv(folder/"配对增益.csv",comparisons)


def main():
    """在一个城区上运行核验与固定历史汇总。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--physical",type=Path,required=True)
    p.add_argument("--scene",choices=("boston","cambridge"),required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    flat,space=load_original(args.assets,args.physical) if args.scene=="boston" else load_cambridge(args.physical)
    ledger,receipt=verify(args.out,flat,space)
    summarize(ledger,args.out)
    (args.out/"核验回执.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(args.scene,receipt,flush=True)


if __name__=="__main__":main()
