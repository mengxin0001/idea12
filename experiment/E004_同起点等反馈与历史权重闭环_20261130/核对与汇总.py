"""从原始信道与逐拍账本独立核验服务、报告、起点和配对，并导出主表。"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
from 公平闭环 import write_csv

SUITES=(".", "沿途对照", "新噪声三维", "冻结热点45米")
PAIRS=[
    [("persist3","reset3"),("persist3","fixed45"),("smooth3","persist3"),("persist3","reactive3")],
    [("mid_persist","mid_reset"),("mid_persist","route_persist"),("mid_persist","persist3"),
     ("route_persist","persist3"),("mid_fixed45","fixed45")],
    [("mixed_persist","persist3"),("mixed_persist","mixed_reset"),("persist3","reset3"),("mid_persist","persist3")],
    [("mixed_persist","persist3"),("mixed_persist","mixed_reset"),("persist3","reset3"),("mid_persist","persist3")],
]


def read_rows(path):
    """按原样读取顺序编号，保留首位零。"""
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def records(path):
    """逐条解压原始证据，控制读入内存。"""
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def rates(gain):
    """直接按全带宽和功率计算等分带宽的速率，单位为兆比特每秒。"""
    noise=-174+10*np.log10(20e6)+7
    return (20/15)*np.log2(1+10**(np.clip(23+gain.astype(float)-noise,-120,120)/10))


def physics(assets):
    """从冻结数组建立节点、原生中点和边索引，独立于闭环执行器。"""
    data=assets/"data/e003"
    with np.load(data/"grid_3d.npz") as g, np.load(data/"edge_mid_45m.npz") as m, np.load(data/"hotspots_45m.npz") as h:
        result={}
        for s in range(6):
            old=s<3
            a=g if old else h
            i=s if old else list(h["seed_ids"]).index(s)
            mid=m if old else h
            edges=a["flyable_edges_3d" if old else "flyable_edges"]
            gain=a["fine_gain_db"][i].astype(float)
            xyz=a["abs_grid_xyz"]
            result[str(s)]=(gain,a["fine_no_path_mask"][i],rates(gain),rates(mid["fine_edge_mid_gain_db"][i]),
                            {tuple(sorted(map(int,e))):k for k,e in enumerate(edges)},xyz)
    return result


def key(row):
    """用三个字段定位唯一的策略、布局顺序和噪声重复。"""
    return (row["order"],int(row["replica"]),row["policy"])


def check(suite, physical):
    """重算每拍覆盖、距离、原始报告、送达时序和全知参考轨迹。"""
    traces=defaultdict(list)
    for row in records(suite/"动作逐拍.jsonl.gz"):
        traces[key(row)].append(row)
    maps=defaultdict(list)
    for row in records(suite/"测量逐批.jsonl.gz"):
        maps[key(row)].append(row)
    ledgers=read_rows(suite/"闭环逐次账本.csv")+read_rows(suite/"全知逐序列账本.csv")
    assert len(traces)==len(ledgers)==len({key(r) for r in ledgers})
    starts=defaultdict(set)
    for row in ledgers:
        order,replica,policy=k=key(row)
        trace=traces[k]
        start=trace[0]["src"]
        starts[order].add(start)
        prev=start
        seconds=distance=coverage=rate_sum=0.
        at={}
        for r in trace:
            t,dt,u,v=r["t"],r["dt"],r["src"],r["dst"]
            gain,no_path,node_rate,mid_rate,edges,xyz=physical[order[t//60]]
            assert t==seconds and prev==u and dt<=6-t%6
            assert xyz[start,2]==45
            if t%6==0:
                at[t]=u
            if u==v:
                vec=node_rate[:,u]
                cov=np.mean(vec>=5)
                assert dt==min(2,6-t%6) and r["tag"]=="stay"
            else:
                e=edges[tuple(sorted((u,v)))]
                assert dt==(3 if xyz[u,2]!=xyz[v,2] else 2)
                if e<mid_rate.shape[1]:
                    vec=mid_rate[:,e];cov=np.mean(vec>=5)
                    assert r["tag"]=="native_midpoint_rt"
                else:
                    vec=(node_rate[:,u]+node_rate[:,v])/2
                    cov=(np.mean(node_rate[:,u]>=5)+np.mean(node_rate[:,v]>=5))/2
                    assert r["tag"]=="endpoint_rate_avg_approx"
            assert abs(cov-r["cov"])<1e-12 and abs(vec.mean()-r["rate"])<1e-10
            coverage+=cov*dt;rate_sum+=vec.mean()*dt
            distance+=np.linalg.norm(xyz[u]-xyz[v])
            prev=v;seconds+=dt
        assert seconds==180 and abs(distance-float(row["travel"]))<1e-9
        assert abs(coverage/180-float(row["cov"]))<1e-12 and abs(rate_sum/180-float(row["rate"]))<1e-10
        if policy.startswith("oracle"):
            continue
        batches=maps[k]
        assert [b["t"] for b in batches]==list(range(0,180,6))
        decisions=np.array([r["t"] for r in trace])
        arrivals=np.zeros(len(decisions),int)
        for b in batches:
            t=b["t"]; u=at[t]
            assert u==b["node"] and b["w"]==t//60 and b["delivery"]==t+2
            gain,no_path,*_=physical[order[t//60]]
            noise=np.random.default_rng(np.random.SeedSequence([9100+replica,t])).normal(0.,2.,15)
            y=gain[:,u]+noise
            censored=no_path[:,u] | (y < -130.)
            assert np.flatnonzero(censored).tolist()==b["censored"]
            assert np.allclose(np.where(censored,-130.,y),b["db"],rtol=0,atol=1e-12)
            arrivals[np.searchsorted(decisions,t+2)]+=15
        assert np.array_equal(arrivals,[r["due"] for r in trace])
    assert all(len(v)==1 for v in starts.values())
    return {"closed_loops":len(maps),"actions_including_oracle":sum(map(len,traces.values())),
            "reports":15*sum(map(len,maps.values()))}


def paired(rows, a, b):
    """在相同顺序、相同噪声下计算差值，再以六个顺序均值求描述性区间。"""
    x={(r["order"],r["replica"]):r for r in rows if r["policy"]==a}
    y={(r["order"],r["replica"]):r for r in rows if r["policy"]==b}
    assert x.keys()==y.keys() and len(x)==18
    out={}
    for metric,scale in (("cov",100),("w23",100),("p10",100),("travel",1)):
        diff={k:(float(x[k][metric])-float(y[k][metric]))*scale for k in sorted(x)}
        groups=[np.mean([n for (s,_),n in diff.items() if s==order]) for order in sorted({k[0] for k in x})]
        vals=np.array(list(diff.values()))
        delta=student_t.ppf(.975,5)*np.std(groups,ddof=1)/np.sqrt(6)
        out.update({metric:float(np.mean(vals)),metric+"_lo":float(np.mean(groups)-delta),
                    metric+"_hi":float(np.mean(groups)+delta),metric+"_seq":list(map(float,groups)),
                    metric+"_wtl":[int((vals>1e-10).sum()),int((np.abs(vals)<=1e-10).sum()),int((vals < -1e-10).sum())]})
    return out


def main():
    """汇总四个数据集，区分开发、同城新噪声和固定高度的新布局复验。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    means=[]; pairs={}; validations={}
    truth=physics(args.assets)
    base=[]
    for idx,name in enumerate(SUITES):
        path=args.out/name
        validations[name]=check(path,truth)
        rows=read_rows(path/"闭环逐次账本.csv")
        oracle=read_rows(path/"全知逐序列账本.csv")
        for policy in sorted({r["policy"] for r in rows+oracle}):
            sel=[r for r in rows+oracle if r["policy"]==policy]
            means.append(dict(suite=name,policy=policy,n=len(sel),**{
                m:float(np.mean([float(r[m]) for r in sel])) for m in ("cov","w1","w23","p10","rate","travel","approx_seconds")}))
        lookup=rows+base if idx==1 else rows
        pairs[name]={f"{a}-{b}":paired(lookup,a,b) for a,b in PAIRS[idx]}
        if idx==0:
            base=rows
    write_csv(args.out/"结果总表.csv",means)
    (args.out/"配对差与核验.json").write_text(json.dumps(dict(pairs=pairs,checks=validations),ensure_ascii=False,indent=2),encoding="utf-8")
    print(validations)


if __name__=="__main__":
    main()
