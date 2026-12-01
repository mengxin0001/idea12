"""将三种地图放回同一条重置策略轨迹，只使用已送达的原始报告，评估未测点。"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

from e003_env_and_oracles import MeasurementReport, load_e003_3d_envs
from e003_policies_and_runner import evaluate_map_metrics
from e003_world_ckm import WorldFieldCKM
from 公平闭环 import SmoothField, write_csv


def batch_reports(batch, env):
    """以冻结几何恢复每份报告的坐标和用户标识，保留实测删失标志。"""
    node=batch["node"]
    return [MeasurementReport(batch["t"],batch["delivery"],batch["w"],env.layout_id,node,
                tuple(env.abs_grid_xyz[node]),u,tuple(env.gt_xyz[u]),db,
                u in batch["censored"],False) for u,db in enumerate(batch["db"])]


def replay(group, envs, order, replica):
    """冻结历史和目标报告，比较相同未测候选点上的排序、误差与选址损失。"""
    models={"reset3":WorldFieldCKM(mode="VoxelSpatial_Reset",eta_base=.45),
            "persist3":WorldFieldCKM(mode="VoxelSpatial_Persist",eta_base=.45),
            "smooth3":SmoothField(mode="VoxelSpatial_Persist",eta_base=.45)}
    rows=[]
    for w,layout in enumerate(order):
        env=envs[f"seed_{layout}_3d"]
        for model in models.values():
            model.start_wave(w,env.public_view())
        pending=[b for b in group if b["w"]==w]
        for sec in (0,2,10,20,40,58):
            available=[b for b in pending if b["delivery"]<=60*w+sec]
            pending=[b for b in pending if b["delivery"]>60*w+sec]
            reports=[r for b in available for r in batch_reports(b,env)]
            for name,model in models.items():
                if reports:
                    model.ingest_reports(reports)
                pred,_=model.predict()
                mask=env.planning_mask & (model.node_report_count==0)
                metrics=evaluate_map_metrics(env,pred,eval_mask=mask)
                rows.append(dict(order=order,replica=replica,w=w,layout=layout,t=sec,model=name,
                                 unmeasured=int(mask.sum()),eta=float(model._last_eta_eff),**metrics))
        assert not pending
    return rows


def main():
    """读取闭环实际采样账本并保存逐配对、逐波、逐时刻诊断。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    groups=defaultdict(list)
    with gzip.open(args.out/"测量逐批.jsonl.gz","rt") as f:
        for line in f:
            b=json.loads(line)
            if b["policy"]=="reset3":
                groups[b["order"],b["replica"]].append(b)
    envs=load_e003_3d_envs(str(args.assets))
    rows=[]
    for (order,replica),samples in groups.items():
        assert len(samples)==30
        rows.extend(replay(samples,envs,order,replica))
    write_csv(args.out/"同轨迹未测点诊断.csv",rows)
    print("同轨迹快照",len(rows))


if __name__=="__main__":
    main()
