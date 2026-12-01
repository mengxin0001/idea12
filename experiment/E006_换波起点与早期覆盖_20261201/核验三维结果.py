"""独立校验新三维物理矩阵、在线账本与配对显著性口径。"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np

from 公平闭环 import write_csv
from 核对与汇总 import check, paired, rates, read_rows, records


def load_raw(assets, physical):
    """校验全部精粗矩阵的坐标顺序、形状、版本、数值及路径标志。"""
    data = {}
    fingerprints = []
    with np.load(assets/"data/e003/grid_3d.npz") as grid:
        nodes, edges = grid["abs_grid_xyz"], grid["flyable_edges_3d"]
        positions = np.vstack((nodes,nodes[edges].mean(axis=1)))
        for i in range(3):
            for label in ("coarse", "fine"):
                path = physical/f"四高度增强信道_{label}_{i}.npz"
                with np.load(path) as a:
                    gain, missing = a["gain_db"], a["no_path"]
                    assert np.array_equal(a["xyz"],positions) and np.array_equal(a["users"],grid["gt_xyz"][i])
                    assert gain.shape == missing.shape == a["los"].shape == (15,len(positions))
                    assert np.isfinite(gain).all() and (gain[missing] <= -179.99).all()
                    assert int(a["samples"]) == 1048576 and int(a["capacity"]) == 4194304 and int(a["batch"]) == 128
                    if label == "fine":
                        nc = len(nodes)
                        data[str(i)] = (gain[:,:nc].astype(float),missing[:,:nc],rates(gain[:,:nc]),rates(gain[:,nc:]),
                                       {tuple(sorted(e)):idx for idx,e in enumerate(edges)},nodes)
                    fingerprints.append(dict(asset=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                             links=gain.size, missing=int(missing.sum())))
    return data, fingerprints


def audit_replay(directory, data):
    """复算每拍服务与测量，检查三维持久化消融第一波完全相同。"""
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)
        for target, source in (("动作逐拍.jsonl.gz","原生三维动作.jsonl.gz"),("测量逐批.jsonl.gz","原生三维测量.jsonl.gz"),
                               ("闭环逐次账本.csv","原生三维闭环.csv")):
            (path/target).symlink_to((directory/source).resolve())
        (path/"全知逐序列账本.csv").write_text("order,replica,policy\n",encoding="utf-8")
        result=check(path,data)
    every = {}
    for item in records(directory/"原生三维动作.jsonl.gz"):
        if item["policy"] in ("persist3","reset3","mixed_persist","mixed_reset") and item["t"] < 60:
            k = (item["order"],item["replica"],item["t"])
            action = (item["src"],item["dst"],item["dt"],item["cov"],item["due"])
            assert every.setdefault(k,action) == action
    return result


def main():
    """保存新资产指纹、逐拍核验和按顺序分组的配对统计。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--physical",type=Path,required=True)
    p.add_argument("--replay",type=Path,required=True)
    args=p.parse_args()
    data,fingerprints=load_raw(args.assets,args.physical)
    validation=audit_replay(args.replay,data)
    entries=read_rows(args.replay/"原生三维闭环.csv")
    references=read_rows(args.replay/"原生三维全知.csv")
    pairs={}
    for new, old in (("mixed_persist","mixed_reset"),("persist3","reset3"),
                     ("persist3","fixed45"),("mixed_persist","persist3")):
        pairs[f"{new}-{old}"]=paired(entries,new,old)
    mean_rows=[]
    for tag in sorted({r["policy"] for r in entries+references}):
        subset=[r for r in entries+references if r["policy"]==tag]
        mean_rows.append(dict(policy=tag,runs=len(subset),**{
            k:float(np.mean([float(r[k]) for r in subset])) for k in ("cov","w1","w23","p10","rate","travel")}))
    write_csv(args.replay/"原生三维结果总表.csv",mean_rows)
    (args.replay/"原生三维配对与核验.json").write_text(
        json.dumps(dict(files=fingerprints,audit=validation,pairs=pairs),ensure_ascii=False,indent=2),encoding="utf-8")
    print(validation)


if __name__=="__main__":
    main()
