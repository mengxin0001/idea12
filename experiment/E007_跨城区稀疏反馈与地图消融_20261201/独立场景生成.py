"""使用 Cambridge 的同坐标粗细几何构造独立三维测试，并生成原生信道。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SAMPLES = 1048576
CAP = 4194304
BATCH = 128
SCENE_NAMES = {"coarse": "geo2sigmap_scene", "fine": "geo2sigmap_truth_citygis"}


def scene_pair(source, module):
    """核对投影与经纬度范围，加载同一参考原点下的两个场景。"""
    files = {label: source / folder / "scene.xml" for label, folder in SCENE_NAMES.items()}
    roots = {label: ET.parse(path).getroot() for label, path in files.items()}
    bounds = {}
    ground = {}
    for label, root in roots.items():
        settings = {node.attrib["name"]: node.attrib["value"] for node in root.findall("default")}
        bounds[label] = {k: settings[k] for k in
                         ("scenegen_min_lat", "scenegen_max_lat", "scenegen_min_lon",
                          "scenegen_max_lon", "scenegen_UTM_zone")}
        terrain = [node for node in root.findall("shape")
                   if any("terrain" in x.attrib.get("value", "").lower() or "ground" in x.attrib.get("value", "").lower()
                          for x in node.findall("string"))]
        ground[label] = [hashlib.sha256((files[label].parent /
                        row.find("string").attrib["value"]).read_bytes()).hexdigest() for row in terrain]
    assert bounds["coarse"] == bounds["fine"]
    scenes = {}
    for label, path in files.items():
        scene = module.load_scene(str(path), merge_shapes=True)
        scene.frequency = 3.5e9
        scene.tx_array = module.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.rx_array = module.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scenes[label] = scene
    info = dict(projection_and_bounds=bounds["coarse"], terrain_sha256=ground,
                xml_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
                backend=module.mi.variant())
    return scenes, info


def component_labels(n, edges):
    """从合法双向边求飞行图的连通分量。"""
    u, v = edges.T
    matrix = csr_matrix((np.ones(len(edges) * 2), (np.r_[u, v], np.r_[v, u])), shape=(n, n))
    return connected_components(matrix, directed=False)[1]


def make_grid(module, coarse, fine):
    """建四层候选网格，两场景共同约束沿途净空。"""
    axis = np.arange(-190., 200., 20.)
    xy = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    heights = module.joint_height(coarse, fine, xy)
    levels = []
    for z in (45., 30., 60., 75.):
        select = xy[heights < z - 2.]
        levels.append(np.column_stack((select, np.full(len(select), z))))
    grid = np.concatenate(levels)
    n45 = len(levels[0])
    lookup = {tuple(x): i for i,x in enumerate(grid)}
    edges45, edges3 = [], []
    for i, (x, y, z) in enumerate(grid):
        for destination in ((x+20., y, z), (x, y+20., z), (x, y, z+15.)):
            if destination in lookup:
                j = lookup[destination]
                (edges45 if max(i,j) < n45 else edges3).append((i,j))
    edges = np.asarray(edges45 + edges3, dtype=np.int32)
    ends = grid[edges]
    frac = np.linspace(0., 1., 21)
    points = ends[:,0,None,:] + (ends[:,1,None,:] - ends[:,0,None,:]) * frac[None,:,None]
    terrain = module.joint_height(coarse, fine, points[:,:,:2].reshape(-1,2)).reshape(len(edges),len(frac))
    edges = edges[np.all(terrain < points[:,:,2]-2.,axis=1)]
    nedge45 = int(np.sum(np.max(edges,axis=1)<n45))
    labs45 = component_labels(n45,edges[:nedge45])
    labels = component_labels(len(grid),edges)
    flat = labs45 == np.argmax(np.bincount(labs45))
    space = labels == labels[np.flatnonzero(flat)[0]]
    assert flat.sum() >= 100 and space.sum() >= 4*80 and space[:n45][flat].all()
    length = np.linalg.norm(grid[edges[:,0]]-grid[edges[:,1]],axis=1)
    return grid, edges, flat, space, nedge45, np.where(length==15.,3.,2.)


def create_design(module, source, scenes, info, out):
    """只按几何和预设种子选三个用户布局，先冻结设计再计算信道。"""
    coarse, fine = scenes["coarse"], scenes["fine"]
    # 保留整幅城市作传播环境，仅在共同场景原点附近的 400m 见方布设。
    axis = np.arange(-199., 200., 2.)
    xy = np.stack(np.meshgrid(axis,axis,indexing="ij"),axis=-1).reshape(-1,2)
    hc, hf = module.heights(coarse,xy), module.heights(fine,xy)
    outside = (hc < .5) & (hf < .5)
    clearance = distance_transform_edt(outside.reshape(200,200)).ravel()*2.
    rng = np.random.default_rng(20261207)
    chosen = []
    for wave in range(3):
        layout = []
        # 分布严格横跨三个区带，每带五人，用户间隔至少 12m。
        for lo,hi in ((-200,-67),(-67,67),(67,200)):
            candidates = np.flatnonzero(outside & (clearance >= 4.) & (xy[:,0]>=lo) & (xy[:,0]<hi))
            take = []
            for idx in rng.permutation(candidates):
                point = xy[idx]
                if all(np.linalg.norm(point-p)>=12. for p in chosen):
                    chosen.append(point)
                    take.append(point)
                    if len(take)==5:
                        break
            assert len(take)==5
            layout.extend(take)
    users = np.column_stack((chosen,np.full(45,1.5))).reshape(3,15,3)
    nodes, edges, flat, space, flat_edges, duration = make_grid(module,coarse,fine)
    bounds = np.array([-200.,200.,-200.,200.,0.,75.])
    np.savez_compressed(out/"剑桥几何与用户.npz", nodes=nodes, edges=edges, flat=flat, space=space,
                        flat_edges=flat_edges, duration=duration, users=users, bounds=bounds,
                        coarse_height=hc.reshape(200,200))
    info.update(scene_root=str(source), sample_points=len(nodes)+len(edges), node_count=len(nodes),
                edge_count=len(edges), layouts=3, users_per_layout=15,
                safe_ground_fraction=float(outside.mean()), seed=20261207)
    (out/"剑桥设计记录.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    print(info,flush=True)


def trace_layout(module, scene, data, layout, label, out):
    """按同预算分批计算节点和全部边中点，每个完整布局独立落盘。"""
    nodes, edges = data["nodes"],data["edges"]
    points = np.vstack((nodes,nodes[edges].mean(axis=1)))
    users = data["users"][layout]
    rows = []
    for start in range(0,len(points),BATCH):
        rows.append(module.solve(scene,users,points[start:start+BATCH],samples=SAMPLES,chunk=5,cap=CAP))
    gain, los, no_path = [np.concatenate([row[k] for row in rows],axis=1) for k in range(3)]
    assert gain.shape == (15,len(points)) and np.isfinite(gain).all()
    target = out/f"剑桥信道_{label}_{layout}.npz"
    with target.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,xyz=points,users=users,gain_db=gain,los=los,no_path=no_path,
                            samples=SAMPLES,capacity=CAP,batch=BATCH)
    target.with_suffix(".tmp").replace(target)
    print("完成",label,layout,len(points),flush=True)


def main():
    """先登记剑桥几何和用户，之后按需独立生成各套矩阵。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--geometry-only",action="store_true")
    args=p.parse_args()
    sys.path.insert(0,str((Path.cwd()/"scripts"/"e003").resolve()))
    os.environ["E003_GPU"]="1"
    import generate_assets as module
    args.out.mkdir(parents=True,exist_ok=True)
    scenes, info = scene_pair(args.source,module)
    assert info["backend"].startswith("cuda_")
    design = args.out/"剑桥几何与用户.npz"
    if not design.is_file():
        create_design(module,args.source,scenes,info,args.out)
    else:
        manifest=json.loads((args.out/"剑桥设计记录.json").read_text(encoding="utf-8"))
        assert manifest["xml_sha256"]==info["xml_sha256"]
    if not args.geometry_only:
        with np.load(design) as data:
            for label, scene in scenes.items():
                for layout in range(3):
                    target=args.out/f"剑桥信道_{label}_{layout}.npz"
                    if target.exists():
                        with np.load(target) as accepted:
                            assert int(accepted["samples"])==SAMPLES and np.array_equal(accepted["users"],data["users"][layout])
                        continue
                    trace_layout(module,scene,data,layout,label,args.out)


if __name__=="__main__":
    main()
