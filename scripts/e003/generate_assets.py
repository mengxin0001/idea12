"""E003: 原生RT双端资产，E001/E002只读；CPU默认，可显式选择GPU。"""
import os, argparse, json, hashlib, time
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import mitsuba as mi
if os.getenv('E003_GPU')!='1': mi.set_variant('llvm_ad_mono_polarized')
from sionna.rt import load_scene, PlanarArray, PathSolver, Transmitter, Receiver
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/e001'; OUT=ROOT/'data/e003'
FLOOR=-180.; SAMPLES=65536

def scene_of(label):
    """加载本项目内冻结的米制几何，保持E001传播设置。"""
    s=load_scene(str(BASE/'geometry'/label/'scene.xml'),merge_shapes=False)
    s.frequency=3.5e9
    s.tx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    s.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    return s

def heights(s,xy):
    """垂直几何射线最高表面，单位米。"""
    xy=np.asarray(xy).reshape(-1,2)
    ray=mi.Ray3f(mi.Point3f(mi.Float(xy[:,0]),mi.Float(xy[:,1]),mi.Float(np.full(len(xy),300.))),mi.Vector3f(0,0,-1))
    hit=s.mi_scene.ray_intersect(ray)
    return np.where(np.asarray(hit.is_valid()),np.maximum(np.asarray(hit.p.z),0),0)

def joint_height(sc,sf,xy):
    """共同飞行安全约束，细图不作为普通策略传播特征。"""
    p=np.asarray(xy).reshape(-1,2)
    h=np.zeros(len(p))
    for dx in [-2,0,2]:
        for dy in [-2,0,2]:
            q=p+[dx,dy];h=np.maximum(h,np.maximum(heights(sc,q),heights(sf,q)))
    return h

def make_grid(sc,sf,z0):
    """45m原索引严格保留；新增30/60/75m；横向及垂直边净空采样。"""
    gx=z0['abs_grid_x'];gy=z0['abs_grid_y'];xy=np.stack(np.meshgrid(gx,gy,indexing='ij'),-1).reshape(-1,2)
    h=joint_height(sc,sf,xy)
    grid=[z0['abs_grid_xyz']]
    for z in [30.,60.,75.]:
        p=xy[h<z-2];grid.append(np.c_[p,np.full(len(p),z)])
    grid=np.concatenate(grid).astype(np.float64);N=len(grid)
    lookup={tuple(p):i for i,p in enumerate(grid)}
    edges=[]
    for i,(x,y,z) in enumerate(grid):
        for q in [(x+20,y,z),(x,y+20,z),(x,y,z+15)]:
            if q in lookup: edges.append((i,lookup[q]))
    pairs=np.array(edges,dtype=np.int32)
    a,b=grid[pairs[:,0]],grid[pairs[:,1]]
    pos=a[:,None,:]+(b-a)[:,None,:]*np.linspace(0,1,21)[None,:,None]
    hh=joint_height(sc,sf,pos[:,:,:2].reshape(-1,2)).reshape(len(pairs),21)
    pairs=pairs[np.all(hh<pos[:,:,2]-2,axis=1)]
    # 保留原45m边顺序；验证与重算集合一致。
    orig=z0['flyable_edges'].astype(np.int32)
    found={tuple(sorted(p)) for p in pairs if max(p)<len(z0['abs_grid_xyz'])}
    assert found=={tuple(sorted(p)) for p in orig}, (len(found),len(orig))
    pairs=np.vstack([orig,pairs[np.max(pairs,axis=1)>=len(z0['abs_grid_xyz'])]])
    adj=csr_matrix((np.ones(len(pairs)*2),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(N,N))
    nc,lab=connected_components(adj,directed=False)
    origin=np.flatnonzero(z0['planning_mask'])[0];mask=lab==lab[origin]
    length=np.linalg.norm(grid[pairs[:,0]]-grid[pairs[:,1]],axis=1)
    return grid,pairs,lab,mask,length

def solve(s,users,targets,samples=SAMPLES,seed=42,chunk=5,cap=None):
    """真实射线追踪，非相干路径功率求和；每个批次清理设备。"""
    for j,p in enumerate(targets):s.add(Receiver(name=f'g{j}',position=p.tolist()))
    out=[];los=[];missing=[]
    try:
        for start in range(0,len(users),chunk):
            u=users[start:start+chunk]
            for j,p in enumerate(u):s.add(Transmitter(name=f'u{j}',position=p.tolist()))
            paths=PathSolver()(s,max_depth=4,samples_per_src=samples,max_num_paths_per_src=samples if cap is None else cap,synthetic_array=True,los=True,specular_reflection=True,diffuse_reflection=False,refraction=False,diffraction=True,edge_diffraction=True,seed=seed)
            a,tau=paths.cir(out_type='numpy',normalize_delays=False)
            a=np.asarray(a)
            assert a.shape[:4]==(len(targets),1,len(u),1),a.shape
            p=np.sum(np.abs(a[:,0,:,0,:,0])**2,axis=-1).T
            out.append((10*np.log10(np.maximum(p,1e-18))).astype(np.float32));missing.append(p==0)
            d=targets[None,:,:]-u[:,None,:];dist=np.linalg.norm(d,axis=-1)
            o=np.broadcast_to(u[:,None,:],d.shape).reshape(-1,3);v=(d/dist[:,:,None]).reshape(-1,3)
            ray=mi.Ray3f(mi.Point3f(*[mi.Float(o[:,i]) for i in range(3)]),mi.Vector3f(*[mi.Float(v[:,i]) for i in range(3)]));ray.maxt=mi.Float((dist-.01).ravel())
            los.append(~np.asarray(s.mi_scene.ray_test(ray)).reshape(len(u),len(targets)))
            for j in range(len(u)):s.remove(f'u{j}')
            del paths,a,tau
            print('RT',start+len(u),'/',len(users),'targets',len(targets),'samples',samples,flush=True)
    finally:
        for j in range(len(targets)):s.remove(f'g{j}')
    return np.concatenate(out),np.concatenate(los),np.concatenate(missing)

def hotspots(sc,sf,z0):
    """3组几何预先确定的热点；不查看精细信道，位置均为共同室外。"""
    xy=np.stack(np.meshgrid(np.arange(-199,200,2.),np.arange(-199,200,2.),indexing='ij'),-1).reshape(-1,2)
    openmask=(heights(sc,xy)<.5)&(heights(sf,xy)<.5)
    d=distance_transform_edt(openmask.reshape(200,200)).ravel()*2
    pool=xy[openmask&(d>=4)]
    anchors=np.array([[-110.,-110.],[110.,-70.],[10.,120.]])
    out=[]
    for seed,anchor in enumerate(anchors,3):
        rng=np.random.default_rng(seed)
        dis=np.linalg.norm(pool-anchor,axis=1)
        chosen=[]
        for radius in [70,95,120,160]:
            for i in rng.permutation(np.flatnonzero(dis<=radius)):
                p=pool[i]
                if all(np.linalg.norm(p-q)>=8 for q in chosen):chosen.append(p)
                if len(chosen)==15:break
            if len(chosen)==15:break
        assert len(chosen)==15
        out.append(np.c_[chosen,np.full(15,1.5)])
    return np.array(out),anchors

def main():
    """逐阶段导出可恢复的真实RT资产，禁止覆盖E001/E002。"""
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','mid','grid','hotspots','convergence'],default='all');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    sc,sf=scene_of('coarse'),scene_of('fine')
    z=[dict(np.load(BASE/('e001_scene_data.npz' if i==0 else f'seed_{i}/e001_scene_data.npz'),allow_pickle=False)) for i in range(3)]
    users=np.stack([x['gt_xyz'] for x in z]);u=users.reshape(-1,3);z0=z[0]
    grid,edges,labels,mask,length=make_grid(sc,sf,z0)
    mid=z0['abs_grid_xyz'][z0['flyable_edges']].mean(axis=1)
    print('design',len(grid),len(edges),int(mask.sum()),'mid',len(mid),'backend',mi.variant(),flush=True)
    if args.stage in ['all','mid']:
        vals=[solve(s,u,mid) for s in [sc,sf]]
        np.savez_compressed(OUT/'edge_mid_45m.npz',gt_xyz=users,edge_mid_xyz=mid,flyable_edges=z0['flyable_edges'],coarse_edge_mid_gain_db=vals[0][0].reshape(3,15,-1),fine_edge_mid_gain_db=vals[1][0].reshape(3,15,-1),coarse_los_mask=vals[0][1].reshape(3,15,-1),coarse_no_path_mask=vals[0][2].reshape(3,15,-1),fine_no_path_mask=vals[1][2].reshape(3,15,-1))
        print('saved mid',flush=True)
    if args.stage in ['all','grid']:
        vals=[solve(s,u,grid[259:]) for s in [sc,sf]]
        def cat(key,extra):
            """保留冻结45m层原数值、拼接新增高度原生RT。"""
            return np.concatenate([np.stack([x[key] for x in z]),extra.reshape(3,15,-1)],axis=-1)
        np.savez_compressed(OUT/'grid_3d.npz',abs_grid_xyz=grid,gt_xyz=users,coarse_gain_db=cat('coarse_gain_db',vals[0][0]),fine_gain_db=cat('fine_gain_db',vals[1][0]),coarse_los_mask=cat('coarse_los_mask',vals[0][1]),coarse_no_path_mask=cat('coarse_no_path_mask',vals[0][2]),fine_no_path_mask=cat('fine_no_path_mask',vals[1][2]),flyable_edges_3d=edges,flyable_component_3d=labels,planning_mask_3d=mask,edge_length_m=length,edge_duration_s=np.where(length==15,3.,2.),coarse_height_map=z0['coarse_height_map'],map_bounds=z0['map_bounds'],height_layers_m=np.array([30,45,60,75]),e001_node_index=np.arange(259,dtype=np.int32))
        print('saved grid',flush=True)
    if args.stage in ['all','hotspots']:
        hu,anchors=hotspots(sc,sf,z0)
        # 三组热点与45m所有383条边中点均求解；3D静态迁移另用grid_3d。
        tar=np.vstack([z0['abs_grid_xyz'],mid])
        vals=[solve(s,hu.reshape(-1,3),tar) for s in [sc,sf]]
        c,cl,cn=[v.reshape(3,15,-1) for v in vals[0]];f,fl,fn=[v.reshape(3,15,-1) for v in vals[1]]
        np.savez_compressed(OUT/'hotspots_45m.npz',seed_ids=np.array([3,4,5]),gt_xyz=hu,hotspot_anchor_xy=anchors,abs_grid_xyz=z0['abs_grid_xyz'],edge_mid_xyz=mid,flyable_edges=z0['flyable_edges'],planning_mask=z0['planning_mask'],coarse_gain_db=c[:,:,:259],fine_gain_db=f[:,:,:259],coarse_los_mask=cl[:,:,:259],coarse_no_path_mask=cn[:,:,:259],fine_no_path_mask=fn[:,:,:259],coarse_edge_mid_gain_db=c[:,:,259:],fine_edge_mid_gain_db=f[:,:,259:],coarse_edge_mid_no_path_mask=cn[:,:,259:],fine_edge_mid_no_path_mask=fn[:,:,259:])
        print('saved hotspots',flush=True)
    if args.stage in ['all','convergence']:
        rng=np.random.default_rng(20261125)
        ids=np.sort(rng.choice(np.flatnonzero(z0['planning_mask']),16,replace=False))
        us=u[np.arange(0,45,3)]
        vals=[]
        for s in [sc,sf]:
            vals.append([solve(s,us,z0['abs_grid_xyz'][ids],n) for n in [65536,262144]])
        np.savez_compressed(OUT/'convergence.npz',gt_xyz=us,node_indices=ids,abs_grid_xyz=z0['abs_grid_xyz'][ids],gain_db=np.array([[x[0] for x in a] for a in vals]),no_path_mask=np.array([[x[2] for x in a] for a in vals]),samples_per_src=np.array([65536,262144]))
        print('saved convergence',flush=True)

if __name__=='__main__':main()
