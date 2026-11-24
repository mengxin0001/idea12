# -*- coding: utf-8 -*-
"""E001 双端信道生成；原项目只读。GPU射线追踪，导出无pickle标准数组。"""
from pathlib import Path
import argparse, json, hashlib, time
import numpy as np
from scipy.ndimage import distance_transform_edt
import os
import mitsuba as mi
import drjit as dr
if os.environ.get('E001_CPU') == '1':
    mi.set_variant('llvm_ad_mono_polarized')
from sionna.rt import load_scene, PathSolver, PlanarArray, Transmitter, Receiver

ROOT=Path(__file__).resolve().parents[2]
SOURCE=next((ROOT.parent/'PredLink-UAV'/'experiments').glob('E180_*'))/'资产'
OUT=ROOT/'data'/'e001'
FREQ=3.5e9
BW=20e6
TX_DBM=23.
NF=7.
NOISE=-174+10*np.log10(BW/15)+NF
FLOOR=-180.
BOUNDS=np.array([-200.,200.,-200.,200.,2.,2.])
LABELS={'coarse':'波士顿OSM粗先验','fine':'波士顿官方GIS精细真值'}

def sha256(p):
    """计算输入及输出文件的SHA256。"""
    return hashlib.sha256(p.read_bytes()).hexdigest()

def scene_of(label):
    """读取原始米制几何，不写入Idea2；保留400米区域外建筑作为传播边界。"""
    s=load_scene(str(SOURCE/LABELS[label]/'scene.xml'),merge_shapes=False)
    s.frequency=FREQ
    s.tx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    s.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    return s

def heights(scene,xy):
    """从上向下发射几何射线，获取最高表面高度（含地面）。"""
    xy=np.asarray(xy)
    o=mi.Point3f(mi.Float(xy[:,0]),mi.Float(xy[:,1]),mi.Float(np.full(len(xy),300.)))
    ray=mi.Ray3f(o,mi.Vector3f(0,0,-1))
    si=scene.mi_scene.ray_intersect(ray)
    h=np.asarray(si.p.z,dtype=float)
    return np.where(np.asarray(si.is_valid()),np.maximum(h,0),0)

def design(sc,sf,height):
    """预定区域网格及三套用户；布局只按建筑几何分层，不查真实信道。"""
    x=np.arange(-199,200,2.); y=x.copy()
    xy=np.stack(np.meshgrid(x,y,indexing='ij'),-1).reshape(-1,2)
    hc=heights(sc,xy).reshape(len(x),len(y))
    hf=heights(sf,xy).reshape(len(x),len(y))
    gx=np.arange(-190,200,20.); gy=gx.copy()
    gxy=np.stack(np.meshgrid(gx,gy,indexing='ij'),-1).reshape(-1,2)
    # 取中心与八个相邻2米点，避免建筑边缘安全距离过小。
    clear=np.ones(len(gxy),bool)
    for dx in [-2,0,2]:
        for dy in [-2,0,2]:
            p=gxy+[dx,dy]
            clear &= (heights(sc,p)<height-2)&(heights(sf,p)<height-2)
    grid=np.column_stack([gxy[clear],np.full(clear.sum(),height)])
    # 地面用户必须位于双方地图的非建筑区域，且离建筑至少2米。
    openmask=(hc<0.5)&(hf<0.5)
    d=distance_transform_edt(openmask)*2
    d_miss=distance_transform_edt(~((hf>hc+8)&(hf>10)))*2
    near=np.flatnonzero((openmask&(d>=4)&(d_miss<=35)).ravel())
    far=np.flatnonzero((openmask&(d>=4)&(d>=10)).ravel())
    allidx=np.flatnonzero((openmask&(d>=4)).ravel())
    layouts=[]
    for seed in range(3):
        rng=np.random.default_rng(seed)
        selected=[]
        for pool,n in [(near,8),(far,7)]:
            for i in rng.permutation(pool if len(pool) else allidx):
                if all(np.linalg.norm(xy[i]-xy[j])>=15 for j in selected):
                    selected.append(i)
                    if len(selected)==(8 if n==8 else 15): break
        if len(selected)<15:
            for i in rng.permutation(allidx):
                if all(np.linalg.norm(xy[i]-xy[j])>=15 for j in selected):
                    selected.append(i)
                    if len(selected)==15:break
        assert len(selected)==15
        layouts.append(np.column_stack([xy[selected],np.full(15,1.5)]))
    return grid,np.array(layouts),hc,hf,clear.reshape(len(gx),len(gy)),gx,gy

def solve(scene,users,grid,samples,seed,chunk=5):
    """互易标量链路：用户作为射线源、无人机网格作为接收端；对路径功率非相干求和。"""
    for j,p in enumerate(grid):
        scene.add(Receiver(name=f'g{j}',position=p.tolist()))
    gains=[]; losses=[]; los=[]
    for begin in range(0,len(users),chunk):
        batch=users[begin:begin+chunk]
        for j,p in enumerate(batch):
            scene.add(Transmitter(name=f'u{j}',position=p.tolist()))
        paths=PathSolver()(scene,max_depth=4,samples_per_src=samples,max_num_paths_per_src=samples,
                           synthetic_array=True,los=True,specular_reflection=True,
                           diffuse_reflection=False,refraction=False,diffraction=True,
                           edge_diffraction=True,seed=seed)
        a,tau=paths.cir(out_type='numpy',normalize_delays=False)
        # 标准CIR维度: [接收器,接收天线,发射器,发射天线,路径,时间]。
        a=np.asarray(a)
        assert a.ndim==6 and a.shape[:4]==(len(grid),1,len(batch),1),a.shape
        power=np.sum(np.abs(a[:,0,:,0,:,0])**2,axis=-1).T
        gains.append(10*np.log10(np.maximum(power,10**(FLOOR/10))))
        losses.append(power==0)
        # 直视判定使用独立几何射线，避免把无路径或反射误作直视。
        delta=grid[None,:,:]-batch[:,None,:]
        dist=np.linalg.norm(delta,axis=-1)
        unit=delta/dist[:,:,None]
        origins=np.broadcast_to(batch[:,None,:],delta.shape).reshape(-1,3)
        dirs=unit.reshape(-1,3)
        ray=mi.Ray3f(mi.Point3f(*[mi.Float(origins[:,i]) for i in range(3)]),mi.Vector3f(*[mi.Float(dirs[:,i]) for i in range(3)]))
        ray.maxt=mi.Float((dist-0.01).ravel())
        los.append(~np.asarray(scene.mi_scene.ray_test(ray)).reshape(len(batch),len(grid)))
        for j in range(len(batch)):scene.remove(f'u{j}')
        print('RT',begin,len(users),'grid',len(grid),'no_path',float(np.mean(power==0)),flush=True)
        del paths,a,tau
    return np.concatenate(gains),np.concatenate(los),np.concatenate(losses)

def rates(gain):
    """等时频资源，每用户总功率和带宽均分；忽略回传限制。"""
    return BW/15*np.log2(1+10**((TX_DBM-10*np.log10(15)+gain-NOISE)/10))/1e6

def precheck(coarse,fine,threshold):
    """共同门限下选址：优先覆盖人数，再按平均速率打破平局。"""
    rc,rf=rates(coarse),rates(fine)
    def pick(r):
        """按覆盖人数和平均速率排序，返回部署点索引。"""
        return int(np.lexsort((r.mean(0),(r>=threshold).sum(0)))[-1])
    a,b=pick(rc),pick(rf)
    return dict(coarse_idx=a,fine_idx=b,coarse_coverage=float((rf[:,a]>=threshold).mean()),fine_coverage=float((rf[:,b]>=threshold).mean()),gap_pp=float(((rf[:,b]>=threshold).mean()-(rf[:,a]>=threshold).mean())*100),coarse_mean_mbps=float(rf[:,a].mean()),fine_mean_mbps=float(rf[:,b].mean()),duration_s=10.,threshold_mbps=threshold)

def main():
    """生成三个布局及完整元数据，先按预定门限预检，不挑选测试布局。"""
    p=argparse.ArgumentParser()
    p.add_argument('--height',type=float,default=45.)
    p.add_argument('--samples',type=int,default=131072)
    p.add_argument('--threshold',type=float,default=5.)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    sc,sf=scene_of('coarse'),scene_of('fine')
    grid,users,hc,hf,mask,gx,gy=design(sc,sf,args.height)
    print('design',grid.shape,users.shape,'height',args.height,'variant',mi.variant(),flush=True)
    if args.smoke:
        print(solve(sc,users[0,:2],grid[:8],4096,42)[0],flush=True)
        return
    # 所有布局共享候选网格；同一传播参数和随机种子。
    c,cl,cn=solve(sc,users.reshape(-1,3),grid,args.samples,42)
    f,fl,fn=solve(sf,users.reshape(-1,3),grid,args.samples,42)
    c=c.reshape(3,15,-1); f=f.reshape(3,15,-1)
    cl=cl.reshape(c.shape); cn=cn.reshape(c.shape); fn=fn.reshape(c.shape)
    checks=[precheck(c[i],f[i],args.threshold) for i in range(3)]
    # 预检门限不事后择优；记录事先列出的敏感性门限。
    sens={str(t):[precheck(c[i],f[i],t) for i in range(3)] for t in [1.,2.,3.,5.,8.,10.,15.]}
    OUT.mkdir(parents=True,exist_ok=True)
    for i in range(3):
        name='e001_scene_data.npz' if i==0 else f'seed_{i}/e001_scene_data.npz'
        dest=OUT/name; dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest,abs_grid_xyz=grid,gt_xyz=users[i],coarse_gain_db=c[i],fine_gain_db=f[i],coarse_los_mask=cl[i],coarse_height_map=hc.astype(np.float32),map_bounds=BOUNDS,flyable_mask_2d=mask,abs_grid_x=gx,abs_grid_y=gy,coarse_no_path_mask=cn[i],fine_no_path_mask=fn[i])
    meta=dict(status='precheck',scene='B0 Boston official GIS/OSM, local metres',source={k:{'relative_path':str(SOURCE/LABELS[k]/'buildings.obj'),'sha256':sha256(SOURCE/LABELS[k]/'buildings.obj')} for k in LABELS},geometry={'region_m':[-200,200,-200,200],'prior_occupied_fraction':float((hc>1).mean()),'fine_occupied_fraction':float((hf>1).mean()),'mean_absolute_height_difference_m':float(np.mean(abs(hc-hf))),'outside_geometry_retained':True},carrier_hz=FREQ,total_bandwidth_hz=BW,total_tx_power_dbm=TX_DBM,noise_figure_db=NF,noise_dbm_per_user=NOISE,resource_assumption='equal orthogonal 1/15 power and bandwidth; single ABS; unlimited backhaul',flight_height_m=args.height,grid_step_m=20.,height_map_step_m=2.,height_map_axis_order='x,y; centers xmin+dx/2 etc',flyable_mask_axis_order='x,y',max_speed_mps=10.,n_grid=len(grid),n_users=15,seeds=[0,1,2],rt={'variant':mi.variant(),'samples_per_src':args.samples,'max_depth':4,'los':True,'specular':True,'diffraction':True,'edge_diffraction':True,'refraction':False,'diffuse':False,'antenna':'iso V, reciprocal scalar', 'power':'incoherent path power sum','zero_path_floor_db':FLOOR},precheck=checks,threshold_sensitivity=sens,warning='Fine gain and no-path truth may only be used in environment or oracle; safe grid from union geometry is public flight mask; endpoint validity does not prove segment clearance.')
    meta['files']={str(q.relative_to(OUT)):sha256(q) for q in OUT.rglob('*.npz')}
    (OUT/'e001_meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(checks,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
