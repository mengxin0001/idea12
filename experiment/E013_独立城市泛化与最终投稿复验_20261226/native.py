"""外域物理输入。只使用其他项目的城市场景，不用其信道。"""
import sys,os,json,hashlib
from pathlib import Path
assert os.environ['CONDA_DEFAULT_ENV']=='idea12_rt'
Z=Path(__file__).resolve().parent
root=Z.parents[1]
sys.path.insert(0,str(root/'scripts/e003'))
import drjit as dj
dj.set_thread_count(4)
import generate_assets as rt
print(rt.mi.variant(),flush=True)
import numpy as np
def scene(path):
 """按E003频率与极化加载Sionna场景。"""
 s=rt.load_scene(str(path),merge_shapes=True)
 s.frequency=3.5e9
 s.tx_array=rt.PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
 s.rx_array=rt.PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
 return s
def ground(s,xy):
 """取地面或屋顶真实高程，可为负值。"""
 mi=rt.mi
 ray=mi.Ray3f(mi.Point3f(mi.Float(xy[:,0]),mi.Float(xy[:,1]),mi.Float(np.full(len(xy),350.))),mi.Vector3f(0,0,-1))
 h=s.mi_scene.ray_intersect(ray)
 return np.where(np.asarray(h.is_valid()),np.asarray(h.p.z),np.nan)
def build(city):
 """统一室外条件抽样。按序列而非按信道筛选布局。"""
 folder=root.parent/'idea8/data/cross_city_v1/scenes'/city
 path=Z/city
 path.mkdir(exist_ok=True)
 origin=np.zeros(2)
 if city=='boston_new':files=[root/'data/e001/geometry'/k/'scene.xml' for k in ['coarse','fine']]
 else:files=[root.parent/'CKM-Prior-Maps/CambridgeMain'/k/'scene.xml' for k in ['geo2sigmap_scene','geo2sigmap_truth_citygis']]
 scenes=[scene(f) for f in files]
 floor=0.
 offset=np.r_[origin,floor]
 def ceiling(xy):
    """两套地图共同净空约束。"""
    return np.maximum(*[ground(s,xy+origin) for s in scenes])-floor
 xy=np.mgrid[-180:181:3,-180:181:3].reshape(2,-1).T
 g=np.zeros(len(xy))
 h=np.stack([ground(s,xy+origin)-floor for s in scenes])
 pool=np.c_[xy,g+1.5][(h.max(0)-g<.3)&(h.min(0)-g>-.3)]
 grid=np.mgrid[-80:81:20,-80:81:20,45:76:15].reshape(3,-1).T.astype(float)
 grid=grid[ceiling(grid[:,:2])<grid[:,2]-3]
 lookup={tuple(p):i for i,p in enumerate(grid)}
 edges=np.array([(i,lookup[tuple(p+d)]) for i,p in enumerate(grid) for d in np.diag([20,20,15]) if tuple(p+d) in lookup])
 a,b=grid[edges.T]
 q=a[:,None]+(b-a)[:,None]*np.linspace(0,1,21)[None,:,None]
 edges=edges[(ceiling(q[:,:,:2].reshape(-1,2)).reshape(len(q),-1)<q[:,:,2]-3).all(1)]
 target=np.vstack([grid,grid[edges].mean(1)])
 print(city,len(pool),len(grid),len(edges),offset,flush=True)
 assert len(pool)>200 and len(grid)>25
 np.savez_compressed(path/'geometry.npz',grid=grid,edges=edges,offset=offset,pool=pool,h=h,g=g,xy=xy)
 for seq in range(11):
    if seq not in range(int(sys.argv[2]),int(sys.argv[3])):continue
    file=path/f'{seq}.npz'
    if file.exists():continue
    rng=np.random.default_rng(52100+seq)
    users=[]
    for w in range(10 if seq==10 else 3):
        centers=rng.uniform(-110,110,(1+seq%3,2)) if seq<10 else np.array([[-110+35*(w%7),60*np.sin(w)]])
        d=np.linalg.norm(pool[:,None,:2]-centers,axis=-1).min(1)
        p=np.exp(-.5*(d/(45 if seq%4 else 180))**2)
        users.append(pool[rng.choice(len(pool),15,replace=False,p=p/p.sum())])
    users=np.array(users)
    print(city,seq,flush=True)
    result=dict(users=users)
    for label,s in zip(['coarse','fine'],scenes):
        gain,los,_=rt.solve(s,users.reshape(-1,3)+offset,target+offset,samples=32768,chunk=15,cap=131072)
        result[label]=gain.reshape(len(users),15,-1).astype(float)
        result[label+'_los']=los.reshape(len(users),15,-1)
    np.savez_compressed(file,**result)
if __name__=='__main__':
 build(sys.argv[1])








