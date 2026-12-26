from batch import *
import loop
from scipy.spatial import cKDTree
class Literature(Field):
 def predict(self):
    """Liu与Chen第17页KNN对照，在线改为六维残差，保留5邻居55米。"""
    if self.tag!='Nearest5' or not self.hist:return super().predict()
    if self._cached_version==self.map_version:return self._pred_gain,self._pred_std
    obs,y,w,c=zip(*self.hist)
    points=np.c_[np.tile(self.view.abs_grid_xyz,(self.M,1)),np.repeat(self.view.gt_xyz,self.G,0)]
    d,idx=cKDTree(obs).query(points,k=list(range(1,min(5,len(obs))+1)))
    wt=np.exp(-d**2/(2*55**2))
    delta=(wt*np.array(y)[idx]).sum(1)/wt.sum(1)
    self._pred_gain=np.maximum(self.g0,-140)+delta.reshape(self.g0.shape)
    self._pred_std=np.full_like(self.g0,18.)
    self._cached_version=self.map_version
    return self._pred_gain,self._pred_std
loop.Field=Literature
guard=dict(gate=True,exploit=True)
main=[(m,m,{}) for m in [C,R,H,'Equal','Fixed','SpatialKernel','DirectObsOnly',gp,gp+':68',sl,'SLF_Decay','Nearest5','Kernel_6D_History','NoLocal','Flat','Flat400','Age:1','NoAnchor','FixedCensor','Ignore','Smooth:0','Trust']]+[('Guard',H,guard),('GuardReset',R,guard),('GuardSLF',sl,guard),('GuardLocal','SpatialKernel',guard),('QuietSLF',sl,dict(**guard,noobs=True,lock=.5))]
def forks(j):
 """以实际父策略轨迹和公共随机数做同起点干预，记录完整后续。"""
 city,o,s,p,w,m=j
 folder=Y/'fork'/city
 folder.mkdir(exist_ok=True,parents=True)
 dest=folder/f'{o}_{s}_{p}_{w}_{m}.gz'
 if dest.exists():return
 _,parent,packets=json.load(gzip.open(Y/'confirm'/city/f'{o}_{s}_{p}.gz'))
 a,b=episode(o,s,m,{},parent,w)
 assert b[:10*w]==packets[:10*w]
 assert next(x for x in a if x['t']==60*w)['src']==next(x for x in parent if x['t']==60*w)['src']
 with gzip.open(dest.with_suffix('.part'),'wt',compresslevel=2) as f:dump(f,[(city,'fork',o,s,p+'_'+str(w)+'_'+m,m,dict(parent=p,fork=w)),a,b])
 dest.with_suffix('.part').replace(dest)
def execute(city,n=2):
 """分城锁参复验和完整分叉。"""
 with get_context('spawn').Pool(n,initializer=sim.init,initargs=(city,)) as pool:
    for stage,fn,jobs in [('confirm',job,[(city,'confirm',o,s,*x) for o,s in itertools.product(orders,range(27300,27304)) for x in main]),('fork',forks,list(itertools.product([city],orders,range(27300,27304),[H,R],[1,2],[H,R,'Fixed',sl])))]:
        for i,_ in enumerate(pool.imap_unordered(fn,jobs)):
            if i%150==0:print(stage,city,i,len(jobs),flush=True)
if __name__=='__main__':
 for c in sys.argv[1:]:execute(c)
