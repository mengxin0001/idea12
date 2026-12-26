from supplement import *
from maps10 import Mobile
class Stamped(Mobile):
 def predict(self):
    """直接观测只更新完全匹配的采样几何，避免把旧位置当成同一链路。"""
    if self._cached_version==self.map_version:return self._pred_gain,self._pred_std
    mu=self.g0.copy()
    sd=np.full_like(mu,18.)
    for (u,j,p),(g,a,n,y,c) in self.links.items():
        if tuple(self.view.gt_xyz[u])!=p:continue
        sd[u,j]=3.
        mu[u,j]=(y+.35*g)/(n+.35) if n else min(g,-133.)
    self._pred_gain,self._pred_std,self._cached_version=mu,sd,self.map_version
    return mu,sd
class MovingKNN(Mobile):
 def start_wave(self,w,v):
    """保留带采样位置的六维测量。"""
    super().start_wave(w,v)
    if not w:self.obs=[]
 def refresh(self,v,arrived,samples):
    """以采样时刻的粗先验计算残差。"""
    super().refresh(v,arrived,samples)
    for p in arrived:
        y=p.meas_db-max(-140,samples[p.sample_time_s,p.user_id])
        self.obs.append((tuple(p.uav_xyz)+tuple(p.user_xyz),min(0,y) if p.is_censored else y))
 def predict(self):
    """沿用静态外部KNN的五点、55米带宽。"""
    if not self.obs:return np.maximum(self.g0,-140),np.full_like(self.g0,18.)
    if self._cached_version==self.map_version:return self._pred_gain,self._pred_std
    pos,y=zip(*self.obs)
    q=np.c_[np.tile(self.view.abs_grid_xyz,(self.M,1)),np.repeat(self.view.gt_xyz,self.G,0)]
    d,idx=cKDTree(pos).query(q,k=list(range(1,min(5,len(y))+1)))
    wt=np.exp(-d**2/(2*55**2))
    delta=(wt*np.asarray(y)[idx]).sum(1)/wt.sum(1)
    self._pred_gain=np.maximum(self.g0,-140)+delta.reshape(self.g0.shape)
    self._pred_std=np.full_like(self.g0,18.)
    self._cached_version=self.map_version
    return self._pred_gain,self._pred_std
def test(j):
 """独立补充实验。旧结果不回填。"""
 city,o,s,mv,band,name=j
 loop.Mobile=Stamped if name=='Stamped' else MovingKNN
 opts=dict(band=band,moving=mv)
 m='DirectObsOnly'
 a,b=episode(o,s,m,opts)
 row=dict(city=city,order=o,seed=s,mv=mv,band=band,method=name,Q=sum(x['dt']*x['cov'] for x in a)/180,D=sum(x['m'] for x in a))
 file=Y/'mobile_check'/city/'raw'/f'{o}_{s}_{mv}_{band}_{name}.gz'
 file.parent.mkdir(exist_ok=True,parents=True)
 with gzip.open(file,'wt') as stream:dump(stream,[row,a,b])
 return row
def redo(j):
 """在新确认随机数上运行完全冻结的E010连续先验和硬门控。"""
 c,o,s,m=j
 a,b,_=sim.episode(o,s,'drop',m,'static',frozen())
 v=sim.settle(o,'static',a)
 file=Y/'extra_check'/c/'raw'/f'{o}_{s}_{m}.gz'
 file.parent.mkdir(exist_ok=True,parents=True)
 with gzip.open(file,'wt') as stream:dump(stream,[j,a,b])
 return dict(city=c,order=o,seed=s,method=m,**v)
if __name__=='__main__':
 rows=[];extra=[]
 for city in cities:
    with get_context('spawn').Pool(4,initializer=sim.init,initargs=(city,)) as pool:
        extra.extend(pool.map(redo,itertools.product([city],orders,range(27300,27304),[T,G])))
        jobs=[(city,o,27300+i%4,mv,band,name) for i,o in enumerate(orders) for mv,band in [(1,15),(2,0),(2,15),(2,10)] for name in ['Stamped','MovingKNN']]
        jobs.extend(itertools.product([city],orders,range(19100,19104),[2],[0],['Stamped']))
        rows.extend(pool.map(test,jobs))
    table(Z/'位置绑定复验.csv',rows)
    table(Z/'门控连续版复验.csv',extra)
