from confirm import *
from scipy.stats import spearmanr
import negative
class Broken(negative.WorldFieldCKM):
 tag="Broken"
 lz=2.5
 def start_wave(self,w,v):
    """仅进入历史时随机置换正权残差，保留特征、数量与残差直方图。"""
    self.shuffling=True
    super().start_wave(w,v)
    self.shuffling=False
def random_path(order):
 """不参考任何增益，按合法动作独立随机漫游。"""
 rng=np.random.default_rng(518)
 node=sim.start[int(order[0])]
 parent=[]
 for i in map(int,order):
    e=sim.env[i]
    u,v=e.flyable_edges.T
    s=0
    while s<60:
        ids=np.flatnonzero(((u==node)|(v==node))&(e.edge_duration_s<=6-s%6))
        nxt=node
        d=min(2,6-s%6)
        if len(ids):
            j=rng.choice(ids)
            nxt=int(v[j] if u[j]==node else u[j])
            d=int(e.edge_duration_s[j])
        parent.append(dict(t=s+60*order.index(str(i)),src=int(node),dst=nxt,goal=nxt))
        node=nxt
        s+=d
 return episode(order,27300,C,{},parent,3)[1]
def diagnose(city):
 """冻结报告的非干预性地图误差和排序评估。"""
 sim.init(city)
 metrics=[];ranks=[];cal=[]
 root=six/'高预算三维' if city=='boston' else seven/'剑桥物理'
 los=[np.load(next(root.glob(f'*_fine_{i}.npz')))['los'][:,:e.G] for i,e in enumerate(sim.env)]
 for order,parent in itertools.product(orders,[H,R,C,'random']):
    packets=random_path(order) if parent=='random' else json.load(gzip.open(Y/'confirm'/city/f'{order}_27300_{parent}.gz'))[2]
    models={m:Literature(m) for m in [H,R,sl,gp,'Fixed','SpatialKernel','Nearest5']}
    models['Broken']=Broken(mode='VoxelSpatial_Persist',eta_base=.45)
    hist=[]
    for w,i in enumerate(map(int,order)):
        e=sim.env[i]
        v=sim.public(e,e.coarse_gain_db,e.gt_xyz,e.coarse_edge_mid_gain_db,None)
        for f in models.values():f.start_wave(w,v)
        truth=e._fine_gain_db
        valid=e.planning_mask
        actual=truth>=req
        y=actual.sum(0)
        A=models[H].A_vox
        norm=np.sqrt(np.maximum(models[H].a2_rowsum,1e-10))
        support=np.zeros(truth.shape)
        if hist:
            old=__import__('scipy').sparse.vstack(hist)
            old=old.multiply(1/np.sqrt(np.maximum(old.multiply(old).sum(1),1e-10)))
            support=((A@old.T).max(axis=1).toarray().ravel()/norm).reshape(truth.shape)
        p=packets[w*10:w*10+10]
        taken=np.zeros_like(actual)
        for cutoff in [0,24,60]:
            arrived=[]
            for batch in p:
                t=batch['t']
                if not (0<t%60+2<=cutoff and t%60+2>(0 if cutoff<=24 else 24)):continue
                j=batch['node']
                for u,z in zip(batch['users'],batch['db']):
                    if z is None:continue
                    taken[u,j]=True
                    arrived.append(MeasurementReport(t,t+2,w,v.layout_id,j,tuple(v.abs_grid_xyz[j]),u,tuple(v.gt_xyz[u]),z,u in batch['censored'],False))
            av=valid&~taken
            groups=dict(unseen=av,nlos=av&~los[i],los=av&los[i],threshold=av&(abs(truth-req)<=3),high=av&(support>=.5),low=av&(support<.2),top=av&(y>=y[valid].max()-1),unvisited=av&~taken.any(0),height=av&~np.isin(v.abs_grid_xyz[:,2],v.abs_grid_xyz[taken.any(0),2]))
            for name,f in models.items():
                f.ingest_reports(arrived)
                mu,sd=f.predict()
                prob=ndtr((mu-req)/np.maximum(sd,.01))
                z=(mu>=req).sum(0)
                key=dict(city=city,order=order,parent=parent,wave=w+1,time=cutoff,method=name)
                ix=np.flatnonzero(valid)
                top=ix[np.argsort(-z[ix],kind='stable')[:10]]
                best=ix[np.argsort(-y[ix],kind='stable')[:10]]
                ranks.append(dict(**key,rho=spearmanr(y[ix],z[ix]).statistic,hit=int(y[top[0]]==y[best[0]]),recall=len(set(best)&set(top))/10,regret=y[best[0]]-y[top[0]],countMAE=abs(z[ix]-y[ix]).mean()))
                for label,mask in groups.items():
                    if not mask.any():continue
                    err=np.maximum(mu[mask],-140)-np.maximum(truth[mask],-140)
                    metrics.append(dict(**key,group=label,n=mask.sum(),mae=abs(err).mean(),rmse=np.sqrt((err**2).mean()),acc=((mu[mask]>=req)==actual[mask]).mean(),brier=((prob[mask]-actual[mask])**2).mean()))
                if name in [H,R]:
                    for k in range(10):
                        mask=av&(np.minimum((10*prob).astype(int),9)==k)
                        if mask.any():cal.append(dict(**key,bin=k,n=mask.sum(),pred=prob[mask].mean(),freq=actual[mask].mean()))
        hist.append(A[taken.ravel()])
 table(X/f'{city}_map.csv',metrics)
 table(X/f'{city}_ranking.csv',ranks)
 table(X/f'{city}_calibration.csv',cal)
if __name__=='__main__':
 for city in cities:diagnose(city)

