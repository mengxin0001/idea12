from confirm import *
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from oracle10 import solve
import world11,oracle10
def load_scene(city,seq):
 """独立几何构图及按粗图选择初始点。"""
 folder=Z/city
 geom=dict(np.load(folder/'geometry.npz'))
 data=dict(np.load(folder/f'{seq}.npz'))
 q,edges=geom['grid'],geom['edges']
 N=len(q)
 _,groups=connected_components(csr_matrix((np.ones(len(edges)),tuple(edges.T)),shape=(N,N)),directed=False)
 mask=groups==np.bincount(groups).argmax()
 dur=np.where(q[edges[:,0],2]==q[edges[:,1],2],2,3)
 graph=physical.build_graph_structures(N,edges,mask,dur)
 sim.env=[];sim.start=[]
 sim.dr=data
 sim.bh={f'{l}_capacity_mbps':np.full((2,N+len(edges)),np.inf) for l in ['fine','coarse']}
 world11._GLOBAL_RAY_CACHE.clear()
 world11._GLOBAL_KSP_CACHE.clear()
 for i,p in enumerate(data['users']):
    g,f=data['coarse'][i],data['fine'][i]
    e=SimpleNamespace(layout_id=f'{city}_{seq}_{i}',G=N,gt_xyz=p,abs_grid_xyz=q,coarse_gain_db=g[:,:N],coarse_edge_mid_gain_db=g[:,N:],_fine_gain_db=f[:,:N],_fine_edge_mid_gain_db=f[:,N:],_fine_no_path_mask=f[:,:N]<=-179,flyable_edges=edges,edge_duration_s=dur,planning_mask=mask,graph=graph)
    sim.env.append(e)
    valid=mask&(q[:,2]==45)
    if not valid.any():valid=mask
    sim.start.append(int(np.where(valid,(g[:,:N]>=req).sum(0),-1).argmax()))
 return geom,data
def evaluate(city):
 """盲测按用户序列独立记录。"""
 audit=[]
 for seq in range(11):
    geom,d=load_scene(city,seq)
    order='012' if seq<10 else '0123456789'
    stage='external' if seq<10 else 'long'
    seed=27400+seq
    h=geom['h']-geom['g']
    a,b=h>.5
    for i,e in enumerate(sim.env):
        valid=e.planning_mask
        g,f=e.coarse_gain_db[:,valid],e._fine_gain_db[:,valid]
        x,y=(g>=req).sum(0),(f>=req).sum(0)
        audit.append(dict(city=city,seq=seq,wave=i+1,iou=(a&b).sum()/(a|b).sum(),height=np.nanmean(abs(h[0]-h[1])),missing=(~a&b).sum()/b.sum(),extra=(a&~b).sum()/a.sum(),los=(d['coarse_los'][i]!=d['fine_los'][i]).mean(),mae=abs(g-f).mean(),rank=spearmanr(x,y).statistic,loss=(y.max()-y[x.argmax()])/15))
    for arm in main:
        if arm[0] in [H,R,C,'SpatialKernel','Equal','Fixed',sl,'SLF_Decay',gp,'Guard','GuardReset','GuardSLF','QuietSLF','Nearest5']:
            job((city,stage,order,seed,*arm))
    if seq<10:
        oracle10.orders=[order]
        _,score,path=next(solve(sim.env,sim.start,d,sim.bh,None))
        save(Z/city/f'oracle{seq}.json',dict(score=score,path=path))
    table(Z/f'{city}_失配.csv',audit)
    print(city,seq,flush=True)
if __name__=='__main__':
 for c in sys.argv[1:]:evaluate(c)
