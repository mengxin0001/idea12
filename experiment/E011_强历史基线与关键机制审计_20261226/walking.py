from external import *
import walkdp
from supplement import one
def moving_test(city):
 """仅单人行走。实际射线和两档插值同时更新公开与隐藏链路。"""
 g,d=load_scene(city,0)
 walks=[dict(np.load(Z/city/f'walk{i}.npz')) for i in range(3)]
 rows=[]
 for step in [1]:
    stacks=[]
    for i,walk in enumerate(walks):
        u=int(walk['user'])
        src={}
        lo=np.arange(121)//step*step
        hi=np.minimum(lo+step,120)
        alpha=(np.arange(121)-lo)[:,None]/step
        for k in ['coarse','fine']:
            src[k]=walk[k][lo]*(1-alpha)+walk[k][hi]*alpha
        src['users']=walk['positions']
        stacks.append((u,src))
        ng=sim.env[i].G
        y=walk['fine']
        z=src['fine']
        base=(d['fine'][i,:,:ng]>=req).sum(0)-(d['fine'][i,u,:ng]>=req).astype(int)
        best=lambda x:(base+(x[:,:ng]>=req)).argmax(1)
        rows.append(dict(city=city,wave=i+1,user=u,step_s=step/2,metres=np.linalg.norm(src['users'][0]-src['users'][-1]),mae=abs(y-z).mean(),diff=((y>=req)!=(z>=req)).mean(),los=(walk['fine_los']!=walk['fine_los'][np.where(alpha[:,0]<.5,lo,hi)]).mean(),best=(best(y)!=best(z)).mean()))
    def query(data,i,s,a):
        """只按当前时刻索引。切片节点由相对内存偏移确定。"""
        key=next(k for k in ('users','coarse','fine') if np.shares_memory(a,data[k]))
        u,src=stacks[i]
        v=a[i].copy()
        r=src[key][int(round(2*s))]
        if a.ndim==2:
            j=(a.ctypes.data-data[key].ctypes.data)//a.itemsize
            r=r[j]
        v[u]=r
        return v
    loop.interp=query
    sim.bh.update(dict(np.load(Z/city/'backhaul.npz')))
    for key in ['fine','coarse']:
        sim.bh[key+'_capacity_mbps']=np.stack([capmap(b,key) for b in [10,15]])
    walkdp.orders=['012','120','201']
    for band in [0,10,15]:
        for o,score,path in walkdp.solve(sim.env,sim.start,d,sim.bh,{0:None,10:0,15:1}[band],query):
            save(Z/city/f'walking_{band}_{o}.json',dict(score=score,path=path))
            for label in [H,R,C,'SpatialKernel','Guard','DirectObsOnly',sl]:
                one((city,'walking',o,27600+walkdp.orders.index(o),str(band)+'_'+label,H if label=='Guard' else label,dict(moving=1,band=band,**(guard if label=='Guard' else {}))))
                j,a,b=json.load(gzip.open(Y/'walking'/city/f"{o}_{27600+walkdp.orders.index(o)}_{band}_{label}.gz"))
                assert sum(x['dt']*15*x['cov'] for x in a)<=score+1e-8
if __name__=='__main__':
 for c in sys.argv[1:]:moving_test(c)
