"""Exact integer user-second DP with clock boundaries, no online predictor."""
from base11 import *
from e003_policies_and_runner import REQ_GAIN_5MBPS_DB
from functools import lru_cache
def solve(env,start,dr,bh,band,mobile=False):
    """移动时先更新接入人数，再按当前节点或边的回传名额截断。"""
    n=env[0].G
    raw=[user_rates_mbps(x) for x in dr['fine']]
    rates=[cap_access_rates(x,58.5 if band==2 else bh['fine_capacity_mbps'][band]) if band is not None else x for x in raw]
    count=[(x>=5).sum(0) for x in rates]
    @lru_cache(None)
    def reward(i,s2):
        # 按动作中间时刻查真实移动信道。
        # Exactly equivalent threshold on gain. Recompute only moving rows.
        if not mobile:return count[i]
        f=drift_fraction(dr['start_s'][i],dr['end_s'][i],s2/2,dr['stop_fraction'][i])
        ids=np.flatnonzero(f)
        if not len(ids):return count[i]
        a=dr['fine'][i,ids]
        b=dr['fine'].reshape(45,-1)[dr['dest'][i,ids]]
        y=np.where(f[ids,None]==1,b,a+f[ids,None]*(b-a))
        a0=(raw[i]>=5).sum(0)
        c=a0+(y>=REQ_GAIN_5MBPS_DB).sum(0)-(a>=REQ_GAIN_5MBPS_DB).sum(0)
        return c if band is None else np.minimum(c,np.floor((bh['fine_capacity_mbps'][band]+1e-12)/5).astype(int))
    groups=[]
    for e in env:
        z=[]
        for d in (2,3):
            ok=np.where(e.planning_mask[e.flyable_edges].all(1)&(e.edge_duration_s==d))[0]
            u,v=e.flyable_edges[ok].T
            z.append((d,np.r_[u,v],np.r_[v,u],n+np.tile(ok,2)))
        groups.append(z)
    for order in orders:
        value=np.zeros((181,n),dtype=int)
        hop=np.tile(np.arange(n),(180,1))
        for t in reversed(range(180)):
            i=int(order[t//60])
            room=6-t%6
            stay=min(2,room)
            best=value[t+stay]+stay*reward(i,2*(t%60)+stay)[:n]
            for d,u,v,j in groups[i]:
                if d>room:continue
                candidate=value[t+d,v]+d*reward(i,2*(t%60)+d)[j]
                old=best[u]
                np.maximum.at(best,u,candidate)
                win=(candidate>old)&(candidate==best[u])
                hop[t,u[win]]=n
                np.minimum.at(hop[t],u[win],v[win])
            value[t]=best
        t=0
        u=start[int(order[0])]
        optimum=int(value[0,u])
        path=[]
        while t<180:
            i=int(order[t//60])
            v=int(hop[t,u])
            d=min(2,6-t%6) if u==v else int(env[i].edge_duration_s[env[i].graph['edge_lookup'][u,v]])
            j=u if u==v else n+env[i].graph['edge_lookup'][u,v]
            assert value[t,u]==d*reward(i,2*(t%60)+d)[j]+value[t+d,v]
            path.append(dict(t=t,src=u,dst=v,dt=d,due=0))
            t,u=t+d,v
        yield order,optimum,value







