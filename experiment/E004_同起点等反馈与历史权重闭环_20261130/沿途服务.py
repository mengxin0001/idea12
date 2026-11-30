"""只使用公开粗图、当前更新地图和合法动作时长，优化前往候选机位的沿途服务。"""
import numpy as np

from e003_env_and_oracles import site_utility_from_rates, user_rates_mbps, TARGET_RATE_MBPS


def risk_utility(mean, std):
    """沿用E003对均值和风险下界的服务效用及其权重。"""
    rates=user_rates_mbps(mean)
    score=0.55*site_utility_from_rates(rates)+0.45*site_utility_from_rates(user_rates_mbps(mean-0.5*std))
    return score, (rates>=TARGET_RATE_MBPS).mean(axis=0)


class RoutePlanner:
    """在所有名义最短路径上累计预测服务，计入为按时采样而在节点等待的时长。"""

    def __init__(self, view, graph, mid_coarse):
        """缓存合法有向边；可选的原生粗中点仅覆盖冻结数据中具备中点的边。"""
        self.graph=graph
        self.g0=view.coarse_gain_db
        edges=np.asarray(view.flyable_edges)
        valid=np.all(view.planning_mask[edges],axis=1)
        self.ids=np.flatnonzero(valid)
        self.edges=edges[valid]
        self.u,self.v=self.edges.T
        self.s=np.concatenate((self.u,self.v))
        self.d=np.concatenate((self.v,self.u))
        self.dur=np.tile(view.edge_duration_s[valid].astype(int),2)
        self.mid=mid_coarse

    def select(self, node, t, wave, gain, std, count, measured, lock, clock, wave_len):
        """逐个到达时刻累积最短路径收益，联合选择第一步和到站后的悬停目标。"""
        site,cov=risk_utility(gain,std)
        since=t-wave*wave_len
        horizon=wave_len-since
        cur_cov=cov[node] if measured is None else measured
        explore=(0.14*np.clip(1.15-cur_cov,.20,1.10)*max(0.,1.-1.25*since/wave_len)
                 *np.exp(-0.15*count)*std.mean(axis=0)/18.)
        end=site+explore
        end=end.copy()
        end[lock]+=.075
        baseline=horizon*(site[node]+np.clip(.015+.045*cur_cov,.015,.055))
        edge_service=(site[self.u]+site[self.v])/2
        if self.mid is not None:
            native=self.ids<self.mid.shape[1]
            lo,hi=self.edges[native].T
            # 以原生中点的粗信道为基准，只迁移两端有粗路径且中点有路径的平均增益修正。
            mid=self.mid[:,self.ids[native]]
            supported=(self.g0[:,lo]>-179)&(self.g0[:,hi]>-179)&(mid>-179)
            delta=(gain[:,lo]-self.g0[:,lo]+gain[:,hi]-self.g0[:,hi])/2
            mg=mid+np.where(supported,np.clip(delta,-40.,40.),0.)
            ms=(std[:,lo]+std[:,hi])/2
            edge_service[native]=risk_utility(mg,ms)[0]
        distance=self.graph["dist_s"][node]
        outward=(np.isfinite(distance[self.d]) & (distance[self.s]+self.dur==distance[self.d])
                 & (distance[self.d]<horizon))
        groups=[]
        weights=np.tile(edge_service,2)
        for dur in (2,3):
            take=outward & (self.dur==dur)
            if take.any():
                groups.append((dur,self.s[take],self.d[take],weights[take]))
        n=len(site)
        value=np.full((horizon+1,n),-np.inf)
        first=np.full((horizon+1,n),n,dtype=np.int32)
        value[0,node]=0.
        goal,action,score=node,node,baseline
        for dt in range(horizon):
            available=np.isfinite(value[dt])
            if not available.any():
                continue
            if dt:
                total=value[dt]+(horizon-dt)*end
                g=int(total.argmax())
                if total[g]>score:
                    goal,action,score=g,int(first[dt,g]),total[g]
            room=clock-(t+dt)%clock
            for duration,src,dst,edge_score in groups:
                wait=room if duration>room else 0
                arrival=dt+wait+duration
                if arrival>=horizon:
                    continue
                ok=available[src]
                if not ok.any():
                    continue
                u,v=src[ok],dst[ok]
                candidate=value[dt,u]+site[u]*wait+duration*(edge_score[ok]-.004)
                hop=first[dt,u] if dt else (np.full_like(v,node) if wait else v)
                previous=value[arrival,v].copy()
                np.maximum.at(value[arrival],v,candidate)
                # 完全同分时优先最小首跳编号，使重放与边枚举次序无关。
                changed=candidate>previous
                first[arrival,v[changed]]=n
                winner=candidate==value[arrival,v]
                np.minimum.at(first[arrival],v[winner],hop[winner])
        return action,goal
