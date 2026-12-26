"""只使用公开粗图、当前更新地图和合法动作时长，优化前往候选机位的沿途服务。"""
import numpy as np

from e003_env_and_oracles import site_utility_from_rates, user_rates_mbps, TARGET_RATE_MBPS


from e009_constraints import cap_access_rates
def aligned_backhaul_utility(raw_rates, cap, target_mbps=5., soft_temp=.85):
    """Clip the pre-allocation soft count. Use allocated rates only for QoS ties."""
    if cap is None:return site_utility_from_rates(raw_rates,target_mbps,soft_temp)
    raw=np.asarray(raw_rates,float)
    raw=raw.reshape(len(raw),-1)
    allocated=cap_access_rates(raw,cap,target_mbps)
    soft_temp=policy.get("temp",soft_temp)
    soft=(1/(1+np.exp(-np.clip((raw-target_mbps)/soft_temp,-30,30)))).sum(axis=0)
    slots=np.floor((np.asarray(cap)+1e-12)/target_mbps)
    return (np.minimum(soft,slots)/len(raw)+.012*soft/len(raw)
            +.015*np.tanh(allocated.mean(0)/10)+.010*np.tanh(np.percentile(allocated,5,axis=0)/5))

def risk_utility(mean,std,cap=None):
    """以公开预测计算决策效用。"""
    from utility import score
    return score(mean,std,cap,policy)
def original(mean,std,cap=None):
    """保留原效用对照。"""
    raw=user_rates_mbps(mean)
    low=user_rates_mbps(mean-.5*std)
    score=.55*aligned_backhaul_utility(raw,cap)+.45*aligned_backhaul_utility(low,cap)
    delivered=raw if cap is None else cap_access_rates(raw,cap)
    return score,(delivered>=5).mean(axis=0)

policy={}
class RoutePlanner:
    """在所有名义最短路径上累计预测服务，计入为按时采样而在节点等待的时长。"""

    def __init__(self, view, graph, mid_coarse, cap=None):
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
        self.cap=cap

    def select(self, node, t, wave, gain, std, count, measured, lock, clock, wave_len):
        """逐个到达时刻累积最短路径收益，联合选择第一步和到站后的悬停目标。"""
        site,cov,edge_service=self.services(gain,std)
        since=t-wave*wave_len
        horizon=wave_len-since
        cur_cov=cov[node] if measured is None else measured
        explore=(0.14*np.clip(1.15-cur_cov,.20,1.10)*max(0.,1.-1.25*since/wave_len)
                 *np.exp(-0.15*count)*std.mean(axis=0)/18.)
        if policy.get('exploit'):explore*=np.clip(2*(1-cur_cov),0,1)
        explore*=policy.get('explore',1)
        end=site+explore
        end=end.copy()
        end[lock]+=.075*policy.get("lock",1)
        baseline=horizon*(site[node]+np.clip(.015+.045*cur_cov,.015,.055))
        baseline=site[node]*horizon+(baseline-site[node]*horizon)*policy.get("hyst",1)
        if policy.get("gate"):
            baseline+=horizon*.065*cur_cov**2*min(1,std[:,node].mean()/15)
        distance=self.graph["dist_s"][node]
        outward=(np.isfinite(distance[self.d]) & (distance[self.s]+self.dur==distance[self.d])
                 & (distance[self.d]<horizon))
        groups=[]
        weights=np.tile(edge_service,2)*policy.get("transit",1)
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
                candidate=value[dt,u]+site[u]*wait+duration*(edge_score[ok]-policy.get("cost",.004))
                hop=first[dt,u] if dt else (np.full_like(v,node) if wait else v)
                previous=value[arrival,v].copy()
                np.maximum.at(value[arrival],v,candidate)
                # 完全同分时优先最小首跳编号，使重放与边枚举次序无关。
                changed=candidate>previous
                first[arrival,v[changed]]=n
                winner=candidate==value[arrival,v]
                np.minimum.at(first[arrival],v[winner],hop[winner])
        return action,goal


    def services(self,gain,std):
        if getattr(self,"last",None) is gain and self.scale is std:
            return self.cached
        self.last,self.scale=gain,std
        site,cov=risk_utility(gain,std,None if self.cap is None else self.cap[:gain.shape[1]])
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
            edge_service[native]=risk_utility(mg,ms,None if self.cap is None else self.cap[gain.shape[1]+self.ids[native]])[0]
        self.cached=site,cov,edge_service
        return self.cached

from typing import Dict,Optional,Tuple
from e003_env_and_oracles import get_shortest_path
def aware_first(planner,
    cur: int,
    rem_s: float,
    elapsed_in_wave_s: float,
    wave_dur_s: float,
    pred_gain: np.ndarray,
    pred_std: np.ndarray,
    graph: Dict[str, object],
    node_report_count: np.ndarray,
    measured_cur_cov: Optional[float],
    locked_goal: int,
    backhaul_mbps: Optional[float] = None,
    plan_horizon_s: float = 120.0,
    voi_weight: float = 0.14,
    hysteresis_s_eq: float = 0.14,
) -> Tuple[int, int]:
    """
    E003 服务价值驱动部署控制器（V4_ServiceValue）：
    针对 E002 增益传递链条断裂的四大根因进行定向修复：
    1. 用解析期望达标概率 P(G >= g_req | mu, sigma) 替代生硬 LCB 扣减，避免历史低方差把次优节点抬高过未测真最优点；
    2. 采用有限前瞻视界 H_eff = min(rem_s, plan_horizon_s) 精确积分沿途飞行服务损失 + 到达后悬停服务收益，
       彻底消除波次切换初期“盲目长途奔袭导致前 10–30s 覆盖暴跌”的近视陷阱；
    3. 探索价值（VoI）基于“实际接收到的有效报告数” exp(-0.25 * n_rep) 与“实测当前覆盖缺口”（优先于预测缺口）计算，
       不再用二值 visited_set 或提前归零的进度衰减；
    4. 合理平滑的切换迟滞，避免预测微抖动导致的无谓折返，同时支持 2D/3D 任意边长。
    """
    valid_ids = graph["valid_nodes"]
    dist_s = graph["dist_s"]
    next_hop = graph["next_hop"]
    edge_lookup = graph["edge_lookup"]
    edge_dur = graph["edge_duration_s"]

    site_val,exp_cov,edge=planner.services(pred_gain,pred_std)
    edge_values=np.zeros(len(edge_dur))
    edge_values[planner.ids]=edge
    # 2. 面向服务价值的探索收益（VoI）：结合实测当前覆盖缺口、有效接收报告数与潜在服务增益
    cur_cov_ref = measured_cur_cov if measured_cur_cov is not None else float(exp_cov[cur])
    shortfall = float(np.clip(1.15 - cur_cov_ref, 0.20, 1.10))
    # 随剩余时间平滑缩放（绝不在波次中段突兀归零）
    progress = elapsed_in_wave_s / max(wave_dur_s, 1.0)
    time_decay = max(0.0, 1.0 - 1.25 * progress)
    mean_std = np.mean(pred_std, axis=0)
    unobs_factor = np.exp(-0.15 * node_report_count)  # 基于真实接收报告数，而非二值 visited
    voi_bonus_rate = voi_weight * shortfall * time_decay * unobs_factor * (mean_std / 18.0)

    H_eff = min(rem_s, plan_horizon_s)
    stay_val = float(site_val[cur]) * H_eff
    # 服务保护迟滞：若当前实测/预测覆盖已经较高，提高离开门槛；若当前覆盖很差，降低离开门槛以便快速脱困
    hyst_rate = float(np.clip(0.015 + 0.045 * cur_cov_ref, 0.015, 0.055))
    stay_threshold = stay_val + hyst_rate * H_eff

    best_goal = cur
    best_score = stay_threshold

    d_arr = dist_s[cur, valid_ids]
    v_arr = site_val[valid_ids] + voi_bonus_rate[valid_ids]
    max_site_v = float(max(edge.max(),site_val[valid_ids].max()))

    for idx_k, g_raw in enumerate(valid_ids):
        g = int(g_raw)
        if g == cur:
            continue
        d_s = float(d_arr[idx_k])
        if not np.isfinite(d_s) or d_s >= H_eff - 1e-9:
            continue
        rem_after = H_eff - d_s
        ub = d_s * max_site_v + rem_after * float(v_arr[idx_k]) + (0.075 * rem_after if g == locked_goal else 0.0)
        if ub <= best_score:
            continue

        path = get_shortest_path(next_hop, cur, g)
        transit_val = 0.0
        for i in range(len(path) - 1):
            u_i, v_i = path[i], path[i + 1]
            e_idx = edge_lookup[(u_i, v_i)]
            dur_e = float(edge_dur[e_idx])
            transit_val += float(edge_values[e_idx]) * dur_e

        # 目标锁定粘性：继续飞向当前已锁定目标给予小额粘性加成，防止半路因噪声频繁改道
        lock_bonus = (0.075 * rem_after) if g == locked_goal else 0.0
        move_reg = 0.004 * d_s
        tot = transit_val + rem_after * (float(site_val[g]) + float(voi_bonus_rate[g])) + lock_bonus - move_reg
        if tot > best_score:
            best_score = tot
            best_goal = g

    if best_goal == cur:
        return cur, cur
    nxt = int(next_hop[cur, best_goal])
    return (nxt if nxt >= 0 else cur), best_goal







