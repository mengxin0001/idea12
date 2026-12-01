"""用新报告到达前的预测比对持久地图与当前波地图，模拟因果加权。"""
import numpy as np
from scipy.special import ndtr, expit

from e003_env_and_oracles import TARGET_RATE_MBPS,user_rates_mbps
from e003_policies_and_runner import REQ_GAIN_5MBPS_DB
from e003_world_ckm import WorldFieldCKM


class OnlineHistoryCheck:
    """并行保留持久地图与当前波参考，用配对到达报告决定融合比例。"""

    def __init__(self, adaptive):
        """8成历史先验权重，同时保留固定权重对照。"""
        self.adaptive=adaptive
        self.reset=WorldFieldCKM(mode="VoxelSpatial_Reset",eta_base=.45)
        self.pending={}
        self.score=0.
        self.weight=1.

    def start_wave(self,wave,view):
        """每波独立比较预测表现，历史地图仍由主模型跨波保留。"""
        assert not self.pending
        self.reset.start_wave(wave,view)
        self.score=0.
        self.weight=1. if wave==0 else .8

    def snapshot(self,field,tick,node,users):
        """冻结测量时刻两张地图对本批链路的预测概率。"""
        if self.adaptive and field.cur_wave_id>0:
            p,_=field.predict()
            r,_=self.reset.predict()
            prob_p=ndtr((p[users,node]-REQ_GAIN_5MBPS_DB)/4.)
            prob_r=ndtr((r[users,node]-REQ_GAIN_5MBPS_DB)/4.)
            self.pending[tick]=dict(zip(users,zip(prob_p,prob_r)))

    def ingest(self,arrived,tick):
        """只对及时送达的真实报告计算配对误差，空批也会按时清理。"""
        self.reset.ingest_reports(arrived)
        due=[t for t in self.pending if t+2<=tick]
        for t in due:
            signals=self.pending.pop(t)
            obs=[report for report in arrived if report.sample_time_s==t]
            if not obs:
                continue
            differences=[]
            for report in obs:
                p,r=signals[report.user_id]
                target=float(not report.is_censored and user_rates_mbps(np.array([report.meas_db]))[0]>=TARGET_RATE_MBPS)
                differences.append((r-target)**2-(p-target)**2)
            self.score=.8*self.score+4.*float(np.mean(differences))
        if self.adaptive and self.reset.cur_wave_id>0:
            self.weight=float(expit(np.log(4.)+self.score))

    def predict(self,field):
        """按得分融合增益均值，保留对应方差的凸组合尺度。"""
        p,ps=field.predict()
        if self.weight==1.:
            return p,ps
        r,rs=self.reset.predict()
        w=self.weight
        return w*p+(1-w)*r,np.sqrt(w*ps**2+(1-w)*rs**2)


def early_action_gate(planner,node,tick,history_choice,reset_choice,gain,std):
    """只在换波前十秒，按清空地图的六秒预计服务约束历史动作。"""
    from 沿途服务 import risk_utility

    a=history_choice[0]
    b=reset_choice[0]
    if a==b:
        return history_choice,False
    site,_=risk_utility(gain,std)
    lo,hi=planner.u,planner.v
    mid=planner.mid[:,planner.ids]
    support=(planner.g0[:,lo]>-179)&(planner.g0[:,hi]>-179)&(mid>-179)
    delta=(gain[:,lo]-planner.g0[:,lo]+gain[:,hi]-planner.g0[:,hi])/2
    corrected=mid+np.where(support,np.clip(delta,-40.,40.),0.)
    edge,_=risk_utility(corrected,(std[:,lo]+std[:,hi])/2)
    reward=np.tile(edge,2)
    values=np.zeros((7,len(site)))
    for k in reversed(range(6)):
        room=6-(tick+k)%6
        hold=min(2,room,6-k)
        values[k]=hold*site+values[k+hold]
        for d in (2,3):
            if d<=room:
                legal=planner.dur==d
                used=min(d,6-k)
                np.maximum.at(values[k],planner.s[legal],used*reward[legal]+values[k+used,planner.d[legal]])

    def action_score(v):
        """即刻可执行的首步和预测最优后缀相加。"""
        room=6-tick%6
        if v!=node:
            ok=(planner.s==node)&(planner.d==v)
            assert ok.sum()==1
            d=int(planner.dur[ok][0])
            if d<=room:
                return d*reward[ok][0]+values[d,v]
        used=min(2,room)
        return used*site[node]+values[used,node]

    # 6 秒平均效用允许至多半个用户覆盖比例的预测差。
    reject=action_score(a)+6/30<action_score(b)
    return (reset_choice if reject else history_choice),bool(reject)
