"""仅此文件给离线参考策略接入特权信息。盲规划仍使用公开估计。"""
from confirm import *
from path11 import RoutePlanner as Standard
import path11
class Reference(Standard):
 def __init__(self,v,graph,mid,cap):
    """仅在指定的离线参考中替换中点和容量。"""
    self.e=next(e for e in sim.env if e.layout_id==v.layout_id)
    opt=path11.policy
    if opt.get('capacityTruth'):cap=capmap(opt['band'],'fine')
    super().__init__(v,graph,mid,cap)
    if opt.get('accessTruth'):
        self.g0=self.e._fine_gain_db
        self.mid=self.e._fine_edge_mid_gain_db
 def services(self,gain,std):
    """真值接入参考替换预测输入，不改变外层探索与动作约束。"""
    if path11.policy.get('accessTruth'):return super().services(self.g0,np.zeros_like(std))
    return super().services(gain,std)
def runref(j):
 """单进程内切换，结束恢复。"""
 path11.RoutePlanner=Reference
 try:job(j)
 finally:path11.RoutePlanner=Standard
if __name__=='__main__':
 for c in cities:
    jobs=[(c,'utility',o,s,f'{band}_blindSoft',H,dict(band=band,blind=True,utility='pre')) for o,s,band in itertools.product(orders,range(27300,27304),[10,15])]
    for o,band,ref in itertools.product(orders,[10,15],['capacity','access','both','pre']):
        jobs.append((c,'privileged',o,27300,f'{band}_{ref}',H,dict(band=band,capacityTruth=ref in ['capacity','both'],accessTruth=ref in ['access','both'])))
    with get_context('spawn').Pool(3,initializer=sim.init,initargs=(c,)) as pool:list(pool.imap_unordered(runref,jobs))
