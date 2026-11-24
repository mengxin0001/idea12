"""E001 云端部署基线：只依赖 NumPy；保持上游单机求解的 sum/min 目标。"""
import numpy as np

def rate_matrix(gain_db,total_tx_dbm=23.,total_bw_hz=20e6,noise_figure_db=7.):
    """正交均分带宽及功率，返回 Mbps；输入为用户×候选点矩阵。"""
    g=np.asarray(gain_db,dtype=float)
    assert g.ndim==2 and g.shape[0]>0 and np.isfinite(g).all()
    m=g.shape[0]
    bw=total_bw_hz/m
    noise=-174+10*np.log10(bw)+noise_figure_db
    return bw*np.log2(1+10**((total_tx_dbm-10*np.log10(m)+g-noise)/10))/1e6

def select_site(rate,criterion='sum_rate',allowed=None,threshold_mbps=5.):
    """使用当前传入的容量矩阵进行单机选址；不缓存，杜绝旧地图复用。"""
    r=np.asarray(rate,dtype=float)
    assert r.ndim==2 and np.isfinite(r).all()
    ids=np.arange(r.shape[1]) if allowed is None else np.flatnonzero(np.asarray(allowed,dtype=bool))
    if not len(ids):raise ValueError('没有可达候选点')
    v=r[:,ids]
    if criterion=='sum_rate': return int(ids[np.argmax(v.sum(0))])
    if criterion=='max_min_rate': return int(ids[np.argmax(v.min(0))])
    if criterion=='coverage':return int(ids[np.lexsort((v.mean(0),(v>=threshold_mbps).sum(0)))[-1]])
    raise ValueError(criterion)

def static_precheck(coarse,fine,threshold_mbps=5.):
    """用同一个覆盖目标分别选粗图和全知机位，仅在真实图评价。"""
    c,f=rate_matrix(coarse),rate_matrix(fine)
    a=select_site(c,'coverage',threshold_mbps=threshold_mbps)
    b=select_site(f,'coverage',threshold_mbps=threshold_mbps)
    ca,cb=np.mean(f[:,a]>=threshold_mbps),np.mean(f[:,b]>=threshold_mbps)
    return dict(coarse_idx=a,fine_idx=b,coarse_coverage=float(ca),fine_coverage=float(cb),
                gap_pp=float(100*(cb-ca)),coarse_mean_mbps=float(f[:,a].mean()),
                fine_mean_mbps=float(f[:,b].mean()))

def self_test():
    """最小解析矩阵测试：总速率与最小速率选择不同位置。"""
    r=np.array([[9.,5.,1.],[1.,4.,2.]])
    assert select_site(r,'sum_rate')==0
    assert select_site(r,'max_min_rate')==1
    assert select_site(r,'sum_rate',allowed=[False,True,True])==1
    print('NumPy deployment baseline: PASS')

if __name__=='__main__':self_test()
