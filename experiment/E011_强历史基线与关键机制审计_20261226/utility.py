from models import *
import path11
def score(mu,sd,cap,opt):
 """有限容量下硬计数、概率截断和泊松二项递推。"""
 typ=opt.get('utility','pre')
 sd=sd*opt.get('risk',1.)
 if typ=='pre':return path11.original(mu,sd,cap)
 if typ=='post':return sim.legacy.risk_utility(mu,sd,cap)
 n=len(mu)
 K=n if cap is None else np.floor((cap+1e-12)/5)
 r=user_rates_mbps(mu)
 actual=np.minimum((r>=5).sum(0),K)/n
 if typ=='hard':return actual,actual
 if typ in ['tie','risk']:
    def tie(a):
        """只替换首项，保留原次级项。"""
        soft=(1/(1+np.exp(-np.clip((a-5)/.85,-30,30)))).sum(0)
        return path11.aligned_backhaul_utility(a,cap)+(np.minimum((a>=5).sum(0),K)-np.minimum(soft,K))/n
    return (tie(r) if typ=='tie' else .55*tie(r)+.45*tie(user_rates_mbps(mu-.5*sd))),actual
 p=ndtr((mu-req)/np.maximum(sd,1e-6))
 if typ=='prob':return np.minimum(p.sum(0),K)/n,actual
 f=np.zeros((n+1,p.shape[1]))
 f[0]=1.
 for i,x in enumerate(p):
    f[1:i+2]=f[1:i+2]*(1-x)+f[:i+1]*x
    f[0]*=1-x
 return (f*np.minimum(np.arange(n+1)[:,None],K)).sum(0)/n,actual
