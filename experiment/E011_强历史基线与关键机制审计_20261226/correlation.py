from models import *
from loop import capmap
from scipy.stats import spearmanr
from utility import score
from numpy.polynomial.hermite import hermgauss
def distribution(p,K):
 """独立伯努利的截断期望。"""
 f=np.zeros((len(p)+1,p.shape[1]));f[0]=1.
 for i,x in enumerate(p):
    f[1:i+2]=f[1:i+2]*(1-x)+f[:i+1]*x
    f[0]*=1-x
 assert np.max(abs(f.sum(0)-1))<1e-9
 return (f*np.minimum(np.arange(len(f))[:,None],K)).sum(0)
def run(city):
 """第一批未观测候选。仅改变用户间共同高斯因子。"""
 sim.init(city)
 rows=[]
 for i,e in enumerate(sim.env):
    v=sim.public(e,e.coarse_gain_db,e.gt_xyz,e.coarse_edge_mid_gain_db,None)
    a=Field(H);a.start_wave(0,v)
    mu,sd=a.predict()
    ix=e.planning_mask
    mu=mu[:,ix];sd=sd[:,ix]
    z=(mu-req)/sd
    x,w=hermgauss(16)
    for band in [5,10,12.5,15,20]:
        c=capmap(band,'coarse')[:e.G][ix]
        k=np.floor((c+1e-12)/5)
        actual=np.minimum((e._fine_gain_db[:,ix]>=req).sum(0),np.floor((capmap(band,'fine')[:e.G][ix]+1e-12)/5))
        independent=distribution(ndtr(z),k)
        clipped=np.minimum(ndtr(z).sum(0),k)
        assert (independent<=clipped+1e-8).all()
        for rho in [0,.25,.5]:
            expected=sum(b*distribution(ndtr((z+np.sqrt(2*rho)*t)/np.sqrt(1-rho)),k) for t,b in zip(x,w))/np.sqrt(np.pi)
            rows.append(dict(city=city,layout=i,band=band,rho=rho,jensen=(clipped-independent).mean(),change=(expected-independent).mean(),countMAE=abs(actual-expected).mean(),rank=spearmanr(actual,expected).statistic,regret=actual.max()-actual[expected.argmax()]))
 return rows
if __name__=='__main__':table(Z/'共同因子敏感性.csv',sum([run(c) for c in cities],[]))
