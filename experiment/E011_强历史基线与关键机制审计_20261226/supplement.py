from confirm import *
import jointdp
class MovingSLF(Mobile):
 def predict(self):
    """移动链路按采样坐标聚合，为SLF累计原始充分统计。"""
    if not getattr(self,'allslf',False):return super().predict()
    if self._cached_version==self.map_version:return self._pred_gain,self._pred_std
    h,b,_=self._compute_current_voxel_sufficient_stats()
    h+=self.H_world
    h.flat[::self.n_vox+1]+=12
    mu=np.maximum(self.g0,-140)+(self.A_vox@np.linalg.solve(h,b+self.b_world)).reshape(self.g0.shape)
    sd=18*np.sqrt(np.clip((self.A2_vox@(12/np.diag(h)))/np.maximum(self.a2_rowsum,1e-9),0,1)).reshape(mu.shape)
    self._pred_gain,self._pred_std,self._cached_version=mu,sd,self.map_version
    return mu,sd
def scenarios(stage):
 """每次仅改变一个反馈或物理参数。"""
 if stage=='joint':
    for mv,band in [(0,15),(1,15),(2,15),(2,10),(2,0)]:
        for label,m,opt in main:
            if label in [H,R,C,'SpatialKernel','DirectObsOnly',sl,'Guard']:
                yield f'{mv}_{band}_{label}',m,dict(**opt,band=band,moving=mv)
 if stage=='utility':
    for band in (10,15):
        for typ in ['blind','post','pre','hard','tie','risk','prob','expected']:
            yield f'{band}_{typ}',H,dict(band=band,blind=typ=='blind',utility=typ)
 if stage=='cost':
    for label,m,opt in main:
        if label in [H,R,sl,'SpatialKernel','Guard','QuietSLF','Equal']:
            for cost in [.004,.04,.1,.2]:
                yield label+'_'+str(cost),m,dict(**opt,cost=cost)
 if stage=='stress':
    for key,values in dict(width=[1,2,4,8,15],delay=[0,2,4,6,10],noise=[0,2,4,6],loss=[0,.2,.4,.6]).items():
        for v in values:
            for label,m,opt in main:
                if label in ([H,R,'Guard',sl,'SpatialKernel'] if key=='width' else [R,'Guard']):
                    yield f'{key}_{v}_{label}',m,dict(opt,**{key:v})
    for k,values in dict(XY=[25,50,100],Z=[10,15,30],Age=[0,.5,.7,.9,1],Fixed=[0,.25,.45,.7,1],Ridge=[4,12,36],Smooth=[0,2.5,5],Local=[17,34,68]).items():
        for v in values:yield f'{k}_{v}',f'{k}:{v}',guard
    for k,values in dict(risk=[0,.5,1,1.5],explore=[0,.5,1,1.5],hyst=[0,.5,1,2],temp=[.25,.5,.85,1.5,2]).items():
        for v in values:yield f'{k}_{v}',H,dict(guard,band=15 if k=='temp' else 0,**{k:v})
def one(j):
 """按公平配置执行并复用检查点。"""
 def factory(*a,**k):
    """为移动历史SLF启用无遗忘统计。"""
    obj=MovingSLF(*a,**k)
    obj.allslf=j[5]==sl
    if obj.allslf:obj.rho_age=1.
    return obj
 loop.Mobile=factory
 job(j)
def suite(city,stages,n):
 """按资源余量选择并发。"""
 with get_context('spawn').Pool(n,initializer=sim.init,initargs=(city,)) as pool:
    for stage in stages:
        seq=orders if stage!='stress' else ['012','120','201']
        jobs=[(city,stage,o,27300+i%4,*a) for i,o in enumerate(seq) for a in scenarios(stage)]
        for i,_ in enumerate(pool.imap_unordered(one,jobs)):
            if i%120==0:print(city,stage,i,len(jobs),flush=True)
def dp(city):
 """保存移动联合上界。"""
 sim.init(city)
 rows=[]
 for mv,band in [(0,15),(1,15),(2,15),(2,10),(2,0)]:
    for o,u,path in jointdp.solve(sim.env,sim.start,sim.strong if mv==2 else sim.dr,sim.bh,{10:0,15:1,0:None}[band],mv):
        rows.append(dict(city=city,order=o,moving=mv,band=band,Q=u/2700))
        save(Y/f'{city}_{o}_{mv}_{band}.json',path)
 table(Y/f'{city}_联合上界.csv',rows)
if __name__=='__main__':
 n=int(sys.argv[1])
 for city in cities:
    suite(city,sys.argv[2:],n)
    if 'joint' in sys.argv:dp(city)
