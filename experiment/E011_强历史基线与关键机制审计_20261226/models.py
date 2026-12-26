"""E011 等反馈竞争估计器。每条记录使用当时几何与粗参考。"""
from base11 import *
from world11 import WorldFieldCKM
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.linalg import solve_triangular
from e003_policies_and_runner import REQ_GAIN_5MBPS_DB as req

class Field(WorldFieldCKM):
 def __init__(self,name):
    """按预设名称建立估计器，控制与估计分别消融。"""
    tag,*args=name.split(':')
    self.tag=tag
    self.hist=[]
    k=dict(eta_base=.45)
    mode={R:'VoxelSpatial_Reset',C:'CoarseOnly','SpatialKernel':'SpatialOnly','DirectObsOnly':'DirectObs','FlatReset':'VoxelSpatial_Reset','NoLocalReset':'VoxelSpatial_Reset'}.get(tag,'VoxelSpatial_Persist')
    if tag.startswith('Flat'):k.update(nx=20 if tag=='Flat400' else 8,ny=20 if tag=='Flat400' else 8,z_edges=np.array([0.,90.]))
    if tag=='Equal':k.update(eta_mode='fixed',eta_base=1.,rho_age=1.)
    if tag=='Fixed':k.update(eta_mode='fixed',eta_base=float(args[0]) if args else .45)
    if tag=='Age':k.update(rho_age=float(args[0]))
    if tag=='Ridge':k.update(slf_lambda=float(args[0]))
    if tag=='Local':k.update(spatial_len_xy=float(args[0]))
    if tag=='XY':k.update(nx=int(400/float(args[0])),ny=int(400/float(args[0])))
    if tag=='Z':k.update(z_edges=np.arange(0,91,float(args[0])))
    if tag=='FixedCensor':k.update(censor_mode='legacy_exact_140')
    if tag.startswith('SLF'):
        k.update(eta_mode='fixed',eta_base=1.,rho_age=1. if 'All' in tag else float(args[1]) if len(args)>1 else .7,slf_lambda=float(args[0]) if args else 12.)
        if 'Current' in tag:mode='VoxelSpatial_Reset'
    self.scale=float(args[0]) if args else 34.
    self.lz=float(args[0]) if tag=='Smooth' else 2.5
    super().__init__(mode=mode,**k)
 def start_wave(self,w,v):
    """仅保留世界统计或带时间戳的共享样本。"""
    super().start_wave(w,v)
    if 'Current' in self.tag:self.hist=[]
    if self.tag.startswith('NoLocal'):self.K_sp=np.zeros_like(self.K_sp)
    if self.tag=='Shuffle' and w:
        rng=np.random.default_rng(251+w)
        idx=np.flatnonzero(np.diag(self.H_world)>0)
        self.b_world[idx]=rng.permutation(self.b_world[idx])
        self.w_world_only,_=self._solve_active_ridge(self.H_world,self.b_world)
 def ingest_reports(self,reports):
    """记录六维位置，删失只约束高于检测限的预测。"""
    if self.tag=='Ignore':reports=[p for p in reports if not p.is_censored]
    if self.tag.startswith(('GPR_','Kernel','Mean','Nearest','Block')):
        for p in reports:
            g=max(-140.,float(self._wave_g0_cache[p.wave_id][p.user_id,p.uav_node]))
            r=p.meas_db-g
            self.hist.append((tuple(p.uav_xyz)+tuple(p.user_xyz),min(0.,r) if p.is_censored else r,p.wave_id,p.is_censored))
    return super().ingest_reports(reports)
 def _compute_eta_eff(self,ev,h,y):
    """用已到检测的门限预测误差对原连续一致性权重作收缩。"""
    a=super()._compute_eta_eff(ev,h,y)
    if a and h.any() and self.tag in ['Trust','Joint']:
        g=np.maximum(self.g0[h],-140)
        z=np.clip(self.A_vox[h.ravel()]@self.w_world_only,-40,40)
        b=y[h]>=req
        delta=(ndtr((g-req)/12)-b)**2-(ndtr((g+z-req)/12)-b)**2
        a*=np.exp(np.clip(4*delta.sum()/(12+len(b)),-1, .4))
    return a
 def predict(self):
    """精确GP或核回归，按块处理候选，使用重复观测等价压缩。"""
    if self._cached_version==self.map_version:return self._pred_gain,self._pred_std
    if self.tag.startswith('SLF'):
        h,b,_=self._compute_current_voxel_sufficient_stats()
        h+=self.H_world
        h.flat[::self.n_vox+1]+=self.slf_lambda
        beta=np.linalg.solve(h,b+self.b_world)
        mu=np.maximum(self.g0,-140)+(self.A_vox@beta).reshape(self.g0.shape)
        sd=18*np.sqrt(np.clip((self.A2_vox@(self.slf_lambda/np.diag(h)))/np.maximum(self.a2_rowsum,1e-9),0,1)).reshape(mu.shape)
    elif self.hist:
        obs={}
        for x,y,w,c in self.hist:
            wt=(.7 if 'Decay' in self.tag else 1.)**(self.cur_wave_id-w)*(.16 if c else 1.)
            a,b=obs.get(x,(0.,0.))
            obs[x]=a+wt,b+wt*y
        q=np.array(list(obs))
        weight,y=np.array(list(obs.values())).T
        y/=weight
        targets=np.c_[np.tile(self.view.abs_grid_xyz,(self.M,1)),np.repeat(self.view.gt_xyz,self.G,0)]
        def kernel(a,b):
            """各向同性平方指数或 Matérn 3/2。"""
            d=cdist(a,b,'sqeuclidean')/self.scale**2
            if 'Mat' in self.tag:
                r=np.sqrt(3*d)
                return (1+r)*np.exp(-r)
            return np.exp(-.5*d)
        if self.tag.startswith('GPR'):
            L=np.linalg.cholesky(324*kernel(q,q)+np.diag(4/weight))
            alpha=solve_triangular(L,y,lower=True)
        mu=np.maximum(self.g0,-140).copy()
        sd=np.full_like(mu,18.)
        for j in range(0,len(targets),4096):
            sl=slice(j,j+4096)
            v=targets[sl]
            if self.tag.startswith('GPR'):
                V=solve_triangular(L,324*kernel(q,v),lower=True)
                delta=alpha@V
                sd.flat[sl]=np.sqrt(np.maximum(324-(V*V).sum(0),0))
            elif self.tag=='Nearest':delta=y[cdist(q,v).argmin(0)]
            elif self.tag=='Mean':delta=np.average(y,weights=weight)
            else:
                k=(cdist(np.floor(q[:,3:5]/100),np.floor(v[:,3:5]/100))==0) if self.tag=='Block' else kernel(q,v)
                mass=weight@k
                delta=(weight*y)@k/(mass+.1)
                sd.flat[sl]=18/np.sqrt(1+mass)
            mu.flat[sl]=mu.flat[sl]+delta
    else:return super().predict()
    self._pred_gain,self._pred_std,self._cached_version=mu,sd,self.map_version
    return mu,sd
