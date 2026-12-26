from confirm import *
from models import user_rates_mbps as original_rates
import utility
from scipy.special import expit
from maps10 import Mobile
import path11 as route
from time import perf_counter_ns
from types import SimpleNamespace
from e003_policies_and_runner import select_next_node_v4_service_value
def capmap(band,label):
    """用存档回传增益按噪声带宽折算。"""
    if not band:return None
    if band<0:return np.full_like(sim.bh[label+'_gain_db'],-band*5.,dtype=float)
    g=sim.bh[label+'_gain_db']
    v=33+g+174-10*np.log10(band*1e6)-7
    return np.where(sim.bh[label+'_no_path'],0,.65*band*np.minimum(6,np.log2(1+10**(np.clip(v,-120,120)/10))))
def episode(order,seed,m,opt,parent=None,fork=0):
    """等时钟模拟。分叉前逐步强制父动作，重建真实已得历史。"""
    env,start,dr=sim.env,sim.start,sim.dr
    n=opt['users']
    target=opt['target']
    def rates(g):
        """总功率带宽固定或人均固定。"""
        return original_rates(g,total_users=15 if opt['fixed'] else n)
    def score(mu,sd,cap,opts):
        """调整速率门槛与带宽，统一部署规划器。"""
        def site(a):
            """按新门槛生成服务积分。"""
            return expit((a-target)/.85).mean(0)+.015*np.tanh(a.mean(0)/10)+.010*np.tanh(np.percentile(a,5,axis=0)/5)
        return .55*site(rates(mu))+.45*site(rates(mu-.5*sd)),(rates(mu)>=target).mean(0)
    utility.score=score
    route.policy=opt
    moving=opt.get('moving',0)
    data=sim.strong if moving==2 else dr
    band=opt.get('band',0)
    cap=None if opt.get('blind') else capmap(band,'coarse')
    width,loss=opt.get('width',4),opt.get('loss',.2)
    delay=opt.get('delay',2)
    mode={C:'CoarseOnly',R:'VoxelSpatial_Reset','SpatialKernel':'SpatialOnly','DirectObsOnly':'DirectObs'}.get(m,'VoxelSpatial_Persist')
    field=Mobile(mode,eta_base=.45) if moving else Field(m)
    a,b,z=[],[],[]
    pending=[]
    node=start[int(order[0])]
    for w,i in enumerate(map(int,order)):
        e=env[i]
        t,goal,current=60*w,node,None
        field.gamma=1.
        samples={}
        while t<60*(w+1):
            s=t%60
            if moving:
                coarse=interp(data,i,s,data['coarse'])
                g,mid=coarse[:,:e.G],coarse[:,e.G:]
                pos=interp(data,i,s,data['users'])
            else:g,mid,pos=e.coarse_gain_db,e.coarse_edge_mid_gain_db,e.gt_xyz
            if not s or moving:
                v=sim.public(e,g,pos,mid,cap)
                if not s:
                    field.start_wave(w,v)
                    planner=route.RoutePlanner(v,e.graph,None if opt.get('avg') else mid,cap)
                elif moving:
                    planner.mid,planner.g0=mid,g
            if t%6==0:
                us=(s//6*width+np.arange(width))%n
                noise=np.random.default_rng([seed,t,0]).standard_normal(n)
                drops=np.random.default_rng([seed,t,1]).random(n)
                true=interp(data,i,s,data['fine'][:,:,node]) if moving else e._fine_gain_db[:,node]
                packet=dict(t=t,node=node,users=us.tolist(),delivery=t+delay,db=[],censored=[],dropped=[])
                for u in us.tolist():
                    y=float(true[u])+noise[u]*2
                    censored=y < -130 or (true[u]<=-179 if moving else e._fine_no_path_mask[u,node])
                    samples[t,u]=float(g[u,node])
                    if drops[u]<loss:
                        packet['dropped'].append(u)
                        packet['db'].append(None)
                        continue
                    if censored:
                        packet['censored'].append(u)
                        y=-130.
                    packet['db'].append(y)
                    pending.append(MeasurementReport(t,t+delay,w,v.layout_id,node,tuple(v.abs_grid_xyz[node]),u,tuple(pos[u]),y,bool(censored),False))
                b.append(packet)
            arrived=[p for p in pending if p.deliver_time_s<=t]
            pending=[p for p in pending if p.deliver_time_s>t]
            assert all(p.deliver_time_s<=t and not p.is_dropped for p in arrived)
            begin=perf_counter_ns()
            if moving:field.refresh(v,arrived,samples)
            field.ingest_reports(arrived)
            here=[p for p in arrived if p.uav_node==node and p.wave_id==w]
            if len(here)>=min(3,width) and not opt.get('noobs'):
                current=float((rates(np.array([-140. if p.is_censored else p.meas_db for p in here]))>=target).mean())
            mu,sd=field.predict()
            if opt.get('constant'):sd=np.full_like(mu,18.)
            args=(mu,sd,field.node_report_count,current,goal)
            if w<fork:
                p=parent[len(a)]
                assert (t,node)==(p['t'],p['src'])
                nxt,goal=p['dst'],p['goal']
            elif opt.get('greedy'):
                site=planner.services(mu,sd)[0]
                goal=int(np.where(e.planning_mask,site,-np.inf).argmax())
                nxt=node if goal==node else int(e.graph['next_hop'][node,goal])
                if nxt<0:nxt=node
            elif (w or opt.get('unified')) and not opt.get('short'):
                nxt,goal=planner.select(node,t,w,*args,6,60)
            else:
                x=(node,60-s,s,60,mu,sd,e.graph,*args[2:])
                nxt,goal=select_next_node_v4_service_value(*x) if not band and not opt.get('short') else route.aware_first(planner,*x)
            ms=(perf_counter_ns()-begin)/1e6
            room=6-t%6
            if nxt!=node and e.edge_duration_s[e.graph['edge_lookup'][node,nxt]]>room:nxt=node
            if nxt==node:dt=min(room,2)
            else:
                dt=int(e.edge_duration_s[e.graph['edge_lookup'][node,nxt]])
                current=None
            x=dict(t=t,src=int(node),dst=int(nxt),goal=int(goal),dt=dt,due=len(arrived),ms=ms,eta=getattr(field,'_last_eta_eff',0.))
            a.append(x)
            node,t=nxt,t+dt
    fine=capmap(band,'fine')
    for x in a:
        t,u,v,d=[x[k] for k in ('t','src','dst','dt')]
        i=int(order[t//60])
        e=env[i]
        j=u if u==v else e.G+e.graph['edge_lookup'][u,v]
        g=interp(data,i,t%60+d/2,data['fine'][:,:,j]) if moving else dr['fine'][i,:,j]
        raw=rates(g)
        r=cap_access_rates(raw,fine[j]) if band else raw
        delta=e.abs_grid_xyz[u]-e.abs_grid_xyz[v]
        x.update(cov=float((r>=target).mean()),rate=r.mean(),p5=np.percentile(r,5),m=np.linalg.norm(delta),vert=abs(delta[2]),hor=np.linalg.norm(delta[:2]),cut=raw.sum()-r.sum(),rates=r.tolist(),proportional=float((raw*min(1,fine[j]/max(raw.sum(),1e-8))>=target).mean()) if band else float((r>=target).mean()))
    return a,b
def load_sweep(city):
 """额外序列提供扩容用户，分开考察资源、换人率、定位误差。"""
 from external import load_scene
 rows=[]
 for seq in range(3):
    g,data=load_scene(city,seq)
    other=dict(np.load(Z/city/f'{seq+4}.npz'))
    configs=[(n,5,f,0,0) for n in [5,10,15,20,30] for f in [0,1]]+[(15,t,0,0,0) for t in [2,8,10]]+[(15,5,0,k,0) for k in [4,8,11,15]]+[(15,5,0,0,x) for x in [1,3,5]]
    for n,target,f,keep,err in configs:
        for key in ['coarse','fine','users']:
            a=np.concatenate([data[key],other[key]],axis=1)[:,:n].copy()
            a[1:,:keep]=a[0,:keep]
            if key=='users' and err:a[:,:,:2]+=np.random.default_rng(890+seq).normal(size=(3,n,2))*err
            if sim.dr is data:sim.dr=data.copy()
            sim.dr[key]=a
        for i,e in enumerate(sim.env):
            e.layout_id=f'{city}_{seq}_{n}_{keep}_{err}_{i}'
            e.gt_xyz=sim.dr['users'][i]
            e.coarse_gain_db=sim.dr['coarse'][i,:,:e.G]
            e.coarse_edge_mid_gain_db=sim.dr['coarse'][i,:,e.G:]
            e._fine_gain_db=sim.dr['fine'][i,:,:e.G]
            e._fine_no_path_mask=e._fine_gain_db<=-179
            mask=e.planning_mask&(e.abs_grid_xyz[:,2]==45)
            sim.start[i]=int(np.where(mask,(original_rates(e.coarse_gain_db,total_users=15 if f else n)>=target).sum(0),-1).argmax())
        for label,m,opt in [(H,H,{}),(R,R,{}),('Guard',H,guard),('SpatialKernel','SpatialKernel',{})]:
            args=dict(users=n,target=target,fixed=f,unified=True,**opt)
            a,b=episode('012',27800+seq,m,args)
            row=dict(city=city,seq=seq,method=label,N=n,target=target,fixedPerUser=f,retained=keep,sigma=err,Q=sum(x['dt']*x['cov'] for x in a)/180,D=sum(x['m'] for x in a))
            rows.append(row)
            with gzip.open(folder/f'{seq}_{n}_{target}_{f}_{keep}_{err}_{label}.gz','wt') as fp:dump(fp,[row,a,b])
    table(Z/(city+'_负载.csv'),rows)
    print(city,seq,flush=True)
if __name__=='__main__':
 for c in sys.argv[1:]:
    folder=Y/'load'/c/'raw'
    folder.mkdir(exist_ok=True,parents=True)
    load_sweep(c)
