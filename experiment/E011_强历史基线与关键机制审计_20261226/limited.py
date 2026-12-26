from confirm import *
Field=Literature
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
    left=opt['limit']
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
                us=(s//6*width+np.arange(width))%15
                draw=FeedbackDraw(seed,t,us)
                true=interp(data,i,s,data['fine'][:,:,node]) if moving else e._fine_gain_db[:,node]
                packet=dict(t=t,node=node,users=us.tolist(),delivery=t+delay,db=[],censored=[],dropped=[])
                for u in us.tolist():
                    y=float(true[u])+draw.normal(0,opt.get('noise',2))
                    censored=y < -130 or (true[u]<=-179 if moving else e._fine_no_path_mask[u,node])
                    samples[t,u]=float(g[u,node])
                    if draw.random()<loss:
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
                current=float((user_rates_mbps(np.array([-140. if p.is_censored else p.meas_db for p in here]))>=5).mean())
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
            # 在动作执行前对所有策略实施同一累计里程上限。
            flight=float(np.linalg.norm(e.abs_grid_xyz[nxt]-e.abs_grid_xyz[node]))
            if flight>left:nxt=goal=node
            else:left-=flight
            if nxt==node:dt=min(room,2)
            else:
                dt=int(e.edge_duration_s[e.graph['edge_lookup'][node,nxt]])
                current=None
            x=dict(t=t,src=int(node),dst=int(nxt),goal=int(goal),dt=dt,due=len(arrived),ms=ms,eta=getattr(field,'_last_eta_eff',0.))
            a.append(x)
            if not moving:
                actual=e._fine_gain_db
                valid=e.planning_mask
                pred=(mu>=req).sum(0)
                truth=(actual>=req).sum(0)
                x.update(pred=int(pred[node]),true=int(truth[node]),pg=int(pred[goal]),tg=int(truth[goal]),best=int(truth[valid].max()),rank=int(1+(truth[valid]>truth[goal]).sum()))
                if s==0 or arrived:
                    err=(np.maximum(mu,-140)-np.maximum(actual,-140))[:,valid]
                    x.update(mae=abs(err).mean(),rmse=np.sqrt((err**2).mean()),brier=((ndtr((mu-req)/np.maximum(sd,.01))[:,valid]-(actual[:,valid]>=req))**2).mean(),hist=field.H_world.nbytes+field.b_world.nbytes+len(field.hist)*72)
            node,t=nxt,t+dt
    fine=capmap(band,'fine')
    for x in a:
        t,u,v,d=[x[k] for k in ('t','src','dst','dt')]
        i=int(order[t//60])
        e=env[i]
        j=u if u==v else e.G+e.graph['edge_lookup'][u,v]
        g=interp(data,i,t%60+d/2,data['fine'][:,:,j]) if moving else dr['fine'][i,:,j]
        raw=user_rates_mbps(g)
        r=cap_access_rates(raw,fine[j]) if band else raw
        delta=e.abs_grid_xyz[u]-e.abs_grid_xyz[v]
        x.update(cov=float((r>=5).mean()),rate=r.mean(),p5=np.percentile(r,5),m=np.linalg.norm(delta),vert=abs(delta[2]),hor=np.linalg.norm(delta[:2]),cut=raw.sum()-r.sum(),rates=r.tolist(),proportional=float((raw*min(1,fine[j]/max(raw.sum(),1e-8))>=5).mean()) if band else float((r>=5).mean()))
    return a,b
def limited(task):
 """以同样的硬上限结算，不依赖事后挑选路径。"""
 city,o,seed,name,m,opts=task
 a,b=episode(o,seed,m,opts)
 total=sum(x['m'] for x in a)
 assert total<=opts['limit'] and len(b)==30
 row=dict(city=city,order=o,seed=seed,method=name,limit=opts['limit'],Q=sum(x['dt']*x['cov'] for x in a)/180,D=total,received=sum(x['due'] for x in a))
 p=Y/'limited'/city/'raw'
 p.mkdir(parents=True,exist_ok=True)
 with gzip.open(p/f"{o}_{seed}_{name}_{opts['limit']}.gz",'wt') as f:dump(f,[row,a,b])
 return row
if __name__=='__main__':
 rows=[]
 for city in cities:
    jobs=[(city,o,28100+i,name,m,dict(opt,limit=limit)) for i,o in enumerate(orders) for name,m,opt in main if name in [H,R,sl,'SpatialKernel','Nearest5','Guard','GuardReset'] for limit in [300,500,700,900]]
    with get_context('spawn').Pool(4,initializer=sim.init,initargs=(city,)) as pool:rows.extend(pool.map(limited,jobs))
    table(Z/'同飞行硬预算.csv',rows)
    print(city,len(rows),flush=True)

