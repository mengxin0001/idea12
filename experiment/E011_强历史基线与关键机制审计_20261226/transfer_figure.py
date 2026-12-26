"""追踪预先固定的 012、27300 个案，记录跨批空间支持。"""
from plots import *
from models import Field
from matplotlib.colors import TwoSlopeNorm
def draw():
 """把第一批真实送达射线、历史系数与第二批坐标投影至共同水平坐标。"""
 sim.init('boston')
 e,v=sim.env[:2]
 j,a,b=json.load(gzip.open(Y/'confirm/boston/012_27300_mixed_persist.gz'))
 _,r,_=json.load(gzip.open(Y/'confirm/boston/012_27300_mixed_reset.gz'))
 model=Field(H)
 def view(e):
    """构造无精图的地图输入。"""
    return sim.public(e,e.coarse_gain_db,e.gt_xyz,e.coarse_edge_mid_gain_db,None)
 model.start_wave(0,view(e))
 rays=[]
 for p in b[:10]:
    node=p['node']
    for u,z in zip(p['users'],p['db']):
        if z is None:continue
        start=e.abs_grid_xyz[node]
        end=e.gt_xyz[u]
        model.ingest_reports([MeasurementReport(p['t'],p['delivery'],0,e.layout_id,node,tuple(start),u,tuple(end),z,u in p['censored'],False)])
        rays.append(dict(t=p['t'],node=node,user=u,db=z,censored=u in p['censored'],qx=start[0],qy=start[1],qz=start[2],px=end[0],py=end[1],pz=end[2]))
 model.start_wave(1,view(v))
 beta=model.w_world_only.reshape(6,8,8)
 table(Z/'历史射线个案.csv',rays)
 np.savez_compressed(Z/'体素迁移个案.npz',beta=beta,q=e.abs_grid_xyz,old=e.gt_xyz,new=v.gt_xyz)
 f,ax=axes(3,2.72)
 for x in ax:
    x.set_aspect('equal')
    x.set(xlim=(-200,200),ylim=(-200,200),xticks=[-150,0,150],yticks=[-150,0,150],xlabel='East (m)')
 ax[0].set_ylabel('North (m)')
 for p in rays:ax[0].plot([p['qx'],p['px']],[p['qy'],p['py']],color=colors[1],alpha=.24,lw=.7)
 ax[0].scatter(*e.gt_xyz[:,:2].T,s=10,marker='o',color=colors[2],label='Group 1')
 ax[0].set_title('(a) Delivered reports')
 ax[0].legend(frameon=False,loc='lower left')
 mx=max(abs(beta[1]).max(),.001)
 im=ax[1].imshow(beta[1],origin='lower',extent=(-200,200,-200,200),cmap='RdBu',vmin=-mx,vmax=mx)
 ax[1].set_title('(b) Field at 15–30 m')
 f.colorbar(im,ax=ax[1],orientation='horizontal',fraction=.05,pad=.05,label='Residual coefficient')
 ax[2].scatter(*v.gt_xyz[:,:2].T,s=10,marker='^',color=colors[3],label='Group 2')
 for y,label,c,ls in [(r,'Reset',0,'--'),(a,'Persist',2,'-')]:
    path=np.array([e.abs_grid_xyz[x['src']] for x in y if 60<=x['t']<120])
    ax[2].plot(*path[:,:2].T,ls,color=colors[c],lw=1.5,label=label)
 ax[2].legend(frameon=False,loc='lower left',fontsize=6)
 ax[2].set_title('(c) Second-group flights')
 finish(f,'11_geometry_transfer')
if __name__=='__main__':draw()
