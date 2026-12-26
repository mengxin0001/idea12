"""每个布局选一个几何可达远端，不依靠精细信道。"""
from physical13 import *
def trace(city,i):
 """每0.5秒原生求射线，含全部合法边中点。"""
 folder=root.parent/'idea8/data/cross_city_v1/scenes'/city
 path=Z/city
 dst=path/f'walk{i}.npz'
 if dst.exists():return
 g=np.load(path/'geometry.npz')
 p=np.load(path/'0.npz')['users'][i]
 q=g['grid']
 offset=g['offset']
 targets=np.vstack([q,q[g['edges']].mean(1)])+offset
 fine=scene(folder/'scene.xml')
 pool=g['pool']
 candidates=[]
 for u,a in enumerate(p):
    dist=np.linalg.norm(pool-a,axis=1)
    v=pool[(dist>12)&(dist<=70)]
    if not len(v):continue
    ok=rt.visible(fine,np.tile(a+offset,(len(v),1)),v+offset)
    for end in v[ok]:candidates.append((np.linalg.norm(end-a),u,end))
 for _,u,end in sorted(candidates,key=lambda x:-x[0]):
    pos=np.linspace(p[u],end,121)
    if (ground(fine,pos[:,:2]+offset[:2])<pos[:,2]+offset[2]-1).all():break
 else:raise ValueError('无可走路径')
 out=dict(user=u,positions=pos)
 for label,s in [('fine',fine),('coarse',scene(folder/'drop20.xml'))]:
    y,l,_=rt.solve(s,pos+offset,targets)
    out[label]=y
    out[label+'_los']=l
 np.savez_compressed(dst,**out)
 print(city,i,u,flush=True)
if __name__=='__main__':trace(sys.argv[1],int(sys.argv[2]))
