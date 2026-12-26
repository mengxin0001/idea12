"""独立新坐标的十批热点实验。"""
from native import *
def campaigns(city):
 """五种热点过程，不使用链路增益筛选。"""
 path=Z/city
 if city=='boston_new':files=[root/'data/e001/geometry'/k/'scene.xml' for k in ['coarse','fine']]
 elif city=='cambridge_new':files=[root.parent/'CKM-Prior-Maps/CambridgeMain'/k/'scene.xml' for k in ['geo2sigmap_scene','geo2sigmap_truth_citygis']]
 else:files=[root.parent/'idea8/data/cross_city_v1/scenes'/city.replace('_rt','')/k for k in ['drop20.xml','scene.xml']]
 g=np.load(path/'geometry.npz')
 q=g['grid'];pool=g['pool'];offset=g['offset']
 targets=np.vstack([q,q[g['edges']].mean(1)])+offset
 scenes=[scene(f) for f in files]
 for seq in range(11,16):
    file=path/f'{seq}.npz'
    if file.exists():continue
    rng=np.random.default_rng(70900+seq)
    users=[]
    used=np.zeros(len(pool),bool)
    for w in range(10):
        center={11:[0,0],12:[-120+w*26,25],13:[[-100,-90],[100,-80],[0,110]][w%3],14:[125*(-1)**w,100*(-1)**(w//2)],15:[0,0]}[seq]
        prob=np.exp(-np.sum((pool[:,:2]-center)**2,axis=1)/(2*38**2))
        prob[used]=0
        k=7 if seq==15 and w else 0
        chosen=rng.choice(len(pool),15-k,replace=False,p=prob/prob.sum())
        used[chosen]=True
        users.append(np.vstack([users[-1][:k],pool[chosen]]) if k else pool[chosen])
    users=np.array(users)
    result=dict(users=users)
    for label,s in zip(['coarse','fine'],scenes):
        y,l,_=rt.solve(s,users.reshape(-1,3)+offset,targets,samples=32768,chunk=15,cap=131072)
        result[label]=y.astype(float).reshape(10,15,-1)
        result[label+'_los']=l.reshape(10,15,-1)
    np.savez_compressed(file,**result)
    print(city,seq,flush=True)
if __name__=='__main__':campaigns(sys.argv[1])
