"""同坐标复验。用户、终端、位移及采样点均读取首次冻结版本。"""
from native import *
def retrace(city):
 """全场复算，避免混用不同传播求解器。"""
 folder=root.parent/'idea8/data/cross_city_v1/scenes'/city
 scenes=[scene(folder/(x+'.xml')) for x in ['drop20','scene']]
 src=Z/city
 out=Z/(city+'_rt')
 out.mkdir(exist_ok=True)
 g=dict(np.load(src/'geometry.npz'))
 np.savez_compressed(out/'geometry.npz',**g)
 q=g['grid']
 offset=g['offset']
 targets=np.vstack([q,q[g['edges']].mean(1)])+offset
 for f in sorted(src.glob('*.npz')):
    if f.stem=='geometry' or (out/f.name).exists():continue
    a=dict(np.load(f))
    p=a['positions'] if 'positions' in a else a['users'].reshape(-1,3)
    result={k:v for k,v in a.items() if k in ['user','positions','users']}
    for label,s in zip(['coarse','fine'],scenes):
        y,l,_=rt.solve(s,p+offset,targets,samples=32768,chunk=15,cap=131072)
        result[label]=y.astype(float).reshape(a[label].shape)
        result[label+'_los']=l.reshape(a[label].shape)
    np.savez_compressed(out/f.name,**result)
if __name__=='__main__':retrace(sys.argv[1])
