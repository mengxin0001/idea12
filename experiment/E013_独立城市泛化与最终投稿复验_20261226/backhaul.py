from native import *
def backhaul(city):
 """基站在室外点上方25米，复用同频物理参数，回传带宽另算。"""
 path=Z/city
 g=np.load(path/'geometry.npz')
 q=g['grid'];pool=g['pool'];offset=g['offset']
 targets=np.vstack([q,q[g['edges']].mean(1)])+offset
 s=pool[np.linalg.norm(pool[:,:2]-[-120,120],axis=1).argmin()]+[0,0,23.5]
 out=dict(site=s)
 folder=root.parent/'idea8/data/cross_city_v1/scenes'/city.replace('_rt','')
 for label,file in zip(['coarse','fine'],['drop20','scene']):
    gain,los,no=rt.solve(scene(folder/(file+'.xml')),(s+offset)[None],targets,samples=32768,chunk=1,cap=131072)
    out[label+'_gain_db']=gain[0].astype(float)
    out[label+'_no_path']=no[0]
    out[label+'_los']=los[0]
 np.savez_compressed(path/'backhaul.npz',**out)
if __name__=='__main__':
 for c in sys.argv[1:]:backhaul(c)
