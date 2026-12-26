from external import *
def longcase(args):
 """比较十批学习，附加第六批起一个街区半平面额外遮挡8 dB的压力情景。"""
 city,seq=args
 g,d=load_scene(city,min(15,seq))
 if seq==16:
    q=g['grid'];targets=np.vstack([q,q[g['edges']].mean(1)])
    d['fine'][5:,:,targets[:,0]>0]=np.maximum(-180,d['fine'][5:,:,targets[:,0]>0]-8)
 order='0123456789'
 for label,m,opt in main:
    if label in [H,R,C,'SpatialKernel','Equal','Fixed',sl,'SLF_Decay',gp,'Guard','GuardReset','Nearest5']:
        job((city,'campaign',order,27400+seq,label,m,opt))
 print(city,seq,flush=True)
if __name__=='__main__':
 with get_context('spawn').Pool(4) as workers:
    list(workers.imap_unordered(longcase,itertools.product(sys.argv[1:],range(11,17))))
