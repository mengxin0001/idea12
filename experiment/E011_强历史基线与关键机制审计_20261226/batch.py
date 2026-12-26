from loop import *
from multiprocessing import get_context
sl='SLF_AllHistory'
gp='GPR_6D_AllHistory'
baselines=[H,R,'SpatialKernel','DirectObsOnly',C,'Equal','Fixed','Age:1','SLF_Current',sl,'SLF_Decay','GPR_6D_Current',gp,'GPR_6D_Decay','GPR_Mat','Kernel_6D_History','Kernel_6D_Decay','Mean','Nearest','Block']
ablation=['FlatReset','Flat','Flat400','NoLocalReset','NoLocal','Smooth:0','NoAnchor','Ignore','FixedCensor','Shuffle','Trust','Joint']
control=dict(NoRisk=dict(risk=0),NoExplore=dict(explore=0),NoLock=dict(lock=0),NoHyst=dict(hyst=0),NoObs=dict(noobs=True),Average=dict(avg=True),Endpoint=dict(transit=0),Short=dict(short=True),Greedy=dict(greedy=True),Unified=dict(unified=True),Gate=dict(gate=True),Exploit=dict(exploit=True),Const=dict(constant=True),Cost=dict(cost=.08))
def cases(stage):
 """预定义开发、验证和确认矩阵。"""
 if stage=='dev':
    for m in baselines+ablation+[gp+':18',gp+':68',sl+':4',sl+':36','SLF_Decay:12:.45','SLF_Decay:12:.9','Fixed:.25','Fixed:.7']:
        yield m,m,dict(gate=True,exploit=True) if m=='Joint' else {}
    for name,opt in control.items():yield name,H,opt
    for m in [R,'NoLocal','SpatialKernel']:yield m+'NR',m,dict(risk=0)
 if stage=='bh':
    for band in [5,10,12.5,15,20,0,-3,-5,-7,-9,-11,-13,-15]:
        for u in (['blind','post','pre','hard','tie','risk','prob','expected'] if band in (10,15) else ['pre','hard','expected']):
            yield str(band)+'_'+u,H,dict(band=band,utility=u,blind=u=='blind')
def job(j):
 """断点续跑，每个压缩文件独立提交。"""
 city,stage,order,seed,name,m,opt=j
 folder=Y/stage/city
 folder.mkdir(exist_ok=True,parents=True)
 dest=folder/f'{order}_{seed}_{name.replace(":","~")}.gz'
 if dest.exists():return
 a,b=episode(order,seed,m,opt)
 with gzip.open(dest.with_suffix('.part'),'wt',compresslevel=2) as f:dump(f,[j,a,b])
 dest.with_suffix('.part').replace(dest)
def run(stage,seq,arms,n=2):
 """进程内固定同一城区避免缓存跨图复用。"""
 for city in cities:
    jobs=[(city,stage,o,s,*x) for o,s in seq for x in arms]
    with get_context('spawn').Pool(n,initializer=sim.init,initargs=(city,)) as pool:
        for i,_ in enumerate(pool.imap_unordered(job,jobs)):
            if i%60==0:print(stage,city,i,len(jobs),flush=True)
if __name__=='__main__':
 for stage in sys.argv[1:]:
    run(stage,list(zip(['012','120','201'],[27101,27102,27103])),list(cases(stage)))

