from supplement import *
def oldfork(j):
 """历史第三批双父分叉。波二同起点，从原日志可直接识别。"""
 city,o,s,parent,target,a,b=j
 d=Y/'archiveFork'/city
 d.mkdir(parents=True,exist_ok=True)
 dest=d/f'{o}_{s}_{parent}_{target}.gz'
 if dest.exists():return
 x,y=episode(o,s,target,{},a,2)
 assert [(t['node'],t['db']) for t in y[:20]]==[(t['node'],t['db']) for t in b[:20]]
 assert x[len([t for t in a if t['t']<120])]['src']==next(t['src'] for t in a if t['t']==120)
 if parent==target:assert [t['dst'] for t in a]==[t['dst'] for t in x]
 with gzip.open(dest.with_suffix('.part'),'wt',compresslevel=2) as f:dump(f,[(city,'archiveFork',o,s,parent+'_'+target,target,dict(parent=parent,fork=2)),x,y])
 dest.with_suffix('.part').replace(dest)
def extend(city):
 """增补全部四个噪声种子。原六对效用集作为其子集不重复入表。"""
 folder=out/city
 tasks=[]
 with (folder/'账本.csv').open(encoding='utf-8-sig') as file,gzip.open(folder/'动作.jsonl.gz') as fa,gzip.open(folder/'反馈.jsonl.gz') as fb:
    for r,a,b in zip(csv.DictReader(file),fa,fb,strict=True):
        if r['case']=='static' and r['budget']=='drop' and r['method'] in [H,R]:
            for m in [H,R]:tasks.append((city,r['order'],int(r['seed']),r['method'],m,json.loads(a)[1],json.loads(b)[1]))
 assert len(tasks)==96
 with get_context('spawn').Pool(4,initializer=sim.init,initargs=(city,)) as pool:
    for _ in pool.imap_unordered(oldfork,tasks):pass
    jobs=[]
    for i,o in enumerate(orders):
        for s in range(27300,27304):
            jobs.append((city,'confirm',o,s,'GuardKNN','Nearest5',guard))
            for name,m,opt in scenarios('utility'):
                if s!=27300+i%4:jobs.append((city,'utility',o,s,name,m,opt))
    for k,_ in enumerate(pool.imap_unordered(job,jobs)):
        if k%100==0:print(city,k,flush=True)
if __name__=='__main__':
 for c in cities:extend(c)
