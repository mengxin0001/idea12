"""小内存逐动作复算，独立于历史报表。"""
from pathlib import Path
import json,gzip,csv,statistics,collections,hashlib
X=Path(__file__).resolve().parent
D=next(X.parent.glob('E010_*'))
Y=next(X.parent.glob('E012_*'))
Z=next(X.parent.glob('E013_*'))
def export(p,rows):
 """输出中文可读表。"""
 with p.open('w',encoding='utf-8-sig',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0])
    wr.writeheader()
    wr.writerows(rows)
def old():
 """对全量历史动作积分并核对反馈。"""
 rows=[]
 cnt=0
 for city in ['boston','cambridge']:
    d=D/'确认集'/city
    with (d/'账本.csv').open(encoding='utf-8-sig') as f,gzip.open(d/'动作.jsonl.gz') as a,gzip.open(d/'反馈.jsonl.gz') as b:
        for idx,(r,aa,bb) in enumerate(zip(csv.DictReader(f),a,b,strict=True),1):
            i,steps=json.loads(aa)
            j,packets=json.loads(bb)
            cnt+=len(steps)
            assert idx==i==j and sum(x['dt'] for x in steps)==180
            assert abs(sum(x['dt']*x['cov'] for x in steps)/180-float(r['cov']))<1e-9
            assert abs(sum(x['m'] for x in steps)-float(r['travel']))<1e-7
            assert len(packets)==30 and sum(x['due'] for x in steps)==int(r['delivered'])
            for w in range(3):
                ss=[x for x in steps if x['t']//60==w]
                rows.append(dict(city=city,case=r['case'],budget=r['budget'],order=r['order'],seed=r['seed'],method=r['method'],wave=w+1,start=ss[0]['src'],goal=ss[0]['goal'],move=next((x['dst'] for x in ss if x['m']),-1),received=sum(x['due'] for x in ss),Q=sum(x['dt']*x['cov'] for x in ss)/60,D=sum(x['m'] for x in ss),early=sum(min(x['dt'],max(0,12-x['t']%60))*x['cov'] for x in ss)/12))
 print('历史',cnt,len(rows)//3)
 export(X/'历史逐波复算.csv',rows)
def summary(stage):
 """按两城区分别输出样本均值与里程。"""
 stats=collections.defaultdict(list)
 for p in (Y/stage).glob('*/*.gz'):
    j,a,b=json.load(gzip.open(p))
    stats[j[4],j[0]].append((sum(x['cov']*x['dt'] for x in a)/(.6*len(j[2])),sum(x['m'] for x in a)))
 for m in sorted(set(k[0] for k in stats)):
    print(m,*[(len(v),round(statistics.mean(x for x,y in v),2),round(statistics.mean(y for x,y in v))) for v in [stats[m,c] for c in (('munich','etoile') if stage in ['external','long'] else ('boston','cambridge'))] if v])
if __name__=='__main__':
 import sys
 for s in sys.argv[1:]:
    if s=='old':old()
    else:summary(s)

