from pathlib import Path
import sys
X=Path(__file__).resolve().parent
Y,Z=[next(X.parent.glob(i+'_*')) for i in ('E012','E013')]
sys.path.insert(0,str(next(X.parent.glob('E010_*'))))
from setup10 import *
import engine10 as sim
if __name__=='__main__':
 import pandas as pd
 rows=[]
 for city in cities:
    sim.init(city)
    df=pd.read_csv(out/city/'账本.csv',dtype={'order':str})
    print(city,df.groupby(['case','budget']).size(),BUDGETS,sim.env[0].G,flush=True)
    for case in ['static','B_aligned15','drift_heavy']:
     for m in [H,R]:
      sub=df[(df.case==case)&(df.method==m)&(df.budget=='drop')]
      if sub.empty:continue
      r=sub.iloc[0]
      a,b,_=sim.episode(r.order,int(r.seed),'drop',m,case,frozen())
      v=sim.settle(r.order,case,a)
      rows.append(dict(city=city,case=case,m=m,order=r.order,seed=r.seed,old=r['cov'],new=v['cov'],distanceDelta=v['travel']-r.travel))
      table(X/'重放.csv',rows)
      print(rows[-1],flush=True)
