from statistics13 import *
def read(n):
 """保留顺序前导零。"""
 return pd.read_csv(Z/(n+'.csv'),dtype={'order':str})
df=read('全部方法对比')
w=read('分波次收益')
q=read('全组均值')
def check():
 """上界、配对、历史分解和几何来源检查。"""
 assert len(df)==7335 and len(w)>20000
 for line in (Z/'frozen.txt').read_text('utf8').splitlines()[1:]:
    if line.strip():
        sha,name=line.split()
        assert digest(X/name).upper()==sha
 rows=[]
 for city in cities:
    oracle=read('历史锚点')
    upper=oracle[(oracle.city==city)&(oracle.budget=='drop')&(oracle.method==O)&(oracle.case=='static')]['cov'].iloc[0]
    s=q[(q.city==city)&(q.stage=='confirm')].set_index('method')
    for base in [C,'Nearest5' if city=='boston' else 'GPR_6D_AllHistory']:
        for m in [H,R,'Guard','Nearest5','SpatialKernel']:
            rows.append(dict(city=city,base=base,Q0=s.loc[base,'Q'],method=m,Q=s.loc[m,'Q'],upper=upper,GCR=100*(s.loc[m,'Q']-s.loc[base,'Q'])/(upper-s.loc[base,'Q'])))
    j=df[(df.stage=='joint')&(df.city==city)]
    cap=pd.read_csv(Y/f'{city}_联合上界.csv',dtype={'order':str})
    merged=j.merge(cap,on=['city','moving','order','band'],suffixes=['','_dp'])
    assert len(merged)==210 and (merged.Q<=merged.Q_dp+1e-8).all()
    emit(merged,city+'_联合核验')
    for c in ['confirm','utility']:
        b=df[(df.stage==c)&(df.city==city)]
        assert b.groupby('method').size().eq(24).all()
        assert b.groupby(['order','seed']).delivered.nunique().max()==1
 emit(pd.DataFrame(rows),'上界弥合率')
 oracles=[]
 for city in df[df.stage=='external'].city.unique():
    for k in range(10):
        v=json.loads((Z/city/f'oracle{k}.json').read_text())['score']/2700
        part=df[(df.stage=='external')&(df.city==city)&(df.seed==27400+k)]
        assert len(part)==14 and max(part.Q)<=v+1e-8
        oracles.append(dict(city=city,seed=27400+k,oracle=v))
 emit(pd.DataFrame(oracles),'外域上界')
 hist=pd.read_csv(X/'历史逐波复算.csv',dtype={'order':str})
 a=hist[(hist.budget=='drop')&hist.method.isin([H,R])].pivot(index=['city','case','wave','order','seed'],columns='method',values='Q')
 a['pp']=(a[H]-a[R])*100
 emit(a.groupby(['city','case','wave']).mean().reset_index(),'历史分波收益')
 old=read('历史第三批分叉')
 g=old.pivot(index=['city','order','seed'],columns=['parent','map'],values='Q')
 result=pd.DataFrame(dict(historyH=g[H,H]-g[H,R],historyR=g[R,H]-g[R,R],position=g[H,R]-g[R,R],total=g[H,H]-g[R,R]))
 emit(result.reset_index(),'原始第三批拆分')
 part=w[(w.stage=='campaign')&(w.seed<27416)]
 b=part.pivot(index=['city','seed','wave'],columns='method',values='Q')
 b['pp']=100*(b[H]-b[R])
 emit(b.reset_index(),'十批迁移')
 emit(q[q.stage.isin(['privileged','mismatch','walking','walk'])],'扩展工况')
 x=read('同起点分叉结果')
 emit(x.groupby(['city','parent','wave','map'])[['q2','q6','q12','q24','Q','subseq']].mean().reset_index(),'分叉时窗')
 for name in ['失配','移动误差','负载']:
    emit(pd.concat([pd.read_csv(p) for p in Z.glob('*_'+name+'.csv')]),'合并'+name)
 costs=read('性能开销前沿')
 best=[]
 for city,part in costs.groupby('city'):
    part=part.copy()
    part['arm']=part.method.str.rsplit('_',n=1).str[0]
    for arm,arms in part.groupby('arm'):
        for D in ([650,750,850] if city=='boston' else [350,450,550]):
            rows=arms[arms.D<=D]
            best.append(dict(city=city,arm=arm,limit=D,Q=rows.Q.max(),D=rows.loc[rows.Q.idxmax(),'D'] if len(rows) else np.nan))
 emit(pd.DataFrame(best),'平均里程约束')
 print('核验通过',len(df),len(w),df.attempts.sum(),df.delivered.sum())
if __name__=='__main__':check()
