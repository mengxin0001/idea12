from base11 import *
import pandas as pd
from scipy.stats import wilcoxon
def emit(df,name):
 """输出带表头和编码的统计表。"""
 df.to_csv(Z/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.10g')
def summarise(path):
 """逐秒展开时间，区分同编号不同批用户。"""
 j,a,b=json.load(gzip.open(path))
 city,stage,order,seed,name,m,opt=j
 info=dict(city=city,stage=stage,order=order,seed=seed,method=name,map=m,band=opt.get('band',0),moving=opt.get('moving',0),fork=opt.get('fork',0),parent=opt.get('parent','-'))
 if stage in ('utility','bh') and name.endswith('_blind'):name+='Probability';info['method']=name
 waves=[]
 assert [x['t'] for x in a]==np.cumsum([0]+[x['dt'] for x in a[:-1]]).tolist()
 assert all(x['dst']==y['src'] for x,y in zip(a,a[1:]))
 assert all(x['dt']<=6-x['t']%6 for x in a)
 assert sum(x['dt'] for x in a)==len(order)*60
 assert sum(x['due'] for x in a)==sum(len(x['users'])-len(x['dropped']) for x in b if x['delivery']<=a[-1]['t'])
 rates=np.repeat(np.array([x['rates'] for x in a]),[x['dt'] for x in a],axis=0)
 passed=rates>=5
 assert abs(passed.mean()-sum(x['dt']*x['cov'] for x in a)/len(rates))<1e-10
 for w in range(len(order)):
    ss=[x for x in a if x['t']//60==w]
    rr=rates[w*60:w*60+60]
    qq=passed[w*60:w*60+60]
    start=ss[0]
    run=np.zeros(15)
    worst=0
    for t in qq:
        run=(run+1)*~t
        worst=max(worst,run.max())
    meta={k:np.mean([x[k] for x in ss if k in x]) if k in start else np.nan for k in ['mae','rmse','brier','rank','eta','ms']}
    waves.append(dict(**info,wave=w+1,layout=order[w],start=start['src'],goal=start['goal'],action=start['dst'],move=next((x['dst'] for x in ss if x['m']),-1),Q=qq.mean(),D=sum(x['m'] for x in ss),throughput=rr.mean()*15,p5=sum(x['p5']*x['dt'] for x in ss)/60,received=sum(x['due'] for x in ss),minTime=qq.sum(0).min(),maxOut=worst,cumSec=passed[:w*60+60].sum(),cumD=sum(x['m'] for x in a if x['t']<60*w+60),subseq=passed[w*60:].mean(),storage=ss[-1].get('hist',next((x['hist'] for x in ss[::-1] if 'hist' in x),0)),regret=np.mean([x['best']-x['tg'] for x in ss]) if 'best' in start else np.nan,**{'q'+str(k):qq[:k].mean() for k in (2,6,12,24)},**meta))
 ms=[x['ms'] for x in a]
 r=rates.reshape(-1,60,15).mean(1)
 row=dict(**info,Q=passed.mean(),D=sum(x['m'] for x in a),rate=rates.mean(),pooledP5=np.percentile(rates,5),jain=r.mean()**2/max((r*r).mean(),1e-12),meanTime=passed.mean()*60,minTime=min(x['minTime'] for x in waves),maxOut=max(x['maxOut'] for x in waves),interrupt=(~passed).sum(),attempts=sum(len(x['users']) for x in b),delivered=sum(x['due'] for x in a),hover=sum(x['dt'] for x in a if not x['m']),changes=sum(x['goal']!=y['goal'] for x,y in zip(a,a[1:])),reverse=sum(x['m']>0 and x['src']==y['dst'] for x,y in zip(a,a[1:])),ms=np.mean(ms),p95=np.percentile(ms,95),p99=np.percentile(ms,99),saturated=sum(x['dt'] for x in a if x['cut']>1e-7)/len(rates),**{k:sum(x[k] for x in a) for k in ['hor','vert']},**{k:sum(x[k]*x['dt'] for x in a)/len(rates) for k in ['cut','proportional','p5']},**{k:np.mean([x[k] for x in waves]) for k in ['mae','rmse','brier','regret']})
 return row,waves
def paired(df):
 """按独立序列或旧布局顺序成组重采样。重复噪声只在组内平均。"""
 rows=[]
 rng=np.random.default_rng(5513)
 for (city,stage),d in df.groupby(['city','stage']):
    if stage not in ['confirm','external','utility','val','joint','dev','long']:continue
    for ref in [R,H,'Nearest5','SLF_AllHistory','SpatialKernel','Equal','GuardReset','Guard','10_hard','15_hard','10_pre','15_pre']:
        base=d[d.method==ref].set_index(['order','seed'])
        if base.empty:continue
        for m,g in d.groupby('method'):
            if m==ref:continue
            g=g.set_index(['order','seed']).sort_index()
            assert base.index.is_unique and g.index.is_unique
            if stage=='utility' and m.split('_')[0]!=ref.split('_')[0]:continue
            diff=(g.Q-base.Q).dropna()*100
            if diff.empty:continue
            blocks=diff.groupby(level='seed' if stage in ['external','long'] else 'order').mean().values
            lo,hi=np.percentile(rng.choice(blocks,(5000,len(blocks))).mean(1),[2.5,97.5]) if len(blocks)>1 else (np.nan,np.nan)
            rows.append(dict(city=city,stage=stage,ref=ref,method=m,n=len(diff),groups=len(blocks),pp=diff.mean(),relative=diff.mean()/base.Q.mean(),median=diff.median(),sd=diff.std(),wins=(diff>1e-9).sum(),ties=(abs(diff)<1e-9).sum(),losses=(diff< -1e-9).sum(),worst=diff.min(),worst_key=str(diff.idxmin()),low=lo,high=hi,deltaD=(g.D-base.D).mean(),p=wilcoxon(blocks).pvalue if len(blocks)>1 and np.any(blocks) else 1))
 p=pd.DataFrame(rows)
 p['bonferroni']=np.minimum(1,p.p*p.groupby(['city','stage','ref']).p.transform('size'))
 emit(p,'配对统计')
def compile_tables():
 """从独立压缩账本生成图表，不展开为伪独立样本。"""
 rows=[];waves=[]
 for p in sorted(Y.glob('*/*/*.gz')):
    r,w=summarise(p)
    rows.append(r)
    waves.extend(w)
 df=pd.DataFrame(rows);w=pd.DataFrame(waves)
 emit(df,'全部方法对比')
 emit(w,'分波次收益')
 emit(w[(w.stage=='fork')&(w.wave==w.fork+1)],'同起点分叉结果')
 emit(w[w.stage.isin(['long','campaign'])],'长期学习结果')
 emit(w[(w.stage=='archiveFork')&(w.wave==3)],'历史第三批分叉')
 emit(df[df.stage=='external'],'独立泛化结果')
 emit(df[df.stage=='stress'],'参数敏感性结果')
 summary=df.groupby(['stage','city','method']).agg(n=('Q','size'),median=('Q','median'),std=('Q','std'),**{k:(k,'mean') for k in ['Q','D','rate','p5','pooledP5','jain','minTime','maxOut','mae','rmse','brier','regret','ms','p95','p99','cut','proportional','saturated']}).reset_index()
 emit(summary,'全组均值')
 emit(summary[summary.stage.isin(['confirm','external'])],'最终主表')
 emit(summary[summary.stage.isin(['dev','confirm'])],'模块消融结果')
 emit(summary[['stage','city','method','n','ms','p95','p99','D']],'计算开销')
 emit(summary[summary.stage.isin(['bh','utility'])],'回传与调度')
 emit(summary[summary.stage.isin(['joint','walking'])],'移动联合约束')
 frontier=summary[summary.stage=='cost'].copy()
 frontier['dominated']=[((frontier.city==r.city)&(frontier.Q>=r.Q)&(frontier.D<=r.D)&((frontier.Q>r.Q)|(frontier.D<r.D))).any() for r in frontier.itertuples()]
 emit(frontier,'性能开销前沿')
 paired(df)
 print(df.groupby('stage').size())
if __name__=='__main__':compile_tables()
