from statistics13 import *
import values
def loss(city):
 """按贝尔曼差分无重复分解实际动作损失，按可观测属性分类。"""
 sim.init(city)
 opt={o:(u,v) for o,u,v in values.solve(sim.env,sim.start,sim.dr,sim.bh,None)}
 records=[]
 with gzip.open(X/f'{city}_动作损失.jsonl.gz','wt') as fp:
    for p in (Y/'confirm'/city).glob('*.gz'):
        j,a,b=json.load(gzip.open(p))
        method=j[4]
        if method not in [H,R,'Guard','SpatialKernel','DirectObsOnly','Nearest5','SLF_AllHistory','GuardReset']:continue
        upper,V=opt[j[2]]
        total=0
        for k,x in enumerate(a):
            t,u,v,d=x['t'],x['src'],x['dst'],x['dt']
            r=round(x['cov']*15)
            regret=int(V[t,u]-d*r-V[t+d,v])
            assert regret>=0
            total+=regret
            stay=min(2,6-t%6)
            advantage=int(d*r+V[t+d,v]-stay*x['true']-V[t+stay,u])
            transit=(r-x['true'])*d
            predicted=x['pg']-x['pred']
            actual=x['tg']-x['true']
            rev=bool(k and u!=v and a[k-1]['src']==v)
            typ='悬停' if u==v else '立即折返' if rev else '预测提升实际不升' if predicted>0>=actual else '预期不升仍移动' if predicted<=0 else '终点改善途中损失' if transit<0 else '其他移动'
            row=dict(city=city,method=method,order=j[2],seed=j[3],wave=1+t//60,kind=typ,regret=regret,transit=transit,advantage=advantage,falseMove=int(advantage<0 and u!=v),goodDeparture=int(u!=v and x['true']>=13),mismatch=int((predicted>0)!=(actual>0)))
            dump(fp,dict(**row,action=x))
            records.append(row)
        assert total==upper-round(sum(x['cov']*15*x['dt'] for x in a))
 df=pd.DataFrame(records)
 emit(df.groupby(['city','method','order','seed','wave','kind']).sum(numeric_only=True).reset_index(),city+'_动作分解')
def merge():
 """历史口径、分叉分解和空间负对照。"""
 def read(name,folder=X):
    """合并两地同模式表。"""
    return pd.concat([pd.read_csv(folder/(c+'_'+name+'.csv'),dtype={'order':str}) for c in cities])
 emit(read('动作分解',Z),'飞行决策损失分解')
 emit(read('map'),'地图预测精度')
 emit(read('ranking'),'候选排序诊断')
 emit(read('calibration'),'概率校准')
 old=read('verified')
 emit(old.groupby(['city','case','budget','method'])[['cov','travel','rate','p5']].mean().reset_index(),'历史锚点')
 f=pd.read_csv(Z/'同起点分叉结果.csv',dtype={'order':str})
 w=pd.read_csv(Z/'分波次收益.csv',dtype={'order':str})
 rows=[]
 for (city,o,s,wave),g in f.groupby(['city','order','seed','wave']):
    assert g.groupby('parent').start.nunique().max()==1
    natural=w[(w.city==city)&(w.stage=='confirm')&(w.order==o)&(w.seed==s)&(w.wave==wave)].set_index('method')
    pivot=g.pivot(index='parent',columns='map',values='Q')
    for parent in [H,R]:
        assert abs(natural.loc[parent,'Q']-pivot.loc[parent,parent])<1e-8
    histH=pivot.loc[H,H]-pivot.loc[H,R]
    histR=pivot.loc[R,H]-pivot.loc[R,R]
    pos=pivot.loc[H,R]-pivot.loc[R,R]
    diff=pivot.loc[H,H]-pivot.loc[R,R]
    assert abs(histH+pos-diff)<1e-8
    rows.append(dict(city=city,order=o,seed=s,wave=wave,natural=diff,history_on_H=histH,history_on_R=histR,position_when_reset=pos,interaction=histH-histR,same=int(natural.loc[H,'start']==natural.loc[R,'start'])))
 emit(pd.DataFrame(rows),'历史迁移诊断')
if __name__=='__main__':
 for c in sys.argv[1:]:loss(c) if c!='merge' else merge()
