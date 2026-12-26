"""复验补充账本、零样本迁移、上界和数值单位。"""
from post import *
def verify():
 """补充组和主账本分开计算，防止重复计数。"""
 extra=0
 for group,n in [('limited',336),('load',480),('mobile_check',144),('extra_check',96)]:
    paths=list((Y/group).glob('*/raw/*.gz'))
    assert len(paths)==n
    for f in paths:
        key,a,b=json.load(gzip.open(f))
        assert len(b)==30 and sum(x['dt'] for x in a)==180
        assert all(x['dst']==y['src'] for x,y in zip(a,a[1:]))
        if group!='extra_check':
            assert abs(sum(x['dt']*x['cov'] for x in a)/180-key['Q'])<1e-9
            assert abs(sum(x['m'] for x in a)-key['D'])<1e-9
            if group=='limited':assert key['D']<=key['limit']
        extra+=1
 lim=read('同飞行硬预算')
 assert lim.groupby(['city','order','seed','limit']).received.nunique().max()==1
 emit(lim.groupby(['city','method','limit']).agg(Q=('Q','mean'),D=('D','mean'),sd=('Q','std'),n=('Q','size')).reset_index(),'硬预算均值')
 opts=[]
 for c in ['munich_rt','etoile_rt']:
    for p in (Z/c).glob('walking_*.json'):
        _,b,o=p.stem.split('_')
        data=json.loads(p.read_text())
        arm=df[(df.stage=='walking')&(df.city==c)&(df.order==o)&(df.band==int(b))]
        opt=data['score']/2700
        assert len(arm)==7 and (arm.Q<=opt+1e-8).all()
        opts.append(dict(city=c,band=b,order=o,Q=opt))
 emit(pd.DataFrame(opts),'移动位置追踪上界')
 for city in cities:
    for o in orders:
        for s in range(27300,27304):
            d=Y/'confirm'/city
            a,b=[json.load(gzip.open(d/f'{o}_{s}_{m}.gz'))[1:] for m in (H,R)]
            assert a[1][:10]==b[1][:10]
            assert [x['dst'] for x in a[0] if x['t']<60]==[x['dst'] for x in b[0] if x['t']<60]
 print('主记录、独立补表及合计',len(df),extra,len(df)+extra)
if __name__=='__main__':verify()
