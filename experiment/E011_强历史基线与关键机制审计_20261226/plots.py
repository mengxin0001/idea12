"""双栏矢量图。数据来自逐条账本，不平滑负值。"""
from post import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
P=Z/'figures'
P.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.right':False,'axes.spines.top':False,'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.2,'pdf.fonttype':42,'lines.markersize':4})
colors=['#536575','#096b99','#c44b28','#27704f','#804785','#947122']
names={H:'Persist',R:'Reset','Guard':'Guard','SpatialKernel':'Local','Nearest5':'5-NN','SLF_AllHistory':'SLF'}
cs=['boston_new','cambridge_new','munich_rt','etoile_rt']
titles=['Boston','Cambridge','Munich','Paris']
def axes(n=2,h=2.3):
 """采用统一画布与留白。"""
 return plt.subplots(1,n,figsize=(7.12,h),layout='constrained')
def finish(f,no):
 """同时输出嵌入字体PDF与600dpi PNG。"""
 for ext in ['pdf','png']:f.savefig(P/f'{no}.{ext}',dpi=600)
 plt.close(f)
def paired(a,b,title):
 """带符号柱图。"""
 a.axvline(0,color='k',lw=.6)
 a.barh(b.index,b.values,color=np.where(b>=0,colors[1],colors[2]))
 a.set(title=title,xlabel='Coverage difference (pp)')
def figures():
 """顺序生成失配、闭环、迁移、长期和约束图。"""
 f,ax=axes()
 for a,c,label in zip(ax,cs,titles):
    g=np.load(Z/c/'geometry.npz')
    h=g['h'][0]-g['h'][1]
    v=a.imshow(h.reshape(121,121).T,origin='lower',cmap='RdBu',vmin=-35,vmax=35,extent=(-180,180,-180,180))
    a.set(title=label,xlabel='East (m)',ylabel='North (m)')
    a.grid(False)
 f.colorbar(v,ax=ax,label='Coarse minus detailed height (m)')
 finish(f,'01_geometry')
 f,a=plt.subplots(figsize=(7.12,1.84),layout='constrained')
 a.axis('off')
 for x,y,label,c in [(.02,.6,'Reports at sample time\nGain, pose, censoring',0),(.37,.63,'Shared voxels\nAcross groups',1),(.37,.12,'Local kernel\nCurrent group',3),(.72,.6,'Route scoring\nAccess + backhaul',2),(.72,.08,'Flight and service\nNext observation',0)]:
    a.add_patch(FancyBboxPatch((x,y),.25,.25,boxstyle='round,pad=.014',fc=colors[c]+'12',ec=colors[c]))
    a.text(x+.125,y+.125,label,ha='center',va='center')
 for p,r in [((.28,.73),(.35,.73)),((.28,.66),(.35,.28)),((.635,.73),(.70,.73)),((.635,.25),(.70,.65)),((.85,.58),(.85,.35)),((.71,.10),(.14,.10)),((.14,.10),(.14,.58))]:
    a.annotate('',r,p,arrowprops=dict(arrowstyle='->',color='#404b58',lw=1))
 finish(f,'02_loop')
 m=read('地图预测精度')
 f,ax=axes()
 for a,c in zip(ax,cities):
    s=m[(m.city==c)&(m.wave>1)&(m.time==0)&m.group.isin(['low','high','unseen'])].groupby(['method','group']).mae.mean().unstack()
    for k,model in enumerate([H,'Broken']):
        a.bar(np.arange(3)+k*.35,(s.loc[R]-s.loc[model]).loc[['low','high','unseen']],width=.35,label=['Persist','Shuffled'][k],color=colors[k+1],hatch=['','//'][k])
    a.set(xticks=np.arange(3)+.175,xticklabels=['Low','High','All'],ylabel='MAE reduction (dB)',title=c.title()+' / ray overlap')
    a.legend(frameon=False,fontsize=7)
 finish(f,'03_transfer')
 f,ax=axes()
 x=read('十批迁移')
 for k,(c,title) in enumerate(zip(cs,titles)):
    b=x[x.city==c].groupby('wave').pp.mean()
    ax[k//2].plot(b.index,b,marker=['o','s','^','D'][k],ls=['-','--'][k%2],color=colors[k],label=title)
 for a in ax:
    a.axhline(0,color='k',lw=.6)
    a.set(xlabel='Group index',ylabel='Persist minus Reset (pp)',xticks=[1,3,5,7,10])
    a.legend(frameon=False,ncol=2,fontsize=7)
 finish(f,'04_learning')
 f,a=plt.subplots(figsize=(7.12,2.5),layout='constrained')
 p=read('配对统计')
 for i,model in enumerate([H,'Guard','Nearest5']):
    v=p[(p.stage=='external')&(p.method==model)&(p.ref==R)].set_index('city').loc[cs]
    a.errorbar(np.arange(4)+(i-1)*.16,v.pp,yerr=[v.pp-v.low,v.high-v.pp],fmt=['o','s','^'][i],color=colors[i+1],capsize=3,label=names[model])
 a.set(xticks=np.arange(4),xticklabels=titles,ylabel='Difference from Reset (pp)')
 a.axhline(0,lw=.6,color='k')
 a.legend(ncol=3,frameon=False)
 finish(f,'05_new_layouts')
 for stage,no in [('stress','06_budget'),('cost','07_frontier')]:
    f,ax=axes(h=2.65)
    for a,c in zip(ax,cities):
        sub=q[(q.stage==stage)&(q.city==c)]
        for i,model in enumerate([R,H,'Guard','Nearest5','SpatialKernel']):
            if stage=='stress':
                v=sub[sub.method.str.match('width_[0-9]+_'+model+'$')].copy()
                v['axis']=v.method.str.split('_').str[1].astype(int)
            else:
                v=sub[sub.method.str.startswith(model+'_')].copy()
                v['axis']=v.D
            v=v.sort_values('axis')
            a.plot(v.axis,100*v.Q,label=names[model],marker=['o','s','^','D','v'][i],ls=['-','--',':','-.','-'][i],color=colors[i])
        a.set(title=c.title(),xlabel='Users per poll' if stage=='stress' else 'Mean flight distance (m)',ylabel='Coverage (%)')
        a.legend(frameon=False,fontsize=6,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.24))
    finish(f,no)
 f,ax=axes(h=2.5)
 for a,c in zip(ax,cities):
    b=q[(q.stage=='utility')&(q.city==c)].set_index('method')
    for i,band in enumerate(['10','15']):
        x=['blindSoft','post','pre','hard','expected']
        a.bar(np.arange(5)+i*.36,[100*b.loc[band+'_'+k,'Q'] for k in x],width=.36,label=band+' MHz',color=colors[1+i],hatch=['','//'][i])
    a.set(xticks=np.arange(5)+.18,xticklabels=['Blind','Post','Pre','Hard','Exp.'],ylabel='Coverage (%)',title=c.title(),ylim=(0,90))
    a.legend(frameon=False,ncol=2)
 finish(f,'08_backhaul')
 f,ax=axes()
 for a,c,title in zip(ax,cs[2:],titles[2:]):
    data=np.load(Z/c/'walk0.npz')
    n=len(np.load(Z/c/'geometry.npz')['grid'])
    y=data['fine'][:,:n]
    t=np.arange(121)/2
    for i,step in enumerate([120,30,1]):
        z=np.stack([np.interp(t,t[::step],u[::step]) for u in y.T])
        from models import req
        a.plot(t,100*(z>=req).mean(0),ls=['--',':','-'][i],color=colors[1+i],label=['Ends','15 s','RT'][i])
    a.set(title=title+' / first walk',xlabel='Time (s)',ylabel='Eligible sites (%)')
    a.legend(frameon=False,fontsize=7)
 finish(f,'09_walk')
 f,ax=axes(h=2.8)
 for a,c in zip(ax,cities):
    t=q[(q.stage=='confirm')&(q.city==c)].set_index('method')
    b=t.loc[['Flat','Flat400','NoLocal','Fixed','Age:1','Ignore','NoAnchor','Smooth:0'],'Q']
    b.index=['2-D','2-D (400)','No local','Fixed','No decay','Ignore censor','No anchor','No smoothing']
    paired(a,100*(t.loc[H,'Q']-b),c.title()+' / Persist minus variant')
 finish(f,'10_ablation')
if __name__=='__main__':figures()
