"""已锁参基础上的补充KNN对照、等预算前沿与强基线分叉。"""
from supplement import *
def follow(city):
 """只加对照，不调整Guard。"""
 with get_context('spawn').Pool(2,initializer=sim.init,initargs=(city,)) as pool:
    jobs=list(itertools.product([city],orders,range(27300,27304),[H,R],[1,2],['Nearest5']))
    for _ in pool.imap_unordered(forks,jobs):pass
    jobs=[(city,'cost',o,27300+i%4,'Nearest5_'+str(cost),'Nearest5',dict(cost=cost)) for i,o in enumerate(orders) for cost in [.004,.04,.1,.2]]
    jobs+=[(city,'stress',o,27300+i,'width_'+str(width)+'_Nearest5','Nearest5',dict(width=width)) for i,o in enumerate(['012','120','201']) for width in [1,2,4,8,15]]
    for _ in pool.imap_unordered(job,jobs):pass
if __name__=='__main__':
 for c in cities:
    follow(c)
    suite(c,['stress'],1)
