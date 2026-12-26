"""按碰撞前的场景分组改变粗地图，并复用细图与安全图。"""
from native import *
import xml.etree.ElementTree as et
def stress():
 """同一城市嵌套缺失率。0%只在此受控模拟中把公开图设为完全准确。"""
 folder=root.parent/'idea8/data/cross_city_v1/scenes/munich'
 path=Z/'munich_rt'
 g=np.load(path/'geometry.npz')
 q=g['grid']
 targets=np.vstack([q,q[g['edges']].mean(1)])+g['offset']
 for label in ['drop10','drop20','drop30','height75']:
    xml=et.parse(folder/'scene.xml')
    body=xml.getroot()
    def group(x):
        """同一建筑不同材质一起剔除。"""
        return x.get('id').split('-itu_')[0]
    groups=sorted(set(group(x) for x in body.findall('shape'))-{'mesh-ground'})
    ids=np.random.default_rng(892).permutation(groups)
    remove=set(ids[:round(len(ids)*int(label[-2:])/100)]) if label.startswith('drop') else set()
    for x in body.findall('shape'):
        if group(x) in remove:body.remove(x);continue
        file=x.find("string[@name='filename']")
        file.set('value',str(folder/file.get('value')))
        if label=='height75' and group(x)!='mesh-ground':
            t=et.SubElement(x,'transform',name='to_world')
            et.SubElement(t,'scale',x='1',y='1',z='0.75')
    print(label,len(groups),len(remove),flush=True)
    f=path/(label+'.xml')
    xml.write(f,encoding='utf-8')
    sc=scene(f)
    for seq in range(3):
        p=np.load(path/f'{seq}.npz')['users']
        y,l,_=rt.solve(sc,p.reshape(-1,3)+g['offset'],targets,samples=32768,chunk=15,cap=131072)
        np.savez_compressed(path/f'{label}_{seq}.npz',gain=y.astype(float).reshape(3,15,-1),los=l)
if __name__=='__main__':stress()
