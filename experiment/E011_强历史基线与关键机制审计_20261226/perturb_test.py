from external import *
def test():
 """同一精细链路和固定公共起点扫描地图扰动。"""
 city='munich_rt'
 for seq in range(3):
    for label in ['exact','drop10','drop20','drop30','height75']:
        geom,data=load_scene(city,seq)
        # 两个数组强制分配不同存储，准确先验只作人工压力测试。
        coarse=data['fine'].copy() if label=='exact' else np.load(Z/city/f'{label}_{seq}.npz')['gain']
        for i,e in enumerate(sim.env):
            e.coarse_gain_db=coarse[i,:,:e.G]
            e.coarse_edge_mid_gain_db=coarse[i,:,e.G:]
            valid=np.flatnonzero(e.planning_mask)
            sim.start[i]=int(valid[np.linalg.norm(e.abs_grid_xyz[valid]-[0,0,60],axis=1).argmin()])
        for name,m,opt in main:
            if name in [C,R,H,'Guard','SpatialKernel','Nearest5',sl]:
                job((city,'mismatch','012',27900+seq,label+'_'+name,m,opt))
if __name__=='__main__':test()
