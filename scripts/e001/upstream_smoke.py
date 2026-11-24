"""测试上游原版求解；不修改第三方文件，原构造器失败后仅在测试对象绕过该缺陷。"""
from pathlib import Path
import sys,json,importlib.util
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'third_party'/'ABS_placement_via_propagation_maps'))
from placement.placers import SingleUAVPlacer,CapacityBasedPlacer,FlyGrid
from channels.channel import FreeSpaceChannel
from numpy_placement import select_site

def main():
    """分别测试原构造器、原place函数和独立NumPy等价解。"""
    grid=FlyGrid(area_len=[60,60,40],num_pts=[3,3,2],min_height=20)
    users=np.array([[0,0,1.5],[40,40,1.5],[20,0,1.5]])
    channel=FreeSpaceChannel(freq_carrier=3.5e9,tx_dbpower=23,noise_dbpower=-100,bandwidth=1e6)
    points=grid.list_pts(exclude_disabled_pts=True)
    r=np.array([[channel.dbgain_to_capacity(channel.dbgain(u,g)) for g in points] for u in users])
    result={'versions':{'numpy':np.__version__},'optional':{k:importlib.util.find_spec(k) is not None for k in ['grid_utilities','cvxopt','cvxpy']},'criteria':{}}
    for crit in ('sum_rate','max_min_rate'):
        try:
            p=SingleUAVPlacer(criterion=crit)
            original='passed'
        except TypeError as e:
            original=str(e)
            # 原构造器错误地将num_uavs传入不接受该参数的父类；不修改原文件。
            p=SingleUAVPlacer.__new__(SingleUAVPlacer)
            CapacityBasedPlacer.__init__(p)
            p.criterion=crit
        q=p.place(grid,channel,users)[0]
        target=points[select_site(r,crit)]
        assert np.allclose(q,target),(q,target)
        result['criteria'][crit]={'original_constructor':original,'original_place_xyz':q.tolist(),'numpy_xyz':target.tolist(),'match':True}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    (root/'data'/'e001'/'deployment_smoke.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
