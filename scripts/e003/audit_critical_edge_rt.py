"""使用相同小批次和宽候选预算，复核旧DP反复往返的关键边。"""
from generate_assets import *
from pathlib import Path
import sys
sys.path.insert(0,str(ROOT/'scripts/e001'))
from numpy_placement import *

def main():
    """两地图、两射线预算、同用户和端点/四分点，保存独立RT结果。"""
    z=np.load(BASE/'seed_2/e001_scene_data.npz',allow_pickle=False)
    ids=np.array([101,102]); a,b=z['abs_grid_xyz'][ids]
    alpha=np.linspace(0,1,5); xyz=a[None,:]+alpha[:,None]*(b-a)[None,:]
    us=z['gt_xyz']; vals=[]
    for label in ['coarse','fine']:
        s=scene_of(label);vals.append([solve(s,us,xyz,n,cap=4194304) for n in [65536,262144]])
    g=np.array([[x[0] for x in a] for a in vals]); los=np.array([[x[1] for x in a] for a in vals]); missing=np.array([[x[2] for x in a] for a in vals])
    np.savez_compressed(OUT/'critical_edge_highcap.npz',gt_xyz=us,xyz=xyz,endpoint_indices=ids,alpha=alpha,gain_db=g,los_mask=los,no_path_mask=missing,samples_per_src=np.array([65536,262144]),max_num_paths_per_src=np.array(4194304))
    # E001等带宽/功率分配，单用户速率门限5Mbps。
    noise=-174+10*np.log10(20e6/15)+7
    rate=(20/15)*np.log2(1+10**((23-10*np.log10(15)+g-noise)/10))
    print('coverage_pct',np.mean(rate>=5,axis=-2)*100)
    print('gain_budget_mae',np.mean(abs(g[:,0]-g[:,1]),axis=(1,2)))
    print('rate_mean',np.mean(rate,axis=-2))
if __name__=='__main__':main()
