"""原生RT批量敏感性诊断，固定源、目标子集和随机种子，隔离接收器数量。"""
from generate_assets import *
def main():
    """复算同源、同坐标、同预算的批量效应及高采样影响。"""
    p=BASE/'e001_scene_data.npz';z=dict(np.load(p,allow_pickle=False))
    u=z['gt_xyz'][:5];grid=z['abs_grid_xyz']
    ids=np.sort(np.random.default_rng(20261125).choice(np.flatnonzero(z['planning_mask']),16,replace=False))
    out={}
    for label in ['coarse','fine']:
        s=scene_of(label)
        a,_,na=solve(s,u,grid,65536)
        b,_,nb=solve(s,u,grid[ids],65536)
        c,_,nc=solve(s,u,grid[ids],262144)
        a=a[:,ids];na=na[:,ids]
        def metric(x,y,nx,ny):
            """报告同样链接的路径状态差异和误差。"""
            e=abs(x-y);valid=~nx&~ny
            return {'mae_db':float(e.mean()),'p95_db':float(np.percentile(e,95)),'both_path_mae_db':float(e[valid].mean()),'no_path_a_pct':float(nx.mean()*100),'no_path_b_pct':float(ny.mean()*100),'flip_pct':float((nx!=ny).mean()*100)}
        orig=z[label+'_gain_db'][:5,ids];oldmask=z[label+'_no_path_mask'][:5,ids]
        out[label]={'production_replay':metric(orig,a,oldmask,na),'batch_size_259_vs_16':metric(a,b,na,nb),'small_65k_vs_262k':metric(b,c,nb,nc)}
        print(label,out[label],flush=True)
    (ROOT/'audit/E001_E002_20261125/rt_batch_audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
if __name__=='__main__':main()
