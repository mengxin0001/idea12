"""E002-B固定观测轨迹机制审计：测量与轨迹相同，只改变历史处理。"""
from pathlib import Path
import sys,json
import numpy as np
from scipy.stats import spearmanr
from audit_replay import load,ROOT,AUD
sys.path.insert(0,str(ROOT/'scripts/e001'))
from numpy_placement import rate_matrix

def main():
    """在30组已独立重放的第二波次上检验历史是否加速地图收敛。"""
    a=load('e001_stage1_audit','E001');load('e001_stage2_ckm_eval','E001');load('e001_stage3_closed_loop','E001');core=load('e002_core_persistent_ckm','E002')
    ds={i:a.load_layout(i) for i in range(3)}
    q=json.loads((AUD/'replay_results.json').read_text());data=[]
    for j,p in enumerate(q['pairs']):
        first,second,_=p['perm'];d0,d1=ds[first],ds[second];m=15;ids=np.arange(m);valid=np.flatnonzero(d0['planning_mask'])
        tr=p['M_VoxelSpatial_Reset']['trajectory'];rng=np.random.default_rng(p['seed'])
        noise0=rng.normal(0,2,(60,m));noise1=rng.normal(0,2,(60,m))
        us={k:core.PersistentWorldVoxelCKM(mode,d0['abs_grid_xyz'],wave_forget=gamma) for k,mode,gamma in [('Reset','VoxelSpatial_Reset',.85),('Persist085','VoxelSpatial_Persist',.85),('Persist020','VoxelSpatial_Persist',.20),('Eta020','VoxelSpatial_Persist',.85)]}
        def ingest(up,d,node,no):
            """只接收已访问节点合法、带噪、删失测量。"""
            y=d['fine_gain_db'][:,node]+no
            censor=d['fine_no_path_mask'][:,node]|(y< -130)
            up.add_measurements(node,ids,np.where(censor,-140,y),censor)
        for up in us.values():
            up.set_wave_users(d0['coarse_gain_db'],d0['gt_xyz'],False)
            for t in range(59):ingest(up,d0,tr[t],noise0[t])
            up.set_wave_users(d1['coarse_gain_db'],d1['gt_xyz'],True)
        # eta是审计诊断，不是原实验的gamma；只在第一波历史库形成后缩放，控制器不参与。
        us['Eta020'].H_world*=.20;us['Eta020'].b_world*=.20
        assert np.array_equal(us['Persist085'].H_world,us['Persist020'].H_world)
        assert np.array_equal(us['Persist085'].b_world,us['Persist020'].b_world)
        ref=rate_matrix(d1['fine_gain_db'][:,valid]);refscore=(ref>=5).mean(0)+.001*ref.mean(0)
        entry={'perm':p['perm'],'seed':p['seed'],'snapshots':{}}
        for n in range(60):
            if n>0:
                for up in us.values():ingest(up,d1,tr[60+n-1],noise1[n-1])
            if n not in [0,1,5,8,15,30,59]:continue
            snap={}
            for k,up in us.items():
                pred,std=up.predict();r=rate_matrix(pred[:,valid]);score=(r>=5).mean(0)+.001*r.mean(0)
                snap[k]={'rho':float(spearmanr(score,refscore).statistic),'best_true_coverage_pct':float((ref[:,np.argmax(score)]>=5).mean()*100),'mae_db':float(abs(np.maximum(pred[:,valid],-140)-np.maximum(d1['fine_gain_db'][:,valid],-140)).mean()),'avg_std_db':float(std[:,valid].mean())}
            entry['snapshots'][str(n*2)]=snap
        data.append(entry)
        if (j+1)%5==0:print('controlled replay',j+1,flush=True)
    summary={}
    for t in ['0','2','10','16','30','60','118']:
        summary[t]={k:{m:float(np.mean([p['snapshots'][t][k][m] for p in data])) for m in data[0]['snapshots'][t][k]} for k in data[0]['snapshots'][t]}
    out={'n_pairs':len(data),'wave':2,'all_methods_share_reset_trajectory_and_delivered_measurements':True,'gamma_first_transition_h_b_exact_equal':True,'summary':summary,'runs':data}
    (AUD/'controlled_transfer_audit.json').write_text(json.dumps(out,indent=1),encoding='utf-8')
    print(json.dumps(summary,indent=1))
if __name__=='__main__':main()
