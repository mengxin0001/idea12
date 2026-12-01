"""对边中点原生RT作独立评估，复算插值套利；不改原实验。"""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/e001'))
from numpy_placement import rate_matrix

def main():
    """比较原插值与原生中点并计算最优往返边及原归档轨迹的中点结算。"""
    base=ROOT/'data/e001';new=ROOT/'data/e003'
    mid=np.load(new/'edge_mid_45m.npz',allow_pickle=False)
    report=[]
    for i in range(3):
        z=np.load(base/('e001_scene_data.npz' if i==0 else f'seed_{i}/e001_scene_data.npz'),allow_pickle=False)
        edges=z['flyable_edges'];valid=z['planning_mask'][edges].all(1)
        row={'seed':i,'valid_edges':int(valid.sum())}
        for label in ['coarse','fine']:
            g=z[label+'_gain_db'];orig=mid[label+'_edge_mid_gain_db'][i]
            interp=10*np.log10((10**(g[:,edges[:,0]]/10)+10**(g[:,edges[:,1]]/10))/2)
            diff=(interp-orig)[:,valid]
            ri,rr=rate_matrix(interp),rate_matrix(orig)
            cv_i=np.mean(ri>=5,axis=0);cv_r=np.mean(rr>=5,axis=0)
            cv_node=np.mean(rate_matrix(g)>=5,axis=0)
            bonus_i=cv_i-np.maximum(cv_node[edges[:,0]],cv_node[edges[:,1]])
            bonus_r=cv_r-np.maximum(cv_node[edges[:,0]],cv_node[edges[:,1]])
            row[label]={'mid_gain_interp_bias_db':float(diff.mean()),'mid_gain_mae_db':float(abs(diff).mean()),'mid_gain_abs_p95_db':float(np.percentile(abs(diff),95)),'mid_rate_interp_mbps':float(ri[:,valid].mean()),'mid_rate_true_mbps':float(rr[:,valid].mean()),'mid_cov_interp_pct':float(cv_i[valid].mean()*100),'mid_cov_true_pct':float(cv_r[valid].mean()*100),'edges_interp_better_than_both_endpoints':int((bonus_i[valid]>1e-9).sum()),'edges_rt_better_than_both_endpoints':int((bonus_r[valid]>1e-9).sum()),'max_interp_edge_cov_pct':float(cv_i[valid].max()*100),'max_rt_edge_cov_pct':float(cv_r[valid].max()*100),'max_endpoint_cov_pct':float(cv_node[z['planning_mask']].max()*100)}
        report.append(row)
    out=ROOT/'audit/E001_E002_20261125/midpoint_audit.json'
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=1))
if __name__=='__main__':main()
