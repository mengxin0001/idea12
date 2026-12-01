"""独立只读重放审计；不执行原实验main，不写原目录。"""
import sys,types,json,csv,hashlib
from pathlib import Path
from itertools import permutations
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
AUD=ROOT/'audit/E001_E002_20261125'
sys.path.insert(0,str(ROOT/'scripts/e001'))

def load(name,folder):
    """原始归档源码只在内存重定向路径，避免导入时创建/写入原实验目录。"""
    p=AUD/folder/(name+'.py')
    s=p.read_text(encoding='utf-8').replace('Path("/working_dir/c_2b4c441a43b557c8")',f'Path({str(ROOT)!r})').replace('ROOT / "idea12_assets"','ROOT')
    s=s.replace('ROOT / "experiment" / "E001_粗先验信道地图持续修正与空中基站部署_20261125"',f'Path({str(AUD/"E001")!r})').replace('ROOT / "experiment" / "E002_跨波次动态用户持续CKM迁移与回传约束闭环_20261125"',f'Path({str(AUD/"E002")!r})')
    mod=types.ModuleType(name);mod.__file__=str(p);sys.modules[name]=mod;exec(compile(s,str(p),'exec'),mod.__dict__)
    return mod

def main():
    """复算哈希、DP、赴优悬停、E002-B全30配对并记录波次前缀。"""
    a=load('e001_stage1_audit','E001'); b=load('e001_stage2_ckm_eval','E001'); c=load('e001_stage3_closed_loop','E001'); e=load('e002_core_persistent_ckm','E002'); r=load('e002_run_all_experiments','E002')
    meta=json.loads((ROOT/'data/e001/e001_meta.json').read_text(encoding='utf-8'))
    hashes={p:hashlib.sha256((ROOT/'data/e001'/p).read_bytes()).hexdigest()==h for p,h in meta['files'].items()}
    d={i:a.load_layout(i) for i in range(3)}
    adj=a.build_adjacency(len(d[0]['abs_grid_xyz']),d[0]['flyable_edges']);mask=d[0]['planning_mask'];dist,hop=c.precompute_all_pairs_shortest(adj,mask)
    starts={i:meta['reachable_precheck'][i]['coarse_idx'] for i in d}
    result={'input_hash_checks':hashes,'oracle':[],'pairs':[]}
    for i in d:
        dp=a.solve_dynamic_oracle(d[i]['fine_gain_db'],adj,mask,starts[i],120)
        ms=c.solve_move_and_stay_oracle(d[i]['fine_gain_db'],dist,hop,mask,starts[i],120)
        result['oracle'].append({'seed':i,'dp':dp,'movestay':ms['metrics']})
    # 每个排列五种配对种子，记录共同实际结算前缀及原指标。
    for pi,perm in enumerate(permutations(range(3))):
        for rs in range(5):
            item={'perm':list(perm),'seed':3000+100*pi+rs}
            for mode in ['M_VoxelSpatial_Reset','Proposed_VoxelSpatial_Persist']:
                out=r.run_multiwave_episode(mode,perm,d,adj,dist,hop,starts[perm[0]],120,rng_seed=item['seed'])
                tr=out['trajectory'];prefix=[]
                for w,i in enumerate(perm):
                    nodes=tr[w*60:w*60+61]
                    tl=np.concatenate([c.settle_step_subrates(d[i]['fine_gain_db'],u,v) for u,v in zip(nodes[:-1],nodes[1:])],axis=1)
                    prefix.append({str(t):100*float((tl[:,:int(t/.2)]>=5).mean()) for t in [10,16,30,60,120]})
                item[mode]={'overall':out['overall'],'prefix':prefix,'trajectory':tr}
            result['pairs'].append(item)
            print('pair',pi,rs,item['M_VoxelSpatial_Reset']['overall']['coverage_pct'],item['Proposed_VoxelSpatial_Persist']['overall']['coverage_pct'],flush=True)
            (AUD/'replay_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=1),encoding='utf-8')
    reset='M_VoxelSpatial_Reset';persist='Proposed_VoxelSpatial_Persist'
    for mode in [reset,persist]:
        print(mode,'mean',np.mean([q[mode]['overall']['coverage_pct'] for q in result['pairs']]),'prefix', {t:np.mean([q[mode]['prefix'][w][str(t)] for q in result['pairs'] for w in [1,2]]) for t in [10,16,30,60,120]})
    diff=np.array([q[persist]['overall']['coverage_pct']-q[reset]['overall']['coverage_pct'] for q in result['pairs']])
    print('paired diff',diff.mean(),diff.std(ddof=1), 'win/tie/loss',[(diff>0).sum(),(diff==0).sum(),(diff<0).sum()])
if __name__=='__main__':main()
