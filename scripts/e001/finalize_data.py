"""E001数据验收：备份地图、检查数组、导出几何安全邻接图及静态复算。"""
import json, shutil, hashlib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from numpy_placement import static_precheck, rate_matrix, select_site
from generate_rt import ROOT,SOURCE,LABELS,OUT,scene_of,heights

def digest(path):
    """生成文件哈希以供云端验收。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    """逐个检查NPZ并生成实际几何安全的四邻接飞行边。"""
    meta=json.loads((OUT/'e001_meta.json').read_text(encoding='utf-8'))
    # 复制原始几何至Idea12；保留400m区域外传播背景，绝不修改源文件。
    for key,label in LABELS.items():
        dest=OUT/'geometry'/key
        dest.mkdir(parents=True,exist_ok=True)
        for name in ['scene.xml','buildings.obj','terrain.obj']:
            shutil.copy2(SOURCE/label/name,dest/name)
    sc,sf=scene_of('coarse'),scene_of('fine')
    meta['reachable_precheck']=[]
    for i in range(3):
        p=OUT/('e001_scene_data.npz' if i==0 else f'seed_{i}/e001_scene_data.npz')
        with np.load(p,allow_pickle=False) as src: data={k:src[k] for k in src.files}
        grid=data['abs_grid_xyz']; gt=data['gt_xyz']; c=data['coarse_gain_db']; f=data['fine_gain_db']
        assert c.shape==f.shape==(15,len(grid)) and gt.shape==(15,3)
        assert np.isfinite(c).all() and np.isfinite(f).all() and data['coarse_los_mask'].dtype==bool
        assert np.allclose(static_precheck(c,f)['gap_pp'],meta['precheck'][i]['gap_pp'])
        if i==0:
            delta=grid[:,None,:]-grid[None,:,:]
            d=np.linalg.norm(delta,axis=-1)
            a,b=np.where(np.triu(np.isclose(d,20),1))
            pairs=np.column_stack([a,b])
            # 在每条20米边以1米间隔、中心与±2米水平偏移采样最高表面。
            start,end=grid[a,:2],grid[b,:2]
            xy=start[:,None,:]+(end-start)[:,None,:]*np.linspace(0,1,21)[None,:,None]
            safe=np.ones(len(pairs),bool)
            for dx in [-2,0,2]:
                for dy in [-2,0,2]:
                    q=(xy+[dx,dy]).reshape(-1,2)
                    safe &= np.maximum(heights(sc,q),heights(sf,q)).reshape(len(pairs),21).max(1)<grid[0,2]-2
            edges=pairs[safe]
            adj=csr_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(grid),len(grid)))
            ncomp,labels=connected_components(adj,directed=False)
            print('safe edges',len(edges),'components',ncomp,'sizes',np.bincount(labels).tolist())
        allowed=labels==np.bincount(labels).argmax()
        data['planning_mask']=allowed
        rc,rf=rate_matrix(c),rate_matrix(f)
        a=select_site(rc,'coverage',allowed); b=select_site(rf,'coverage',allowed)
        ca,cb=float((rf[:,a]>=5).mean()),float((rf[:,b]>=5).mean())
        reachable=dict(seed=i,coarse_idx=a,fine_idx=b,coarse_xyz=grid[a].tolist(),fine_xyz=grid[b].tolist(),coarse_coverage=ca,fine_coverage=cb,gap_pp=100*(cb-ca),coarse_mean_mbps=float(rf[:,a].mean()),fine_mean_mbps=float(rf[:,b].mean()),duration_s=10.,threshold_mbps=5.)
        meta['reachable_precheck'].append(reachable)
        print('reachable',reachable)
        data['flyable_edges']=edges.astype(np.int32)
        data['flyable_component']=labels.astype(np.int32)
        np.savez_compressed(p,**data)
        check=meta['precheck'][i]
        check['coarse_xyz']=grid[check['coarse_idx']].tolist();check['fine_xyz']=grid[check['fine_idx']].tolist()
        check['same_flight_component']=bool(labels[check['coarse_idx']]==labels[check['fine_idx']])
        check['coarse_no_path_fraction']=float(data['coarse_no_path_mask'].mean())
        check['fine_no_path_fraction']=float(data['fine_no_path_mask'].mean())
        check['coarse_los_fraction']=float(data['coarse_los_mask'].mean())
        print('seed',i,check)
    meta['flight_graph']={'edges':len(edges),'components':int(ncomp),'component_sizes':np.bincount(labels).tolist(),'edge_length_m':20,'max_speed_mps':10,'edge_duration_s':2,'warning':'Sampled geometric clearance; no continuous RT along edges. Use explicitly labeled linear-power interpolation during travel, or request intermediate RT before strong physical claims. Restrict oracle to reachable component.'}
    meta['status']='static_precheck_passed_cpu_rt'
    meta['flight_graph']['recommended_planning_mask']='largest common connected component, 234 sites; all six policies use the same mask and per-layout coarse initial site'
    meta['geometry']['source_copy']='geometry/coarse and geometry/fine contain full original meshes; candidate ROI only is cropped'
    meta['warning']='Fine geometry and fine gain are environment-only. Common union safety mask is public to all policies; no signal information from fine graph.'
    meta['files']={str(q.relative_to(OUT)):digest(q) for q in OUT.rglob('*') if q.is_file() and q.name!='e001_meta.json'}
    (OUT/'e001_meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
