"""E003 离线验收与交付打包；仅依赖标准库和NumPy/SciPy。"""
from pathlib import Path
import json, hashlib, zipfile, sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/e001';DATA=ROOT/'data/e003'
DATE='20261125'
DOC=ROOT/f'E003_数据与环境就绪说明_{DATE}.md'
MAN=ROOT/f'E003_SHA256SUMS_{DATE}.txt'
ZIP=ROOT/f'E003_云端运行资产_{DATE}.zip'

def sha(p):
    """文件SHA-256。"""
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    """标准数组安全读取并验收数值与dtype。"""
    with np.load(p,allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    for k,v in d.items():
        assert v.dtype.kind in 'biuf', (p,k,v.dtype)
        assert np.isfinite(v).all(),(p,k)
    return d

def unit(k):
    """字段物理单位和索引语义。"""
    if 'gain_db' in k:return 'dB（非相干路径增益；-180为未获路径占位）'
    if 'xyz' in k or 'height_map' in k or k in ['map_bounds','height_layers_m','hotspot_anchor_xy','abs_grid_x','abs_grid_y','edge_length_m']:return 'm（B0米制局部坐标/高度/长度）'
    if k=='edge_duration_s':return 's（水平10m/s，垂直5m/s）'
    if 'mask' in k:return '布尔；True为该属性成立'
    if 'edges' in k:return '候选点行索引，无向边'
    if k=='samples_per_src':return '射线样本数/源'
    if 'component' in k:return '连通分量标签'
    if k in ['node_indices','e001_node_index']:return 'E001候选点行索引'
    if k=='seed_ids':return '用户布局编号'
    return '无量纲索引/标识'

def main():
    """检查数据契约、原45m一致性、安全图、收敛统计并打包。"""
    paths=[DATA/x for x in ['edge_mid_45m.npz','grid_3d.npz','hotspots_45m.npz','convergence.npz']]
    assert all(p.is_file() for p in paths),[str(p) for p in paths if not p.is_file()]
    mid,g,hot,cv=[load(p) for p in paths]
    paths.append(DATA/'critical_edge_highcap.npz')
    critical=load(paths[-1]); assert critical['gain_db'].shape==(2,2,15,5)
    auditdir=ROOT/'audit/E001_E002_20261125'
    audits=sorted(auditdir.glob('*.json'))
    batch={p.stem:json.loads(p.read_text(encoding='utf-8')) for p in audits if p.stem.startswith('rt_')}
    gn=critical['gain_db'];noise=-174+10*np.log10(20e6/15)+7
    cr=(20/15)*np.log2(1+10**((23-10*np.log10(15)+gn-noise)/10))
    critical_summary={'coverage_pct':(np.mean(cr>=5,axis=-2)*100).tolist(),'gain_budget_mae_db':np.mean(abs(gn[:,0]-gn[:,1]),axis=(1,2)).tolist(),'mean_rate_mbps':np.mean(cr,axis=-2).tolist()}
    zs=[load(BASE/('e001_scene_data.npz' if i==0 else f'seed_{i}/e001_scene_data.npz')) for i in range(3)]
    z=zs[0];n=len(g['abs_grid_xyz']);E=len(g['flyable_edges_3d'])
    assert mid['coarse_edge_mid_gain_db'].shape==mid['fine_edge_mid_gain_db'].shape==(3,15,383)
    assert np.array_equal(mid['flyable_edges'],z['flyable_edges'])
    assert np.array_equal(mid['edge_mid_xyz'],z['abs_grid_xyz'][z['flyable_edges']].mean(1))
    assert np.array_equal(mid['gt_xyz'],np.stack([x['gt_xyz'] for x in zs]))
    assert np.array_equal(g['abs_grid_xyz'][:259],z['abs_grid_xyz'])
    assert np.array_equal(g['flyable_edges_3d'][:383],z['flyable_edges'])
    for k in ['coarse_gain_db','fine_gain_db','coarse_los_mask','coarse_no_path_mask','fine_no_path_mask']:
        assert g[k].shape==(3,15,n)
        assert np.array_equal(g[k][:,:,:259],np.stack([x[k] for x in zs])),k
    assert np.array_equal(g['gt_xyz'],mid['gt_xyz'])
    edges=g['flyable_edges_3d'];assert np.min(edges)>=0 and np.max(edges)<n
    assert len({tuple(sorted(x)) for x in edges})==E
    lens=np.linalg.norm(g['abs_grid_xyz'][edges[:,0]]-g['abs_grid_xyz'][edges[:,1]],axis=1)
    assert np.array_equal(lens,g['edge_length_m'])
    assert np.all(np.isin(lens,[15,20]))
    assert np.array_equal(g['edge_duration_s'],np.where(lens==15,3,2))
    adj=csr_matrix((np.ones(2*E),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(n,n))
    nc,lab=connected_components(adj,directed=False)
    assert np.array_equal(lab,g['flyable_component_3d'])
    assert np.array_equal(g['planning_mask_3d'],lab==lab[np.flatnonzero(z['planning_mask'])[0]])
    assert hot['gt_xyz'].shape==(3,15,3)
    assert hot['coarse_gain_db'].shape==hot['fine_gain_db'].shape==(3,15,259)
    assert hot['coarse_edge_mid_gain_db'].shape==hot['fine_edge_mid_gain_db'].shape==(3,15,383)
    assert np.array_equal(hot['abs_grid_xyz'],z['abs_grid_xyz']) and np.array_equal(hot['flyable_edges'],z['flyable_edges'])
    assert np.array_equal(hot['edge_mid_xyz'],mid['edge_mid_xyz'])
    assert np.all(hot['gt_xyz'][:,:,2]==1.5)
    for d in [mid,g,hot]:
        for k,v in d.items():
            if 'gain_db' not in k:continue
            assert (v>=-180.01).all() and (v<0).all()
            cand=k.replace('gain_db','no_path_mask')
            if cand not in d and 'edge_mid' in k:cand=k.split('_')[0]+'_no_path_mask'
            if cand in d:assert np.all(v[d[cand]]<=-179.99),k
    stats={}
    for i,label in enumerate(['coarse','fine']):
        a,b=cv['gain_db'][i];pa,pb=cv['no_path_mask'][i];err=np.abs(a-b)
        both=~pa&~pb
        stats[label]={'links':err.size,'mae_db':float(err.mean()),'p95_db':float(np.percentile(err,95)),'both_path_count':int(both.sum()),'both_path_mae_db':float(err[both].mean()),'both_path_p95_db':float(np.percentile(err[both],95)),'no_path_low_pct':float(pa.mean()*100),'no_path_high_pct':float(pb.mean()*100),'path_status_flip_pct':float((pa!=pb).mean()*100)}
    meta={'status':'exploratory_legacy_budget_batch_sensitive','rt_batch_validation':batch,'critical_edge_highcap':critical_summary,'physical':{'carrier_hz':3.5e9,'bandwidth_hz':20e6,'tx_total_dbm':23,'noise_figure_db':7,'rt_samples':65536,'legacy_max_num_paths_per_src':65536,'max_depth':4,'gain':'incoherent path power sum, iso V, reciprocal scalar','backend':'llvm_ad_mono_polarized','no_path_floor_db':-180,'los':True,'specular_reflection':True,'diffraction':True,'edge_diffraction':True,'refraction':False,'diffuse_reflection':False},'coordinate_system':'B0 local metres, ROI [-200,200]²; geometry copied from E001','grid_3d':{'nodes':n,'edges':E,'layers':{str(int(h)):int((g['abs_grid_xyz'][:,2]==h).sum()) for h in [30,45,60,75]},'component_sizes':np.bincount(lab).tolist(),'reachable_nodes':int(g['planning_mask_3d'].sum()),'horizontal_edges':int((lens==20).sum()),'vertical_edges':int((lens==15).sum()),'max_horizontal_speed_mps':10,'max_vertical_speed_mps':5},'hotspots':{'seed_ids':[3,4,5],'anchors_xy':hot['hotspot_anchor_xy'].tolist(),'static_users_per_layout':15,'height_m':45,'continuous_trajectory':False},'convergence':stats,'fields':{p.name:{k:{'shape':list(v.shape),'dtype':str(v.dtype),'unit':unit(k)} for k,v in d.items()} for p,d in zip(paths,[mid,g,hot,cv,critical])}}
    (DATA/'e003_meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    # 基础资产和适配器包含在交付包中，云端只需NumPy加载运行。
    payload=paths+[DATA/'e003_meta.json']+sorted(p for p in BASE.rglob('*') if p.is_file())+[ROOT/'scripts/e001/numpy_placement.py',ROOT/'scripts/e003/generate_assets.py',ROOT/'scripts/e003/build_handoff.py',ROOT/'scripts/e003/audit_replay.py',ROOT/'scripts/e003/audit_midpoint.py',ROOT/'GPT_E001_E002联合审计意见_20261125.md',ROOT/'scripts/e003/audit_controlled_transfer.py',ROOT/'scripts/e003/audit_rt_batch.py',ROOT/'scripts/e003/audit_critical_edge_rt.py']+audits
    rows=['# E003 数据与环境就绪说明（2026-11-25）','本地三项指定资产已完成，均为原生RT；正式E003闭环尚未启动。重要：旧预算兼容资产存在显著求解批量敏感性，仅适于探索与算法调试，不是已经通过物理收敛验收的论文真值。项目整体工作量估计约45%（不是发表成熟度）。E001/E002与Idea2原文件不改。','## 1. 物理与数据口径','B0 Boston 400m×400m米制城区，粗图OSM/细图官方GIS模型，使用E001冻结几何，保留区域外传播边界。3.5GHz、20MHz、总23dBm、NF 7dB、15用户均分资源；原生 Sionna RT，CPU LLVM 后端，65536 samples/source、深度4、全向V极化、LOS/镜面/绕射/边绕射开启、折射/漫反射关闭、非相干路径功率求和。-180dB为无路径占位，另有布尔掩码。',f'45m 原259节点/383条边索引严格一致；全部383中点对原45用户粗细双图实际求解，共34470链路；只采中点，不宣称完整连续边积分。3D四层共{n}点、{E}条边（水平{int((lens==20).sum())}条，垂直{int((lens==15).sum())}条），最大原区域可达分量{int(g["planning_mask_3d"].sum())}点。新增三层804点×45用户×2图=72360链路，45m层保留原E001冻结值，不重复求解。',f'层节点数：{meta["grid_3d"]["layers"]}；连通分量：{meta["grid_3d"]["component_sizes"]}。节点顺序先45m原259点，再30/60/75m；前383条边为E001原边。三维水平20m边建议2秒，垂直15m边建议3秒（5m/s），禁止固定2秒统一结算；建议使用1秒事件时间轴或可变时长控制。安全边以21个采样位置及水平±2m缓冲共同几何净空检查，不是真实飞行认证。','新增seed_3/4/5 三套15人区域热点，锚点[-110,-110]、[110,-70]、[10,120]m；仅由几何可行性和固定随机种子选取，不看精细信道。全部259节点和383中点均原生双图RT，共57780链路；用户位置静态，按用户要求选择“额外3–5热点”的可选分支，未生成连续移动用户逐帧信道。热点仅45m层，3D原用户与热点迁移应先分别评价。','注意：3D新增边未生成中点RT（45m旧边已全覆盖）；3D实际运动服务可采用明确标注的端点近似，后续补边原生样本再进行最终物理论证。不能把旧45m中点或热点信道错误用于其他高度。','## 2. NPZ 字段、维度与单位','全部数组用 np.load(path, allow_pickle=False) 可读取，布局轴0分别对应seed_0/1/2或seed_3/4/5；user轴1，候选点/边轴2。地图栅格轴 x,y，中心-199...199m，分辨率2m。map_bounds=[xmin,xmax,ymin,ymax,dx,dy]。']
    for p,d in zip(paths,[mid,g,hot,cv,critical]):
        rows += [f'### {p.relative_to(ROOT).as_posix()}','| 字段 | shape | dtype | 单位/含义 |','|---|---|---|---|']
        for k,v in d.items():rows.append(f'| {k} | {v.shape} | {v.dtype} | {unit(k)} |')
        if p.name=='critical_edge_highcap.npz':rows.append('gain_db及掩码轴：[地图 coarse/fine, 采样65536/262144, seed_2的15用户, 101至102边的5个等分位置]；候选路径上限4194304/源，alpha无量纲。')
        if p.name=='convergence.npz':rows.append('gain_db与no_path_mask轴：[地图 coarse/fine, 采样65536/262144, 15个代表用户, 16个原45m规划节点]。')
    rows+=['## 3. 收敛性抽检（真实RT）','固定16个代表节点、15名用户、同源坐标和随机种子，双地图65536对262144。包含无路径占位的误差与双方有路径的误差分别报告；高采样数并非绝对真值。抽检目标列表与生产批次不同，因此只检验此抽样设置下的射线预算敏感性。','|地图|链路|全量MAE dB|P95 dB|双方有路径数|双方有路径MAE dB|P95 dB|无路径65k/262k %|状态翻转 %|','|---|---:|---:|---:|---:|---:|---:|---|---:|']
    for k,v in stats.items():rows.append(f'|{k}|{v["links"]}|{v["mae_db"]:.4f}|{v["p95_db"]:.4f}|{v["both_path_count"]}|{v["both_path_mae_db"]:.4f}|{v["both_path_p95_db"]:.4f}|{v["no_path_low_pct"]:.2f}/{v["no_path_high_pct"]:.2f}|{v["path_status_flip_pct"]:.2f}|')
    rows+=['追加数值稳定性核验：原65k预算，同一批5个源、相同目标坐标但接收器总数259→16，粗图MAE 8.420 dB，细图16.212 dB（P95 52.962 dB）；细图无路径状态翻转13.75%。提高候选路径上限至262144/1048576，细图MAE降至6.340/3.350 dB。128→16接收器、上限4194304时MAE 0.452 dB，P95 1.282 dB；642→16同上限仍为2.302 dB，P95 10.097 dB。说明仅增加射线样本不足以确保生产大批次可靠；三项完整资产尚未按改进预算重算。','关键边增强预算RT（粗/细图×65k/262k，端点至中点共5位置）：'+json.dumps(critical_summary,ensure_ascii=False),'收敛结论：若全量或有路径误差较大/无路径状态翻转明显，应视为采样尚未收敛，不能将高采样抽检描述为精度认证。E003探索可保留冻结65k数据，但正式物理结论必须在统一小批次及充分候选预算下重新生成端点/中间点，并做交叉批次复核，尤其遮挡和无路径链路。','## 4. Gemini 离线使用与实验边界','解压到独立目录；读取 data/e003/e003_meta.json，使用 scripts/e001/numpy_placement.py 或现有策略。运行 python scripts/e003/build_handoff.py 需要审计证据/本地文件；云端无需运行Sionna生成脚本。普通策略不得读取fine_gain_db、fine_edge_mid_gain_db、fine_no_path_mask或细几何，环境及oracle独立持有；共同安全图作为公开约束。3D体素须真实多层分箱，报告迟到以原坐标更新世界场。可先修正E001/E002审计问题并开展E003探索版；不得将探索版的精确物理收益当作论文证据。','## 5. SHA-256','以下列出载荷文件SHA-256；完整清单 E003_SHA256SUMS_20261125.txt 还包含本说明文件的哈希。清单自身和外层ZIP的SHA在包外另行记录，避免自引用。','| 相对路径 | SHA-256 |','|---|---|']
    for p in payload:rows.append(f'| {p.relative_to(ROOT).as_posix()} | {sha(p)} |')
    DOC.write_text('\n'.join(rows)+'\n',encoding='utf-8')
    members=payload+[DOC]
    MAN.write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in members),encoding='utf-8')
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as f:
        for p in members+[MAN]:f.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(ZIP) as f:
        assert f.testzip() is None
        for p in members:assert hashlib.sha256(f.read(p.relative_to(ROOT).as_posix())).hexdigest()==sha(p)
    summary={p.name:{'size':p.stat().st_size,'sha256':sha(p)} for p in paths+[DATA/'e003_meta.json',DOC,MAN,ZIP,ROOT/'GPT_E001_E002联合审计意见_20261125.md']}
    (ROOT/f'E003_交付校验_{DATE}.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'convergence':stats,'grid':meta['grid_3d'],'summary':summary,'zip_members':len(members)+1},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
