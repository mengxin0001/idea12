"""归档当轮账本和最小复验依赖，不打包论文、其他项目或登录配置。"""
from base11 import *
import zipfile
def pack(name,files):
 """使用项目相对路径，避免根目录穿越和隐藏私有文件。"""
 files=sorted(set(files))
 with zipfile.ZipFile(Z/(name+'.zip'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for p in files:
        if not p.is_file():continue
        z.write(p,p.relative_to(E.parent).as_posix())
 with zipfile.ZipFile(Z/(name+'.zip')) as z:assert z.testzip() is None
def main():
 """将大文件按场景和阶段分卷，每个压缩包可独立核验。"""
 deps=[OLD/x for x in ['common.py','route.py','develop.py','开发配对.csv','门控锁参配置.json']]+[B/'e009_constraints.py']
 deps+=list(P.glob('*.npz'))+list(P.glob('*.json'))
 deps+=[D/x for x in ['engine10.py','maps10.py','route_e010.py','setup10.py','oracle10.py','verify_e010.py','develop10.py','e010_锁参配置.json']]
 for d in [dev,out,D/'公共输入']:
    deps.extend(x for x in d.rglob('*') if x.suffix in ['.csv','.gz','.npz','.json'])
 assert all(p.exists() for p in deps)
 pack('复验依赖',deps)
 assets=[]
 for d in sorted(Y.iterdir()):
    if d.is_dir():
        logs=list(d.rglob('*.gz'))
        if logs:pack('原始记录_'+d.name,logs)
        assets.extend(logs)
 for c in ['boston_new','cambridge_new','munich','munich_rt','etoile','etoile_rt']:
    files=list((Z/c).glob('*.npz'))+list((Z/c).glob('*.json'))
    pack('物理输入_'+c,files)
    assets.extend(files)
 assets+=deps
 for c in cities:
    assets.extend(E.parent/x for x in json.loads((P/f'{c}_公共输入校验.json').read_text('utf8'))['access_inputs_sha256'])
 table(Z/'物理与原始记录指纹.csv',[dict(file=p.relative_to(E.parent).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(set(assets))])
 print('压缩包与输入',len(list(Z.glob('*.zip'))),len(assets))
if __name__=='__main__':main()
