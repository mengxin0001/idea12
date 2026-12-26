"""只恢复缺失文件，既有内容若不同则停止，不允许越界写入。"""
from pathlib import Path
import os,zipfile,hashlib,csv
assert os.environ['CONDA_DEFAULT_ENV']=='idea12'
Z=Path(__file__).resolve().parent
root=Z.parents[1]
def restore():
    """在新检出中展开本轮包，不修改现有历史。"""
    for f in sorted(Z.glob('*.zip')):
        with zipfile.ZipFile(f) as z:
            for item in z.namelist():
                p=(root/item).resolve()
                if not p.is_relative_to(root/'experiment'):raise ValueError(item)
                data=z.read(item)
                if p.exists():
                    if p.read_bytes()!=data:raise RuntimeError(f'已有不同文件，保留原状 {p}')
                else:
                    p.parent.mkdir(exist_ok=True,parents=True)
                    with p.open('xb') as out:out.write(data)
    with (Z/'物理与原始记录指纹.csv').open(encoding='utf-8-sig') as f:
        for i,row in enumerate(csv.DictReader(f),1):
            p=(root/row['file']).resolve()
            assert p.is_relative_to(root)
            assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],p
    print('完成逐文件哈希核验',i)
if __name__=='__main__':restore()
