"""生成云端最小交付压缩包（不含第三方大数据和Git历史）。"""
from pathlib import Path
import zipfile, hashlib
ROOT=Path(__file__).resolve().parents[2]
def main():
    """打包标准数据、可执行脚本和就绪说明并进行ZIP完整性验证。"""
    dest=ROOT/'E001_云端运行资产_20261125.zip'
    paths=[ROOT/'E001_数据与环境就绪说明_20261125.md']
    paths+=sorted(p for p in (ROOT/'data/e001').rglob('*') if p.is_file())
    paths+=sorted(p for p in (ROOT/'scripts/e001').glob('*.py') if p.is_file())
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as f:
        for p in paths:f.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(dest) as f:assert f.testzip() is None
    print(dest.name,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest(),len(paths))
if __name__=='__main__':main()
