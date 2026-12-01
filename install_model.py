"""Import Colab model ZIP without executing code inside the archive."""
from pathlib import Path, PurePosixPath
import argparse,hashlib,json,shutil,tempfile,zipfile
ROOT=Path(__file__).resolve().parent
NEEDED=['selected.pt','protocol.json','frozen_manifest.json','tokenizer/tokenizer_config.json','encoder_config/config.json']
def install(archive,dest):
    if (dest/'selected.pt').exists():raise ValueError('model/ đã có checkpoint. Hãy đổi tên thư mục model cũ để giữ bản sao trước khi nhập bản khác.')
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        entries={}
        for info in z.infolist():
            path=PurePosixPath(info.filename)
            if path.is_absolute() or '..' in path.parts or '\\' in info.filename or ':' in info.filename:raise ValueError('Đường dẫn ZIP không hợp lệ.')
            if info.is_dir():continue
            if info.filename in entries:raise ValueError('ZIP có tên tệp trùng.')
            entries[info.filename]=info
        absent=[x for x in NEEDED if x not in entries]
        if absent:raise ValueError('Không đúng ZIP model của mục 8B. Thiếu: '+', '.join(absent))
        selected=[n for n in entries if n in NEEDED or n in ('active_environment.json',) or n.startswith(('tokenizer/','encoder_config/'))]
        if sum(entries[n].file_size for n in selected)>4*1024**3:raise ValueError('ZIP giải nén vượt 4 GB.')
        stage=Path(temp)
        for n in selected:
            target=stage/n;target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(n) as source,target.open('wb') as out:shutil.copyfileobj(source,out)
        manifest=json.loads((stage/'frozen_manifest.json').read_text(encoding='utf-8'))
        with (stage/'selected.pt').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=manifest.get('model_sha256'):raise ValueError('Checksum selected.pt không khớp. Hãy tải lại ZIP gốc.')
        meta=json.loads((stage/'protocol.json').read_text(encoding='utf-8'))
        if len(meta.get('aspects',[]))!=10 or meta.get('labels')!=['NONE','Negative','Neutral','Positive']:raise ValueError('Thứ tự nhãn không phù hợp bản ứng dụng này.')
        dest.mkdir(exist_ok=True)
        for n in selected:
            target=dest/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(stage/n,target)
    print('OK: model đã nhập và xác minh SHA-256. Chạy server.py để dùng web.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('zip',nargs='?',default=str(ROOT/'bamibert_v1_model.zip'));a=ap.parse_args()
    try:install(Path(a.zip),ROOT/'model')
    except Exception as e:raise SystemExit(f'LỖI: {e}')
