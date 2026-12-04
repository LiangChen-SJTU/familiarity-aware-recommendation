"""Download the frozen official release and extract only the two approved CSVs."""
from pathlib import Path
import hashlib
import json
import os
import time
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'
URL = 'https://zenodo.org/records/18164998/files/KuaiRec.zip?download=1'
MD5 = '261550d472c48eff4990fb13c0e5bcf7'

def dump(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def hashes(path):
    a, b = hashlib.md5(), hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(8 << 20), b''):
            a.update(part); b.update(part)
    return {'md5': a.hexdigest(), 'sha256': b.hexdigest(), 'bytes': path.stat().st_size}

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    archive, partial = RAW / 'KuaiRec.zip', RAW / 'KuaiRec.zip.part'
    started = time.time()
    if not archive.exists():
        for attempt in range(1, 6):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                headers = {'User-Agent': 'KuaiRec-research-data-audit/1.0'}
                if offset:
                    headers['Range'] = f'bytes={offset}-'
                req = urllib.request.Request(URL, headers=headers)
                with urllib.request.urlopen(req, timeout=90) as response:
                    resumed = response.status == 206 and offset > 0
                    if resumed:
                        assert response.headers.get('Content-Range', '').startswith(f'bytes {offset}-')
                    else:
                        offset = 0
                    total = int(response.headers.get('Content-Length', 0)) + offset
                    last = 0
                    with partial.open('ab' if resumed else 'wb') as out:
                        while True:
                            block = response.read(2 << 20)
                            if not block:
                                break
                            out.write(block); offset += len(block)
                            if time.time() - last > 10:
                                out.flush()
                                state = dict(time=time.time(), phase='downloading', pid=os.getpid(), attempt=attempt, bytes=offset, total_bytes=total, elapsed=time.time()-started)
                                dump(HERE / 'download-status.json', state)
                                print(json.dumps(state), flush=True)
                                last = time.time()
                digest = hashes(partial)
                if digest['md5'] != MD5:
                    raise RuntimeError(f'official MD5 mismatch: {digest}')
                partial.replace(archive)
                break
            except Exception as exc:
                dump(HERE / 'download-status.json', dict(time=time.time(), phase='download_retry', attempt=attempt, error=repr(exc)))
                if attempt == 5:
                    raise
                time.sleep(min(attempt * 2, 10))
    digest = hashes(archive)
    assert digest['md5'] == MD5, digest
    outputs = []
    with zipfile.ZipFile(archive) as z:
        for basename in ['big_matrix.csv', 'item_daily_features.csv']:
            members = [i for i in z.infolist() if Path(i.filename).name == basename and not i.filename.startswith('__MACOSX/')]
            assert len(members) == 1, members
            member = members[0]
            target = RAW / basename
            if not target.exists():
                temp = RAW / (basename + '.part')
                with z.open(member) as src, temp.open('wb') as dst:
                    for block in iter(lambda: src.read(8 << 20), b''):
                        dst.write(block)
                temp.replace(target)
            assert target.stat().st_size == member.file_size
            outputs.append(dict(name=basename, zip_member=member.filename, **hashes(target)))
    result = dict(time=time.time(), owner_chat=1, phase='complete', url=URL, official_md5=MD5, archive=digest, files=outputs, elapsed=time.time()-started)
    dump(HERE / 'download-manifest.json', result)
    dump(HERE / 'download-status.json', result)
    print(json.dumps(result), flush=True)

if __name__ == '__main__':
    main()
