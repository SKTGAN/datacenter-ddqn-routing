"""Package source and reviewable closeout artifacts; never run experiments."""
from pathlib import Path
import hashlib
import json
import re
import zipfile

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT.parent/'outputs'/'智算中心DDQN_代码与阶段结果_20261104.zip'
RESULT=ROOT/'results'/'ns3_rich_run'
SOURCE_SUFFIXES={'.py','.cpp','.cc','.c','.h','.hpp','.inc','.md','.txt'}
SECRET_MARKERS=re.compile(rb'-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{32,}')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for data in iter(lambda:handle.read(4*1024*1024),b''):h.update(data)
    return h.hexdigest()


def main():
    assert (ROOT/'阶段结果_20261104.md').is_file() and (ROOT/'更新说明_20261104.md').is_file()
    files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix.lower() in SOURCE_SUFFIXES
           and not (p.suffix=='.py' and ('ppt' in p.name.lower() or 'presentation' in p.name.lower()))]
    for p in RESULT.rglob('*'):
        if not p.is_file() or p.is_symlink():continue
        rel=p.relative_to(ROOT)
        if any(part in ('.cache','.plot_libs','__pycache__','.git') for part in rel.parts):continue
        if p.name.startswith('all_episode_evidence.tar.gz') or p.suffix=='.partial':continue
        files.append(p)
    for name in ['closeout_existing_evidence.json','archived_index_note.json','formal_bc_update_replay.json']:
        required=ROOT/'results'/'ns3_rich_audit'/name
        assert required.is_file(),required
        files.append(required)
    files=sorted(set(files),key=lambda p:p.relative_to(ROOT).as_posix())
    inventory=[]
    for path in files:
        resolved=path.resolve();assert ROOT.resolve() in resolved.parents
        if path.suffix.lower() in SOURCE_SUFFIXES|{'.json','.cfg','.ini'}:
            if SECRET_MARKERS.search(path.read_bytes()):raise RuntimeError('Credential marker detected in '+str(path.relative_to(ROOT)))
        inventory.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=digest(path)))
    manifest=dict(schema='ddqn-closeout-light-package-v1',file_count=len(inventory),
        uncompressed_bytes=sum(row['bytes'] for row in inventory),files=inventory,
        excludes=['all_episode_evidence.tar.gz','runtime caches','.plot_libs','unrelated workspace files'],
        full_evidence_sha256='5217d2370209ad7178f03144c173a35495db24405ad67f39b2a3d40c7a4ea8d1',
        stage_incomplete=True,manifest_self_entry_excluded=True)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True);temporary=OUTPUT.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for path,row in zip(files,inventory):z.write(path,row['path'])
        z.writestr('PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    with zipfile.ZipFile(temporary) as z:
        assert z.testzip() is None,'CRC readback failed'
        assert set(z.namelist())=={r['path'] for r in inventory}|{'PACKAGE_MANIFEST.json'}
        for row in inventory:
            h=hashlib.sha256()
            with z.open(row['path']) as handle:
                for data in iter(lambda:handle.read(4*1024*1024),b''):h.update(data)
            assert h.hexdigest()==row['sha256'],row['path']
    temporary.replace(OUTPUT)
    result=dict(path=str(OUTPUT),bytes=OUTPUT.stat().st_size,sha256=digest(OUTPUT),
        file_count_including_manifest=len(inventory)+1,source_bytes=manifest['uncompressed_bytes'],
        crc_readback_verified=True,all_internal_sha256_verified=True,raw_episode_archive_excluded=True)
    OUTPUT.with_suffix('.verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
