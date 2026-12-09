"""Archive a completed native study and expose concise review files on E:."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('native',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();src=a.native.resolve();dst=a.destination.resolve()
    assert src!=dst and src not in dst.parents
    for name in ['protocol.json','summary.json','training_summaries.json']:
        assert (src/name).is_file(),f'Study is not complete: {name}'
    state=json.loads((src/'summary.json').read_text(encoding='utf-8'))
    if not state.get('stage_incomplete',False):
        for name in ['test_results.json','ood_results.json']:assert (src/name).is_file(),name
    dst.mkdir(parents=True,exist_ok=True)
    copied=[]
    for file in src.iterdir():
        if file.is_file() and file.suffix in ('.json','.csv','.md'):
            shutil.copy2(file,dst/file.name);copied.append(file.name)
    for directory in src.iterdir():
        if not directory.is_dir():continue
        if directory.name in ('source_snapshot','rebuild_sources','analysis_sources','audit'):
            shutil.copytree(directory,dst/directory.name,dirs_exist_ok=True);continue
        if not directory.name.startswith(('scratch_ddqn_seed','bc_ddqn_seed','bc_only_seed')):continue
        target=dst/directory.name;target.mkdir(exist_ok=True)
        for file in directory.iterdir():
            if file.is_file() and (file.suffix=='.json' or file.name=='resume_state.json.gz'):
                shutil.copy2(file,target/file.name);copied.append(str(file.relative_to(src)))
        if (directory/'checkpoints').is_dir():
            shutil.copytree(directory/'checkpoints',target/'checkpoints',dirs_exist_ok=True)
    protocol=json.loads((src/'protocol.json').read_text(encoding='utf-8'))
    for seed,location in protocol['legacy_reference_models'].items():
        model=Path(location)
        assert sha(model)==protocol['legacy_reference_sha256'][seed]
        target=dst/f'legacy24_reference_seed{seed}';target.mkdir(exist_ok=True)
        shutil.copy2(model,target/'final_model.json')
    # Snapshot every input and output file, including raw episodes and behavior
    # checkpoints. Destination is outside src to prevent recursive inclusion.
    files=sorted(p for p in src.rglob('*') if p.is_file())
    manifest=[dict(path=str(p.relative_to(src)),size=p.stat().st_size,sha256=sha(p)) for p in files]
    (dst/'full_evidence_manifest.json').write_text(json.dumps(dict(native_source=str(src),file_count=len(manifest),
        total_uncompressed_bytes=sum(row['size'] for row in manifest),files=manifest),indent=2)+'\n',encoding='utf-8')
    archive=dst/'all_episode_evidence.tar.gz';temporary=dst/'all_episode_evidence.tar.gz.partial'
    with tarfile.open(temporary,'w:gz',compresslevel=1) as tar:
        for file in files:tar.add(file,arcname=str(file.relative_to(src)),recursive=False)
    temporary.replace(archive)
    digest=sha(archive)
    archived={};expected={row['path']:row for row in manifest}
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            if not member.isfile():continue
            archived[member.name]=member.size;h=hashlib.sha256()
            with tar.extractfile(member) as handle:
                for block in iter(lambda:handle.read(8*1024*1024),b''):h.update(block)
            assert h.hexdigest()==expected[member.name]['sha256'],member.name
    assert archived=={row['path']:row['size'] for row in manifest},'Archive inventory differs from source'
    (dst/'archive_sha256.txt').write_text(f'{digest}  {archive.name}\n',encoding='ascii')
    record=dict(archive=str(archive),sha256=digest,archive_bytes=archive.stat().st_size,
        stage_incomplete=state.get('stage_incomplete',False),
        source_file_count=len(manifest),total_uncompressed_bytes=sum(row['size'] for row in manifest),
        archive_inventory_verified=True,all_archived_file_hashes_verified=True,native_source_retained=str(src),review_files=copied,
        extraction='tar -xzf all_episode_evidence.tar.gz -C <new empty directory>',
        path_note='Native protocol/config absolute paths identify the original execution. Archived relative file paths match full_evidence_manifest.json.')
    (dst/'ARCHIVE.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='review_files'},indent=2),flush=True)


if __name__=='__main__':main()
