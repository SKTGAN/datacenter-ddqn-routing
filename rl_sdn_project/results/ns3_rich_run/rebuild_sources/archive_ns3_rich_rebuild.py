"""Read frozen ns-3 source/build state into a standalone reconstruction archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('ns3',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();root=args.ns3.resolve();out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    def git(*args):return subprocess.check_output(['git',*args],cwd=root)
    head=git('rev-parse','HEAD').decode().strip()
    assert head=='a365820d0857b55db44b2443852e4192cdbe7fe1'
    binary=root/'build/scratch/network-load-balance';before=sha(binary)
    assert before=='290d39a65db8cc7e35613bbb2c9d9a6efcbc997bffd164ad2eb7329f380cccf2'
    (out/'git_head.txt').write_text(head+'\n')
    for name,args in [('git_status.txt',('status','--short')),('git_remotes.txt',('remote','-v')),
                      ('git_diff_stat.txt',('diff','--stat','HEAD'))]:
        (out/name).write_bytes(git(*args))
    patch=git('diff','--binary','--full-index','HEAD','--')
    (out/'author_to_rich_full.patch').write_bytes(patch)
    assert b'PROLET_TIMEOUT_LB_NS' in patch and b'ns3-rich-observation-v1' in patch
    modified=[s for s in git('diff','--name-only','HEAD','--').decode().splitlines() if s]
    untracked=[s for s in git('ls-files','--others','--exclude-standard').decode().splitlines() if s]
    (out/'untracked_paths.json').write_text(json.dumps(untracked,indent=2)+'\n')
    if untracked:
        with tarfile.open(out/'untracked_sources.tar.gz','w:gz') as archive:
            for name in untracked:
                archive.add(root/name,arcname=name,recursive=False)
    source_hashes={name:sha(root/name) for name in modified}
    # Check the complete patch on HEAD copies in an isolated, non-live directory.
    check=out/'patch_application_check';check.mkdir()
    for name in modified:
        path=check/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(git('show',head+':'+name))
    subprocess.run(['git','apply','--check',str(out/'author_to_rich_full.patch')],cwd=check,check=True)
    subprocess.run(['git','apply',str(out/'author_to_rich_full.patch')],cwd=check,check=True)
    assert {name:sha(check/name) for name in modified}==source_hashes
    project=Path(__file__).resolve().parent
    dependencies=['ns3_joint_patch.py','ns3_joint_observer.inc','ns3_rich_patch.py','ns3_rich_observer.inc',
                  'ns3_rich_episode.py','ns3_rich_controller.py','ns3_rich_policy.py','joint_policy.py',
                  'ns3_joint_adapter.py','prolet_smoke.py','PROLET_REPRO.md','NS3_JOINT_REPRO.md']
    depdir=out/'implementation_dependencies';depdir.mkdir()
    for name in dependencies:shutil.copy2(project/name,depdir/name)
    (out/'waf_build_cache.py.txt').write_bytes((root/'build/c4che/_cache.py').read_bytes())
    for name,source in [('configure_log.txt',root.parent/'rich-configure.log'),
                        ('build_log.txt',root.parent/'rich-build.log'),('waf_config_log.txt',root/'build/config.log')]:
        if source.exists():shutil.copy2(source,out/name)
    driver=root.parent/'pypy2.7-v7.3.17-linux64/bin/pypy'
    original_tar=root.parent/'pypy2.tar.bz2'
    if original_tar.exists():shutil.copy2(original_tar,out/'pypy2.7-v7.3.17-linux64.tar.bz2')
    env=dict(os.environ,LD_LIBRARY_PATH=str(root/'build'))
    versions={}
    for name,command in [('gxx',['g++','--version']),('gcc',['gcc','--version']),('glibc',['ldd','--version']),
                         ('pypy',[str(driver),'--version']),('uname',['uname','-a']),
                         ('binary_ldd',['ldd',str(binary)])]:
        result=subprocess.run(command,text=True,capture_output=True,env=env,check=True)
        versions[name]=result.stdout+result.stderr
    versions['os_release']=Path('/etc/os-release').read_text()
    versions['compiler_flags']=[line for line in (root/'build/c4che/_cache.py').read_text().splitlines()
        if line.startswith(('CXXFLAGS =','CXX =','BUILD_PROFILE =','NS3_ENABLED_MODULES =','ENABLE_EXAMPLES =','ENABLE_TESTS =','ENABLE_PYTHON_BINDINGS ='))]
    (out/'environment.json').write_text(json.dumps(versions,indent=2)+'\n')
    runtime=[binary,*sorted((root/'build').glob('libns3*.so')),root/'config/leaf_spine_128_100G_OS2.txt',root/'run.py']
    runtime_hashes={str(path.relative_to(root)):sha(path) for path in runtime}
    with tarfile.open(out/'compiled_runtime.tar.gz','w:gz',compresslevel=3) as archive:
        for path in runtime:archive.add(path,arcname=str(path.relative_to(root)),recursive=False)
    with tarfile.open(out/'compiled_runtime.tar.gz','r:gz') as archive:
        for name,digest in runtime_hashes.items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest
    assert sha(binary)==before and {name:sha(root/name) for name in modified}==source_hashes
    manifest=dict(schema='ns3-rich-rebuild-archive-v1',git_head=head,git_remote='https://github.com/MUN-DML/prolet.git',
        full_patch_sha256=sha(out/'author_to_rich_full.patch'),modified_source_sha256=source_hashes,
        untracked_paths=untracked,patch_verified_against_head_and_matches_live_sources=True,
        binary_sha256=before,runtime_files_sha256=runtime_hashes,
        runtime_tar_sha256=sha(out/'compiled_runtime.tar.gz'),
        dependency_sha256={name:sha(depdir/name) for name in dependencies},
        pypy_archive_sha256=sha(out/'pypy2.7-v7.3.17-linux64.tar.bz2') if original_tar.exists() else None,
        frozen_live_files_unchanged=True,fresh_recompilation_performed=False)
    (out/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(output=str(out),files=len(modified),untracked=len(untracked),runtime_files=len(runtime),binary_sha256=before)))


if __name__=='__main__':main()
