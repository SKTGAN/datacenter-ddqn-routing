"""Diagnostic throughput probe; identical physical trace, distinct output dirs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

p=argparse.ArgumentParser()
p.add_argument('--workers',type=int,default=4)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--trace',type=Path,required=True)
p.add_argument('--root',type=Path,required=True)
a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
def run(i):
    directory=a.output/f'worker{i}'
    args=['/usr/bin/time','-v','-o',str(a.output/f'time{i}.txt'),sys.executable,
        str(Path(__file__).with_name('ns3_rich_episode.py')),str(a.root),
        '--output',str(directory),'--trace',str(a.trace),'--policy','fecmp',
        '--seed','7793','--horizon-ms','200','--observation-delay-us','1000','--delay-us','6000']
    with (a.output/f'worker{i}.stdout').open('w') as log:
        r=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    result={'worker':i,'returncode':r.returncode}
    if (directory/'summary.json').exists():
        s=json.loads((directory/'summary.json').read_text())['policies']['fecmp']
        result.update({k:s[k] for k in ['simulation_wall_s','completed','unfinished','mean_cct_ms']})
        result['fct_sha256']=hashlib.sha256((directory/'fecmp/trace_out_fct.txt').read_bytes()).hexdigest()
    timing=(a.output/f'time{i}.txt').read_text()
    result['max_rss_kb']=int(re.search(r'Maximum resident set size \(kbytes\): (\d+)',timing)[1])
    return result
started=time.monotonic()
with ThreadPoolExecutor(max_workers=a.workers) as pool: results=list(pool.map(run,range(a.workers)))
elapsed=time.monotonic()-started
out=dict(workers=a.workers,elapsed_s=elapsed,seconds_per_episode=elapsed/a.workers,
         episodes_per_hour=3600*a.workers/elapsed,results=results)
(a.output/'benchmark.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
