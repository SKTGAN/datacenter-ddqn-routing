"""Post-evaluation objective diagnostic; never changes a frozen policy or protocol."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    results=json.loads((args.directory/'test_results.json').read_text())
    rows=[]
    for result in results:
        if result['adapter_policy'] not in ['joint_ddqn','joint_rule','joint_hold']:continue
        folder=args.directory/result['directory']/result['adapter_policy']
        obs=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines() if line]
        end=result['last_completion_ns'] if not result['unfinished'] else 2_100_000_000
        obs=[row for row in obs if row['time_ns']<=end]
        def discount(t):return .995**((t-2_000_000_000)/1e6)
        request=-.012*sum(discount(row['time_ns']) for row in obs if row['candidates'] and row['choice'] is not None)
        groups=0.
        for i,row in enumerate(obs):
            until=min(end,obs[i+1]['time_ns'] if i+1<len(obs) else end)
            groups-=.002*row['active_groups']*(until-row['time_ns'])/1e6*discount(row['time_ns'])
        terminal=(-.3*math.log1p((result['mean_cct_ms'] or 100.)/10.)-.15*result['unfinished_coflows'])*discount(end)
        rows.append(dict(policy=result['policy'],trace_seed=result['trace_seed'],mean_cct_ms=result['mean_cct_ms'],
            request_component=request,active_group_component=groups,terminal_component=terminal,
            measured_objective=request+groups+terminal,
            requests=sum(row['choice'] is not None for row in obs if row['candidates'])))
    grouped=defaultdict(list)
    for row in rows:grouped[row['policy']].append(row)
    fields=['mean_cct_ms','requests','request_component','active_group_component','terminal_component','measured_objective']
    summary={name:{key:statistics.mean(row[key] for row in values) for key in fields} for name,values in grouped.items()}
    value=dict(scope='Post hoc diagnostic only; no fitting, selection, or metric changes. Higher objective is better; lower CCT is better.',
        calculation='Discount from common t=2s using logged left-observed group counts, request times and real terminal. Common pre-first-observation interval is omitted. This summarizes the chosen reward, not a new performance claim.',
        summary=summary,rows=rows)
    (args.directory/'reward_diagnostic.json').write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
