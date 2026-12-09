"""Independent analytic examples for the exact coflow-time reward identity."""
import json
from pathlib import Path

from ns3_reward_aligned import build_aligned_transitions,exact_group_intervals
from ns3_finetune import read_json


def main():
    menu=[dict(action=None,features=[0.]*24),dict(action=[1,2],features=[1.]*24)]
    decisions=[dict(time_ns=t,choice=None if i==1 else [1,2],candidates=menu)
               for i,t in enumerate([2_000_000,5_000_000,10_000_000])]
    intervals=[dict(start_ns=start,end_ns=end,completed=True) for start,end in
               [(0,7_500_000),(1_000_000,10_100_000),(2_000_000,8_000_000),(4_000_000,14_000_000)]]
    transitions,evidence=build_aligned_transitions(decisions,intervals,15_000_000,0)
    assert [row['exact_active_group_duration_ns'] for row in transitions]==[10_000_000,15_500_000,4_100_000]
    assert evidence['prefix_duration_ns']==3_000_000
    assert abs(evidence['exact_full_objective']-(-.815))<1e-12
    assert [row['bootstrap_discount'] for row in transitions]==[1.,1.,0.]
    assert transitions[0]['features']==[1.]*24 and transitions[1]['features']==[0.]*24
    changed=[{**row,'choice':None} for row in decisions]
    hold,_=build_aligned_transitions(changed,intervals,15_000_000,0)
    assert [row['reward'] for row in transitions]==[row['reward'] for row in hold]
    capped=[dict(row) for row in intervals]
    capped[-1].update(end_ns=20_000_000,completed=False)
    unfinished,cap_evidence=build_aligned_transitions(decisions,capped,20_000_000,1)
    assert abs(cap_evidence['exact_full_objective']-(-1.115))<1e-12
    assert unfinished[-1]['unfinished_penalty']==.15
    empty,empty_evidence=build_aligned_transitions([],capped,20_000_000,1)
    assert empty==[] and abs(empty_evidence['reconstructed_full_objective']+1.115)<1e-12
    # A previously completed episode is only a deterministic parser/identity fixture,
    # not a training example for either new reward variant.
    folder=Path(__file__).resolve().parent/'results/ns3_finetune_final/training_seed7/episode001_trace8000'
    measured=read_json(folder/'summary.json')
    actual,terminal=exact_group_intervals(folder,measured)
    rows=[json.loads(line) for line in (folder/'joint_ddqn/decisions.jsonl').read_text().splitlines() if line]
    rows=[row for row in rows if row['candidates'] and row['time_ns']<=terminal]
    _,real=build_aligned_transitions(rows,actual,terminal,0)
    assert abs(real['exact_full_objective']+measured['policies']['joint_ddqn']['mean_cct_ms']/10)<1e-12
    print(json.dumps(dict(passed=True,synthetic_full_return=evidence['exact_full_objective'],
        unfinished_full_return=cap_evidence['exact_full_objective'],
        real_fixture_mean_cct_ms=real['capped_mean_cct_ms'],real_identity_error=real['objective_identity_abs_error'],
        checks=['fractional-ms exact overlaps','decision-prefix accounting','gamma one with terminal zero bootstrap',
                'no request penalty','unfinished cap plus explicit penalty','empty menu makes no experience',
                'actual starts consistent between FCT and JOINT_OBS'])))


if __name__=='__main__':main()
