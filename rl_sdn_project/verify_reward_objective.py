"""Independent hand-calculated checks of the packet reward objective."""
import json
from ns3_reward_aligned import build_aligned_transitions


def decision(milliseconds):
    return {'time_ns':int(milliseconds*1e6),'choice':None,
            'candidates':[{'action':None,'features':[0.]*24}]}


def main():
    intervals=[{'start_ns':a*10**6,'end_ns':b*10**6}
               for a,b in [(0,4),(1,6),(0,10),(3,8)]]
    transitions,evidence=build_aligned_transitions(
        [decision(x) for x in [2,5,9]],intervals,11*10**6,0)
    expected=[-.25,-.20,-.025]
    assert all(abs(row['reward']-value)<1e-12 for row,value in zip(transitions,expected))
    assert abs(evidence['prefix_reward']+.125)<1e-12
    assert abs(evidence['exact_full_objective']+.60)<1e-12
    # More KEEP opportunities cannot change the objective when physical
    # completions are unchanged. Idle time after completion costs nothing.
    _,dense=build_aligned_transitions([decision(x) for x in [.5,1,2,4,5,7,9]],intervals,20*10**6,0)
    _,empty=build_aligned_transitions([],intervals,20*10**6,0)
    assert abs(dense['exact_full_objective']+.60)<1e-12
    assert abs(empty['exact_full_objective']+.60)<1e-12
    unfinished=[dict(row) for row in intervals]
    unfinished[-1]['end_ns']=12*10**6
    _,penalized=build_aligned_transitions([decision(x) for x in [2,5,9]],unfinished,12*10**6,1)
    assert abs(penalized['exact_full_objective']+.85)<1e-12
    print(json.dumps({'hand_calculated_transition_rewards':expected,
                      'completed_mean_cct_ms':6.,'full_return':-.6,
                      'unfinished_capped_mean_cct_ms':7.,'unfinished_return':-.85,
                      'decision_density_invariance':'passed','post_completion_idle_invariance':'passed',
                      'empty_decision_case':'passed'},indent=2))


if __name__=='__main__':
    main()
