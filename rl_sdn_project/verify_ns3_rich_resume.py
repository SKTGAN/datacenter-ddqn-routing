"""Check atomic learner recovery preserves the next stochastic DDQN update."""
import json
from pathlib import Path
import tempfile
import numpy as np

from coflow_joint_v2 import json_hash
from ns3_rich_learning import RichLearner
from ns3_rich_train import save_resume_state,load_resume_state,write_gzip
from ns3_finetune import write_json


def main():
    rng=np.random.default_rng(7631)
    learner=RichLearner(7,'resume_check')
    records=[]
    for index in range(5):
        features=rng.random(56).tolist();features[10]=0.
        keep=rng.random(56).tolist();keep[10]=1.
        future=[features,keep] if index<4 else []
        row=dict(features=features,reward=-.03*(index+1),next_candidates=future,bootstrap_discount=1. if future else 0.)
        records.append(row)
        learner.replay.append((features,row['reward'],future,row['bootstrap_discount']))
        learner.collect_features([features,keep])
    learner.learn(8)
    frozen=dict(gradient_updates_per_episode=8)
    with tempfile.TemporaryDirectory(prefix='rich-resume-check-') as temporary:
        folder=Path(temporary);run=folder/'episode001_toy_seed1';run.mkdir()
        write_gzip(run/'training_transitions.json.gz',dict(transitions=records))
        write_json(folder/'learning_curve.json',[dict(condition='toy',trace_seed=1,total_collected_transitions=5)])
        save_resume_state(folder,learner,1,'toy-initial-file',json_hash(frozen))
        restored=RichLearner(7,'resume_check')
        state,_=load_resume_state(folder,restored,frozen)
        assert state['completed']==1 and len(restored.replay)==5
        learner.learn(8);restored.learn(8)
        for left,right in zip(learner.online.parameters(),restored.online.parameters()):np.testing.assert_array_equal(left,right)
        for left,right in zip(learner.online.moments,restored.online.moments):np.testing.assert_array_equal(left,right)
        assert learner.rng.bit_generator.state==restored.rng.bit_generator.state
    print(json.dumps(dict(passed=True,online_parameter_max_error=0.,adam_moment_max_error=0.,
        next_update_rng_identical=True,synthetic_fixture_only=True)))


if __name__=='__main__':main()
