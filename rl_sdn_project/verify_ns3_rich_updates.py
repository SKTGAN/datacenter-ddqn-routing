"""Recompute recorded DDQN updates from real replay and verify saved weights.

Read-only to all experiments/checkpoints. This is a deterministic provenance
replay using frozen learner source, not an independent implementation of Adam.
The separate finite-difference/Double-Q fixtures test numerical semantics.
"""
import argparse
from collections import deque
import gzip
import importlib
import json
import os
from pathlib import Path
import sys
import time

for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
import numpy as np


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def gz(path):
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)
def require(ok,message):
    if not ok:raise ValueError(message)
def layer_error(model,payload):
    return max(float(np.max(np.abs(a-np.asarray(b)))) for pair,layer in zip(zip(model.weights,model.biases),payload['layers']) for a,b in zip(pair,(layer['weights'],layer['bias'])))


def doubleq_fixtures(Learner):
    results=[]
    for tied in (False,True):
        learner=Learner(71,'audit');captured=[]
        features=[]
        for i in range(3):
            row=[0.]*56;row[0]=i;row[10]=float(i==1);features.append(row)
        class FakeOnline:
            def forward(self,rows):return np.array([([4.,4.,1.] if tied else [4.,6.,1.])[int(row[0])] for row in rows])
            def update(self,rows,targets):captured.extend(targets.tolist());return 0.
        class FakeTarget:
            def forward(self,rows):return np.array([[100.,7.,999.][int(row[0])] for row in rows])
        learner.online=FakeOnline();learner.target=FakeTarget()
        learner.replay.append((features[0],2.,features,.5));learner.learn(1,batch_size=1)
        require(captured==[5.5],'Online argmax / target evaluation incorrect')
        results.append(dict(tie_case=tied,expected_target=5.5,actual_target=captured[0]))
    learner=Learner(71,'terminal');captured=[]
    learner.online=FakeOnline();learner.target=FakeTarget();learner.replay.append((features[0],-3.,[],0.))
    learner.learn(1,batch_size=1);require(captured==[-3.],'Terminal transition bootstrapped')
    return results


def verify_bc(run,protocol,learning,seeds):
    data=gz(run/'bc_dataset.json.gz');keep=[i for i,r in enumerate(data) if r['teacher_action'] is None]
    move=[i for i,r in enumerate(data) if r['teacher_action'] is not None];reports=[]
    for seed in seeds:
        start=time.perf_counter();rng=np.random.default_rng(seed);model=learning.RichScorer(rng)
        for _ in range(protocol['bc_updates']):
            if keep and move:
                indices=[keep[int(rng.integers(len(keep)))] for _ in range(8)]+[move[int(rng.integers(len(move)))] for _ in range(8)]
            else:indices=rng.integers(len(data),size=protocol['bc_batch_menus']).tolist()
            model.bc_update([data[i] for i in indices])
        calibration=learning.calibrate_bc_bias(model,data)
        expected=read(run/f'bc_only_seed{seed}/final_model.json');error=layer_error(model,expected)
        require(error<1e-10,'BC weights not reproduced from real teacher menus')
        require(calibration['argmax_changes']==0,'Calibration changed teacher-menu ranking')
        result=dict(seed=seed,teacher_menus=len(data),bc_updates=protocol['bc_updates'],
                    final_weight_error=error,bias_shift=calibration['bias_shift'],elapsed_seconds=time.perf_counter()-start)
        reports.append(result);print(json.dumps(result),flush=True)
    return reports


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--family',action='append');p.add_argument('--seed',type=int,action='append');p.add_argument('--include-bc',action='store_true');p.add_argument('--bc-only',action='store_true');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();require(not args.output.exists(),'Audit output exists');run=args.run
    protocol=read(run/'protocol.json');sys.path.insert(0,str(run/'source_snapshot'))
    learning=importlib.import_module('ns3_rich_learning');trainer=importlib.import_module('ns3_rich_train')
    report=dict(doubleq_fixtures=doubleq_fixtures(learning.RichLearner),learners=[],scope='Frozen-code deterministic update provenance replay; no environment reruns')
    if args.include_bc or args.bc_only:report['behavior_cloning']=verify_bc(run,protocol,learning,args.seed or protocol['training_seeds'])
    for family in ([] if args.bc_only else args.family or protocol['rl_variants']):
        for seed in args.seed or protocol['training_seeds']:
            begun=time.perf_counter();folder=run/f'{family}_seed{seed}';curve=read(folder/'learning_curve.json')
            learner=learning.RichLearner(seed,family,protocol['replay_capacity']);initial=read(folder/'checkpoints/episode000.json')
            if family=='bc_ddqn':learner.load_initial_payload(initial)
            require(layer_error(learner.online,initial)==0,'Initial weights mismatch')
            max_loss_error=max_behavior_error=0.
            for index,entry in enumerate(curve):
                if index%protocol['rollout_batch']==0:
                    behavior=read(folder/'checkpoints'/f'behaviour_batch{index:03d}.json')
                    delta=layer_error(learner.online,behavior);max_behavior_error=max(max_behavior_error,delta)
                    require(delta<1e-10,'Behavior weights not produced by previous real updates')
                ep=folder/f'episode{index+1:03d}_{entry["condition"]}_seed{entry["trace_seed"]}'
                transitions=gz(ep/'training_transitions.json.gz')['transitions']
                decisions=[row for row in (json.loads(line) for line in (ep/'rich_ddqn/decisions.jsonl').read_text().splitlines()) if row['candidates']]
                decision_map={r['time_ns']:r for r in decisions}
                for row in transitions:
                    learner.replay.append((row['features'],row['reward'],row['next_candidates'],row['bootstrap_discount']))
                    learner.collect_features([item['features'] for item in decision_map[row['time_ns']]['candidates']])
                loss=learner.learn(protocol['gradient_updates_per_episode'],protocol['batch_size'])
                max_loss_error=max(max_loss_error,abs(loss-entry['loss']))
                require(abs(loss-entry['loss'])<1e-9,'Replayed loss differs')
            final=read(folder/'final_model.json');final_error=layer_error(learner.online,final)
            require(final_error<1e-10,'Final checkpoint not reproduced from real training episodes')
            deltas=[np.asarray(new[key])-np.asarray(old[key]) for old,new in zip(initial['layers'],final['layers']) for key in ('weights','bias')]
            changed_parameters=sum(int(np.count_nonzero(np.abs(delta)>1e-12)) for delta in deltas)
            parameter_change_l2=float(np.sqrt(sum(float(np.sum(delta*delta)) for delta in deltas)))
            restored=learning.RichLearner(seed,family,protocol['replay_capacity'])
            state,restored_curve=trainer.load_resume_state(folder,restored,protocol)
            require(state['completed']==len(curve) and len(restored_curve)==len(curve),'Resume lost episodes')
            require(restored.rng.bit_generator.state==learner.rng.bit_generator.state,'Resume lost RNG state')
            require(len(restored.replay)==len(learner.replay),'Resume lost replay size')
            for original,copy in zip(learner.online.parameters(),restored.online.parameters()):require(np.max(np.abs(original-copy))<1e-10,'Resume weights differ')
            original_loss=learner.learn(1,protocol['batch_size']);restored_loss=restored.learn(1,protocol['batch_size'])
            require(abs(original_loss-restored_loss)<1e-9,'Resume next update diverged')
            next_error=max(float(np.max(np.abs(a-b))) for a,b in zip(learner.online.parameters(),restored.online.parameters()))
            require(next_error<1e-10,'Resume optimizer/target did not reproduce next weights')
            record=dict(family=family,seed=seed,real_episodes_replayed=len(curve),original_updates=len(curve)*protocol['gradient_updates_per_episode'],
                        max_loss_error=max_loss_error,max_behavior_weight_error=max_behavior_error,final_weight_error=final_error,
                        changed_parameters=changed_parameters,parameter_change_l2=parameter_change_l2,
                        resume_next_update_weight_error=next_error,elapsed_seconds=time.perf_counter()-begun)
            report['learners'].append(record);print(json.dumps(record),flush=True)
    report['passed']=True;args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':main()
