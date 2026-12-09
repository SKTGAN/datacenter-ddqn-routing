"""NumPy-only behavior cloning and DDQN for the shared 56-input scorer."""
from collections import deque
import math
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np

from coflow_joint_v2 import DenseScorer,Learner,json_hash
from ns3_rich_policy import FEATURES,SCHEMA,RichPolicy


def greedy_index(values,features):
    values=np.asarray(values)
    tied=np.flatnonzero(values==values.max())
    keep=[int(index) for index in tied if features[index][10]>.5]
    return keep[0] if keep else int(tied[0])


class RichScorer(DenseScorer):
    def __init__(self,rng):
        super().__init__([56,128,64,1],rng,0.,False)

    def payload(self,metadata):
        return dict(schema=SCHEMA,input_dim=56,feature_names=list(FEATURES),
            prior_weight=0.,zero_rule_feature=False,
            layers=[dict(weights=w.tolist(),bias=b.tolist()) for w,b in zip(self.weights,self.biases)],
            metadata=metadata)

    def output_gradients(self,activations,output_gradient):
        gradient=np.asarray(output_gradient,dtype=np.float64)[:,None]
        gradients=[]
        for index in range(len(self.weights)-1,-1,-1):
            gradients[0:0]=[gradient.T@activations[index],gradient.sum(axis=0)]
            if index:
                gradient=(gradient@self.weights[index])*(activations[index]>0)
        return gradients

    def apply_gradients(self,gradients,learning_rate=.0003):
        norm=math.sqrt(sum(float(np.sum(item*item)) for item in gradients))
        clip=min(1.,10./max(norm,1e-12))
        self.steps+=1
        for parameter,grad,first,second in zip(self.parameters(),gradients,self.moments,self.variances):
            grad=grad*clip
            first*=.9;first+=.1*grad
            second*=.999;second+=.001*grad*grad
            parameter-=learning_rate*(first/(1-.9**self.steps))/(np.sqrt(second/(1-.999**self.steps))+1e-8)
        assert all(np.isfinite(value).all() for value in self.parameters())

    def bc_loss_and_gradients(self,examples):
        features=[];spans=[]
        for example in examples:
            start=len(features);features.extend(example['features'])
            assert 0<=example['target_index']<len(example['features'])
            spans.append((start,len(features),example['target_index']))
        scores,activations=self.forward(features,cache=True)
        output_gradient=np.zeros(len(features))
        loss=0.;correct=0
        for start,end,target in spans:
            values=scores[start:end]
            shifted=values-values.max()
            weights=np.exp(shifted)
            denominator=weights.sum()
            probabilities=weights/denominator
            loss+=math.log(float(denominator))-float(shifted[target])
            output_gradient[start:end]=probabilities/len(examples)
            output_gradient[start+target]-=1./len(examples)
            correct+=int(greedy_index(values,features[start:end])==target)
        return loss/len(examples),self.output_gradients(activations,output_gradient),correct/len(examples)

    def bc_update(self,examples):
        loss,gradients,accuracy=self.bc_loss_and_gradients(examples)
        self.apply_gradients(gradients)
        assert math.isfinite(loss)
        return dict(loss=loss,batch_accuracy=accuracy)


class RichLearner(Learner):
    def __init__(self,seed,variant,replay_capacity=8192):
        self.seed=seed;self.variant=variant
        self.rng=np.random.default_rng(seed)
        self.online=RichScorer(self.rng)
        self.target=RichScorer(self.rng)
        self.target.copy_from(self.online)
        self.replay=deque(maxlen=replay_capacity)
        self.updates=0
        self.initial_hash=json_hash(self.online.payload({}))
        self.feature_min=np.full(56,np.inf)
        self.feature_max=np.full(56,-np.inf)
        self.feature_sum=np.zeros(56)
        self.feature_count=0

    def load_initial_payload(self,payload):
        RichPolicy(payload)
        assert payload['input_dim']==56 and payload['prior_weight']==0.
        for index,layer in enumerate(payload['layers']):
            w=np.asarray(layer['weights']);b=np.asarray(layer['bias'])
            assert w.shape==self.online.weights[index].shape
            assert b.shape==self.online.biases[index].shape
            self.online.weights[index]=w.copy();self.online.biases[index]=b.copy()
        self.target.copy_from(self.online)
        self.initial_hash=json_hash(self.online.payload({}))
        # Adam moments remain freshly initialized, deliberately excluding BC state.
        assert self.online.steps==0 and self.updates==0

    def collect_features(self,features):
        values=np.asarray(features)
        assert values.ndim==2 and values.shape[1]==56 and np.isfinite(values).all()
        self.feature_min=np.minimum(self.feature_min,values.min(axis=0))
        self.feature_max=np.maximum(self.feature_max,values.max(axis=0))
        self.feature_sum+=values.sum(axis=0);self.feature_count+=len(values)

    def action(self,context,epsilon=0.,collect_features=False):
        keys=list(context);features=list(context.values())
        if collect_features:RichLearner.collect_features(self,features)
        if epsilon and self.rng.random()<epsilon:return keys[int(self.rng.integers(len(keys)))]
        return keys[greedy_index(self.online.forward(features),features)]

    def learn(self,updates,batch_size=32):
        if not self.replay:raise RuntimeError('No authentic replay')
        replay=list(self.replay);losses=[]
        for _ in range(updates):
            indices=self.rng.integers(len(replay),size=batch_size)
            batch=[replay[index] for index in indices]
            current=np.asarray([row[0] for row in batch])
            targets=np.asarray([row[1] for row in batch])
            future=[];spans=[]
            for _,_,following,_ in batch:
                start=len(future);future.extend(following);spans.append((start,len(future)))
            if future:
                online=self.online.forward(future);target=self.target.forward(future)
                for index,(start,end) in enumerate(spans):
                    if end>start:
                        chosen=start+greedy_index(online[start:end],future[start:end])
                        targets[index]+=batch[index][3]*target[chosen]
            losses.append(self.online.update(current,targets))
            self.updates+=1
            if self.updates%40==0:self.target.copy_from(self.online)
        return float(np.mean(losses))

    def payload(self,metadata):
        metadata={**metadata,'training_seed':self.seed,'variant':self.variant,
            'gradient_updates':self.updates,'initial_parameter_sha256':self.initial_hash}
        if self.feature_count:
            metadata['feature_statistics']=dict(names=list(FEATURES),count=self.feature_count,
                min=self.feature_min.tolist(),max=self.feature_max.tolist(),
                mean=(self.feature_sum/self.feature_count).tolist())
        payload=self.online.payload(metadata)
        payload['metadata']['final_parameter_sha256']=json_hash(self.online.payload({}))
        return payload


def bc_metrics(model,examples):
    correct=keep_correct=move_correct=keep=move=0
    selected_scores=[];selected_returns=[];predictions=[]
    for example in examples:
        values=model.forward(example['features'])
        prediction=greedy_index(values,example['features']);predictions.append(prediction)
        is_correct=prediction==example['target_index'];correct+=is_correct
        if example['teacher_action'] is None:
            keep+=1;keep_correct+=is_correct
        else:
            move+=1;move_correct+=is_correct
        selected_scores.append(float(values[example['target_index']]))
        selected_returns.append(example['exact_return'])
    return dict(examples=len(examples),top1_accuracy=correct/max(1,len(examples)),
        teacher_keep_examples=keep,teacher_move_examples=move,
        keep_accuracy=keep_correct/keep if keep else None,
        nonkeep_accuracy=move_correct/move if move else None,
        mean_teacher_selected_score=float(np.mean(selected_scores)),
        mean_teacher_exact_return=float(np.mean(selected_returns))),predictions


def calibrate_bc_bias(model,examples):
    before,before_predictions=bc_metrics(model,examples)
    shift=before['mean_teacher_exact_return']-before['mean_teacher_selected_score']
    model.biases[-1][0]+=shift
    after,after_predictions=bc_metrics(model,examples)
    assert before_predictions==after_predictions,'Bias calibration must preserve every demonstrated-menu argmax'
    assert abs(after['mean_teacher_selected_score']-after['mean_teacher_exact_return'])<1e-10
    return dict(bias_shift=shift,argmax_changes=0,before=before,after=after,
                scope='One global output-bias shift using training demonstrations only; no change to candidate ranking')
