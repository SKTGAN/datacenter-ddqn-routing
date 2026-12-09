"""Portable measured-state scorer. Inference has an optional NumPy fast path."""
import json
import math
from pathlib import Path
from joint_policy import FEATURES as OLD_FEATURES

SCHEMA = 'joint-ddqn-rich-v1'
EXTRA_FEATURES = (
    'log_old_queue_mb', 'log_target_queue_mb', 'old_port_utilization',
    'target_port_utilization', 'old_queue_slope', 'target_queue_slope',
    'flow_ack_rate_fraction', 'flow_wire_rate_fraction', 'ack_rate_trend',
    'dcqcn_alpha', 'qp_rate_limit_fraction', 'log_src_host_ecn_per_ms',
    'log_dst_host_ecn_per_ms', 'log_old_pfc_pause_per_ms', 'log_target_pfc_pause_per_ms',
    'observation_age_ms_fraction', 'control_delay_ms_fraction',
    'projected_remaining_fraction', 'log_projected_old_eta',
    'log_projected_target_eta', 'signed_projected_flow_gain',
    'log_projected_old_queue_mb', 'log_projected_target_queue_mb',
    'old_competing_flows_fraction', 'target_competing_flows_fraction',
    'old_competing_groups_fraction', 'target_competing_groups_fraction',
    'same_group_shared_bottleneck_fraction', 'signed_total_group_eta_gain',
    'log_other_group_eta_penalty', 'signed_group_tail_gap',
    'rate_measurement_available',
)
FEATURES = OLD_FEATURES + EXTRA_FEATURES
assert len(FEATURES) == 56


class RichPolicy:
    def __init__(self, payload):
        if payload.get('schema') not in (SCHEMA, 'joint-ddqn-v2'):
            raise ValueError('Unsupported policy schema')
        self.input_dim = int(payload['input_dim'])
        if self.input_dim not in (12, 24, 56):
            raise ValueError('Unsupported feature dimension')
        if self.input_dim == 56 and tuple(payload.get('feature_names', ())) != FEATURES:
            raise ValueError('Rich feature order must match the frozen schema')
        self.layers = payload['layers']; self.metadata = payload.get('metadata', {})
        self.prior_weight = float(payload.get('prior_weight', 0))
        self.zero_rule_feature = bool(payload.get('zero_rule_feature', False))
        size = self.input_dim
        for layer in self.layers:
            if len(layer['weights']) != len(layer['bias']) or not layer['bias']:
                raise ValueError('Invalid dense layer')
            if any(len(row) != size for row in layer['weights']):
                raise ValueError('Invalid dense width')
            if not all(math.isfinite(v) for row in layer['weights'] for v in row):
                raise ValueError('Nonfinite weights')
            if not all(math.isfinite(v) for v in layer['bias']):
                raise ValueError('Nonfinite bias')
            size = len(layer['bias'])
        if size != 1: raise ValueError('Expected scalar action score')
        try:
            import numpy as np
            self.np = np
            self.arrays = [(np.asarray(x['weights']), np.asarray(x['bias'])) for x in self.layers]
        except ImportError:
            self.np = None

    def score(self, features):
        return self.scores({None: features})[None]

    def scores(self, context):
        keys = list(context)
        if not keys: return {}
        rows = [list(context[k][:self.input_dim]) for k in keys]
        if any(len(row) != self.input_dim or not all(map(math.isfinite, row)) for row in rows):
            raise ValueError('Bad candidate features')
        if self.zero_rule_feature:
            for row in rows: row[11] = 0.
        priors = [self.prior_weight * row[11] for row in rows]
        if self.np is not None:
            values = self.np.asarray(rows)
            for i, (w, b) in enumerate(self.arrays):
                values = values @ w.T + b
                if i + 1 < len(self.arrays): values = self.np.maximum(0, values)
            out = values[:, 0].tolist()
        else:
            out = []
            for row in rows:
                for i, layer in enumerate(self.layers):
                    row = [b + sum(w*v for w,v in zip(ws,row)) for ws,b in zip(layer['weights'],layer['bias'])]
                    if i + 1 < len(self.layers): row = [max(0.,v) for v in row]
                out.append(row[0])
        return {k: v+p for k,v,p in zip(keys,out,priors)}

    def action(self, context):
        scores = self.scores(context)
        return max(scores, key=lambda k:(scores[k],k is None))


def load_model(path):
    return RichPolicy(json.loads(Path(path).read_text(encoding='utf-8')))
