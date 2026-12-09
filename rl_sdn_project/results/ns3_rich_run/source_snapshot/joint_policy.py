"""Portable joint-flow Double DQN features and pure-Python inference.

ETA inputs use a nominal-service quantum: 12.5 MB at the fabric's nominal
link rate. Thus ETA_quanta = ETA_seconds * nominal_link_MB_per_second / 12.5.
The fluid simulator's 10 ms tick at 10 Gb/s is exactly one such quantum.
Callers supply only feasible actions. None is the KEEP action key.
"""

import json
import math
from pathlib import Path

BASE_FEATURES = (
    "log_old_eta", "log_target_eta", "log_peer_max_eta", "log_flow_gain",
    "log_group_gain", "log_remaining_mb", "log_group_remaining_mb",
    "group_byte_progress", "is_group", "budget_fraction", "is_keep",
    "log_rule_priority",
)
HISTORY_FEATURES = (
    "old_eta_slope", "target_eta_slope", "log_previous_old_eta",
    "log_previous_target_eta", "group_completed_member_fraction",
    "group_unfinished_member_fraction", "group_progress_delta",
    "log_group_age_quanta", "move_age_fraction", "is_group_tail",
    "telemetry_age_fraction", "active_group_fraction",
)
FEATURES = BASE_FEATURES + HISTORY_FEATURES
SCHEMA = "joint-ddqn-v2"


def log_feature(value):
    return math.log1p(max(0.0, float(value))) / 4.0


def signed_log_feature(value):
    return math.copysign(math.log1p(abs(float(value))) / 4.0, value)


def encode_candidate(
    old_eta, target_eta, other_eta, remaining_mb, group_remaining_mb,
    group_total_mb, budget_remaining, budget_total, is_group,
    *, keep=False, priority=None, history=None, include_history=True,
):
    """Encode one candidate with explicit physical/semantic inputs.

    history keys are previous_old_eta, previous_target_eta,
    group_completed_member_fraction, group_unfinished_member_fraction,
    previous_group_progress, group_age_quanta, since_move_quanta,
    is_group_tail, telemetry_age_quanta, active_group_count.
    Missing historical measurements use the current observation (zero trend).
    """
    gain = max(0.0, old_eta - target_eta)
    group_gain = max(other_eta, old_eta) - max(other_eta, target_eta) if is_group else 0.0
    if priority is None:
        priority = (0.35 * gain + group_gain) / (1.0 + 0.04 * remaining_mb / 12.5)
    progress = max(0.0, min(1.0, 1.0 - group_remaining_mb / group_total_mb)) if is_group and group_total_mb > 0 else 0.0
    values = [
        log_feature(old_eta), log_feature(target_eta), log_feature(other_eta),
        log_feature(gain), log_feature(group_gain), log_feature(remaining_mb),
        log_feature(group_remaining_mb), progress, float(is_group),
        max(0.0, min(1.0, budget_remaining / max(1, budget_total))),
        float(keep), 0.0 if keep else log_feature(priority),
    ]
    if include_history:
        history = history or {}
        previous_old = history.get("previous_old_eta", old_eta)
        previous_target = history.get("previous_target_eta", target_eta)
        values.extend([
            signed_log_feature(old_eta - previous_old),
            signed_log_feature(target_eta - previous_target),
            log_feature(previous_old), log_feature(previous_target),
            float(history.get("group_completed_member_fraction", 0.0)),
            float(history.get("group_unfinished_member_fraction", float(is_group))),
            max(-1.0, min(1.0, progress - history.get("previous_group_progress", progress))),
            log_feature(history.get("group_age_quanta", 0.0)),
            min(1.0, max(0.0, history.get("since_move_quanta", 30.0) / 30.0)),
            float(history.get("is_group_tail", False)),
            min(1.0, max(0.0, history.get("telemetry_age_quanta", 0.0) / 10.0)),
            min(1.0, max(0.0, history.get("active_group_count", 0.0) / 48.0)),
        ])
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Candidate features must be finite")
    return tuple(values)


class JointPolicy:
    """JSON-exported dense ReLU network. No NumPy dependency."""

    def __init__(self, payload):
        if payload.get("schema") != SCHEMA:
            raise ValueError("Unsupported joint-policy schema")
        self.metadata = payload.get("metadata", {})
        self.layers = payload["layers"]
        self.input_dim = int(payload["input_dim"])
        if self.input_dim not in (12, 24):
            raise ValueError("Expected 12 or 24 input features")
        self.prior_weight = float(payload.get("prior_weight", 0.0))
        self.zero_rule_feature = bool(payload.get("zero_rule_feature", False))
        expected = self.input_dim
        for layer in self.layers:
            weights, bias = layer["weights"], layer["bias"]
            if not weights or len(weights) != len(bias) or any(len(row) != expected for row in weights):
                raise ValueError("Inconsistent dense layer dimensions")
            if not all(math.isfinite(value) for row in weights for value in row) or not all(map(math.isfinite, bias)):
                raise ValueError("Nonfinite policy parameters")
            expected = len(bias)
        if expected != 1:
            raise ValueError("Joint scorer must have one scalar output")

    def score(self, features):
        if len(features) < self.input_dim:
            raise ValueError("Candidate does not contain the model's required features")
        inputs = list(features[:self.input_dim])
        if not all(map(math.isfinite, inputs)):
            raise ValueError("Nonfinite candidate")
        if self.zero_rule_feature:
            inputs[11] = 0.0
        residual = self.prior_weight * inputs[11]
        for index, layer in enumerate(self.layers):
            output = [
                bias + sum(weight * value for weight, value in zip(row, inputs))
                for row, bias in zip(layer["weights"], layer["bias"])
            ]
            inputs = [max(0.0, value) for value in output] if index < len(self.layers) - 1 else output
        return inputs[0] + residual

    def scores(self, candidates):
        return {key: self.score(features) for key, features in candidates.items()}

    def action(self, candidates):
        if not candidates:
            raise ValueError("No feasible actions")
        scores = self.scores(candidates)
        return max(scores, key=scores.__getitem__)


def load_model(path):
    return JointPolicy(json.loads(Path(path).read_text(encoding="utf-8")))
