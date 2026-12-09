"""v2 episode runner: the frozen ns3_rich_episode.py plus scripted counterfactual branches.

Nothing in the frozen v1 files is modified. This wrapper only swaps the Controller
class used by ns3_rich_episode.main() for ScriptController, which behaves exactly like
the frozen Controller unless the environment variable V2_SCRIPT names a JSON file:

    {"branch": {"<decision index>": null | [fid, port]}}

A "decision index" counts observations whose candidate menu is non-empty (the
Controller's own `opportunities` counter). At a scripted index the given action is
forced; at every other index the predictive rule (policy rich_rule, threshold 0)
decides. Because the simulator and controller are deterministic, the prefix before
the branch point reproduces the base rule episode exactly (checked by
check_determinism in v2lib), so the CCT difference between a branch and the base
episode is the exact counterfactual effect of one action under rule continuation.

Optional "continuation_model": path to a 56-input RichPolicy; if given, the
continuation (all non-scripted decisions) follows that model instead of the rule.
"""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import ns3_rich_episode  # noqa: E402
from ns3_rich_controller import Controller  # noqa: E402
from ns3_rich_policy import load_model  # noqa: E402

RULE_FEATURE = 52  # signed_log(total projected group-ETA gain) == teacher score, monotone


class ScriptModel:
    """Duck-typed RichPolicy: forced action at scripted indices, else rule/continuation."""

    def __init__(self, ctrl, branch, continuation):
        self.ctrl = ctrl
        self.branch = {int(k): (None if v is None else tuple(v)) for k, v in branch.items()}
        self.continuation = continuation
        self.forced = []

    def scores(self, context):
        index = self.ctrl.opportunities
        if index in self.branch:
            target = self.branch[index]
            if target not in context:
                raise RuntimeError(f'Scripted action {target} absent from menu at decision {index}')
            self.forced.append(dict(index=index, action=target))
            return {k: (1. if k == target else 0.) for k in context}
        if self.continuation is not None:
            return self.continuation.scores(context)
        # Rule continuation. KEEP's feature 52 is 0; ties resolve to KEEP in the
        # caller exactly as in the frozen rich_rule branch (threshold 0).
        return {k: v[RULE_FEATURE] for k, v in context.items()}


class ScriptController(Controller):
    def __init__(self, model_path, manifest, config, output):
        super().__init__(model_path, manifest, config, output)
        spec = os.environ.get('V2_SCRIPT')
        self.script_model = None
        if spec:
            data = json.loads(Path(spec).read_text())
            cont = data.get('continuation_model')
            self.script_model = ScriptModel(self, data.get('branch', {}), load_model(cont) if cont else None)
            self.policy = 'rich_ddqn'
            self.model = self.script_model
            self.epsilon = 0.

    def close(self):
        if self.script_model is not None:
            (self.output / 'script_forced.json').write_text(json.dumps(self.script_model.forced))
        super().close()


ns3_rich_episode.Controller = ScriptController

if __name__ == '__main__':
    ns3_rich_episode.main()
