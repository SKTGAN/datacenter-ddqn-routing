"""CF-Q: fit the shared 56->128->64->1 action scorer to exact counterfactual advantages.

Target for a labeled move `a` in a menu:  y(a) = A(a) - A(KEEP)  [ms of mean CCT],
where A comes from cf_rollouts.py (deterministic one-step branch rollouts under the
base policy). The loss is a Huber regression of the in-menu score difference
f(a) - f(KEEP) onto y(a) - tau. The deployed policy is greedy (argmax with KEEP
winning ties), so it moves a flow only when the predicted advantage over KEEP
exceeds the decision margin tau. Same network and runtime as the v1 DDQN models:
the output is a standard RichPolicy JSON, loadable by the frozen controller.

This is one step of approximate policy iteration (Bertsekas' rollout algorithm):
greedy improvement on Q^pi of the base policy pi.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ns3_rich_learning import RichScorer  # noqa: E402
from ns3_rich_policy import RichPolicy  # noqa: E402


def load_records(paths):
    recs = []
    for p in paths:
        recs += json.loads(Path(p).read_text())['records']
    out = []
    for r in recs:
        keep = next((c for c in r['candidates'] if c['action'] is None), None)
        if keep is None or keep['advantage_ms'] is None:
            continue
        moves = [(c['features'], c['advantage_ms'] - keep['advantage_ms'])
                 for c in r['candidates'] if c['action'] is not None and c['advantage_ms'] is not None]
        if moves:
            out.append(dict(seed=r['seed'], condition=r['condition'], keep=keep['features'],
                            moves=[m[0] for m in moves], y=[m[1] for m in moves],
                            unlabeled=[c['features'] for c in r['candidates'] if c['advantage_ms'] is None]))
    return out


def batch_loss(model, batch, tau, unlabeled_weight, train=True, loss_kind='huber'):
    feats, rows = [], []
    for r in batch:
        k = len(feats)
        feats.append(r['keep'])
        for f, y in zip(r['moves'], r['y']):
            rows.append((k, len(feats), y - tau, 1.))
            feats.append(f)
        if unlabeled_weight:
            for f in r['unlabeled']:
                # weak pessimism: unexplored moves pulled toward "no better than KEEP - tau"
                rows.append((k, len(feats), -tau, unlabeled_weight))
                feats.append(f)
    scores, acts = model.forward(feats, cache=True)
    grad = np.zeros(len(feats))
    loss = 0.
    norm = sum(w for *_, w in rows)
    for k, i, y, w in rows:
        d = scores[i] - scores[k]
        if loss_kind == 'cs':
            # cost-sensitive classification (classification-based policy iteration): the pair is a
            # binary decision "move beats KEEP by tau", weighted by how much the decision matters.
            if w < 1 and d < 0:
                continue
            sgn, cost = (1. if y > 0 else -1.), (abs(y) if w >= 1 else w)
            z = sgn * d
            loss += cost * (np.logaddexp(0, -z))
            g = -cost * sgn / (1 + math.exp(min(50., z))) / norm
        else:
            e = d - y
            if w < 1 and e < 0:      # pessimism is one-sided: only penalise optimism
                continue
            loss += w * (.5 * e * e if abs(e) <= 1 else abs(e) - .5)
            g = w * max(-1., min(1., e)) / norm
        grad[i] += g
        grad[k] -= g
    if train:
        model.apply_gradients(model.output_gradients(acts, grad), learning_rate=model.lr)
    return loss / norm


class RuleScorer:
    """The teacher as a scorer: feature 52 is a monotone transform of its projected group-ETA gain."""
    @staticmethod
    def forward(feats, cache=False):
        return np.asarray([f[52] for f in feats], dtype=float)


def decision_quality(model, recs, tau=0.):
    """Regret of greedy choice among labeled actions (incl. KEEP), vs oracle-best labeled."""
    regret, agree, moved = [], 0, 0
    for r in recs:
        s = np.asarray(model.forward([r['keep']] + r['moves']))
        d = s[1:] - s[0]
        ys = np.asarray(r['y'])
        pick = int(np.argmax(d)) if d.max() > 0 else -1
        got = ys[pick] if pick >= 0 else 0.
        best = max(0., ys.max())
        regret.append(best - got)
        agree += (pick == (int(np.argmax(ys)) if ys.max() > 0 else -1))
        moved += pick >= 0
    return dict(mean_regret_ms=float(np.mean(regret)), oracle_agreement=agree / len(recs), move_rate=moved / len(recs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--tau', type=float, default=0.)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--unlabeled-weight', type=float, default=0.)
    p.add_argument('--loss', choices=['huber', 'cs'], default='huber', help='huber regression or cost-sensitive classification')
    p.add_argument('--weight-decay', type=float, default=0.)
    p.add_argument('--select', choices=['loss', 'regret'], default='loss', help='early-stopping criterion on dev traces')
    p.add_argument('--init', type=Path, help='optional initial RichPolicy JSON (e.g. BC)')
    p.add_argument('--max-traces', type=int, default=0, help='data-budget ablation: use only the first N traces')
    a = p.parse_args()
    recs = load_records(a.data)
    traces = sorted({r['seed'] for r in recs})
    if a.max_traces:
        traces = traces[:a.max_traces]
        recs = [r for r in recs if r['seed'] in set(traces)]
    rng = np.random.default_rng(a.seed)
    hold = set(rng.choice(traces, size=max(1, len(traces) // 10), replace=False).tolist())
    train = [r for r in recs if r['seed'] not in hold]
    dev = [r for r in recs if r['seed'] in hold]
    model = RichScorer(rng)
    model.lr = a.lr
    if a.init:
        payload = json.loads(a.init.read_text())
        for i, layer in enumerate(payload['layers']):
            model.weights[i] = np.asarray(layer['weights'])
            model.biases[i] = np.asarray(layer['biases'] if 'biases' in layer else layer['bias'])
    best, best_state, curve = math.inf, None, []
    for epoch in range(a.epochs):
        order = rng.permutation(len(train))
        tl = []
        for s in range(0, len(order), a.batch):
            tl.append(batch_loss(model, [train[j] for j in order[s:s + a.batch]], a.tau, a.unlabeled_weight,
                                 loss_kind=a.loss))
            if a.weight_decay:
                for w in model.weights:
                    w *= 1 - a.lr * a.weight_decay
        dl = batch_loss(model, dev, a.tau, 0., train=False, loss_kind=a.loss)
        dq = decision_quality(model, dev)
        curve.append(dict(epoch=epoch + 1, train_loss=float(np.mean(tl)), dev_loss=float(dl), dev_regret=dq['mean_regret_ms'],
                          dev_move_rate=dq['move_rate']))
        crit = dl if a.select == 'loss' else dq['mean_regret_ms']
        if crit < best:
            best = crit
            best_state = ([w.copy() for w in model.weights], [b.copy() for b in model.biases], epoch + 1)
    model.weights, model.biases, best_epoch = best_state
    meta = dict(method='CF-Q (counterfactual-advantage Q, one-step approximate policy iteration)',
                data=[str(d) for d in a.data], training_seed=a.seed, tau_ms=a.tau, epochs=a.epochs,
                best_epoch=best_epoch, lr=a.lr, loss=a.loss, weight_decay=a.weight_decay, batch=a.batch, unlabeled_weight=a.unlabeled_weight,
                init=str(a.init) if a.init else None, traces=len(traces), dev_traces=sorted(hold),
                train_records=len(train), dev_records=len(dev),
                labeled_moves=sum(len(r['y']) for r in train),
                dev_quality=decision_quality(model, dev), train_quality=decision_quality(model, train),
                dev_rule_quality=decision_quality(RuleScorer, dev), select=a.select)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    payload = model.payload(meta)
    a.out.write_text(json.dumps(payload) + '\n')
    RichPolicy(json.loads(a.out.read_text()))  # loads with the frozen runtime
    (a.out.with_suffix('.curve.json')).write_text(json.dumps(curve))
    print(json.dumps({k: v for k, v in meta.items() if k not in ('dev_traces',)}, indent=1))


if __name__ == '__main__':
    main()
