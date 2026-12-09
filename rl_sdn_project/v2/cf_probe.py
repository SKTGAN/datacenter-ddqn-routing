"""Learnability probe on a CF dataset: headroom of rule vs oracle, and held-out fit of simple predictors."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfq_train import load_records

recs = load_records(sys.argv[1:])
print('records', len(recs), 'labeled moves', sum(len(r['y']) for r in recs), 'traces', len({r['seed'] for r in recs}))
ys = np.concatenate([r['y'] for r in recs])
print('y (move minus keep, ms): mean %.3f median %.3f  frac>0 %.2f  |y| median %.3f  p90 %.3f' % (
    ys.mean(), np.median(ys), (ys > 0).mean(), np.median(np.abs(ys)), np.percentile(np.abs(ys), 90)))
def quality(pick_fn):
    reg, gain = [], []
    for r in recs:
        y = np.asarray(r['y']); i = pick_fn(r)
        got = y[i] if i >= 0 else 0.
        reg.append(max(0, y.max()) - got); gain.append(got)
    return np.mean(reg), np.mean(gain)
print('always KEEP   regret %.3f  gain %.3f' % quality(lambda r: -1))
print('rule (f52>0)  regret %.3f  gain %.3f' % quality(lambda r: int(np.argmax([m[52] for m in r['moves']])) if max(m[52] for m in r['moves']) > 0 else -1))
print('oracle        regret %.3f  gain %.3f' % quality(lambda r: int(np.argmax(r['y'])) if max(r['y']) > 0 else -1))
# leave-trace-out ridge regression of y on (phi(a)-phi(keep)) + f52
X = np.array([np.r_[np.asarray(m) - np.asarray(r['keep']), 1] for r in recs for m in r['moves']])
seeds = np.array([r['seed'] for r in recs for _ in r['moves']])
mu, sd = X.mean(0), X.std(0) + 1e-9; sd[-1] = 1; mu[-1] = 0
Xs = (X - mu) / sd
u = sorted(set(seeds)); folds = np.array([u.index(s) % 5 for s in seeds])
pred = np.zeros(len(ys))
for k in range(5):
    tr, te = folds != k, folds == k
    for lam in [30.]:
        w = np.linalg.solve(Xs[tr].T @ Xs[tr] + lam * np.eye(Xs.shape[1]), Xs[tr].T @ ys[tr])
        pred[te] = Xs[te] @ w
r2 = 1 - ((ys - pred) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
print('ridge 5-fold-by-trace R2 %.3f  corr %.3f  sign acc %.3f' % (r2, np.corrcoef(ys, pred)[0, 1], ((pred > 0) == (ys > 0)).mean()))
f52 = np.array([m[52] for r in recs for m in r['moves']])
print('corr(y, f52) %.3f' % np.corrcoef(ys, f52)[0, 1])
# rule-move points: how often is the rule's own move worse than KEEP?
