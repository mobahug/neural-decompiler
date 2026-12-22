"""Paired nonparametric inference. Draw whole stems or documents with replacement."""
import numpy as np

from study import SEED

B = 10_000


def bounds(a):
    x = np.asarray(a)
    if not np.isfinite(x).all():
        raise ValueError("invalid bootstrap statistic")
    return np.percentile(x, [2.5, 97.5], axis=0).tolist()


class Bootstrap:
    def __init__(self, names, n=B, seed=SEED):
        labels, self.group = np.unique(names, return_inverse=True)
        self.k, self.n = len(labels), n
        rng = np.random.Generator(np.random.PCG64(seed))
        self.w = np.zeros((n, self.k), dtype=float)
        for i in range(0, n, 250):
            block = self.w[i:i+250]
            draw = rng.integers(0, self.k, size=block.shape)
            ix = draw+np.arange(len(block))[:, None]*self.k
            block[:] = np.bincount(ix.ravel(), minlength=block.size).reshape(block.shape)
        self.count = self.w@np.bincount(self.group)

    def totals(self, x):
        a = np.asarray(x, dtype=float)
        if a.shape[0] != len(self.group):
            raise ValueError("different sample")
        sums = np.zeros((self.k, *a.shape[1:]))
        np.add.at(sums, self.group, a)
        return (self.w@sums.reshape(self.k, -1)).reshape(self.n, *a.shape[1:])

    def means(self, x):
        total = self.totals(x)
        return total/self.count.reshape((-1,)+(1,)*(total.ndim-1))


def delta(bootstrap, losses, candidate, alternatives, sign=None):
    """Lower loss is better. The best comparator varies by split and replicate."""
    keys = list(alternatives)
    if not keys or candidate in keys:
        raise ValueError(keys)
    all_loss = np.column_stack([losses[k] for k in keys]+[losses[candidate]])
    avg = all_loss.mean(0)
    controls = avg[:-1]
    k = int(controls.argmin())
    gain = float(controls[k]-avg[-1])
    dist = bootstrap.means(all_loss)
    best = dist[:, :-1].min(1)
    ci = bounds(best-dist[:, -1])
    result = dict(best=keys[k], loss=float(controls[k]), candidate=float(avg[-1]),
                  difference=gain, ci=ci, controls=keys)
    if sign is None:
        return result
    fraction = gain/float(controls[k]) if controls[k] else 0.
    by_number = {}
    for value, name in ((1, "singular"), (-1, "plural")):
        v = all_loss[sign == value].mean(0)
        j = int(v[:-1].argmin())
        by_number[name] = dict(best=keys[j], loss=float(v[j]), candidate=float(v[-1]), gain=float(v[j]-v[-1]))
    ok = fraction >= .1 and ci[0] > 0 and min(d["gain"] for d in by_number.values()) > 0
    return dict(result, reduction=fraction, reduction_ci=bounds(1-dist[:, -1]/best),
                by_number=by_number, passed=bool(ok))
