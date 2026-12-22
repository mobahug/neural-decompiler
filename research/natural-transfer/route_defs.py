"""Array definitions for exchanging two input positions across the network."""
import numpy as np

from common import MODELS, check, read
from proposals import ACROSS, details

FIXED = ("none", "all", "subject", "successor", "rest", "without_j", "keys", "values")
PAIR = len(FIXED)  # PAIR + k - 1 is subject plus the k-th subsequent token.
SETS = ("main", "twins")


def path(tag, suffix):
    return ("twins-" if tag == "twins" else "")+suffix


def index(tag):
    return read(path(tag, "index.json"))["rows"]


def choices(rows, m, prior):
    ix, _ = details(rows)
    out = []
    for i in ix:
        r = rows[i]
        p, n = r[m]["ends"], r[m]["n"]
        s = p[r["subject"]]
        count = n-s-2
        if not (1 <= count <= 62 and r[m]["width"] == 1):
            raise ValueError("invalid donor path")
        best = int(prior[m+"_average"][i, s+1:n-1].argmax())+1
        noun = max((v-s for v in p if s+1 < v < n-1), default=-1)
        out.append((count, best, noun))
    return np.asarray(out, dtype=np.int16)


def validate(tag, rows, prior, measured, data):
    errors = {}
    ix, _ = details(rows)
    for m in MODELS:
        prefix = tag+"_"+m
        c, donor = prior[m+"_c"][ix], prior[m+"_donor"]
        earlier = measured[m+"_across"]
        y = data[prefix+"_sections"]
        picks = choices(rows, m, prior)
        np.testing.assert_array_equal(picks, data[prefix+"_choices"])
        np.testing.assert_equal(y.shape, (len(ix), PAIR+int(picks[:, 0].max())))
        mask = np.arange(y.shape[1])[None, :] >= PAIR+picks[:, :1]
        if y[mask].any():
            raise ValueError("unused cells must be zero")
        diff = errors[prefix] = dict(none=check(y[:, 0], c, "none"), all=check(y[:, 1], donor, "all"))
        for j, k in ((2, "subject"), (3, "successor"), (PAIR, "both")):
            diff[k] = check(y[:, j], earlier[:, ACROSS.index(k)], k)
    return errors


def audit_rows(tag, rows):
    if tag == "twins":
        return list(range(8))
    from cross_inputs import sample
    return sample(rows)[0]


def verify_audit(tag, rows, output, ref):
    pairs = audit_rows(tag, rows)
    ix, _ = details(rows)
    ids = np.searchsorted(ix, pairs)
    np.testing.assert_array_equal(ix[ids], pairs)
    checks = {}
    for m in MODELS:
        prefix = tag+"_"+m
        for pos, i in zip(ids, pairs, strict=True):
            count = output[prefix+"_choices"][pos, 0]
            key = prefix+"_"+str(i)
            checks[key] = check(ref[key], output[prefix+"_sections"][pos, :PAIR+count], key)
    return checks
