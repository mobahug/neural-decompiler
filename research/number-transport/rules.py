"""Array-only fitting, head selection and application of frozen forecasts."""
import numpy as np

from contracts import (ARMS, BANDS, DEV, FORECASTS, H, L, LOCAL, PRIMARY, SELECTORS,
                       columns, effects, pair, plans)


def rank(scores):
    return np.argsort(-np.asarray(scores), kind="stable")[:12].tolist()


def select(grps, dat):
    rank_by = {}
    for which in SELECTORS:
        stacked = []
        for g in DEV:
            x = dat[g+"_"+which]
            if which == "single":
                _, x = effects(grps[g], dat[g+"_c"], x)
            if which in (PRIMARY, "direct"):
                x = x[:, -1]
            stacked.append(x)
        rank_by[which] = np.concatenate(stacked).mean(0, dtype=np.float64)
    lists = {k: rank(v) for k, v in rank_by.items()}
    return lists, rank_by


def condense(scores, heads=None):
    """For the eight band arms, restrict the full local response by layer."""
    use = np.ones(L*H, bool)
    if heads is not None:
        use[:] = False
        use[heads] = True
    s = np.where(use, scores, 0.).astype(np.float64)
    early = s[:, :-1].sum(-1)
    bands = s[:, -1].reshape(len(s), len(BANDS), 6*H).sum(-1)
    return np.concatenate([early, bands, bands.sum(1, keepdims=True)-bands], 1)


def summaries(scores, lists):
    out = {}
    for k in (PRIMARY, "direct"):
        out[k+"12"] = condense(scores[k], lists[k])
        out[k+"384"] = condense(scores[k])
    out["mass"] = condense(scores["mass"])/scores["mass"][:, -1].sum(-1, keepdims=True, dtype=np.float64)
    return out


def rule_fraction():
    return np.asarray([int(e.sources & 1)*e.layers.bit_count()/L*len(e.kind)/2 for e in ARMS])


def variables(g, c):
    donor, sign = pair(g, len(c))
    return np.column_stack((np.ones_like(c), sign*c, sign*c[donor]))


def fit(grps, dat, lists):
    raw = {}
    design = {}
    actual = {}
    for g in DEV:
        c = dat[g+"_c"]
        full, obs = effects(grps[g], c, dat[g+"_edits"][:, columns(plans(), ARMS)])
        actual[g] = obs
        raw[g] = summaries({k: dat[g+"_"+k] for k in (PRIMARY, "direct", "mass")}, lists)
        x = variables(grps[g], c)
        ridge = []
        # Saturated subject slot and eight-pattern interactions, with ordinary
        # recipient and donor contrasts as covariates in each cell.
        for n in range(8):
            a = x[n::8]
            ridge.append(np.linalg.solve(a.T@a + np.diag([0., .1, .1]), a.T@obs[n::8]).tolist())
        design[str(grps[g]["controller"])] = dict(median=np.median(obs, axis=0).tolist(),
                                                fraction=(obs.mean(0)/full.mean()).tolist(),
                                                ridge=ridge)
    y = np.concatenate([actual[g] for g in DEV])
    gain = {}
    for k in ("transport12", "direct12", "transport384", "direct384"):
        x = np.concatenate([raw[g][k] for g in DEV])
        gain[k] = float((x*y).sum()/(x*x).sum())
    return dict(gain=gain, slots=design)


def predict(g, c, summary, coefficients):
    x = variables(g, c)
    full = x[:, 1]-x[:, 2]
    slot = coefficients["slots"][str(g["controller"])]
    ridge = np.array(slot["ridge"])[np.arange(len(c)) % 8]
    output = dict(zero=np.zeros((len(c), len(ARMS))), subject=full[:, None]*rule_fraction(),
                  median=np.tile(slot["median"], (len(c), 1)),
                  fraction=full[:, None]*slot["fraction"],
                  ridge=np.einsum("ni,nij->nj", x, ridge), mass=full[:, None]*summary["mass"])
    for k, gain in coefficients["gain"].items():
        output[PRIMARY if k == "transport12" else k] = summary[k]*gain
    return np.stack([output[k] for k in FORECASTS], -1)
