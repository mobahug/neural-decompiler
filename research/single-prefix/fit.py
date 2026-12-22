"""Fit one direction, control templates, role weights and score-only controls."""
from collections import Counter
import time

import numpy as np
import torch

from study import BACKEND, MODELS, check, finish, private, start
from prefix import Model, H, K, L, batches, dictionary, plain, positions, routing
from counterfactual import TRUTH, actual
import baselines
import roles

FILES = [*BACKEND, "prefix.py", "roles.py", "baselines.py", "counterfactual.py", "fit.py",
         "fit-index.json"]


def training_rows(rows, m):
    tokens, pos, replacement, signs = [], [], [], []
    for r in rows:
        a = r["models"][m]
        tokens.append(a["ids"])
        pos.append(a["ends"][r["subject"]])
        replacement.append(a["replacement"])
        signs.append(1-2*r["labels"][r["subject"]])
    return tokens, np.array(pos), np.array(replacement), np.array(signs, float)


def direction(net, dataset, tokens, pos, replacement, signs):
    pairs = {}
    for i, row in enumerate(dataset):
        pair = tokens[i][pos[i]], int(replacement[i])
        if signs[i] < 0:
            pair = pair[::-1]
        pairs.setdefault(row["lemma"], set()).add(pair)
    # A stem can use a distinct token pair at the start of a prefix.
    # Give each stem unit total weight across its observed tokenizations.
    differences = []
    for group in pairs.values():
        embeddings = net.emb[np.array(sorted(group))].float()
        differences.append((embeddings[:, 1]-embeddings[:, 0]).mean(0))
    differences = torch.stack(differences)
    axis = differences.double().mean(0).float()
    sample = torch.from_numpy(np.random.default_rng(515).normal(size=len(axis))).float()
    sample -= (sample@axis)/(axis@axis)*axis
    orthogonal = sample*(axis.norm()/sample.norm())
    return axis, orthogonal, differences.numpy()


def run(m, rows, t):
    net = Model(m)
    tokens, pos, replace, signs = training_rows(rows, m)
    axis, orthogonal, diff = direction(net, rows, tokens, pos, replace, signs)
    counts = Counter(r["lemma"] for r in rows)
    per = torch.tensor([1/(len(counts)*counts[r["lemma"]]) for r in rows], dtype=torch.float64)
    values = torch.zeros((L, 2, H, K), dtype=torch.float64)
    attention = torch.zeros((L, H), dtype=torch.float64)
    n = len(rows)
    out = dict(axis=axis.numpy(), orthogonal=orthogonal.numpy(), differences=diff,
               position=pos, sign=signs, gap=np.array([len(x)-1 for x in tokens])-pos,
               sensitivity=np.full(n, np.nan))
    pieces = dictionary(m)
    candidate, target = [None]*n, np.zeros(n, int)
    for j, (ix, ids) in enumerate(batches(tokens)):
        state = plain(net, ids, axis)
        p = positions(pos[ix], state.size)
        ans, dv, _ = actual(net, state, ids, pos[ix], replace[ix])
        for k, x in ans.items():
            if k not in out:
                out[k] = np.full((n, *x.shape[1:]), np.nan)
            out[k][ix] = x
        orient = per[ix]*torch.from_numpy(signs[ix])
        values += torch.einsum("b,blshd->lshd", orient, dv.double())
        a = torch.stack([routing(state, l, p)[:, :, 1, 0] for l in range(L)], 1)
        attention += torch.einsum("b,blh->lh", per[ix], a.double())
        out["sensitivity"][ix] = state.sensitivity[torch.arange(len(ix)), pos[ix]].numpy()
        ok, feat = roles.features(ids, pieces, state)
        for k, q in enumerate(ix):
            candidate[q] = feat[k, ok[k]]
            target[q], = np.flatnonzero(np.flatnonzero(ok[k]) == pos[q])
        if j % 20 == 0:
            print(m, "fit", j, round(time.monotonic()-t, 1))
    out["mean_value"] = values.float().numpy()
    out["mean_attention"] = attention.float().numpy()
    out["features"] = np.concatenate(candidate)
    out["ptr"] = np.cumsum([0]+[len(x) for x in candidate])
    out["target"] = out["ptr"][:-1]+target
    out["reader"], training = roles.fit(out["features"], out["ptr"], out["target"])
    c = out["c"]
    effects = signs[:, None]*np.column_stack([c-out["reference"][:, TRUTH.index("pair")], c-out["donor"]])
    out.update({"coef_"+k: v for k, v in baselines.fit(c, signs, out["gap"], out["sensitivity"], effects).items()})
    checks = dict(all_swap=check(out["all_prefix"], out["donor"], "donor"),
                  none=check(out["reference"][:, 0], c, "empty"))
    meta = dict(reader=training, n=n, checks=checks, stems=len(counts), axis_norm=float(axis.norm()),
                pair=float(effects[:, 0].mean()), full=float(effects[:, 1].mean()))
    return {m+"_"+k: v for k, v in out.items()}, meta


def main():
    info, t = start("fitted", FILES)
    rows = private("fit")
    data, summary = {}, {}
    for m in MODELS:
        vals, summary[m] = run(m, rows, t)
        data.update(vals)
        print(m, summary[m])
    finish("fitted", info, t, data, summary=summary, truth=TRUTH, direct=baselines.DIRECT)


if __name__ == "__main__":
    main()
