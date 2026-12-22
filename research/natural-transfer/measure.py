"""Live head interventions and all-layer source exchanges on the paired subset."""
import time

import numpy as np
import torch

from common import MODELS, settings, start, finish, verify, check, arrays
from corpus import cache
from engine import Model, ordinary, batches, later, at_site, FILES, L, K, H
from proposals import ACROSS, LOCAL_KV, PROPOSE, EDIT, details

FROZEN = ["development.json", "forecast.json", "forecast.npz", "index.json",
          "calibration.py", "proposals.py"]


def source_masks(s, t):
    p = torch.arange(t-1)[None, :]
    subject = p == torch.as_tensor(s)[:, None]
    following = p == torch.as_tensor(s)[:, None]+1
    masks = dict(none=torch.zeros_like(subject), subject=subject, successor=following,
                 both=subject | following, all=torch.ones_like(subject))
    if not ((subject.sum(1) == 1) & (following.sum(1) == 1)).all():
        raise ValueError("the intervention needs two earlier tokens")
    return torch.stack([masks[k] for k in ACROSS], 1)


def swap(bank, site, masks):
    """At one head, re-score *all* positions after replacing the specified K/Vs."""
    l, h = site
    n = len(masks)
    q = bank.q[l][:n, h]
    chosen = masks[:, [ACROSS.index(k) for k in ("all", "subject", "successor", "both")]]
    chosen = torch.nn.functional.pad(chosen, (0, 1), value=False)[..., None]
    k, v = (torch.where(chosen, a[n:, None, h], a[:n, None, h]) for a in (bank.k[l], bank.v[l]))
    score = (k*q[:, None, None, :]).sum(-1)/8
    z = (score.softmax(-1)[..., None]*v).sum(-2)
    return z-bank.z[l][:n].reshape(n, H, K)[:, None, h]


def across(net, bank, masks):
    n = len(masks)
    x = bank.x[0][:n, None].expand(-1, len(ACROSS), -1)
    if not torch.equal(bank.x[0][:n], bank.x[0][n:]):
        raise ValueError("donor changed the query token or length")
    for l in range(L):
        x = later(net, bank, l, x, masks[:, None])
    return net.contrast(x).numpy()


@torch.no_grad()
def execute(dataset, model, prior, lock, start_time):
    net = Model(model)
    ix, _ = details(dataset["rows"])
    reverse = np.full(len(dataset["rows"]), -1)
    reverse[ix] = np.arange(len(ix))
    names = settings(model)
    out = {model+"_across": np.full((len(ix), len(ACROSS)), np.nan),
           model+"_replay": np.full((len(ix), 2), np.nan)}
    out.update({name+"_edit": np.full((len(ix), len(EDIT)), np.nan) for name in names})
    seen = np.zeros(len(ix), int)
    for count, (idx, x, s, paired) in enumerate(batches(dataset, model, True)):
        order = reverse[idx]
        if not paired or (order < 0).any():
            raise ValueError("wrong cohort")
        seen[order] += 1
        bank = ordinary(net, x)
        out[model+"_replay"][order] = bank.c.numpy().reshape(2, -1).T
        masks = source_masks(s, bank.size)
        out[model+"_across"][order] = across(net, bank, masks)
        for name in names:
            site = lock[name]["site"]
            changes = torch.from_numpy(prior[name+"_delta"][order])
            kv = swap(bank, site, masks)
            out[name+"_edit"][order] = at_site(net, bank, site, torch.cat([changes, kv], 1))
        if count % 15 == 0:
            print(model, int(seen.sum()), "rows", round(time.monotonic()-start_time, 1))
    np.testing.assert_array_equal(seen, 1)
    return out


def checks(data, prior, rows):
    ix, _ = details(rows)
    errors = {}
    for model in MODELS:
        base, donor = prior[model+"_c"][ix], prior[model+"_donor"]
        all_layers = data[model+"_across"]
        errors[model] = {
            "ordinary": check(data[model+"_replay"], np.column_stack([base, donor]), "ordinary"),
            "none": check(all_layers[:, ACROSS.index("none")], base, "empty exchange"),
            "all": check(all_layers[:, ACROSS.index("all")], donor, "all-prefix exchange"),
        }
        for name in settings(model):
            actual = data[name+"_edit"]
            errors[model][name+"_zero"] = check(actual[:, EDIT.index("zero")], base, "zero edit")
    for suffix in LOCAL_KV:
        j = EDIT.index(suffix)
        errors[suffix] = check(data["gpt2_literal_edit"][:, j], data["gpt2_refit_edit"][:, j], suffix)
    return errors


def main():
    info, t = start("measured", [*FILES, *FROZEN, "measure.py"])
    lock = verify("development")["lock"]
    if tuple(verify("forecast")["edits"]) != PROPOSE:
        raise ValueError("edit names")
    prior = arrays("forecast.npz")
    dataset, data = cache(), {}
    for model in MODELS:
        data.update(execute(dataset, model, prior, lock, t))
        print(model, "complete", round(time.monotonic()-t, 1))
    errors = checks(data, prior, dataset["rows"])
    finish("measured", info, t, data, checks=errors, labels=EDIT, across=ACROSS)
    print(errors)


if __name__ == "__main__":
    main()
