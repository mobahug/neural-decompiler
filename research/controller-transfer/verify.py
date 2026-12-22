"""Audit without the checkpoint, torch, Hugging Face or network access."""
from math import isclose

import numpy as np

from protocol import HEADS, HERE, TEST, TRAIN, digest, read
from records import arrays, manifest, numbers, task, validate
from rule import CAUSAL, PLAIN, ROLE, collect, fit, predict
from evaluate import PANELS, score
from audit_rows import export
from numpy_reference import references


def check(new, old):
    if isinstance(new, dict):
        if set(new) != set(old):
            raise ValueError("keys differ")
        for k, item in new.items():
            check(item, old[k])
    elif isinstance(new, (list, tuple)):
        for item, x in zip(new, old, strict=True):
            check(item, x)
    elif isinstance(new, (float, np.floating)):
        if not isclose(new, old, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError((new, old))
    elif new != old:
        raise ValueError((new, old))


def channels_check(raw, channels):
    report = read("channels.json")
    validate(report["run"])
    check(digest(HERE/"channels.npz"), report["sha256"])
    ix = np.array([24*j+k for j in range(36) for k in range(8)])
    confidence = np.random.default_rng(20261223).integers(36, size=(10000, 36))
    for label, groups in list(PANELS.items())+[(g, (g,)) for g in TEST]:
        stats = report["panels" if label in PANELS else "patterns"][label]
        shifts, errors, changes = [], [], []
        for g in groups:
            j = int(g[1])-1
            base = raw[g+"_c"][ix]
            switched = raw[g+"_c"][ix ^ (1 << j)]
            count = np.where(ix & (1 << j), -1, 1)
            values = np.column_stack((raw[g+"_patched"][ix, j], channels[g]))
            shifts.append(count[:, None]*(base[:, None]-values))
            errors.append(np.abs(switched[:, None]-values))
            changes.append(count*(base-switched))
        denom = float(np.mean(changes))
        check(denom, stats["mean_full"])
        mu = np.mean(shifts, axis=(0, 1))
        gap = np.mean(errors, axis=(0, 1))
        for i, method in enumerate(("noun_only", "all_values", "whole_output")):
            check(mu[i], stats[method]["oriented"])
            check(gap[i], stats[method]["donor_mae"])
            check(mu[i]/denom, stats[method]["fraction"])
            if i:
                d = np.diff(np.asarray(shifts), axis=2)[:, :, i-1].reshape(len(groups), 36, 8).mean((0, 2))
                check(float(d.mean()), stats[method]["minus_previous"])
                check(np.quantile(d[confidence].mean(1), [.025, .975]).tolist(), stats[method]["ci"])


def numerics(train, raw, channels):
    results = read("numerics.json")
    validate(results)
    n, largest = 0, 0.
    for g in TRAIN+TEST:
        plans, expected = references(g, train, raw, channels)
        check(plans, results[g]["columns_after_plain"])
        difference = np.abs(np.asarray(results[g]["c"])-expected)
        check(difference.size, results[g]["n"])
        check(float(difference.max()), results[g]["max"])
        check(float(difference.mean()), results[g]["mean"])
        largest = max(largest, float(difference.max()))
        n += difference.size
    check(n, results["n"])
    check(largest, results["max"])
    if largest > .005 or not results["pass"] or n != 488:
        raise ValueError("independent implementation")
    print("Independent reader:", n, "contrasts, max absolute error", largest)


def main():
    groups = manifest()["groups"]
    development, lock, forecasts, results = [read(f+".json") for f in ("development", "lock", "forecast", "results")]
    for item in (development, lock, forecasts, results):
        validate(item["run"])
    check(development["train_sha256"], digest(HERE/"train.npz"))
    for name, sha in forecasts["arrays"].items():
        check(sha, digest(HERE/name))
    check(results["outcomes_sha256"], digest(HERE/"outcomes.npz"))
    train, inputs, pred, raw, channels = [arrays(n+".npz") for n in
                                         ("train", "features", "predictions", "outcomes", "channels")]
    for g in TRAIN:
        check(task(g, train[g+"_c"]), development["behavior"][g])
        ck = development["checks"][g]
        if max(ck["null_max_nat"], ck["dense_max_nat"]) > .005:
            raise ValueError("development check")
        check(float(np.abs(train[g+"_edited"][:4].reshape(4, 6)-ck["dense"]).max()), ck["dense_max_nat"])
    check(list(ROLE), lock["role"])
    check(list(PLAIN), lock["plain"])
    check(list(CAUSAL), lock["edit"])
    check(fit(train, groups), lock["params"])
    if set(inputs) != {code+"_"+k for k in ("a", "v", "z") for code in TEST}:
        raise ValueError("forecast feature inventory")
    for g in TEST:
        predictions = predict(collect(inputs, groups, [g]), lock["params"])
        for k, values in predictions.items():
            np.testing.assert_allclose(values, pred[g+"_"+k], rtol=1e-10, atol=1e-10)
    latest = score(pred, raw)
    for k, v in latest.items():
        check(v, results[k])
    channels_check(raw, channels)
    numerics(train, raw, channels)
    out, summary = export()
    if out.encode() != (HERE/"families.csv").read_bytes():
        raise ValueError("family export differs")
    check(summary, read("audit.json"))
    print("Verified stages, predictions, results, intervals, channel controls and family table.")
    for name in ("primary", "fronted"):
        part = latest["panels"][name]
        print(name, part["transfer_gates"], "overall advantages", part["beats"])


if __name__ == "__main__":
    main()
