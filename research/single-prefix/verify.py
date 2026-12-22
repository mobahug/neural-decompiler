"""NumPy-only replay of fitted parameters, provenance, decisions and uncertainty."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess

import numpy as np

from study import HERE, MODELS, ROOT, WORK, arrays, check, load, private, rows, sha, verify
from selection import lock
import baselines
import score
import edge_score

STAGES = ("fitted", "tuned", "lock", "raw", "given", "judge", "native", "score",
          "ranked", "masked", "ablation", "directed", "sparse")


def same(a, b, where=""):
    if isinstance(a, dict):
        if set(a) != set(b):
            raise ValueError((where, "keys"))
        for k, v in a.items():
            same(v, b[k], where+"/"+k)
    elif isinstance(a, (list, tuple)):
        for j, (v, w) in enumerate(zip(a, b, strict=True)):
            same(v, w, where+"/"+str(j))
    elif isinstance(a, (float, np.floating)):
        if not np.isclose(a, b, rtol=2e-8, atol=1e-9):
            raise ValueError((where, a, b))
    elif a != b:
        raise ValueError((where, a, b))


def history(name, info):
    head = info["commit"]
    tree = subprocess.check_output(["git", "ls-tree", "-r", head], cwd=ROOT, text=True)
    records = {line.split("\t", 1)[1]: line.split("\t", 1)[0].split()[-1] for line in tree.splitlines()}
    for k in info["files"]:
        path = (HERE/k).resolve()
        data = path.read_bytes()
        digest = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if records.get(path.relative_to(ROOT).as_posix()) != digest:
            raise ValueError((name, k, head))
    for ext in (".json", ".npz"):
        if (HERE/(name+ext)).relative_to(ROOT).as_posix() in records:
            raise ValueError((name, "already present at collection"))
    subprocess.run(["git", "merge-base", "--is-ancestor", head, "HEAD"], cwd=ROOT, check=True)


def validate_inputs(local):
    for name in ("inputs", "reserve"):
        spec = load(name+".json")
        for path, digest in spec["files"].items():
            if sha(HERE/path) != digest:
                raise ValueError(path)
        if local:
            for k, digest in spec["private"].items():
                if sha(WORK/(("reserve-" if name == "reserve" else "")+k+".json")) != digest:
                    raise ValueError(k)
    group = {k: rows(k+"-index") for k in ("fit", "tune", "test", "reserve")}
    assert [len(g) for g in group.values()] == [1152, 314, 1894, 353]
    prior = set()
    for name, items in group.items():
        stems = {r["lemma"] for r in items}
        assert not stems & prior
        prior.update(stems)
        for r in items:
            for m in MODELS:
                assert 0 <= r[m]["pos"] <= r[m]["n"]-3
    combined = group["test"]+group["reserve"]
    assert len({r["prefix"] for r in combined}) == len(combined)
    assert not {r["lemma"] for r in combined if r["split"] == "ud"} & {
        r["lemma"] for r in combined if r["split"] != "ud"}
    for i, size in (("fresh", 960), ("stress", 771), ("ud", 163), ("reserve", 353)):
        part = [r for r in combined if r["split"] == i]
        assert len(part) == size
        if i == "fresh":
            assert len({(r["lemma"], r["labels"][r["subject"]]) for r in part}) == size
            assert len({r["lemma"] for r in part}) == size//2
    if local:
        for m in MODELS:
            idx = group["test"]
            assert private("address")[m] == [r[m]["pos"] for r in idx]
            assert list(map(len, private("recipient")[m])) == [r[m]["n"] for r in idx]
            assert sha(WORK/(m+"-signals.npy")) == load("given.json")["checks"][m]["signals"]


def sub(data, m):
    return {k[len(m)+1:]: v for k, v in data.items() if k.startswith(m+"_")}


def role_optimum(x, weights, ptr, selected):
    x = x.astype(float)
    logit = x@weights
    error = np.zeros(len(x))
    for a, b, j in zip(ptr, ptr[1:], selected):
        exp = np.exp(logit[a:b]-logit[a:b].max())
        error[a:b] = exp/exp.sum()
        error[j] -= 1
    assert np.abs((error@x)/len(selected)+.003*weights).max() < 1e-5


def control_design(c, sign, gap, derivative):
    x = np.column_stack((c*sign, np.log(gap), derivative))
    return np.column_stack([np.ones(len(c)), x]+[x[:, i]*x[:, j] for i in range(3) for j in range(i+1)])


def development():
    fit, tune, params = (arrays(k+".npz") for k in ("fitted", "tuned", "lock"))
    d = load("tuned.json")
    comp = load("lock.json")
    for m in MODELS:
        f, w = sub(fit, m), sub(params, m)
        np.testing.assert_array_equal(f["differences"].mean(axis=0, dtype=float).astype("f4"), w["axis"])
        np.testing.assert_allclose(np.linalg.norm(w["axis"]), np.linalg.norm(w["orthogonal"]), atol=1e-6)
        assert abs(float(w["axis"]@w["orthogonal"])) < 1e-6
        for k in ("axis", "orthogonal", "mean_value", "mean_attention", "reader"):
            np.testing.assert_array_equal(w[k], f[k])
        result = lock(tune, m, d["grid"], d["methods"], d["truth"], d["picks"])
        same(result, d["summary"][m])
        same(result["gain"], comp["summary"][m]["gain"])
        err = comp["summary"][m]["whole_errors"]
        same([d["grid"][int(np.argmin(a))] for a in err], comp["summary"][m]["whole_gain"])
        x, ptr, target = f["features"], f["ptr"], f["target"]
        role_optimum(x, w["reader"], ptr, target)
        a, b = w["heads"]
        best = np.zeros((2, 384), dtype=int)
        for l, r, y in zip(ptr, ptr[1:], target):
            h, j = x[l:r, :384], x[l:r, 384:768]
            best[0] += (h.argmax(0)+l == y)
            best[1] += (np.hypot(h, j).argmax(0)+l == y)
        np.testing.assert_array_equal(w["heads"], best.argmax(1))
        small = np.column_stack((x[:, -2:], x[:, a], np.hypot(x[:, b], x[:, b+384])))
        role_optimum(small[:, :2], w["tiny"], ptr, target)
        role_optimum(small, w["small"], ptr, target)
        y = f["sign"][:, None]*(f["c"][:, None]-np.column_stack(
            (f["reference"][:, d["truth"].index("pair")], f["donor"])))
        args = (f["c"], f["sign"], f["gap"], f["sensitivity"])
        for k, v in baselines.fit(*args, y).items():
            np.testing.assert_allclose(w["coef_"+k], v, atol=1e-9)
        np.testing.assert_allclose(w["quadratic"], np.linalg.lstsq(control_design(*args), y, rcond=None)[0],
                                   atol=1e-9)


def main_test():
    idx, data = score.datasets()
    labels = load("raw.json")
    o = labels["outputs"]
    truth = load("judge.json")["truth"]
    native = arrays("native.npz")
    params = arrays("lock.npz")
    sign = np.array([1-2*r["labels"][r["subject"]] for r in idx])
    for m in MODELS:
        raw, given, ref = (sub(data[k], m) for k in ("raw", "given", "judge"))
        pos = np.array([r[m]["pos"] for r in idx])
        size = np.array([r[m]["n"] for r in idx])
        w = sub(params, m)
        np.testing.assert_array_equal(given["position"], pos)
        np.testing.assert_array_equal(raw["choices"], given["choices"])
        np.testing.assert_array_equal(raw["position"], raw["choices"][:, 0])
        np.testing.assert_array_equal(given["sign"], sign)
        assert (raw["choices"] >= 0).all() and (raw["choices"] < size[:, None]-2).all()
        same_pos = raw["position"] == pos
        check(raw["edited"][same_pos], given["edited"][same_pos], "localization")
        for z in (raw, given):
            check(z["c"], ref["c"], "ordinary")
            check(z["c"], z["edited"][:, o.index("zero")], "zero")
            check(z["edited"][:, o.index("live")], z["edited"][:, o.index("live_f_gain")], "shared gain")
            args = (z["c"], z["sign"], size-z["position"]-1, z["derivative"])
            direct = baselines.predict(*args, {k: w["coef_"+k] for k in baselines.DIRECT})
            quad = control_design(*args)@w["quadratic"]
            calc = z["c"][:, None, None]-z["sign"][:, None, None]*np.concatenate((direct, quad[..., None]), -1)
            np.testing.assert_allclose(z["direct"], calc, atol=1e-9)
        check(ref["reference"][:, truth.index("empty")], ref["c"], "empty swap")
        check(ref["all_prefix"], ref["donor"], "all-prefix swap")
        native_order = np.column_stack((ref["c"], ref["donor"], ref["reference"], ref["all_prefix"],
                                        given["edited"], raw["edited"]))
        assert len(native["indices"]) >= 16
        check(native_order[native["indices"]], native[m+"_contrast"], "native")
        a, b, d, loss = np.moveaxis(ref["energy"], -1, 0)
        np.testing.assert_allclose(loss, a+b-2*d, rtol=1e-8, atol=1e-10)
        np.testing.assert_array_equal(a[:, 0], a[:, 1])
        np.testing.assert_array_equal(a[:, 0], a[:, 2])
        assert (a >= 0).all() and (b >= 0).all() and (loss >= 0).all()
        assert np.all(d*d <= a*b+1e-8)
    same(score.compute(False), load("score.json")["results"])


def reserve_test():
    ranks, prediction, actual, hf = (arrays(k+".npz") for k in ("ranked", "masked", "ablation", "directed"))
    idx = rows("reserve-index")
    first = {}
    for j, r in enumerate(rows("fit-index")):
        first.setdefault(r["lemma"], j)
    np.testing.assert_array_equal(ranks["fit_indices"], list(first.values()))
    names = load("masked.json")["masks"]
    for m in MODELS:
        g, x, f = (sub(d, m) for d in (ranks, prediction, actual))
        order = np.argsort(-g["importance"].mean(0).reshape(3, -1), kind="stable")
        np.testing.assert_array_equal(order, g["order"])
        check(g["ordinary"], g["closed"], "fit closed")
        masks = g["gates"].reshape(len(names), 384, 2)
        assert not masks[0].any() and masks[1].all() and (masks[2]+masks[3] == 1).all()
        for k in (1, 4, 8, 16, 32, 64):
            keep, remove = [masks[names.index(s+str(k))] for s in ("keep_", "remove_")]
            np.testing.assert_array_equal(keep+remove, 1)
            assert keep[order[0, :k]].sum() == 2*k == keep.sum()
        for j, name in enumerate(("attention", "value_norm"), 1):
            v = masks[names.index(name)]
            assert v[order[j, :16]].sum() == 32 == v.sum()
        rng = np.random.default_rng(20261225)
        for k in range(8):
            v = masks[names.index("random_"+str(k))]
            assert v[rng.choice(384, 16, replace=False)].sum() == 32 == v.sum()
        np.testing.assert_array_equal(x["sign"], [1-2*r["labels"][r["subject"]] for r in idx])
        check(x["c"], f["c"], "ordinary")
        check(x["c"], x["pred"][:, 0, 0], "no path")
        check(x["unmasked"], x["pred"][:, 1, 1], "complete path")
        check(f["donor"], f["all_prefix"], "all positions")
        check(f["causal"][:, 0], f["reference"][:, [0, 1]], "closed counterfactual")
        check(f["causal"][:, 1], f["reference"][:, [2, 3]], "open counterfactual")
        ref = hf[m+"_interventions"]
        check(ref[:, 0], x["pred"][hf["indices"]], "native prediction")
        check(ref[:, 1], f["causal"][hf["indices"]], "native gates")
    same(edge_score.compute(False), load("sparse.json")["results"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="verify the inputs against original Git objects")
    parser.add_argument("--local", action="store_true", help="include private input and signal fingerprints")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    for name in STAGES:
        receipt = verify(name)
        if args.history:
            history(name, receipt["run"])
        print("verified", name, receipt["run"]["commit"][:8])
    validate_inputs(args.local)
    development()
    main_test()
    reserve_test()
    print("All checks passed, including repeated paired comparisons on all 2,247 prefixes.")


if __name__ == "__main__":
    main()
