"""Prespecified independent numerical check. No PyTorch, no saved activations.

Use the earlier NumPy reader's weight decoding, rotary embeddings and GELU.
Reevaluate the causal sequence at every layer for all selected test arms.
"""
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from stimuli import HERE, ROOT, WEIGHTS, digest, load, save

sys.path.insert(0, str(HERE.parent / "position-followup"))
import model as reference  # noqa: E402


def independent_model(path):
    if digest(path) != WEIGHTS:
        raise ValueError("weights changed")
    old = reference.nouns
    try:
        # The NumPy reader averages paired output rows. Here there is just one pair.
        reference.nouns = lambda: [(310, 403)]
        return reference.Pythia(path)
    finally:
        reference.nouns = old


def dense(model, tokens, arms):
    """Include plain as variant zero. Copy heads from that variant's paired row."""
    nt = tokens.shape[1]
    batch = len(tokens)
    variants = [()] + [tuple((int(h[1:3]), int(h[-2:])) for h in a.split("+")) for a in arms]
    x = np.tile(model.embed[tokens].astype(np.float32), (len(variants), 1, 1))
    pos = np.broadcast_to(np.arange(nt), x.shape[:2])
    causal = np.tri(nt, dtype=bool)
    for l, w in enumerate(model.layers):
        q, k, v = [arr.transpose(0, 2, 1, 3) for arr in reference.projections(x, w, pos)]
        a = reference.attention_weights(q @ k.swapaxes(-1, -2), causal)
        z = (a @ v).transpose(0, 2, 1, 3)
        for i, sites in enumerate(variants):
            for layer, head in sites:
                if l == layer:
                    z[i*batch:(i+1)*batch, -1, head] = z[np.arange(batch) ^ 1, -1, head]
        x = reference.finish(x, w, z)
    return model.contrast(x[:, -1]).reshape(len(variants), batch)


def d_targets(d, arms):
    answers = {label: [None]*8 for label in arms}
    for block in d["ledger"]:
        for label in set(arms) & block["c"].keys():
            for ix, score in zip(block["rows"], block["c"][label], strict=True):
                if ix < 8:
                    answers[label][ix] = score
    return {k: v for k, v in answers.items() if any(x is not None for x in v)}


def run(weights):
    model = independent_model(weights)
    freeze, pred, raw = [load(p) for p in ("lock.json", "predictions.json", "edits.json")]
    files = ("validate_numpy.py", "../position-followup/model.py", "../position-followup/inputs.py",
             "stimuli.json", "lock.json", "development.json", "discovery.json", "predictions.json", "edits.json")
    result = {"numpy": np.__version__, "platform": platform.platform(), "weight_sha256": WEIGHTS,
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "files": {p: digest(HERE/p) for p in files}}
    for g in "DLPR":
        tokens = np.array([ts for f in load("stimuli.json")["groups"][g][:2] for ts in f["tokens"]])
        if g == "D":
            targets = d_targets(load("discovery.json"), freeze["arms"])
            plain = np.array(load("development.json")["c"]).reshape(-1)[:8]
        else:
            targets = {a: raw[g][a][:8] for a in freeze["arms"]}
            plain = pred[g]["inputs"]["c"][:8]
        arms = sorted(targets)
        expected = np.array([plain]+[targets[k] for k in arms], dtype=float)
        outputs = dense(model, tokens, arms)
        if not np.isfinite(outputs).all():
            raise ValueError("invalid dense logits")
        delta = np.abs(outputs-expected)
        result[g] = {"comparisons": int(np.isfinite(expected).sum()),
                     "plain": len(plain), "edit_forwards": len(arms)*len(plain),
                     "max_error": float(np.nanmax(delta)), "mean_error": float(np.nanmean(delta)),
                     "c": dict(zip(["plain", *arms], outputs.tolist(), strict=True))}
        print(g, result[g]["comparisons"], result[g]["max_error"], flush=True)
    result["passes"] = all(result[g]["max_error"] <= .005 for g in "DLPR")
    result["total_D_edits_with_validation"] = load("discovery.json")["costs"]["union_before_numpy"]+result["D"]["edit_forwards"]
    return result


if __name__ == "__main__":
    if Path(sys.argv[2]).exists():
        raise FileExistsError(sys.argv[2])
    result = run(sys.argv[1])
    save(sys.argv[2], result)
    if not result["passes"] or result["total_D_edits_with_validation"] > 25000:
        raise SystemExit("Check failed")
