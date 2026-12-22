"""Independent check of both untrained readouts, role decisions and gated edits."""
import time

import numpy as np
from safetensors.torch import load_file
import torch
import transformers

from study import HF, LOCAL, MODELS, PY, WEIGHT, WORK, arrays, check, finish, load, pinned, rows, sha, start, verify
from reference import load as load_net
from native import Audit, guess
from edge_native import Directed

FILES = [*HF, "verbs-plan.md", "verbs-index.json", "verbs.json", "native.py", "edge_native.py", "verb_native.py",
         *(k+e for k in ("verbs-raw", "verbs-given", "verbs-judge", "lock", "ranked") for e in (".json", ".npz"))]


def fetch(kind):
    path = WORK/("verbs-"+kind+".json")
    if sha(path) != load("verbs.json")["private"][kind]:
        raise ValueError(kind)
    return load(path)


def run(m, net, ordinary, family, tokens, pos, opposite, prior, known, ref, index, t):
    key = family+"_"+m
    choices = load("verbs-raw.json")
    actual_ids = load("verbs.json")["targets"][family][m]
    w = load_file(pinned(LOCAL, WEIGHT[m]))
    readout = w["embed_out.weight" if m == PY else "wte.weight"][actual_ids].float()
    del w
    audit = Audit(m, net, readout, choices["outputs"])
    ids = [audit.tokenizer.encode(" "+s, add_special_tokens=False).ids
           for s in (("has", "have") if family == "have" else ("includes", "include"))]
    assert ids == [[v] for v in actual_ids]
    pick = [i for pl in (0, 1) for i in [i for i, r in enumerate(index)
                                         if r["labels"][r["subject"]] == pl][:2]]
    assert len(pick) == 4
    first = np.flatnonzero(prior[key+"_position"] != known[key+"_position"])[:1].tolist()
    choose = np.array(sorted(set(pick+first)))
    output = []
    for i in choose:
        g, _, _ = guess(net, ordinary, torch.tensor(tokens[i]), audit.tokenizer, audit.params)
        assert g == prior[key+"_literal_position"][i]
        observed, _, _ = audit.run(tokens[i], pos[i], opposite[i], int(prior[key+"_position"][i]))
        output.append(observed)
    observed = np.stack(output)
    want = np.column_stack((ref[key+"_c"], ref[key+"_donor"], ref[key+"_reference"],
                            ref[key+"_all_prefix"], known[key+"_edited"], prior[key+"_edited"]))
    checks = dict(contrast=check(observed, want[choose], "native untrained verb"))
    original = load("ranked.json")["masks"]
    grid = arrays("ranked.npz")[m+"_gates"][[original.index(k) for k in choices["masks"]]]
    shift = Directed(m, net, readout, grid)
    output = []
    try:
        for i in choose:
            label = index[i]["labels"][index[i]["subject"]]
            _, gated = shift.run(tokens[i], pos[i], label, opposite[i])
            output.append(gated)
    finally:
        for h in shift.handles:
            h.remove()
    gates = np.stack(output)
    checks.update(predicted=check(gates[:, 0], known[key+"_gated"][choose], "predicted edges"),
                  actual=check(gates[:, 1], ref[key+"_gated"][choose], "true edges"))
    print(key, checks, round(time.monotonic()-t, 1))
    return {key+"_indices": choose, key+"_contrast": observed, key+"_gated": gates}, checks


if __name__ == "__main__":
    info, t = start("verbs-native", FILES)
    for k in ("verbs-raw", "verbs-given", "verbs-judge"):
        verify(k)
    inputs, pos, repl = (fetch(k) for k in ("recipient", "address", "scoring"))
    prior, known, ref = (arrays("verbs-"+k+".npz") for k in ("raw", "given", "judge"))
    data, checks = {}, {}
    for m in MODELS:
        net, ordinary = load_net(m)
        for family in load("verbs.json")["targets"]:
            index = [r for r in rows("verbs-index") if r["split"] == family]
            vals, checks[family+"_"+m] = run(m, net, ordinary, family, inputs[family][m],
                pos[family][m], repl[family][m], prior, known, ref, index, t)
            data.update(vals)
        del net
    finish("verbs-native", info, t, data, checks=checks, transformers=transformers.__version__)
