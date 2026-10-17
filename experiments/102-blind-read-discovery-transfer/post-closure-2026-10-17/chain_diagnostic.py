"""Experiment 102, post-closure diagnostic (EXPLORATORY; no force; spent data only): does 160M's chain of cue-reading heads
carry the number signal jointly?

102 closed with the 160M verdict MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED. Its committed discovery measurements show the
cue-position consumption falling in steps (L3, L7, L10, L11), each nearly carried by one head (L03.H01, L07.H07,
L10.H09, L11.H00; `evidence/exploratory-160m-transport-2026-10-17.md`). MD-1 measured joint recoveries only within one
layer. This script measures the joint recovery of head sets across layers, with MD-1's own measure
(`md1.recovery`: install the `two` run's head results at p_t into the `one` run, block the reverse), on 160M's D
frames only.

D is spent for 160M (102's discovery ran on it). Nothing here touches C or the reserve: the runner's Executor refuses
their token sequences (and every key outside this script's plan) and accounts every run exactly once. The patch sources
are the committed discovery measurements' plain slices (their sha256 is checked against the committed record). Outputs:
`chain_diagnostic.json` beside this file. Nothing here changes 102's records or verdicts.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPERIMENT_DIR = ROOT / "experiments/102-blind-read-discovery-transfer"
MEASUREMENTS = ROOT / "outputs/experiment-102/measurements/discover-p160.pt"
SETS = {
    "L3": ("L03.H01",),
    "L3+L7": ("L03.H01", "L07.H07"),
    "L3+L7+L11": ("L03.H01", "L07.H07", "L11.H00"),
    "chain4": ("L03.H01", "L07.H07", "L10.H09", "L11.H00"),
    "late3": ("L07.H07", "L10.H09", "L11.H00"),
    "all-heads-L3-L7-L10-L11": tuple(f"L{layer:02d}.H{head:02d}" for layer in (3, 7, 10, 11) for head in range(12)),
}


def main() -> int:
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise SystemExit("refused: HF_HUB_OFFLINE=1 and PYTHONDONTWRITEBYTECODE=1 are required")
    sys.dont_write_bytecode = True
    import torch

    torch.set_num_threads(4)
    spec = importlib.util.spec_from_file_location("run", EXPERIMENT_DIR / "run.py")
    run = importlib.util.module_from_spec(spec)
    sys.modules["run"] = run
    spec.loader.exec_module(run)
    rt, md1, pm, cr, rd, models = run.rt, run.md1, run.pm, run.cr, run.rd, sys.modules["neural_decompiler.models"]

    discovery = json.loads((EXPERIMENT_DIR / "discovery-160m.json").read_text(encoding="utf-8"))
    bound = discovery["md1"]["measurements"]["sha256"]
    if hashlib.sha256(MEASUREMENTS.read_bytes()).hexdigest() != bound:
        raise SystemExit("refused: the discovery measurements are not the committed record's")
    saved = torch.load(MEASUREMENTS, weights_only=False)

    runner = run.Runner()  # the production runner at the real root, used read-only: inputs and the guarded sequences
    inputs = runner.inputs()
    payload = json.loads((EXPERIMENT_DIR / "confirmation-v1.json").read_text(encoding="utf-8"))
    forbidden = runner.guarded(inputs, payload)  # C and the reserve, by token sequence
    config = rt.P160
    frames = list(inputs.d_frames)
    ids = [frame.frame_id for frame in frames]
    d1, d2 = md1.split_d(ids, run.PRODUCTION.d_split)
    prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in frames}

    specs = []
    for frame in frames:
        for name, heads in SETS.items():
            detail = "+".join(heads) if len(heads) <= 4 else name
            for direction in (md1.INSTALL, md1.BLOCK):
                specs.append((frame, name, heads, direction, md1.PatchSpec(frame.frame_id, "ref" if direction == md1.INSTALL else "two",
                                                                          md1.tag(md1.ROUND_JOINT, "JOINT", detail, direction),
                                                                          tuple((label, "p_t") for label in heads))))
    keys = [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for _, _, _, _, s in specs]

    rt.verify_snapshot(config)
    model = runner.load(config)  # snapshot digests, runtime validation, seed, sizes (the runner's own load)
    nouns, scorable = runner.nouns_for(model, inputs)
    ex = run.Executor(model=model, config=config, keys=keys, forbidden=forbidden, nouns=nouns, scorable=scorable)
    ref_c = {f: float(saved["contrasts"][f][md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)].mean()) for f in ids}
    full = {f: float(saved["contrasts"][f][md1.tag(md1.ROUND_PLAIN, "PLAIN", "two", md1.NO_DIRECTION)].mean()) - ref_c[f] for f in ids}
    shifts: dict[str, dict[str, dict[str, float]]] = {name: {f: {} for f in ids} for name in SETS}
    for frame, name, heads, direction, patch in specs:
        source = "two" if direction == md1.INSTALL else "ref"
        replacements = {(label, frame.p_t): saved["plain"][frame.frame_id][source]["slices"][f"{label}@{frame.p_t}"].clone() for label in heads}
        result = ex.patch(prompts[frame.frame_id][patch.prompt], patch, replacements=replacements)
        shifts[name][frame.frame_id][direction] = ex.c_bar(result) - ref_c[frame.frame_id]
    accounting = ex.finish()

    out = {"experiment": "102", "kind": "post-closure diagnostic (exploratory; no force; spent D only)", "model": config.tag,
           "measurements_sha256": bound, "sets": {name: list(heads) for name, heads in SETS.items()}, "accounting": accounting, "results": {}}
    for name in SETS:
        per_frame = {f: md1.recovery(shifts[name][f][md1.INSTALL], shifts[name][f][md1.BLOCK], full[f]) for f in ids}
        out["results"][name] = {"D1": md1.median_over(per_frame, full, d1), "D2": md1.median_over(per_frame, full, d2),
                                "D": md1.median_over(per_frame, full, ids),
                                "install_share_median": md1.median_over({f: shifts[name][f][md1.INSTALL] / full[f] for f in ids}, full, ids),
                                "block_share_median": md1.median_over({f: 1 - shifts[name][f][md1.BLOCK] / full[f] for f in ids}, full, ids),
                                "per_frame": per_frame}
    (HERE / "chain_diagnostic.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for name, result in out["results"].items():
        print(f"{name:28s} D1 {result['D1']:.3f}  D2 {result['D2']:.3f}  D {result['D']:.3f}  install {result['install_share_median']:.3f}  "
              f"block {result['block_share_median']:.3f}")
    print("accounting:", {key: value for key, value in accounting.items() if key != "void"}, "void:", len(accounting["void"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
