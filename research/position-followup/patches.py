"""Source-specific interventions. Batch axis 0 alternates one and two unless specified."""
from __future__ import annotations

import numpy as np

from inputs import HEADS
from model import L


def swap(x):
    """Exchange adjacent prompt partners without crossing a frame boundary."""
    if len(x) % 2:
        raise ValueError("unpaired")
    return x[np.arange(len(x)) ^ 1]


def source(att, values, location, distance):
    """Select exact key positions for one head on a batch of left-padded rows."""
    cue = -distance - 1
    selected = {
        "self": slice(-1, None), "prefix": slice(None, cue),
        "cue": slice(cue, cue + 1), "all": slice(None),
    }
    if distance == 2:
        selected["mid"] = slice(-2, -1)
    ix = selected[location]
    return (att[:, ix, None] * values[:, ix]).sum(axis=1)


def edit(st, head, part, distance):
    """Absolute head value for a patch from the other cue. W means weight only."""
    base = st.z[:, head]
    if part == "whole":
        return swap(base)
    mode = part[-1] if part.endswith(("V", "W")) else ""
    src = part.removesuffix(mode)
    att, val = st.attention[:, head], st.values[:, head]
    old = source(att, val, src, distance)
    new = source(att if mode == "V" else swap(att), val if mode == "W" else swap(val), src, distance)
    return base + (new - old)


def replacements(batch, heads, part, distance):
    return {(i, h): edit(batch.states[i], h, part, distance) for i, h in heads}


def score(batch, arms, *, first=7):
    """Patch only named heads. Selected late heads are fixed even with an upstream edit."""
    names = list(arms)
    if not names or any(i < first for specs in arms.values() for (i, _) in specs):
        raise ValueError("arm starts before replay")
    sites = sorted(set().union(*(set(spec) for spec in arms.values())))
    fixed = {}
    for site in sites:
        indices = [i for i, name in enumerate(names) if site in arms[name]]
        targets = np.stack([arms[names[i]][site] for i in indices])
        fixed[site] = (indices, targets)
    x = np.broadcast_to(batch.states[first].x, (len(names), *batch.states[first].x.shape))
    y = batch.model.contrast(batch.advance(x, first, L, fixed))
    if not np.isfinite(y).all():
        raise ValueError("nonfinite patch")
    return dict(zip(names, y, strict=True))


def shares(plain, patched):
    one, two = plain[::2], plain[1::2]
    ins = (patched[::2] - one) / (two - one)
    blk = (two - patched[1::2]) / (two - one)
    return {"ins": ins, "blk": blk, "rec": (ins + blk) / 2}


def reference_arms(batch, distance, reference):
    arms = {}
    for name in reference["per_arm"]:
        label, part = name.rsplit("-", 1)
        if label == "T" or label in HEADS:
            heads = HEADS.values() if label == "T" else [HEADS[label]]
            arms[name] = replacements(batch, heads, part, distance)
    expected = 16 if distance == 2 else 2
    if len(arms) != expected:
        raise ValueError("incomplete archive")
    arms["all-sources"] = replacements(batch, HEADS.values(), "all", distance)
    arms["no-change"] = {}
    return arms
