"""Array-only role choices and head edits. Does not read any edited contrasts."""
import numpy as np

from common import PY, GPT, compact
from calibration import CONTROLS, EQUAL_RANK, features

LOCATORS = ("window", "first", "last", "noun", "successor", "left", "all")
SINGLE = ("sum", *CONTROLS, "assisted", "strict")
PAIRED = ("projection", *EQUAL_RANK, "full_value", "other63")
PROPOSE = SINGLE+PAIRED
LOCAL_KV = ("whole", "subject_kv", "successor_kv", "both_kv")
EDIT = PROPOSE+LOCAL_KV
ACROSS = ("none", "subject", "successor", "both", "all")


def details(rows):
    sign = np.array([1-2*r["labels"][r["subject"]] for r in rows])
    ix = np.flatnonzero([r["paired"] for r in rows])
    return ix, sign


def model_for(name):
    return PY if name == PY else GPT


def location(row, average, ends):
    """The diagnostic alone allows a missing b and includes self as a candidate."""
    a = np.r_[row, 0.]
    p = np.asarray(ends)
    if p[-1] >= len(row) or p[0] < 0 or np.any(p[1:] <= p[:-1]):
        raise ValueError("unsorted candidates")
    score = a[p]+a[p+1]
    return (score.argmax(), 0, len(p)-1, a[p].argmax(), a[p+1].argmax(),
            (a[p-1]+a[p]).argmax(), average[p].argmax())


def surface(dataset, model, attention):
    """Run the actual old code on a prefix. A rejection is an abstention."""
    result = np.full((len(attention), 2), -1, dtype=np.int16)
    table = dataset["decoded"][model]
    for i, row in enumerate(dataset["rows"]):
        ids = row["models"][model]["ids"]
        pieces = [table[str(x)] for x in ids]
        try:
            p, pl, delta = compact.from_prefix(pieces, attention[i, :len(ids)])
        except ValueError:
            continue
        result[i] = p, int(pl)
        np.testing.assert_array_equal(delta, compact.flip_delta(*attention[i, p:p+2], plural=pl))
    return result


def scalar(mass, sign, lock):
    """The supplied-position, single-sentence arms receive no donor data."""
    axes, params = np.asarray(lock["directions"]), lock["params"]
    out = {"zero": np.zeros((len(sign), 64))}
    for name, (j, x) in features(mass).items():
        out[name] = (-sign*(x@params[name]))[:, None]*axes[j]
    return out


def guessed(rows, model, ix, att, chosen, lock):
    # Both a wrong annotated choice and a wrong parser choice are retained.
    # An abstention, including a guess that is too late, means zero change.
    p, pl = chosen[ix].T
    limit = np.asarray([rows[i][model]["n"]-2 for i in ix])
    eligible = (p >= 0) & (p < limit)
    safe_position = np.where(eligible, p, 0)
    mass = att[ix[:, None], safe_position[:, None]+np.arange(2)].sum(1)
    gain = lock["params"]["sum"][0]
    return (((2*pl-1)*gain*mass*eligible)[:, None]*np.asarray(lock["directions"][0]))


def paired(q, lock):
    """Paired arms alone use the value differences."""
    axes = np.asarray(lock["directions"])
    out = {k: (q@d)[:, None]*d for k, d in zip(PAIRED[:3], axes, strict=True)}
    return {**out, "full_value": q, "other63": q-out["projection"]}


def make(rows, data, name, lock):
    m = model_for(name)
    ix, sign = details(rows)
    att, avg = data[name+"_att"].astype(float), data[m+"_average"].astype(float)
    choices = np.empty((len(rows), len(LOCATORS)), dtype=np.int16)
    chosen = np.empty((len(rows), 2), dtype=np.int16)
    truth = np.empty(len(rows), dtype=np.int16)
    for i, r in enumerate(rows):
        ends, n = r[m]["ends"], r[m]["n"]
        choices[i] = location(att[i, :n], avg[i, :n], ends)
        j = choices[i, 0]
        chosen[i] = ends[j], r["labels"][j]
        truth[i] = ends[r["subject"]]
    if np.any(truth[ix]+2 >= [rows[i][m]["n"] for i in ix]):
        raise ValueError("invalid window")
    mass = att[ix[:, None], truth[ix, None]+np.arange(2)]
    out = scalar(mass, sign[ix], lock)
    if name in (PY, "gpt2_literal"):
        literal = [compact.flip_delta(a, b, plural=bool(s < 0)) for (a, b), s in zip(mass, sign[ix], strict=True)]
        np.testing.assert_allclose(out["sum"], literal, atol=1e-14, rtol=0.)
    out["assisted"] = guessed(rows, m, ix, att, chosen, lock)
    out["strict"] = guessed(rows, m, ix, att, data[name+"_strict"], lock)
    out.update(paired(data[name+"_q"], lock))
    return {name+"_choices": choices, name+"_delta": np.stack([out[k] for k in PROPOSE], 1).astype("f4")}
