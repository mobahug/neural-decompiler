"""Extract only the learned parameters needed by the small single-prefix program."""
import numpy as np

from study import HERE, MODELS, TARGETS, arrays, emit, load, sha


def representation():
    p = arrays("lock.npz")
    lock = load("lock.json")["summary"]
    data = {}
    meta = {}
    for model in MODELS:
        for kind in ("reader", "axis"):
            data[model+"_"+kind] = p[model+"_"+kind]
        gain = lock[model]["gain"]["live"]
        assert gain == lock[model]["whole_gain"][1]
        pairs = load("verbs.json")["targets"]
        meta[model] = dict(gain=gain, pairs=dict(be=TARGETS[model], have=pairs["have"][model],
                                                include=pairs["include"][model]))
    return data, meta


if __name__ == "__main__":
    data, meta = representation()
    path = HERE/"small.npz"
    if path.exists():
        have = arrays("small.npz")
        assert set(have) == set(data)
        for k, v in data.items():
            np.testing.assert_array_equal(v, have[k])
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    emit("small.json", dict(parameters=meta, weights=sha(path)))
    print("Both systems", path.stat().st_size, "bytes")
