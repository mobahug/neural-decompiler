"""Array-only gain selection. Tuning outcomes have no labels from the fresh samples."""
import numpy as np


def lock(data, model, grid, methods, truth, picks):
    c = data[model+"_c"]
    y = data[model+"_reference"]
    raw = data[model+"_sweep"]
    table = {}
    params = {}
    for j, k in enumerate(methods):
        target = y[:, truth.index("successor" if k == "static_j" else "pair")]
        idx = [0]+list(range(1+j, raw.shape[1], len(methods)))
        err = np.abs(raw[:, idx]-target[:, None]).mean(0)
        if len(err) != len(grid):
            raise ValueError(k)
        i = int(err.argmin())
        table[k] = dict(errors=err.tolist(), minimum=float(err[i]))
        params[k] = grid[i]
    pos = data[model+"_position"]
    role = (data[model+"_choices"] == pos[:, None]).mean(0)
    return dict(gain=params, table=table, role=dict(zip(picks, role.tolist(), strict=True)),
                n=len(c), abs_pair=float(np.abs(c-y[:, truth.index("pair")]).mean()),
                abs_successor=float(np.abs(c-y[:, truth.index("successor")]).mean()))
