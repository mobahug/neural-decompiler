"""Audit every automatic selection from tokens and the stored attention row."""
import sys

import numpy as np

from contracts import TOL, checked, digest, prior, validate
from integrate import NAMES, all_frames
from integration_reference import sample
from integration_score import audit
from verify import ledger, same
import compact


def main():
    if not __debug__:
        raise ValueError("use Python without optimization")
    frames = all_frames()
    meta = validate("integrated.json")
    validate("integrated-check.json")
    tested, independent = ledger("integrated"), ledger("integrated-check")
    pieces = meta["pieces"]
    if len(sys.argv) > 1:
        import tokenizers
        assert digest(sys.argv[1]) == prior.TOKENIZER
        codec = tokenizers.Tokenizer.from_file(sys.argv[1])
        assert all(codec.decode([int(i)]) == s for i, s in pieces.items())
    maximum, n, rows = 0., 0, 0
    for g in NAMES:
        choices = tested[g+"_selection"]
        selected = []
        for ids, a in zip(frames[g]["tokens"], tested[g+"_row"], strict=True):
            try:
                j, plural, vector = compact.from_prefix([pieces[str(i)] for i in ids], a)
            except ValueError:
                selected.append([-1, -1])
                continue
            assert np.isfinite(vector).all()
            selected.append([j, int(plural)])
        np.testing.assert_array_equal(selected, choices)
        ids = sample(g)
        np.testing.assert_array_equal(independent[g+"_selection"], choices[ids])
        expected = np.column_stack([tested[g+"_c"], tested[g+"_y"]])[ids]
        maximum = max(maximum, checked(independent[g+"_c"], expected, "full sequence "+g))
        assert max(meta["checks"][g].values()) <= TOL
        n += expected.size
        rows += len(choices)
    same(audit(), validate("integration-results.json")["estimates"])
    print("Integrated rule verified on", rows, "rows and", n, "dense scores. Max error", maximum)


if __name__ == "__main__":
    main()
