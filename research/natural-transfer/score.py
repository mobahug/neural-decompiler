"""Report ordinary results separately before any live measurement, then score edits."""
import sys

from common import arrays, finish, read, start, verify
from inference import DRAWS, SEED, ordinary, causal, conclusions

FILES = ["index.json", "development.json", "forecast.json", "forecast.npz", "inference.py",
         "score.py", "proposals.py", "calibration.py"]


def main(stage):
    if stage not in ("ordinary", "results"):
        raise ValueError(stage)
    final = stage == "results"
    files = FILES+(["ordinary.json", "measured.json", "measured.npz",
                    "reference.json", "reference.npz"] if final else [])
    meta, t = start(stage, files)
    verify("development")
    verify("forecast")
    pred, rows = arrays("forecast.npz"), read("index.json")["rows"]
    if not final:
        scores = ordinary(rows, pred)
        finish(stage, meta, t, scores=scores, draws=DRAWS, seed=SEED)
        for group in ("ud", "wiki"):
            g = scores[group]
            for k in ("pythia", "gpt2_local"):
                print(group, k, g[k]["multi"]["role"], g[k]["parser_all"])
        return
    verify("reference")
    verify("measured")
    table = verify("ordinary")["scores"]
    scores = causal(rows, pred, arrays("measured.npz"))
    tests = conclusions(table, scores)
    finish(stage, meta, t, scores=scores, draws=DRAWS, seed=SEED, conclusions=tests)
    print(tests)


if __name__ == "__main__":
    main(sys.argv[1])
