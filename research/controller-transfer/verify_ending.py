"""Cross-check both follow-ups, with no network or checkpoint."""
import numpy as np

from verify import check
from protocol import HERE, digest, read
from records import arrays, validate
import ending_stats as es
import position_stats as ps
import ending_reference as er
import position_reference as pr


def verify_refs(raw, channels, end, pos):
    a, b = read("ending-check.json"), read("position-check.json")
    validate(a["run"])
    validate(b["run"])
    check(a["n"], 336)
    check(b["n"], 192)
    errors_a, errors_b = [], []
    for g in es.GROUPS:
        for case, truth in er.expected(raw, end, g).items():
            err = float(np.max(np.abs(truth-a[g][case]["c"])))
            errors_a.append(err)
            check(err, a[g][case]["max"])
        err = float(np.max(np.abs(pr.expected(raw, channels, pos, g)-b[g]["c"])))
        errors_b.append(err)
        check(err, b[g]["max"])
    check(max(errors_a), a["max"])
    check(max(errors_b), b["max"])
    if max(errors_a+errors_b) > .005:
        raise ValueError("independent logits")
    print("Ending and position samples", a["n"]+b["n"], "max error", max(errors_a+errors_b))


def verify_shares(raw, channels, end, pos, left, right):
    """Direct long and short per-triple gaps, independently paired by row."""
    draws = np.random.default_rng(20261223).integers(36, size=(10000, 36))
    for label, groups in es.PANELS.items():
        rows = []
        for f in range(36):
            values = []
            for g in groups:
                bit = 2 if g[1] == "2" else 1
                for m in range(8):
                    row, i = 24*f+m, 8*f+m
                    c, z = raw[g+"_c"][row], end[g+"_c"][i]
                    s = 1 if (m & bit) == 0 else -1
                    values.append(s*np.array([
                        c-raw[g+"_c"][row ^ bit], z-end[g+"_c"][i ^ bit],
                        c-channels[g][i, 1], z-end[g+"_shortened"][i, 2],
                        c-pos[g][i, 0], c-pos[g][i, 1],
                        end[g+"_additional"][i, 1]-end[g+"_additional"][i, 0]]))
            rows.append(np.mean(values, axis=0))
        data = np.stack(rows)
        full, cut_full, t, cut_t, p, both, source = data.mean(0)
        long_bs, short_bs, t_bs, cut_t_bs, p_bs, both_bs, source_bs = data[draws].mean(1).T
        a, b = left["panels"][label], right["panels"][label]
        check(t/full, a["output"]["long"])
        check(cut_t/cut_full, a["output"]["short"])
        check(np.quantile(cut_t_bs/short_bs-t_bs/long_bs, [.025, .975]).tolist(), a["output"]["ci"])
        check(p/full, b["previous"]["fraction"])
        check(both/full, b["both"]["fraction"])
        check(np.quantile((both_bs-t_bs)/long_bs, [.025, .975]).tolist(), b["gain"]["ci"])
        check(both-t-p, b["interaction"]["mean"])
        check(source, a["long_breakdown"]["earlier_minus_final"]["mean"])


def main():
    raw, channels, end, pos = [arrays(n+".npz") for n in ("outcomes", "channels", "ending", "position")]
    left, right = read("ending.json"), read("position.json")
    for record, filename, result in [(left, "ending", es.compare(raw, channels, end)),
                                     (right, "position", ps.compare(raw, channels, pos))]:
        validate(record["run"])
        check(digest(HERE/(filename+".npz")), record["sha256"])
        for k, v in result.items():
            check(v, record[k])
    verify_refs(raw, channels, end, pos)
    verify_shares(raw, channels, end, pos, left, right)
    print("Reconstructed all ending and position diagnostics, including paired intervals.")
    print("Ending", left["decision"], "Positions", right["tests"], "Restored", right["restored"])


if __name__ == "__main__":
    main()
