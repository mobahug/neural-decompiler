"""More natural is / are contexts to test whether interventions can help locate S."""
from study import HERE, LOCAL, MODELS, PY, WORK, emit, key, load, rows, sha
from corpus import codecs
from inputs import old, candidates, take, public, counts
from verbs import inputs as verbset, seen


def cache(kind):
    path = WORK/("difficult-"+kind+".json")
    if sha(path) != load("difficult.json")["private"][kind]:
        raise ValueError(kind)
    return load(path)


def main():
    tables = codecs(LOCAL)
    _, _, prior = old(tables)
    _, blocked, previous = seen(tables)
    for family in load("verbs.json")["samples"]:
        ids, pos, opposite = (verbset(k)[family][PY] for k in ("recipient", "address", "scoring"))
        for seq, j, v in zip(ids, pos, opposite, strict=True):
            blocked.add(key(tables[PY].decode(seq).casefold())[:24])
            seq[j] = v
            blocked.add(key(tables[PY].decode(seq).casefold())[:24])
    pool, _ = candidates(tables, blocked, prior)
    output = []
    for stem, d in sorted(pool.items()):
        for pl in (False, True):
            hit = take(d[pl], stem, pl, tables, blocked, True)
            if hit:
                row, ids = hit
                blocked.update(ids)
                output.append(row)
    index = [public(r, "difficult") for r in output]
    assert all(r["subject"] or not r["immediate_preposition"] for r in output)
    assert len({r["prefix"] for r in index}) == len(output)
    assert len({(r["lemma"], r["labels"][r["subject"]]) for r in index}) == len(output)
    assert not {r["lemma"] for r in index} & prior
    assert not {r["prefix"] for r in index} & {r["prefix"] for k in ("test", "reserve", "verbs")
                                             for r in rows(k+"-index")}
    data = {"recipient": {}, "address": {}, "scoring": {}}
    for m in MODELS:
        q = [r["models"][m] for r in output]
        data["recipient"][m] = [z["ids"] for z in q]
        data["address"][m] = [z["ends"][r["subject"]] for z, r in zip(q, output, strict=True)]
        data["scoring"][m] = [z["replacement"] for z in q]
        for j, r in enumerate(output):
            pos = data["address"][m][j]
            word = tables[m].decode(q[j]["ids"][pos:pos+1]).strip()
            other = tables[m].decode([q[j]["replacement"]]).strip()
            assert word.endswith("s") == bool(r["labels"][r["subject"]])
            assert other == (word[:-1] if word.endswith("s") else word+"s")
    emit("difficult-index.json", dict(rows=index), compact=True)
    hashes = {}
    for kind, v in data.items():
        dest = WORK/("difficult-"+kind+".json")
        emit(dest, v, compact=True)
        hashes[kind] = sha(dest)
    names = ("inputs.py", "inputs.json", "reserve.json", "reserve.py", "verbs.py", "verbs.json",
             "locate-plan.md", "difficult.py", "difficult-index.json")
    meta = counts(output)
    emit("difficult.json", dict(sample=meta, private=hashes, prior_stems=len({r["lemma"] for r in index} & previous),
                                files={k: sha(HERE/k) for k in names}))
    print(meta)


if __name__ == "__main__":
    main()
