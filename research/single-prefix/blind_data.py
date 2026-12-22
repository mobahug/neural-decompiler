"""A new context test with no immediate 'the' at the annotated subject."""
from study import HERE, LOCAL, MODELS, PY, WORK, emit, key, load, rows, sha
from corpus import codecs
from inputs import old, candidates, take, public, counts
from verbs import inputs as verbset, seen
from difficult import cache as difficultset

TAGS = ("test", "reserve", "verbs", "difficult")
LIMIT = 160


def cache(kind):
    path = WORK/("blind-"+kind+".json")
    if sha(path) != load("blind-data.json")["private"][kind]:
        raise ValueError(kind)
    return load(path)


def pool(tables):
    _, _, prior = old(tables)
    _, blocked, previous = seen(tables)
    for fetch, family in ((verbset, "include"), (verbset, "have"), (difficultset, None)):
        ids, pos, opposite = (fetch(k)[family][PY] if family else fetch(k)[PY]
                              for k in ("recipient", "address", "scoring"))
        for seq, j, v in zip(ids, pos, opposite, strict=True):
            blocked.add(key(tables[PY].decode(seq).casefold())[:24])
            seq[j] = v
            blocked.add(key(tables[PY].decode(seq).casefold())[:24])
    previous.update(r["lemma"] for tag in TAGS for r in rows(tag+"-index"))
    source, _ = candidates(tables, blocked, prior)
    return source, blocked, previous


def build():
    tables = codecs(LOCAL)
    source, blocked, previous = pool(tables)
    used, data = set(), []
    for pl in (True, False):
        group = {stem: [r for r in by[pl] if r[2][r[4]-1] != "the"]
                 for stem, by in source.items() if stem not in used}
        def priority(stem):
            return (key(stem)[:20] in previous, not any(r[7] or not r[8] for r in group[stem]),
                    key("unaided-v1/"+stem))
        chosen = []
        for stem in sorted(group, key=priority):
            for hard in (True, False):
                match = take(group[stem], stem, pl, tables, blocked, hard)
                if match:
                    r, ids = match
                    assert not r["after_the"] and ids.isdisjoint(blocked)
                    r["new_stem"] = r["lemma"] not in previous
                    blocked.update(ids)
                    used.add(stem)
                    chosen.append(r)
                    break
            if len(chosen) == LIMIT:
                break
        assert len(chosen) == LIMIT
        data.extend(chosen)
    data.sort(key=lambda r: key("unaided-order/"+r["prefix"]))
    assert len({r["lemma"] for r in data}) == len(data)
    assert not {r["prefix"] for r in data} & {r["prefix"] for k in TAGS for r in rows(k+"-index")}
    return data, tables


def main():
    data, tables = build()
    idx = [public(r, "blind") for r in data]
    payload = {"recipient": {}, "address": {}, "scoring": {}}
    for model in MODELS:
        q = [r["models"][model] for r in data]
        payload["recipient"][model] = [d["ids"] for d in q]
        payload["address"][model] = [r[model]["pos"] for r in idx]
        payload["scoring"][model] = [d["replacement"] for d in q]
        for j, r in enumerate(idx):
            pos = r[model]["pos"]
            assert 0 < pos < len(q[j]["ids"])-2 and q[j]["width"] == 1
            word = tables[model].decode(q[j]["ids"][pos:pos+1]).strip()
            other = tables[model].decode([q[j]["replacement"]]).strip()
            assert word.isalpha() and word.endswith("s") == bool(r["labels"][r["subject"]])
            assert other == (word[:-1] if word.endswith("s") else word+"s")
            assert tables[model].decode(q[j]["ids"][pos-1:pos]).strip() != "the"
    hashes = {}
    for kind, v in payload.items():
        dest = WORK/("blind-"+kind+".json")
        emit(dest, v, compact=True)
        hashes[kind] = sha(dest)
    emit("blind-index.json", dict(rows=idx), compact=True)
    names = ("blind-plan.md", "blind_data.py", "blind-index.json", "inputs.py", "inputs.json", "reserve.py",
             "reserve.json", "verbs.py", "verbs.json", "difficult.py", "difficult.json",
             *(tag+"-index.json" for tag in TAGS))
    sample = counts(data)
    sample.update(new_stems=sum(r["new_stem"] for r in data),
                  stress=sum(bool(r["subject"] or not r["immediate_preposition"]) for r in data))
    emit("blind-data.json", dict(sample=sample, private=hashes, files={k: sha(HERE/k) for k in names}))
    print(sample)


if __name__ == "__main__":
    main()
