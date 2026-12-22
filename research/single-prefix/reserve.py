"""Use the untouched 20% lexical split for one additional intervention test."""
from collections import defaultdict
import gzip

from study import HERE, LOCAL, MODELS, WORK, emit, key, load, pinned, rows, sha
from corpus import codecs, WIKI_PREP, POS
from inputs import ARTICLES, FORBID, old, candidates, fresh, counts, public, take


def pool(tables, blocked, seen):
    """Same lexical and sentence screens as inputs.candidates, with the other hash partition."""
    vocab = [x.get_vocab() for x in tables.values()]
    eligible = {x[1:] for x in vocab[0] if x.startswith("Ġ") and x[1:].isascii() and x[1:].isalpha()
                and x[1:].islower() and len(x[1:]) >= 3 and not x.endswith("s")
                and all(x+u in v for u in ("", "s") for v in vocab)
                and int(key("reserved-v1/"+x[1:])[:8], 16) % 5 == 0}
    out = defaultdict(lambda: defaultdict(list))
    with gzip.open(pinned(LOCAL, "wiki.tsv.gz"), "rt", encoding="utf-8") as f:
        header = next(f).split("\t")
        assert header[1:3] == ["orig_sentence", "pos_sentence"]
        for i, line in enumerate(f, 1):
            a = line.rstrip("\n").split("\t")
            if len(a) != 18 or a[4] not in ("is", "are") or a[5] not in POS:
                continue
            s, t = int(a[9])-1, int(a[10])-1
            if not (1 <= s < t-2 and t <= 32):
                continue
            w, p = a[1].split(), a[2].split()
            pl = a[4] == "are"
            if len(w) != len(p) or t >= len(w) or w[t] != a[4] or p[s] != a[5] or (p[s] == "NNS") != pl:
                continue
            w, p = w[:t], p[:t]
            stem = w[s][:-1] if pl else w[s]
            if stem not in eligible or w[s] != stem+"s"*pl or key(stem)[:20] in seen:
                continue
            if not all(x.isascii() and x.isalpha() for x in w):
                continue
            if any(x in ("VBP", "VBZ", "CC") for x in p[s+1:]) or any(x in ("was", "were") for x in w[s+1:]):
                continue
            det = [h for h in range(max(0, s-4), s) if w[h] in ARTICLES and
                   all(x.startswith("JJ") or x in ("NN", "NNP", "RB", "VBN", "VBG") for x in p[h+1:s])]
            if not det or (max(det) > 0 and w[max(det)-1] in FORBID):
                continue
            text = " ".join(w)
            other = " ".join([*w[:s], stem+"s"*(not pl), *w[s+1:]])
            id_pair = frozenset([key(text)[:24], key(other)[:24]])
            if not id_pair.isdisjoint(blocked):
                continue
            later = any(u in POS for u in p[:s])
            direct_prep = p[s+1] == "IN" and w[s+1] in WIKI_PREP
            out[stem][pl].append((key("one-prefix-v1/"+text), i, w, p, s, other, id_pair, later, direct_prep))
    return out


def cache(name):
    path = WORK/("reserve-"+name+".json")
    if sha(path) != load("reserve.json")["private"][name]:
        raise ValueError(name)
    return load(path)


def main():
    tables = codecs(LOCAL)
    _, blocked, prior = old(tables)
    initial, n = candidates(tables, blocked, prior)
    normal, hard = fresh(initial, tables, blocked)
    main_rows = rows("test-index")
    assert [r["prefix"] for r in normal+hard] == [r["prefix"] for r in main_rows if r["split"] != "ud"]
    extra = pool(tables, blocked, prior)
    print("reserve", len(extra), "before tokenization", n)
    result = []
    for stem, d in sorted(extra.items()):
        for pl in (False, True):
            match = take(d[pl], stem, pl, tables, blocked, False)
            if match:
                r, ids = match
                result.append(r)
                blocked.update(ids)
    assert not {r["lemma"] for r in result} & (prior | {r["lemma"] for r in main_rows})
    assert len({r["prefix"] for r in result}) == len(result)
    assert len(extra) <= n == load("inputs.json")["reserved_stems"]
    payload = {"recipient": {}, "address": {}, "scoring": {}}
    for m in MODELS:
        q = [r["models"][m] for r in result]
        payload["recipient"][m] = [z["ids"] for z in q]
        payload["address"][m] = [z["ends"][r["subject"]] for z, r in zip(q, result, strict=True)]
        payload["scoring"][m] = [z["replacement"] for z in q]
        for i, r in enumerate(result):
            pos = payload["address"][m][i]
            assert pos < len(q[i]["ids"])-2 and q[i]["width"] == 1
            w = tables[m].decode([q[i]["ids"][pos]]).strip()
            alt = tables[m].decode([q[i]["replacement"]]).strip()
            assert w.endswith("s") == bool(r["labels"][r["subject"]])
            assert alt == (w[:-1] if w.endswith("s") else w+"s")
    hashes = {}
    for k, v in payload.items():
        dest = WORK/("reserve-"+k+".json")
        emit(dest, v, compact=True)
        hashes[k] = sha(dest)
    emit("reserve-index.json", dict(rows=[public(r, "reserve") for r in result]), compact=True)
    names = ("inputs.py", "inputs.json", "reserve.py", "reserve-index.json", "route-plan.md")
    emit("reserve.json", dict(private=hashes, sample=counts(result), available=len(extra),
                              files={k: sha(HERE/k) for k in names}))
    print(counts(result))


if __name__ == "__main__":
    main()
