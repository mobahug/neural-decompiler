"""Additional Linzen samples with no fit or tuning stems and new verb readouts."""
from collections import defaultdict
import gzip

from study import HERE, LOCAL, MODELS, PY, WORK, emit, key, load, pinned, private, rows, sha
from corpus import codecs, POS, WIKI_PREP
from reserve import cache
from inputs import ARTICLES, FORBID, old, public, take, counts

PAIRS = {"have": ("has", "have"), "include": ("includes", "include")}
LIMIT = 128


def seen(tables):
    previous, blocked, earlier = old(tables)
    trained = {r["lemma"] for part in ("fit", "tune") for r in previous[part]}
    for fetch, name in ((private, "test"), (cache, "reserve")):
        earlier.update(r["lemma"] for r in rows(name+"-index"))
        for seq, s, token in zip(*(fetch(k)[PY] for k in ("recipient", "address", "scoring")), strict=True):
            blocked.add(key(tables[PY].decode(seq).casefold())[:24])
            seq[s] = token
            blocked.add(key(tables[PY].decode(seq).casefold())[:24])
    return trained, blocked, earlier


def candidates(tables, trained, blocked):
    vocab = [x.get_vocab() for x in tables.values()]
    eligible = {x[1:] for x in vocab[0] if x.startswith("Ġ") and x[1:].isascii() and x[1:].isalpha()
                and x[1:].islower() and len(x[1:]) >= 3 and not x.endswith("s")
                and all(x+u in v for u in ("", "s") for v in vocab)}
    pairs = {v: (k, n) for k, alternatives in PAIRS.items() for n, v in enumerate(alternatives)}
    output = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with gzip.open(pinned(LOCAL, "wiki.tsv.gz"), "rt", encoding="utf-8") as f:
        next(f)
        for i, line in enumerate(f, 1):
            a = line.rstrip("\n").split("\t")
            if len(a) != 18 or a[4] not in pairs or a[5] not in POS:
                continue
            family, pl = pairs[a[4]]
            s, t = int(a[9])-1, int(a[10])-1
            if not (1 <= s < t-2 and t <= 32):
                continue
            w, p = a[1].split(), a[2].split()
            if len(w) != len(p) or t >= len(w) or w[t] != a[4] or p[s] != a[5] or (p[s] == "NNS") != pl:
                continue
            if p[t] != ("VBP" if pl else "VBZ"):
                continue
            w, p = w[:t], p[:t]
            stem = w[s][:-1] if pl else w[s]
            if stem not in eligible or w[s] != stem+"s"*pl or key(stem)[:20] in trained:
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
            prep = p[s+1] == "IN" and w[s+1] in WIKI_PREP
            item = (key("verbs-v1/"+text), i, w, p, s, other, id_pair, later, prep)
            output[family][pl][stem].append(item)
    return output


def choose(pool, tables, blocked, earlier, family):
    result = []
    for pl in (0, 1):
        by = pool[pl]
        order = sorted(by, key=lambda x: (key(x)[:20] in earlier, key("verb-stem/"+family+"/"+x)))
        found = []
        for stem in order:
            pair = take(by[stem], stem, pl, tables, blocked, False)
            if pair:
                r, ids = pair
                r["new_stem"] = r["lemma"] not in earlier
                blocked.update(ids)
                found.append(r)
            if len(found) == LIMIT:
                break
        result.append(found)
    n = min(map(len, result))
    return sorted(result[0][:n]+result[1][:n], key=lambda r: key("verbs-order/"+r["prefix"]))


def inputs(kind):
    path = WORK/("verbs-"+kind+".json")
    if sha(path) != load("verbs.json")["private"][kind]:
        raise ValueError(kind)
    return load(path)


def main():
    tables = codecs(LOCAL)
    trained, blocked, earlier = seen(tables)
    pool = candidates(tables, trained, blocked)
    info, readouts, index = {}, {}, []
    payload = {k: {} for k in ("recipient", "address", "scoring")}
    for name, pair in PAIRS.items():
        data = choose(pool[name], tables, blocked, earlier, name)
        assert not {r["lemma"] for r in data} & trained
        info[name] = dict(counts(data), new_stems=len({r["lemma"] for r in data if r["new_stem"]}),
                          new_rows=sum(r["new_stem"] for r in data))
        index.extend([public(r, name) for r in data])
        readouts[name] = {}
        for tag in payload:
            payload[tag][name] = {}
        for m in MODELS:
            tokens = [tables[m].encode(" "+u, add_special_tokens=False).ids for u in pair]
            assert all(len(q) == 1 for q in tokens)
            readouts[name][m] = [q[0] for q in tokens]
            for r in data:
                a = r["models"][m]
                prefix = tables[m].decode(a["ids"])
                pos = a["ends"][r["subject"]]
                word = tables[m].decode(a["ids"][pos:pos+1]).strip()
                assert word.endswith("s") == bool(r["labels"][r["subject"]])
                for e, v in enumerate(pair):
                    assert tables[m].encode(prefix+" "+v).ids == a["ids"]+tokens[e]
            payload["recipient"][name][m] = [r["models"][m]["ids"] for r in data]
            payload["address"][name][m] = [r["models"][m]["ends"][r["subject"]] for r in data]
            payload["scoring"][name][m] = [r["models"][m]["replacement"] for r in data]
    assert len({r["prefix"] for r in index}) == len(index)
    hashes = {}
    for kind, data in payload.items():
        dest = WORK/("verbs-"+kind+".json")
        emit(dest, data, compact=True)
        hashes[kind] = sha(dest)
    emit("verbs-index.json", dict(rows=index), compact=True)
    names = ("verbs-plan.md", "verbs.py", "inputs.py", "inputs.json", "reserve.json", "reserve.py",
             "verbs-index.json", "test-index.json", "reserve-index.json")
    emit("verbs.json", dict(samples=info, targets=readouts, private=hashes, files={k: sha(HERE/k) for k in names}))
    print(info, readouts)


if __name__ == "__main__":
    main()
