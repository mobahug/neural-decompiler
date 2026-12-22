"""Token-only construction of naturally occurring singular/plural pairs."""
from collections import Counter, defaultdict
import gzip
import json

from common import LOCAL, MODELS, key, read, save, sha, pinned
from corpus import POS, cache, codecs, entry, prepare

PRIVATE = LOCAL/"attested-inputs.json"


def blacklist(dataset, tables):
    text = {r["prefix"] for r in dataset["rows"]}
    for r in dataset["rows"]:
        if not r["paired"]:
            continue
        for model in MODELS:
            source = r["models"][model]
            ids = source["ids"].copy()
            ids[source["ends"][r["subject"]]] = source["replacement"]
            text.add(key(tables[model].decode(ids).casefold())[:24])
    return text


def collect(blocked):
    found = defaultdict(dict)
    with gzip.open(pinned(LOCAL, "wiki.tsv.gz"), "rt", encoding="utf-8") as f:
        next(f)
        for i, line in enumerate(f, 1):
            d = line.rstrip("\n").split("\t")
            if len(d) != 18 or d[4] not in ("is", "are") or d[5] not in POS:
                continue
            s, t = int(d[9])-1, int(d[10])-1
            if not (0 <= s < t-2 and t <= 35):
                continue
            w, p = d[1].split(), d[2].split()
            pl = d[4] == "are"
            if (len(w) != len(p) or t >= len(w) or w[t] != d[4] or p[s] != d[5]
                    or (p[s] == "NNS") != pl or not w[s].isascii() or not w[s].isalpha()):
                continue
            stem = w[s][:-1] if pl else w[s]
            if len(stem) < 3 or stem.endswith("s") or w[s] != stem+"s"*pl:
                continue
            text = " ".join(w[:t])
            if key(text.casefold())[:24] in blocked:
                continue
            signature = (s, stem, " ".join(w[:s]+[stem]+w[s+1:t]))
            found[signature].setdefault(pl, (i, w[:t], p[:t]))
    return [(s, stem, d[False], d[True]) for (s, stem, _), d in found.items() if len(d) == 2]


def aligned(tables, s, stem, row, other, pl):
    i, w, p = row
    text = " ".join(w)
    nouns = [n for n, label in enumerate(p) if label in POS]
    starts = [sum(len(x)+1 for x in w[:n]) for n in nouns]
    words = [(a, a+len(w[n]), p[n] == "NNS") for n, a in zip(nouns, starts, strict=True)]
    j = nouns.index(s)
    info = prepare(tables, text, words, j, pl, " ".join(other[1]), 64)
    if not info or any(z["replacement"] is None for z in info.values()):
        return None
    return entry("wiki", "wiki/"+stem, "wiki/"+str(i), text, words, j, info, stem)


def build():
    import tokenizers
    tables = codecs(LOCAL)
    candidates = collect(blacklist(cache(), tables))
    rows, seen = [], set()
    for s, stem, a, b in candidates:
        _, w, p = a
        _, v, q = b
        if any(y.startswith("VB") or y in ("CC", "MD") for y in p[s+1:]+q[s+1:]):
            continue
        if not all(x.isascii() and x.isalpha() for x in w+v):
            continue
        if any((u in POS or z in POS) and u != z for n, (u, z) in enumerate(zip(p, q, strict=True)) if n != s):
            continue
        pair = [aligned(tables, s, stem, a, b, False), aligned(tables, s, stem, b, a, True)]
        if not all(pair) or any(row["prefix"] in seen for row in pair):
            continue
        if any(pair[0]["models"][m]["ends"] != pair[1]["models"][m]["ends"] for m in MODELS):
            continue
        rows.extend(pair)
        seen.update(r["prefix"] for r in pair)
    decoded = {m: {str(i): c.decode([i]) for i in sorted({i for r in rows for i in r["models"][m]["ids"]})}
               for m, c in tables.items()}
    content = json.dumps(dict(rows=rows, decoded=decoded), separators=(",", ":"), ensure_ascii=False)
    meta = []
    for r in rows:
        basic = {k: v for k, v in r.items() if k != "models"}
        for m in MODELS:
            a = r["models"][m]
            basic[m] = dict(ends=a["ends"], n=len(a["ids"]), width=a["width"])
        meta.append(basic)
    prior = {r["lemma"] for r in read("index.json")["rows"] if r["group"] == "wiki"}
    stats = dict(candidates=len(candidates), pairs=len(rows)//2, clusters=len({r["cluster"] for r in rows}),
                 multi=sum(len(r["labels"]) > 1 for r in rows), conflict=sum(r["conflict"] for r in rows),
                 overlap_stem=sum(r["lemma"] in prior for r in rows), sizes=dict(Counter(r["pythia"]["n"] for r in meta)))
    stats["sizes"] = {str(k): v for k, v in stats["sizes"].items()}
    return dict(rows=meta, samples=stats, cache=key(content), tokenizers=tokenizers.__version__), content


def dataset():
    index = read("twins-index.json")
    if sha(PRIVATE) != index["cache"]:
        raise ValueError("attested token pin")
    data = json.loads(PRIVATE.read_bytes())
    for i, r in enumerate(data["rows"]):
        twin = data["rows"][i ^ 1]
        if r["subject"] != twin["subject"] or r["cluster"] != twin["cluster"]:
            raise ValueError(i)
        for m, z in r["models"].items():
            donor = z["ids"].copy()
            donor[z["ends"][r["subject"]]] = z["replacement"]
            if donor != twin["models"][m]["ids"]:
                raise ValueError((m, i))
    return data


if __name__ == "__main__":
    from common import HERE
    index, text = build()
    if (HERE/"twins-index.json").exists():
        assert index == read("twins-index.json")
    else:
        save("twins-index.json", index)
    if not PRIVATE.exists():
        PRIVATE.write_bytes(text.encode("utf-8"))
    dataset()
    print(index["samples"])
