"""Token-only matched challenge. No model activations are used."""
from collections import defaultdict
import gzip
from itertools import product
import json

from common import HERE, LOCAL, MODELS, PY, key, pinned, read, save, sha
from corpus import POS, WIKI_PREP, cache, codecs, entry, prepare
from twins import blacklist, dataset as attested

PRIVATE = LOCAL/"challenge-inputs.json"
GROUPS = ("participle", "preposition")


def available(tables, seen):
    """First preposition from the locked list. A determiner restricts the subject."""
    vocab = [x.get_vocab() for x in tables.values()]
    pool = defaultdict(lambda: defaultdict(list))
    with gzip.open(pinned(LOCAL, "wiki.tsv.gz"), "rt", encoding="utf-8") as f:
        next(f)
        for i, line in enumerate(f, 1):
            a = line.rstrip("\n").split("\t")
            if len(a) != 18 or a[4] not in ("is", "are") or a[5] not in POS:
                continue
            s, t = int(a[9])-1, int(a[10])-1
            if not (1 <= s < t-3 and t <= 34):
                continue
            w, p = a[1].split(), a[2].split()
            pl = a[4] == "are"
            if (len(w) != len(p) or t >= len(w) or w[t] != a[4] or p[s] != a[5] or (p[s] == "NNS") != pl
                    or w[s-1] != "the" or (s > 1 and w[s-2] in ("each", "both", "all", "neither", "either"))):
                continue
            w, p = w[:t], p[:t]
            stem = w[s][:-1] if pl else w[s]
            if (len(stem) < 3 or stem.endswith("s") or w[s] != stem+"s"*pl
                    or not all("Ġ"+stem+u in v for u in ("", "s") for v in vocab)):
                continue
            if (not all(x.isascii() and x.isalpha() for x in w)
                    or any(x in ("CC", "MD", "VBD", "VBP", "VBZ") for x in p[s+1:])
                    or any(x in ("was", "were") for x in w[s+1:])):
                continue
            preps = [j for j in range(s+1, t-1) if p[j] == "IN" and w[j] in WIKI_PREP]
            if not preps:
                continue
            prep = preps[0]
            if p[s+1] in ("VBN", "VBG") and prep > s+1:
                group = GROUPS[0]
            elif prep == s+1 and not any(x.startswith("VB") for x in p[s+1:]):
                group = GROUPS[1]
            else:
                continue
            text = " ".join(w)
            other = " ".join([*w[:s], stem+"s"*(not pl), *w[s+1:]])
            fingerprints = frozenset((key(text.casefold())[:24], key(other.casefold())[:24]))
            if not fingerprints.isdisjoint(seen):
                continue
            nouns = [n for n, label in enumerate(p) if label in POS]
            starts = [sum(len(x)+1 for x in w[:n]) for n in nouns]
            words = [(lo, lo+len(w[n]), p[n] == "NNS") for n, lo in zip(nouns, starts, strict=True)]
            j = nouns.index(s)
            info = prepare(tables, text, words, j, pl, other, 64)
            if info is None or any(x["replacement"] is None for x in info.values()):
                continue
            offsets = {}
            for m, codec in tables.items():
                ids = info[m]["ids"]
                pos = info[m]["ends"][j]
                if codec.decode([ids[pos+1]]) != " "+w[s+1]:
                    break
                leading = codec.encode(" ".join(w[:prep]), add_special_tokens=False).ids
                q = len(leading)
                if q >= len(ids)-1 or leading != ids[:q] or codec.decode([ids[q]]) != " "+w[prep]:
                    break
                offsets[m] = q-pos
            if len(offsets) != len(MODELS):
                continue
            row = entry(group, "wiki/"+stem, "wiki/"+str(i), text, words, j, info, stem)
            row.update(offset=offsets, tag=p[s+1], words_after=t-1-s)
            pool[stem][group, pl].append((row, w[:s+1], w[prep], fingerprints))
    return pool


def rank(pair):
    (a, u, p, _), (b, v, q, _) = pair
    return (u != v, abs(a["words_after"]-b["words_after"]), abs(len(u)-len(v)), p != q,
            key("challenge-v1/"+a["prefix"]+b["prefix"]))


def matches(items, seen):
    candidates = []
    for pl in (False, True):
        pair = product(*(items[g, pl] for g in GROUPS))
        options = [z for z in pair if z[0][-1].isdisjoint(z[1][-1]) and
                   all(x[-1].isdisjoint(seen) for x in z)]
        if not options:
            return []
        candidates.append(sorted(options, key=rank))
    for sg in candidates[0]:
        for pl in candidates[1]:
            chosen = [*sg, *pl]
            keys = set().union(*(z[-1] for z in chosen))
            if len(keys) == 8:
                seen.update(keys)
                return chosen
    return []


def build():
    import tokenizers
    tables = codecs(LOCAL)
    primary, paired = cache(), attested()
    seen = blacklist(primary, tables) | blacklist(paired, tables)
    for x in primary["rows"]:
        seen.add(key(tables[PY].decode(x["models"][PY]["ids"]).casefold())[:24])
    pool, rows = available(tables, seen), []
    for stem, data in sorted(pool.items()):
        selected = matches(data, seen)
        for pair in (selected[:2], selected[2:]):
            if pair:
                for r, *_ in pair:
                    r.update(same_start=pair[0][1] == pair[1][1], same_preposition=pair[0][2] == pair[1][2])
                    rows.append(r)
    serialized = json.dumps(dict(rows=rows), separators=(",", ":"), ensure_ascii=False)
    meta = []
    for r in rows:
        basic = {k: v for k, v in r.items() if k != "models"}
        for m in MODELS:
            a = r["models"][m]
            basic[m] = dict(ends=a["ends"], n=len(a["ids"]), width=a["width"])
        meta.append(basic)
    prior_stems = {r["lemma"] for r in primary["rows"]+paired["rows"]}
    stats = dict(stems=len(rows)//4, n=len(rows), same_start=sum(r["same_start"] for r in rows[::2]),
                 same_preposition=sum(r["same_preposition"] for r in rows[::2]),
                 past_participle=sum(r["tag"] == "VBN" for r in rows),
                 present_participle=sum(r["tag"] == "VBG" for r in rows),
                 seen_stems=len({r["lemma"] for r in rows} & prior_stems))
    return dict(rows=meta, samples=stats, cache=key(serialized), tokenizers=tokenizers.__version__), serialized


def dataset():
    if sha(PRIVATE) != read("challenge-index.json")["cache"]:
        raise ValueError("challenge input pin")
    return json.loads(PRIVATE.read_bytes())


if __name__ == "__main__":
    index, text = build()
    if (HERE/"challenge-index.json").exists():
        assert index == read("challenge-index.json")
    else:
        save("challenge-index.json", index)
    if not PRIVATE.exists():
        PRIVATE.write_bytes(text.encode("utf-8"))
    dataset()
    print(index["samples"])
