"""Token-only construction and isolation of the recipient, address and scoring files."""
from collections import Counter, defaultdict
import gzip

from study import HERE, LOCAL, MODELS, PREV, PY, SAMPLES, WORK, emit, key, load, pinned, sha
from corpus import POS, WIKI_PREP, cache, codecs, entry, prepare
from twins import dataset as attested
from challenge import dataset as matched

ARTICLES = set("the my your our their his her its".split())
FORBID = set("both all either neither each".split())


def signature(row, tables):
    text = row["models"][PY]
    ids = text["ids"].copy()
    a = key(tables[PY].decode(ids).casefold())[:24]
    found = {a}
    if row["paired"]:
        ids[text["ends"][row["subject"]]] = text["replacement"]
        found.add(key(tables[PY].decode(ids).casefold())[:24])
    return found


def old(tables):
    a, b, c = cache()["rows"], attested()["rows"], matched()["rows"]
    prior = a+b+c
    blocked, seen = set(), set()
    for r in prior:
        blocked.update(signature(r, tables))
        if r["paired"]:
            seen.add(r["lemma"])
    ud = [r for r in a if r["paired"] and r["group"] != "wiki"]
    excluded = {r["lemma"] for r in ud}
    previous = [r for r in prior if r["paired"] and r["lemma"] not in excluded]
    groups = sorted({r["lemma"] for r in previous}, key=lambda z: key("fit-order/"+z))
    dev = set(groups[:len(groups)//4])
    result = {"ud": ud, "fit": [], "tune": []}
    for r in previous:
        result["tune" if r["lemma"] in dev else "fit"].append(r)
    return result, blocked, seen


def candidates(tables, blocked, seen):
    """Match regular noun forms in both vocabularies, without consulting either LM."""
    vocab = [x.get_vocab() for x in tables.values()]
    eligible = {x[1:] for x in vocab[0] if x.startswith("Ġ") and x[1:].isascii() and x[1:].isalpha()
                and x[1:].islower() and len(x[1:]) >= 3 and not x.endswith("s")
                and all(x+u in v for u in ("", "s") for v in vocab)}
    pool = defaultdict(lambda: defaultdict(list))
    reserved = set()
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
            if int(key("reserved-v1/"+stem)[:8], 16) % 5 == 0:
                reserved.add(stem)
                continue
            later = any(u in POS for u in p[:s])
            direct_prep = p[s+1] == "IN" and w[s+1] in WIKI_PREP
            pool[stem][pl].append((key("one-prefix-v1/"+text), i, w, p, s, other, id_pair, later, direct_prep))
    return pool, len(reserved)


def take(items, stem, pl, tables, rejected, difficult):
    for item in sorted(items, key=lambda a: a[0]):
        _, i, w, p, s, other, ids, later, prep = item
        if not ids.isdisjoint(rejected) or (difficult and not (later or not prep)):
            continue
        nouns = [n for n, label in enumerate(p) if label in POS]
        starts = [sum(len(x)+1 for x in w[:n]) for n in nouns]
        words = [(a, a+len(w[n]), p[n] == "NNS") for n, a in zip(nouns, starts, strict=True)]
        j = nouns.index(s)
        prefix = " ".join(w)
        info = prepare(tables, prefix, words, j, pl, other, 64)
        if not info or any(z["replacement"] is None for z in info.values()):
            continue
        row = entry("wiki", "wiki/"+stem, "wiki/"+str(i), prefix, words, j, info, stem)
        row.update(immediate_preposition=prep, immediate_pos=p[s+1], after_the=w[s-1] == "the")
        return row, ids
    return None


def fresh(pool, tables, blocked):
    normal, hard = [], []
    for stem, d in sorted(pool.items()):
        sg = take(d[False], stem, False, tables, blocked, False)
        if not sg:
            continue
        pl = take(d[True], stem, True, tables, blocked | sg[1], False)
        if pl:
            for r, keys in (sg, pl):
                normal.append(r)
                blocked.update(keys)
    for stem, d in sorted(pool.items()):
        for pl in (False, True):
            hit = take(d[pl], stem, pl, tables, blocked, True)
            if hit:
                row, ids = hit
                hard.append(row)
                blocked.update(ids)
    return normal, hard


def public(r, split):
    meta = {k: v for k, v in r.items() if k != "models"}
    meta["split"] = split
    for m in MODELS:
        z = r["models"][m]
        meta[m] = dict(n=len(z["ids"]), pos=z["ends"][r["subject"]])
    return meta


def counts(rows):
    return dict(n=len(rows), stems=len({r["lemma"] for r in rows}), clusters=len({r["cluster"] for r in rows}),
                plural=sum(r["labels"][r["subject"]] for r in rows), conflict=sum(r["conflict"] for r in rows),
                later=sum(r["subject"] > 0 for r in rows), multiple=sum(len(r["labels"]) > 1 for r in rows),
                sources=dict(Counter(r["group"] for r in rows)))


def validate(split, tables):
    def group(keys):
        return {r["lemma"] for k in keys for r in split[k]}
    assert not group(["fit", "tune"]) & group(SAMPLES)
    assert not group(["fit"]) & group(["tune"])
    assert not group(["fresh", "stress"]) & group(["ud"])
    for k, rows in split.items():
        for r in rows:
            assert r["paired"]
            for m, z in r["models"].items():
                s = z["ends"][r["subject"]]
                assert z["width"] == 1 and 0 <= s < len(z["ids"])-2
                word = tables[m].decode([z["ids"][s]]).strip()
                assert word.isalpha() and word.endswith("s") == bool(r["labels"][r["subject"]])
                other = tables[m].decode([z["replacement"]]).strip()
                assert (word[:-1] if word.endswith("s") else word+"s") == other
                assert r["lemma"] == key(word.removesuffix("s"))[:20]
    test = [r for k in SAMPLES for r in split[k]]
    assert len({r["prefix"] for r in test}) == len(test)
    assert len(set().union(*(signature(r, tables) for r in test))) == 2*len(test)
    assert all(r["subject"] or not r["immediate_preposition"] for r in split["stress"])


def main():
    import tokenizers
    WORK.mkdir(exist_ok=True)
    tables = codecs(LOCAL)
    split, blocked, prior = old(tables)
    pool, reserve = candidates(tables, blocked, prior)
    split["fresh"], split["stress"] = fresh(pool, tables, blocked)
    validate(split, tables)
    meta = {k: counts(v) for k, v in split.items()}
    for k in ("fit", "tune", "test"):
        data = [public(r, part) for part in (SAMPLES if k == "test" else [k]) for r in split[part]]
        emit(k+"-index.json", dict(rows=data), compact=True)
    # Test text contains no subject positions, donor ID, source or annotation.
    # An address file for the conditional experiment holds only the token index.
    test = [r for k in SAMPLES for r in split[k]]
    private = {k: split[k] for k in ("fit", "tune")}
    private["recipient"] = {m: [r["models"][m]["ids"] for r in test] for m in MODELS}
    private["address"] = {m: [r["models"][m]["ends"][r["subject"]] for r in test] for m in MODELS}
    private["scoring"] = {m: [r["models"][m]["replacement"] for r in test] for m in MODELS}
    cache = {}
    for k, value in private.items():
        dest = WORK/(k+".json")
        emit(dest, value, compact=True)
        cache[k] = sha(dest)
    pins = ["../natural-transfer/"+f for f in ("index.json", "twins-index.json", "challenge-index.json",
            "corpus.py", "twins.py", "challenge.py", "sources.json")]
    files = {f: sha(HERE/f) for f in (*pins, "inputs.py", "fit-index.json", "tune-index.json", "test-index.json")}
    emit("inputs.json", dict(private=cache, samples=meta, tokenizers=tokenizers.__version__, files=files,
                             reserved_stems=reserve, old_stems=len(prior)))
    print(meta, "reserved", reserve)


if __name__ == "__main__":
    main()
