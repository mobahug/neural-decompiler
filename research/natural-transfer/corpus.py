"""Token-only construction. No natural text, IDs of tokens or document names in Git."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import sys

from common import (GPT, HERE, LOCAL, MODELS, OLD, PY, TARGETS, TOKEN, key, pinned,
                    read, save, sha)

SPLIT = ("dev", "test", "train")
WIKI_PREP = set("of in on for from with near at between over by under among around after within before about against during".split())
POS = {"NN", "NNS"}
PRIVATE = "inputs.json"
SEED = "real-transport-v1/"


def codecs(root):
    from tokenizers import Tokenizer
    tables = {m: Tokenizer.from_file(str(pinned(root, TOKEN[m]))) for m in MODELS}
    for model, t in tables.items():
        if tuple(t.encode(" is are", add_special_tokens=False).ids) != TARGETS[model]:
            raise ValueError(model)
    return tables


def old_controls(tables):
    d = read(OLD/"tokens.json")
    out = {}
    for g in ("C1", "C2"):
        src = d["groups"][g]
        j = src["controller"]
        lines = [src["pattern"].format(*(w+"s"*(i >> p & 1) for p, w in enumerate(triple)))
                 for triple in d["development"] for i in range(8)]
        if [tables[PY].encode(s).ids for s in lines] != src["tokens"]:
            raise ValueError("development replay")
        out[g] = {}
        for m, codec in tables.items():
            use = [i for i, words in enumerate(d["development"])
                   if all(len(codec.encode(" "+w+s).ids) == 1 for w in words for s in ("", "s"))]
            token = [codec.encode(lines[8*i+n]).ids for i in use for n in range(8)]
            for i, ids in enumerate(token):
                for h, pos in enumerate(src["positions"]):
                    donor = token[i ^ (1 << h)]
                    if len(donor) != len(ids) or [k for k in range(len(ids)) if ids[k] != donor[k]] != [pos]:
                        raise ValueError((m, g, i, h))
            out[g][m] = dict(j=j, ids=token, pos=src["positions"], used=use)
    return out


def conllu(path, source):
    doc = ""
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        sent_id, text, parts, spans, tokens, skip = "", "", [], {}, {}, 0
        for line in block.splitlines():
            if line.startswith("#"):
                if line.startswith("# newdoc id = "):
                    doc = line[14:]
                elif line.startswith("# sent_id = "):
                    sent_id = line[12:]
                elif line.startswith("# text = "):
                    text = line[9:]
                continue
            row = line.split("\t")
            if len(row) != 10 or "." in row[0]:
                continue
            if "-" in row[0]:
                skip = int(row[0].split("-")[-1])
                parts.append((None, row[1]))
                continue
            i = int(row[0])
            tokens[i] = row
            if i > skip:
                parts.append((i, row[1]))
        cursor = 0
        for i, word in parts:
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            if not text.startswith(word, cursor):
                break
            if i is not None:
                spans[i] = (cursor, cursor+len(word))
            cursor += len(word)
        else:
            if text[cursor:].strip() or not sent_id:
                continue
            yield source+"/"+(doc or sent_id), sent_id, text, tokens, spans


def prepare(tables, text, words, idx, plural, other, limit):
    """Align the annotated noun spans to both full tokenizations."""
    result = {}
    for m, tokenizer in tables.items():
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if not (1 <= len(encoded.ids) <= limit):
            return None
        ends, split = [], []
        for lo, hi, _ in words:
            ix = [k for k, (a, b) in enumerate(encoded.offsets) if a < hi and b > lo]
            if not ix or encoded.offsets[ix[-1]][1] != hi:
                return None
            ends.append(ix[-1])
            split.append(len(ix))
        if len(set(ends)) != len(ends) or split[idx] < 1:
            return None
        s = ends[idx]
        paired = None
        if other and split[idx] == 1 and len(encoded.ids)-s-1 >= 2:
            alt = tokenizer.encode(other, add_special_tokens=False).ids
            if len(alt) == len(encoded.ids) and [i for i in range(len(alt)) if encoded.ids[i] != alt[i]] == [s]:
                paired = alt[s]
        # Verify the next-word scoring boundary using the original form.
        target = TARGETS[m][int(plural)]
        if tokenizer.encode(text+(" are" if plural else " is"), add_special_tokens=False).ids != encoded.ids+[target]:
            return None
        result[m] = dict(ids=encoded.ids, ends=ends, width=split[idx], replacement=paired)
    return result


def entry(group, cluster, source, text, words, idx, info, lemma):
    labels = [int(x[-1]) for x in words]
    if labels[idx] not in (0, 1):
        raise ValueError("label")
    return dict(group=group, cluster=key(cluster)[:20], source=key(source)[:24],
                prefix=key(text)[:24], lemma=key(lemma)[:20], subject=idx, labels=labels,
                conflict=any(v != labels[idx] for v in labels[idx+1:]),
                paired=all(info[m]["replacement"] is not None for m in MODELS), models=info)


def ud(root, tables, seen, counts):
    output = []
    for group in ("ewt", "gum"):
        for split in SPLIT:
            path = pinned(root, f"en_{group}-ud-{split}.conllu")
            for doc, sid, text, tokens, spans in conllu(path, group):
                for t, v in tokens.items():
                    if v[1] not in ("is", "are") or v[2] != "be" or t not in spans:
                        continue
                    counts[group+"_is_are"] += 1
                    h = v[6] if v[7].split(":")[0] in ("cop", "aux") else str(t)
                    sub = [i for i, r in tokens.items() if r[6] == h and r[7] in ("nsubj", "nsubj:pass")]
                    if len(sub) != 1 or sub[0] >= t:
                        continue
                    s = sub[0]
                    if any(r[6] == str(s) and r[7].split(":")[0] == "conj" for r in tokens.values()):
                        continue
                    nouns = [i for i, r in tokens.items() if i < t and r[3] == "NOUN" and r[4] in POS and i in spans]
                    if s not in nouns:
                        continue
                    original = tokens[s][1]
                    pl = v[1] == "are"
                    if (tokens[s][4] == "NNS") != pl or ("Number=Plur" if pl else "Number=Sing") not in tokens[s][5]:
                        continue
                    start = spans[t][0]
                    prefix = text[:start].rstrip()
                    if not prefix or text[:start] != prefix+" " or prefix.casefold() in seen:
                        continue
                    counts[group+"_clean"] += 1
                    # Interventions additionally require a regular article-compatible
                    # change, with neither a coordinated subject nor a numeric modifier.
                    stem = tokens[s][2]
                    deps = [r for r in tokens.values() if r[6] == str(s)]
                    det = [r[1].lower() for r in deps if r[7] in ("det", "nmod:poss")]
                    agree = set("the my your our their his her its".split())
                    safe = (len(det) == 1 and det[0] in agree and
                            not any(r[7].split(":")[0] in ("nummod", "acl", "conj") for r in deps))
                    other = None
                    if (safe and re.fullmatch("[a-z]{3,}", stem) and not stem.endswith(("s","x","z","ch","sh"))
                            and not re.search("[^aeiou]y$", stem) and original == stem+"s"*pl):
                        a, b = spans[s]
                        other = prefix[:a]+stem+"s"*(not pl)+prefix[b:]
                    words = [(*spans[i], tokens[i][4] == "NNS") for i in nouns]
                    idx = nouns.index(s)
                    info = prepare(tables, prefix, words, idx, pl, other, 64)
                    if info is None:
                        continue
                    seen.add(prefix.casefold())
                    output.append(entry(group, doc, f"{group}/{split}/{sid}/{t}", prefix, words, idx, info, stem))
    return output


def wiki(root, tables, seen, counts):
    """Match original singular and plural subjects by stem and conflict status."""
    vocab = [c.get_vocab() for c in tables.values()]
    strata = defaultdict(lambda: defaultdict(list))
    with gzip.open(pinned(root, "wiki.tsv.gz"), "rt", encoding="utf-8") as f:
        header = next(f).split("\t")
        assert header[1:3] == ["orig_sentence", "pos_sentence"]
        for i, line in enumerate(f, 1):
            d = line.rstrip("\n").split("\t")
            if len(d) != 18 or d[4] not in ("is", "are") or d[5] not in POS:
                continue
            counts["wiki_is_are_NN"] += 1
            s, t = int(d[9])-1, int(d[10])-1
            if not (1 <= s < t-2 and t <= 28):
                continue
            w, p = d[1].split(), d[2].split()
            pl = d[4] == "are"
            if (len(w) != len(p) or t >= len(w) or w[t] != d[4] or p[s] != d[5] or
                    (p[s] == "NNS") != pl or w[s-1] != "the" or w[s+1] not in WIKI_PREP):
                continue
            if s > 1 and w[s-2] in ("all", "both", "either", "neither", "each"):
                continue
            if (not all(x.isascii() and x.isalpha() and x.islower() for x in w[:t]) or
                    any(y.startswith("VB") or y in ("CC", "MD") for y in p[s+1:t])):
                continue
            nouns = [n for n in range(t) if p[n] in POS]
            if nouns[-1] <= s:
                continue
            stem = w[s][:-1] if pl else w[s]
            if (len(stem) < 3 or stem.endswith("s") or w[s] != stem+"s"*pl or
                    not all("Ġ"+stem+suffix in v for suffix in ("", "s") for v in vocab)):
                continue
            text = " ".join(w[:t])
            if text in seen:
                continue
            seen.add(text)
            conflict = any(p[n] != p[s] for n in nouns if n > s)
            strata[stem, conflict][pl].append((key(SEED+text), i, w[:t], p[:t], s, nouns))
    rows = []
    for (stem, conflict), populations in sorted(strata.items()):
        if len(populations) != 2:
            continue
        selected = []
        for pl in (False, True):
            for _, i, w, p, s, nouns in sorted(populations[pl]):
                text = " ".join(w)
                starts = [sum(len(x)+1 for x in w[:n]) for n in nouns]
                words = [(a, a+len(w[n]), p[n] == "NNS") for a, n in zip(starts, nouns, strict=True)]
                noun = nouns.index(s)
                other = " ".join([*w[:s], stem+"s"*(not pl), *w[s+1:]])
                info = prepare(tables, text, words, noun, pl, other, 40)
                if info and all(m["replacement"] is not None for m in info.values()):
                    selected.append(entry("wiki", "wiki/"+stem, "wiki/"+str(i), text,
                                          words, noun, info, stem))
                    break
        if len(selected) == 2:
            rows.extend(selected)
    return rows

def build(root):
    import tokenizers
    seen, counts, tables = set(), Counter(), codecs(root)
    rows = ud(root, tables, seen, counts)+wiki(root, tables, seen, counts)
    decoded = {m: {str(i): c.decode([i]) for i in sorted({i for r in rows for i in r["models"][m]["ids"]})}
               for m, c in tables.items()}
    content = dict(rows=rows, decoded=decoded)
    # Store only source keys, token positions and annotations with the scores.
    meta = []
    for r in rows:
        basic = {k: v for k, v in r.items() if k != "models"}
        for m in MODELS:
            a = r["models"][m]
            basic[m] = dict(ends=a["ends"], n=len(a["ids"]), width=a["width"])
        meta.append(basic)
    breakdown = {}
    for group in ("ewt", "gum", "wiki"):
        sub = [r for r in rows if r["group"] == group]
        breakdown[group] = dict(n=len(sub), clusters=len({r["cluster"] for r in sub}),
                                plural=sum(r["labels"][r["subject"]] for r in sub),
                                two_or_more=sum(len(r["labels"]) > 1 for r in sub),
                                pair=sum(r["paired"] for r in sub), conflict=sum(r["conflict"] for r in sub))
    serialized = json.dumps(content, separators=(",", ":"), ensure_ascii=False)
    return dict(rows=meta, tokenizers=tokenizers.__version__, cache=key(serialized), counts=dict(counts),
                samples=breakdown), serialized


def cache(root=LOCAL):
    data = read("index.json")
    path = Path(root)/PRIVATE
    if sha(path) != data["cache"]:
        raise ValueError("input cache differs")
    return json.loads(path.read_bytes())


def main(root):
    index, text = build(root)
    path = Path(root)/PRIVATE
    if (HERE/"index.json").exists():
        assert index == read("index.json")
    else:
        save("index.json", index)
    if path.exists():
        assert sha(path) == index["cache"]
    else:
        path.write_bytes(text.encode("utf-8"))
    print(index["samples"], index["counts"])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else LOCAL)
