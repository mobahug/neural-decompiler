"""Token-only matched challenge. No commas and no change of lexical inventory."""
import sys

import numpy as np

from stimulus import HERE, digest, key, prior, read, save

# Independently permute each column within one verb stratum.
POOLS = """
committee board council court group team association organization union club institution department government convention chamber college
comic anchor person native radical appellant character pitcher lord ruler star master pro youth handler figure
town village region district neighborhood state camp prison studio lab theater festival park shelter clinic museum
advisor entrepreneur user neighbour constituent individual peer heir contact local liberal conservative provider manufacturer affiliate predecessor
message announcement newsletter article email review document post statement notice text update proposal request recommendation draft
firm foundation corporation service forum center project conference league market band network chapter airport program unit
""".strip().splitlines()
VERBS = ("heard", "read")
ENDINGS = ("almost certainly", "most likely")
MATCH = tuple(f"M{i+1}{suffix}" for i in range(3) for suffix in ("a", "m"))


def pattern(verb, i, ending):
    return ["The {} that "+verb+" the {} from the {}",
            "The {} "+verb+" that the {} from the {}",
            "The {} "+verb+" from the {} that the {}"][i]+" "+ending


def line(lex, name, index):
    triple, mask = divmod(index, 8)
    verb = VERBS[triple//16]
    text = pattern(verb, int(name[1])-1, ENDINGS[int(name[2] == "m")])
    return text.format(*(w+"s"*(mask >> j & 1) for j, w in enumerate(lex[triple])))


def create(path):
    import tokenizers
    if digest(path) != prior.TOKENIZER:
        raise ValueError("tokenizer pin")
    codec = tokenizers.Tokenizer.from_file(str(path))
    encode = lambda x: codec.encode(x, add_special_tokens=False).ids
    columns = [sorted(s.split(), key=lambda w: key("matched-transport/1/"+w)) for s in POOLS]
    lex = [list(t) for i in (0, 3) for t in zip(*columns[i:i+3], strict=True)]
    original = read("tokens.json")
    used = prior.PEOPLE+prior.OBJECTS+sum(original["test"]+original["development"], [])
    forms = [w+s for w in sum(lex, []) for s in ("", "s")]
    if len(lex) != 32 or len(set(forms)) != 192 or set(forms) & {w+s for w in used for s in ("", "s")}:
        raise ValueError("lexicon")
    ids = [encode(" "+w) for w in forms]
    if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(ids):
        raise ValueError("noun forms")
    groups = {}
    seen = set()
    for name in MATCH:
        slot = int(name[1])-1
        end = ENDINGS[int(name[-1] == "m")]
        t = [encode(line(lex, name, n)) for n in range(256)]
        a = np.asarray(t)
        if a.shape != (256, 11) or np.any(a == 13) or np.any(a[:, -2:] != encode(" "+end)):
            raise ValueError("alignment")
        pos = [1, 5, 8]
        for j in range(3):
            if not np.all((a != a[np.arange(256) ^ (1 << j)]) == (np.arange(11) == pos[j])):
                raise ValueError("noun alignment")
        if np.any(a[:, [2, 3, 6][slot]] != 326):
            raise ValueError("that position")
        if slot:
            first = np.array(groups["M1"+name[-1]]["tokens"])
            if not np.all(np.sort(a, axis=1) == np.sort(first, axis=1)):
                raise ValueError("bag mismatch")
            fixed = [i for i in range(11) if i not in (2, 3, 6)]
            if not np.all(a[:, fixed] == first[:, fixed]):
                raise ValueError("non-permutation change")
        seen.update(map(tuple, t))
        groups[name] = dict(controller=slot, positions=pos, length=11, rotations=1, tokens=t)
    if len(seen) != 1536:
        raise ValueError("duplicate")
    return dict(triples=lex, groups=groups, tokenizer=prior.TOKENIZER, version=tokenizers.__version__)


if __name__ == "__main__":
    data = create(sys.argv[1])
    save(HERE/"matched.json", data)
    print(digest(HERE/"matched.json"))
    for j in (2, 130):
        for name in MATCH[::2]:
            print(line(data["triples"], name, j))
