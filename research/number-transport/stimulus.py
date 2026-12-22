"""Only the pinned tokenizer is needed to generate and verify this manifest."""
from __future__ import annotations

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.append(str(HERE.parent / "agreement-transfer"))
import stimuli as prior  # noqa: E402

digest, save, key = prior.digest, prior.save, prior.key
WEIGHTS = prior.WEIGHTS
DEV = ("C1", "C2")
BASE = {
    # Text through the third noun, subject index, noun positions
    "N1": ("The {} next to the {} behind the {}", 0, [1, 5, 8]),
    "N2": ("Near the {}, the {} behind the {}", 1, [2, 5, 8]),
    "W1": ("The {} that we saw near the {} behind the {}", 0, [1, 7, 10]),
    "W2": ("When we saw the {}, the {} behind the {}", 1, [4, 7, 10]),
}
TEST = tuple(g+suffix for g in BASE for suffix in ("s", "l"))
WORDS = """
apple grape bean seed carrot pepper egg cake cookie burger candle bowl plate pot pan jar coin ring stamp pen nail blade needle glove cap mask stone chip diamond bulb
tower statue building school hospital store shop restaurant office house hotel farm station bank gate tent wall roof bridge tree rock plant flower wheel tire seat mirror curtain sink cabinet
keyboard guitar drum bell cable wire pipe motor machine printer laptop tablet newspaper magazine novel journal folder envelope flag chain tool rope pole panel tube tank barrel lock stick sword
dog cat pig cow goat horse duck bird bear lion elephant rabbit snake bat monkey spider bee robot worm bug ant
chicken shield arrow skirt suit boot disk sensor frame
""".strip().splitlines()


def read(path):
    return json.loads((HERE / path).read_bytes())


def sentence(group, triples, i):
    f, row = divmod(i, 8*group["rotations"])
    r, n = divmod(row, 8)
    nouns = triples[f][r:] + triples[f][:r]
    return group["pattern"].format(*(w+"s"*(n >> j & 1) for j, w in enumerate(nouns)))


def make(tokenizer):
    import tokenizers
    if digest(tokenizer) != prior.TOKENIZER:
        raise ValueError("tokenizer pin")
    codec = tokenizers.Tokenizer.from_file(str(tokenizer))
    encode = lambda x: codec.encode(x, add_special_tokens=False).ids
    if encode(" is") != [310] or encode(" are") != [403]:
        raise ValueError("targets")
    old = read("../controller-transfer/manifest.json")
    spent = old["held_out"]
    used = set(prior.PEOPLE + prior.OBJECTS + sum(spent, []))
    triples = []
    for line in WORDS:
        pool = sorted(line.split(), key=lambda w: key("transport/1/"+w))
        if len(pool) % 3:
            raise ValueError("stratum")
        triples.extend(pool[i:i+3] for i in range(0, len(pool), 3))
    forms = {w+s for w in sum(triples, []) for s in ["", "s"]}
    if len(forms) != 240 or forms & {w+s for w in used for s in ["", "s"]}:
        raise ValueError("overlap")
    ids = {w: encode(" "+w) for w in forms}
    if not all(len(i) == 1 for i in ids.values()) or len({i[0] for i in ids.values()}) != 240:
        raise ValueError("noun forms")
    groups, seen = {}, set()
    for name in DEV + TEST:
        if name in DEV:
            g = old["groups"][name]
            m = {k: g[k] for k in ("pattern", "controller", "positions", "length")}
            m.update(rotations=1)
            families = spent
        else:
            pattern, controller, positions = BASE[name[:2]]
            gap = name[-1] == "l"
            m = dict(pattern=pattern+(" almost" if gap else "")+" certainly", controller=controller,
                     positions=positions, length=positions[2]+2+gap, rotations=3)
            families = triples
        tokens = [encode(sentence(m, families, i)) for i in range(8*m["rotations"]*len(families))]
        if name in DEV and tokens != [g["tokens"][24*f+n] for f in range(36) for n in range(8)]:
            raise ValueError("replay tokens")
        for i, t in enumerate(tokens):
            if tuple(t) in seen or len(t) != m["length"]:
                raise ValueError((name, i, t))
            seen.add(tuple(t))
            for j, pos in enumerate(m["positions"]):
                donor = tokens[i ^ (1 << j)]
                if [k for k in range(len(t)) if t[k] != donor[k]] != [pos]:
                    raise ValueError("not a single word flip")
        groups[name] = dict(m, tokens=tokens)
    for name in BASE:
        for a, b in zip(groups[name+"s"]["tokens"], groups[name+"l"]["tokens"], strict=True):
            if b[:-2] + b[-1:] != a or b[-2:-1] != encode(" almost"):
                raise ValueError("gap mismatch")
    return dict(development=spent, test=triples, groups=groups, tokenizer=prior.TOKENIZER,
                version=tokenizers.__version__, previous=digest(HERE.parent/"controller-transfer"/"manifest.json"))


if __name__ == "__main__":
    result = make(sys.argv[1])
    save(HERE/"tokens.json", result)
    print({k: len(v["tokens"]) for k, v in result["groups"].items()}, digest(HERE/"tokens.json"))
