"""Token-only freeze. The evaluation vocabulary is untouched by model calls here."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = "EleutherAI/pythia-410m-deduped"
REVISION = "c4fc8d586d62df497f1f9b69d66d3ca419992d3e"
WEIGHTS = "e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae"
TOKENIZER = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
TEMPLATES = {"D": "The {} near the {}", "L": "The {} near the {}",
             "P": "The {} next to the {}", "R": "The {} that the {} saw"}
PEOPLE = """
student teacher doctor nurse pilot driver guard worker farmer artist writer engineer actor officer
soldier lawyer banker boy girl friend parent mother father sister brother neighbor author reader
reporter editor painter singer dancer player leader member customer visitor guest passenger tourist
chef manager employee director producer designer builder owner buyer seller agent voter patient
client judge prisoner suspect musician president professor minister partner resident survivor
candidate victim athlete trader investor journalist researcher scientist citizen volunteer speaker
king prince guide photographer expert hunter assistant colleague cook collector pupil fan supporter
viewer representative analyst architect historian specialist executive programmer supervisor senator
official professional administrator sailor son daughter cousin husband teenager adult kid infant
relative stranger winner champion merchant veteran delegate performer maker graduate inventor killer
mechanic tenant instructor developer operator immigrant vendor dealer participant donor consumer poet
host listener rider consultant critic economist trainer politician senior
""".split()
OBJECTS = """
key lamp book bag cup car truck ship plane bike train boat chair table bed door window bottle hat
shoe shirt coat phone computer camera monitor screen clock picture painting poster photograph letter
card map ticket bill check report paper note file package button radio ball toy sock
""".split()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save(path, d):
    text = json.dumps(d, ensure_ascii=False, indent=1, allow_nan=False)
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")


def load(name):
    return json.loads((HERE / name).read_bytes())


def make(tokenizer_path):
    import tokenizers
    if digest(tokenizer_path) != TOKENIZER:
        raise ValueError("tokenizer pin")
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))

    def enc(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    people, objects = [sorted(v, key=lambda w: key("agreement-v1/" + w)) for v in (PEOPLE, OBJECTS)]
    vocab = people + objects
    if (len(people), len(objects), len(set(vocab))) != (144, 48, 192):
        raise ValueError("lexicon size")
    forms = [w + suffix for w in vocab for suffix in ("", "s")]
    ids = [enc(" " + w) for w in forms]
    if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != 384:
        raise ValueError([(w, i) for w, i in zip(forms, ids) if len(i) != 1])
    if enc(" is") != [310] or enc(" are") != [403]:
        raise ValueError("targets")
    families = []
    for i in range(96):
        person = i % 2 == 0
        sub = (people if person else objects)[i//2]
        noun = people[48+i]
        fid = f"dev-{i+1:02d}" if i < 36 else f"test-{i-35:02d}"
        families.append({"id": fid, "s": sub, "n": noun, "person": person})
    order = sorted((f["id"] for f in families[:36]), key=lambda f: key("102|split|" + f))
    for f in families[:36]:
        f.update(half=1+order.index(f["id"])//18, anchor=order.index(f["id"])%2)
    result = {}
    seen = set()
    for name, template in TEMPLATES.items():
        group = []
        for f in families[:36] if name == "D" else families[36:]:
            tokens = []
            for n in (0, 1):
                for s in (0, 1):
                    prompt = template.format(f["s"] + "s"*s, f["n"] + "s"*n)
                    t = enc(prompt)
                    if len(t) != (5 if name in "DL" else 6) or tuple(t) in seen or tokenizer.decode(t) != prompt:
                        raise ValueError((name, prompt, t))
                    if t[1] != enc(" "+f["s"]+"s"*s)[0] or t[4 if name == "R" else -1] != enc(" "+f["n"]+"s"*n)[0]:
                        raise ValueError("noun alignment")
                    if s == 1 and [j for j in range(len(t)) if tokens[-1][j] != t[j]] != [1]:
                        raise ValueError("subject swap is not isolated")
                    seen.add(tuple(t))
                    tokens.append(t)
            group.append({**f, "tokens": tokens})
        result[name] = group
    return {"tokenizer_sha256": TOKENIZER, "tokenizers": tokenizers.__version__, "targets": [310, 403],
            "templates": TEMPLATES, "order": ["sg-sg", "pl-sg", "sg-pl", "pl-pl"], "groups": result}


if __name__ == "__main__":
    save(sys.argv[2], make(sys.argv[1]))
