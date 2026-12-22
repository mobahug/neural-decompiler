"""Token-only freeze for new frames with disjoint human roles."""
import sys

import numpy as np

from stimulus import HERE, digest, key, prior, read, save

SOLO = tuple(f"U{j+1}{s}" for j in range(3) for s in ("s", "p"))
PATTERNS = [
    ("The {} whom the {} met near the {}", [1, 4, 8]),
    ("After the {} left, the {} near the {}", [2, 6, 9]),
    ("After the {} met the {}, the {}", [2, 5, 8]),
]
ENDS = {"s": " probably still", "p": " quite possibly"}


def create(path):
    import tokenizers
    if digest(path) != prior.TOKENIZER:
        raise ValueError("tokenizer pin")
    codec = tokenizers.Tokenizer.from_file(str(path))
    words = sorted(prior.PEOPLE, key=lambda x: key("one-query/1/"+x))
    old = read("tokens.json")
    used = sum(old["development"]+old["test"]+read("matched.json")["triples"], [])
    if set(words) & set(used) or len(set(words)) != 144:
        raise ValueError("lexicon")
    triples = [words[i:i+3] for i in range(0, len(words), 3)]
    groups, seen = {}, set()
    for name in SOLO:
        j = int(name[1])-1
        stem, positions = PATTERNS[j]
        pattern = stem+ENDS[name[-1]]
        lines = [pattern.format(*(w+"s"*(mask >> i & 1) for i, w in enumerate(triple)))
                 for triple in triples for mask in range(8)]
        ids = np.asarray([codec.encode(s, add_special_tokens=False).ids for s in lines])
        if ids.shape != (384, positions[-1]+3):
            raise ValueError("length")
        for i in range(3):
            diff = ids != ids[np.arange(len(ids)) ^ (1 << i)]
            if not np.all(diff == (np.arange(ids.shape[1]) == positions[i])):
                raise ValueError("number alignment")
        seen.update(map(tuple, ids))
        groups[name] = dict(controller=j, positions=positions, pattern=pattern, rotations=1,
                            length=ids.shape[1], tokens=ids.tolist())
    if len(seen) != 2304:
        raise ValueError("overlap")
    return dict(triples=triples, groups=groups, tokenizer=prior.TOKENIZER, version=tokenizers.__version__)


if __name__ == "__main__":
    save(HERE/"solo-tokens.json", create(sys.argv[1]))
    print(digest(HERE/"solo-tokens.json"))
