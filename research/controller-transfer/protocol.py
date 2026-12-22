"""Stimulus construction and file contracts. No network or forward pass."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "agreement-transfer"
ROOT = HERE.parents[1]
sys.path.insert(0, str(OLD))
import stimuli as prior  # noqa: E402

digest, save, key = prior.digest, prior.save, prior.key
WEIGHTS = prior.WEIGHTS
HEADS = ((13, 10), (16, 12), (22, 11))
TRAIN = ("D1", "D2")
CLAUSE = ("C1", "C2", "C3")
SHIFT = ("X1", "X2", "X3")
FRONT = ("F1", "F2", "F3")
TEST = CLAUSE+SHIFT+FRONT
# Format, positions, total token length. Index 0 is the first noun.
PATTERNS = {
    "D1": ("The {} near the {} probably", (1, 4), 6),
    "D2": ("Near the {}, the {} probably", (2, 5), 7),
    "C1": ("The {} who saw the {} beside the {} probably", (1, 5, 8), 10),
    "C2": ("The {} said that the {} beside the {} probably", (1, 5, 8), 10),
    "C3": ("The {} just told the {} that the {} probably", (1, 5, 8), 10),
    "X1": ("The {} that saw the {} beside the {} probably", (1, 5, 8), 10),
    "X2": ("The {} just said the {} beside the {} probably", (1, 5, 8), 10),
    "X3": ("The {} just told the {} the {} probably", (1, 5, 7), 9),
    "F1": ("The {} in front of the {} behind the {} apparently", (1, 6, 9), 11),
    "F2": ("In front of the {}, the {} behind the {} apparently", (4, 7, 10), 12),
    "F3": ("In front of the {} behind the {}, the {} apparently", (4, 7, 10), 12),
}
FRESH = """
academic activist adolescent advocate aide applicant associate attorney attacker
believer bishop blogger broker caregiver chief civilian claimant clinician
commander commentator commissioner companion competitor composer conductor contractor contributor
cop creator creditor criminal debtor defendant defender detective dictator
distributor diver elder employer fighter filmmaker follower footballer founder
general governor guardian hacker intellectual investigator juror lender lover
mediator migrant militant minor observer occupant offender opponent organizer
peasant pedestrian petitioner philosopher physician practitioner promoter prosecutor psychologist
publisher recipient refugee regulator respondent retailer reviewer runner scholar
servant shareholder sibling sponsor spouse subscriber supplier surgeon taxpayer
teammate technician teen therapist trustee twin warrior adviser priest
rebel rival plaintiff recruit pirate patron knight monk fellow
""".split()


def read(name):
    return json.loads((HERE/name).read_bytes())


def grouped(vocabulary, width):
    pool = sorted(vocabulary, key=lambda x: key("role-transfer-1:"+x))
    return [pool[i:i+width] for i in range(0, len(pool), width)]


def families(test):
    return grouped(FRESH, 3) if test else grouped(prior.PEOPLE, 2)[:48]


def noun_forms(nouns, rotation, mask):
    order = nouns[rotation:]+nouns[:rotation]
    return [w+"s"*((mask >> i) & 1) for i, w in enumerate(order)]


def sentence(code, nouns, rotation, mask):
    return PATTERNS[code][0].format(*noun_forms(nouns, rotation, mask))


def build(tokenizer):
    import tokenizers
    if digest(tokenizer) != prior.TOKENIZER:
        raise ValueError("tokenizer pin")
    t = tokenizers.Tokenizer.from_file(str(tokenizer))
    def enc(text):
        return t.encode(text, add_special_tokens=False).ids

    words = prior.PEOPLE+prior.OBJECTS+FRESH
    if len(FRESH) != 108 or len(set(words)) != 300:
        raise ValueError("vocabulary")
    all_ids = [enc(" "+s+ending) for s in words for ending in ("", "s")]
    if any(len(x) != 1 for x in all_ids) or len({x[0] for x in all_ids}) != 600:
        raise ValueError("word forms")
    if enc(" is") != [310] or enc(" are") != [403]:
        raise ValueError("target pair")
    result = {"tokenizer_sha256": prior.TOKENIZER, "tokenizers": tokenizers.__version__,
              "target_ids": [310, 403], "heads": HEADS, "development": families(False),
              "held_out": families(True), "groups": {}}
    seen = set()
    for code, (text, pos, length) in PATTERNS.items():
        width = len(pos)
        toks = []
        for nouns in families(code in TEST):
            for rot in range(width):
                cases = []
                for mask in range(2**width):
                    s = sentence(code, nouns, rot, mask)
                    ids = enc(s)
                    if len(ids) != length or t.decode(ids) != s or tuple(ids) in seen:
                        raise ValueError((s, ids))
                    if [ids[p] for p in pos] != [enc(" "+w)[0] for w in noun_forms(nouns, rot, mask)]:
                        raise ValueError("noun alignment")
                    cases.append(ids)
                    seen.add(tuple(ids))
                for i, a in enumerate(cases):
                    for j, p in enumerate(pos):
                        b = cases[i ^ (1 << j)]
                        if [k for k in range(length) if a[k] != b[k]] != [p]:
                            raise ValueError("change outside noun")
                toks.extend(cases)
        result["groups"][code] = {"pattern": text, "positions": pos, "controller": int(code[1])-1,
                                 "length": length, "tokens": toks}
    if len(seen) != 8544:
        raise ValueError("inventory size")
    return result


if __name__ == "__main__":
    save(sys.argv[2], build(sys.argv[1]))
