"""A three-token intervention using a single ordinary prefix.

    python rule.py --model pythia --prefix "the pilot near the cars"

The learned part consists of a 1,024-number shift, a 770-weight selector
and a gain per checkpoint. The original model blocks are still needed.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch

from study import HERE, LOCAL, MODELS, PY, TOKEN, WEIGHT, arrays, load, pinned, sha
from prefix import H, L, K, N, Model, attention, plain


@torch.no_grad()
def three_positions(net, base, row, subject, offset):
    """Run the original blocks at S, S+1 and the final token only.

    A batch contains independent trials. Each reads the other tokens from
    its own unedited prefix. No earlier states from a second prompt enter.
    """
    t = base.size
    slot = torch.stack((subject, subject+1, torch.full_like(subject, t-1)), 1)
    if (subject < 0).any() or (subject+1 >= t-1).any():
        raise ValueError("two earlier positions required")
    x = base.x[0][row[:, None], slot].clone()
    x[:, 0] += offset
    mask = torch.arange(t) > slot[:, None, :, None]
    for layer in range(L):
        # Flatten only the pointwise projection. Attention never mixes trials.
        qkv = net.qkv(layer, x.reshape(1, -1, N), slot.flatten())
        q, k, v = (a[0].reshape(H, -1, 3, K).transpose(0, 1) for a in qkv)
        keys, values = base.k[layer][row], base.v[layer][row]
        where = slot[:, None, :, None].expand(-1, H, 3, K)
        keys.scatter_(2, where, k)
        values.scatter_(2, where, v)
        mixed, _ = attention(q, keys, values, mask)
        x = net.finish(layer, x, mixed)
    return net.contrast(x[:, 2]).numpy()


@torch.no_grad()
def unrestricted(net, base, j, offset):
    x = base.x[0].clone()
    x[:, j] += offset
    t = torch.arange(base.size)
    future = t[None, :] > t[:, None]
    for layer in range(L):
        q, k, v = net.qkv(layer, x, t)
        z, _ = attention(q, k, v, future)
        x = net.finish(layer, x, z)
    return float(net.contrast(x[:, -1]).item())


class Rule:
    def __init__(self, model, verb="be"):
        config = load("small.json")
        if sha(HERE/"small.npz") != config["weights"]:
            raise ValueError("learned weights differ")
        d = arrays("small.npz")
        p = config["parameters"][model]
        self.axis = torch.from_numpy(d[model+"_axis"])
        self.reader = d[model+"_reader"]
        self.gain = p["gain"]
        self.tok = Tokenizer.from_file(str(pinned(LOCAL, TOKEN[model])))
        self.net = Model(model)
        self.model, self.verb = model, verb
        self.labels = [self.tok.decode([q]).strip() for q in p["pairs"][verb]]
        if verb != "be":
            with safe_open(LOCAL/WEIGHT[model], framework="pt", device="cpu") as f:
                name = "embed_out.weight" if model == PY else "wte.weight"
                self.net.read = f.get_tensor(name)[p["pairs"][verb]].float()

    def candidates(self, ids, base, ranked=True):
        """One candidate per alphabetic tokenizer piece with two later tokens."""
        n = base.size-2
        words = {int(i): self.tok.decode([int(i)]).strip().casefold() for i in ids.unique()}
        pieces = [[words[int(i)] for i in seq[:n]] for seq in ids]
        valid = np.array([[s.isalpha() for s in row] for row in pieces])
        if not valid.any(1).all():
            raise ValueError("no eligible alphabetic subject position")
        signs = np.array([[-1 if s.endswith("s") else 1 for s in row] for row in pieces])
        if not ranked:
            return valid, signs, None
        art = np.array([[False]+[s == "the" for s in row[:-1]] for row in pieces])
        a = torch.stack([x[:, :, -1] for x in base.a], 1).flatten(1, 2).transpose(1, 2).numpy()
        f = np.concatenate((np.sqrt(a[:, :n]), np.sqrt(a[:, 1:n+1]),
                            np.arcsinh(base.sensitivity.numpy()[:, :n, None]), art[..., None]), axis=2)
        return valid, signs, np.where(valid, f@self.reader, -np.inf)

    def predict(self, prefix, method="strongest", position=None):
        ids = torch.tensor([self.tok.encode(prefix, add_special_tokens=False).ids])
        if ids.size(1) < 3 or ids.size(1) > 64:
            raise ValueError("use a prefix of 3 to 64 model tokens")
        rank = method != "all" and position is None
        base = plain(self.net, ids, self.axis if rank else None)
        valid, signs, prior = self.candidates(ids, base, rank)
        possible = np.flatnonzero(valid[0])
        if position is not None:
            if position not in possible:
                raise ValueError("ineligible subject position")
            options = np.array([position])
        elif method == "all":
            options = possible
        else:
            width = 1 if method == "reader" else 3
            options = possible[np.argsort(-prior[0, possible], kind="stable")[:width]]
        c = float(base.c[0])
        s = signs[0, options]
        offset = torch.from_numpy(s).float()[:, None]*self.gain*self.axis
        alt = three_positions(self.net, base, torch.zeros(len(s), dtype=torch.long),
                              torch.from_numpy(options).long(), offset)
        effect = s*(c-alt)
        objective = effect+prior[0, options] if method == "combined" and position is None else effect
        j = int(objective.argmax())
        chosen = int(options[j])
        full = unrestricted(self.net, base, chosen, offset[j])
        def word(i):
            return self.tok.decode([int(ids[0, i])]).strip()
        def preference(score):
            return self.labels[0] if score > 0 else self.labels[1] if score < 0 else "tie"
        return dict(model=self.model, alternatives=self.labels, method=method if position is None else "given",
                    index=chosen, source=word(chosen), next_token=word(chosen+1),
                    assumed_number="singular" if s[j] > 0 else "plural",
                    preferred=dict(ordinary=preference(c), two_positions=preference(alt[j]), whole=preference(full)),
                    log_odds=dict(ordinary=c, two_positions=float(alt[j]), whole=full),
                    candidates=[dict(index=int(i), token=word(i), signed_change=float(v))
                                for i, v in zip(options, effect, strict=True)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--prefix", required=True, help="ordinary prefix ending immediately before the verb")
    p.add_argument("--verb", choices=("be", "have", "include"), default="be")
    p.add_argument("--method", choices=("reader", "combined", "strongest", "all"), default="strongest")
    p.add_argument("--position", type=int, help="optional zero-based subject token position")
    args = p.parse_args()
    print(json.dumps(Rule(args.model, args.verb).predict(args.prefix, args.method, args.position), indent=2))
