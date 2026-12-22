"""Token eligibility, signed direction and a position-shared subject selector."""
from __future__ import annotations

import numpy as np

from study import PY

HEADS = {PY: (10, 1), "gpt2": (17, 11)}
SIMPLE = ("first", "last", "first_the", "last_the", "head", "all", "gradient")
PICKS = ("reader", *SIMPLE)
PENALTY = .003
WIDTH = 24*16
INPUT = WIDTH*2+2


def features(tokens, words, state):
    """No POS tags, sentence-level features or other examples enter the ranking."""
    import torch
    x = tokens.numpy()
    t = state.size-2
    valid = np.array([[words[int(v)].isalpha() for v in row[:t]] for row in x])
    follows_the = np.array([[j > 0 and words[int(row[j-1])] == "the" for j in range(t)] for row in x])
    if not valid.any(1).all():
        raise ValueError("no alphabetic token with two following pieces")
    a = torch.stack([u[:, :, -1] for u in state.a], 1).flatten(1, 2).transpose(1, 2).numpy()
    sens = state.sensitivity.numpy()[:, :t]
    pair = np.concatenate((a[:, :t], a[:, 1:t+1]), axis=-1)
    f = np.concatenate((np.sqrt(pair), np.arcsinh(sens[..., None]), follows_the[..., None]), axis=-1)
    return valid, f.astype("f4")


def sign(tokens, positions, words):
    selected = tokens.numpy()[np.arange(len(tokens)), np.asarray(positions)]
    return np.array([-1 if words[int(v)].endswith("s") else 1 for v in selected], dtype=np.float32)


def fit(x, ptr, answer, penalty=PENALTY):
    """Convex regularized conditional logit with shared weights and no intercept."""
    import torch
    f = torch.from_numpy(x.astype(float))
    n = len(answer)
    counts = np.diff(ptr)
    group = torch.from_numpy(np.repeat(np.arange(n), counts))
    truth = torch.as_tensor(answer).long()
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1., max_iter=160, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-10, tolerance_change=1e-12)

    def loss():
        opt.zero_grad()
        score = f@w
        highest = torch.full((n,), -torch.inf, dtype=score.dtype)
        highest.scatter_reduce_(0, group, score.detach(), reduce="amax")
        shifted = score-highest[group]
        total = torch.zeros_like(highest).scatter_add_(0, group, shifted.exp())
        value = (total.log()-shifted[truth]).mean()+penalty*.5*(w@w)
        value.backward()
        return value

    opt.step(loss)
    value = float(loss().detach())
    return w.detach().numpy(), dict(loss=value, gradient_max=float(w.grad.abs().max()), penalty=penalty)


def choose(m, valid, f, weight):
    ix = np.arange(valid.shape[1])[None, :]
    def pick(values):
        return np.where(valid, values, -np.inf).argmax(1)
    l, h = HEADS[m]
    j = l*16+h
    the = f[:, :, -1] > .5
    def article(values):
        return np.where((the & valid).any(1), pick(np.where(the, values, -np.inf)), pick(values))
    one_head = f[:, :, j]**2+f[:, :, j+WIDTH]**2
    scores = f@weight
    indices = dict(reader=pick(scores), first=pick(-ix), last=pick(ix), first_the=article(-ix),
                   last_the=article(ix), head=pick(one_head), all=pick((f[:, :, :WIDTH]**2).sum(-1)),
                   gradient=pick(f[:, :, -2]))
    return np.column_stack([indices[k] for k in PICKS])
