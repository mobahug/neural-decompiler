"""One-head subject locator and one-sentence edit. Requires NumPy and solo-lock.json."""
import json
from pathlib import Path

import numpy as np

LAYER, HEAD = 10, 1
_PARAMS = json.loads(Path(__file__).with_name("solo-lock.json").read_bytes())
DIRECTION = np.asarray(_PARAMS["directions"][0], dtype=np.float64)
DIRECTION.setflags(write=False)
GAIN = float(_PARAMS["params"]["sum"][0])


def _nonnegative(weights):
    x = np.asarray(weights, dtype=float)
    if not np.all(np.isfinite(x)) or np.any(x < -1e-6) or np.any(x > 1+1e-6):
        raise ValueError("use attention probabilities")
    return x


def locate(attention, noun_positions):
    """Return a token index. Input includes the last query's self attention."""
    row = _nonnegative(attention)
    p = np.asarray(noun_positions)
    if row.ndim != 1 or not np.isclose(row.sum(), 1., atol=1e-5):
        raise ValueError("supply one full final attention row")
    if (p.ndim != 1 or not len(p) or p.dtype.kind not in "ui" or np.any(p < 0)
            or np.any(p >= len(row)-1)):
        raise ValueError("each noun needs a successor in the row")
    return int(p[np.argmax(row[p]+row[p+1])])


def flip_delta(noun_attention, next_attention, *, plural):
    """Add this 64-vector before L10.H1's output projection at the last query.

    Both weights must refer to tokens EARLIER than the final token. The
    original noun is plural iff plural=True. The result changes this head's
    contribution. All later transformer layers must still execute.
    """
    a, b = _nonnegative([noun_attention, next_attention])
    if np.ndim(a) or a+b > 1+1e-6 or not isinstance(plural, (bool, np.bool_)):
        raise ValueError("two probabilities and a Boolean number feature required")
    return (1. if plural else -1.)*GAIN*(a+b)*DIRECTION


def from_prefix(token_pieces, attention):
    """Return (token index, plural flag, edit) for the controlled templates.

    Pieces must be individually decoded, with articles and regular nouns
    each forming a single token. This surface heuristic is intentionally
    limited to this study. Do not pass an annotated subject or a donor.
    """
    words = [piece.strip().casefold() for piece in token_pieces]
    if len(words) != len(attention):
        raise ValueError("one piece per attention weight required")
    positions = [i+1 for i, token in enumerate(words) if token == "the"]
    if len(positions) != 3 or any(p >= len(words) or not words[p].isalpha() for p in positions):
        raise ValueError("expected three definite single-token nouns")
    p = locate(attention, positions)
    if p+1 >= len(words)-1:
        raise ValueError("successor must precede the query for a two-position edit")
    plural = words[p].endswith("s")
    return p, plural, flip_delta(attention[p], attention[p+1], plural=plural)
