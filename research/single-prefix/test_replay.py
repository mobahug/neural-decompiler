"""Preserving value caches must be optional, verifiable and non-destructive."""
import pytest

from study import sha
from replay import keep_signals


def test_keep_signals(tmp_path):
    source, destination = tmp_path/"source", tmp_path/"cache"
    source.mkdir()
    new = source/"trial-signals.npy"
    new.write_bytes(b"fresh cache")
    expected = {"trial": {"signals": sha(new)}}
    keep_signals(source, destination, expected)
    target = destination/new.name
    assert target.read_bytes() == new.read_bytes()
    keep_signals(source, destination, expected)
    target.write_bytes(b"user data")
    with pytest.raises(ValueError, match="cache differs"):
        keep_signals(source, destination, expected)
    assert target.read_bytes() == b"user data"
    new.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="unverified"):
        keep_signals(source, tmp_path/"next", expected)
    assert not (tmp_path/"next").exists()
