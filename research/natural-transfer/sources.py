"""Verify the frozen public inputs or explicitly fetch missing files."""
import argparse
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from common import LOCAL, WEIGHT, read, sha


def ensure(name, meta, download):
    if (name not in ("../410.safetensors", "../410-tokenizer.json") and
            (Path(name).name != name or name in (".", ".."))):
        raise ValueError(name)
    if not meta["url"].startswith("https://"):
        raise ValueError(name)
    p = LOCAL/name
    if not p.exists() and download:
        LOCAL.mkdir(parents=True, exist_ok=True)
        print("Retrieving", name, flush=True)
        with tempfile.TemporaryDirectory(dir=LOCAL) as scratch:
            tmp = Path(scratch)/"source"
            with urlopen(meta["url"], timeout=240) as r, tmp.open("xb") as f:
                shutil.copyfileobj(r, f, length=1024**2)
            if sha(tmp) != meta["sha256"]:
                raise ValueError("download failed checksum for "+name)
            with tmp.open("rb") as r, p.open("xb") as f:
                shutil.copyfileobj(r, f, length=1024**2)
    if not p.is_file() or sha(p) != meta["sha256"]:
        raise ValueError("missing or inconsistent source "+str(p))
    print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="download absent files from public sources")
    parser.add_argument("--inputs-only", action="store_true", help="omit both checkpoints")
    args = parser.parse_args()
    for name, metadata in {**read("sources.json"), **read("hf-pin.json")}.items():
        if not (args.inputs_only and name in WEIGHT.values()):
            ensure(name, metadata, args.download)
