"""Verify the bundled KiT source and download the multi-market KiT-L checkpoint."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party/KiT"
WEIGHTS = ROOT / "downloads/pretrained/KiT/step_market_284M"
COMMIT = "a9657a95977086afab7ded1291c43d6ae1f70fda"
SOURCE_SHA256 = "fc321a93735733786013672d7f2d38f537eb816b846583cb0baa11fcbb6ae2a7"
REVISION = "ec3f25574491d0340fdb57873ae8c0c2c11d141d"
CHECKPOINT = WEIGHTS / "step_market_284M.pt"
SHA256 = "7637d62c76ab9cce78de04a439f952b25c2a427cd46d4292d4ad9511633ed0b7"
SIZE = 1143213918


def check_source():
    # Verify the Python package even when running from a ZIP without Git metadata.
    digest = hashlib.sha256()
    for path in sorted((SOURCE / "kit_v1").rglob("*.py"), key=lambda p: p.as_posix()):
        digest.update(path.relative_to(SOURCE).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    if digest.hexdigest() != SOURCE_SHA256:
        raise RuntimeError(f"Missing or modified KiT sources in {SOURCE}. Expected commit {COMMIT}.")


def verify(path, digest):
    if len(digest) == 40:  # Git blob ID for the small metadata files
        h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    else:
        h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {path}")


def fetch_checkpoint(url, tmp):
    # Keep a contiguous prefix on disk for resuming over slow connections.
    start = tmp.stat().st_size if tmp.exists() else 0
    chunk = 8 * 1024**2

    def read(offset):
        end = min(offset + chunk, SIZE) - 1
        for attempt in range(4):
            try:
                r = requests.get(url, headers={"Range": f"bytes={offset}-{end}"}, timeout=60)
                r.raise_for_status()
                if (r.headers.get("Content-Range") != f"bytes {offset}-{end}/{SIZE}"
                        or len(r.content) != end - offset + 1):
                    raise ValueError("Invalid checkpoint byte range")
                return r.content
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    with tmp.open("ab") as f, ThreadPoolExecutor(6) as pool:
        for pos in range(start, SIZE, 12 * chunk):
            offsets = range(pos, min(pos + 12 * chunk, SIZE), chunk)
            for block in pool.map(read, offsets):
                f.write(block)
            print(f"KiT {f.tell() / SIZE:.1%}", flush=True)


def download(name, digest):
    dest = WEIGHTS / name
    if not dest.exists():
        url = f"https://huggingface.co/Lucifer744/KiT_model/resolve/{REVISION}/{WEIGHTS.name}/{name}"
        tmp = dest.with_suffix(".part")
        if dest == CHECKPOINT:
            fetch_checkpoint(url, tmp)
        else:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            tmp.write_bytes(response.content)
        verify(tmp, digest)
        tmp.replace(dest)
    else:
        verify(dest, digest)
    print(f"Verified {dest}", flush=True)


if __name__ == "__main__":
    check_source()
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    download("stats.json", "3c37e1406f8ebc5eccc960cee11b732e684b8c94")
    download("instruments.json", "c59910615932e9adc2e05d04b80915ad4b5924c2")
    download(CHECKPOINT.name, SHA256)
