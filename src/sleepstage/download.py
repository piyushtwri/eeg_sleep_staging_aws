"""Download the Sleep Cassette (SC) part of Sleep-EDF Expanded.

Files come from PhysioNet's open-data mirror on S3, which serves the same
files as https://physionet.org/content/sleep-edfx/1.0.0/.
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .config import MIRROR_PREFIX, MIRROR_URL, RAW_DIR

_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_files(session: requests.Session) -> list[tuple[str, int]]:
    """Return (key, size) for every EDF file under the SC prefix."""
    files: list[tuple[str, int]] = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": MIRROR_PREFIX}
        if token:
            params["continuation-token"] = token
        resp = session.get(MIRROR_URL + "/", params=params, timeout=60)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for item in root.findall("s3:Contents", _NS):
            key = item.findtext("s3:Key", namespaces=_NS)
            size = int(item.findtext("s3:Size", namespaces=_NS))
            if key.endswith(".edf"):
                files.append((key, size))
        if root.findtext("s3:IsTruncated", namespaces=_NS) != "true":
            return files
        token = root.findtext("s3:NextContinuationToken", namespaces=_NS)


def _fetch(session: requests.Session, key: str, size: int, out_dir: Path) -> str:
    dest = out_dir / Path(key).name
    if dest.exists() and dest.stat().st_size == size:
        return "skipped"
    tmp = dest.with_suffix(".part")
    with session.get(f"{MIRROR_URL}/{key}", stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            fh.writelines(resp.iter_content(chunk_size=1 << 20))
    tmp.replace(dest)
    return "downloaded"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RAW_DIR)
    parser.add_argument("--limit", type=int, default=None,
                        help="only fetch the first N recordings (for quick tests)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    files = list_files(session)
    if args.limit:
        psg = sorted(k for k, _ in files if k.endswith("-PSG.edf"))[: args.limit]
        keep = {p[:-len("0-PSG.edf")] for p in psg}  # e.g. .../SC4001E
        files = [(k, s) for k, s in files if any(k.startswith(p) for p in keep)]
    total_gb = sum(s for _, s in files) / 1e9
    print(f"{len(files)} files, {total_gb:.2f} GB -> {args.out}")
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda f: _fetch(session, *f, args.out), files))
    print({r: results.count(r) for r in set(results)})


if __name__ == "__main__":
    main()
