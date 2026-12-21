from argparse import ArgumentParser
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .labels import matching_rows, read_bts


def download_image(oid, directory):
    url = (
        f"https://ztf.snad.space/dr23/figure/{oid}"
        f"?title={oid}&min_mjd=50000&max_mjd=60125&format=png"
    )
    with urlopen(url, timeout=30) as response:
        image = response.read()
    if not image.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Expected a PNG for OID {oid}")
    (directory / f"{oid}.png").write_bytes(image)


def main():
    parser = ArgumentParser(description="Download DR23 light curves for matched BTS objects")
    parser.add_argument("oids", type=Path, help="Binary uint64 object IDs")
    parser.add_argument("bts", type=Path, help="BTS CSV with an OID column")
    parser.add_argument("directory", type=Path, help="Output directory for PNGs")
    args = parser.parse_args()
    oids = np.memmap(args.oids, mode="r", dtype=np.uint64)
    args.directory.mkdir(parents=True, exist_ok=True)
    for oid in oids[matching_rows(oids, read_bts(args.bts))]:
        download_image(oid, args.directory)
