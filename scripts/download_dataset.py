#!/usr/bin/env python3
"""Fetch / verify the open-source sample images (and masks) used for the real-image demo.

The six bundled samples under data/samples/ (and three real crack masks under data/masks/) are
committed to the repository, resized / re-encoded — see data/ATTRIBUTION.md for sources and
licenses. This helper can verify them offline or re-download the originals from their public URLs:

  python scripts/download_dataset.py --verify      # SHA-256 check of bundled files (offline)
  python scripts/download_dataset.py --samples     # re-download original files into data/raw/samples/
  python scripts/download_dataset.py --verify --samples
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "samples_manifest.json"
RAW_DIR = ROOT / "data" / "raw"
UA = "industrial-segmentation-suite/0.1 (dataset downloader)"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def verify_bundled() -> int:
    manifest = load_manifest()
    failures = 0
    for sample in manifest["samples"]:
        path = ROOT / "data" / "samples" / sample["file"]
        ok = path.exists() and _sha256(path) == sample["sha256"]
        print(f"{'OK' if ok else 'PROBLEM':<8} {sample['file']} ({sample.get('width')}x{sample.get('height')})")
        if not ok:
            failures += 1
        mask_rel = sample.get("mask_file")
        if mask_rel:
            mask_path = ROOT / "data" / mask_rel
            mask_ok = mask_path.exists() and _sha256(mask_path) == sample.get("mask_sha256")
            print(f"{'OK' if mask_ok else 'PROBLEM':<8} {mask_rel}")
            if not mask_ok:
                failures += 1
    print(f"{len(manifest['samples'])} samples checked, {failures} problem(s).")
    return 1 if failures else 0


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"download {url}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())
    print(f"  saved {dest.relative_to(ROOT)} ({dest.stat().st_size} bytes)")


def fetch_samples() -> int:
    manifest = load_manifest()
    out_dir = RAW_DIR / "samples"
    for sample in manifest["samples"]:
        _download(sample["source_url"], out_dir / sample["file"])
        if sample.get("mask_source_url"):
            _download(sample["mask_source_url"], out_dir / sample.get("mask_file", f"{sample['file']}.mask.png"))
    print(f"original files in {out_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true", help="SHA-256 check bundled samples/masks (offline)")
    parser.add_argument("--samples", action="store_true", help="download the original files into data/raw/samples/")
    args = parser.parse_args(argv)
    if not (args.verify or args.samples):
        parser.print_help()
        return 0
    if args.verify and verify_bundled() != 0:
        return 1
    if args.samples:
        fetch_samples()
    return 0


if __name__ == "__main__":
    sys.exit(main())
