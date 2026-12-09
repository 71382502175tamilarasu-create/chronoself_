"""Dataset download instructions and public mirror fetcher for ChronoSelf.

Supports verified public datasets:
  - CASAS Smart Home (Aruba / Milan / Cairo) - CC BY 4.0
  - ExtraSensory (UCSD) - Free academic/public license with citation
  - StudentLife (Dartmouth) - Academic/non-commercial license (sensing/ only)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request
import zipfile


DATASET_SOURCES: dict[str, dict[str, str]] = {
    "casas": {
        "url": "https://zenodo.org/api/records/17180309/files/new_labeled_data.zip/content",
        "filename": "new_labeled_data.zip",
        "license": "CC BY 4.0 (WSU CASAS via Zenodo 17180309)",
        "citation": "Cook et al., IEEE Computer 2013 (doi:10.1109/MC.2012.328)",
        "notes": "Contains Aruba, Cairo, Milan, and Tulum smart-home activity logs.",
    },
    "extrasensory": {
        "url": "http://extrasensory.ucsd.edu/data/primary_data_files/ExtraSensory.per_uuid_features_labels.zip",
        "filename": "ExtraSensory.per_uuid_features_labels.zip",
        "license": "Free public research/academic license (UCSD)",
        "citation": "Vaizman et al., IEEE Pervasive Computing",
        "notes": "Contains per-UUID CSVs with ~225 sensor features and 51 binary labels.",
    },
    "studentlife": {
        "url": "https://studentlife.cs.dartmouth.edu/dataset/dataset.tar.bz2",
        "filename": "dataset.tar.bz2",
        "license": "Dartmouth Academic / Non-Commercial License",
        "citation": "Wang et al., UbiComp 2014",
        "notes": "ChronoSelf reads ONLY sensing/ tables and excludes survey/ mental-health scales.",
    },
}


def download_and_extract(dataset_key: str, out_dir: Path) -> Path:
    info = DATASET_SOURCES[dataset_key]
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = info["filename"]
    archive_path = out_dir / filename
    print(f"Downloading {dataset_key} ({info['license']}) from {info['url']}...")
    req = urllib.request.Request(info["url"], headers={"User-Agent": "ChronoSelf/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, archive_path.open("wb") as out_f:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out_f.write(chunk)
    if filename.endswith(".zip"):
        target = out_dir / dataset_key
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target)
        print(f"Extracted to {target}")
        return target
    print(f"Saved archive to {archive_path} (extract tar.bz2 before loading sensing/).")
    return archive_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or download public datasets for ChronoSelf.")
    parser.add_argument("--list", action="store_true", help="List dataset URLs, licenses, and citations")
    parser.add_argument("--download", choices=sorted(DATASET_SOURCES.keys()), default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    if args.list or args.download is None:
        for k, meta in DATASET_SOURCES.items():
            print(f"[{k}]")
            print(f"  URL:      {meta['url']}")
            print(f"  License:  {meta['license']}")
            print(f"  Citation: {meta['citation']}")
            print(f"  Notes:    {meta['notes']}\n")
        if args.download is None:
            return

    download_and_extract(args.download, args.out_dir)


if __name__ == "__main__":
    main()
