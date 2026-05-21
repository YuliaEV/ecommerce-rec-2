#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path
from urllib.parse import urlencode

import requests

YANDEX_DOWNLOAD_API = "https://cloud-api.yandex.net/v1/disk/public/resources/download"


def get_direct_download_url(public_url: str) -> str:
    response = requests.get(f"{YANDEX_DOWNLOAD_API}?{urlencode({'public_key': public_url})}", timeout=30)
    response.raise_for_status()
    href = response.json().get("href")
    if not href:
        raise RuntimeError("Yandex Disk API response does not contain href")
    return href


def stream_download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with output.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def _copy_to_root_if_needed(output_dir: Path, filename: str) -> None:
    target = output_dir / filename
    if target.exists():
        return
    matches = sorted(output_dir.rglob(filename))
    if matches:
        shutil.copyfile(matches[0], target)


def extract_archive(archive_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(output_dir)
    else:
        shutil.unpack_archive(str(archive_path), str(output_dir))

    # Flatten expected files if the archive contains a nested directory.
    _copy_to_root_if_needed(output_dir, "events.csv")
    _copy_to_root_if_needed(output_dir, "category_tree.csv")

    # Some versions of RetailRocket have item_properties_part1/part2. Merge them for convenience.
    property_files = sorted(output_dir.rglob("item_properties*.csv"))
    merged_path = output_dir / "item_properties.csv"
    if len(property_files) == 1 and not merged_path.exists():
        shutil.copyfile(property_files[0], merged_path)
    elif len(property_files) > 1 and not merged_path.exists():
        with merged_path.open("w", encoding="utf-8") as out:
            first = True
            for file in property_files:
                if file.name == "item_properties.csv" and file.parent == output_dir:
                    continue
                with file.open("r", encoding="utf-8") as inp:
                    header = inp.readline()
                    if first:
                        out.write(header)
                        first = False
                    shutil.copyfileobj(inp, out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download public Yandex Disk archive")
    parser.add_argument("--url", default="https://disk.yandex.ru/d/XPthmNk_pqEDaQ")
    parser.add_argument("--output", default="data/raw/archive.zip")
    parser.add_argument("--extract-dir", default="data/raw")
    parser.add_argument("--no-extract", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    direct_url = get_direct_download_url(args.url)
    stream_download(direct_url, output)
    print(f"Downloaded to {output}")
    if not args.no_extract:
        extract_archive(output, Path(args.extract_dir))
        print(f"Extracted to {args.extract_dir}")


if __name__ == "__main__":
    main()
