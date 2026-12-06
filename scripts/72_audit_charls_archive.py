#!/usr/bin/env python3
"""Audit a CHARLS archive without extracting restricted Wave 6 files."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classify(name: str) -> str:
    if "CHARLS-W6-" in name or "2021/" in name or "2022/" in name or "2023/" in name:
        return "wave6_pending_authorization"
    if name.startswith(("2011/", "2013/", "2015/", "2018/", "2020/")):
        return "wave1_5_existing_authorized"
    return "documentation_or_other"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        default="/Users/yellowich/Desktop/大创/CHARLS.zip",
    )
    parser.add_argument(
        "--output",
        default="output/charls_archive_audit.json",
    )
    parser.add_argument(
        "--wave6-authorized",
        action="store_true",
        help="Mark Wave 6 as formally authorized after approval confirmation.",
    )
    parser.add_argument(
        "--wave6-used",
        action="store_true",
        help="Mark Wave 6 files as used in the local analysis.",
    )
    args = parser.parse_args()
    archive = Path(args.archive)
    if not archive.exists():
        raise SystemExit(f"archive not found: {archive}")

    authorization_key = (
        "wave6_authorized"
        if args.wave6_authorized
        else "wave6_pending_authorization"
    )
    groups: dict[str, list[dict]] = {
        "wave1_5_existing_authorized": [],
        authorization_key: [],
        "documentation_or_other": [],
    }
    with zipfile.ZipFile(archive) as bundle:
        bad = bundle.testzip()
        for info in bundle.infolist():
            group = classify(info.filename)
            if group == "wave6_pending_authorization":
                group = authorization_key
            groups[group].append(
                {
                    "name": info.filename,
                    "size": int(info.file_size),
                    "compressed_size": int(info.compress_size),
                }
            )

    report = {
        "archive": str(archive.resolve()),
        "sha256": sha256(archive),
        "zip_integrity": "ok" if bad is None else f"bad_member:{bad}",
        "wave6_used": bool(args.wave6_used),
        "wave6_status": (
            "authorized" if args.wave6_authorized else "pending_authorization"
        ),
        "groups": {
            name: {
                "count": len(items),
                "bytes": sum(item["size"] for item in items),
                "files": items,
            }
            for name, items in groups.items()
        },
        "policy": (
            "Wave 1-5 are authorized project data. Wave 6 is authorized for "
            "controlled local academic analysis after approval."
            if args.wave6_authorized
            else (
                "Wave 1-5 may be audited as already authorized project data; "
                "Wave 6 is quarantined and must not enter training, validation, "
                "frontend status, reports, or exported datasets before approval."
            )
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "sha256": report["sha256"],
                "zip_integrity": report["zip_integrity"],
                "wave6_used": bool(args.wave6_used),
                "group_counts": {
                    name: value["count"]
                    for name, value in report["groups"].items()
                },
                "output": str(output.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
