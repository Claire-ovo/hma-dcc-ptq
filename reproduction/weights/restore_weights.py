#!/usr/bin/env python3
"""Restore archived checkpoint binaries from an existing backup; no downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "weights_manifest.json").read_text(encoding="utf-8"))

def verify(path, rec):
    if not path.is_file() or path.stat().st_size != rec["bytes"]:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest() == rec["sha256"]

def install(stream, rec, check_only):
    fd, name = tempfile.mkstemp(prefix=".restore-", dir=HERE)
    path = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            shutil.copyfileobj(stream, f, 1024 * 1024)
        if not verify(path, rec):
            return False
        if not check_only:
            path.replace(HERE / rec["file"])
        return True
    finally:
        if path.exists():
            path.unlink()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup", type=Path, help="Existing ZIP or directory of original weights")
    parser.add_argument("--check-only", action="store_true", help="Verify backup without restoring")
    args = parser.parse_args()
    src = args.backup
    if not src.exists():
        parser.error(f"Backup does not exist: {src}")
    archive = zipfile.ZipFile(src) if src.is_file() else None
    missing = []
    try:
        for rec in MANIFEST:
            dest = HERE / rec["file"]
            if verify(dest, rec):
                print(f"Verified existing: {dest.name}")
                continue
            found = False
            if archive is not None:
                candidates = [i for i in archive.infolist()
                              if not i.is_dir() and PurePosixPath(i.filename).name == rec["file"]
                              and i.file_size == rec["bytes"]]
                for info in candidates:
                    with archive.open(info) as stream:
                        if install(stream, rec, args.check_only):
                            found = True
                            break
            else:
                for candidate in src.rglob(rec["file"]):
                    if verify(candidate, rec):
                        if not args.check_only:
                            with candidate.open("rb") as stream:
                                found = install(stream, rec, False)
                        else:
                            found = True
                        if found:
                            break
            if found:
                print(f"{'Verified backup' if args.check_only else 'Restored'}: {rec['file']}")
            else:
                missing.append(rec["file"])
                print(f"Missing or checksum mismatch: {rec['file']}")
    finally:
        if archive is not None:
            archive.close()
    if missing:
        raise SystemExit("Not all original weights available: " + ", ".join(missing))

if __name__ == "__main__":
    main()
