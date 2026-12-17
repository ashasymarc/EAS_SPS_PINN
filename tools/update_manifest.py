#!/usr/bin/env python3
"""Regenerate MANIFEST_SHA256.csv for tracked project files.

Run from the repository root: python tools/update_manifest.py
The manifest does not hash itself.
"""
from __future__ import annotations
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST_SHA256.csv"
EXCLUDED_DIRS = {".git", ".venv", "venv", "__pycache__"}

rows = []
for path in sorted(ROOT.rglob("*")):
    if not path.is_file() or path == MANIFEST:
        continue
    rel = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIRS for part in rel.parts):
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows.append((rel.as_posix(), digest, path.stat().st_size))

with MANIFEST.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["path", "sha256", "size_bytes"])
    writer.writerows(rows)

print(f"Updated {MANIFEST.name}: {len(rows)} files hashed.")
