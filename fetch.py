#!/usr/bin/env python3
"""Download every image listed in sources.json into sources/ (existing files are skipped)."""
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sources"
OUT.mkdir(exist_ok=True)

failed = 0
for src in json.loads((ROOT / "sources.json").read_text()):
    dest = OUT / src["file"]
    if dest.exists():
        print(f"skip  {src['file']}")
        continue
    try:
        req = urllib.request.Request(src["url"], headers={"User-Agent": "halftone-generator/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        if data[:2] != b"\xff\xd8":  # an HTML error page served with 200 is not a JPEG
            raise ValueError("response is not a JPEG")
        dest.write_bytes(data)
        print(f"ok    {src['file']}  {len(data) // 1024} KB")
    except Exception as e:
        failed += 1
        print(f"FAIL  {src['file']}: {e}")
    time.sleep(2)  # both hosts answer bursts with 403/429

sys.exit(1 if failed else 0)
