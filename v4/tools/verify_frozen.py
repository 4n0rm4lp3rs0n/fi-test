"""Verify that the files frozen for V4.1 are byte-identical to the 2026-11-19 freeze.

  python v4/tools/verify_frozen.py            (run from the repository root, before AND after copying a new v4 delivery)

Reads v4/checkpoints/FROZEN_HASHES.txt. Exit code 0 = all identical. If a file only differs by line endings (git autocrlf
CRLF) it is reported separately: the content is unchanged but the hash recorded in a manifest would differ.
"""
import hashlib
import sys
from pathlib import Path

V4 = Path(__file__).resolve().parents[1]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    bad, crlf, n = [], [], 0
    for line in (V4 / "checkpoints" / "FROZEN_HASHES.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        h, rel = line.split(None, 1)
        n += 1
        p = V4 / rel.strip()
        if not p.exists():
            bad.append((rel, "MISSING")); continue
        raw = p.read_bytes()
        if sha(raw) == h:
            continue
        if sha(raw.replace(b"\r\n", b"\n")) == h:
            crlf.append(rel)
        else:
            bad.append((rel, "CONTENT CHANGED"))
    print("checked %d frozen files" % n)
    for rel, why in bad:
        print("  !! %-40s %s" % (rel, why))
    for rel in crlf:
        print("  ~  %-40s identical except CRLF line endings" % rel)
    print("RESULT:", "ALL IDENTICAL" if not bad and not crlf else ("CONTENT PROBLEM" if bad else "OK (line endings differ only)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
