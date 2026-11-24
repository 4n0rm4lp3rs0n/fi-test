"""Atomic JSONL/JSON writers (write to tmp, fsync, os.replace) and a never-overwrite guard for raw results."""
from __future__ import annotations

import json
import os


def _default(o):
    try:
        import numpy as np
    except ImportError:               # pragma: no cover
        raise TypeError(type(o))
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def write_jsonl_atomic(path, rows, overwrite=False):
    """Raw results are never overwritten unless overwrite=True (resume skips finished cells instead)."""
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(path)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=_default) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json_atomic(path, obj, overwrite=False):
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(path)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_default)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
