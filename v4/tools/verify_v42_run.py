"""Read-only integrity check for a frozen V4.2 run. Python 3.7 compatible."""
from __future__ import print_function

import argparse
import hashlib
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V4 = os.path.join(ROOT, "v4")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_frozen_files():
    manifest = os.path.join(V4, "checkpoints", "FROZEN_HASHES_V4_2.txt")
    problems = []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            expected, rel = line.split(None, 1)
            path = os.path.join(V4, rel)
            if not os.path.isfile(path):
                problems.append("frozen file missing: %s" % rel)
            elif sha256(path) != expected:
                problems.append("frozen file hash mismatch: %s" % rel)
    return problems


def verify_run(exp, records, results_dir=None):
    problems = check_frozen_files()
    config_path = os.path.join(V4, "configs", "v4_2.yaml")
    config_sha = sha256(config_path)
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(exp, "manifest.json"), encoding="utf-8") as f:
        run = json.load(f)

    if cfg.get("version") != "1.0-frozen":
        problems.append("V4.2 config is not frozen")
    if run.get("experiment_id") != "v4_2":
        problems.append("manifest experiment_id is not v4_2")
    if run.get("stage") != "confirmatory":
        problems.append("manifest stage is not confirmatory")
    if run.get("config_version") != "1.0-frozen":
        problems.append("manifest config_version is not 1.0-frozen")
    if run.get("config_sha256") != config_sha:
        problems.append("manifest config_sha256 differs from frozen config")

    expected_seeds = [int(x) for x in cfg["seeds"]["confirmatory"]["values"]]
    actual_seeds = [int(x) for x in run.get("seeds", [])]
    if len(expected_seeds) != 75 or len(set(expected_seeds)) != 75:
        problems.append("frozen confirmatory config does not define 75 unique seeds")
    if actual_seeds != expected_seeds:
        problems.append("manifest seed list differs from frozen confirmatory seed list")

    records = os.path.abspath(records)
    if not os.path.isfile(records):
        problems.append("records file missing: %s" % records)
    else:
        actual_records_sha = sha256(records)
        expected_records_sha = cfg["benchmark"].get("tfrecord_sha256")
        if actual_records_sha != expected_records_sha:
            problems.append("records SHA-256 differs from frozen config")
        if run.get("env", {}).get("records_sha256") != actual_records_sha:
            problems.append("manifest records_sha256 differs from records file")

    cells_dir = os.path.join(exp, "cells")
    if not os.path.isdir(cells_dir):
        problems.append("cells directory missing")
        files = []
    else:
        files = os.listdir(cells_dir)
    errors = sorted(x for x in files if x.endswith(".error.json"))
    successes = sorted(x for x in files if x.endswith(".json") and not x.endswith(".error.json"))
    expected_names = set("seed__%s.json" % s for s in expected_seeds)
    success_names = set(successes)
    if errors:
        problems.append("error cells present: %d" % len(errors))
    if success_names != expected_names:
        problems.append("success cell set differs from frozen seed list (found %d, expected %d)" %
                        (len(success_names), len(expected_names)))
    flags = []
    for name in successes:
        try:
            with open(os.path.join(cells_dir, name), encoding="utf-8") as f:
                cell = json.load(f)
            if cell.get("status") != "ok":
                problems.append("cell status is not ok: %s" % name)
            if cell.get("integrity_flags"):
                flags.append(name)
        except Exception as e:
            problems.append("could not read %s: %r" % (name, e))
    if flags:
        problems.append("cells with integrity flags: %s" % flags[:10])

    if results_dir:
        path = os.path.join(results_dir, "decision.json")
        if not os.path.isfile(path):
            problems.append("analysis decision.json missing")
        else:
            with open(path, encoding="utf-8") as f:
                decision = json.load(f)
            if not decision.get("confirmatory") or decision.get("stage") != "confirmatory":
                problems.append("analysis decision is not marked confirmatory")
            if decision.get("n_seeds") != 75 or decision.get("integrity_problems"):
                problems.append("analysis decision has wrong seed count or integrity problems")

    return problems, {"config_sha256": config_sha, "records_sha256": run.get("env", {}).get("records_sha256"),
                      "n_seeds": len(actual_seeds), "success_cells": len(successes), "error_cells": len(errors),
                      "integrity_flag_cells": len(flags)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True, help="V4.2 run directory")
    parser.add_argument("--records", required=True, help="NAS-Bench-101 TFRecord")
    parser.add_argument("--results-dir", help="Optional V4.2 analysis output directory")
    args = parser.parse_args(argv)
    problems, summary = verify_run(args.exp, args.records, args.results_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    for problem in problems:
        print("FAIL: %s" % problem)
    if problems:
        return 1
    print("PASS: frozen V4.2 run and artifacts are internally consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
