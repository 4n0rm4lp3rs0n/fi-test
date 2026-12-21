"""Build the curated V5 Final Clean Closeout Bundle under zips/."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import List
import zipfile

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ZIPS_DIR = ROOT / "zips"
BUNDLE_BASENAME = "V5_FINAL_CLOSEOUT_20261218"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_curated_files(root: Path = ROOT) -> List[Path]:
    """Return sorted relative-to-root curated paths for the V5 closeout bundle."""
    rel_paths = set()

    # 1. v5/ (*.py, v5/configs/*.json, v5/reports/*.md)
    v5_dir = root / "v5"
    for p in v5_dir.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        rel_paths.add(p.relative_to(root))
    for p in (v5_dir / "configs").glob("*.json"):
        rel_paths.add(p.relative_to(root))
    for p in (v5_dir / "reports").glob("*.md"):
        rel_paths.add(p.relative_to(root))

    # 2. V5 docs/
    for name in (
        "V5_PROPOSAL_3_DIRECTIONS.md",
        "V5_ORCHESTRATOR_PROMPT.md",
        "V5_FEASIBILITY_AND_ORCHESTRATION.md",
        "V5_PILOT_EXPLORATORY_REPORT.md",
        "FINAL_V5_REPORT.md",
    ):
        p = root / "docs" / name
        if not p.is_file():
            raise FileNotFoundError("Missing curated doc: %s" % p)
        rel_paths.add(p.relative_to(root))

    # 3. v5_runs/pilot_exploratory/
    pilot_dir = root / "v5_runs" / "pilot_exploratory"
    for name in (
        "pilot_summary.json",
        "pilot_manifest.json",
        "per_seed_metrics.csv",
        "gate1_audit_report.json",
    ):
        p = pilot_dir / name
        if not p.is_file():
            raise FileNotFoundError("Missing pilot file: %s" % p)
        rel_paths.add(p.relative_to(root))
    for p in sorted((pilot_dir / "raw_runs").glob("*.jsonl")):
        rel_paths.add(p.relative_to(root))

    # 4. v5_runs/preregistration_audit_gate2.json
    gate2_audit = root / "v5_runs" / "preregistration_audit_gate2.json"
    if not gate2_audit.is_file():
        raise FileNotFoundError("Missing Gate 2 audit file: %s" % gate2_audit)
    rel_paths.add(gate2_audit.relative_to(root))

    # 5. v5_runs/cache/
    cache_dir = root / "v5_runs" / "cache"
    for name in (
        "nb201_train_times.npz",
        "nb201_train_times_audit.json",
        "nb101_train_times.npz",
        "nb101_report_only_test.npz",
    ):
        p = cache_dir / name
        if not p.is_file():
            raise FileNotFoundError("Missing cache file: %s" % p)
        rel_paths.add(p.relative_to(root))

    # 6. v5_runs/confirmatory/
    conf_dir = root / "v5_runs" / "confirmatory"
    for name in (
        "confirmatory_summary.json",
        "confirmatory_manifest.json",
        "per_seed_metrics.csv",
        "confirmatory_audit_stage5.json",
    ):
        p = conf_dir / name
        if not p.is_file():
            raise FileNotFoundError("Missing confirmatory file: %s" % p)
        rel_paths.add(p.relative_to(root))
    for task in ("nb201_cifar100", "nb201_imagenet16_120", "nb101_cifar10"):
        task_raw = sorted((conf_dir / "raw_runs" / task).glob("seed_*.jsonl"))
        if len(task_raw) != 180:
            raise AssertionError("Expected 180 seed_*.jsonl for %s, got %d" % (task, len(task_raw)))
        for p in task_raw:
            rel_paths.add(p.relative_to(root))

    # Sanity filter: reject forbidden paths/extensions
    sorted_rels = sorted(rel_paths, key=lambda x: x.as_posix())
    for rel in sorted_rels:
        posix = rel.as_posix()
        if "__pycache__" in rel.parts or posix.endswith(".pyc") or "_tmp_conf_" in posix:
            raise AssertionError("Forbidden artifact in curated list: %s" % posix)
        if posix.startswith("datas/") or posix.startswith("v4_runs/"):
            raise AssertionError("Forbidden raw/V4 artifact in curated list: %s" % posix)

    return sorted_rels


def build_closeout_bundle(root: Path = ROOT, zips_dir: Path = DEFAULT_ZIPS_DIR, basename: str = BUNDLE_BASENAME) -> dict:
    """Create zip, manifest JSON, and sha256 txt under zips_dir."""
    os.makedirs(str(zips_dir), exist_ok=True)
    rel_paths = collect_curated_files(root)

    zip_filename = "%s.zip" % basename
    zip_path = zips_dir / zip_filename
    manifest_path = zips_dir / ("%s.manifest.json" % basename)
    sha_path = zips_dir / ("%s.sha256.txt" % basename)

    tmp_zip = zips_dir / ("%s.tmp.zip" % basename)
    entries = []
    with zipfile.ZipFile(str(tmp_zip), mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rel_paths:
            src = root / rel
            arcname = rel.as_posix()
            zf.write(str(src), arcname=arcname)
            entries.append(
                {
                    "path": arcname,
                    "size_bytes": int(src.stat().st_size),
                    "sha256": _sha256_file(src),
                }
            )
    os.replace(str(tmp_zip), str(zip_path))

    zip_size = int(zip_path.stat().st_size)
    zip_sha = _sha256_file(zip_path)

    manifest = {
        "bundle": "V5 Final Clean Closeout (Preregistered 180-Seed Confirmatory + Exploratory Pilot + Stage 0-5 Audits)",
        "created": "2026-12-18",
        "file_count": len(entries),
        "zip_filename": zip_filename,
        "zip_size_bytes": zip_size,
        "zip_sha256": zip_sha,
        "notes": [
            "Includes all V5 source, tests, configs, preregistration lock, reports, Exploratory Pilot (20 seeds), Confirmatory (180 seeds x 8 branches x 3 tasks = 4,320 runs), search-safe train_times caches, report-only test cache, and Gate 1/2/Stage 5 audit reports.",
            "Excludes raw source datasets (datas/), V4/Gate01 artifacts (v4_runs/), temporary directories (_tmp_conf_*), and __pycache__/*.pyc.",
        ],
        "files": entries,
    }

    tmp_manifest = zips_dir / ("%s.manifest.tmp.json" % basename)
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(str(tmp_manifest), str(manifest_path))

    tmp_sha = zips_dir / ("%s.sha256.tmp.txt" % basename)
    tmp_sha.write_text("%s *%s\n" % (zip_sha, zip_filename), encoding="utf-8")
    os.replace(str(tmp_sha), str(sha_path))

    return {
        "zip_path": str(zip_path),
        "manifest_path": str(manifest_path),
        "sha_path": str(sha_path),
        "file_count": len(entries),
        "zip_size_bytes": zip_size,
        "zip_sha256": zip_sha,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zips-dir", default=str(DEFAULT_ZIPS_DIR))
    p.add_argument("--basename", default=BUNDLE_BASENAME)
    args = p.parse_args()
    info = build_closeout_bundle(root=ROOT, zips_dir=Path(args.zips_dir), basename=args.basename)
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
