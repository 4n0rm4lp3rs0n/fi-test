"""Generate and lock 302 cryptographically random 32-bit seeds from OS entropy.

Guarantees:
  - Strictly distinct positive 32-bit integers in [1, 2**31 - 1] via `secrets.randbelow`.
  - Zero overlap with ALL historical V1-V5 seed sets, demo seeds, and Gate 1 dry-run seeds.
  - Disjoint 3-way split:
      * seed_external         (1 seed)   - External demo on NB201 (CIFAR-100, ImageNet16-120)
      * seed_internal_single  (1 seed)   - Internal 1-seed showcase on all 3 tasks
      * seeds_internal_300    (300 seeds) - Internal statistical benchmark on all 3 tasks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set

from numpy.random import SeedSequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MANIFEST_PATH = ROOT / "benchmark_v1_v5" / "configs" / "seed_manifest.json"
DRY_RUN_SEEDS: Set[int] = {888001, 888002}


def collect_historical_seeds() -> Dict[str, Set[int]]:
    """Collect every historical seed set ever used in V1 through V5."""
    groups: Dict[str, Set[int]] = {}

    # V1 / general small integer seeds
    groups["v1_small_0_1000"] = set(range(0, 1001))

    # V2 / V3 SeedSequence sets (addons/exp_runner.py, diag_runner.py, v3_runner.py)
    ss_specs = {
        "v2_pilot": (777, 10),
        "v2_primary": (20260101, 30),
        "v2_dev": (4242, 30),
        "v2_dev_b": (5151, 30),
        "v2_confirm": (31337, 75),
        "v3_diag": (90210, 30),
        "v3_kstudy": (2026102801, 100),
        "v3_kstudy_b": (2026102802, 100),
        "v4_1_debug": (20261115, 5),
        "v4_1_confirmatory": (20261116, 75),
        "v4_2_dev": (20261125, 15),
        "v4_2_confirmatory": (20261126, 75),
        "v4_3_dev": (20261209, 30),
        "v4_3_confirmatory": (20261210, 180),
    }
    for name, (entropy, count) in ss_specs.items():
        groups[name] = {int(x) for x in SeedSequence(entropy).generate_state(count)}

    # V4.4 & Gate01 seeds
    groups["v4_4_sample"] = {20261209}
    groups["gate01_confirmatory"] = set(range(20261215, 20261215 + 180))

    # V5 Pilot, Confirmatory, Walkthrough, and Smoke tests
    groups["v5_pilot"] = set(range(50001, 50021))
    groups["v5_confirmatory"] = set(range(20265001, 20265181))
    groups["v5_demo_and_smoke"] = set(range(99001, 100000))

    # Gate 1 dry-run seeds
    groups["benchmark_dry_run"] = set(DRY_RUN_SEEDS)

    return groups


def all_forbidden_seeds() -> Set[int]:
    """Union of all historical and reserved seeds."""
    forbidden: Set[int] = set()
    for s in collect_historical_seeds().values():
        forbidden |= s
    return forbidden


def generate_os_entropy_seeds(n_total: int = 302) -> List[int]:
    """Draw `n_total` strictly distinct positive 32-bit seeds from OS CSPRNG."""
    forbidden = all_forbidden_seeds()
    chosen: List[int] = []
    chosen_set: Set[int] = set()
    max_val = (1 << 31) - 1  # 2,147,483,647 (fits signed 32-bit & numpy/sklearn random_state)

    while len(chosen) < int(n_total):
        cand = secrets.randbelow(max_val) + 1
        if cand in forbidden or cand in chosen_set:
            continue
        chosen.append(int(cand))
        chosen_set.add(int(cand))
    return chosen


def build_seed_manifest(out_path: Path = DEFAULT_MANIFEST_PATH, overwrite: bool = False) -> Dict[str, object]:
    """Generate and atomically persist the locked 302-seed manifest."""
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            "Seed manifest already exists at %s (pass --overwrite only before any official run)" % out_path
        )

    hist_groups = collect_historical_seeds()
    forbidden = set()
    for g in hist_groups.values():
        forbidden |= g

    seeds = generate_os_entropy_seeds(n_total=302)
    seed_external = seeds[0]
    seed_internal_single = seeds[1]
    seeds_internal_300 = seeds[2:]

    assert len(seeds) == 302
    assert len(set(seeds)) == 302
    assert len(seeds_internal_300) == 300
    assert seed_external not in set(seeds_internal_300) and seed_external != seed_internal_single
    assert seed_internal_single not in set(seeds_internal_300)
    assert len(set(seeds) & forbidden) == 0

    payload_for_hash = json.dumps(
        {
            "seed_external": seed_external,
            "seed_internal_single": seed_internal_single,
            "seeds_internal_300": seeds_internal_300,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    seeds_sha256 = hashlib.sha256(payload_for_hash).hexdigest()

    manifest = {
        "schema_version": "1.0",
        "entropy_source": "os_csprng_secrets.randbelow(2**31 - 1) + 1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_seeds": 302,
        "seed_external": seed_external,
        "seed_internal_single": seed_internal_single,
        "seeds_internal_300": seeds_internal_300,
        "seeds_sha256": seeds_sha256,
        "disjointness_audit": {
            "total_historical_seeds_checked": len(forbidden),
            "historical_groups_checked": sorted(hist_groups.keys()),
            "overlap_count": 0,
            "internal_split_disjoint": True,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    os.replace(str(tmp), str(out_path))
    return manifest


def verify_seed_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> Dict[str, object]:
    """Validate structure, uniqueness, SHA-256, and zero overlap with historical seeds."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    ext = int(manifest["seed_external"])
    int1 = int(manifest["seed_internal_single"])
    int300 = [int(x) for x in manifest["seeds_internal_300"]]
    all_seeds = [ext, int1] + int300

    if len(int300) != 300 or len(all_seeds) != 302:
        raise ValueError("Expected 1 + 1 + 300 = 302 seeds")
    if len(set(all_seeds)) != 302:
        raise ValueError("Duplicate seed detected inside manifest")
    if any(s < 1 or s > (1 << 31) - 1 for s in all_seeds):
        raise ValueError("Seed out of signed 32-bit positive integer range")

    forbidden = all_forbidden_seeds()
    overlap = set(all_seeds) & forbidden
    if overlap:
        raise ValueError("Manifest overlaps %d historical/reserved seeds: %s" % (len(overlap), sorted(overlap)[:5]))

    payload_for_hash = json.dumps(
        {
            "seed_external": ext,
            "seed_internal_single": int1,
            "seeds_internal_300": int300,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    actual_sha = hashlib.sha256(payload_for_hash).hexdigest()
    if actual_sha != manifest.get("seeds_sha256"):
        raise ValueError("Manifest seeds_sha256 mismatch")

    return {
        "status": "PASS",
        "total_seeds": 302,
        "seed_external": ext,
        "seed_internal_single": int1,
        "seeds_sha256": actual_sha,
        "historical_checked": len(forbidden),
        "overlap_count": 0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(DEFAULT_MANIFEST_PATH))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()

    path = Path(args.out)
    if args.verify_only:
        res = verify_seed_manifest(path)
        print("SEED MANIFEST VERIFY:", json.dumps(res, sort_keys=True))
        return

    man = build_seed_manifest(path, overwrite=bool(args.overwrite))
    res = verify_seed_manifest(path)
    print("GENERATED & VERIFIED SEED MANIFEST:", path)
    print(json.dumps(res, sort_keys=True))


if __name__ == "__main__":
    main()
