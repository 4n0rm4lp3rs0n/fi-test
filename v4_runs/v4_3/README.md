# V4.3 run directory guide

Only `dev30_fixed/` is the V4.3 development analysis set, and only `confirmatory180/` is the frozen confirmatory set.

Excluded from analysis:
- `smoke1/`: runner/config compatibility check failed before producing a complete arm set.
- `smoke2/`: canonical active mutation incorrectly embedded the output node; every mutation was rejected.
- `smoke3/`: canonical encoding was fixed, but candidate counts were not reserved between slots in one generation and pool size did not yet match D1.
- `dev30_attempt1_excluded/`: partial dev stopped after the same screen accounting defect was detected; `EXCLUSION.md` records the reason.

These folders are preserved as development history and are never included in the V4.3 analyzer inputs.
