"""Search-space genotype operators, deterministic RNG isolation, and D1 pool generation."""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

NB201_OPS: Tuple[str, ...] = (
    "none",
    "skip_connect",
    "nor_conv_1x1",
    "nor_conv_3x3",
    "avg_pool_3x3",
)


def nb201_arch_string(op_ids: Sequence[int]) -> str:
    """Encode six NB201 operation IDs into the canonical architecture string."""
    vals = tuple(int(x) for x in op_ids)
    if len(vals) != 6 or any(x < 0 or x >= 5 for x in vals):
        raise ValueError("NB201 genotype must contain six operation ids in [0, 4]")
    return "|%s~0|+|%s~0|%s~1|+|%s~0|%s~1|%s~2|" % tuple(NB201_OPS[i] for i in vals)


@dataclass(frozen=True)
class Candidate:
    """Resolved candidate in the benchmark search space (no labels attached)."""

    idx: int
    arch_hash: str
    dedup_key: str
    genome: Any


@dataclass(frozen=True)
class PopMember:
    """Individual stored in the GA aging population."""

    idx: int
    arch_hash: str
    dedup_key: str
    genome: Any
    val_obs: float


def init_common(space: Any, seed: int, n_init: int = 10) -> List[Candidate]:
    """Sample `n_init` shared initial unique architectures deterministically from `seed`."""
    ops = SpaceOperators(space)
    rng = random.Random(int(seed))
    indices = rng.sample(range(int(space.n_archs)), int(n_init))
    return [ops.candidate_from_idx(idx) for idx in indices]


def tournament_select(
    pop: Sequence[PopMember],
    tournament_size: int,
    rng: random.Random,
) -> PopMember:
    """Select one parent via k-way tournament on `val_obs`."""
    k = min(int(tournament_size), len(pop))
    contenders = [rng.choice(pop) for _ in range(k)]
    return max(contenders, key=lambda m: m.val_obs)


class SpaceOperators:
    """Benchmark-specific genotype decoding, crossover/mutation, and arch_key caching."""

    def __init__(self, space: Any) -> None:
        self.space = space
        self.benchmark = str(space.benchmark)
        if self.benchmark not in ("nb201", "nb101"):
            raise ValueError(f"Unsupported benchmark: {self.benchmark!r}")

        self._nb101_space = None
        self._nb101_mod = None
        self._v3_ops = None
        self._key_cache: Dict[Tuple[str, Tuple[str, ...]], str] = {}

        if self.benchmark == "nb101":
            from selfmade import nb101 as nb101_mod
            from addons import v3_ops as v3_ops_mod

            self._nb101_mod = nb101_mod
            self._v3_ops = v3_ops_mod
            self._nb101_space = nb101_mod.NASBench101Space()

    def genome_from_idx(self, idx: int) -> Any:
        raw_row = self.space.raw[int(idx)]
        if self.benchmark == "nb201":
            return tuple(int(x) for x in raw_row.reshape(6, 5).argmax(axis=1))
        bits = [str(int(x)) for x in raw_row[:21]]
        parts = []
        pos = 0
        for row in range(1, 7):
            parts.append("".join(bits[pos : pos + row]))
            pos += row
        code = "-".join(parts)
        ops = (
            ["input"]
            + [self._nb101_space.operations[int(x)] for x in raw_row[21:26]]
            + ["output"]
        )
        return self._nb101_mod.GenomeNB101(code, ops)

    def arch_hash(self, genome: Any) -> str:
        if self.benchmark == "nb201":
            return nb201_arch_string(genome)
        cache_key = (genome.code, tuple(genome.operations))
        h = self._key_cache.get(cache_key)
        if h is None:
            h = self._v3_ops.arch_key(self._nb101_space, genome)
            self._key_cache[cache_key] = h
        return h

    def resolve_genome(self, genome: Any) -> Optional[Candidate]:
        try:
            h = self.arch_hash(genome)
        except Exception:
            return None
        idx = self.space.hash_to_idx.get(h)
        if idx is None:
            return None
        dedup_key = str(self.space.dedup_keys[idx])
        return Candidate(idx=int(idx), arch_hash=str(h), dedup_key=dedup_key, genome=genome)

    def candidate_from_idx(self, idx: int) -> Candidate:
        i = int(idx)
        h = str(self.space.hashes[i])
        dedup_key = str(self.space.dedup_keys[i])
        genome = self.genome_from_idx(i)
        return Candidate(idx=i, arch_hash=h, dedup_key=dedup_key, genome=genome)

    def crossover_and_mutate(
        self,
        parent_a: Any,
        parent_b: Any,
        rng: random.Random,
        mutation_rate: float = 0.05,
    ) -> List[Any]:
        rate = float(mutation_rate)
        if self.benchmark == "nb201":
            cut = rng.randint(1, 5)
            out = []
            for child in (parent_a[:cut] + parent_b[cut:], parent_b[:cut] + parent_a[cut:]):
                z = list(child)
                for i in range(6):
                    if rng.random() < rate:
                        z[i] = rng.choice([q for q in range(5) if q != z[i]])
                out.append(tuple(z))
            return out

        # selfmade.nb101 uses module-level global random.*; isolate via sub-seed + getstate/setstate.
        sub_seed = rng.getrandbits(64)
        prev_state = random.getstate()
        try:
            random.seed(sub_seed)
            c1, c2 = self._nb101_space.vanilla_crossover(parent_a, parent_b)
            if c1 is None:
                return []
            return [
                self._nb101_space.vanilla_mutation(c1, self._nb101_space.operations, chance=rate),
                self._nb101_space.vanilla_mutation(c2, self._nb101_space.operations, chance=rate),
            ]
        finally:
            random.setstate(prev_state)

    def generate_vanilla_batch(
        self,
        pop: Sequence[PopMember],
        batch_size: int,
        rng: random.Random,
        tournament_size: int = 3,
        mutation_rate: float = 0.05,
        max_attempts: int = 200,
    ) -> List[Candidate]:
        """Generate `batch_size` valid offspring without deduplication."""
        out: List[Candidate] = []
        attempts = 0
        while len(out) < int(batch_size) and attempts < int(max_attempts):
            attempts += 1
            pa = tournament_select(pop, tournament_size, rng)
            pb = tournament_select(pop, tournament_size, rng)
            for child_g in self.crossover_and_mutate(pa.genome, pb.genome, rng, mutation_rate):
                cand = self.resolve_genome(child_g)
                if cand is not None:
                    out.append(cand)
                    if len(out) >= int(batch_size):
                        break
        while len(out) < int(batch_size):
            out.append(self.candidate_from_idx(rng.randrange(int(self.space.n_archs))))
        return out

    def generate_d1_pool(
        self,
        pop: Sequence[PopMember],
        archive_dedup_keys: Set[str],
        pool_size: int,
        rng: random.Random,
        tournament_size: int = 3,
        mutation_rate: float = 0.05,
        max_attempts: int = 250,
    ) -> List[Candidate]:
        """Generate up to `pool_size` unique valid offspring unseen in `archive_dedup_keys`."""
        pool: List[Candidate] = []
        seen_pool: Set[str] = set()
        attempts = 0
        target_m = int(pool_size)

        while len(pool) < target_m and attempts < int(max_attempts):
            attempts += 1
            pa = tournament_select(pop, tournament_size, rng)
            pb = tournament_select(pop, tournament_size, rng)
            for child_g in self.crossover_and_mutate(pa.genome, pb.genome, rng, mutation_rate):
                cand = self.resolve_genome(child_g)
                if cand is None:
                    continue
                if cand.dedup_key in archive_dedup_keys or cand.dedup_key in seen_pool:
                    continue
                seen_pool.add(cand.dedup_key)
                pool.append(cand)
                if len(pool) >= target_m:
                    break

        # Rare fallback if crossover/mutation cannot fill at least 1 unseen candidate.
        if not pool:
            for _ in range(500):
                cand = self.candidate_from_idx(rng.randrange(int(self.space.n_archs)))
                if cand.dedup_key not in archive_dedup_keys and cand.dedup_key not in seen_pool:
                    seen_pool.add(cand.dedup_key)
                    pool.append(cand)
                    if len(pool) >= min(2, target_m):
                        break
        return pool
