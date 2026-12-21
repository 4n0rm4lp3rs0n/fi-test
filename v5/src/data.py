"""Data loaders, deterministic CRN observation, and isolated report-only test access for V5."""
from dataclasses import dataclass
import csv
import hashlib
import math
import os
from pathlib import Path
import struct
from typing import Dict, Optional, Tuple

import numpy as np

from v5.src.features_v5 import (
    NB101_INVARIANT_NAMES,
    NB201_STRUCTURAL_NAMES,
    nb101_slice_invariant,
    nb201_structural_active_from_arch,
)

ROOT = Path(__file__).resolve().parents[2]
GATE01_DIR = ROOT / "v4_runs" / "gate01"
EDA_NB201_CSV = ROOT / "eda_results" / "nb201_full_accuracy_by_arch.csv"
NB101_TFRECORD = ROOT / "datas" / "nasbench_full.tfrecord"
DEFAULT_CACHE_DIR = ROOT / "v5_runs" / "cache"

TASK_SPECS = {
    "nb201_cifar100": {
        "benchmark": "nb201",
        "dataset": "cifar100",
        "low_dir": "nb201_cifar100_12",
        "high_dir": "nb201_cifar100_200",
        "e_low": 12,
        "e_high": 200,
    },
    "nb201_imagenet16_120": {
        "benchmark": "nb201",
        "dataset": "ImageNet16-120",
        "low_dir": "nb201_imagenet16_120_12",
        "high_dir": "nb201_imagenet16_120_200",
        "e_low": 12,
        "e_high": 200,
    },
    "nb101_cifar10": {
        "benchmark": "nb101",
        "dataset": "cifar10",
        "low_dir": "nb101_cifar10_36",
        "high_dir": "nb101_cifar10_108",
        "e_low": 36,
        "e_high": 108,
    },
}


def sha256_u32(key: str) -> int:
    """Deterministic unsigned 32-bit hash from an ASCII key."""
    digest = hashlib.sha256(key.encode("ascii")).digest()
    return struct.unpack(">I", digest[:4])[0]


def _load_npz_arrays(path: Path) -> Dict[str, np.ndarray]:
    """Materialize every array from an .npz archive once into RAM and close."""
    with np.load(str(path), allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class SearchSpaceData:
    """Search-safe benchmark container (strictly holds validation & timing only)."""

    task_id: str
    benchmark: str
    e_low: int
    e_high: int
    n_archs: int
    hashes: np.ndarray
    hash_to_idx: Dict[str, int]
    dedup_keys: Tuple[str, ...]
    raw: np.ndarray
    struct: np.ndarray
    raw_names: Tuple[str, ...]
    struct_names: Tuple[str, ...]
    val_true_low: np.ndarray
    val_true_high: np.ndarray
    val_trials_low: np.ndarray
    val_trials_high: np.ndarray
    train_time_low: Optional[np.ndarray]
    train_time_high: Optional[np.ndarray]

    def index_of(self, arch_hash: str) -> int:
        return self.hash_to_idx[arch_hash]

    def val_true(self, idx: int, fidelity: str) -> float:
        if fidelity == "low":
            return float(self.val_true_low[idx])
        if fidelity == "high":
            return float(self.val_true_high[idx])
        raise ValueError("fidelity must be 'low' or 'high', got %r" % (fidelity,))

    def observe(
        self, idx: int, fidelity: str, seed: int, visit_idx: int = 0
    ) -> Tuple[float, Optional[float]]:
        """Return deterministic hash-keyed (val_obs, train_time_obs) for one trial."""
        if fidelity == "low":
            trials_arr = self.val_trials_low
            times_arr = self.train_time_low
        elif fidelity == "high":
            trials_arr = self.val_trials_high
            times_arr = self.train_time_high
        else:
            raise ValueError("fidelity must be 'low' or 'high', got %r" % (fidelity,))

        row = trials_arr[idx]
        n_cols = row.shape[0]
        valid_cols = [j for j in range(n_cols) if math.isfinite(float(row[j]))]
        if not valid_cols:
            raise ValueError("No valid trials at idx=%d fidelity=%s" % (idx, fidelity))

        arch_key = self.dedup_keys[idx]
        trial_pos = sha256_u32("%d|%s|%s|%d" % (int(seed), arch_key, fidelity, int(visit_idx))) % len(valid_cols)
        col = valid_cols[trial_pos]
        val_obs = float(row[col])
        time_obs = float(times_arr[idx, col]) if times_arr is not None else None
        return val_obs, time_obs


def _build_nb101_caches_from_tfrecord(
    tfrecord_path: Path,
    train_times_path: Path,
    report_test_path: Path,
    hashes: np.ndarray,
    val_trials_36: np.ndarray,
    val_trials_108: np.ndarray,
) -> None:
    """Single streaming pass (~51s) over nasbench_full.tfrecord for epochs {36, 108}."""
    import base64
    import json
    import tensorflow as tf
    from nasbench.lib import model_metrics_pb2

    if not tfrecord_path.exists():
        raise FileNotFoundError("Missing NB101 TFRecord: %s" % tfrecord_path)

    n_archs = len(hashes)
    h2i = {str(h): i for i, h in enumerate(hashes)}
    val36 = np.full((n_archs, 3), np.nan, dtype=np.float32)
    val108 = np.full((n_archs, 3), np.nan, dtype=np.float32)
    tt36 = np.full((n_archs, 3), np.nan, dtype=np.float32)
    tt108 = np.full((n_archs, 3), np.nan, dtype=np.float32)
    te36 = np.full((n_archs, 3), np.nan, dtype=np.float32)
    te108 = np.full((n_archs, 3), np.nan, dtype=np.float32)
    cnt36 = np.zeros(n_archs, dtype=np.int8)
    cnt108 = np.zeros(n_archs, dtype=np.int8)

    for serialized in tf.python_io.tf_record_iterator(str(tfrecord_path)):
        h, epoch, _, _, raw_metrics = json.loads(serialized.decode("utf-8"))
        epoch = int(epoch)
        if epoch not in (36, 108):
            continue
        idx = h2i.get(h)
        if idx is None:
            continue
        metrics = model_metrics_pb2.ModelMetrics.FromString(base64.b64decode(raw_metrics))
        ed2 = metrics.evaluation_data[2]
        v_acc = float(ed2.validation_accuracy)
        t_acc = float(ed2.test_accuracy)
        tr_t = float(ed2.training_time)
        if epoch == 36:
            c = int(cnt36[idx])
            if c >= 3:
                raise ValueError("Unexpected >3 trials at 36e for %s" % h)
            val36[idx, c] = v_acc
            tt36[idx, c] = tr_t
            te36[idx, c] = t_acc
            cnt36[idx] = c + 1
        else:
            c = int(cnt108[idx])
            if c >= 3:
                raise ValueError("Unexpected >3 trials at 108e for %s" % h)
            val108[idx, c] = v_acc
            tt108[idx, c] = tr_t
            te108[idx, c] = t_acc
            cnt108[idx] = c + 1

    if not np.all(cnt36 == 3) or not np.all(cnt108 == 3):
        raise ValueError("Incomplete 3-trial NB101 TFRecord extraction")
    if float(np.max(np.abs(val36 - val_trials_36))) > 1e-6:
        raise AssertionError("NB101 36e trial mismatch against features.npz")
    if float(np.max(np.abs(val108 - val_trials_108))) > 1e-6:
        raise AssertionError("NB101 108e trial mismatch against features.npz")

    os.makedirs(str(train_times_path.parent), exist_ok=True)
    os.makedirs(str(report_test_path.parent), exist_ok=True)

    tmp_tt = train_times_path.with_name(train_times_path.name + ".tmp.npz")
    np.savez_compressed(
        str(tmp_tt),
        hashes=hashes,
        train_time_36_trials=tt36,
        train_time_108_trials=tt108,
    )
    os.replace(str(tmp_tt), str(train_times_path))

    tmp_te = report_test_path.with_name(report_test_path.name + ".tmp.npz")
    np.savez_compressed(
        str(tmp_te),
        hashes=hashes,
        test_36_mean=np.mean(te36.astype(np.float64), axis=1),
        test_108_mean=np.mean(te108.astype(np.float64), axis=1),
        test_108_trials=te108,
    )
    os.replace(str(tmp_te), str(report_test_path))


def build_or_load_nb101_aux_cache(
    cache_dir: Optional[Path] = None,
    gate01_dir: Optional[Path] = None,
    tfrecord_path: Optional[Path] = None,
) -> Path:
    """Ensure search-safe NB101 train_times cache exists and return its path."""
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    gdir = Path(gate01_dir) if gate01_dir is not None else GATE01_DIR
    tfr = Path(tfrecord_path) if tfrecord_path is not None else NB101_TFRECORD
    tt_path = cdir / "nb101_train_times.npz"
    te_path = cdir / "nb101_report_only_test.npz"
    if tt_path.exists() and te_path.exists():
        return tt_path

    low = _load_npz_arrays(gdir / "nb101_cifar10_36" / "features.npz")
    high = _load_npz_arrays(gdir / "nb101_cifar10_108" / "features.npz")
    if not np.array_equal(low["hashes"], high["hashes"]):
        raise ValueError("NB101 36e and 108e hash arrays are misaligned")
    _build_nb101_caches_from_tfrecord(
        tfr, tt_path, te_path, low["hashes"], low["target_trials"], high["target_trials"]
    )
    return tt_path


def load_search_space(
    task_id: str,
    gate01_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    require_train_times: bool = False,
) -> SearchSpaceData:
    """Load a clean, search-safe SearchSpaceData instance (never loads test labels)."""
    if task_id not in TASK_SPECS:
        raise ValueError("Unknown task_id %r; expected one of %s" % (task_id, sorted(TASK_SPECS)))
    spec = TASK_SPECS[task_id]
    gdir = Path(gate01_dir) if gate01_dir is not None else GATE01_DIR
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR

    low = _load_npz_arrays(gdir / spec["low_dir"] / "features.npz")
    high = _load_npz_arrays(gdir / spec["high_dir"] / "features.npz")

    if not np.array_equal(low["hashes"], high["hashes"]):
        raise ValueError("Low and High archive hashes do not match in order for %s" % task_id)

    hashes = low["hashes"]
    n_archs = len(hashes)
    dedup_keys = tuple(str(h) for h in hashes.tolist())
    hash_to_idx = {h: i for i, h in enumerate(dedup_keys)}

    raw = low["raw"].astype(np.int16, copy=False)
    raw_names = tuple(str(x) for x in low["raw_names"].tolist())

    val_true_low = low["target"].astype(np.float32, copy=False)
    val_true_high = high["target"].astype(np.float32, copy=False)
    val_trials_low = low["target_trials"].astype(np.float32, copy=False)
    val_trials_high = high["target_trials"].astype(np.float32, copy=False)

    if np.isnan(val_true_low).any() or np.isnan(val_true_high).any():
        raise ValueError("NaN detected in target for %s" % task_id)
    if np.any(val_true_low <= 0.0) or np.any(val_true_low > 1.0):
        raise ValueError("Out-of-range val_true_low for %s" % task_id)
    if np.any(val_true_high <= 0.0) or np.any(val_true_high > 1.0):
        raise ValueError("Out-of-range val_true_high for %s" % task_id)

    if spec["benchmark"] == "nb201":
        struct_mat = np.array(
            [nb201_structural_active_from_arch(h) for h in dedup_keys],
            dtype=np.float32,
        )
        struct_names = NB201_STRUCTURAL_NAMES
        tt_path = cdir / "nb201_train_times.npz"
        if tt_path.exists():
            tt_data = _load_npz_arrays(tt_path)
            if not np.array_equal(tt_data["hashes"], hashes):
                raise ValueError("NB201 train_times cache hash mismatch for %s" % task_id)
            ds_prefix = "cifar100" if spec["dataset"] == "cifar100" else "imagenet16_120"
            tt_low = tt_data["%s_%d_trials" % (ds_prefix, spec["e_low"])].astype(np.float32, copy=False)
            tt_high = tt_data["%s_%d_trials" % (ds_prefix, spec["e_high"])].astype(np.float32, copy=False)
            if not np.array_equal(np.isnan(tt_low), np.isnan(val_trials_low)):
                raise ValueError("NB201 train_time_low NaN mask mismatch for %s" % task_id)
            if not np.array_equal(np.isnan(tt_high), np.isnan(val_trials_high)):
                raise ValueError("NB201 train_time_high NaN mask mismatch for %s" % task_id)
            if not np.all(tt_low[np.isfinite(tt_low)] > 0.0) or not np.all(tt_high[np.isfinite(tt_high)] > 0.0):
                raise ValueError("Non-positive NB201 train_times detected for %s" % task_id)
            train_time_low = _freeze_array(tt_low)
            train_time_high = _freeze_array(tt_high)
        elif require_train_times:
            raise FileNotFoundError("Missing NB201 train_times cache: %s" % tt_path)
        else:
            train_time_low = None
            train_time_high = None
    else:
        struct_mat = nb101_slice_invariant(low["structural"])
        struct_names = NB101_INVARIANT_NAMES
        tt_path = build_or_load_nb101_aux_cache(cache_dir=cdir, gate01_dir=gdir)
        tt_data = _load_npz_arrays(tt_path)
        if not np.array_equal(tt_data["hashes"], hashes):
            raise ValueError("NB101 train_times cache hash mismatch")
        train_time_low = _freeze_array(tt_data["train_time_36_trials"].astype(np.float32, copy=False))
        train_time_high = _freeze_array(tt_data["train_time_108_trials"].astype(np.float32, copy=False))

    return SearchSpaceData(
        task_id=task_id,
        benchmark=spec["benchmark"],
        e_low=int(spec["e_low"]),
        e_high=int(spec["e_high"]),
        n_archs=n_archs,
        hashes=_freeze_array(hashes),
        hash_to_idx=hash_to_idx,
        dedup_keys=dedup_keys,
        raw=_freeze_array(raw),
        struct=_freeze_array(struct_mat),
        raw_names=raw_names,
        struct_names=struct_names,
        val_true_low=_freeze_array(val_true_low),
        val_true_high=_freeze_array(val_true_high),
        val_trials_low=_freeze_array(val_trials_low),
        val_trials_high=_freeze_array(val_trials_high),
        train_time_low=train_time_low,
        train_time_high=train_time_high,
    )


# ---------------------------------------------------------------------------
# Strictly separated report-only test accuracy loader (never used in search).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportOnlyTestData:
    """Isolated post-search test accuracy lookup container."""

    task_id: str
    hashes: np.ndarray
    hash_to_idx: Dict[str, int]
    ori_test: np.ndarray
    x_test: Optional[np.ndarray]

    def get(self, arch_hash: str) -> Dict[str, Optional[float]]:
        idx = self.hash_to_idx[arch_hash]
        return {
            "ori_test": float(self.ori_test[idx]),
            "x_test": float(self.x_test[idx]) if self.x_test is not None else None,
        }


def load_report_only_test(
    task_id: str,
    gate01_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    nb201_csv_path: Optional[Path] = None,
) -> ReportOnlyTestData:
    """Load report-only final test accuracies aligned to task hashes."""
    if task_id not in TASK_SPECS:
        raise ValueError("Unknown task_id %r" % (task_id,))
    spec = TASK_SPECS[task_id]
    gdir = Path(gate01_dir) if gate01_dir is not None else GATE01_DIR
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR

    high_meta = _load_npz_arrays(gdir / spec["high_dir"] / "features.npz")
    hashes = high_meta["hashes"]
    h_list = [str(h) for h in hashes.tolist()]
    hash_to_idx = {h: i for i, h in enumerate(h_list)}

    if spec["benchmark"] == "nb201":
        csv_path = Path(nb201_csv_path) if nb201_csv_path is not None else EDA_NB201_CSV
        dataset = spec["dataset"]
        ori_map = {}
        x_map = {}
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["hp"] != "200" or row["dataset"] != dataset:
                    continue
                if row["split"] == "ori-test":
                    ori_map[row["architecture"]] = float(row["mean_accuracy_percent"]) / 100.0
                elif row["split"] == "x-test":
                    x_map[row["architecture"]] = float(row["mean_accuracy_percent"]) / 100.0
        if set(ori_map.keys()) != set(h_list) or set(x_map.keys()) != set(h_list):
            raise ValueError("NB201 report-only test CSV hash mismatch for %s" % task_id)
        ori_arr = np.array([ori_map[h] for h in h_list], dtype=np.float64)
        x_arr = np.array([x_map[h] for h in h_list], dtype=np.float64)
        return ReportOnlyTestData(
            task_id=task_id,
            hashes=_freeze_array(hashes),
            hash_to_idx=hash_to_idx,
            ori_test=_freeze_array(ori_arr),
            x_test=_freeze_array(x_arr),
        )

    build_or_load_nb101_aux_cache(cache_dir=cdir, gate01_dir=gdir)
    te_data = _load_npz_arrays(cdir / "nb101_report_only_test.npz")
    if not np.array_equal(te_data["hashes"], hashes):
        raise ValueError("NB101 report-only test cache hash mismatch")
    ori_arr = te_data["test_108_mean"].astype(np.float64, copy=False)
    return ReportOnlyTestData(
        task_id=task_id,
        hashes=_freeze_array(hashes),
        hash_to_idx=hash_to_idx,
        ori_test=_freeze_array(ori_arr),
        x_test=None,
    )
