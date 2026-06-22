"""
Unified data loader for NASA IMS and PHM 2012 bearing datasets.

Output schema (per record):
    dataset, bearing_id, timestamp, signal, sampling_frequency

Supports heterogeneous folder layouts from Kaggle mirrors and local paths.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import NASA_IMS_FS, PHM2012_FS


@dataclass
class BearingRecord:
    dataset: str
    bearing_id: str
    timestamp: int
    signal: np.ndarray
    sampling_frequency: float
    channel: str = "combined"


@dataclass
class BearingMetadata:
    dataset: str
    bearing_id: str
    n_samples: int
    sampling_frequency: float
    channels: List[str] = field(default_factory=list)
    source_paths: List[str] = field(default_factory=list)


def _read_numeric_file(path: Path) -> np.ndarray:
    """Load vibration data from .txt, .csv, or .npy."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path).astype(np.float64).ravel()
    if suffix in (".csv", ".txt"):
        try:
            arr = np.loadtxt(path, delimiter=",", dtype=np.float64)
        except ValueError:
            arr = np.loadtxt(path, dtype=np.float64)
        if arr.ndim == 2:
            # Multi-channel: RMS combine (typical for single HI stream)
            if arr.shape[1] >= 2:
                return np.sqrt(np.mean(arr ** 2, axis=1))
            return arr[:, 0]
        return arr.ravel()
    raise ValueError(f"Unsupported file format: {path}")


def _sort_key(path: Path) -> Tuple:
    nums = [int(x) for x in re.findall(r"\d+", path.stem)]
    return tuple(nums) if nums else (path.stem,)


class BearingDataLoader:
    """Detect and load bearing vibration files into unified records."""

    NASA_PATTERNS = ("ims", "nasa", "bearing")
    PHM_PATTERNS = ("phm", "pronostia", "learning", "full_test", "test")

    def __init__(self, data_root: Path):
        self.data_root = Path(data_root)

    def discover_datasets(self) -> Dict[str, List[Path]]:
        """Scan data_root for NASA IMS and PHM 2012 bearing folders."""
        found: Dict[str, List[Path]] = {"NASA_IMS": [], "PHM2012": []}
        if not self.data_root.exists():
            return found

        for p in self.data_root.rglob("*"):
            if not p.is_dir():
                continue
            name = p.as_posix().lower()
            if any(k in name for k in self.NASA_PATTERNS) and "bearing" in name:
                found["NASA_IMS"].append(p)
            elif any(k in name for k in self.PHM_PATTERNS):
                found["PHM2012"].append(p)

        # Also check direct subfolders
        for child in self.data_root.iterdir():
            if not child.is_dir():
                continue
            low = child.name.lower()
            if "ims" in low or "nasa" in low:
                found["NASA_IMS"].append(child)
            if "phm" in low or "pronostia" in low:
                found["PHM2012"].append(child)

        return found

    def load_nasa_ims(self, root: Optional[Path] = None) -> Tuple[pd.DataFrame, List[BearingMetadata]]:
        """
        Load NASA IMS dataset.

        Typical structure:
            IMS/{1,2,3}/BearingX/*.txt  or  Bearing1/*.txt
        """
        root = root or self.data_root
        records: List[dict] = []
        metadata: List[BearingMetadata] = []

        candidates = list(root.rglob("*.txt")) + list(root.rglob("*.csv"))
        bearing_groups: Dict[str, List[Path]] = {}

        for f in candidates:
            parts = [p.lower() for p in f.parts]
            bid = self._infer_nasa_bearing_id(f, parts)
            bearing_groups.setdefault(bid, []).append(f)

        for bid, files in sorted(bearing_groups.items()):
            files = sorted(files, key=_sort_key)
            paths_used = [str(f) for f in files]
            for t, fpath in enumerate(files):
                try:
                    sig = _read_numeric_file(fpath)
                except Exception:
                    continue
                records.append(
                    {
                        "dataset": "NASA_IMS",
                        "bearing_id": bid,
                        "timestamp": t,
                        "signal": sig,
                        "sampling_frequency": NASA_IMS_FS,
                    }
                )
            if files:
                metadata.append(
                    BearingMetadata(
                        dataset="NASA_IMS",
                        bearing_id=bid,
                        n_samples=len(files),
                        sampling_frequency=NASA_IMS_FS,
                        source_paths=paths_used,
                    )
                )

        return self._to_dataframe(records), metadata

    def load_phm2012(self, root: Optional[Path] = None) -> Tuple[pd.DataFrame, List[BearingMetadata]]:
        """
        Load PHM 2012 training bearings (paper uses training set with EOL).

        Typical: Learning_set/BearingX_*.csv or similar.
        """
        root = root or self.data_root
        records: List[dict] = []
        metadata: List[BearingMetadata] = []

        candidates = list(root.rglob("*.csv")) + list(root.rglob("*.txt"))
        bearing_groups: Dict[str, List[Path]] = {}

        for f in candidates:
            if "full_test" in f.as_posix().lower() and "learning" not in f.as_posix().lower():
                continue  # paper uses training bearings with EOL
            bid = self._infer_phm_bearing_id(f)
            bearing_groups.setdefault(bid, []).append(f)

        for bid, files in sorted(bearing_groups.items()):
            files = sorted(files, key=_sort_key)
            paths_used = [str(f) for f in files]
            for t, fpath in enumerate(files):
                try:
                    sig = _read_numeric_file(fpath)
                except Exception:
                    continue
                records.append(
                    {
                        "dataset": "PHM2012",
                        "bearing_id": bid,
                        "timestamp": t,
                        "signal": sig,
                        "sampling_frequency": PHM2012_FS,
                    }
                )
            if files:
                metadata.append(
                    BearingMetadata(
                        dataset="PHM2012",
                        bearing_id=bid,
                        n_samples=len(files),
                        sampling_frequency=PHM2012_FS,
                        source_paths=paths_used,
                    )
                )

        return self._to_dataframe(records), metadata

    def load_all(self) -> Tuple[pd.DataFrame, List[BearingMetadata]]:
        """Load both datasets from data_root."""
        dfs, metas = [], []
        nasa_df, nasa_meta = self.load_nasa_ims()
        phm_df, phm_meta = self.load_phm2012()
        if len(nasa_df):
            dfs.append(nasa_df)
            metas.extend(nasa_meta)
        if len(phm_df):
            dfs.append(phm_df)
            metas.extend(phm_meta)
        if not dfs:
            return pd.DataFrame(), []
        return pd.concat(dfs, ignore_index=True), metas

    @staticmethod
    def _infer_nasa_bearing_id(path: Path, parts: List[str]) -> str:
        """Map file path to paper bearing IDs: IMS_1-1, IMS_1-2, IMS_2-1."""
        text = path.as_posix().lower()
        m = re.search(r"bearing\s*[_\s-]*(\d+)[_\s-]*(\d+)?", text)
        if m:
            g1, g2 = m.group(1), m.group(2)
            if g2:
                return f"IMS_{g1}-{g2}"
            return f"IMS_{g1}"
        m2 = re.search(r"test\s*(\d+)", text)
        if m2:
            test = m2.group(1)
            return f"IMS_{test}-1"
        return f"IMS_{path.parent.name}"

    @staticmethod
    def _infer_phm_bearing_id(path: Path) -> str:
        text = path.as_posix().lower()
        m = re.search(r"bearing\s*(\d+)[_\s-]*(\d+)?", text)
        if m:
            g1, g2 = m.group(1), m.group(2)
            if g2:
                return f"PHM_{g1}-{g2}"
            return f"PHM_{g1}-1"
        return f"PHM_{path.parent.name}"

    @staticmethod
    def _to_dataframe(records: List[dict]) -> pd.DataFrame:
        if not records:
            return pd.DataFrame(
                columns=["dataset", "bearing_id", "timestamp", "signal", "sampling_frequency"]
            )
        return pd.DataFrame(records)

    def iter_bearing_signals(
        self, df: pd.DataFrame, bearing_id: str
    ) -> Iterator[Tuple[int, np.ndarray]]:
        """Yield (timestamp, signal) for one bearing in chronological order."""
        sub = df[df["bearing_id"] == bearing_id].sort_values("timestamp")
        for _, row in sub.iterrows():
            yield int(row["timestamp"]), np.asarray(row["signal"], dtype=np.float64)


def generate_synthetic_bearing_data(
    bearing_id: str = "SYN_1-1",
    dataset: str = "SYNTHETIC",
    n_files: int = 500,
    n_samples: int = 20480,
    fs: float = 20480.0,
    seed: int = 42,
) -> Tuple[pd.DataFrame, List[BearingMetadata]]:
    """
    Generate run-to-failure synthetic vibration for testing without Kaggle.

    Simulates increasing high-frequency energy + optional self-healing dip.
    """
    rng = np.random.default_rng(seed)
    records = []
    t_axis = np.arange(n_files)

    for t in range(n_files):
        base = rng.normal(0, 0.1, n_samples)
        degrade = (t / n_files) ** 1.5
        # Rising HF noise (paper Section 3.1)
        hf = rng.normal(0, 0.05 + 0.5 * degrade, n_samples)
        sig = base + hf
        # Self-healing dip around 70% lifespan
        if 0.68 < t / n_files < 0.72:
            sig *= 0.6
        records.append(
            {
                "dataset": dataset,
                "bearing_id": bearing_id,
                "timestamp": t,
                "signal": sig.astype(np.float64),
                "sampling_frequency": fs,
            }
        )

    meta = [
        BearingMetadata(
            dataset=dataset,
            bearing_id=bearing_id,
            n_samples=n_files,
            sampling_frequency=fs,
        )
    ]
    return pd.DataFrame(records), meta
