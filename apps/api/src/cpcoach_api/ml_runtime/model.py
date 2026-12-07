"""Load the committed model bundle (``apps/api/models/``) once at startup (PLAN.md §5.7).

* ``cpcoach_core.bundle.load_bundle`` verifies every file's sha256 against ``metadata.json``
  and ``feature_spec.json`` against this code's ``FEATURE_SPEC``; any mismatch raises, so the
  API **fails fast** instead of serving a model built for different features.
* ``ranker.txt`` is opened with ``lightgbm.Booster`` only when the gate passed
  (``Bundle.use_ranker``); its feature names must equal ``FEATURE_NAMES``.
* ``model_version`` = snapshot id + the first 8 hex digits of ``metadata.json``'s sha256 (which
  covers every other file's hash): stored with skills and recommendation lists, reported by
  ``/health`` and ``/model``.

Only numpy, json and lightgbm are used (Render free: 512 MB).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import structlog

from cpcoach_core.bundle import METADATA_FILE, Bundle, BundleError, load_bundle, sha256_file
from cpcoach_core.features import FEATURE_NAMES

logger = structlog.stdlib.get_logger(__name__)


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadedModel:
    bundle: Bundle
    booster: lgb.Booster | None
    version: str
    load_ms: int

    @property
    def use_ranker(self) -> bool:
        return self.booster is not None

    def predict(self, x: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        if self.booster is None:
            raise ModelLoadError("no ranker loaded (gate failed)")
        out: npt.NDArray[np.float64] = np.asarray(
            self.booster.predict(x, num_threads=1), dtype=np.float64
        )
        return out


def model_version(path: Path, snapshot: str) -> str:
    return f"{snapshot.split('-')[0]}.{sha256_file(path / METADATA_FILE)[:8]}"


def load_model(path: Path) -> LoadedModel:
    t0 = time.perf_counter()
    try:
        bundle = load_bundle(path)
    except (BundleError, OSError, ValueError, KeyError) as exc:
        raise ModelLoadError(f"cannot load the model bundle from {path}: {exc}") from exc
    booster = None
    if bundle.use_ranker:
        assert bundle.ranker_path is not None
        booster = lgb.Booster(model_file=str(bundle.ranker_path))
        if booster.feature_name() != list(FEATURE_NAMES):
            raise ModelLoadError("ranker.txt feature names differ from FEATURE_SPEC")
    version = model_version(path, str(bundle.metadata.get("snapshot", "unknown")))
    loaded = LoadedModel(
        bundle=bundle,
        booster=booster,
        version=version,
        load_ms=round((time.perf_counter() - t0) * 1000),
    )
    logger.info(
        "model loaded",
        path=str(path),
        model_version=version,
        gate_passed=bundle.gate_passed,
        ranker=booster is not None,
        load_ms=loaded.load_ms,
        files=bundle.metadata.get("files", {}),
    )
    return loaded
