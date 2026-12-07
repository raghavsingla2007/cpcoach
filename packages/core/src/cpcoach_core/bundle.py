"""The model bundle in ``apps/api/models/`` (PLAN.md §5.5, §5.7): file names, formats, loading.

Written by ``make export-model`` (``cpcoach_ml.export``), read by the API at startup. Loading
needs only the standard library and numpy (``ranker.txt`` is a LightGBM text model, which the
API opens with ``lightgbm.Booster(model_file=...)``; this module never imports lightgbm).

=====================  =====================================================================
File                   Contents
=====================  =====================================================================
``skill.json``         ``SkillParams.to_dict()`` (validation-tuned skill globals)
``feature_spec.json``  ``core.features.feature_spec()``; the API refuses to start on mismatch
``problem_stats.npz``  popularity frozen at the crawl date C: ``contest_id`` (-1 = none),
                       ``index``, ``key`` (snapshot key) and ``solves`` per problem with >= 1
                       sampled solve, plus ``frozen_at``; no pickled objects
``metadata.json``      crawl date, snapshot, git SHA, split dates, metrics, ``gate_passed``,
                       gate metrics, sha256 of the other files
``ranker.txt``         only if the gate passed
=====================  =====================================================================

The ranker is used only if ``ranker.txt`` exists **and** ``metadata.json`` says
``gate_passed: true`` (``Bundle.use_ranker``); otherwise the API serves B2 (gate-failed mode).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .features import feature_spec
from .popularity import SolveTimes
from .problems import ProblemCatalog
from .skill import SkillParams

BUNDLE_FORMAT = 1
SKILL_FILE = "skill.json"
FEATURE_SPEC_FILE = "feature_spec.json"
PROBLEM_STATS_FILE = "problem_stats.npz"
METADATA_FILE = "metadata.json"
RANKER_FILE = "ranker.txt"
ALWAYS = (SKILL_FILE, FEATURE_SPEC_FILE, PROBLEM_STATS_FILE, METADATA_FILE)


class BundleError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class ProblemStats:
    """As-of-C solve counts among the sampled users (problems with >= 1 solve)."""

    contest_id: npt.NDArray[np.int64]
    index: npt.NDArray[np.str_]
    key: npt.NDArray[np.str_]
    solves: npt.NDArray[np.int64]
    frozen_at: int

    def save(self, path: Path) -> None:
        with path.open("wb") as f:
            np.savez_compressed(
                f,
                contest_id=self.contest_id,
                index=self.index,
                key=self.key,
                solves=self.solves,
                frozen_at=np.int64(self.frozen_at),
            )

    @classmethod
    def load(cls, path: Path) -> ProblemStats:
        with np.load(path, allow_pickle=False) as z:
            return cls(
                contest_id=z["contest_id"].astype(np.int64),
                index=z["index"],
                key=z["key"],
                solves=z["solves"].astype(np.int64),
                frozen_at=int(z["frozen_at"]),
            )

    def counts_for(self, problems: Iterable[tuple[int | None, str]]) -> npt.NDArray[np.int64]:
        """Solves for each (contest id, index), 0 if unknown (e.g. a problem newer than C)."""
        lookup = {
            (int(c), str(i)): int(n)
            for c, i, n in zip(self.contest_id, self.index, self.solves, strict=True)
        }
        return np.array(
            [lookup.get((-1 if c is None else int(c), i), 0) for c, i in problems], dtype=np.int64
        )

    def solve_times[P: Hashable](
        self, catalog: ProblemCatalog[P], indexes: Iterable[str]
    ) -> SolveTimes:
        """Frozen ``SolveTimes`` over ``catalog`` (``indexes``: each catalog row's index)."""
        pairs = zip(catalog.contest_id.tolist(), indexes, strict=True)
        return SolveTimes.frozen(
            self.counts_for((None if c < 0 else c, i) for c, i in pairs), self.frozen_at
        )


@dataclass(frozen=True)
class Bundle:
    path: Path
    skill: SkillParams
    feature_spec: dict[str, Any]
    problem_stats: ProblemStats
    metadata: dict[str, Any]
    ranker_path: Path | None

    @property
    def gate_passed(self) -> bool:
        return bool(self.metadata.get("gate_passed", False))

    @property
    def use_ranker(self) -> bool:
        """Serve the LTR ranker only if the gate passed and ``ranker.txt`` is present."""
        return self.gate_passed and self.ranker_path is not None


def check_feature_spec(doc: Mapping[str, Any]) -> None:
    """Raise unless ``doc`` equals this code's ``feature_spec()`` (names, order, dtypes)."""
    expected = feature_spec()
    if dict(doc) != expected:
        names = [f.get("name") for f in doc.get("features", [])]
        want = [f["name"] for f in expected["features"]]
        missing = [n for n in want if n not in names]
        extra = [n for n in names if n not in want]
        raise BundleError(
            "feature_spec.json does not match cpcoach_core.features "
            f"(version {doc.get('version')} vs {expected['version']}; "
            f"missing {missing[:5]}, unexpected {extra[:5]}, same order: {names == want})"
        )


def load_bundle(path: Path, *, verify_hashes: bool = True) -> Bundle:
    """Load and validate a bundle directory (numpy + json only)."""
    for name in ALWAYS:
        if not (path / name).is_file():
            raise BundleError(f"bundle {path} is missing {name}")
    metadata: dict[str, Any] = json.loads((path / METADATA_FILE).read_text("utf-8"))
    if metadata.get("format") != BUNDLE_FORMAT:
        raise BundleError(f"unsupported bundle format {metadata.get('format')!r}")
    spec: dict[str, Any] = json.loads((path / FEATURE_SPEC_FILE).read_text("utf-8"))
    check_feature_spec(spec)
    ranker = path / RANKER_FILE
    ranker_path = ranker if ranker.is_file() else None
    if verify_hashes:
        files: dict[str, str] = metadata.get("files", {})
        present = [*ALWAYS[:-1], *([RANKER_FILE] if ranker_path else [])]
        for name in present:
            if files.get(name) != sha256_file(path / name):
                raise BundleError(f"{name} does not match the sha256 in metadata.json")
        if ranker_path is None and RANKER_FILE in files:
            raise BundleError("metadata.json lists ranker.txt but the file is missing")
    return Bundle(
        path=path,
        skill=SkillParams.from_dict(json.loads((path / SKILL_FILE).read_text("utf-8"))),
        feature_spec=spec,
        problem_stats=ProblemStats.load(path / PROBLEM_STATS_FILE),
        metadata=metadata,
        ranker_path=ranker_path,
    )
