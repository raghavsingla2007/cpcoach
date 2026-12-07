"""Model bundle format (``cpcoach_core.bundle``): loading, hashes, feature spec, gate mode."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cpcoach_core.bundle import (
    BUNDLE_FORMAT,
    FEATURE_SPEC_FILE,
    METADATA_FILE,
    PROBLEM_STATS_FILE,
    RANKER_FILE,
    SKILL_FILE,
    BundleError,
    ProblemStats,
    check_feature_spec,
    load_bundle,
    sha256_file,
)
from cpcoach_core.features import feature_spec
from cpcoach_core.problems import ProblemCatalog, ProblemRecord
from cpcoach_core.skill import SkillParams

C = 1_796_578_818


def stats() -> ProblemStats:
    return ProblemStats(
        contest_id=np.array([1, 1, 2, -1], dtype=np.int64),
        index=np.array(["A", "B1", "A", "100"]),
        key=np.array(["1A", "1B1", "2A", "acmsguru/100"]),
        solves=np.array([5, 2, 9, 1], dtype=np.int64),
        frozen_at=C,
    )


def write_bundle(path: Path, *, gate: bool, ranker: bool) -> Path:
    path.mkdir()
    (path / SKILL_FILE).write_text(json.dumps(SkillParams(tau=300.0).to_dict()))
    (path / FEATURE_SPEC_FILE).write_text(json.dumps(feature_spec()))
    stats().save(path / PROBLEM_STATS_FILE)
    if ranker:
        (path / RANKER_FILE).write_text("tree\n")
    files = {
        n: sha256_file(path / n)
        for n in (SKILL_FILE, FEATURE_SPEC_FILE, PROBLEM_STATS_FILE, RANKER_FILE)
        if (path / n).exists()
    }
    meta = {"format": BUNDLE_FORMAT, "gate_passed": gate, "files": files}
    (path / METADATA_FILE).write_text(json.dumps(meta))
    return path


def test_problem_stats_roundtrip_without_pickle(tmp_path: Path) -> None:
    stats().save(tmp_path / "s.npz")
    with np.load(tmp_path / "s.npz", allow_pickle=False) as z:
        assert z["index"].dtype.kind == "U"  # fixed-width unicode, not objects
    s = ProblemStats.load(tmp_path / "s.npz")
    assert s.frozen_at == C
    got = s.counts_for([(2, "A"), (1, "B1"), (None, "100"), (3, "A"), (1, "A")])
    assert got.tolist() == [9, 2, 1, 0, 5]


def test_problem_stats_as_frozen_solve_times() -> None:
    cat = ProblemCatalog.build(
        [
            ProblemRecord(10, 2, "A", 1200, [], None, None),
            ProblemRecord(11, 1, "A", 1200, [], None, None),
            ProblemRecord(12, 7, "C", 1200, [], None, None),
        ]
    )
    indexes = ["A", "A", "C"]  # canonical order: 1A, 2A, 7C
    pop = stats().solve_times(cat, indexes)
    assert pop.counts_at(C).tolist() == [5, 9, 0]
    with pytest.raises(ValueError):
        pop.counts_at(C - 1)


GATE_CASES = [(True, True, True), (False, False, False), (False, True, False), (True, False, False)]


@pytest.mark.parametrize(("gate", "ranker", "use"), GATE_CASES)
def test_load_bundle_and_gate_mode(tmp_path: Path, gate: bool, ranker: bool, use: bool) -> None:
    b = load_bundle(write_bundle(tmp_path / "b", gate=gate, ranker=ranker))
    assert b.use_ranker is use
    assert b.gate_passed is gate
    assert b.skill.tau == 300.0


def test_load_bundle_rejects_tampering(tmp_path: Path) -> None:
    p = write_bundle(tmp_path / "b", gate=True, ranker=True)
    (p / RANKER_FILE).write_text("other tree\n")
    with pytest.raises(BundleError, match="sha256"):
        load_bundle(p)
    load_bundle(p, verify_hashes=False)
    (p / RANKER_FILE).unlink()
    with pytest.raises(BundleError, match="missing"):
        load_bundle(p)
    (p / SKILL_FILE).unlink()
    with pytest.raises(BundleError, match=r"missing skill\.json"):
        load_bundle(p)


def test_feature_spec_mismatch_is_refused(tmp_path: Path) -> None:
    check_feature_spec(feature_spec())
    spec = feature_spec()
    spec["features"] = spec["features"][1:] + spec["features"][:1]  # same names, other order
    with pytest.raises(BundleError, match="same order: False"):
        check_feature_spec(spec)
    p = write_bundle(tmp_path / "b", gate=False, ranker=False)
    (p / FEATURE_SPEC_FILE).write_text(json.dumps({**feature_spec(), "version": 99}))
    with pytest.raises(BundleError, match="feature_spec"):
        load_bundle(p, verify_hashes=False)
