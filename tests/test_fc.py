"""analysis/fc.py (amendment 36): conversation boundaries, the manifest check and the paired stratified bootstrap."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
SPEC = importlib.util.spec_from_file_location("fc", ROOT / "analysis" / "fc.py")
fc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fc)
U, M, S, T = 200000, 200001, 200002, 200003


def test_conversation_starts_at_system_after_other_roles():
    # conv 0: system, system (tool declare), user, model, tool, model; conv 1: system, user, model, user, model
    tok = np.array([S, 7, S, 8, U, 9, M, 10, T, 11, M, 12, S, 13, U, 14, M, 15, U, 16, M, 17])
    assert fc.conv_index(tok).tolist() == [0] * 12 + [1] * 10


def test_manifest_length_mismatch_stops():
    conv = np.array([0, 0, 0, 1, 1, 2])
    assert fc.check_lengths(conv, [3, 2, 5], "p") == 3  # the last conversation may be cut
    with pytest.raises(SystemExit):
        fc.check_lengths(conv, [3, 3, 5], "p")


def test_bootstrap_paired_and_seeded():
    rng = np.random.default_rng(1)
    b = rng.gamma(2.0, 0.03, 300)
    strata = np.repeat(["x", "y", "z"], 100)
    w = np.ones(300)
    g, lo, hi = fc.boot(0.9 * b, b, strata, w)
    assert g == pytest.approx(0.9) and lo == pytest.approx(0.9) and hi == pytest.approx(0.9)
    a = b * rng.lognormal(-0.05, 0.1, 300)
    assert fc.boot(a, b, strata, w) == fc.boot(a, b, strata, w)
    assert fc.verdict(*fc.boot(a, b, strata, w)[1:]) in ("closer", "closer (and level)")
    # source reweighting: upweighting the stratum where a is closer pulls the ratio towards it
    c = np.ones(300); a2 = np.where(strata == "x", 0.5, 1.0)
    assert fc.boot(a2, c, strata, w)[0] == pytest.approx(5 / 6)
    assert fc.boot(a2, c, strata, np.where(strata == "x", 2.0, 0.5))[0] == pytest.approx(2 / 3)
    assert fc.verdict(0.97, 1.03) == "level" and fc.verdict(0.9, 1.1) == "unresolved"
