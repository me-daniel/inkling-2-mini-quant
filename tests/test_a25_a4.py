import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from a18 import g_stat  # noqa: E402
from a25_a4 import g_weighted  # noqa: E402


def _pairs(rng, docs):
    return {d: (rng.uniform(0.01, 0.03, 4 * n), rng.uniform(0.01, 0.03, 4 * n)) for d, n in docs.items()}


def test_equal_documents_match_the_registered_statistic():
    p = _pairs(np.random.default_rng(1), {d: 12 for d in "abcde"})
    assert np.allclose(g_weighted(p), g_stat(p))


def test_short_domain_counts_by_its_document_share():
    # one domain with ratio e^1 on 3 documents, four with ratio 1 on 12: log G = (3/12) / (4 + 3/12)
    p = {d: (np.ones(48), np.ones(48)) for d in "abcd"}
    p["e"] = (np.full(12, np.e), np.ones(12))
    g, lo, hi = g_weighted(p)
    assert np.isclose(np.log(g), 0.25 / 4.25) and np.isclose(lo, g) and np.isclose(hi, g)
