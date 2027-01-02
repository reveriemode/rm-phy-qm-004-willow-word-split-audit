"""Numerical provenance checks for the Willow Mode 2 revision.

These tests use only small synthetic inputs. They do not re-run experiments or
alter stored results. Integration against recorded cells lives in the verifier.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


def _bootstrap_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "03b_audit_supplements.py"
    spec = importlib.util.spec_from_file_location("willow_audit_statistics", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rao_wu_resampled_log_ratio_formula(monkeypatch) -> None:
    module = _bootstrap_module()

    class FixedRng:
        def integers(self, low, high, size):
            assert size == (2, 1, 5)
            return np.array([[[0, 0, 0, 0, 0]], [[4, 4, 4, 4, 4]]])

        def normal(self, *args, **kwargs):
            raise AssertionError("This test has no seed-variance term.")

    monkeypatch.setattr(module.np.random, "default_rng", lambda seed: FixedRng())
    a = np.array([[1, 2, 3, 4, 5]], dtype=float)
    b = np.array([[10, 12, 14, 16, 18]], dtype=float)
    result = module._rao_wu_pair_boot(a, b, margin_m=0.015, seed=21003, n_boot=2)
    observed = np.log(15 / 70)
    draws = np.array([np.log(1 / 10), np.log(5 / 18)])
    resampled = observed + np.sqrt(5 / 4) * (draws - observed)
    expected = np.quantile(resampled, [0.025, 0.975])
    np.testing.assert_allclose(
        [result["ci95_lo_pct"], result["ci95_hi_pct"]], 100 * expected
    )
    assert result["n_pairs"] == 5
    assert result["rw_scale"] == np.sqrt(5 / 4)


def test_fit_cap_and_unconstrained_asymptote_are_separate() -> None:
    rounds = np.array([1, 10, 100, 1000], dtype=float)
    errors = np.array([0, 0, 0, 0], dtype=float)
    shots = np.array([100, 100, 100, 100], dtype=float)
    module = _bootstrap_module()
    uncapped = module._fit_unconstrained_binomial_mle(rounds, errors, shots)
    assert uncapped["f0_clamped"] <= 1.0
    assert uncapped["eps_unconstrained"] > 0
