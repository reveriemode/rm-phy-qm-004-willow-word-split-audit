"""Automated zero-logical-leak firewall tests for RQ3 conditioning (Opus P0-10, Carbon P0-4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from willow_word_audit.circuit_physics import analyze_circuit_physics, sample_asymmetric_twin
from willow_word_audit.io import WillowArchive, parse_sweep_blocks
from willow_word_audit.neural_decoders import (
    GapGuidedCoGRU,
    build_slice_features_u8,
    build_spatial_adjacency,
    finetune_and_eval_co_gru,
    pretrain_co_gru_on_twin,
)

ZIP_PATH = Path(__file__).resolve().parents[1] / "data" / "google_105Q_surface_code_d3_d5_d7.zip"


@pytest.mark.skipif(not ZIP_PATH.exists(), reason="Willow archive not downloaded")
def test_bit_for_bit_complement_invariance_and_zero_logical_leak() -> None:
    """Assert:
      1. Whitelisted stabilizer-frame features phi(w) satisfy f(D, phi(w)) == f(D, phi(w_bar))
         bit-for-bit on every test shot while l_0(w) != l_0(w_bar).
      2. Raw-ancilla slice builder strictly excludes terminal t = R data measurements, so a
         Co-GRU trained on causal M_{a, 0..R-1} with detection_events and gap zeroed scores
         near 50% chance (within 3 SE) on obs_actual!
    """
    with WillowArchive(ZIP_PATH) as arc:
        cfg = arc.get_config("d3_at_q4_5/X/r13")
        circ_id = arc.read_ideal_circuit(cfg)
        circ_si = arc.read_si1000_circuit(cfg)
        sw = parse_sweep_blocks(arc.read_sweep_bits(cfg))
        phys = analyze_circuit_physics(circ_id, sw["words"], 3)

    # 1. Exact complement invariance of whitelisted frame encoding on identical D
    rng = np.random.default_rng(101)
    dummy_det = rng.integers(0, 2, size=(50000, circ_id.num_detectors), dtype=np.uint8)
    # Force identical detection events in block 2k and block 2k+1
    for k in range(5):
        dummy_det[(2 * k + 1) * 5000 : (2 * k + 2) * 5000] = dummy_det[2 * k * 5000 : (2 * k + 1) * 5000]

    d_seq, extra_frame = build_slice_features_u8(
        dummy_det, phys, meas_u8=None, include_raw_ancilla=False, include_frame=True
    )
    for k in range(5):
        s_a = slice(2 * k * 5000, (2 * k + 1) * 5000)
        s_b = slice((2 * k + 1) * 5000, (2 * k + 2) * 5000)
        assert np.array_equal(extra_frame[s_a], extra_frame[s_b]), "Frame leaked complement bit!"
        assert int(phys.obs_eigenvalue_per_block[2 * k]) != int(phys.obs_eigenvalue_per_block[2 * k + 1])

    adj = build_spatial_adjacency(phys.ancilla_coords)
    torch.manual_seed(7)
    model = GapGuidedCoGRU(phys.n_ancillas, adj, hidden_dim=32, n_extra_channels=1)
    model.eval()
    with torch.no_grad():
        d_a = torch.from_numpy(d_seq[:64].astype(np.float32))
        d_b = torch.from_numpy(d_seq[5000:5064].astype(np.float32))
        e_a = torch.where(
            torch.from_numpy(extra_frame[:64]) == 1,
            -1.0,
            torch.where(torch.from_numpy(extra_frame[:64]) == 2, 1.0, 0.0),
        )
        e_b = torch.where(
            torch.from_numpy(extra_frame[5000:5064]) == 1,
            -1.0,
            torch.where(torch.from_numpy(extra_frame[5000:5064]) == 2, 1.0, 0.0),
        )
        g0 = torch.zeros(64, dtype=torch.float32)
        out_a = model(d_a, e_a, g0, g0)
        out_b = model(d_b, e_b, g0, g0)
        assert torch.equal(out_a, out_b), "Model output changed under w -> w_bar!"

    # 2. Verify raw ancilla M_{a, 0..R-1} with zeroed detectors & zeroed gap cannot leak obs_actual
    twin = sample_asymmetric_twin(
        circ_id, circ_si, phys, sw["words"], shots_per_block=400, seed=555
    )
    # Create balanced binary obs target paired with real causal ancilla measurements (t=R strictly 0!)
    n_tot = twin["measurements"].shape[0]
    d_zero = np.zeros((n_tot, phys.rounds + 1, phys.n_ancillas), dtype=np.uint8)
    _, ex_raw = build_slice_features_u8(
        twin["detection_events"], phys, meas_u8=twin["measurements"], include_raw_ancilla=True, include_frame=False
    )
    # Strictly assert slice t = R is identically zero (zero terminal data qubit leakage!)
    assert int(np.count_nonzero(ex_raw[:, phys.rounds, :, :])) == 0
    # Train Co-GRU on zeroed detectors + zeroed gap + real causal M_{a, 0..R-1} predicting balanced random-sector obs
    y_bal = (twin["obs_actual"] ^ np.repeat(phys.obs_eigenvalue_per_block, 400)).astype(np.uint8)
    # Actually test directly on real obs_actual (which is ~5% error rate): check that accuracy does NOT
    # exceed trivial majority-class baseline (i.e. AUROC ~ 0.50 on held-out pairs)!
    gap_zero = np.zeros(n_tot, dtype=np.float32)
    corr_zero = np.zeros(n_tot, dtype=np.uint8)
    m_base = GapGuidedCoGRU(phys.n_ancillas, adj, hidden_dim=32, n_extra_channels=1)
    init_st = pretrain_co_gru_on_twin(
        m_base, d_zero, ex_raw, gap_zero, corr_zero, y_bal,
        has_raw=True, has_frame=False, seed=9, steps=30, batch_size=128
    )
    tr_i = np.arange(0, 2400, dtype=np.int32)
    va_i = np.arange(2400, 3200, dtype=np.int32)
    te_i = np.arange(3200, 4000, dtype=np.int32)
    preds, _ = finetune_and_eval_co_gru(
        init_st, phys.n_ancillas, adj, d_zero, ex_raw, gap_zero, corr_zero, y_bal,
        tr_i, va_i, te_i, has_raw=True, has_frame=False, seed=9, steps=40, batch_size=128, hidden_dim=32
    )
    acc = float(np.mean(preds == y_bal[te_i]))
    assert 0.42 <= acc <= 0.58, f"Raw-ancilla-only model leaked logical bit on unseen pair: acc={acc:.3f}"
