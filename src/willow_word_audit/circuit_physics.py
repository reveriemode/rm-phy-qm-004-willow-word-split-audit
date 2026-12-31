"""Exact noiseless XZZX stabilizer-tableau physics classifier and asymmetric
readout/reset synthetic twin generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import stim


@dataclass
class CircuitPhysics:
    """Exact circuit-derived ancilla taxonomy, detector index grids, and word trajectories."""

    distance: int
    rounds: int
    n_ancillas: int
    n_data: int
    n_detectors: int
    n_measurements: int
    ancilla_coords: list[tuple[int, int]]  # canonical sorted spatial coords (M = d^2 - 1)
    ancilla_qubits: list[int]  # Stim qubit IDs matching ancilla_coords
    data_coords: list[tuple[int, int]]  # sweep_bit order data qubit coords (d^2)
    data_qubits: list[int]  # Stim qubit IDs matching sweep[0..d^2-1]
    z_prepared_data_mask: np.ndarray  # bool (d^2,) True if data qubit stays in Z at t=0
    # Ancilla classification: 'static_w2', 'alt_w4', 'static_w4', 'rand_static', 'rand_alt'
    ancilla_class: list[str]
    is_commuting: np.ndarray  # bool (M,)
    is_static: np.ndarray  # bool (M,) (True for static_w2, static_w4, rand_static)
    is_weight2: np.ndarray  # bool (M,)
    # Index maps: -1 where detector absent (e.g., S_rand at t=0 and t=R)
    det_grid: np.ndarray  # int32 (R + 1, M), detector index at (t, a)
    meas_anc_grid: np.ndarray  # int32 (R, M), raw ancilla measurement index at (t, a)
    meas_data_indices: np.ndarray  # int32 (d^2,), terminal data measurement indices (t = R)
    # Per-block (10 blocks) deterministic properties for the observed words
    y_comm_traj: np.ndarray  # int8 (10, R, M): 0 or 1 for S_comm, -1 for S_rand
    y_comm_init: np.ndarray  # int8 (10, M): y_a^(0)(w_b) for S_comm, -1 for S_rand
    phase_alt: np.ndarray  # int8 (10, M): 0 or 1 phase for alt_w4, -1 else
    n_z1_per_block: np.ndarray  # int32 (10,): count of Z-prepared data qubits in |1>
    obs_eigenvalue_per_block: np.ndarray  # int8 (10,): noiseless logical eigenvalue 0 or 1
    class_counts_comm: dict[str, int]
    complement_y_invariant: bool
    complement_obs_flipped: bool


def _parse_circuit_structure(circ: stim.Circuit) -> dict:
    """Parse qubit coords, sweep mapping, first-layer H, measurement rounds, and detectors."""
    q_coords: dict[int, tuple[int, int]] = {}
    sweep_map: list[tuple[int, int]] = []  # (sweep_idx, qubit_id)
    first_h_qubits: set[int] = set()
    meas_layers: list[list[int]] = []
    seen_sweep = False
    seen_first_h = False

    for inst in circ.flattened():
        name = inst.name
        if name == "QUBIT_COORDS":
            args = inst.gate_args_copy()
            x, y = round(args[0]), round(args[1])
            for t in inst.targets_copy():
                q_coords[t.value] = (x, y)
        elif name == "CX" and not seen_sweep:
            targets = inst.targets_copy()
            if any(t.is_sweep_bit_target for t in targets):
                seen_sweep = True
                for i in range(0, len(targets), 2):
                    sw_t, q_t = targets[i], targets[i + 1]
                    sweep_map.append((sw_t.value, q_t.value))
        elif name == "H" and seen_sweep and not seen_first_h:
            seen_first_h = True
            for t in inst.targets_copy():
                first_h_qubits.add(t.value)
        elif name in ("M", "MR"):
            meas_layers.append([t.value for t in inst.targets_copy()])

    sweep_map.sort(key=lambda pair: pair[0])
    data_qubits = [q for _, q in sweep_map]
    data_coords = [q_coords[q] for q in data_qubits]
    z_prepared_mask = np.array([q not in first_h_qubits for q in data_qubits], dtype=bool)

    # Last measurement layer is terminal data readout; first R layers are ancilla rounds
    anc_layers = meas_layers[:-1]
    data_meas_layer = meas_layers[-1]
    rounds = len(anc_layers)
    n_anc = len(anc_layers[0])

    # Canonical sorted spatial ancilla ordering by (x, y)
    anc_q_set = sorted(anc_layers[0], key=lambda q: q_coords[q])
    anc_coords = [q_coords[q] for q in anc_q_set]
    coord_to_a = {c: idx for idx, c in enumerate(anc_coords)}
    q_to_a = {q: coord_to_a[q_coords[q]] for q in anc_q_set}

    meas_anc_grid = np.full((rounds, n_anc), -1, dtype=np.int32)
    m_offset = 0
    for t_idx, layer in enumerate(anc_layers):
        for q in layer:
            meas_anc_grid[t_idx, q_to_a[q]] = m_offset
            m_offset += 1
    meas_data_indices = np.arange(m_offset, m_offset + len(data_meas_layer), dtype=np.int32)

    # Map detectors to (t, a) grid using coordinates!
    det_coords = circ.get_detector_coordinates()
    det_grid = np.full((rounds + 1, n_anc), -1, dtype=np.int32)
    det_rec_counts: dict[tuple[int, int], int] = {}

    # Inspect DETECTOR instructions for weight at t=0 / t=R and exact spatial mapping
    det_idx = 0
    meas_count_so_far = 0
    anc_meas_idx_to_a: dict[int, int] = {}
    for t_idx in range(rounds):
        for a_idx in range(n_anc):
            anc_meas_idx_to_a[int(meas_anc_grid[t_idx, a_idx])] = a_idx

    for inst in circ.flattened():
        if inst.name in ("M", "MR"):
            meas_count_so_far += len(inst.targets_copy())
        elif inst.name == "DETECTOR":
            c = det_coords[det_idx]
            t_coord = round(c[2])
            recs = [meas_count_so_far + t.value for t in inst.targets_copy()]
            # Match ancilla spatial index via measurement index (works at t=0, bulk, and t=R!)
            matched_a = None
            for r_idx in recs:
                if r_idx in anc_meas_idx_to_a:
                    matched_a = anc_meas_idx_to_a[r_idx]
                    break
            if matched_a is None:
                xy = (round(c[0]), round(c[1]))
                matched_a = coord_to_a[xy]
            det_grid[t_coord, matched_a] = det_idx
            det_rec_counts[(t_coord, matched_a)] = len(recs)
            det_idx += 1

    return {
        "q_coords": q_coords,
        "data_qubits": data_qubits,
        "data_coords": data_coords,
        "z_prepared_mask": z_prepared_mask,
        "anc_qubits": anc_q_set,
        "anc_coords": anc_coords,
        "rounds": rounds,
        "meas_anc_grid": meas_anc_grid,
        "meas_data_indices": meas_data_indices,
        "det_grid": det_grid,
        "det_rec_counts": det_rec_counts,
    }


def _simulate_noiseless_word_peeks(
    circ: stim.Circuit,
    word: np.ndarray,
    anc_qubits: list[int],
    rounds: int,
) -> tuple[np.ndarray, int]:
    """Run exact Stim TableauSimulator to extract noiseless pre-measurement ancilla
    states y_a^(t) in {0, 1, -1} (where -1 means random 50/50) and noiseless logical
    observable eigenvalue l_0(w) in {0, 1}."""
    sim = stim.TableauSimulator()
    n_anc = len(anc_qubits)
    q_to_a = {q: i for i, q in enumerate(anc_qubits)}
    y_traj = np.full((rounds, n_anc), -1, dtype=np.int8)
    meas_layer_idx = 0
    obs_val = 0

    for inst in circ.flattened():
        name = inst.name
        if name in ("QUBIT_COORDS", "TICK", "DETECTOR", "SHIFT_COORDS"):
            continue
        if name == "CX":
            targets = inst.targets_copy()
            if any(t.is_sweep_bit_target for t in targets):
                for i in range(0, len(targets), 2):
                    sw_idx = targets[i].value
                    q_id = targets[i + 1].value
                    if int(word[sw_idx]) == 1:
                        sim.x(q_id)
                continue
        if name in ("M", "MR"):
            targets = [t.value for t in inst.targets_copy()]
            if meas_layer_idx < rounds:
                for q in targets:
                    pk = sim.peek_z(q)
                    a = q_to_a[q]
                    if pk == 1:
                        y_traj[meas_layer_idx, a] = 0
                    elif pk == -1:
                        y_traj[meas_layer_idx, a] = 1
                    else:
                        y_traj[meas_layer_idx, a] = -1
            sim.do(inst)
            meas_layer_idx += 1
        elif name == "OBSERVABLE_INCLUDE":
            rec = sim.current_measurement_record()
            n_m = len(rec)
            parity = 0
            for t in inst.targets_copy():
                parity ^= int(rec[n_m + t.value])
            obs_val ^= parity
        else:
            sim.do(inst)
    return y_traj, int(obs_val)


def analyze_circuit_physics(
    circ: stim.Circuit,
    words_10: np.ndarray,
    distance: int,
) -> CircuitPhysics:
    """Compute exact 3-class ancilla taxonomy and 10-block trajectories from circuit_ideal.stim."""
    parsed = _parse_circuit_structure(circ)
    rounds = int(parsed["rounds"])
    anc_qubits: list[int] = parsed["anc_qubits"]
    anc_coords: list[tuple[int, int]] = parsed["anc_coords"]
    n_anc = len(anc_qubits)
    n_data = len(parsed["data_qubits"])
    det_grid: np.ndarray = parsed["det_grid"]
    det_rec_counts: dict[tuple[int, int], int] = parsed["det_rec_counts"]

    # Determine exact stabilizer weight at terminal readout (t=R: recs = weight_data + 1 ancilla)
    is_weight2 = np.zeros(n_anc, dtype=bool)
    for a in range(n_anc):
        if (rounds, a) in det_rec_counts:
            # Terminal detector combines weight_data data measurements + 1 ancilla measurement
            is_weight2[a] = det_rec_counts[(rounds, a)] == 3

    # Exact noiseless simulation for all 10 block words
    y_all = np.full((10, rounds, n_anc), -1, dtype=np.int8)
    obs_all = np.zeros(10, dtype=np.int8)
    for b in range(10):
        yb, ob = _simulate_noiseless_word_peeks(circ, words_10[b], anc_qubits, rounds)
        y_all[b] = yb
        obs_all[b] = ob

    is_commuting = y_all[0, 0, :] >= 0
    # S_rand ancillas collapse randomly per shot at t=0, so their word-conditioned noiseless
    # trajectory is strictly undefined (-1) across all rounds t = 0..R-1!
    y_all[:, :, ~is_commuting] = -1
    is_static = np.zeros(n_anc, dtype=bool)
    ancilla_class: list[str] = []

    # For S_rand ancillas, determine whether the echo schedule keeps them static or alternating
    # by injecting a single round-0 deterministic measurement record via a reference shot!
    # Wait: even simpler, on S_rand in XZZX, check if DETECTOR(a, t) flips or preserves parity
    # by inspecting whether the noiseless reference sample alternates after round 0!
    ref_sample = circ.compile_sampler().sample(shots=1)[0]
    meas_anc_grid: np.ndarray = parsed["meas_anc_grid"]

    for a in range(n_anc):
        if is_commuting[a]:
            if rounds >= 2:
                st = bool(y_all[0, 0, a] == y_all[0, 1, a])
                # Verify strict consistency across all rounds t = 0..R-1
                if st:
                    assert bool(np.all(y_all[:, :, a] == y_all[:, 0:1, a])), (
                        f"Static ancilla {a} drifted across rounds!"
                    )
                else:
                    expected = y_all[:, 0:1, a] ^ (np.arange(rounds, dtype=np.int8)[None, :] % 2)
                    assert bool(np.all(y_all[:, :, a] == expected)), (
                        f"Alternating ancilla {a} broke period-2 law!"
                    )
            else:
                st = True
            is_static[a] = st
            if is_weight2[a]:
                ancilla_class.append("static_w2" if st else "alt_w2")
            else:
                ancilla_class.append("static_w4" if st else "alt_w4")
        else:
            if rounds >= 2:
                m0 = int(ref_sample[meas_anc_grid[0, a]])
                m1 = int(ref_sample[meas_anc_grid[1, a]])
                st = m0 == m1
            else:
                st = True
            is_static[a] = st
            ancilla_class.append("rand_static" if st else "rand_alt")

    # Verify exact complement invariances across all 5 pairs
    comp_y_ok = bool(all(np.array_equal(y_all[2 * k], y_all[2 * k + 1]) for k in range(5)))
    comp_obs_ok = bool(all(int(obs_all[2 * k]) != int(obs_all[2 * k + 1]) for k in range(5)))

    y_init = y_all[:, 0, :].copy()
    phase_alt = np.full((10, n_anc), -1, dtype=np.int8)
    for a in range(n_anc):
        if ancilla_class[a] == "alt_w4":
            phase_alt[:, a] = y_init[:, a]

    z_mask: np.ndarray = parsed["z_prepared_mask"]
    n_z1 = np.sum(words_10[:, z_mask], axis=1, dtype=np.int32)

    counts_comm = {
        "static_w2": sum(1 for c in ancilla_class if c == "static_w2"),
        "alt_w4": sum(1 for c in ancilla_class if c == "alt_w4"),
        "static_w4": sum(1 for c in ancilla_class if c == "static_w4"),
    }

    return CircuitPhysics(
        distance=distance,
        rounds=rounds,
        n_ancillas=n_anc,
        n_data=n_data,
        n_detectors=circ.num_detectors,
        n_measurements=circ.num_measurements,
        ancilla_coords=anc_coords,
        ancilla_qubits=anc_qubits,
        data_coords=parsed["data_coords"],
        data_qubits=parsed["data_qubits"],
        z_prepared_data_mask=z_mask,
        ancilla_class=ancilla_class,
        is_commuting=is_commuting,
        is_static=is_static,
        is_weight2=is_weight2,
        det_grid=det_grid,
        meas_anc_grid=meas_anc_grid,
        meas_data_indices=parsed["meas_data_indices"],
        y_comm_traj=y_all,
        y_comm_init=y_init,
        phase_alt=phase_alt,
        n_z1_per_block=n_z1,
        obs_eigenvalue_per_block=obs_all,
        class_counts_comm=counts_comm,
        complement_y_invariant=comp_y_ok,
        complement_obs_flipped=comp_obs_ok,
    )


def _strip_si1000_meas_reset_errors(si1000_circ: stim.Circuit) -> stim.Circuit:
    """Remove symmetric ancilla readout/reset X_ERROR layers from SI1000 circuit while
    preserving all data-qubit, gate, idling, and terminal data readout errors so exact
    asymmetric ancilla readout (eps_1, eps_0) and reset (tau_1, tau_0) can be injected."""
    insts = list(si1000_circ.flattened())
    # Identify ancilla M layers (all M layers except the final terminal data M layer)
    m_indices = [i for i, inst in enumerate(insts) if inst.name in ("M", "MR")]
    anc_m_set = set(m_indices[:-1])
    # Identify R layers between rounds
    r_set = {i for i, inst in enumerate(insts) if inst.name == "R"}

    keep: list[stim.CircuitInstruction] = []
    for i, inst in enumerate(insts):
        # Drop X_ERROR immediately before an ancilla M, or immediately after an ancilla R
        if inst.name == "X_ERROR":
            if (i + 1) in anc_m_set:
                continue
            if (i - 1) in r_set:
                continue
        keep.append(inst)

    out = stim.Circuit()
    for inst in keep:
        out.append(inst)
    return out


def sample_asymmetric_twin(
    ideal_circ: stim.Circuit,
    si1000_circ: stim.Circuit,
    phys: CircuitPhysics,
    words_10: np.ndarray,
    shots_per_block: int,
    seed: int,
    eps0: float = 0.008,
    eps1: float = 0.024,
    tau0: float = 0.003,
    tau1: float = 0.011,
    boundary_batch_sd: float = 0.0,
    drift_step_sd: float = 0.0,
    burst_prob: float = 0.0,
) -> dict[str, np.ndarray]:
    """Generate an exact asymmetric-readout/reset synthetic twin matching Willow's 10-block
    complementary-word layout (Opus P1-2, P1-5).

    For each ancilla measurement u_t in {0, 1} from the stripped SI1000 circuit:
      - Readout error flips m_t with prob eps1 if u_t==1 else eps0.
      - Reset error after round t-1 flips next-round outcome m_t with prob tau1 if u_{t-1}==1
        else tau0 (independent of readout error; propagates through H as Z commuting with CZ).
    """
    rng = np.random.default_rng(seed)
    stripped = _strip_si1000_meas_reset_errors(si1000_circ)
    n_blocks = words_10.shape[0]
    n_shots_tot = n_blocks * shots_per_block
    n_meas = ideal_circ.num_measurements
    rounds = phys.rounds
    n_anc = phys.n_ancillas
    meas_anc_grid = phys.meas_anc_grid

    meas_all = np.zeros((n_shots_tot, n_meas), dtype=np.uint8)
    sweep_all = np.zeros((n_shots_tot, phys.n_data), dtype=np.uint8)

    # Optional per-half-block smooth drift + boundary batch shifts on readout error
    n_halves = 2 * n_blocks
    half_shift = np.zeros((n_halves, n_anc), dtype=np.float64)
    if drift_step_sd > 0.0:
        half_shift += np.cumsum(rng.normal(0.0, drift_step_sd, size=(n_halves, n_anc)), axis=0)
    if boundary_batch_sd > 0.0:
        bd = rng.normal(0.0, boundary_batch_sd, size=(n_blocks, n_anc))
        for b in range(n_blocks):
            half_shift[2 * b] += bd[b]
            half_shift[2 * b + 1] += bd[b]

    # Sample stripped SI1000 per block with exact fixed word X initialization
    base_insts = list(stripped.flattened())
    for b in range(n_blocks):
        w = words_10[b]
        c_b = stim.Circuit()
        for inst in base_insts:
            if inst.name == "CX" and any(t.is_sweep_bit_target for t in inst.targets_copy()):
                targs = inst.targets_copy()
                xs = [
                    targs[i + 1].value for i in range(0, len(targs), 2) if int(w[targs[i].value]) == 1
                ]
                if xs:
                    c_b.append("X", xs)
            else:
                c_b.append(inst)
        s0 = b * shots_per_block
        s1 = s0 + shots_per_block
        sweep_all[s0:s1] = w[None, :]
        raw_m = c_b.compile_sampler(seed=int(seed + 1009 * b)).sample(shots=shots_per_block)
        raw_m_u8 = raw_m.astype(np.uint8)

        # Extract true pre-readout ancilla bits u_t: shape (shots_per_block, rounds, n_anc)
        u = raw_m_u8[:, meas_anc_grid]  # (N_b, R, M)

        # Per-half-block readout & reset probabilities
        half_len = shots_per_block // 2
        flips = np.zeros_like(u, dtype=np.uint8)
        for h_idx in range(2):
            hs0 = h_idx * half_len
            hs1 = shots_per_block if h_idx == 1 else (h_idx + 1) * half_len
            sh = half_shift[2 * b + h_idx][None, None, :]  # (1, 1, M)
            u_h = u[hs0:hs1]
            p_ro = np.clip(np.where(u_h == 1, eps1, eps0) + sh, 0.0005, 0.45)
            ro_flip = (rng.random(u_h.shape) < p_ro).astype(np.uint8)

            # Reset error at end of round t-1 flips outcome at round t (t >= 1)
            rst_flip = np.zeros_like(u_h, dtype=np.uint8)
            if rounds > 1:
                p_rst = np.clip(np.where(u_h[:, :-1, :] == 1, tau1, tau0), 0.0005, 0.45)
                rst_flip[:, 1:, :] = (rng.random(p_rst.shape) < p_rst).astype(np.uint8)

            flips[hs0:hs1] = ro_flip ^ rst_flip

        # Optional transient burst injection (short 5-shot elevated-error spikes)
        if burst_prob > 0.0:
            n_bursts = rng.poisson(burst_prob * shots_per_block)
            for _ in range(n_bursts):
                pos = int(rng.integers(0, max(1, shots_per_block - 5)))
                flips[pos : pos + 5] ^= (rng.random((5, rounds, n_anc)) < 0.25).astype(np.uint8)

        raw_m_u8[:, meas_anc_grid] = u ^ flips
        meas_all[s0:s1] = raw_m_u8

    conv = ideal_circ.compile_m2d_converter()
    det_all, obs_all = conv.convert(
        measurements=meas_all.astype(np.bool_),
        sweep_bits=sweep_all.astype(np.bool_),
        separate_observables=True,
    )
    return {
        "measurements": meas_all,
        "sweep_bits": sweep_all,
        "detection_events": det_all.astype(np.uint8),
        "obs_actual": obs_all[:, 0].astype(np.uint8),
    }
