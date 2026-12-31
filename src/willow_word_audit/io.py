"""Zero-unpack streaming I/O for Zenodo 13273331 Willow surface-code archives."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stim
from typing_extensions import Self

EXPECTED_105Q_SIZE = 5716907033
EXPECTED_105Q_MD5 = "21fa6ad35b395d838ebcdbc92e364a12"
BENCHMARK_ROUNDS = (10, 30, 50, 70, 90, 110, 130, 150, 170, 190, 210, 230, 250)


@dataclass(frozen=True)
class ConfigSpec:
    patch: str
    distance: int
    basis: str
    rounds: int
    r_str: str
    prefix: str

    @property
    def key(self) -> str:
        return f"{self.patch}/{self.basis}/{self.r_str}"


def unpack_b8(raw: bytes, n_shots: int, n_bits: int) -> np.ndarray:
    """Unpack Stim little-endian b8 bytes into uint8 array of shape (n_shots, n_bits)."""
    bps = (n_bits + 7) // 8
    expected = n_shots * bps
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for ({n_shots}, {n_bits}), got {len(raw)}")
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(n_shots, bps)
    return np.unpackbits(packed, axis=1, bitorder="little")[:, :n_bits].copy()


def view_b8_packed(raw: bytes, n_shots: int, n_bits: int) -> np.ndarray:
    """Return bit-packed uint8 view of shape (n_shots, ceil(n_bits / 8)) for PyMatching."""
    bps = (n_bits + 7) // 8
    expected = n_shots * bps
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for ({n_shots}, {n_bits}), got {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(n_shots, bps).copy()


def verify_archive_md5(zip_path: Path, expected_md5: str = EXPECTED_105Q_MD5) -> dict[str, object]:
    """Stream-verify exact byte size and MD5 digest of the Zenodo zip archive."""
    size = zip_path.stat().st_size
    h = hashlib.md5()
    with zip_path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    return {
        "size_bytes": int(size),
        "md5": digest,
        "size_ok": size == EXPECTED_105Q_SIZE,
        "md5_ok": digest == expected_md5,
    }


def parse_sweep_blocks(
    sweep_bits: np.ndarray,
    expected_blocks: int = 10,
    expected_block_size: int = 5000,
) -> dict[str, object]:
    """Verify 10 x 5,000 constant-word block structure and 5 exact complement pairs."""
    n_shots, n_data = sweep_bits.shape
    if n_shots != expected_blocks * expected_block_size:
        raise ValueError(f"Unexpected shot count {n_shots}")
    blocks = sweep_bits.reshape(expected_blocks, expected_block_size, n_data)
    words = blocks[:, 0, :].copy()
    constant_ok = bool(np.all(blocks == words[:, None, :]))
    comp_ok = bool(
        all(np.all((words[2 * k] ^ words[2 * k + 1]) == 1) for k in range(expected_blocks // 2))
    )
    pair_even_words = words[0::2]
    return {
        "n_shots": int(n_shots),
        "n_data": int(n_data),
        "n_blocks": int(expected_blocks),
        "block_size": int(expected_block_size),
        "constant_within_blocks": constant_ok,
        "exact_complement_pairs": comp_ok,
        "words": words,
        "even_word_bit_mean": float(np.mean(pair_even_words)),
        "word_strings": ["".join(str(int(b)) for b in row) for row in words],
    }


class WillowArchive:
    """Thread/process-safe read-only streaming wrapper around Willow 105Q zip archive."""

    def __init__(self, zip_path: Path | str) -> None:
        self.zip_path = Path(zip_path)
        self._zf = zipfile.ZipFile(self.zip_path, "r")
        self._namelist = set(self._zf.namelist())
        self.root_dir = "google_105Q_surface_code_d3_d5_d7"

    def close(self) -> None:
        self._zf.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def list_configs(self, benchmark_only: bool = False) -> list[ConfigSpec]:
        configs: list[ConfigSpec] = []
        for name in sorted(self._namelist):
            parts = name.split("/")
            if len(parts) == 5 and parts[4] == "metadata.json":
                _, patch, basis, r_str, _ = parts
                d = int(patch.split("_")[0][1:])
                r = int(r_str[1:])
                if benchmark_only and r not in BENCHMARK_ROUNDS:
                    continue
                configs.append(
                    ConfigSpec(
                        patch=patch,
                        distance=d,
                        basis=basis,
                        rounds=r,
                        r_str=r_str,
                        prefix=f"{self.root_dir}/{patch}/{basis}/{r_str}",
                    )
                )
        configs.sort(key=lambda c: (c.distance, c.patch, c.basis, c.rounds))
        return configs

    def get_config(self, key: str) -> ConfigSpec:
        patch, basis, r_str = key.split("/")
        d = int(patch.split("_")[0][1:])
        r = int(r_str[1:])
        prefix = f"{self.root_dir}/{patch}/{basis}/{r_str}"
        if f"{prefix}/metadata.json" not in self._namelist:
            raise KeyError(f"Config not found in archive: {key}")
        return ConfigSpec(
            patch=patch, distance=d, basis=basis, rounds=r, r_str=r_str, prefix=prefix
        )

    def read_metadata(self, cfg: ConfigSpec) -> dict:
        return json.loads(self._zf.read(f"{cfg.prefix}/metadata.json").decode("utf-8"))

    def read_ideal_circuit(self, cfg: ConfigSpec) -> stim.Circuit:
        return stim.Circuit(self._zf.read(f"{cfg.prefix}/circuit_ideal.stim").decode("utf-8"))

    def read_si1000_circuit(self, cfg: ConfigSpec) -> stim.Circuit:
        return stim.Circuit(
            self._zf.read(f"{cfg.prefix}/circuit_noisy_si1000.stim").decode("utf-8")
        )

    def read_sweep_bits(self, cfg: ConfigSpec) -> np.ndarray:
        meta = self.read_metadata(cfg)
        n_shots = int(meta["shots"])
        n_data = len(meta["data_qubit_coords"])
        return unpack_b8(self._zf.read(f"{cfg.prefix}/sweep_bits.b8"), n_shots, n_data)

    def read_detection_events(self, cfg: ConfigSpec, bit_packed: bool = False) -> np.ndarray:
        meta = self.read_metadata(cfg)
        circ = self.read_ideal_circuit(cfg)
        raw = self._zf.read(f"{cfg.prefix}/detection_events.b8")
        if bit_packed:
            return view_b8_packed(raw, int(meta["shots"]), circ.num_detectors)
        return unpack_b8(raw, int(meta["shots"]), circ.num_detectors)

    def read_measurements(self, cfg: ConfigSpec) -> np.ndarray:
        meta = self.read_metadata(cfg)
        circ = self.read_ideal_circuit(cfg)
        raw = self._zf.read(f"{cfg.prefix}/measurements.b8")
        return unpack_b8(raw, int(meta["shots"]), circ.num_measurements)

    def read_obs_actual(self, cfg: ConfigSpec) -> np.ndarray:
        meta = self.read_metadata(cfg)
        raw = self._zf.read(f"{cfg.prefix}/obs_flips_actual.b8")
        return unpack_b8(raw, int(meta["shots"]), 1)[:, 0]

    def has_pathway(self, cfg: ConfigSpec, pathway: str) -> bool:
        return f"{cfg.prefix}/decoding_results/{pathway}/obs_flips_predicted.b8" in self._namelist

    def read_pathway_preds(self, cfg: ConfigSpec, pathway: str) -> np.ndarray:
        meta = self.read_metadata(cfg)
        raw = self._zf.read(f"{cfg.prefix}/decoding_results/{pathway}/obs_flips_predicted.b8")
        return unpack_b8(raw, int(meta["shots"]), 1)[:, 0]

    def read_pathway_dem(self, cfg: ConfigSpec, pathway: str) -> stim.DetectorErrorModel:
        txt = self._zf.read(f"{cfg.prefix}/decoding_results/{pathway}/error_model.dem").decode(
            "utf-8"
        )
        return stim.DetectorErrorModel(txt)

    def verify_m2d_parity(self, cfg: ConfigSpec) -> dict[str, int]:
        """Recompute detection events & observable flips via Stim m2d and count mismatches."""
        circ = self.read_ideal_circuit(cfg)
        meas = self.read_measurements(cfg).astype(np.bool_)
        sweep = self.read_sweep_bits(cfg).astype(np.bool_)
        det_ship = self.read_detection_events(cfg).astype(np.bool_)
        obs_ship = self.read_obs_actual(cfg).astype(np.bool_)
        conv = circ.compile_m2d_converter()
        det_calc, obs_calc = conv.convert(
            measurements=meas,
            sweep_bits=sweep,
            separate_observables=True,
        )
        det_mismatch = int(np.count_nonzero(det_calc != det_ship))
        obs_mismatch = int(np.count_nonzero(obs_calc[:, 0] != obs_ship))
        return {
            "n_shots": int(meas.shape[0]),
            "n_detectors": int(det_ship.shape[1]),
            "det_bit_mismatches": det_mismatch,
            "obs_bit_mismatches": obs_mismatch,
        }
