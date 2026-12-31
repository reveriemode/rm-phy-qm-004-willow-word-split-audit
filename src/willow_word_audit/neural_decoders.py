"""2027-Bar competitive neural & residual QEC decoders on CPU (Carbon P0-1, P0-5; Opus P0-10, P1-5):
  - Tier B-Guided: Time-shared Complementary-Gap Co-GRU (MKLDNN-fused nn.GRU, zero round embeddings)
    with Rung 0 (word-blind), Rung 1 (FTQC-deployable causal raw ancilla M_{a,0..R-1}), and
    Rung 2 (whitelisted complement-invariant stabilizer frame y_a^(t)(m_a)).
  - Tier B0: Standalone matching-free time-shared GRU+Aux (d=3).
  - Tier C: Cycle-indexed Gap-Guided Logistic (C1) and 2-Layer Residual MLP (C2) sharing the
    exact same topological gap anchor as Tier B-Guided."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .circuit_physics import CircuitPhysics


def build_spatial_adjacency(ancilla_coords: list[tuple[int, int]]) -> np.ndarray:
    """Normalized spatial neighbor matrix (M, M) connecting adjacent stabilizers on the 2D grid."""
    coords = np.asarray(ancilla_coords, dtype=np.float32)
    dist2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
    # Nearest neighbors on rotated surface code ancilla lattice sit at Manhattan dist 2 (dist2 == 2 or 4)
    adj = ((dist2 > 0.0) & (dist2 <= 4.1)).astype(np.float32)
    deg = np.maximum(1.0, np.sum(adj, axis=1, keepdims=True))
    return adj / deg


def build_slice_features_u8(
    det_u8: np.ndarray,
    phys: CircuitPhysics,
    meas_u8: np.ndarray | None = None,
    include_raw_ancilla: bool = False,
    include_frame: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build compact uint8 slice-aligned detector tensor (N, R+1, M) and optional extra channel
    tensor (N, R+1, M, C_extra) strictly enforcing zero terminal-data leakage (Opus P0-10, Carbon P0-4).

    Guarantees:
      - Terminal t = R data measurements are NEVER accessed (meas_anc_grid covers strictly t = 0..R-1).
      - Frame channel uses ONLY whitelisted y_comm_traj (bit-for-bit invariant under w -> w_bar!).
    """
    n_shots = det_u8.shape[0]
    n_slices = phys.rounds + 1
    n_anc = phys.n_ancillas
    det_grid = phys.det_grid  # (R+1, M)
    valid = det_grid >= 0
    safe = np.where(valid, det_grid, 0)

    # Compact (N, R+1, M) uint8 detector array
    d_seq = det_u8[:, safe]
    d_seq[:, ~valid] = 0

    extras: list[np.ndarray] = []
    if include_raw_ancilla:
        assert meas_u8 is not None, "meas_u8 required when include_raw_ancilla=True"
        # Strictly causal pre-XOR ancilla measurements M_{a, t} for t = 0..R-1; strictly 0 at t = R!
        m_seq = np.zeros((n_shots, n_slices, n_anc), dtype=np.uint8)
        m_seq[:, : phys.rounds, :] = meas_u8[:, phys.meas_anc_grid]
        extras.append(m_seq)

    if include_frame:
        # Strictly whitelisted noiseless stabilizer-frame y_a^(t)(m_a) in {0, 1, 2(rand)}
        # Encoded as 0 -> 0 (rand/unknown), 1 -> y=0, 2 -> y=1 (converted to {-1, 0, +1} in float)
        f_blk = np.zeros((10, n_slices, n_anc), dtype=np.uint8)
        yc = phys.y_comm_traj  # (10, R, M) in {-1, 0, 1}
        f_blk[:, : phys.rounds, :] = np.where(yc == 0, 1, np.where(yc == 1, 2, 0)).astype(np.uint8)
        # Repeat per block (5000 shots each, or generic n_shots // 10)
        bsz = n_shots // 10
        f_seq = np.repeat(f_blk, bsz, axis=0)
        extras.append(f_seq)

    if extras:
        extra_arr = np.stack(extras, axis=-1)  # (N, R+1, M, C_extra)
    else:
        extra_arr = np.zeros((n_shots, n_slices, n_anc, 0), dtype=np.uint8)

    return d_seq, extra_arr


class GapGuidedCoGRU(nn.Module):
    """Time-shared Complementary-Gap Co-GRU (Tier B-Guided, Carbon P0-1 & P0-5).

    At step 0, readout residual g_theta is zero-initialized and (alpha, beta) initialize to
    a clean anchor on exact PyMatching complementary gap DeltaW_gap + Correlated-MWPM vote,
    guaranteeing immediate parity with MWPM-SI1000 and concentrating fine-tuning capacity on
    near-tie shots and patch-specific hardware defects without round-index embeddings.
    """

    def __init__(
        self,
        n_ancillas: int,
        adj_norm: np.ndarray,
        hidden_dim: int = 96,
        n_extra_channels: int = 0,
    ) -> None:
        super().__init__()
        self.n_ancillas = n_ancillas
        self.hidden_dim = hidden_dim
        self.n_extra_channels = n_extra_channels
        self.register_buffer("adj", torch.tensor(adj_norm, dtype=torch.float32))

        # Per-slice input channels per ancilla: [d_t, temporal_streak d_t*d_{t-1}, spatial_nbr_mean]
        # + optional raw ancilla (1 ch) + optional stabilizer frame (1 ch) -> (3 + C_extra) * M + 2 boundary flags
        in_dim = (3 + n_extra_channels) * n_ancillas + 2
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        # C++ MKLDNN-fused nn.GRU (batch_first=True, zero Python loop over T!)
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        # Residual head pools [h_final, h_mean, h_max] across all rounds so early-round defects
        # never vanish in deep circuits, combined with normalized gap, 2-pass vote, and disagreement.
        self.res_head = nn.Sequential(
            nn.LayerNorm(3 * hidden_dim + 3),
            nn.Linear(3 * hidden_dim + 3, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.res_head[-1].weight)
        nn.init.zeros_(self.res_head[-1].bias)

        # Calibrated topological anchor (exact MWPM-2p parity at step 0 without saturating gradients)
        self.alpha_gap = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))
        self.beta_corr = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
        self.alpha_raw_gap = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.bias_out = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Auxiliary next-detector prediction head (active during synthetic pretraining)
        self.aux_head = nn.Linear(hidden_dim, n_ancillas)

    def _build_step_inputs(
        self, d_u8: torch.Tensor, extra_u8: torch.Tensor
    ) -> torch.Tensor:
        # d_u8: (B, T, M) float32 in {0, 1}
        bsz, n_t, _m = d_u8.shape
        d = d_u8
        streak = torch.zeros_like(d)
        if n_t > 1:
            streak[:, 1:, :] = d[:, 1:, :] * d[:, :-1, :]
        nbr = torch.matmul(d, self.adj.T)  # (B, T, M)

        chans = [d, streak, nbr]
        for c_i in range(self.n_extra_channels):
            ec = extra_u8[:, :, :, c_i]
            # Map {0, 1, 2} frame encoding to {0.0, -1.0, +1.0} if max > 1, else keep {0, 1} -> {-1, +1}
            chans.append(ec)
        x = torch.cat(chans, dim=-1)  # (B, T, (3+C)*M)

        # Strictly binary start/end boundary flags (ZERO round index t embedding!)
        flags = torch.zeros((bsz, n_t, 2), device=d.device, dtype=d.dtype)
        flags[:, 0, 0] = 1.0
        flags[:, -1, 1] = 1.0
        return torch.cat([x, flags], dim=-1)

    def forward(
        self,
        d_f32: torch.Tensor,
        extra_f32: torch.Tensor,
        gap_f32: torch.Tensor,
        corr_sign_f32: torch.Tensor,
        return_aux: bool = False,
        anchor_drop_prob: float = 0.0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self._build_step_inputs(d_f32, extra_f32)
        h_in = self.in_proj(x)
        h_seq, h_last = self.gru(h_in)
        h_final = h_last[-1]  # (B, D)
        h_mean = torch.mean(h_seq, dim=1)  # (B, D)
        h_max = torch.amax(h_seq, dim=1)  # (B, D)

        g_norm = torch.tanh(gap_f32 / 8.0)
        disagree = ((gap_f32 * corr_sign_f32) < 0.0).to(gap_f32.dtype)
        res_in = torch.cat(
            [h_final, h_mean, h_max, g_norm.unsqueeze(-1), corr_sign_f32.unsqueeze(-1), disagree.unsqueeze(-1)],
            dim=-1,
        )
        delta_logit = self.res_head(res_in).squeeze(-1)

        corr_gap_bounded = corr_sign_f32 * torch.tanh(torch.abs(gap_f32) / 6.0)
        base_logit = (
            self.alpha_gap * corr_gap_bounded
            + self.beta_corr * corr_sign_f32
            + self.alpha_raw_gap * g_norm
            + self.bias_out
        )
        if anchor_drop_prob > 0.0 and self.training:
            # Drop the MWPM shortcut on a fraction of pretraining samples so the GRU learns
            # real spatiotemporal syndrome decoding instead of collapsing onto base_logit!
            keep = (torch.rand_like(base_logit) >= anchor_drop_prob).to(base_logit.dtype)
            base_logit = base_logit * keep
        logit = base_logit + delta_logit

        if return_aux:
            aux_logits = self.aux_head(h_seq[:, :-1, :])  # predict d_{t+1}
            return logit, aux_logits
        return logit


class StandaloneConvGRU(nn.Module):
    """Tier B0: Pure matching-free time-shared GRU+Aux decoder (d = 3)."""

    def __init__(self, n_ancillas: int, adj_norm: np.ndarray, hidden_dim: int = 128) -> None:
        super().__init__()
        self.register_buffer("adj", torch.tensor(adj_norm, dtype=torch.float32))
        in_dim = 3 * n_ancillas + 2
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)
        self.aux_head = nn.Linear(hidden_dim, n_ancillas)

    def forward(
        self, d_f32: torch.Tensor, return_aux: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, n_t, _ = d_f32.shape
        streak = torch.zeros_like(d_f32)
        if n_t > 1:
            streak[:, 1:, :] = d_f32[:, 1:, :] * d_f32[:, :-1, :]
        nbr = torch.matmul(d_f32, self.adj.T)
        flags = torch.zeros((bsz, n_t, 2), device=d_f32.device, dtype=d_f32.dtype)
        flags[:, 0, 0] = 1.0
        flags[:, -1, 1] = 1.0
        x = torch.cat([d_f32, streak, nbr, flags], dim=-1)
        h_seq, h_last = self.gru(self.in_proj(x))
        logit = self.head(h_last[-1]).squeeze(-1)
        if return_aux:
            return logit, self.aux_head(h_seq[:, :-1, :])
        return logit


class CycleIndexedPostDecoder(nn.Module):
    """Tier C: Unrestricted cycle-indexed Gap-Guided Post-Decoders (C1 Logistic & C2 2-Layer MLP).

    Shares the EXACT same topological gap anchor as Tier B-Guided while allowing cycle-specific
    weights across every (t, a) coordinate to isolate temporal weight sharing vs cycle-indexed capacity.
    """

    def __init__(self, n_detectors: int, hidden_dim: int = 0) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.alpha_gap = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.beta_corr = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.alpha_raw_gap = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.bias_out = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        if hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Linear(n_detectors + 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        else:
            self.net = nn.Linear(n_detectors, 1)
            nn.init.zeros_(self.net.weight)
            nn.init.zeros_(self.net.bias)

    def forward(
        self, det_f32: torch.Tensor, gap_f32: torch.Tensor, corr_sign_f32: torch.Tensor
    ) -> torch.Tensor:
        g_norm = torch.tanh(gap_f32 / 8.0)
        corr_gap_bounded = corr_sign_f32 * torch.tanh(torch.abs(gap_f32) / 6.0)
        base = (
            self.alpha_gap * corr_gap_bounded
            + self.beta_corr * corr_sign_f32
            + self.alpha_raw_gap * g_norm
            + self.bias_out
        )
        if self.hidden_dim > 0:
            disagree = ((gap_f32 * corr_sign_f32) < 0.0).to(gap_f32.dtype).unsqueeze(-1)
            x = torch.cat([det_f32, g_norm.unsqueeze(-1), corr_sign_f32.unsqueeze(-1), disagree], dim=-1)
            return base + self.net(x).squeeze(-1)
        return base + self.net(det_f32).squeeze(-1)


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _convert_extra_tensor(extra_u8_t: torch.Tensor, has_raw: bool, has_frame: bool) -> torch.Tensor:
    """Convert uint8 extra channel tensor (on CPU or CUDA) to normalized float32 tensor."""
    if extra_u8_t.shape[-1] == 0:
        return torch.zeros(extra_u8_t.shape, dtype=torch.float32, device=extra_u8_t.device)
    out = torch.zeros(extra_u8_t.shape, dtype=torch.float32, device=extra_u8_t.device)
    c = 0
    if has_raw:
        out[:, :, :, c] = 2.0 * extra_u8_t[:, :, :, c].to(torch.float32) - 1.0
        c += 1
    if has_frame:
        raw_f = extra_u8_t[:, :, :, c]
        out[:, :, :, c] = torch.where(
            raw_f == 1,
            torch.tensor(-1.0, device=extra_u8_t.device),
            torch.where(
                raw_f == 2,
                torch.tensor(1.0, device=extra_u8_t.device),
                torch.tensor(0.0, device=extra_u8_t.device),
            ),
        )
    return out


def pretrain_co_gru_on_twin(
    model: GapGuidedCoGRU,
    d_seq_u8: np.ndarray,
    extra_u8: np.ndarray,
    gap_f32: np.ndarray,
    corr_u8: np.ndarray,
    obs_u8: np.ndarray,
    has_raw: bool,
    has_frame: bool,
    seed: int,
    steps: int = 400,
    batch_size: int = 512,
    lr: float = 2.5e-3,
    aux_weight: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Pretrain GapGuidedCoGRU once per (d, basis) on synthetic asymmetric-readout twin (CPU or CUDA)."""
    dev = _get_device()
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    n_tot = d_seq_u8.shape[0]

    model = model.to(dev)
    d_all = torch.from_numpy(d_seq_u8).to(dev)
    ex_all = torch.from_numpy(extra_u8).to(dev)
    g_all = torch.from_numpy(gap_f32).to(dev)
    c_all = torch.from_numpy(2.0 * corr_u8.astype(np.float32) - 1.0).to(dev)
    y_all = torch.from_numpy(obs_u8.astype(np.float32)).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    model.train()
    for _ in range(steps):
        idx = torch.from_numpy(rng.integers(0, n_tot, size=batch_size)).to(dev, dtype=torch.long)
        db = d_all[idx].to(torch.float32)
        eb = _convert_extra_tensor(ex_all[idx], has_raw, has_frame)
        gb = g_all[idx]
        cb = c_all[idx]
        yb = y_all[idx]

        opt.zero_grad(set_to_none=True)
        logit, aux_logits = model(db, eb, gb, cb, return_aux=True, anchor_drop_prob=0.5)
        loss_main = F.binary_cross_entropy_with_logits(logit, yb)
        loss_aux = F.binary_cross_entropy_with_logits(aux_logits, db[:, 1:, :])
        loss = loss_main + aux_weight * loss_aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    # Reset anchor scalars to calibrated soft MWPM-2p parity before hardware fine-tuning
    with torch.no_grad():
        model.alpha_gap.fill_(0.8)
        model.beta_corr.fill_(0.6)
        model.alpha_raw_gap.fill_(0.0)
        model.bias_out.fill_(0.0)
        nn.init.zeros_(model.res_head[-1].weight)
        nn.init.zeros_(model.res_head[-1].bias)

    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def finetune_and_eval_co_gru(
    init_state: dict[str, torch.Tensor],
    n_ancillas: int,
    adj_norm: np.ndarray,
    d_seq_u8: np.ndarray,
    extra_u8: np.ndarray,
    gap_f32: np.ndarray,
    corr_u8: np.ndarray,
    obs_u8: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    has_raw: bool,
    has_frame: bool,
    seed: int,
    steps: int = 160,
    batch_size: int = 512,
    lr: float = 2.5e-3,
    l2_anchor: float = 1e-4,
    val_every: int = 40,
    hidden_dim: int = 64,
    gpu_cache: dict[str, torch.Tensor] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fine-tune GapGuidedCoGRU from paired pretrained checkpoint with L2 anchor & val early stopping."""
    dev = _get_device()
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    n_extra = int(extra_u8.shape[-1])
    model = GapGuidedCoGRU(n_ancillas, adj_norm, hidden_dim=hidden_dim, n_extra_channels=n_extra).to(dev)
    model.load_state_dict(init_state)

    anchor_params = {k: v.detach().clone() for k, v in model.named_parameters()}
    if gpu_cache is not None:
        d_all = gpu_cache["d_all"]
        ex_all = gpu_cache["ex_all"]
        g_all = gpu_cache["g_all"]
        c_all = gpu_cache["c_all"]
        y_all = gpu_cache["y_all"]
    else:
        d_all = torch.from_numpy(d_seq_u8).to(dev)
        ex_all = torch.from_numpy(extra_u8).to(dev)
        g_all = torch.from_numpy(gap_f32).to(dev)
        c_all = torch.from_numpy(2.0 * corr_u8.astype(np.float32) - 1.0).to(dev)
        y_all = torch.from_numpy(obs_u8.astype(np.float32)).to(dev)

    tr_t = torch.from_numpy(train_idx).to(dev, dtype=torch.long)
    va_t = torch.from_numpy(val_idx).to(dev, dtype=torch.long)
    te_t = torch.from_numpy(test_idx).to(dev, dtype=torch.long)

    def _eval_idx(eval_t: torch.Tensor) -> tuple[float, np.ndarray]:
        model.eval()
        bs_ev = 2048 if dev.type == "cuda" else 1024
        chunks = []
        with torch.no_grad():
            for s in range(0, len(eval_t), bs_ev):
                sl = eval_t[s : s + bs_ev]
                db = d_all[sl].to(torch.float32)
                eb = _convert_extra_tensor(ex_all[sl], has_raw, has_frame)
                chunks.append(model(db, eb, g_all[sl], c_all[sl]))
        logits_t = torch.cat(chunks, dim=0)
        bce = float(F.binary_cross_entropy_with_logits(logits_t, y_all[eval_t]).item())
        return bce, logits_t.detach().cpu().numpy()

    best_bce = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    n_tr = len(train_idx)

    for step in range(1, steps + 1):
        model.train()
        pick_np = rng.integers(0, n_tr, size=batch_size)
        pick = tr_t[torch.from_numpy(pick_np).to(dev, dtype=torch.long)]
        db = d_all[pick].to(torch.float32)
        eb = _convert_extra_tensor(ex_all[pick], has_raw, has_frame)
        gb = g_all[pick]
        cb = c_all[pick]
        yb = y_all[pick]

        opt.zero_grad(set_to_none=True)
        logit, aux_logits = model(db, eb, gb, cb, return_aux=True, anchor_drop_prob=0.20)
        loss = F.binary_cross_entropy_with_logits(logit, yb) + 0.15 * F.binary_cross_entropy_with_logits(
            aux_logits, db[:, 1:, :]
        )
        if l2_anchor > 0.0:
            reg = torch.tensor(0.0, dtype=torch.float32, device=dev)
            for name, p in model.named_parameters():
                reg = reg + torch.sum((p - anchor_params[name]) ** 2)
            loss = loss + l2_anchor * reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % val_every == 0 or step == steps:
            vbce, _ = _eval_idx(va_t)
            if vbce < best_bce:
                best_bce = vbce
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    _, te_logits = _eval_idx(te_t)
    te_preds = (te_logits > 0.0).astype(np.uint8)
    return te_preds, te_logits


def finetune_and_eval_co_gru_multiround(
    init_state: dict[str, torch.Tensor],
    n_ancillas: int,
    adj_norm: np.ndarray,
    round_bundles: list[dict[str, np.ndarray]],
    fold_idx: int,
    has_raw: bool,
    has_frame: bool,
    seed: int,
    steps: int = 240,
    batch_size: int = 512,
    lr: float = 2.5e-3,
    l2_anchor: float = 1e-4,
    val_every: int = 60,
    hidden_dim: int = 64,
) -> list[np.ndarray]:
    """Tier B2: Multi-round per-patch fine-tuning pooling training folds across durations (CPU or CUDA)."""
    dev = _get_device()
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    n_extra = int(round_bundles[0]["extra_u8"].shape[-1])
    model = GapGuidedCoGRU(n_ancillas, adj_norm, hidden_dim=hidden_dim, n_extra_channels=n_extra).to(dev)
    model.load_state_dict(init_state)
    anchor_params = {k: v.detach().clone() for k, v in model.named_parameters()}
    n_r = len(round_bundles)

    # Pre-stage bundles on dev
    dev_bundles = []
    for b_dict in round_bundles:
        dev_bundles.append(
            {
                "d": torch.from_numpy(b_dict["d_seq_u8"]).to(dev),
                "ex": torch.from_numpy(b_dict["extra_u8"]).to(dev),
                "g": torch.from_numpy(b_dict["gap_f32"]).to(dev),
                "c": torch.from_numpy(2.0 * b_dict["corr_u8"].astype(np.float32) - 1.0).to(dev),
                "y": torch.from_numpy(b_dict["obs_u8"].astype(np.float32)).to(dev),
                "tr": torch.from_numpy(b_dict["train_folds"][fold_idx]).to(dev, dtype=torch.long),
                "va": torch.from_numpy(b_dict["val_folds"][fold_idx]).to(dev, dtype=torch.long),
                "te": torch.from_numpy(b_dict["test_folds"][fold_idx]).to(dev, dtype=torch.long),
            }
        )

    def _eval_bundle(bd: dict[str, torch.Tensor], ids_t: torch.Tensor) -> tuple[float, np.ndarray]:
        model.eval()
        bs_ev = 2048 if dev.type == "cuda" else 1024
        chunks = []
        with torch.no_grad():
            for s in range(0, len(ids_t), bs_ev):
                sl = ids_t[s : s + bs_ev]
                db = bd["d"][sl].to(torch.float32)
                eb = _convert_extra_tensor(bd["ex"][sl], has_raw, has_frame)
                chunks.append(model(db, eb, bd["g"][sl], bd["c"][sl]))
        lg = torch.cat(chunks, dim=0)
        bce = float(F.binary_cross_entropy_with_logits(lg, bd["y"][ids_t]).item())
        return bce, lg.detach().cpu().numpy()

    def _val_mean() -> float:
        return float(np.mean([_eval_bundle(bd, bd["va"])[0] for bd in dev_bundles]))

    best_bce = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)

    for step in range(1, steps + 1):
        model.train()
        bd = dev_bundles[int(rng.integers(0, n_r))]
        tr_t = bd["tr"]
        pick = tr_t[torch.from_numpy(rng.integers(0, len(tr_t), size=batch_size)).to(dev, dtype=torch.long)]
        db = bd["d"][pick].to(torch.float32)
        eb = _convert_extra_tensor(bd["ex"][pick], has_raw, has_frame)
        opt.zero_grad(set_to_none=True)
        lg, aux = model(db, eb, bd["g"][pick], bd["c"][pick], return_aux=True, anchor_drop_prob=0.20)
        loss = F.binary_cross_entropy_with_logits(lg, bd["y"][pick]) + 0.15 * F.binary_cross_entropy_with_logits(
            aux, db[:, 1:, :]
        )
        if l2_anchor > 0.0:
            reg = torch.tensor(0.0, dtype=torch.float32, device=dev)
            for name, p in model.named_parameters():
                reg = reg + torch.sum((p - anchor_params[name]) ** 2)
            loss = loss + l2_anchor * reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % val_every == 0 or step == steps:
            vb = _val_mean()
            if vb < best_bce:
                best_bce = vb
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    out_preds: list[np.ndarray] = []
    for bd in dev_bundles:
        _, lg = _eval_bundle(bd, bd["te"])
        out_preds.append((lg > 0.0).astype(np.uint8))
    return out_preds


def train_and_eval_cycle_indexed(
    det_u8: np.ndarray,
    gap_f32: np.ndarray,
    corr_u8: np.ndarray,
    obs_u8: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    hidden_dim: int = 0,
    steps: int = 160,
    batch_size: int = 512,
    lr: float = 3e-3,
    weight_decay: float = 1e-3,
    val_every: int = 40,
    gpu_cache: dict[str, torch.Tensor] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Train & evaluate Tier C cycle-indexed Gap-Guided Post-Decoder (C1 Logistic or C2 MLP, CPU or CUDA)."""
    dev = _get_device()
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    model = CycleIndexedPostDecoder(det_u8.shape[1], hidden_dim=hidden_dim).to(dev)

    if gpu_cache is not None:
        x_all = gpu_cache["det_all"]
        g_all = gpu_cache["g_all"]
        c_all = gpu_cache["c_all"]
        y_all = gpu_cache["y_all"]
    else:
        x_all = torch.from_numpy(det_u8).to(dev)
        g_all = torch.from_numpy(gap_f32).to(dev)
        c_all = torch.from_numpy(2.0 * corr_u8.astype(np.float32) - 1.0).to(dev)
        y_all = torch.from_numpy(obs_u8.astype(np.float32)).to(dev)

    tr_t = torch.from_numpy(train_idx).to(dev, dtype=torch.long)
    va_t = torch.from_numpy(val_idx).to(dev, dtype=torch.long)
    te_t = torch.from_numpy(test_idx).to(dev, dtype=torch.long)

    def _eval(eval_t: torch.Tensor) -> tuple[float, np.ndarray]:
        model.eval()
        bs_ev = 4096 if dev.type == "cuda" else 2048
        chunks = []
        with torch.no_grad():
            for s in range(0, len(eval_t), bs_ev):
                sl = eval_t[s : s + bs_ev]
                chunks.append(model(x_all[sl].to(torch.float32), g_all[sl], c_all[sl]))
        lg = torch.cat(chunks, dim=0)
        bce = float(F.binary_cross_entropy_with_logits(lg, y_all[eval_t]).item())
        return bce, lg.detach().cpu().numpy()

    best_bce = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    n_tr = len(train_idx)

    for step in range(1, steps + 1):
        model.train()
        pick = tr_t[torch.from_numpy(rng.integers(0, n_tr, size=batch_size)).to(dev, dtype=torch.long)]
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(
            model(x_all[pick].to(torch.float32), g_all[pick], c_all[pick]), y_all[pick]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % val_every == 0 or step == steps:
            vbce, _ = _eval(va_t)
            if vbce < best_bce:
                best_bce = vbce
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    _, te_logits = _eval(te_t)
    return (te_logits > 0.0).astype(np.uint8), te_logits


def pretrain_and_finetune_standalone_b0(
    twin_d_u8: np.ndarray,
    twin_obs_u8: np.ndarray,
    hw_d_u8: np.ndarray,
    hw_obs_u8: np.ndarray,
    n_ancillas: int,
    adj_norm: np.ndarray,
    splits_folds: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    seed: int,
    pretrain_steps: int = 600,
    ft_steps: int = 250,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Tier B0: Pretrain pure standalone GRU+Aux on synthetic twin at d=3 and fine-tune across splits (CPU or CUDA)."""
    dev = _get_device()
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    base_model = StandaloneConvGRU(n_ancillas, adj_norm, hidden_dim=128).to(dev)
    opt = torch.optim.AdamW(base_model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, total_steps=pretrain_steps, pct_start=0.1)
    n_tw = twin_d_u8.shape[0]
    tw_d = torch.from_numpy(twin_d_u8).to(dev)
    tw_y = torch.from_numpy(twin_obs_u8.astype(np.float32)).to(dev)

    base_model.train()
    for _ in range(pretrain_steps):
        idx = torch.from_numpy(rng.integers(0, n_tw, size=batch_size)).to(dev, dtype=torch.long)
        db = tw_d[idx].to(torch.float32)
        yb = tw_y[idx]
        opt.zero_grad(set_to_none=True)
        logit, aux = base_model(db, return_aux=True)
        loss = F.binary_cross_entropy_with_logits(logit, yb) + 0.3 * F.binary_cross_entropy_with_logits(
            aux, db[:, 1:, :]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()
        sched.step()

    init_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    hw_d = torch.from_numpy(hw_d_u8).to(dev)
    hw_y = torch.from_numpy(hw_obs_u8.astype(np.float32)).to(dev)
    out_preds: dict[str, np.ndarray] = {}

    for sp_name, fold_list in splits_folds.items():
        preds = np.zeros(hw_d_u8.shape[0], dtype=np.uint8)
        for f_id, (tr_i, va_i, te_i) in enumerate(fold_list):
            torch.manual_seed(seed + f_id * 17)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed + f_id * 17)
            frng = np.random.default_rng(seed + f_id * 17)
            m = StandaloneConvGRU(n_ancillas, adj_norm, hidden_dim=128).to(dev)
            m.load_state_dict(init_state)
            tr_t = torch.from_numpy(tr_i).to(dev, dtype=torch.long)
            va_t = torch.from_numpy(va_i).to(dev, dtype=torch.long)
            te_t = torch.from_numpy(te_i).to(dev, dtype=torch.long)

            def _ev(ids_t: torch.Tensor, mod: StandaloneConvGRU = m) -> tuple[float, np.ndarray]:
                mod.eval()
                bs_ev = 2048 if dev.type == "cuda" else 1024
                chunks = []
                with torch.no_grad():
                    for s in range(0, len(ids_t), bs_ev):
                        sl = ids_t[s : s + bs_ev]
                        chunks.append(mod(hw_d[sl].to(torch.float32)))
                lg = torch.cat(chunks, dim=0)
                bce = float(F.binary_cross_entropy_with_logits(lg, hw_y[ids_t]).item())
                return bce, lg.detach().cpu().numpy()

            best_bce, _ = _ev(va_t)
            best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}
            fopt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4)
            fsched = torch.optim.lr_scheduler.OneCycleLR(fopt, max_lr=1.5e-3, total_steps=ft_steps, pct_start=0.1)
            for stp in range(1, ft_steps + 1):
                m.train()
                pk = tr_t[torch.from_numpy(frng.integers(0, len(tr_i), size=batch_size)).to(dev, dtype=torch.long)]
                db = hw_d[pk].to(torch.float32)
                yb = hw_y[pk]
                fopt.zero_grad(set_to_none=True)
                lg, aux = m(db, return_aux=True)
                loss = F.binary_cross_entropy_with_logits(lg, yb) + 0.1 * F.binary_cross_entropy_with_logits(
                    aux, db[:, 1:, :]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                fopt.step()
                fsched.step()
                if stp % 50 == 0 or stp == ft_steps:
                    vb, _ = _ev(va_t)
                    if vb < best_bce:
                        best_bce = vb
                        best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}
            m.load_state_dict(best_st)
            _, te_lg = _ev(te_t)
            preds[te_i] = (te_lg > 0.0).astype(np.uint8)
        out_preds[sp_name] = preds
    return out_preds
