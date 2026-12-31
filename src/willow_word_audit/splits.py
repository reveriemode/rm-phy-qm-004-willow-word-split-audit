"""Deterministic matched-budget split engine over Willow's 10 x 5,000-shot blocks
and 40 elementary 1,250-shot sub-blocks H_{b, h, e}."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_SHOTS = 50000
N_BLOCKS = 10
BLOCK_SIZE = 5000
HALF_SIZE = 2500


@dataclass(frozen=True)
class FoldSpec:
    fold_id: int
    train_idx: np.ndarray  # int32 indices for fitting (20k neural / 25k DEM)
    val_idx: np.ndarray  # int32 indices for early stopping (5k neural; empty for DEM-only)
    test_idx: np.ndarray  # int32 held-out evaluation indices
    train_subblocks: tuple[int, ...]  # subset of 0..39 for O(1) Tier A sufficient stats


@dataclass(frozen=True)
class SplitSpec:
    name: str
    n_fit_total: int
    n_test_total: int
    is_in_sample: bool
    folds: tuple[FoldSpec, ...]


def subblock_id(block: int, half: int, parity: int) -> int:
    """Map (block in 0..9, half in {0,1}, parity in {0=even,1=odd}) -> subblock id 0..39."""
    return block * 4 + half * 2 + parity


def build_subblock_masks(n_shots: int = N_SHOTS) -> list[np.ndarray]:
    """Return 40 disjoint elementary index arrays of length 1,250 each."""
    assert n_shots == N_SHOTS
    out: list[np.ndarray] = []
    for b in range(N_BLOCKS):
        b0 = b * BLOCK_SIZE
        for h in range(2):
            h0 = b0 + h * HALF_SIZE
            h1 = h0 + HALF_SIZE
            idx = np.arange(h0, h1, dtype=np.int32)
            out.append(idx[0::2])  # parity 0 (even)
            out.append(idx[1::2])  # parity 1 (odd)
    return out


def _stratified_block_split_4_1(block_indices: list[np.ndarray], mode: str = "even_step") -> tuple[np.ndarray, np.ndarray]:
    """Split each block's available shots 80/20 into train and val cleanly."""
    tr_parts: list[np.ndarray] = []
    va_parts: list[np.ndarray] = []
    for arr in block_indices:
        n = len(arr)
        n_va = n // 5
        if mode == "contiguous_mid":
            # Contiguous chronological validation slice inside each half-block (Neon P0-6 for S3)
            s = (n - n_va) // 2
            va = arr[s : s + n_va]
            tr = np.concatenate([arr[:s], arr[s + n_va :]])
        else:
            # Deterministic evenly spaced 1-in-5 validation slice
            mask = np.zeros(n, dtype=bool)
            mask[2::5] = True
            va = arr[mask][:n_va]
            tr = arr[~mask]
            if len(va) < n_va:
                extra = n_va - len(va)
                va = np.concatenate([va, tr[-extra:]])
                tr = tr[:-extra]
        tr_parts.append(tr)
        va_parts.append(va)
    return np.concatenate(tr_parts).astype(np.int32), np.concatenate(va_parts).astype(np.int32)


def _subblock_indices(sbs: list[np.ndarray], sb_ids: tuple[int, ...]) -> np.ndarray:
    return np.sort(np.concatenate([sbs[i] for i in sb_ids])).astype(np.int32)


def build_split_indices(split_name: str, random_seed: int = 42) -> SplitSpec:
    """Construct exact, verified FoldSpecs for all pre-specified Willow evaluation splits.

    Split ladder:
      - S0_50k: In-sample 50k (1 fold, reproduces Takou et al. 2026)
      - S0_25k: In-sample 25k (2 folds: Even->Even, Odd->Odd, matched 25k budget)
      - S1_even_odd: Interleaved Even/Odd (2 folds, 25k fit [20k tr + 5k val] -> 50k OOF)
      - S2_random_perm: Uniform permutation seed=42 (2 folds, 25k fit -> 50k OOF, GSMD style)
      - S3_intra_block: First-2500 vs Last-2500 per block (2 folds, 25k fit -> 50k OOF)
      - S4_lco: Leave-Complement-Out even blocks {0,2,4,6,8} vs odd {1,3,5,7,9} (2 folds, 25k -> 50k)
      - S45_lso: Leave-Straddle-Out time-matched placebo {1,2},{3,4},{5,6},{7,8},{9,0} (5 folds, 25k -> 50k)
      - S5_lopo_25k: Leave-One-Pair-Out matched 25k budget {0,1}..{8,9} (5 folds, 25k -> 50k)
      - S5_lopo_40k: Leave-One-Pair-Out full 40k budget (5 folds, 40k -> 50k)
      - S5_lopo_nested: 3 pairs (20k) train + 1 disjoint pair (5k) val -> 5th pair (10k) test (5 folds)
      - S6_chrono: Disjoint-pair chronological {0,1} <-> {3,4} (2 folds, 20k fit -> 40k test)
      - S6_nonchrono: Disjoint-pair non-chronological control {0,3} <-> {1,4} (2 folds, 20k -> 40k)
      - S6_midpoint: Naive 25k/25k midpoint 0..24999 <-> 25000..49999 (straddles Pair 2!)
    """
    sbs = build_subblock_masks(N_SHOTS)
    all_idx = np.arange(N_SHOTS, dtype=np.int32)

    if split_name == "S0_50k":
        all_sb = tuple(range(40))
        tr, va = _stratified_block_split_4_1([all_idx[b * 5000 : (b + 1) * 5000] for b in range(10)])
        return SplitSpec("S0_50k", 50000, 50000, True, (FoldSpec(0, tr, va, all_idx, all_sb),))

    if split_name == "S0_25k":
        folds = []
        for f, par in enumerate((0, 1)):
            sb_ids = tuple(subblock_id(b, h, par) for b in range(10) for h in range(2))
            idx = _subblock_indices(sbs, sb_ids)
            per_b = [idx[b * 2500 : (b + 1) * 2500] for b in range(10)]
            tr, va = _stratified_block_split_4_1(per_b)
            folds.append(FoldSpec(f, tr, va, idx, sb_ids))
        return SplitSpec("S0_25k", 25000, 50000, True, tuple(folds))

    if split_name == "S1_even_odd":
        folds = []
        for f, (tr_par, te_par) in enumerate(((0, 1), (1, 0))):
            tr_sb = tuple(subblock_id(b, h, tr_par) for b in range(10) for h in range(2))
            te_sb = tuple(subblock_id(b, h, te_par) for b in range(10) for h in range(2))
            fit_idx = _subblock_indices(sbs, tr_sb)
            te_idx = _subblock_indices(sbs, te_sb)
            per_b = [fit_idx[b * 2500 : (b + 1) * 2500] for b in range(10)]
            tr, va = _stratified_block_split_4_1(per_b)
            folds.append(FoldSpec(f, tr, va, te_idx, tr_sb))
        return SplitSpec("S1_even_odd", 25000, 50000, False, tuple(folds))

    if split_name == "S2_random_perm":
        rng = np.random.RandomState(random_seed)
        perm = rng.permutation(N_SHOTS).astype(np.int32)
        p0, p1 = np.sort(perm[:25000]), np.sort(perm[25000:])
        folds = []
        for f, (fit_arr, te_arr) in enumerate(((p0, p1), (p1, p0))):
            # 20k train + 5k val deterministically from fit_arr
            va = fit_arr[2::5][:5000]
            mask = np.ones(len(fit_arr), dtype=bool)
            mask[2::5] = False
            tr = fit_arr[mask][:20000]
            folds.append(FoldSpec(f, tr, va, te_arr, ()))
        return SplitSpec("S2_random_perm", 25000, 50000, False, tuple(folds))

    if split_name == "S3_intra_block":
        folds = []
        for f, (tr_h, te_h) in enumerate(((0, 1), (1, 0))):
            tr_sb = tuple(subblock_id(b, tr_h, p) for b in range(10) for p in (0, 1))
            te_sb = tuple(subblock_id(b, te_h, p) for b in range(10) for p in (0, 1))
            fit_idx = _subblock_indices(sbs, tr_sb)
            te_idx = _subblock_indices(sbs, te_sb)
            per_b = [fit_idx[b * 2500 : (b + 1) * 2500] for b in range(10)]
            tr, va = _stratified_block_split_4_1(per_b, mode="contiguous_mid")
            folds.append(FoldSpec(f, tr, va, te_idx, tr_sb))
        return SplitSpec("S3_intra_block", 25000, 50000, False, tuple(folds))

    if split_name == "S4_lco":
        folds = []
        even_b = (0, 2, 4, 6, 8)
        odd_b = (1, 3, 5, 7, 9)
        for f, (tr_bs, te_bs) in enumerate(((even_b, odd_b), (odd_b, even_b))):
            tr_sb = tuple(subblock_id(b, h, p) for b in tr_bs for h in (0, 1) for p in (0, 1))
            te_sb = tuple(subblock_id(b, h, p) for b in te_bs for h in (0, 1) for p in (0, 1))
            per_b = [all_idx[b * 5000 : (b + 1) * 5000] for b in tr_bs]
            tr, va = _stratified_block_split_4_1(per_b)
            te_idx = _subblock_indices(sbs, te_sb)
            folds.append(FoldSpec(f, tr, va, te_idx, tr_sb))
        return SplitSpec("S4_lco", 25000, 50000, False, tuple(folds))

    if split_name in ("S45_lso", "S5_lopo_25k", "S5_lopo_40k", "S5_lopo_nested"):
        if split_name == "S45_lso":
            holdout_pairs = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 0))
        else:
            holdout_pairs = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))

        folds = []
        for f, te_bs in enumerate(holdout_pairs):
            tr_bs = tuple(b for b in range(10) if b not in te_bs)
            te_sb = tuple(subblock_id(b, h, p) for b in te_bs for h in (0, 1) for p in (0, 1))
            te_idx = _subblock_indices(sbs, te_sb)

            if split_name == "S5_lopo_40k":
                tr_sb = tuple(subblock_id(b, h, p) for b in tr_bs for h in (0, 1) for p in (0, 1))
                per_b = [all_idx[b * 5000 : (b + 1) * 5000] for b in tr_bs]
                tr, va = _stratified_block_split_4_1(per_b)
                folds.append(FoldSpec(f, tr, va, te_idx, tr_sb))
            elif split_name == "S5_lopo_nested":
                # 3 pairs (20k evenly spaced from 30k) train + 1 disjoint pair (5k evenly spaced from 10k) val
                rem_pairs = [k for k in range(5) if k != f]
                val_pair = rem_pairs[(f) % 4]
                tr_pairs = [k for k in rem_pairs if k != val_pair]
                val_bs = (2 * val_pair, 2 * val_pair + 1)
                tr_pair_bs = tuple(b for k in tr_pairs for b in (2 * k, 2 * k + 1))
                # 20,000 evenly spaced from 30,000 (keep 2 of every 3 shots -> exact 20,000!)
                tr_pool = np.concatenate([all_idx[b * 5000 : (b + 1) * 5000] for b in tr_pair_bs])
                keep_mask = (np.arange(len(tr_pool)) % 3) != 2
                tr = tr_pool[keep_mask][:20000].astype(np.int32)
                # 5,000 evenly spaced from 10,000 val pair (even shots -> exact 5,000!)
                va_pool = np.concatenate([all_idx[b * 5000 : (b + 1) * 5000] for b in val_bs])
                va = va_pool[0::2].astype(np.int32)
                # For Tier A nested subblocks: all 6 train blocks = 24 subblocks (30k) or 16 subblocks (20k)
                tr_sb = tuple(subblock_id(b, h, p) for b in tr_pair_bs for h in (0, 1) for p in (0, 1))
                folds.append(FoldSpec(f, tr, va, te_idx, tr_sb))
            else:
                # Matched 25,000 fit budget across 8 training blocks = 3,125 evenly spaced shots per block!
                # Exact 50/50 complement balance and uniform coverage across both halves of each block.
                # Note: 3,125 * 8 = 25,000; 2,500 train + 625 val per block = 20,000 train + 5,000 val!
                tr_list: list[np.ndarray] = []
                va_list: list[np.ndarray] = []
                for b in tr_bs:
                    b_arr = all_idx[b * 5000 : (b + 1) * 5000]
                    # Take 5 of every 8 shots -> exact 3,125 shots per block!
                    sel = b_arr[(np.arange(5000) % 8) < 5]
                    assert len(sel) == 3125
                    # 4 train + 1 val of every 5 selected -> exact 2,500 train + 625 val per block!
                    va_m = (np.arange(3125) % 5) == 2
                    tr_list.append(sel[~va_m])
                    va_list.append(sel[va_m])
                tr = np.concatenate(tr_list).astype(np.int32)
                va = np.concatenate(va_list).astype(np.int32)
                # Subblock tuple for fast 20k approximation (unused when exact 25k indices are used)
                tr_sb = tuple(subblock_id(b, h, 0) for b in tr_bs for h in (0, 1))
                folds.append(FoldSpec(f, tr, va, te_idx, tr_sb))

        n_fit = 40000 if split_name == "S5_lopo_40k" else 25000
        return SplitSpec(split_name, n_fit, 50000, False, tuple(folds))

    if split_name in ("S6_chrono", "S6_nonchrono"):
        # Matched 20,000 fit (16k train + 4k val, 2 pairs) -> 40,000 paired test on Pairs {0,1,3,4}!
        if split_name == "S6_chrono":
            pair_folds = (((0, 1, 2, 3), (6, 7, 8, 9)), ((6, 7, 8, 9), (0, 1, 2, 3)))
        else:
            pair_folds = (((0, 1, 6, 7), (2, 3, 8, 9)), ((2, 3, 8, 9), (0, 1, 6, 7)))
        folds = []
        for f, (tr_bs, te_bs) in enumerate(pair_folds):
            tr_sb = tuple(subblock_id(b, h, p) for b in tr_bs for h in (0, 1) for p in (0, 1))
            te_sb = tuple(subblock_id(b, h, p) for b in te_bs for h in (0, 1) for p in (0, 1))
            per_b = [all_idx[b * 5000 : (b + 1) * 5000] for b in tr_bs]
            tr, va = _stratified_block_split_4_1(per_b)
            te_idx = _subblock_indices(sbs, te_sb)
            folds.append(FoldSpec(f, tr, va, te_idx, tr_sb))
        return SplitSpec(split_name, 20000, 40000, False, tuple(folds))

    if split_name == "S6_midpoint":
        # Naive 25k/25k split straddling Pair 2 (Block 4 in fold 0 train, Block 5 in fold 0 test)
        folds = []
        for f, (tr_bs, te_bs) in enumerate((((0, 1, 2, 3, 4), (5, 6, 7, 8, 9)), ((5, 6, 7, 8, 9), (0, 1, 2, 3, 4)))):
            tr_sb = tuple(subblock_id(b, h, p) for b in tr_bs for h in (0, 1) for p in (0, 1))
            te_sb = tuple(subblock_id(b, h, p) for b in te_bs for h in (0, 1) for p in (0, 1))
            per_b = [all_idx[b * 5000 : (b + 1) * 5000] for b in tr_bs]
            tr, va = _stratified_block_split_4_1(per_b)
            te_idx = _subblock_indices(sbs, te_sb)
            folds.append(FoldSpec(f, tr, va, te_idx, tr_sb))
        return SplitSpec("S6_midpoint", 25000, 50000, False, tuple(folds))

    raise ValueError(f"Unknown split_name: {split_name}")
