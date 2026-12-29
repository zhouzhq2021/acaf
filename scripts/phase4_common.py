"""Shared helpers, constants, and statistical utilities for Phase 4 Stage 2 & 3."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from ase import Atoms
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]

# Locked chemically diverse 3 x 5 sequential crystal sequences (strictly disjoint from all 8 physics_subset crystals).
SEQUENTIAL_SEQUENCES: dict[str, list[str]] = {
    "seq1": ["mp-2534", "mp-2160", "mp-924130", "mp-23116", "mp-1317"],
    "seq2": ["mp-7943", "mp-691", "mp-16897", "mp-8911", "mp-29138"],
    "seq3": ["mp-570753", "mp-21246", "mp-27948", "mp-9571", "mp-866132"],
}

# Unseen held-out phonon crystals (subset of physics_subset with exact DFT phonopy.yaml).
UNSEEN_PHONON_CRYSTALS: list[str] = ["mp-1201", "mp-19941", "mp-9566", "mp-9919", "mp-2612"]

# 5 diverse crystals for 3-backbone Q spectral anatomy.
SPECTRUM_CRYSTALS: list[str] = ["mp-1201", "mp-2160", "mp-1883", "mp-2534", "mp-19941"]

# Locked Stage 2 closed-loop hyperparameters (frozen strictly from dev).
LOCKED_BETA: float = 0.50
LOCKED_P_RES: int = 50
LOCKED_GAMMA: float = 200.0
LOCKED_MAX_RESTORE_RATIO: float | None = None

# Exact matched seeds on 20-crystal cross-backbone benchmarks (matches wave1b).
CROSS_BACKBONE_FIVE_SEED_TASKS: set[str] = {"mp-1079541", "mp-19941"}


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def is_ok_json(fp: Path, **match_fields) -> bool:
    if not fp.exists():
        return False
    try:
        d = json.loads(fp.read_text())
        if d.get("status") != "ok":
            return False
        for k, v in match_fields.items():
            if k not in d:
                return False
            if isinstance(v, int):
                if int(d[k]) != v:
                    return False
            elif d[k] != v:
                return False
        return True
    except Exception:
        return False


def evaluate_mptrj_dft(ev, holdout_frames: Sequence[Atoms], batch_size: int = 8) -> dict[str, float]:
    """Evaluate exact MPtrj holdout DFT Energy MAE (meV/atom, no offset refit) and pooled Force MAE (meV/A)."""
    e_errs: list[float] = []
    f_errs: list[np.ndarray] = []
    for i in range(0, len(holdout_frames), batch_size):
        sub = holdout_frames[i : i + batch_size]
        b = ev.collate(sub)
        ep, fp = ev.predict_energies_and_forces(b, create_graph=False, training=False)
        ep_np = ep.detach().cpu().numpy().astype(np.float64)
        fp_np = fp.detach().cpu().numpy().astype(np.float64)
        off = 0
        for j, atoms in enumerate(sub):
            n = len(atoms)
            e_ref = float(atoms.get_potential_energy())
            f_ref = np.asarray(atoms.get_forces(), dtype=np.float64)
            e_errs.append(abs(float(ep_np[j]) - e_ref) / n * 1000.0)
            f_errs.append(np.abs(fp_np[off : off + n] - f_ref).reshape(-1) * 1000.0)
            off += n
    all_f = np.concatenate(f_errs)
    return {
        "mptrj_dft_e_mae_mev_atom": float(np.mean(e_errs)),
        "mptrj_dft_f_mae_mev_a": float(np.mean(all_f)),
        "mptrj_dft_n_frames": int(len(holdout_frames)),
        "mptrj_dft_n_force_components": int(all_f.size),
    }


def compute_frozen_mptrj_dft(
    ev,
    holdout_frames: Sequence[Atoms],
    batch_size: int = 8,
) -> dict[str, float]:
    """Compute frozen teacher MPtrj holdout DFT E/F MAE baseline."""
    return evaluate_mptrj_dft(ev, holdout_frames, batch_size=batch_size)


def hierarchical_bootstrap_ci(
    crystal_seed_values: dict[str, list[float]],
    *,
    n_boot: int = 10000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Two-stage hierarchical bootstrap 95% CI (resample crystals, then matched seeds within each)."""
    crystals = sorted(crystal_seed_values.keys())
    n_c = len(crystals)
    arr_list = [np.asarray(crystal_seed_values[c], dtype=np.float64) for c in crystals]
    obs = float(np.mean([float(np.mean(a)) for a in arr_list]))
    rng = np.random.default_rng(seed)

    # Vectorize cleanly when all crystals have equal seed counts.
    lens = {a.size for a in arr_list}
    if len(lens) == 1:
        k_s = arr_list[0].size
        mat = np.stack(arr_list, axis=0)  # (n_c, k_s)
        boot_means = np.empty(n_boot, dtype=np.float64)
        chunk = 1000
        for start in range(0, n_boot, chunk):
            bs = min(chunk, n_boot - start)
            c_idx = rng.integers(0, n_c, size=(bs, n_c))
            s_idx = rng.integers(0, k_s, size=(bs, n_c, k_s))
            picked = mat[c_idx[:, :, None], s_idx]
            boot_means[start : start + bs] = picked.mean(axis=(1, 2))
    else:
        boot_means = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            c_idx = rng.integers(0, n_c, size=n_c)
            vals = []
            for ci in c_idx:
                a = arr_list[ci]
                si = rng.integers(0, a.size, size=a.size)
                vals.append(float(np.mean(a[si])))
            boot_means[b] = float(np.mean(vals))

    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {"mean": obs, "ci_low": lo, "ci_high": hi, "n_crystals": n_c}


def paired_wilcoxon_holm(
    ref_means: dict[str, float],
    comp_map: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Two-sided Wilcoxon signed-rank tests (ref - comp) with Holm-Bonferroni correction."""
    names = sorted(comp_map.keys())
    raw_p: dict[str, float] = {}
    out: dict[str, dict[str, float]] = {}
    for name in names:
        common = sorted(set(ref_means.keys()) & set(comp_map[name].keys()))
        diffs = np.array([ref_means[c] - comp_map[name][c] for c in common], dtype=np.float64)
        if diffs.size == 0 or np.allclose(diffs, 0.0):
            p = 1.0
        else:
            p = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
        raw_p[name] = p
        ties = 0
        wins = 0
        losses = 0
        for c in common:
            comp_v = comp_map[name][c]
            d = ref_means[c] - comp_v
            tol = max(0.05, 0.01 * abs(comp_v))
            if abs(d) <= tol:
                ties += 1
            elif d < 0:
                wins += 1
            else:
                losses += 1
        out[name] = {
            "n": len(common),
            "mean_diff_ref_minus_comp": float(np.mean(diffs)) if diffs.size else 0.0,
            "median_diff_ref_minus_comp": float(np.median(diffs)) if diffs.size else 0.0,
            "p_raw": p,
            "wins_lower_better": wins,
            "ties": ties,
            "losses_lower_better": losses,
        }

    # Holm-Bonferroni step-down adjustment.
    order = sorted(names, key=lambda n: raw_p[n])
    m = len(order)
    running_max = 0.0
    for rank, name in enumerate(order):
        adj = min(1.0, (m - rank) * raw_p[name])
        running_max = max(running_max, adj)
        out[name]["p_holm"] = running_max
    return out


def compute_q_spectrum_stats(J: "torch.Tensor", k_energy: int, k_force: int) -> dict:
    """Compute singular-value spectrum, effective rank (participation ratio), damping, and principal angles."""
    import torch

    Q = J.detach().to(torch.float64)
    QE = Q[:k_energy]
    QF = Q[k_energy : k_energy + k_force]

    def _spec_info(M: torch.Tensor) -> dict:
        s = torch.linalg.svdvals(M).cpu().numpy()
        s2 = s ** 2
        total = float(s2.sum())
        eff_rank = float((total ** 2) / max(float((s2 ** 2).sum()), 1e-30))
        cum = (np.cumsum(s2) / max(total, 1e-30)).tolist()
        return {
            "shape": list(M.shape),
            "singular_values": s.tolist(),
            "effective_rank": eff_rank,
            "s_max": float(s[0]) if s.size else 0.0,
            "s_min": float(s[-1]) if s.size else 0.0,
            "cum_var_at": {str(idx): float(cum[idx - 1]) for idx in (8, 16, 32, 64, 96, len(cum)) if idx <= len(cum)},
        }

    stats_Q = _spec_info(Q)
    stats_QE = _spec_info(QE)
    stats_QF = _spec_info(QF)

    s_all = np.asarray(stats_Q["singular_values"], dtype=np.float64)
    damping = {}
    for g in (20, 100, 200, 1000):
        fac = 1.0 / (1.0 + g * (s_all ** 2))
        damping[str(g)] = {
            "n_suppressed_gt_50pct": int(np.sum(fac < 0.50)),
            "n_suppressed_gt_90pct": int(np.sum(fac < 0.10)),
            "median_factor": float(np.median(fac)),
            "mean_factor": float(np.mean(fac)),
        }

    VE, _ = torch.linalg.qr(QE.T, mode="reduced")
    VF, _ = torch.linalg.qr(QF.T, mode="reduced")
    cos_ang = torch.linalg.svdvals(VE.T @ VF).clamp(0.0, 1.0).cpu().numpy()
    deg_ang = np.degrees(np.arccos(cos_ang))

    return {
        "Q": stats_Q,
        "Q_E": stats_QE,
        "Q_F": stats_QF,
        "damping": damping,
        "principal_angles_QE_QF": {
            "cosines": cos_ang.tolist(),
            "degrees": deg_ang.tolist(),
            "min_deg": float(deg_ang.min()),
            "median_deg": float(np.median(deg_ang)),
            "max_deg": float(deg_ang.max()),
        },
    }
