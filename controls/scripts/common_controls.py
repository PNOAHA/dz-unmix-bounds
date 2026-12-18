# -*- coding: utf-8 -*-
"""Shared helpers for the Paper-B control experiments (FABLE, 2026-12-14).

Sources of code actually used (disclosed in controls/RESULTS_SUMMARY_ZH.md):
  * generator / KDE / dictionary / metrics: code/dz-unmix-bounds-v122/dz_unmixing_experiment.py
    (byte-identical to the file in the Zenodo v1.2.3 archive);
  * scan harness (dataset factory, equispaced sources): code/dz-unmix-bounds-v122/scan/applicability_scan.py
    (byte-identical to v1.2.3);
  * solver: controls/scripts/kl_certified_v123.py, a verbatim copy of compstat_fix/kl_certified.py from the
    Zenodo v1.2.3 archive (Algorithm 2 of the manuscript, without the atlas-only repair stage).
Nothing in code/ or materials/ is modified.
"""
import os, sys, math
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from scipy.special import ndtr, erfinv

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CODE = os.path.join(ROOT, "code", "dz-unmix-bounds-v122")
V123 = os.path.join(ROOT, "controls", "v123_zenodo_readonly", "extracted", "PNOAHA-dz-unmix-bounds-379e168")
RESULTS = os.path.join(ROOT, "controls", "results")
for p in (CODE, os.path.join(CODE, "scan"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("DZ_CORE_DIR", CODE)

import dz_unmixing_experiment as core            # noqa: E402
from kl_certified_v123 import kl_unmix_certified, mu_iterations, kkt_residual  # noqa: E402

T_GRID = core.T_GRID                              # 50..2500 Ma, step 5 Ma (491 points)
STEP = float(T_GRID[1] - T_GRID[0])
TOL = 1e-11


def gauss_dictionary(mus, sds):
    """Point-evaluated, trapezoid-normalised Gaussian dictionary (the manuscript's construction)."""
    src = [core.Source(f"S{i+1}", float(m), float(s), "ctl") for i, (m, s) in enumerate(zip(mus, sds))]
    return core.build_source_endmembers(src, T_GRID)


def bin_probabilities(mus, sds, edges):
    """Exact cell probabilities of N(mu, sd) on bins with the given interior edges; the first and the
    last bin absorb the tails (the generator clips ages to [50, 2500])."""
    mus = np.asarray(mus, float)[:, None]; sds = np.asarray(sds, float)[:, None]
    z = (edges[None, :] - mus) / sds                       # (K, n_edges)
    za, zb = z[:, :-1], z[:, 1:]
    lower = ndtr(zb) - ndtr(za)                            # accurate when the bin is below the mean
    upper = ndtr(-za) - ndtr(-zb)                          # accurate when the bin is above the mean
    P = np.where(za >= 0, upper, lower)
    P[:, 0] = ndtr(zb[:, 0]); P[:, -1] = ndtr(-za[:, -1])  # tail-absorbing end bins
    return np.maximum(P, 0.0)


def grid_edges(step=STEP):
    """Bin edges for bins of width `step` covering [47.5, 2502.5]; for step=5 the bins are centred on T_GRID."""
    return np.arange(T_GRID[0] - STEP / 2, T_GRID[-1] + STEP / 2 + 1e-9, step)


def bin_counts(ages, edges):
    idx = np.clip(np.searchsorted(edges, ages, side="right") - 1, 0, len(edges) - 2)
    return np.bincount(idx, minlength=len(edges) - 1).astype(float)


def reduce_columns(X, H):
    """Exact reduction of the block problem min_v sum_t[(vH)_t - x_t log (vH)_t]: grid columns where no row of
    the block has x_t > 0 enter the objective only through the linear term sum_t (vH)_t, so they are merged into
    one pseudo-column with x = 0 that carries their summed dictionary mass.  Objective, gradient, Hessian,
    row sums of H and the KKT scale are unchanged (up to floating-point summation order)."""
    cols = X.max(0) > 0
    if cols.all():
        return X, H
    rest = H[:, ~cols].sum(1, keepdims=True)
    return np.hstack([X[:, cols], np.zeros((X.shape[0], 1))]), np.hstack([H[:, cols], rest])


def solve(X, H, fallback=True, reduce=True):
    """Algorithm 2 (v1.2.3) with an optional fallback for rows it leaves uncertified: restart those rows
    from the uniform point after 5000 multiplicative (EM) updates and rerun Algorithm 2 on them.
    Returns (W, kkt, certified, n_fallback)."""
    if reduce:
        X, H = reduce_columns(X, H)
    W, info = kl_unmix_certified(X, H, return_info=True)
    kkt = info["kkt"].copy(); nfb = 0
    bad = ~(kkt <= TOL)
    if fallback and bad.any():
        nfb = int(bad.sum())
        Wb, ib = kl_unmix_certified(X[bad], H, mu_warm=5000, max_newton=500, return_info=True)
        better = ib["kkt"] < kkt[bad]
        idx = np.where(bad)[0][better]
        W[idx] = Wb[better]; kkt[idx] = ib["kkt"][better]
    return W, kkt, kkt <= TOL, nfb


def spacing_from_rho(rho, sigma):
    return sigma * 2.0 * math.sqrt(2.0) * float(erfinv(rho))
