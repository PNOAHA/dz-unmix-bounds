# -*- coding: utf-8 -*-
"""Control experiment A (P0-2, Decision 1A): noise-free calibration cells.

Design identical to the manuscript's calibration (Table 1, "Calibration"; sigma_err_scan.py):
  K in {2,3}; rho in 8 values; N in 8 values; R = 600 replicates per cell; endpoint weights
  w* = linspace(1,0.6,K)/sum; sigma = 25 Ma; bandwidth 12 Ma; eta = 0;
  component means mu_i = 200 + (i-1)*sigma*2*sqrt(2)*erfinv(rho)  (START_DEFAULT = 200 in sigma_err_scan.py);
  per-cell seed = 20260611 + K*1000 + int(rho*1e4), reused across N (as in the archived harness).
The ages are regenerated with the archived generator and RNG stream, so every estimator below sees the
same 600 samples per cell as the archived/certified calibration.

Estimators (all solved by Algorithm 2 of the manuscript, v1.2.3 `kl_certified.py`, KKT tol 1e-11):
  kde_raw      KDE (bw 12) + raw-sigma dictionary            -- the manuscript's estimator (reproduction check)
  kde_matched  KDE (bw 12) + dictionary of width sqrt(sigma^2+bw^2)   -- bandwidth-matched dictionary control
  bin5_ml      unsmoothed: counts on the same 5-Ma grid, multinomial likelihood with exact bin probabilities
  bin5_point   unsmoothed: same counts, the manuscript's point-evaluated raw-sigma dictionary (literal bw->0 limit)
  bin05_ml     unsmoothed: counts on 0.5-Ma bins, exact bin probabilities (binning-loss check, ~unbinned likelihood)
Numerical curves only; no risk bound or theorem is derived from these runs.

Run:  controls/.venv/Scripts/python.exe controls/scripts/run_calib_controls.py [--smoke] [--procs 12]
"""
import os, sys, json, math, time, argparse, csv
# one BLAS/OpenMP thread per worker process; must be set before numpy is imported
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import common_controls as C

SIGMA, BW, START, SEED0, R = 25.0, 12.0, 200.0, 20260611, 600
RHOS = [0.05, 0.07, 0.10, 0.14, 0.19, 0.26, 0.35, 0.47]
NS = [20, 30, 45, 70, 105, 160, 240, 350]
EST = ["kde_raw", "kde_matched", "bin5_ml", "bin5_point", "bin05_ml"]


def wstar(K):
    w = np.linspace(1.0, 0.6, K); return w / w.sum()


def summarize(W, w, kkt, cert, nfb):
    Rn, K = W.shape
    kstar = int(np.argmax(w))
    mean = W.mean(0); dev = W - mean
    cov = dev.T @ dev / Rn                      # same normalisation (1/R) as the archived harness
    lam = np.linalg.eigvalsh(cov)[::-1]
    tr = float(max(lam.sum(), 0.0))
    bias = float(np.linalg.norm(mean - w))
    se2 = ((W - w) ** 2).sum(1)                 # per-replicate squared L2 error
    mse = float(se2.mean()); rmse = math.sqrt(mse)
    mse_se = float(se2.std(ddof=1) / math.sqrt(Rn))
    out = dict(sigma_err=math.sqrt(max(float(lam[0]), 0.0)), eigs=[float(x) for x in lam], trcov=tr,
               what_mean=[float(x) for x in mean], bias_l2=bias, bias_mcse=math.sqrt(tr / Rn),
               rmse=rmse, rmse_mcse=(mse_se / (2 * rmse) if rmse > 0 else float("nan")),
               mae=float(np.abs(W - w).mean()), top1=float((W.argmax(1) == kstar).mean()),
               frac_any_zero=float((W <= 1e-12).any(1).mean()),
               frac_interior_zero=(float((W[:, 1:-1] <= 1e-12).any(1).mean()) if K >= 3 else float("nan")),
               kkt_max=float(np.max(kkt)), certified_frac=float(np.mean(cert)), n_fallback=int(nfb))
    return out, se2


def run_cell(args):
    K, rho, N = args
    t0 = time.time()
    w = wstar(K)
    dmu = C.spacing_from_rho(rho, SIGMA)
    mus = START + np.arange(K) * dmu
    src = [C.core.Source(f"S{i+1}", float(mus[i]), SIGMA, f"syn-{i+1}") for i in range(K)]
    rng = np.random.default_rng(SEED0 + K * 1000 + int(rho * 1e4))
    e5 = C.grid_edges(5.0); e05 = C.grid_edges(0.5)
    Xk = np.empty((R, len(C.T_GRID))); C5 = np.empty((R, len(e5) - 1)); C05 = np.empty((R, len(e05) - 1))
    for r in range(R):
        ages = C.core.generate_sample(w, n_grains_range=(N, N), noise_pct=0.0, sources=src, rng=rng)
        Xk[r] = C.core.kde_density(ages, t_grid=C.T_GRID, bandwidth=BW)
        C5[r] = C.bin_counts(ages, e5); C05[r] = C.bin_counts(ages, e05)
    sds = [SIGMA] * K; sde = [math.hypot(SIGMA, BW)] * K
    # restrict the 0.5-Ma problem to occupied columns (+ all columns with non-negligible model mass)
    P05 = C.bin_probabilities(mus, sds, e05)
    keep = (C05.sum(0) > 0) | (P05.max(0) > 1e-14)
    problems = {
        "kde_raw": (Xk, C.gauss_dictionary(mus, sds)),
        "kde_matched": (Xk, C.gauss_dictionary(mus, sde)),
        "bin5_ml": (C5 / (N * 5.0), C.bin_probabilities(mus, sds, e5) / 5.0),
        "bin5_point": (C5 / (N * 5.0), C.gauss_dictionary(mus, sds)),
        "bin05_ml": (C05[:, keep] / (N * 0.5), P05[:, keep] / 0.5),
    }
    res = dict(K=K, rho=rho, N=N, mus=[float(m) for m in mus], dmu_over_sigma=dmu / SIGMA, wstar=[float(x) for x in w])
    se2 = {}
    for name in EST:
        X, H = problems[name]
        W, kkt, cert, nfb = C.solve(X, H)
        res[name], se2[name] = summarize(W, w, kkt, cert, nfb)
    # paired contrasts of squared L2 error (same samples): mean difference and its MC s.e.
    for a, b in (("kde_raw", "kde_matched"), ("kde_raw", "bin5_ml"), ("kde_matched", "bin5_ml"), ("bin5_ml", "bin05_ml"),
                 ("bin5_ml", "bin5_point")):
        d = se2[a] - se2[b]
        res[f"dmse_{a}_minus_{b}"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(R))]
    res["sec"] = time.time() - t0
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    cells = [(K, rho, N) for K in (2, 3) for N in NS for rho in RHOS]
    tag = "calib_controls"
    if a.smoke:
        cells = [(2, 0.05, 20), (2, 0.47, 20), (3, 0.05, 20), (3, 0.47, 20), (3, 0.19, 160)]; tag = "calib_controls_smoke"
    t0 = time.time(); out = []
    with Pool(a.procs) as p:
        for i, r in enumerate(p.imap_unordered(run_cell, cells)):
            out.append(r)
            print(f"[{i+1}/{len(cells)}] K={r['K']} rho={r['rho']:.2f} N={r['N']:>3} "
                  + " ".join(f"{n}:rmse={r[n]['rmse']:.4f},cert={r[n]['certified_frac']:.3f}" for n in EST)
                  + f" ({r['sec']:.1f}s)", flush=True)
    out.sort(key=lambda r: (r["K"], r["N"], r["rho"]))
    meta = dict(design="noise-free calibration cells", sigma=SIGMA, bw=BW, start=START, seed0=SEED0, R=R, rhos=RHOS, Ns=NS,
                estimators=EST, solver="kl_certified.py (Zenodo v1.2.3, Algorithm 2), tol 1e-11, fallback 5000 EM + Algorithm 2",
                numpy=np.__version__, wall_sec=time.time() - t0)
    os.makedirs(C.RESULTS, exist_ok=True)
    json.dump(dict(meta=meta, cells=out), open(os.path.join(C.RESULTS, tag + ".json"), "w"), indent=1)
    with open(os.path.join(C.RESULTS, tag + "_cells.csv"), "w", newline="") as f:
        cols = ["K", "rho", "N", "estimator", "sigma_err", "trcov", "bias_l2", "bias_mcse", "rmse", "rmse_mcse", "mae", "top1",
                "frac_any_zero", "frac_interior_zero", "what_mean", "kkt_max", "certified_frac", "n_fallback"]
        wr = csv.writer(f); wr.writerow(cols)
        for r in out:
            for n in EST:
                e = r[n]
                wr.writerow([r["K"], r["rho"], r["N"], n, e["sigma_err"], e["trcov"], e["bias_l2"], e["bias_mcse"], e["rmse"],
                             e["rmse_mcse"], e["mae"], e["top1"], e["frac_any_zero"], e["frac_interior_zero"],
                             ";".join(f"{x:.6f}" for x in e["what_mean"]), e["kkt_max"], e["certified_frac"], e["n_fallback"]])
    print("done", len(out), "cells in", round(time.time() - t0, 1), "s")
