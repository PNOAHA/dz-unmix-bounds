# -*- coding: utf-8 -*-
"""Control experiments B and C (P0-2 Decision 1A; P1-11): accuracy designs with multiplicative noise.

B  "sep"      separability scan of the manuscript (Table 1): K = 3, sigma = 25 Ma, eta = 0.05, alpha = 1,
              N ~ U{100..300}, 1000 samples per dataset, Delta/sigma in linspace(0.3, 6, 40), seeds 1..50,
              5-fold CV (KFold(shuffle=True, random_state=seed)); component means mu_i = 150 + (i-1)*Delta
              (BASE_START_AGE = 150 in scan/applicability_scan.py).
C  "k2eta040" the K = 2, eta = 0.40 row of the joint atlas (25 Delta/sigma values), seeds 1..S (default 100);
              same generator, same seeds as the atlas for those seeds.

The datasets are regenerated with the archived generator (applicability_scan.generate_dataset_ext), i.e. the same
RNG streams as the archived / certified scans, so the estimators below are compared on identical samples.

Estimators (Algorithm 2 of the manuscript, v1.2.3 kl_certified.py, tol 1e-11):
  kde_raw        KDE(bw 12) + raw-sigma dictionary                      -- manuscript estimator (reproduction check)
  kde_bw         KDE(bw 12) + dictionary width sqrt(sigma^2 + bw^2)     -- bandwidth-matched only
  kde_full       KDE(bw 12) + width sqrt(sigma^2 + eta^2(mu_k^2+sigma^2) + bw^2)   -- bandwidth- and noise-matched (Gaussian approx.)
  bin_raw        unsmoothed 5-Ma counts, multinomial likelihood, raw sigma (noise mismatch remains)
  bin_noise      unsmoothed 5-Ma counts, multinomial likelihood, width sqrt(sigma^2 + eta^2(mu_k^2+sigma^2))
Numerical curves only; no risk bound or theorem is derived from these runs.
Metrics per config are computed per test fold with dz_unmixing_experiment.report (Top-1, Top-1 dominant, MAE, R2)
plus the weight RMSE, and averaged over the five folds exactly as in the archived harness.

Run:  python run_scan_controls.py --design sep [--procs 16] [--smoke]
      python run_scan_controls.py --design k2eta040 --seeds 100
"""
import os, sys, json, math, time, argparse, csv
# one BLAS/OpenMP thread per worker process; must be set before numpy is imported
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import common_controls as C
import applicability_scan as A
from sklearn.model_selection import KFold

SIGMA, BW = 25.0, 12.0
EST = ["kde_raw", "kde_bw", "kde_full", "bin_raw", "bin_noise"]
MET = ["top1", "top1_dom", "mae", "r2", "rmse"]
ATLAS_SEPS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 3.6, 4.0, 4.5, 5.0, 5.5, 6.0]


def run_config(cfg):
    t0 = time.time()
    K, sep, eta, seed = cfg["K"], cfg["sep"], cfg["eta"], cfg["seed"]
    sources = A.make_equispaced_sources(K, sep, SIGMA)          # mu_i = 150 + (i-1)*sep*sigma
    mus = np.array([s.mean_age for s in sources])
    ages_list, true_w = A.generate_dataset_ext(n_samples=A.N_SAMPLES, sources=sources, dirichlet_alpha=A.BASE_ALPHA,
                                               noise_pct=eta, seed=seed)
    X = np.array([C.core.kde_density(a, bandwidth=BW) for a in ages_list])
    e5 = C.grid_edges(5.0)
    Xb = np.array([C.bin_counts(a, e5) / (len(a) * 5.0) for a in ages_list])
    sd_raw = np.full(K, SIGMA)
    sd_noise = np.sqrt(SIGMA ** 2 + eta ** 2 * (mus ** 2 + SIGMA ** 2))
    probs = {
        "kde_raw": (X, C.gauss_dictionary(mus, sd_raw)),
        "kde_bw": (X, C.gauss_dictionary(mus, np.sqrt(sd_raw ** 2 + BW ** 2))),
        "kde_full": (X, C.gauss_dictionary(mus, np.sqrt(sd_noise ** 2 + BW ** 2))),
        "bin_raw": (Xb, C.bin_probabilities(mus, sd_raw, e5) / 5.0),
        "bin_noise": (Xb, C.bin_probabilities(mus, sd_noise, e5) / 5.0),
    }
    out = dict(K=K, sep=sep, eta=eta, seed=seed, n_dom=int((true_w.max(1) >= 0.5).sum()))
    kf = KFold(n_splits=A.N_FOLDS, shuffle=True, random_state=seed)
    folds = [te for _, te in kf.split(X)]
    for name in EST:
        Xn, H = probs[name]
        # solve all 1000 rows at once (the minimiser of each row does not depend on the block), score per fold
        W, kkt, cert, nfb = C.solve(Xn, H)
        acc = {m: [] for m in MET}
        for te in folds:
            r = C.core.report(true_w[te], W[te])
            acc["top1"].append(r["top1_accuracy"]); acc["top1_dom"].append(r["top1_accuracy_dominant"])
            acc["mae"].append(r["weights_MAE"]); acc["r2"].append(r["weights_R2"])
            acc["rmse"].append(float(np.sqrt(np.mean((W[te] - true_w[te]) ** 2))))
        for m in MET:
            out[f"{name}_{m}"] = float(np.nanmean(acc[m]))
        out[f"{name}_kkt_max"] = float(np.max(kkt)); out[f"{name}_n_uncert"] = int((~cert).sum()); out[f"{name}_n_fallback"] = int(nfb)
        out[f"{name}_frac_any_zero"] = float((W <= 1e-12).any(1).mean())
        out[f"{name}_mean_bias_w"] = [float(x) for x in (W - true_w).mean(0)]
    out["sec"] = time.time() - t0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=["sep", "k2eta040"], required=True)
    ap.add_argument("--procs", type=int, default=16); ap.add_argument("--seeds", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.design == "sep":
        nseed = a.seeds or 50
        grid = [round(float(s), 4) for s in np.linspace(0.3, 6.0, 40)]
        cfgs = [dict(K=3, sep=s, eta=0.05, seed=sd) for s in grid for sd in range(1, nseed + 1)]
    else:
        nseed = a.seeds or 100
        cfgs = [dict(K=2, sep=s, eta=0.40, seed=sd) for s in ATLAS_SEPS for sd in range(1, nseed + 1)]
    tag = f"scan_controls_{a.design}"
    if a.smoke:
        cfgs = [c for c in cfgs if c["seed"] <= 2][:: max(1, len(cfgs) // (nseed * 4))][:8]; tag += "_smoke"
    t0 = time.time(); rows = []
    with Pool(a.procs) as p:
        for i, r in enumerate(p.imap_unordered(run_config, cfgs, chunksize=2)):
            rows.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(cfgs) or a.smoke:
                print(f"[{i+1}/{len(cfgs)}] {time.time()-t0:.0f}s last: K={r['K']} sep={r['sep']} eta={r['eta']} seed={r['seed']} "
                      + " ".join(f"{n}:dom={r[n+'_top1_dom']:.3f},mae={r[n+'_mae']:.4f},unc={r[n+'_n_uncert']}" for n in EST)
                      + f" ({r['sec']:.1f}s)", flush=True)
    rows.sort(key=lambda r: (r["sep"], r["seed"]))
    os.makedirs(C.RESULTS, exist_ok=True)
    cols = [k for k in rows[0].keys() if not k.endswith("_mean_bias_w")]
    with open(os.path.join(C.RESULTS, tag + "_perconfig.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); wr.writeheader(); wr.writerows(rows)
    meta = dict(design=a.design, n_configs=len(rows), estimators=EST, metrics=MET, sigma=SIGMA, bw=BW, start_age=A.BASE_START_AGE,
                solver="kl_certified.py (Zenodo v1.2.3, Algorithm 2), tol 1e-11, fallback 5000 EM + Algorithm 2",
                numpy=np.__version__, wall_sec=time.time() - t0)
    json.dump(dict(meta=meta, rows=rows), open(os.path.join(C.RESULTS, tag + ".json"), "w"))
    print("done", len(rows), "configs in", round(time.time() - t0, 1), "s")
