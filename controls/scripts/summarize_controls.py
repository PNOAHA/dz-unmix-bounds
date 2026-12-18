# -*- coding: utf-8 -*-
"""Summaries of the control experiments (reads controls/results/*.json; writes summary CSV/JSON, two figures and
TeX fragments for the draft).  Run after run_calib_controls.py and run_scan_controls.py."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, math, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "controls", "results"); BUILD = os.path.join(ROOT, "revision_draft", "build")
V = os.path.join(ROOT, "controls", "v123_zenodo_readonly", "extracted", "PNOAHA-dz-unmix-bounds-379e168")
S = {}                                    # everything quoted in RESULTS_SUMMARY_ZH.md comes from this dict
def jl(name): return json.load(open(os.path.join(RES, name)))

# =============================================================== A. calibration cells
cal = jl("calib_controls.json"); cells = cal["cells"]; EST = cal["meta"]["estimators"]
ref = json.load(open(os.path.join(V, "out_phase", "sigma_err_slope_numpy_certified.json")))
g = {(c["K"], c["rho"], c["N"]): c for c in ref["cells"]}
A = dict(numpy=cal["meta"]["numpy"], n_cells=len(cells), wall_sec=cal["meta"]["wall_sec"])
A["repro_max_dsigma"] = max(abs(c["kde_raw"]["sigma_err"] - g[(c["K"], c["rho"], c["N"])]["sigma_err"]) for c in cells)
A["repro_max_dmean"] = max(float(np.abs(np.array(c["kde_raw"]["what_mean"]) - np.array(g[(c["K"], c["rho"], c["N"])]["what_mean"])).max()) for c in cells)
A["certified_frac_min"] = {n: min(c[n]["certified_frac"] for c in cells) for n in EST}
A["kkt_max"] = {n: max(c[n]["kkt_max"] for c in cells) for n in EST}
A["n_fallback"] = {n: sum(c[n]["n_fallback"] for c in cells) for n in EST}
k2 = [c for c in cells if c["K"] == 2 and g[(2, c["rho"], c["N"])]["regime"] == "LAN"]      # the 29 calibration cells
k2o = [c for c in cells if c["K"] == 2 and g[(2, c["rho"], c["N"])]["regime"] != "LAN"]
k3 = [c for c in cells if c["K"] == 3]
def arr(cs, n, key): return np.array([c[n][key] for c in cs])
def summ3(x): return [float(np.min(x)), float(np.median(x)), float(np.max(x))]
A["K2_29"] = {}
for n in EST:
    C = arr(k2, n, "sigma_err") * np.sqrt([c["N"] for c in k2]) * np.array([c["rho"] for c in k2])
    Cr = arr(k2, n, "rmse") * np.sqrt([c["N"] for c in k2]) * np.array([c["rho"] for c in k2])
    A["K2_29"][n] = dict(C_sd=[float(C.mean()), float(C.std())], C_rmse=[float(Cr.mean()), float(Cr.std())],
                         bias=summ3(arr(k2, n, "bias_l2")), w1_mean=[float(min(c[n]["what_mean"][0] for c in k2)), float(max(c[n]["what_mean"][0] for c in k2))],
                         rmse_ratio_to_raw=summ3(arr(k2, n, "rmse") / arr(k2, "kde_raw", "rmse")),
                         sd_ratio_to_raw=summ3(arr(k2, n, "sigma_err") / arr(k2, "kde_raw", "sigma_err")),
                         top1_minus_raw=summ3(arr(k2, n, "top1") - arr(k2, "kde_raw", "top1")),
                         frac_any_zero=summ3(arr(k2, n, "frac_any_zero")))
A["K2_other35_frac_any_zero_raw"] = summ3(arr(k2o, "kde_raw", "frac_any_zero"))
def zs(cs, a, b): return np.array([c[f"dmse_{a}_minus_{b}"][0] / c[f"dmse_{a}_minus_{b}"][1] for c in cs])
def zcount(cs, a, b):
    z = zs(cs, a, b); return dict(n=len(z), n_a_better=int((z < -2).sum()), n_b_better=int((z > 2).sum()), z_min=float(z.min()), z_max=float(z.max()))
A["K2_29_paired"] = {f"{a}_vs_{b}": zcount(k2, a, b) for a, b in (("kde_raw", "kde_matched"), ("kde_raw", "bin5_ml"), ("kde_matched", "bin5_ml"), ("bin5_ml", "bin05_ml"), ("bin5_ml", "bin5_point"))}
A["K3_64_paired"] = {f"{a}_vs_{b}": zcount(k3, a, b) for a, b in (("kde_raw", "kde_matched"), ("kde_raw", "bin5_ml"), ("kde_matched", "bin5_ml"), ("bin5_ml", "bin05_ml"), ("bin5_ml", "bin5_point"))}
A["K3_64"] = {n: dict(bias=summ3(arr(k3, n, "bias_l2")), rmse_ratio_to_raw=summ3(arr(k3, n, "rmse") / arr(k3, "kde_raw", "rmse")),
                      top1_minus_raw=summ3(arr(k3, n, "top1") - arr(k3, "kde_raw", "top1")),
                      frac_interior_zero=summ3(arr(k3, n, "frac_interior_zero"))) for n in EST}
pin = [c for c in k3 if c["rho"] <= 0.19 + 1e-9 and c["N"] in (160, 350)]
A["K3_pinned_160_350"] = {n: dict(bias=summ3(arr(pin, n, "bias_l2")), sd=summ3(arr(pin, n, "sigma_err")), rmse=summ3(arr(pin, n, "rmse")),
                                  w2_mean=[float(min(c[n]["what_mean"][1] for c in pin)), float(max(c[n]["what_mean"][1] for c in pin))],
                                  top1=summ3(arr(pin, n, "top1")), frac_interior_zero=summ3(arr(pin, n, "frac_interior_zero"))) for n in EST}
# where does the matched fit have the smaller RMSE for K=3?  (by rho and N)
A["K3_rmse_ratio_matched_over_raw_by_cell"] = [dict(rho=c["rho"], N=c["N"], ratio=c["kde_matched"]["rmse"] / c["kde_raw"]["rmse"],
                                                    z=c["dmse_kde_raw_minus_kde_matched"][0] / c["dmse_kde_raw_minus_kde_matched"][1]) for c in k3]
A["binning_rel_diff_rmse_5_vs_05"] = summ3(np.array([c["bin5_ml"]["rmse"] / c["bin05_ml"]["rmse"] - 1 for c in cells]))
A["point_vs_exact_rel_diff_rmse"] = summ3(np.array([c["bin5_point"]["rmse"] / c["bin5_ml"]["rmse"] - 1 for c in cells]))
A["matched_vs_bin5_rel_diff_rmse"] = summ3(np.array([c["kde_matched"]["rmse"] / c["bin5_ml"]["rmse"] - 1 for c in cells]))
S["A_calibration"] = A
# per-cell table (wide) for the record
with open(os.path.join(RES, "calib_controls_summary_wide.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["K", "rho", "N", "in_29_cal"] + [f"{n}_{k}" for n in EST for k in ("sd", "bias", "rmse", "rmse_mcse", "mae", "top1", "zero")])
    for c in cells:
        wr.writerow([c["K"], c["rho"], c["N"], int(c in k2)] + [x for n in EST for x in (c[n]["sigma_err"], c[n]["bias_l2"], c[n]["rmse"], c[n]["rmse_mcse"], c[n]["mae"], c[n]["top1"], c[n]["frac_any_zero"])])

# =============================================================== B. separation scan
B = {}
if os.path.exists(os.path.join(RES, "scan_controls_sep.json")):
    d = jl("scan_controls_sep.json"); rows = d["rows"]; ESTS = d["meta"]["estimators"]; MET = d["meta"]["metrics"]
    certcsv = list(csv.DictReader(open(os.path.join(V, "compstat_fix", "results_certified", "applicability_sep.csv"), newline="")))
    cg = {(round(float(r["axis_value"]), 4), int(r["seed"])): r for r in certcsv}
    B["n_configs"] = len(rows); B["numpy"] = d["meta"]["numpy"]; B["wall_sec"] = d["meta"]["wall_sec"]
    B["repro_maxdev_vs_certified_csv"] = max(max(abs(r["kde_raw_" + a] - float(cg[(r["sep"], r["seed"])][b])) for a, b in
                                                 (("top1", "sup_top1_mean"), ("top1_dom", "sup_top1_dom_mean"), ("mae", "sup_mae_mean"), ("r2", "sup_r2_mean"))) for r in rows)
    B["n_uncertified_rows"] = {n: int(sum(r[n + "_n_uncert"] for r in rows)) for n in ESTS}
    B["n_fallback_rows"] = {n: int(sum(r[n + "_n_fallback"] for r in rows)) for n in ESTS}
    B["kkt_max"] = {n: max(r[n + "_kkt_max"] for r in rows) for n in ESTS}
    seps = sorted({r["sep"] for r in rows}); seeds = sorted({r["seed"] for r in rows})
    M = {(n, m): np.array([[next(q for q in rows if q["sep"] == s and q["seed"] == sd)[f"{n}_{m}"] for sd in seeds] for s in seeds[:0]]) for n in ESTS for m in MET}
    idx = {(r["sep"], r["seed"]): r for r in rows}
    M = {(n, m): np.array([[idx[(s, sd)][f"{n}_{m}"] for sd in seeds] for s in seps]) for n in ESTS for m in MET}
    U = {m: np.array([[float(cg[(s, sd)][c]) for sd in seeds] for s in seps]) for m, c in (("top1", "uns_top1_mean"), ("top1_dom", "uns_top1_dom_mean"), ("mae", "uns_mae_mean"), ("r2", "uns_r2_mean"))}
    def ms(a): return [float(a.mean()), float(a.std(ddof=1) / math.sqrt(a.size))]
    tab = []
    for i, s in enumerate(seps):
        row = dict(sep=s)
        for n in ESTS:
            for m in MET: row[f"{n}_{m}"] = ms(M[(n, m)][i])
            row[f"{n}_minus_raw_top1_dom"] = ms(M[(n, "top1_dom")][i] - M[("kde_raw", "top1_dom")][i])
            row[f"{n}_minus_raw_mae"] = ms(M[(n, "mae")][i] - M[("kde_raw", "mae")][i])
            row[f"{n}_minus_uns_top1"] = ms(M[(n, "top1")][i] - U["top1"][i])
            row[f"{n}_minus_uns_top1_dom"] = ms(M[(n, "top1_dom")][i] - U["top1_dom"][i])
        for m in U: row[f"uns_{m}"] = ms(U[m][i])
        tab.append(row)
    B["by_sep"] = tab
    x = np.array(seps)
    def crossing(curve, thr=0.85):
        below = np.where(curve < thr)[0]
        if below.size == 0: return float(x[0])
        if below[-1] == len(x) - 1: return float("nan")
        i = below[-1]; return float(x[i] + (thr - curve[i]) * (x[i + 1] - x[i]) / (curve[i + 1] - curve[i]))
    rng = np.random.default_rng(20261214); Bn = 10000
    bidx = rng.integers(0, len(seeds), (Bn, len(seeds)))
    B["crossing_085"] = {}
    for n in ESTS:
        cur = M[(n, "top1_dom")]; bs = np.array([crossing(cur[:, b].mean(1)) for b in bidx])
        B["crossing_085"][n] = dict(point=crossing(cur.mean(1)), boot_se=float(np.nanstd(bs, ddof=1)), ci95=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))])
    # paired difference of crossings (raw minus other), same bootstrap seeds
    craw = np.array([crossing(M[("kde_raw", "top1_dom")][:, b].mean(1)) for b in bidx])
    for n in ESTS[1:]:
        cn = np.array([crossing(M[(n, "top1_dom")][:, b].mean(1)) for b in bidx]); dd = craw - cn
        B["crossing_085"][n]["raw_minus_this"] = dict(point=B["crossing_085"]["kde_raw"]["point"] - B["crossing_085"][n]["point"], ci95=[float(np.nanpercentile(dd, 2.5)), float(np.nanpercentile(dd, 97.5))])
    cu = U["top1_dom"]; bs = np.array([crossing(cu[:, b].mean(1)) for b in bidx])
    B["crossing_085"]["unsupervised_dom"] = dict(point=crossing(cu.mean(1)), ci95=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))])
    # largest separation at which each control still differs from raw by more than 2 s.e. in MAE / Top-1 dom
    B["last_sep_with_gain"] = {}
    for n in ESTS[1:]:
        zm = np.array([r[f"{n}_minus_raw_mae"][0] / r[f"{n}_minus_raw_mae"][1] for r in tab]); zt = np.array([r[f"{n}_minus_raw_top1_dom"][0] / r[f"{n}_minus_raw_top1_dom"][1] for r in tab])
        B["last_sep_with_gain"][n] = dict(mae_lower_than_raw_upto=float(max([s for s, z in zip(seps, zm) if z < -2], default=float("nan"))),
                                          mae_higher_than_raw_at=[float(s) for s, z in zip(seps, zm) if z > 2],
                                          top1dom_higher_than_raw_upto=float(max([s for s, z in zip(seps, zt) if z > 2], default=float("nan"))),
                                          top1dom_lower_than_raw_at=[float(s) for s, z in zip(seps, zt) if z < -2])
    with open(os.path.join(RES, "scan_controls_sep_summary.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["sep"] + [f"{n}_{m}_{k}" for n in ESTS for m in MET for k in ("mean", "mcse")] + [f"uns_{m}_{k}" for m in U for k in ("mean", "mcse")])
        for r in tab: wr.writerow([r["sep"]] + [v for n in ESTS for m in MET for v in r[f"{n}_{m}"]] + [v for m in U for v in r[f"uns_{m}"]])
    S["B_separation_scan"] = B

# =============================================================== C. K=2, eta=0.40 atlas row
C = {}
if os.path.exists(os.path.join(RES, "scan_controls_k2eta040.json")):
    d = jl("scan_controls_k2eta040.json"); rows = d["rows"]; ESTS = d["meta"]["estimators"]; MET = d["meta"]["metrics"]
    seps = sorted({r["sep"] for r in rows}); seeds = sorted({r["seed"] for r in rows}); idx = {(r["sep"], r["seed"]): r for r in rows}
    atlas = {(int(c["n_sources_request"]), float(c["sep_index"]), float(c["noise_pct"])): float(c["sup_top1_dom_mean"])
             for c in csv.DictReader(open(os.path.join(V, "atlas_rerun", "results_v2", "phase3d_cellsummary_certified.csv"), newline=""))}
    C["n_configs"] = len(rows); C["n_seeds"] = len(seeds); C["wall_sec"] = d["meta"]["wall_sec"]
    C["n_uncertified_rows"] = {n: int(sum(r[n + "_n_uncert"] for r in rows)) for n in ESTS}
    C["kkt_max"] = {n: max(r[n + "_kkt_max"] for r in rows) for n in ESTS}
    from scipy.special import ndtr
    tab = []
    for s in seps:
        row = dict(sep=s, atlas_certified_1000seeds=atlas.get((2, s, 0.40)))
        for n in ESTS:
            for m in MET:
                a = np.array([idx[(s, sd)][f"{n}_{m}"] for sd in seeds]); row[f"{n}_{m}"] = [float(a.mean()), float(a.std(ddof=1) / math.sqrt(a.size))]
        # midpoint-rule prediction for a narrow dictionary: a grain is attributed to the nearer mean; noise sd = eta*mu (clipping ignored)
        mu1, mu2 = 150.0, 150.0 + 25.0 * s; eta = 0.40
        sd1 = math.sqrt(25.0 ** 2 + eta ** 2 * (mu1 ** 2 + 25.0 ** 2)); sd2 = math.sqrt(25.0 ** 2 + eta ** 2 * (mu2 ** 2 + 25.0 ** 2))
        p1 = float(ndtr((mu2 - mu1) / 2 / sd1)); q = float(ndtr(-(mu2 - mu1) / 2 / sd2))
        wstar = (0.5 - q) / (p1 - q) if p1 > q else float("nan")
        row["midpoint_rule"] = dict(p1=p1, q=q, w_threshold=wstar, predicted_top1=1 - abs(0.5 - wstar))
        tab.append(row)
    C["by_sep"] = tab
    for n in ESTS:
        cur = np.array([r[f"{n}_top1_dom"][0] for r in tab]); i = int(np.argmax(cur))
        a_max = np.array([idx[(seps[i], sd)][f"{n}_top1_dom"] for sd in seeds]); a_end = np.array([idx[(seps[-1], sd)][f"{n}_top1_dom"] for sd in seeds])
        dd = a_max - a_end
        C.setdefault("max_vs_end", {})[n] = dict(sep_at_max=seps[i], max=float(cur[i]), end=float(cur[-1]), diff=float(dd.mean()), diff_se=float(dd.std(ddof=1) / math.sqrt(dd.size)))
    C["raw_vs_atlas_maxabs"] = float(max(abs(r["kde_raw_top1_dom"][0] - r["atlas_certified_1000seeds"]) for r in tab if r["atlas_certified_1000seeds"] is not None))
    with open(os.path.join(RES, "scan_controls_k2eta040_summary.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["sep", "atlas_certified_1000seeds", "midpoint_rule_pred"] + [f"{n}_{m}_{k}" for n in ESTS for m in ("top1_dom", "mae") for k in ("mean", "mcse")])
        for r in tab: wr.writerow([r["sep"], r["atlas_certified_1000seeds"], r["midpoint_rule"]["predicted_top1"]] + [v for n in ESTS for m in ("top1_dom", "mae") for v in r[f"{n}_{m}"]])
    S["C_K2_eta040"] = C

json.dump(S, open(os.path.join(RES, "controls_summary.json"), "w"), indent=1)

# =============================================================== figures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OI = dict(raw="#0072B2", bw="#E69F00", full="#D55E00", binr="#009E73", binn="#CC79A7", uns="#808080")
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.8})
if B:
    tab = B["by_sep"]; x = [r["sep"] for r in tab]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for n, lab, c, ls in (("kde_raw", "KDE, raw-$\\sigma$ dictionary (manuscript)", OI["raw"], "-"), ("kde_bw", "KDE, dictionary smoothed by the kernel", OI["bw"], "-"),
                          ("kde_full", "KDE, dictionary smoothed by kernel and noise", OI["full"], "--"), ("bin_raw", "unsmoothed counts, raw $\\sigma$", OI["binr"], "-"),
                          ("bin_noise", "unsmoothed counts, noise-matched", OI["binn"], "--")):
        ax[0].plot(x, [r[f"{n}_top1_dom"][0] for r in tab], color=c, ls=ls, lw=1.2, label=lab)
        ax[1].plot(x, [r[f"{n}_mae"][0] for r in tab], color=c, ls=ls, lw=1.2, label=lab)
    ax[0].plot(x, [r["uns_top1_dom"][0] for r in tab], color=OI["uns"], ls=":", lw=1.2, label="unsupervised baseline (archived)")
    ax[1].plot(x, [r["uns_mae"][0] for r in tab], color=OI["uns"], ls=":", lw=1.2, label="unsupervised baseline (archived)")
    ax[0].axhline(0.85, color="k", lw=0.6, ls=":"); ax[0].set_xlabel("standardized spacing $\\Delta/\\sigma$"); ax[0].set_ylabel("Top-1 dominant accuracy"); ax[0].set_xlim(0.3, 3.5)
    ax[1].set_xlabel("standardized spacing $\\Delta/\\sigma$"); ax[1].set_ylabel("weight MAE"); ax[1].set_xlim(0.3, 3.5); ax[1].legend(fontsize=6, frameon=False)
    ax[0].set_title("a", loc="left", fontweight="bold"); ax[1].set_title("b", loc="left", fontweight="bold")
    fig.tight_layout()
    for ext in ("pdf", "png"): fig.savefig(os.path.join(RES, f"fig_controls_sep.{ext}"), dpi=300)
    plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
for j, N in enumerate((20, 160, 350)):
    cs = sorted([c for c in k3 if c["N"] == N], key=lambda c: c["rho"]); xr = [c["rho"] for c in cs]
    for n, lab, c_, ls in (("kde_raw", "KDE, raw-$\\sigma$ dictionary", OI["raw"], "-"), ("kde_matched", "KDE, matched dictionary", OI["bw"], "-"), ("bin5_ml", "unsmoothed counts", OI["binr"], "--")):
        ax[j].plot(xr, [c[n]["rmse"] for c in cs], color=c_, ls=ls, lw=1.2, marker="o", ms=2.5, label=lab + " (RMSE)")
        ax[j].plot(xr, [c[n]["bias_l2"] for c in cs], color=c_, ls=":", lw=0.9, label=lab + " (bias)")
    ax[j].set_title(f"$K=3$, $N={N}$", fontsize=8); ax[j].set_xlabel("KS distance $\\rho$"); ax[j].set_ylim(0, 0.8)
ax[0].set_ylabel("RMSE (solid/dashed), bias norm (dotted)"); ax[2].legend(fontsize=5.5, frameon=False)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(os.path.join(RES, f"fig_controls_calib_K3.{ext}"), dpi=300)
plt.close(fig)
print(json.dumps({k: (v if k != "B_separation_scan" else {kk: vv for kk, vv in v.items() if kk != "by_sep"}) for k, v in S.items() if k != "C_K2_eta040"}, indent=1)[:9000])
if C: print(json.dumps({k: v for k, v in C.items() if k != "by_sep"}, indent=1))
