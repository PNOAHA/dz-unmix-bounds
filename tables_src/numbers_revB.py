# -*- coding: utf-8 -*-
"""Numbers used in the revB draft that come from archived outputs or from the stored control runs (no new simulation).
revB changes relative to numbers_revA.py: (1) row maxima within 0.0005 of the 0.85 threshold are printed with four
decimals, so that a value below the threshold can no longer be printed as 0.850 (Carbon draft review, fix 1);
(2) the calibration constant is stored cell by cell (source of the 0.486 quoted in Online Resource 1, Text D.5);
(3) the numbers of the stored control runs that the revB text quotes are collected here; (4) fragments get the suffix _revB.
Original header:
Numbers used in the revA draft that come from archived outputs (no new simulation):
 (a) single-axis summaries with Monte Carlo standard errors and a seed-bootstrap interval for the 0.85 crossing
     (source: Zenodo v1.2.3 compstat_fix/results_certified/applicability_*.csv);
 (b) atlas coverage table (source: v1.2.3 atlas_rerun/results_v2/phase3d_cellsummary_certified.csv);
 (c) calibration constant C by rho (source: v1.2.3 out_phase/sigma_err_slope_numpy_certified.json).
Writes revision_draft/build/numbers_revB.json and TeX fragments (suffix _revB) under revision_draft/build/.
"""
import csv, json, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V = os.path.join(ROOT, "controls", "v123_zenodo_readonly", "extracted", "PNOAHA-dz-unmix-bounds-379e168")
out = {}

# ---------------- (a) single-axis ----------------
def load(axis):
    rows = list(csv.DictReader(open(os.path.join(V, "compstat_fix", "results_certified", f"applicability_{axis}.csv"), newline="")))
    vals = sorted({float(r["axis_value"]) for r in rows}); seeds = sorted({int(r["seed"]) for r in rows})
    cols = ["sup_top1_mean", "sup_top1_dom_mean", "sup_mae_mean", "sup_r2_mean", "uns_top1_mean", "uns_top1_dom_mean", "uns_mae_mean", "uns_r2_mean"]
    A = {c: np.full((len(vals), len(seeds)), np.nan) for c in cols}
    for r in rows:
        i = vals.index(float(r["axis_value"])); j = seeds.index(int(r["seed"]))
        for c in cols: A[c][i, j] = float(r[c])
    return vals, seeds, A
def ms(a):  # mean and MC s.e. over seeds
    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(a.size))
single = {}
for axis in ("srcK", "noise", "sep"):
    vals, seeds, A = load(axis)
    tab = []
    for i, v in enumerate(vals):
        d = dict(value=v, n_seeds=len(seeds))
        for c in A: d[c] = ms(A[c][i])
        d["adv_all"] = ms(A["sup_top1_mean"][i] - A["uns_top1_mean"][i])       # paired by seed
        d["adv_dom"] = ms(A["sup_top1_dom_mean"][i] - A["uns_top1_dom_mean"][i])
        d["dmae"] = ms(A["sup_mae_mean"][i] - A["uns_mae_mean"][i])
        tab.append(d)
    single[axis] = tab
out["single_axis"] = single

# crossing of 0.85 on the separability axis: point estimate and cluster bootstrap over seeds
vals, seeds, A = load("sep")
def crossing(curve, x, thr=0.85):
    below = np.where(curve < thr)[0]
    if below.size == 0 or below[-1] == len(x) - 1: return float("nan")
    i = below[-1]                       # last grid value below the threshold
    return float(x[i] + (thr - curve[i]) * (x[i + 1] - x[i]) / (curve[i + 1] - curve[i]))
x = np.array(vals); M = A["sup_top1_dom_mean"]
pt = crossing(M.mean(1), x)
rng = np.random.default_rng(20261214); B = 10000
bs = np.array([crossing(M[:, rng.integers(0, M.shape[1], M.shape[1])].mean(1), x) for _ in range(B)])
out["sep_crossing"] = dict(point=pt, boot_se=float(np.nanstd(bs, ddof=1)), ci95=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                           n_boot=B, n_nan=int(np.isnan(bs).sum()), grid_below=float(x[np.where(M.mean(1) < 0.85)[0][-1]]),
                           grid_above=float(x[np.where(M.mean(1) < 0.85)[0][-1] + 1]),
                           method="cluster bootstrap over the 50 seeds (same resampled seeds at every axis value), linear interpolation between the last grid value below 0.85 and the next one, percentile interval")
print("crossing", out["sep_crossing"])
for axis in single:
    print(axis)
    for d in single[axis]:
        if axis != "sep" and axis != "noise" or d["value"] in (single[axis][0]["value"], single[axis][-1]["value"]) or abs(d["value"] - 1.0308) < 1e-3 or abs(d["value"] - 1.1769) < 1e-3 or abs(d["value"] - 0.5923) < 1e-3:
            print("  %.4f dom %.4f(%.4f) all %.4f(%.4f) mae %.4f(%.4f) r2 %.4f(%.4f) | uns all %.4f(%.4f) mae %.4f r2 %.4f | adv_all %.4f(%.4f) adv_dom %.4f(%.4f)" % (
                d["value"], *d["sup_top1_dom_mean"], *d["sup_top1_mean"], *d["sup_mae_mean"], *d["sup_r2_mean"], *d["uns_top1_mean"], d["uns_mae_mean"][0], d["uns_r2_mean"][0], *d["adv_all"], *d["adv_dom"]))

# TeX fragment: single-axis summary table
def f(m, s, k=3):
    return f"{m:.{k}f} ({s:.{k}f})"
sel = [("srcK", v) for v in (2, 3, 4, 5, 6)] + [("noise", v) for v in (0.0, 0.10256, 0.2)] + [("sep", v) for v in (0.3, 0.5923, 1.0308, 1.1769, 2.0538, 3.0769, 6.0)]
lab = {"srcK": "$K={:.0f}$", "noise": "$\\eta={:.2f}$", "sep": "$\\Delta/\\sigma={:.2f}$"}
def fc(m, s):
    # compact notation: four decimals, standard error in units of the last digit, e.g. 0.9666 (9)
    return f"${m:.4f}$ ({max(1, int(round(s * 1e4)))})"
head = {"srcK": "Number of components $K$ ($\\Delta/\\sigma=3$, $\\eta=0.05$)", "noise": "Noise level $\\eta$ (reference configuration)",
        "sep": "Standardized spacing $\\Delta/\\sigma$ ($K=3$, $\\eta=0.05$)"}
fmtv = {"srcK": "{:.0f}", "noise": "{:.2f}", "sep": "{:.2f}"}
lines = []; last = None
for axis, v in sel:
    d = min(single[axis], key=lambda q: abs(q["value"] - v))
    if axis != last:
        lines.append("\\multicolumn{8}{@{}l}{\\emph{" + head[axis] + "}}\\\\"); last = axis
    lines.append(" & ".join([fmtv[axis].format(d["value"]), fc(*d["sup_top1_dom_mean"]), fc(*d["sup_top1_mean"]), fc(*d["sup_mae_mean"]), fc(*d["sup_r2_mean"]),
                             fc(*d["uns_top1_mean"]), fc(*d["uns_mae_mean"]), fc(*d["uns_r2_mean"])]) + r"\\")
open(os.path.join(HERE, "tab_single_axis_rows_revB.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- (b) atlas coverage ----------------
K_VALUES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]
SEPS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 3.6, 4.0, 4.5, 5.0, 5.5, 6.0]
ETAS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25, 0.30, 0.40, 0.50]
cells = list(csv.DictReader(open(os.path.join(V, "atlas_rerun", "results_v2", "phase3d_cellsummary_certified.csv"), newline="")))
g = {(int(c["n_sources_request"]), float(c["sep_index"]), float(c["noise_pct"])): (float(c["sup_top1_dom_mean"]), int(c["n_seeds"])) for c in cells}
cov = []
for eta in ETAS:
    for K in K_VALUES:
        obs = [s for s in SEPS if (K, s, eta) in g]
        acc = {s: g[(K, s, eta)][0] for s in obs}
        P = [s for s in obs if acc[s] >= 0.85]; F = [s for s in obs if acc[s] < 0.85]
        d = dict(eta=eta, K=K, n_obs=len(obs), n_full=sum(1 for s in obs if g[(K, s, eta)][1] == 1000), min_sep=obs[0] if obs else None,
                 n_unobs_below_first_pass=None, row_max=max(acc.values()) if obs else None, row_max_sep=max(obs, key=lambda s: acc[s]) if obs else None)
        if not obs: d["status"] = "unobserved"
        elif not P: d["status"] = "none"
        elif not F or min(P) < min(F) and all(s > min(P) for s in F) and False: d["status"] = "below"
        else:
            lowerF = [s for s in F if s < min(P)]
            if not lowerF: d["status"] = "below"
            else:
                lo, hi = max(lowerF), min(P)
                d["status"] = "bracket"; d["lo"], d["hi"] = lo, hi; d["acc_lo"], d["acc_hi"] = acc[lo], acc[hi]
                d["n_unobs_between"] = sum(1 for s in SEPS if lo < s < hi and s not in obs)
        if P: d["first_pass"] = min(P); d["n_unobs_below_first_pass"] = sum(1 for s in SEPS if s < min(P) and s not in obs)
        d["fail_above_first_pass"] = [s for s in F if P and s > min(P)]
        cov.append(d)
out["atlas_coverage"] = cov
tot = {eta: sum(d["n_obs"] for d in cov if d["eta"] == eta) for eta in ETAS}
out["atlas_obs_by_eta"] = tot; out["atlas_obs_by_K"] = {K: sum(d["n_obs"] for d in cov if d["K"] == K) for K in K_VALUES}
# where are the unobserved cells?  split the grid into low/high separation halves and low/high noise
def frac_obs(cond): 
    tot_ = [(K, s, e) for K in K_VALUES for s in SEPS for e in ETAS if cond(K, s, e)]; return sum(1 for t in tot_ if t in g), len(tot_)
out["obs_by_region"] = {"sep<=1.2": frac_obs(lambda K, s, e: s <= 1.2), "sep>=1.4": frac_obs(lambda K, s, e: s >= 1.4),
                        "K=2": frac_obs(lambda K, s, e: K == 2), "K>=3": frac_obs(lambda K, s, e: K >= 3),
                        "K>=3,sep<=1.2": frac_obs(lambda K, s, e: K >= 3 and s <= 1.2), "K>=3,sep>=1.4": frac_obs(lambda K, s, e: K >= 3 and s >= 1.4),
                        "K>=3,sep<=1.2,eta<=0.10": frac_obs(lambda K, s, e: K >= 3 and s <= 1.2 and e <= 0.10), "K>=3,sep<=1.2,eta>=0.13": frac_obs(lambda K, s, e: K >= 3 and s <= 1.2 and e >= 0.13),
                        "K>=3,sep>=1.4,eta<=0.10": frac_obs(lambda K, s, e: K >= 3 and s >= 1.4 and e <= 0.10), "K>=3,sep>=1.4,eta>=0.13": frac_obs(lambda K, s, e: K >= 3 and s >= 1.4 and e >= 0.13),
                        "K>=7,eta>=0.20": frac_obs(lambda K, s, e: K >= 7 and e >= 0.20)}
print("obs by region", out["obs_by_region"]); print("by eta", tot)
THR = 0.85
def fmt_acc(a):
    """Three decimals, except within 0.0005 of the threshold, where three decimals could print a value on the
    wrong side of 0.85 (or exactly as 0.850); four decimals are used there."""
    return f"{a:.4f}" if abs(a - THR) < 5e-4 else f"{a:.3f}"
near = [dict(eta=d["eta"], K=d["K"], row_max=d["row_max"], status=d["status"], printed=fmt_acc(d["row_max"]))
        for d in cov if d["n_obs"] and abs(d["row_max"] - THR) < 5e-4]
out["atlas_rows_printed_with_four_decimals"] = near
print("rows printed with four decimals:", near)
for d in cov:      # the printed value must be on the same side of the threshold as the unrounded one
    if d["n_obs"]:
        assert (float(fmt_acc(d["row_max"])) >= THR) == (d["row_max"] >= THR), d
def cellstr(d):
    if d["status"] == "none": return f"none ({fmt_acc(d['row_max'])})"
    if d["status"] == "below": return f"$<{d['min_sep']:g}$"
    if d["status"] == "bracket": return f"{d['lo']:g}--{d['hi']:g}" + ("" if d["n_unobs_between"] == 0 else f"$^{{{d['n_unobs_between']}}}$")
    return "--"
# main-text table: three displayed noise levels
rows = []
for K in K_VALUES:
    r = [str(K)]
    for eta in (0.06, 0.20, 0.40):
        d = next(q for q in cov if q["eta"] == eta and q["K"] == K)
        r += [str(d["n_obs"]), f"{d['min_sep']:g}", cellstr(d)]
    rows.append(" & ".join(r) + r"\\")
open(os.path.join(HERE, "tab_coverage_main_rows_revB.tex"), "w").write("\n".join(rows) + "\n")
# full table for Online Resource 1
rows = []
for eta in ETAS:
    for K in K_VALUES:
        d = next(q for q in cov if q["eta"] == eta and q["K"] == K)
        rows.append(" & ".join([f"{eta:.2f}", str(K), str(d["n_obs"]), str(d["n_full"]), f"{d['min_sep']:g}" if d["n_obs"] else "--", cellstr(d),
                                fmt_acc(d["row_max"]) if d["n_obs"] else "--"]) + r"\\")
open(os.path.join(HERE, "tab_coverage_full_rows_revB.tex"), "w").write("\n".join(rows) + "\n")
for eta in (0.06, 0.20, 0.40):
    print("eta", eta, [(d["K"], d["n_obs"], d["min_sep"], cellstr(d), d.get("fail_above_first_pass")) for d in cov if d["eta"] == eta])
print("rows with non-monotone pass/fail:", [(d["eta"], d["K"], d["fail_above_first_pass"]) for d in cov if d["fail_above_first_pass"]])
print("status counts", {s: sum(1 for d in cov if d["status"] == s) for s in ("bracket", "below", "none", "unobserved")}, "brackets adjacent:", sum(1 for d in cov if d["status"] == "bracket" and d["n_unobs_between"] == 0))
print("K=7 eta=0.20 max cell:", g[(7, 6.0, 0.20)])

# ---------------- (c) calibration constant by rho ----------------
cj = json.load(open(os.path.join(V, "out_phase", "sigma_err_slope_numpy_certified.json")))
cal = [c for c in cj["cells"] if c["K"] == 2 and c["regime"] == "LAN"]
by = {}
for c in cal: by.setdefault(c["rho"], []).append(c["sigma_err"] * math.sqrt(c["N"]) * c["rho"])
allC = np.array([x for v in by.values() for x in v])
grp = {rho: dict(n=len(v), mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v))) for rho, v in sorted(by.items())}
between = sum(len(v) * (np.mean(v) - allC.mean()) ** 2 for v in by.values()) / (len(allC) * allC.var())
out["calib_C_by_rho"] = dict(groups=grp, overall_mean=float(allC.mean()), overall_sd=float(allC.std()), between_rho_share_of_variance=float(between),
                             kappa0=625.0 / 769.0, C0=625.0 / 769.0 / math.sqrt(math.pi))
print("C by rho", {k: round(v["mean"], 4) for k, v in grp.items()}, "overall %.4f sd %.4f; between-rho share %.2f; kappa0 %.4f C0 %.4f" % (allC.mean(), allC.std(), between, 625 / 769, 625 / 769 / math.sqrt(math.pi)))
out["calib_C_cells_K2"] = sorted([dict(rho=c["rho"], N=c["N"], sigma_err=c["sigma_err"], C=c["sigma_err"] * math.sqrt(c["N"]) * c["rho"]) for c in cal],
                                 key=lambda q: (q["rho"], q["N"]))
for q in out["calib_C_cells_K2"]:
    if abs(q["rho"] - 0.35) < 1e-9 and q["N"] in (30, 160, 350): print("C at rho=0.35, N=%d: %.5f" % (q["N"], q["C"]))

# ---------------- (d) numbers of the stored control runs quoted in the revB text ----------------
S = json.load(open(os.path.join(ROOT, "controls", "results", "controls_summary.json")))
Bs, Cs = S["B_separation_scan"], S["C_K2_eta040"]
def at(rows, sep): return min(rows, key=lambda r: abs(r["sep"] - sep))
adv = {}
for sep in (1.0308, 1.1769):
    r = at(Bs["by_sep"], sep)
    adv["%.2f" % r["sep"]] = {k: r[k] for k in ("kde_raw_minus_uns_top1", "kde_raw_minus_uns_top1_dom", "kde_bw_minus_uns_top1", "kde_bw_minus_uns_top1_dom",
                                                "bin_raw_minus_uns_top1", "bin_raw_minus_uns_top1_dom")}
out["controls_advantage_over_unsupervised"] = adv
print("advantage over the unsupervised baseline (mean, s.e.):", json.dumps(adv))
out["controls_crossings"] = {k: dict(point=v["point"], ci95=v["ci95"]) for k, v in Bs["crossing_085"].items()}
out["controls_K2_eta040_max_vs_end"] = Cs["max_vs_end"]
# Online Resource 1, Text I.5: the K = 2, eta = 0.40 row with all five fits (revA printed three of them)
rows = []
for r in Cs["by_sep"]:
    a = r.get("atlas_certified_1000seeds")
    rows.append(" & ".join([f"{r['sep']:g}", (f"{a:.3f}" if a is not None and a == a else "--")] +
                           [f"{r[n + '_top1_dom'][0]:.3f} ({r[n + '_top1_dom'][1]:.3f})" for n in ("kde_raw", "kde_bw", "kde_full", "bin_raw", "bin_noise")]) + r"\\")
open(os.path.join(HERE, "tab_k2eta040_rows_revB.tex"), "w").write("\n".join(rows) + "\n")
json.dump(out, open(os.path.join(HERE, "numbers_revB.json"), "w"), indent=1)
