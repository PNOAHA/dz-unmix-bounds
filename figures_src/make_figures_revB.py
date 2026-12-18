# -*- coding: utf-8 -*-
"""Figures of the revB draft, written to revision_draft/figures_revB/ (revision_draft/figures/ of revA is not touched).
Numbering follows the order of first citation in manuscript_revB.tex:
  Fig1  framework schematic            copy of the revA file (unchanged)
  Fig2  calibration                    copy of the revA file (unchanged)
  Fig3  number of components           archive script make_paper2_figures.py, axis labels "sources" -> "components"
  Fig4  measurement noise              revA script, eta axis in the units of the text (0 to 0.20, no per cent)
  Fig5  separation, three fits         revA script plus the matched-kernel and unsmoothed fits (stored control runs)
  Fig6  supervised advantage           archive script, relabelled panels; noise axis in the units of the text
  Fig7  joint atlas                    archive script atlas_rerun/code/make_fig6_phase_atlas.py, relabelled axes
  Fig8  library-and-sample-size screen archive script make_fig8_real_diagnostic.py, both reference lines
Data are unchanged: certified CSVs of the v1.2.3 archive and controls/results of this revision.  Archive scripts are
executed from patched copies of their source; every patch is asserted to match exactly once (or the stated count), and
their outputs are redirected to revision_draft/build/fig_tmp_revB/ so that nothing is written into the read-only archive.
Run: controls/.venv_np243/Scripts/python.exe -B revision_draft/figures_src/make_figures_revB.py
"""
import csv, io, json, math, os, shutil, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V = os.path.join(ROOT, "controls", "v123_zenodo_readonly", "extracted", "PNOAHA-dz-unmix-bounds-379e168")
OUT = os.path.join(ROOT, "revision_draft", "figures_revB"); os.makedirs(OUT, exist_ok=True)
OLD = os.path.join(ROOT, "revision_draft", "figures")
TMP = os.path.join(ROOT, "revision_draft", "build", "fig_tmp_revB"); os.makedirs(TMP, exist_ok=True)
OI = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
      "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#808080"}
RC = {"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.8}
report = {}


def run_patched(path, patches, env, fake_file=None):
    """exec a patched copy of an archive script as __main__."""
    src = io.open(path, encoding="utf-8").read()
    for old, new, count in patches:
        assert src.count(old) == count, (os.path.basename(path), src.count(old), old)
        src = src.replace(old, new)
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    argv = sys.argv; sys.argv = [os.path.basename(path)]
    try:
        exec(compile(src, os.path.basename(path) + " (patched for revB)", "exec"), {"__name__": "__main__", "__file__": fake_file or path})
    finally:
        sys.argv = argv
        for k, v in saved.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    plt.close("all"); plt.rcdefaults()
    return src


def keep(tmpdir, stem, dst):
    for ext in ("pdf", "png"):
        s = os.path.join(tmpdir, f"{stem}.{ext}")
        if os.path.exists(s): shutil.copyfile(s, os.path.join(OUT, f"{dst}.{ext}"))


# ---------------------------------------------------------------- Fig1, Fig2: unchanged copies
for n in ("Fig1", "Fig2"):
    for ext in ("pdf", "png"):
        if os.path.exists(os.path.join(OLD, f"{n}.{ext}")): shutil.copyfile(os.path.join(OLD, f"{n}.{ext}"), os.path.join(OUT, f"{n}.{ext}"))

# ---------------------------------------------------------------- Fig3 (components) and Fig6 (advantage): archive script, relabelled
t = os.path.join(TMP, "paper2"); os.makedirs(t, exist_ok=True)
run_patched(os.path.join(V, "make_paper2_figures.py"), [
    ('a1.set_xlabel("Number of sources $K$")', 'a1.set_xlabel("Number of components $K$")', 1),
    ('a2.set_xlabel("Number of sources $K$")', 'a2.set_xlabel("Number of components $K$")', 1),
    ('(axes[0], dK, dK["x"],          "Number of sources $K$", "(a) source number"),',
     '(axes[0], dK, dK["x"],          "Number of components $K$", "(a) number of components"),', 1),
    ('(axes[1], dN, dN["x"] * 100.0,  "Noise (%)",             "(b) measurement noise"),',
     '(axes[1], dN, dN["x"],  "Relative measurement error $\\\\eta$", "(b) measurement noise"),', 1),
    ('(axes[2], dS, dS["x"],          "Separability $\\\\Delta/\\\\sigma$", "(c) separability"),',
     '(axes[2], dS, dS["x"],          "Standardized spacing $\\\\Delta/\\\\sigma$", "(c) separation"),', 1),
], env={"DZ_RESDIR": os.path.join(V, "compstat_fix", "results_certified"), "DZ_FIGOUT": t})
keep(t, "Fig2_source_number_K", "Fig3"); keep(t, "Fig5_supervised_advantage", "Fig6")

# ---------------------------------------------------------------- Fig7 (atlas): archive script, relabelled
t = os.path.join(TMP, "atlas"); os.makedirs(t, exist_ok=True)
run_patched(os.path.join(V, "atlas_rerun", "code", "make_fig6_phase_atlas.py"), [
    ('ax.set_title(f"noise = {n_target:.2f}", fontsize=9, pad=6)', 'ax.set_title(rf"$\\eta$ = {n_target:.2f}", fontsize=9, pad=6)', 1),
    ('ax.set_xlabel(r"Source separability $\\Delta/\\sigma$")', 'ax.set_xlabel(r"Standardized spacing $\\Delta/\\sigma$")', 1),
    ('ax.set_ylabel(r"Number of sources $K$")', 'ax.set_ylabel(r"Number of components $K$")', 1),
], env={"PHASE3D_CSV": os.path.join(V, "atlas_rerun", "results_v2", "phase3d_cellsummary_certified.csv"), "DZ_FIGOUT": t, "MPLBACKEND": "Agg"})
keep(t, "Fig6_phase_atlas", "Fig7")

# ---------------------------------------------------------------- Fig4 (noise) and Fig5 (separation, three fits)
def load_axis(axis):
    rows = list(csv.DictReader(open(os.path.join(V, "compstat_fix", "results_certified", f"applicability_{axis}.csv"), newline="")))
    vals = sorted({float(r["axis_value"]) for r in rows})
    def agg(col):
        m, s = [], []
        for v in vals:
            a = np.array([float(r[col]) for r in rows if float(r["axis_value"]) == v]); m.append(a.mean()); s.append(a.std(ddof=1))
        return np.array(m), np.array(s)
    return np.array(vals), agg


def band(ax, x, m, s, color, label, marker):
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, lw=0)
    ax.plot(x, m, color=color, lw=1.4, marker=marker, ms=3, markeredgecolor="white", markeredgewidth=0.5, label=label)


def crossing(x, m, thr=0.85):
    i = np.where(m < thr)[0][-1]
    return float(x[i] + (thr - m[i]) * (x[i + 1] - x[i]) / (m[i + 1] - m[i]))


plt.rcParams.update(RC)
x, agg = load_axis("noise")
fig, ax = plt.subplots(figsize=(3.6, 2.8))
ms, ss = agg("sup_top1_dom_mean"); mu, su = agg("uns_top1_dom_mean")
band(ax, x, ms, ss, OI["blue"], "supervised", "o"); band(ax, x, mu, su, OI["orange"], "unsupervised", "s")
ax.axhline(0.85, color=OI["green"], ls=":", lw=1.0, label="threshold 0.85")
ax.set_xlabel("relative measurement error $\\eta$"); ax.set_ylabel("Top-1 dominant accuracy"); ax.set_ylim(0.8, 1.0); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); [fig.savefig(os.path.join(OUT, f"Fig4.{e}"), dpi=400) for e in ("pdf", "png")]; plt.close(fig)
report["Fig4"] = dict(sup=[float(ms[0]), float(ms[-1])], uns=[float(mu[0]), float(mu[-1])], eta_range=[float(x[0]), float(x[-1])])

x, agg = load_axis("sep")
ctl = list(csv.DictReader(open(os.path.join(ROOT, "controls", "results", "scan_controls_sep_summary.csv"), newline="")))
xc_ = np.array([float(r["sep"]) for r in ctl])
assert np.allclose(xc_, x, atol=1e-9), "control scan and archive scan are on different grids"
raw = np.array([float(r["kde_raw_top1_dom_mean"]) for r in ctl]); mk = np.array([float(r["kde_bw_top1_dom_mean"]) for r in ctl])
un = np.array([float(r["bin_raw_top1_dom_mean"]) for r in ctl])
ms, ss = agg("sup_top1_dom_mean"); mu, su = agg("uns_top1_dom_mean")
report["Fig5_refit_vs_archive_maxabs"] = float(np.max(np.abs(raw - ms)))
assert report["Fig5_refit_vs_archive_maxabs"] < 1e-12
fig, ax = plt.subplots(figsize=(4.4, 3.1))
band(ax, x, ms, ss, OI["blue"], "Eq. (1), supervised", "o")
ax.plot(x, mk, color=OI["green"], lw=1.3, marker="^", ms=3, markeredgecolor="white", markeredgewidth=0.5, label="matched-kernel fit")
ax.plot(x, un, color=OI["black"], lw=1.0, ls=(0, (3, 1.5)), label="unsmoothed fit")
band(ax, x, mu, su, OI["orange"], "unsupervised", "s")
ax.axhline(1 / 3, color="k", ls=":", lw=1.0, label="chance (1/3)"); ax.axhline(0.85, color=OI["grey"], ls="--", lw=1.0, label="threshold 0.85")
c_raw, c_mk, c_un = crossing(x, ms), crossing(x, mk), crossing(x, un)
ax.axvline(c_raw, color=OI["blue"], lw=0.8, alpha=0.8); ax.axvline(c_mk, color=OI["green"], lw=0.8, alpha=0.8)
ax.set_xlabel("standardized spacing $\\Delta/\\sigma$"); ax.set_ylabel("Top-1 dominant accuracy"); ax.set_ylim(0.2, 1.02)
ax.legend(frameon=False, fontsize=6.5, loc="center right", bbox_to_anchor=(1.0, 0.56))
fig.tight_layout(); [fig.savefig(os.path.join(OUT, f"Fig5.{e}"), dpi=400) for e in ("pdf", "png")]; plt.close(fig)
S = json.load(open(os.path.join(ROOT, "controls", "results", "controls_summary.json")))["B_separation_scan"]["crossing_085"]
report["Fig5"] = dict(crossing_eq1=c_raw, crossing_matched=c_mk, crossing_unsmoothed=c_un,
                      stored=dict(eq1=S["kde_raw"]["point"], matched=S["kde_bw"]["point"], unsmoothed=S["bin_raw"]["point"]),
                      sup_first=float(ms[0]), uns_first=float(mu[0]), uns_min=float(mu.min()))
for a, b in ((c_raw, S["kde_raw"]["point"]), (c_mk, S["kde_bw"]["point"]), (c_un, S["bin_raw"]["point"])):
    assert abs(a - b) < 1e-9, (a, b)
plt.rcdefaults()

# ---------------------------------------------------------------- Fig8 (screen): archive script, both reference lines
from scipy.special import erf
rho_of = lambda d: float(erf(d / (2 * math.sqrt(2))))
r1, r2, r3 = rho_of(S["kde_raw"]["point"]), rho_of(S["kde_bw"]["point"]), rho_of(S["bin_raw"]["point"])
report["Fig8"] = dict(rho_ref_eq1=r1, rho_ref_matched=r2, rho_ref_unsmoothed=r3, drawn=[0.42, 0.31])
assert round(r1, 2) == 0.42 and round(r2, 2) == 0.31 and round(r3, 2) == 0.31, (r1, r2, r3)
t = os.path.join(TMP, "fig8"); os.makedirs(t, exist_ok=True)
run_patched(os.path.join(V, "make_fig8_real_diagnostic.py"), [
    ('OUTDIR = os.path.join(BASE, "figures")', 'OUTDIR = os.environ["REVB_FIG_TMP"]', 1),
    ('with open(os.path.join(BASE, "fig8_diagnostic_numbers.json"), "w", encoding="utf-8") as f:',
     'with open(os.path.join(OUTDIR, "fig8_diagnostic_numbers_revB.json"), "w", encoding="utf-8") as f:', 1),
    ('    ax_b.axhline(CLIFF_RHO, color=OI["orange"], lw=1.4, ls="--")',
     '    ax_b.axhline(CLIFF_RHO, color=OI["orange"], lw=1.4, ls="--")\n    ax_b.axhline(0.31, color=OI["purple"], lw=1.4, ls=(0, (1, 1.2)))', 1),
    ('    ax_b.text(170, rho_split_145 - 0.005, "hypothetical arc split\\n130 vs 145 Ma",\n              fontsize=6.5, color=OI["vermillion"], va="top")',
     '    ax_b.text(130, rho_split_145, "hypothetical split, 130 vs 145 Ma",\n              fontsize=6.5, color=OI["vermillion"], va="center")', 1),
    ('"hypothetical arc split\\n130 vs 160 Ma"', '"hypothetical split,\\n130 vs 160 Ma"', 1),
    ('    ax_b.text(580, CLIFF_RHO + 0.025,\n              "specified-design reference\\n" + r"$\\rho\\approx0.42$ ($\\Delta/\\sigma\\approx1.1$)",\n              fontsize=6.5, color=OI["orange"], ha="right")',
     '    ax_b.text(580, CLIFF_RHO + 0.02, r"Eq. (1): $\\rho\\approx0.42$ ($\\Delta/\\sigma\\approx1.10$)",\n              fontsize=6.5, color=OI["orange"], ha="right", va="bottom")\n'
     '    ax_b.text(580, 0.31 - 0.02, "matched-kernel and unsmoothed fits:\\n" + r"$\\rho\\approx0.31$ ($\\Delta/\\sigma\\approx0.79$)",\n              fontsize=6.5, color=OI["purple"], ha="right", va="top")', 1),
    ('ax_b.set_xlabel("grains per sample $N$")', 'ax_b.set_xlabel("analyses per sample $N$")', 1),
    ('label=f"real samples (N={len(samples)})")', 'label=f"samples ({len(samples)})")', 1),
], env={"REVB_FIG_TMP": t})
keep(t, "Fig8_real_diagnostic", "Fig8")
if os.path.exists(os.path.join(t, "fig8_diagnostic_numbers_revB.json")):
    new = json.load(open(os.path.join(t, "fig8_diagnostic_numbers_revB.json"), encoding="utf-8"))
    old = json.load(open(os.path.join(V, "fig8_diagnostic_numbers.json"), encoding="utf-8"))
    report["Fig8"]["numbers_identical_to_archive"] = (new == old)
    report["Fig8"]["rho_split_130v145"] = new["rho_split_130v145"]; report["Fig8"]["rho_split_130v160"] = new["rho_split_130v160"]
    report["Fig8"]["n_grains"] = new["n_grains"]; report["Fig8"]["pair_rho"] = new["pair_rho"]

json.dump(report, open(os.path.join(HERE, "make_figures_revB_report.json"), "w"), indent=1)
print(json.dumps(report, indent=1)); print(sorted(os.listdir(OUT)))
