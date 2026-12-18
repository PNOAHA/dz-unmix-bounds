# -*- coding: utf-8 -*-
"""Figures of the revA draft.
  Fig1  redrawn schematic (no reference to other manuscripts, no "R1-R4" labels, no "HPC scale")
  Fig2  calibration figure: the archive's plotting script (v1.2.3 fig_sigma_err_phase.py) with relabelled axes/legends
        (N instead of n, "component" instead of "endmember", legend entries defined in the caption); data unchanged
  Fig5  noise scan, both curves on the dominant subset (same-subset comparison); data: v1.2.3 certified CSV
  Fig6  separation scan, both curves on the dominant subset; data: v1.2.3 certified CSV
  Fig3, Fig4, Fig7, Fig8  copied unchanged from the v1.2.3 archive (certified versions)
Run: controls/.venv_np243/Scripts/python.exe revision_draft/figures_src/make_figures_revA.py
"""
import csv, io, math, os, shutil, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V = os.path.join(ROOT, "controls", "v123_zenodo_readonly", "extracted", "PNOAHA-dz-unmix-bounds-379e168")
OUT = os.path.join(ROOT, "revision_draft", "figures"); os.makedirs(OUT, exist_ok=True)
OI = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
      "vermillion": "#D55E00", "grey": "#808080"}
RC = {"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.8}


def fig1():
    from matplotlib.transforms import Bbox
    plt.rcParams.update(RC)
    g = lambda x, mu, s: np.exp(-0.5 * ((x - mu) / s) ** 2)
    fig, ax = plt.subplots(figsize=(7.2, 4.1)); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    ax.text(4.95, 5.82, "Simulation pipeline", ha="center", fontsize=9, fontweight="bold")
    labels = ["$K$ Gaussian\ncomponents", "Mixture sample,\n$\\mathbf{w}\\sim\\mathrm{Dir}(\\alpha\\mathbf{1}_K)$,\nmeasurement\nerror $\\eta$", "KDE\n(fixed\nbandwidth)",
              "Fit with known\n(supervised)\nor learned\n(unsupervised)\ncomponents", "Weight error,\nTop-1 accuracy"]
    cxs = [1.0, 2.975, 4.95, 6.925, 8.9]; pales = ["#DCE9F5"] * 3 + ["#FCE7D2", "#E2F2EC"]
    for cx, lab, fc in zip(cxs, labels, pales):
        ax.add_patch(FancyBboxPatch((cx - 0.8, 4.7 - 0.675), 1.6, 1.35, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="k", lw=1.0))
        ax.text(cx, 4.7, lab, ha="center", va="center", fontsize=7.0)
    for x0, x1 in zip(cxs[:-1], cxs[1:]):
        ax.annotate("", xy=(x1 - 0.83, 4.7), xytext=(x0 + 0.83, 4.7), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax.text(4.95, 3.16, "Design factors varied in the study", ha="center", fontsize=9, fontweight="bold")
    xg = np.linspace(0, 10, 801)                             # fine grid: smooth curves at any zoom
    a1 = ax.inset_axes([0.05, 0.105, 0.25, 0.30])
    for mu in np.linspace(2.0, 8.0, 5):                      # equally spaced means, Delta/sigma = 1.5/0.5 = 3
        a1.plot(xg, g(xg, mu, 0.5), color=OI["blue"], lw=1.3)
    a1.set_title("number of components $K$", fontsize=7)
    a2 = ax.inset_axes([0.37, 0.105, 0.25, 0.30])
    s0, eta = 0.5, 0.10                                      # schematic values
    for mu in (2.5, 7.0):
        s = np.sqrt(s0 ** 2 + eta ** 2 * (mu ** 2 + s0 ** 2))  # sd of y(1 + xi), xi ~ N(0, eta^2) (Section 2.1)
        a2.plot(xg, g(xg, mu, s0), color=OI["blue"], lw=1.3)                # without measurement error
        a2.plot(xg, g(xg, mu, s) * s0 / s, color=OI["vermillion"], lw=1.3)  # with measurement error: broader, same area
    a2.set_title("relative measurement error $\\eta$", fontsize=7)
    a3 = ax.inset_axes([0.69, 0.105, 0.25, 0.30])
    a3.plot(xg, g(xg, 3.2, 0.7) + g(xg, 6.8, 0.7), color=OI["green"], lw=1.5); a3.plot(xg, g(xg, 4.6, 0.7) + g(xg, 5.6, 0.7), color=OI["vermillion"], lw=1.5)
    a3.set_title("standardized spacing $\\Delta/\\sigma$", fontsize=7)
    for a in (a1, a2, a3):
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_edgecolor(OI["grey"]); s.set_linewidth(0.7)
        for ln in a.lines: ln.get_path().should_simplify = False  # write every grid point (no path simplification)
    fig.canvas.draw(); r = fig.canvas.get_renderer()          # save the drawn content only (not the hidden axes) with an even margin
    bb = Bbox.union([t.get_window_extent(r) for t in [*ax.patches, *ax.texts]] + [a.get_tightbbox(r) for a in (a1, a2, a3)])
    bb = bb.transformed(fig.dpi_scale_trans.inverted()).padded(0.04)
    for ext in ("pdf", "png"): fig.savefig(os.path.join(OUT, f"Fig1.{ext}"), dpi=300, bbox_inches=bb)
    plt.close(fig)


def fig2():
    src = io.open(os.path.join(V, "fig_sigma_err_phase.py"), encoding="utf-8").read()
    patches = [
        ('r"endmember separation  $\\rho$  (KS distance)"', 'r"KS distance between the two components  $\\rho$"'),
        ('"grains per sample  $n$"', '"sample size  $N$"'),
        ('r"measured $\\sigma_{\\mathrm{err}}$  (supervised KL-NMF)"', 'r"measured $\\sigma_{\\mathrm{err}}$"'),
        ('label=r"theory $C/(\\sqrt{n}\\,\\rho)$"', 'label=r"$C/(\\sqrt{N}\\,\\rho)$"'),
        ('label="$K=2$ pairwise-law regime"', 'label="$K=2$, cells used for the constant"'),
        ('label="$K=2$ vertex-collapse"', 'label=r"$K=2$, cells with $N<3\\rho^{-2}$"'),
        ('label="$K=3$ well-separated (above pairwise reference)"', 'label=r"$K=3$, cells with $N\\geq3\\rho^{-4}$"'),
        ('label="$K=3$ vertex-collapse"', 'label=r"$K=3$, cells with $N<3\\rho^{-4}$"'),
        ('r"(b)  pairwise law directly measured ($K{=}2$); $K{=}3$ finite-$n$ above pairwise reference"', 'r"(b)  $K{=}2$ and $K{=}3$: measured spread against $1/(\\sqrt{N}\\,\\rho)$"'),
        ('f"$K{{=}}2$ pairwise-regime slope $={slope:+.2f}$\\n(theory $+1$)"', 'f"$K{{=}}2$ slope (filled) $={slope:+.2f}$\\n(theory $+1$)"'),
    ]
    for old, new in patches:
        assert src.count(old) == 1, (src.count(old), old)
        src = src.replace(old, new)
    argv = sys.argv
    sys.argv = ["fig_sigma_err_phase.py", "--json", os.path.join(V, "out_phase", "sigma_err_slope_numpy_certified.json"), "--out", os.path.join(OUT, "Fig2")]
    try:
        exec(compile(src, "fig_sigma_err_phase_relabelled.py", "exec"), {"__name__": "__main__"})
    finally:
        sys.argv = argv
    io.open(os.path.join(HERE, "fig_sigma_err_phase_relabelled.py"), "w", encoding="utf-8", newline="\n").write(src)
    plt.rcdefaults()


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


def fig5_fig6():
    plt.rcParams.update(RC)
    out = {}
    x, agg = load_axis("noise")
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ms, ss = agg("sup_top1_dom_mean"); mu, su = agg("uns_top1_dom_mean")
    band(ax, 100 * x, ms, ss, OI["blue"], "supervised", "o"); band(ax, 100 * x, mu, su, OI["orange"], "unsupervised", "s")
    ax.axhline(0.85, color=OI["green"], ls=":", lw=1.0, label="threshold 0.85")
    ax.set_xlabel("relative measurement error $\\eta$ (%)"); ax.set_ylabel("Top-1 dominant accuracy"); ax.set_ylim(0.8, 1.0); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); [fig.savefig(os.path.join(OUT, f"Fig5.{e}"), dpi=400) for e in ("pdf", "png")]; plt.close(fig)
    out["noise"] = dict(sup=[float(ms[0]), float(ms[-1])], uns=[float(mu[0]), float(mu[-1])])
    x, agg = load_axis("sep")
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ms, ss = agg("sup_top1_dom_mean"); mu, su = agg("uns_top1_dom_mean")
    band(ax, x, ms, ss, OI["blue"], "supervised", "o"); band(ax, x, mu, su, OI["orange"], "unsupervised", "s")
    ax.axhline(1 / 3, color="k", ls=":", lw=1.0, label="chance (1/3)"); ax.axhline(0.85, color=OI["green"], ls="--", lw=1.0, label="threshold 0.85")
    i = np.where(ms < 0.85)[0][-1]; xc = x[i] + (0.85 - ms[i]) * (x[i + 1] - x[i]) / (ms[i + 1] - ms[i])
    ax.axvline(xc, color=OI["grey"], lw=0.8)
    ax.set_xlabel("standardized spacing $\\Delta/\\sigma$"); ax.set_ylabel("Top-1 dominant accuracy"); ax.set_ylim(0.2, 1.02); ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); [fig.savefig(os.path.join(OUT, f"Fig6.{e}"), dpi=400) for e in ("pdf", "png")]; plt.close(fig)
    out["sep"] = dict(crossing=float(xc), sup_first=float(ms[0]), uns_first=float(mu[0]), uns_min=float(mu.min()))
    return out


if __name__ == "__main__":
    fig1(); fig2(); info = fig5_fig6()
    for src, dst in (("atlas_rerun/results_v2/figures/Fig3_atlas_certified.pdf", "Fig3.pdf"), ("compstat_fix/figures_certified/Fig2_source_number_K.pdf", "Fig4.pdf"),
                     ("compstat_fix/figures_certified/Fig5_supervised_advantage.pdf", "Fig7.pdf"), ("figures/Fig8_real_diagnostic.pdf", "Fig8.pdf")):
        shutil.copyfile(os.path.join(V, *src.split("/")), os.path.join(OUT, dst))
    print(info); print(sorted(os.listdir(OUT)))
