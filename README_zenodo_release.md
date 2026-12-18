# dz-unmix-bounds v1.3.0 — comparison of three fits, checks of Proposition 1, and figure scripts


This release adds to dz-unmix-bounds v1.2.3 (version DOI 10.5281/zenodo.23524996; concept DOI 10.5281/zenodo.20768131)
the scripts and outputs written after v1.2.3 for the manuscript

> Pan, L. *Smoothed data, unsmoothed components: minimum Kullback–Leibler estimation of mixing weights with
> overlapping known components.*

Section, table and figure numbers below are those of that manuscript and its Supplementary Material.
Nothing of v1.2.3 is changed; all files below are new.

## 1. What is added

| folder | content | manuscript |
|---|---|---|
| `controls/scripts/` | scripts of the comparison of the estimator with the matched-kernel and unsmoothed fits | Sections 3.6 and 5.4, Table 6, Fig. 5; Supplementary Material, Text I |
| `controls/results/` | outputs of those scripts (per-cell and per-configuration results, summaries, two summary figures) | as above |
| `controls/results/auxiliary/` | first run of the calibration cells under numpy 2.5.5, not used for any result (see Section 6) | none |
| `prop_check/` | deterministic numerical checks of Proposition 1, with their output and log | Supplementary Material, Text J.6 |
| `figures_src/` | the two scripts that draw Figs. 1–8 (the schematic of Fig. 1, and Figs. 2–8 from the certified outputs of v1.2.3 and from `controls/results/`), and the check report written while drawing Figs. 3–8 | Figs. 1–8 |
| `figures_revB/` | Figs. 1–8 as used in the manuscript (PDF and PNG) | Figs. 1–8 |
| `tables_src/` | `numbers_revB.py` and its output `numbers_revB.json`: summary statistics computed from the archived outputs of v1.2.3 and from `controls/results/controls_summary.json` | single-axis table; atlas coverage counts and coverage table; Supplementary Material, Text D.5 |
| `requirements_controls.txt` | software versions of the runs | |
| `SHA256SUMS.txt` | SHA256 of every file of this release except itself | |

## 2. Files and the results they support

**Calibration cells, three fits (Section 3.6; Supplementary Material, Text I).**
`controls/scripts/run_calib_controls.py` regenerates, with the generator and random streams of v1.2.3, the samples of the
noise-free calibration of the manuscript (K = 2, 3; eight values of the Kolmogorov–Smirnov distance ρ from 0.05 to 0.47;
N in {20, 30, 45, 70, 105, 160, 240, 350}; 600 replicates per cell; per-cell seed 20260611 + 1000 K + int(10⁴ ρ),
reused across N) and fits on the same samples the estimator of the manuscript (`kde_raw`), the matched-kernel fit
(`kde_matched`) and the unsmoothed fit (`bin5_ml`, multinomial likelihood of 5-Ma counts with exact bin probabilities),
plus two checks of binning and dictionary discretization (`bin5_point`, `bin05_ml`).
Outputs: `controls/results/calib_controls.json`, `calib_controls_cells.csv`.
The `kde_raw` column reproduces the certified calibration of v1.2.3 (largest absolute difference of σ_err over the 128
cells 4.2 × 10⁻¹⁴).

**Separation scan, three fits (Section 5.4, Table 6, Fig. 5; Text I).**
`controls/scripts/run_scan_controls.py --design sep` regenerates the datasets of the separation scan of the manuscript
(K = 3, σ = 25 Ma, η = 0.05, 40 values of Δ/σ from 0.3 to 6, seeds 1–50, five-fold cross-validation; 2000
configurations) and fits the estimator (`kde_raw`), the matched-kernel fit (`kde_bw`), the unsmoothed fit (`bin_raw`)
and two noise-matched variants (`kde_full`, `bin_noise`).
Outputs: `controls/results/scan_controls_sep.json`, `scan_controls_sep_perconfig.csv`.

**Atlas row K = 2, η = 0.40 (Section 5.6; Text I.5).**
`controls/scripts/run_scan_controls.py --design k2eta040 --seeds 100` does the same on the 25 values of Δ/σ of that atlas
row with seeds 1–100 (2500 configurations).
Outputs: `controls/results/scan_controls_k2eta040.json`, `scan_controls_k2eta040_perconfig.csv`.

**Summaries.** `controls/scripts/summarize_controls.py` reads the outputs above and the certified outputs of v1.2.3 and
writes `calib_controls_summary_wide.csv`, `scan_controls_sep_summary.csv`, `scan_controls_k2eta040_summary.csv`,
`controls_summary.json` (every summary number) and the figures `fig_controls_sep.{pdf,png}` and
`fig_controls_calib_K3.{pdf,png}`.

**Shared code.** `controls/scripts/common_controls.py` (dictionaries, KDE, binned counts and the calls to the solver) and
`controls/scripts/kl_certified_v123.py`, a byte-identical copy of `compstat_fix/kl_certified.py` of v1.2.3 (the
certified solver, Algorithm 1 of the manuscript, without the atlas-only repair stage).

**Numerical checks of Proposition 1 (Supplementary Material, Text J.6).** `prop_check/prop_check_revB.py` computes, by
quadrature and without simulation, the population minimizer of the criterion over the simplex and its weighted mean and
KKT slack, the asymptotic variance of the face parameter and the constant of the sampling spread, for the estimator and,
with K = 2, for the matched-kernel and unsmoothed fits, and compares them with the leading-order values of the
proposition and with the stored calibration runs (`controls/results/calib_controls_cells.csv`).
Outputs: `prop_check/prop_check_revB.json`; `prop_check/prop_check_revB.log` is its console output.

**Figures 1 and 2.** `figures_src/make_figures_revA.py` draws Fig. 1 (framework schematic) and Fig. 2 (calibration).
Fig. 2 is drawn by the plotting script `fig_sigma_err_phase.py` of v1.2.3, executed from a copy with relabelled axes
and legends, from the certified calibration output of v1.2.3 (`out_phase/sigma_err_slope_numpy_certified.json`); every
patch is asserted to match the source exactly, and no data are changed. The script was written for an earlier draft of
the manuscript and its docstring uses the figure numbers of that draft. It writes the figures of that draft to
`<root>/revision_draft/figures/`, of which only Fig1 and Fig2 are figures of the manuscript, and it saves the
relabelled copy of the plotting script as `fig_sigma_err_phase_relabelled.py` next to itself; that copy is a by-product
of the run and is not part of this release.

**Figures 3–8.** `figures_src/make_figures_revB.py` copies Figs. 1 and 2 from the output of `make_figures_revA.py` and
draws Fig. 3 (number of components), Fig. 4 (measurement noise),
Fig. 5 (separation, three fits), Fig. 6 (supervised advantage), Fig. 7 (joint atlas) and Fig. 8 (library-and-sample-size
screen) from the certified CSV files of v1.2.3 and from `controls/results/`. For Figs. 3, 6, 7 and 8 it executes copies
of the plotting scripts of v1.2.3 with relabelled axes and legends; every patch is asserted to match the source
exactly. No data are changed. It writes the check report `figures_src/make_figures_revB_report.json`: the end values
of the two curves of Fig. 4, the crossings of 0.85 in Fig. 5 together with the values stored in
`controls/results/controls_summary.json`, the largest difference between the refitted and the archived curve of the
estimator in Fig. 5 (zero), and the reference lines of Fig. 8 with a check that the numbers of Fig. 8 are identical to
those of v1.2.3.

**Summary numbers computed from archived outputs.** `tables_src/numbers_revB.py` computes, without new simulation, summary
numbers printed in the manuscript: (a) the means and Monte Carlo standard errors of the single-axis scans in the single-axis
table, from `compstat_fix/results_certified/applicability_*.csv` of v1.2.3 (it also computes a seed-bootstrap interval for the
0.85 crossing on the separability axis); (b) the atlas coverage counts and the entries of the coverage table, from
`atlas_rerun/results_v2/phase3d_cellsummary_certified.csv` of v1.2.3; and (c) the calibration constant C by rho reported in
Supplementary Material, Text D.5, from `out_phase/sigma_err_slope_numpy_certified.json` of v1.2.3. It also collects numbers of
the stored control runs from `controls/results/controls_summary.json`. Output: `tables_src/numbers_revB.json`. The script also
writes TeX fragments with the suffix `_revB` next to itself; these fragments are by-products of the run and are not part of
this release. Its docstring and comments use the table and figure numbers and the name "Online Resource 1" (now Supplementary
Material) of an earlier draft of the manuscript; the file is archived exactly as it was run.

## 3. Software

Python 3.12.10 with numpy 2.4.3, scipy 1.17.1, scikit-learn 1.8.0 and matplotlib 3.10.9; the full list of pinned versions
is in `requirements_controls.txt`. The run scripts use one BLAS thread per worker process. Each cell or configuration
has its own seed and the outputs are sorted before they are written, so the number of worker processes (`--procs`)
does not enter the results. Keep numpy 2.4.3 for exact reproduction (Section 6).

## 4. Directory layout needed to rerun

The scripts locate their inputs relative to a working root two folders above their own folder. They were run in the
following layout, which has to be recreated to rerun them (`<root>` is any empty folder):

```
<root>/code/dz-unmix-bounds-v122/          v1.2.3 extracted here as well: only dz_unmixing_experiment.py and
                                            scan/applicability_scan.py are used, and they are byte-identical in v1.2.2 and v1.2.3
<root>/controls/v123_zenodo_readonly/extracted/PNOAHA-dz-unmix-bounds-379e168/
                                            v1.2.3 extracted (the folder name is that of the archive of v1.2.3)
<root>/controls/scripts/                    controls/scripts/ of this release
<root>/controls/results/                    controls/results/ of this release (the run scripts write here)
<root>/revision_draft/build/                prop_check/prop_check_revB.py of this release (writes prop_check_revB.json here);
                                            also tables_src/ of this release (numbers_revB.py; writes numbers_revB.json here)
<root>/revision_draft/figures_src/          figures_src/ of this release (make_figures_revA.py and make_figures_revB.py)
<root>/revision_draft/figures/              created by make_figures_revA.py (only Fig1 and Fig2 are used)
<root>/revision_draft/figures_revB/         created by make_figures_revB.py (Figs. 1-8; Figs. 1 and 2 copied from
                                            revision_draft/figures/)
```

## 5. Command lines (from `<root>`)

```
python controls/scripts/run_calib_controls.py --procs 18
python controls/scripts/run_scan_controls.py --design sep --procs 18
python controls/scripts/run_scan_controls.py --design k2eta040 --seeds 100 --procs 18
python controls/scripts/summarize_controls.py
python -B revision_draft/build/prop_check_revB.py > prop_check_revB.log
python -B revision_draft/build/numbers_revB.py
python revision_draft/figures_src/make_figures_revA.py
python -B revision_draft/figures_src/make_figures_revB.py
```

The archived runs used 18 worker processes on a workstation with 22 logical cores and took about 41 s (calibration cells), 18 min
(separation scan) and 28 min (atlas row); the checks of Proposition 1 take about one minute. `--smoke` runs a few cells
or configurations only and writes files with the suffix `_smoke`. Run `make_figures_revA.py` before
`make_figures_revB.py`, which copies Figs. 1 and 2 from `revision_draft/figures/`.

## 6. Auxiliary files (`controls/results/auxiliary/`)

Not used for any result of the manuscript; kept only to document the runs.

| file | what it is |
|---|---|
| `calib_controls_np255_firstrun.json`, `calib_controls_np255_firstrun_cells.csv` | first complete run of the calibration cells under numpy 2.5.5; 2 of the 128 cells differ from the certified archive by about 1e-4 because one replicate sample differs in each, the other 126 agree to 5e-14; the archived results were rerun under numpy 2.4.3 |

## 7. Integrity

From the folder of this README: `sha256sum -c SHA256SUMS.txt`.

## 8. Provenance and use of AI tools

The scripts in `controls/scripts/` other than `kl_certified_v123.py`, the script in `prop_check/`, the scripts in
`figures_src/` and the script in `tables_src/` were written and run in December 2026 with the assistance of Claude Fable 5.2 (model identifier
claude-fable-5-2; Anthropic) and reviewed with the assistance of Gemini 4 Carbon High (gemini-4-carbon-high; Google),
under the direction of the author, who is responsible for them (manuscript, Section 4 and the declaration of generative
AI). The function `fig1()` of `figures_src/make_figures_revA.py`, which draws Fig. 1, was revised and run on 18 December
2026 with the assistance of Claude Opus 5.5 (model identifier claude-opus-5-5; Anthropic), also under the direction of
the author. The docstrings keep the working labels of the project (for example "P0-2", "Decision 1A", "revB draft"); the
files are archived exactly as they were run.

## 9. Licence and citation

MIT licence, as for the rest of the repository. Creator: Lujia Pan (ORCID 0009-0004-2103-0193), School of Mathematical
Sciences, Hebei Normal University. Cite this version as: Pan, L. (2026). Applicability boundaries of NMF detrital-zircon
unmixing: reproducibility package (dz-unmix-bounds), version 1.3.0 [software and dataset]. Zenodo. Concept DOI https://doi.org/10.5281/zenodo.20768131
(the version DOI is assigned when this release is published).
