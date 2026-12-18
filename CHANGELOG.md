# Changelog

All notable changes to this reproducibility package. Version DOIs are minted by
Zenodo from the GitHub releases (concept DOI: https://doi.org/10.5281/zenodo.20768131,
which always resolves to the latest version).

## [1.3.0] - 2026-12-18

Adds the scripts and outputs written after v1.2.3. Nothing of v1.2.3 is changed.

- Added `controls/` (comparison of the estimator with the matched-kernel and unsmoothed fits),
  `prop_check/` (numerical checks of Proposition 1), `figures_src/`, `figures_revB/` (Figs. 1-8),
  `tables_src/`, `requirements_controls.txt`, `README_zenodo_release.md` and `SHA256SUMS.txt`.
- Fig. 1 in `figures_revB/` is the revised schematic of 18 December 2026.
- Version metadata: 1.3.0, date-released 2026-12-18.

## [1.2.3] - 2026-10-21

Certified solver and recomputed CompStat outputs (atlas + single-axis/calibration).

- Added `compstat_fix/kl_certified.py` (Algorithm 2) and `compstat_fix/kl_certified_v2.py`
  (exact floor-free column-rescaled KKT certificate and repair stage used for the
  joint atlas). Convergence diagnosis scripts and JSON under `compstat_fix/`.
- Added recomputed single-axis and calibration outputs under `compstat_fix/`
  (`results_certified/`, `figures_certified/`, `out_phase/sigma_err_slope_numpy_certified.json`,
  `solver_convergence.json`, section-5 number extracts) and certified Fig. 2
  (`figures/fig_sigma_err_phase_certified.*`; CompStat numbering).
- Added `atlas_rerun/` bundle: atlas unit runner, Slurm wrapper, postprocess, merge,
  smoke test, and **summary** outputs from D107 job 269547
  (`results_v2/phase3d_cellsummary_certified.csv`, `phase3d_cell_compare.csv`,
  `kkt_uncertified.csv`, `postprocess_report.json`, certified and archived-samescript
  Fig. 3). Per-unit JSON dumps (~816 MB) are omitted; available on request (size),
  consistent with the omitted 560 MB per-seed `phase3d.csv`.
- Fig. 2 panel labels: "floor" → "pairwise reference" (`fig_sigma_err_phase.py`).
- Version metadata: 1.2.3, date-released 2026-10-21. Accompanies the *Computational
  Statistics* manuscript rewrite (KS-distance criterion + certified Monte Carlo).

## [1.2.2] - 2026-10-20

Metadata and documentation corrections only; no code, data or result changes.

- `.zenodo.json` and README: the unsupervised baseline is described correctly as
  scikit-learn NMF with Frobenius loss (`beta_loss="frobenius"`, `solver="cd"`, in
  `dz_unmixing_experiment.fit_nmf`); only the supervised fixed-dictionary unmixer uses
  KL-divergence multiplicative updates. v1.2.1 wrongly said "supervised and unsupervised KL-NMF".
- README: single-axis scan count corrected to 4250 configurations = 85 axis settings
  (40 separation + 40 noise + 5 K) x 50 seeds; v1.2.1 wrongly said "50 seeds each" on top.
- README / `.zenodo.json`: per-seed atlas raw size given as 560 MB (559,871,808 bytes;
  187 MB gzipped), rounded correctly.
- Version metadata: 1.2.2, date-released 2026-10-20.

## [1.2.1] - 2026-10-19

- Released from branch `release-v1.2.1` (based on `release-v1.2.0`).
- Added selected SI B.6/C.6-C.7/D.1-D.6/E.1-E.9 probes, eight small historical
  summaries, source hashes, exact per-script commands and isolated execution checks.
  The B.6 Dirichlet probe is a labelled reconstruction, not a recovered original.
- Added atlas generator, array dispatcher, merge script and portable Slurm wrapper;
  recorded the distinction between the planned full grid and partial saved atlas.
- Documented all Fig.3 CLI flags and seed; verified four R=600 cells against the
  saved JSON to floating-point precision. Existing scan defaults are unchanged.
- Withdrew the unverified claim that per-seed atlas raw has a separate public
  archive; raw is omitted and may be requested from the author. No DOI invented.
- Fixed Fig.1 companion label to `Pan, submitted-a` and re-rendered PDF/PNG/SVG.
  Added Barthelme & Usevich (2021), using the paper's existing reference data.
- Real-sample record corrections (data/realdata_k1_samples): 05FW007 restored to 59
  analyses (two analyses lost by a cross-sample de-duplication error); 100821-1 / -3
  rebuilt within the original supplementary-table boundaries (81 / 110). Fig. 8 and
  fig8_diagnostic_numbers.json re-rendered: total 1091 analyses, 31-110 per sample,
  predicted spread 0.0667-0.1527, rho_crit 0.1287-0.2425; library KS distances unchanged.
- Figure wording: Fig. 3 (repo Fig7_sigma_err_phase) and Fig. 8 in-figure labels now
  state the external reference and illustrative substitutions conditionally; numbers unchanged.
- data/realdata_k1_samples/README.md: per-sample range corrected to 31-110; dataset
  licences (CC BY 4.0) and compilers recorded from the OneDZ and Figshare records;
  open lower/upper Tuchengzi label linkage and the SL0932 103 Ma analysis disclosed.
- Updated version metadata (version 1.2.1, date-released 2026-10-19).
- Recorded numerical matches, mismatches and reduced-test limits; this preparation
  does not certify that every quoted supplementary number has been reproduced.

## [1.2.0] - 2026-10-19

Accompanies the manuscript as submitted to *Sedimentary Geology*.

### Added
- `analysis/bias_rmse.py` and its output `analysis/bias_rmse_allcells.csv`: bias / RMSE
  decomposition of the Fig. 3 sigma_err harness (`out_phase/sigma_err_slope_numpy.json`).
  Per cell: sampling spread (sqrt of the covariance trace and the leading-eigenvalue
  sigma_err), L2 bias of the Monte-Carlo mean against the design weights, its Monte-Carlo
  standard error, and RMSE. Reproduces the K = 2 calibration C = 0.500 +/- 0.026 and the
  persistent K = 3 pinning bias (about 0.4) reported in the paper.
- `analysis/pop_kl_example.py`: population-level (infinite-grain) KL-NMF example showing
  estimator bias for a raw-sigma dictionary versus a broadened (sigma^2 + bw^2) dictionary.
- `make_graphical_abstract.py` and `figures/GraphicalAbstract.{pdf,png}`: graphical abstract
  rebuilt from measured data (sampling SD and RMSE vs rho; separability cliff).
- SVG versions of the figures; `figures/Fig7_sigma_err_phase_report.txt`.
- `requirements.txt` with tested versions; this `CHANGELOG.md`.

### Changed
- `make_fig6_phase_atlas.py` (paper Fig. 2): cells drawn with `pcolormesh` on true cell
  edges (midpoints between grid values), so cells are no longer shifted by half a cell;
  nanmean over seeds (untested / timed-out cells stay grey); reads
  `scan/phase3d_cellsummary.csv` via `PHASE3D_CSV`.
- `make_paper2_figures.py` (paper Figs. 4-7): noise axis of paper Fig. 5 relabelled from
  "multiplicative 2-sigma" to relative Gaussian 1-sigma noise eta (the generator's
  definition); in-figure titles moved to captions; 400 dpi PNG; cosmetic polish.
- `make_fig8_real_diagnostic.py` (paper Fig. 8): panel annotation "weights recoverable"
  replaced by "far from overlap regime" (the diagnostic is a variance / separability screen,
  not a total-error certificate).
- `fig_sigma_err_phase.py` (paper Fig. 3), `make_fig1_framework.py` (paper Fig. 1): label
  wording ("pairwise-law regime", "vertex-collapse", lower-case panel letters) and styling.
- All figures re-rendered from the archived inputs (numbers unchanged;
  `fig8_diagnostic_numbers.json` identical to v1.1).
- README / CITATION.cff / .zenodo.json: target journal now *Sedimentary Geology*
  (submitted); "Minerals" removed; paper-vs-repository figure numbering map updated;
  dependencies (scikit-learn, SciPy, NumPy >= 2.0 for `numpy.trapezoid`) documented;
  data-licence note (MIT code vs. original licences of the real samples).
- `data/realdata_k1_samples/README.md`: stratigraphic age wording revised (see
  "Sample ages" in that file); the blanket "Lower Cretaceous" label is no longer used.

## [1.1] - 2026-08-01
- Real-sample a-priori diagnostic (Fig. 8) and the 15 real per-grain age samples.

## [1.0] - 2026-06-20
- Initial reproducibility package.
