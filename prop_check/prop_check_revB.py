# -*- coding: utf-8 -*-
"""Deterministic checks of Proposition 1 (kernel mismatch) for the revB draft.  No simulation is run here.

What is computed (continuous model on the real line, no measurement error; everything by quadrature):
  (1) the population minimizer of KL(p || q_w) over the full simplex (certified solver of v1.2.3 applied to the
      population density on a fine grid), its interior weights, the weighted mean m(w) and the KKT slack
      1 - S_j of the interior components, against the leading-order values of the proposition;
  (2) the asymptotic variance B/J^2 of the face parameter (sandwich of Online Resource 1, Text D.4) and the
      constant rho_1K * sqrt(2B)/J, against kappa0/sqrt(pi);
  (3) the same constants for the matched-kernel fit and for the likelihood fit to the unsmoothed observations (K = 2);
  (4) the comparison with the stored control runs (controls/results/calib_controls_cells.csv).
Output: revision_draft/build/prop_check_revB.json and a log on stdout.
"""
import os, sys, json, math, csv
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.special import erf, erfinv
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "controls", "scripts"))
from kl_certified_v123 import kl_unmix_certified  # verbatim copy of the v1.2.3 solver

SQPI = math.sqrt(math.pi)


def phi(u, c=0.0, s=1.0):
    return np.exp(-0.5 * ((u - c) / s) ** 2) / (s * math.sqrt(2 * math.pi))


class Model:
    """Standardized model: sigma = 1, component means c_k, bandwidth beta = b/sigma, true weights wstar."""

    def __init__(self, c, wstar, beta, h=0.004, pad=13.0):
        self.c = np.asarray(c, float); self.wstar = np.asarray(wstar, float); self.beta = float(beta)
        self.tau = math.sqrt(1.0 + beta ** 2); self.K = len(self.c)
        lo = self.c.min() - pad * self.tau; hi = self.c.max() + pad * self.tau
        n = int(round((hi - lo) / h)) + 1
        self.u = np.linspace(lo, hi, n); self.h = self.u[1] - self.u[0]
        self.F = np.array([phi(self.u, ck) for ck in self.c])                    # raw components f_k
        self.Fs = np.array([phi(self.u, ck, self.tau) for ck in self.c])         # components smoothed by the kernel
        self.p = self.wstar @ self.Fs                                            # population KDE
        self.g = self.wstar @ self.F                                             # generating density

    def integ(self, y):
        return float(np.trapezoid(y, dx=self.h))

    def scores(self, w, F=None):
        F = self.F if F is None else F
        q = w @ F
        return np.array([self.integ(self.p * F[k] / q) for k in range(self.K)])

    def face_alpha(self, F=None):
        """Maximizer of the population criterion on the endpoint face {(a,0,...,0,1-a)}."""
        F = self.F if F is None else F

        def D(a):
            w = np.zeros(self.K); w[0] = a; w[-1] = 1 - a
            S = self.scores(w, F)
            return S[0] - S[-1]
        return brentq(D, 1e-9, 1 - 1e-9, xtol=1e-15, rtol=1e-15, maxiter=500)

    def full_minimizer(self):
        X = (self.p * self.h)[None, :]; H = self.F * self.h
        W, info = kl_unmix_certified(X, H, mu_warm=200, max_newton=400, tol=1e-12, return_info=True)
        return W[0], float(info["kkt"][0])

    def smooth(self, r, ygrid_mask):
        """psi(y) = int phi_beta(t - y) r(t) dt on the sub-grid selected by ygrid_mask."""
        y = self.u[ygrid_mask]
        out = np.empty(y.size)
        step = 400
        for i in range(0, y.size, step):
            yy = y[i:i + step, None]
            out[i:i + step] = (phi(self.u[None, :], yy, self.beta) * r[None, :]).sum(1) * self.h
        return y, out

    def sandwich_face(self, alpha, F=None, dens=None):
        """J, B and the asymptotic sd constant of the face parameter for the criterion int x_N log q."""
        F = self.F if F is None else F
        w = np.zeros(self.K); w[0] = alpha; w[-1] = 1 - alpha
        q = w @ F; d = F[0] - F[-1]; r = d / q
        J = self.integ(self.p * r ** 2)
        mask = (self.u > self.c.min() - 9.5) & (self.u < self.c.max() + 9.5)
        y, psi = self.smooth(r, mask)
        gy = self.g[mask]
        m1 = float(np.trapezoid(gy * psi, dx=self.h)); m2 = float(np.trapezoid(gy * psi ** 2, dx=self.h))
        B = m2 - m1 ** 2
        return dict(J=J, B=B, mean_score=m1, var_alpha_times_N=B / J ** 2, sd_err_times_sqrtN=math.sqrt(2 * B) / J)


def rho_of(delta_over_sigma):
    return float(erf(delta_over_sigma / (2 * math.sqrt(2))))


out = {}

# ---------------------------------------------------------------- (1)+(2) small-spacing sequence, general K
def small_spacing(a, wstar, beta, eps_list, tag):
    a = np.asarray(a, float); wstar = np.asarray(wstar, float); L = a[-1]
    assert abs(a[0] + L) < 1e-12
    kap0 = 1.0 / (1.0 + beta ** 2); mstar = float(wstar @ a)
    rows = []
    for eps in eps_list:
        M = Model(eps * a, wstar, beta)
        w, kkt = M.full_minimizer()
        S = M.scores(w)
        alpha_face = M.face_alpha()
        m_eps = float(w @ a)
        interior = list(range(1, len(a) - 1))
        slack = [1 - S[j] for j in interior]
        slack_pred = [eps ** 2 * beta ** 2 * (L ** 2 - a[j] ** 2) / 2 for j in interior]
        sw = M.sandwich_face(alpha_face)
        rho1K = rho_of(2 * eps * L)
        rows.append(dict(eps=eps, rho_1K=rho1K, w=w.tolist(), kkt=kkt, max_interior_weight=float(max([w[j] for j in interior], default=0.0)),
                         alpha_face=alpha_face, w1_minus_alpha_face=float(w[0] - alpha_face),
                         m_eps=m_eps, m_pred=kap0 * mstar, m_ratio=(m_eps / (kap0 * mstar) if mstar != 0 else None),
                         S_endpoints=[float(S[0]), float(S[-1])], slack=slack, slack_pred=slack_pred,
                         slack_ratio=[s / sp for s, sp in zip(slack, slack_pred)],
                         C_as=rho1K * sw["sd_err_times_sqrtN"], C_pred=kap0 / SQPI,
                         C_ratio=rho1K * sw["sd_err_times_sqrtN"] / (kap0 / SQPI), J=sw["J"], B=sw["B"], mean_score=sw["mean_score"]))
        r = rows[-1]
        print("%s eps=%.4f rho1K=%.4f w=%s kkt=%.1e | m/pred=%s | slack/pred=%s | C_as=%.5f (pred %.5f, ratio %.4f)" % (
            tag, eps, rho1K, np.array2string(w, precision=6), kkt, ("%.5f" % r["m_ratio"]) if r["m_ratio"] is not None else "n/a",
            ["%.4f" % x for x in r["slack_ratio"]], r["C_as"], r["C_pred"], r["C_ratio"]))
    return dict(a=a.tolist(), wstar=wstar.tolist(), beta=beta, kappa0=kap0, rows=rows)


EPS = [0.4, 0.2, 0.1, 0.05, 0.025]
out["small_spacing"] = {
    "K4_unequal_beta048": small_spacing([-1.0, -0.35, 0.2, 1.0], [0.30, 0.25, 0.20, 0.25], 0.48, EPS, "K4 b/s=0.48"),
    "K4_unequal_beta080": small_spacing([-1.0, -0.35, 0.2, 1.0], [0.30, 0.25, 0.20, 0.25], 0.80, EPS, "K4 b/s=0.80"),
    "K3_equal_543_beta048": small_spacing([-1.0, 0.0, 1.0], [5 / 12, 4 / 12, 3 / 12], 0.48, EPS, "K3 (5,4,3)/12"),
    "K5_unequal_interior_dominant_beta048": small_spacing([-1.0, -0.6, 0.1, 0.5, 1.0], [0.10, 0.15, 0.45, 0.20, 0.10], 0.48, EPS, "K5 interior-dominant"),
    "K2_625_beta048": small_spacing([-1.0, 1.0], [0.625, 0.375], 0.48, EPS, "K2 (0.625,0.375)"),
}

# ---------------------------------------------------------------- expansions (J.4) and Q at general points of the simplex
def expansion_check(a, wstar, beta, eps_list, n_points=6, seed=20261214):
    """(S_j(w) - 1)/eps^2 against G_j(w), and 2{M(w) - M(w')}/eps^2 against Q(w) - Q(w'), at random w (including a vertex
    and a boundary point); the maximal absolute deviations should decrease like eps."""
    a = np.asarray(a, float); wstar = np.asarray(wstar, float); K = len(a)
    tau2 = 1.0 + beta ** 2; mstar = float(wstar @ a)
    rng = np.random.default_rng(seed)
    W = [rng.dirichlet(np.ones(K)) for _ in range(n_points)]
    W.append(np.eye(K)[1]); b = np.zeros(K); b[0], b[2] = 0.3, 0.7; W.append(b)
    G = lambda w: (a - w @ a) * (mstar - tau2 * (w @ a)) + 0.5 * (tau2 - 1) * (a ** 2 - w @ a ** 2)
    Q = lambda w: (tau2 - 1) * (w @ a ** 2) - tau2 * (w @ a) ** 2 + 2 * mstar * (w @ a)
    res = []
    for eps in eps_list:
        M = Model(eps * a, wstar, beta)
        crit = lambda w: M.integ(M.p * np.log(w @ M.F))
        dS = max(float(np.max(np.abs((M.scores(w) - 1) / eps ** 2 - G(w)))) for w in W)
        dQ = max(abs(2 * (crit(W[i]) - crit(W[0])) / eps ** 2 - (Q(W[i]) - Q(W[0]))) for i in range(1, len(W)))
        res.append(dict(eps=eps, max_abs_dev_scores=dS, max_abs_dev_criterion=dQ))
        print("expansion check eps=%.4f: max |(S_j-1)/eps^2 - G_j| = %.3e ; max |2 dM/eps^2 - dQ| = %.3e" % (eps, dS, dQ))
    return dict(a=a.tolist(), wstar=wstar.tolist(), beta=beta, rows=res)


out["expansion_check_K4"] = expansion_check([-1.0, -0.35, 0.2, 1.0], [0.30, 0.25, 0.20, 0.25], 0.48, [0.2, 0.1, 0.05, 0.025, 0.0125])

# ---------------------------------------------------------------- (3)+(4) calibration designs against the stored runs
BETA = 12.0 / 25.0; KAP0 = 625.0 / 769.0
RHOS = [0.05, 0.07, 0.10, 0.14, 0.19, 0.26, 0.35, 0.47]
cells = list(csv.DictReader(open(os.path.join(ROOT, "controls", "results", "calib_controls_cells.csv"), newline="")))
def cell(K, rho, N, est):
    for r in cells:
        if int(r["K"]) == K and abs(float(r["rho"]) - rho) < 1e-9 and int(r["N"]) == N and r["estimator"] == est:
            return r
    raise KeyError((K, rho, N, est))
def wmean(r):
    return [float(x) for x in r["what_mean"].split(";")]

# the 29 K = 2 cells used for the constant (the "LAN" cells of the certified archive file)
V = os.path.join(ROOT, "controls", "v123_zenodo_readonly", "extracted", "PNOAHA-dz-unmix-bounds-379e168")
cj = json.load(open(os.path.join(V, "out_phase", "sigma_err_slope_numpy_certified.json")))
lan = sorted({(round(c["rho"], 4), int(c["N"])) for c in cj["cells"] if c["K"] == 2 and c["regime"] == "LAN"})
assert len(lan) == 29, len(lan)

k2 = []
for rho in RHOS:
    delta = 2 * math.sqrt(2) * float(erfinv(rho))           # Delta/sigma
    M = Model([-delta / 2, delta / 2], [0.625, 0.375], BETA)
    a_face = M.face_alpha(); sw = M.sandwich_face(a_face)
    # matched-kernel fit: dictionary smoothed by the kernel, pseudo-true value = w*
    swm = M.sandwich_face(0.625, F=M.Fs)
    # likelihood fit to the unsmoothed observations: Fisher information of the two-component model
    I = M.integ((M.F[0] - M.F[1]) ** 2 / M.g)
    Ns = [N for (r, N) in lan if abs(r - rho) < 1e-9]
    st = {}
    for est in ("kde_raw", "kde_matched", "bin5_ml"):
        Cs = [float(cell(2, rho, N, est)["sigma_err"]) * math.sqrt(N) * rho for N in Ns]
        st[est] = dict(C_cells=Cs, C_mean=(float(np.mean(Cs)) if Cs else None))
    ratio_cells = [float(cell(2, rho, N, "kde_raw")["sigma_err"]) / float(cell(2, rho, N, "kde_matched")["sigma_err"]) for N in Ns]
    k2.append(dict(rho=rho, delta_over_sigma=delta, n_cells=len(Ns), N_list=Ns,
                   w1_pseudo_true=a_face, w1_leading=0.5 + KAP0 * 0.125,
                   w1_stored_N350=wmean(cell(2, rho, 350, "kde_raw"))[0], w1_stored_N350_mcse=float(cell(2, rho, 350, "kde_raw")["bias_mcse"]),
                   C_as_eq1=rho * sw["sd_err_times_sqrtN"], C_as_matched=rho * swm["sd_err_times_sqrtN"], C_as_mle=rho * math.sqrt(2.0 / I),
                   kappa_as=sw["sd_err_times_sqrtN"] / swm["sd_err_times_sqrtN"],
                   stored=st, stored_sd_ratio_eq1_over_matched=ratio_cells,
                   stored_sd_ratio_mean=(float(np.mean(ratio_cells)) if ratio_cells else None)))
    r = k2[-1]
    print("K2 rho=%.2f: w1 pseudo-true %.4f (stored N=350: %.4f +- %.4f) | C_as eq1 %.4f matched %.4f mle %.4f | stored C mean eq1 %s matched %s unsm %s | kappa_as %.4f stored ratio %s" % (
        rho, a_face, r["w1_stored_N350"], r["w1_stored_N350_mcse"], r["C_as_eq1"], r["C_as_matched"], r["C_as_mle"],
        *[("%.4f" % st[e]["C_mean"]) if st[e]["C_mean"] is not None else "--" for e in ("kde_raw", "kde_matched", "bin5_ml")],
        r["kappa_as"], ("%.4f" % r["stored_sd_ratio_mean"]) if r["stored_sd_ratio_mean"] is not None else "--"))
out["K2_calibration"] = dict(beta=BETA, kappa0=KAP0, C0=KAP0 / SQPI, rows=k2)
allratio = [x for r in k2 for x in r["stored_sd_ratio_eq1_over_matched"]]
out["K2_calibration"]["stored_sd_ratio_29cells"] = dict(n=len(allratio), min=float(min(allratio)), max=float(max(allratio)), mean=float(np.mean(allratio)))
# weighted (by number of calibration cells) mean of the asymptotic constants, for comparison with the 29-cell means
wts = np.array([r["n_cells"] for r in k2], float)
for key in ("C_as_eq1", "C_as_matched", "C_as_mle"):
    out["K2_calibration"]["cellweighted_" + key] = float(np.sum(wts * np.array([r[key] for r in k2])) / wts.sum())
print("29-cell stored sd ratio eq1/matched: min %.4f max %.4f mean %.4f; cell-weighted asymptotic constants: eq1 %.4f matched %.4f mle %.4f" % (
    min(allratio), max(allratio), np.mean(allratio), out["K2_calibration"]["cellweighted_C_as_eq1"],
    out["K2_calibration"]["cellweighted_C_as_matched"], out["K2_calibration"]["cellweighted_C_as_mle"]))

k3 = []
WS3 = np.array([5, 4, 3]) / 12.0
for rho in RHOS:
    delta = 2 * math.sqrt(2) * float(erfinv(rho))
    M = Model([-delta, 0.0, delta], WS3, BETA)
    w, kkt = M.full_minimizer(); S = M.scores(w)
    lead = [0.5 + KAP0 / 12, 0.0, 0.5 - KAP0 / 12]
    row = dict(rho=rho, delta_over_sigma=delta, w_pseudo_true=w.tolist(), kkt=kkt, slack_interior=float(1 - S[1]),
               slack_leading=float(BETA ** 2 * delta ** 2 / 2), bias_norm_pseudo_true=float(np.linalg.norm(w - WS3)),
               w_leading=lead, bias_norm_leading=float(np.linalg.norm(np.array(lead) - WS3)))
    for N in (160, 350):
        c = cell(3, rho, N, "kde_raw")
        row["stored_N%d" % N] = dict(w_mean=wmean(c), bias=float(c["bias_l2"]), bias_mcse=float(c["bias_mcse"]),
                                      sigma_err=float(c["sigma_err"]), frac_interior_zero=float(c["frac_interior_zero"]))
        cm = cell(3, rho, N, "kde_matched"); cu = cell(3, rho, N, "bin5_ml")
        row["stored_N%d" % N]["frac_interior_zero_matched"] = float(cm["frac_interior_zero"])
        row["stored_N%d" % N]["frac_interior_zero_unsmoothed"] = float(cu["frac_interior_zero"])
    if w[1] < 1e-10:   # pinned at the population level: face sandwich applies
        sw = M.sandwich_face(float(w[0]))
        rho13 = rho_of(2 * delta)
        row["C_as_face"] = rho13 * sw["sd_err_times_sqrtN"]; row["rho_13"] = rho13
        for N in (160, 350):
            row["stored_N%d" % N]["C_stored"] = row["stored_N%d" % N]["sigma_err"] * math.sqrt(N) * rho13
    k3.append(row)
    print("K3 rho=%.2f: pseudo-true %s kkt %.1e slack %.3e (leading %.3e) bias %.4f | stored N=160 %s bias %.4f, N=350 %s bias %.4f | C_as_face %s stored C %s" % (
        rho, np.array2string(w, precision=4), kkt, row["slack_interior"], row["slack_leading"], row["bias_norm_pseudo_true"],
        np.array2string(np.array(row["stored_N160"]["w_mean"]), precision=4), row["stored_N160"]["bias"],
        np.array2string(np.array(row["stored_N350"]["w_mean"]), precision=4), row["stored_N350"]["bias"],
        ("%.4f" % row["C_as_face"]) if "C_as_face" in row else "--",
        [("%.4f" % row["stored_N%d" % N]["C_stored"]) for N in (160, 350)] if "C_as_face" in row else "--"))
out["K3_calibration"] = dict(beta=BETA, kappa0=KAP0, rows=k3)

# frequency of a zero interior weight in the K = 3 cells, by N (all three fits), for the boundary sentence
fz = []
for rho in RHOS:
    for N in (20, 30, 45, 70, 105, 160, 240, 350):
        fz.append(dict(rho=rho, N=N, **{e: float(cell(3, rho, N, e)["frac_interior_zero"]) for e in ("kde_raw", "kde_matched", "bin5_ml")}))
out["K3_frac_interior_zero"] = fz
print("K3 frac interior zero (rho<=0.19), eq1 / matched / unsmoothed:")
for rho in (0.05, 0.07, 0.10, 0.14, 0.19):
    print("  rho=%.2f " % rho + "  ".join("N=%d: %.2f/%.2f/%.2f" % (d["N"], d["kde_raw"], d["kde_matched"], d["bin5_ml"]) for d in fz if abs(d["rho"] - rho) < 1e-9 and d["N"] in (45, 160, 240, 350)))

# crossover sample size of the leading-order remark (K = 2), for the record
def nstar(rho, w1, kap):
    return (1 + kap) / (1 - kap) / (2 * math.pi * rho ** 2 * (w1 - 0.5) ** 2)
out["crossover_K2"] = [dict(rho=rho, N_star_kappa0=nstar(rho, 0.625, KAP0)) for rho in (0.10, 0.14, 0.19, 0.26, 0.35, 0.47)]
print("crossover N* (kappa0):", [(d["rho"], round(d["N_star_kappa0"])) for d in out["crossover_K2"]])

# predicted leading constants at other bandwidth ratios (not tested by any stored run; listed for the record only)
out["C0_other_bandwidths"] = [dict(b_Ma=b, b_over_sigma=b / 25.0, kappa0=625.0 / (625.0 + b * b), C0=625.0 / (625.0 + b * b) / SQPI) for b in (6.0, 12.0, 24.0)]
out["kappa0_sigma15_b12"] = 225.0 / (225.0 + 144.0)

json.dump(out, open(os.path.join(HERE, "prop_check_revB.json"), "w"), indent=1)
print("written prop_check_revB.json")
