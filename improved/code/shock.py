"""Automation scenario of Freund and Mann (March 18, 2026 version), Section 4.1 and Figure 10.

Written from the rendered PDF pages: partial automation (Appendix A.3, PDF page 47), the new task
weights (PDF page 13), the automation threshold (A.6) computed task by task from the most exposed
down, each from the equilibrium after the previous one (PDF pages 48 to 49), new GE prices
((9), (10), B.2; PDF pages 12, 45 to 47, 53), the wage change of (11) (PDF pages 13 to 14), a
simulation of 50,000 workers (line 1037 of the text) with varsigma = 0 (footnote 24), occupation
averages by pre-shock occupation, effective exposure sum_tau zeta_tau A_o,tau (lines 1435 to 1436),
and the employment-weighted quadratic fit (line 1418).

Technology of occupation o after automation steps: labor weights alpha_l (O, K), the composite
machine task of the estimation (alpha = 1 - LS0, z = log r), and one machine slice per automated
task (alpha = zeta alpha_o,tau, productivity z_tau). Partial automation multiplies output by
Gamma_o = prod (1 - zeta)^(-alpha (1 - zeta)) zeta^(-alpha zeta) (A.3). Redoing the derivation of
Appendix A.1 with log Gamma added to log output gives
    w_i,o = mu_o + sum_l (alpha_l / LS) s_i,
    mu_o  = log P_o / LS + [sum over all tasks alpha log alpha + sum over machine slices
            alpha (z - log r) + log Gamma_o] / LS,
with LS = sum_l alpha_l, the current labor share. Only z - log r enters; it is written zt.

Switches (defaults first):
  --zeta-constant 1     zeta_tau = constant * cluster score (line 1352 says "proportional"; T3)
  --dmu direct|printed  direct: mu' - mu from the intercept above (Appendix A.1 reading).
                        printed: each step adds zeta alpha log P_prev / (LS LS'), the gap between
                        the printed form of (11) and the direct form. The two agree when the
                        pre-step log price is 0. The text does not say which is meant; it may be a
                        typo or an unstated normalization.
  --intercept derived|printed   composite machine term, as in model.py
  --n-workers 50000, --seed 0
Fixed across the shock (recorded choices): each worker's skills s and preference shocks u
(Gumbel, scale nu); eps = 0 (varsigma = 0, footnote 24). Occupational output in market clearing
uses choice probabilities (equation (3)); wage changes use the realized choices. omega and sigma
are fixed, so new prices solve log P - log P0 + (1/sigma)(dlog Y_o - dlog Y) = 0 against the
pre-shock state. A stayer chooses the same occupation before and after.
The thresholds hold prices and occupational choices fixed (A.6, PDF page 48); each one sets the
mean of exp(w) over workers, in the occupations they chose, equal before and after the step.

Usage:
    python3 -I shock.py PARAMS.json EXPOSURE.csv OUTDIR [switches]
PARAMS.json: LS, A1, A2 (lists), nu, varsigma, sbar, L (lower triangular), logP (pre-2000 prices,
with the model's normalization). The pre-shock economy is the post-2000 regime (A2) at the prices
P' solved from B.2. EXPOSURE.csv: columns task (0-based column of A) and score.
Writes OUTDIR/occupations.csv, steps.csv, fit.csv, workers_summary.txt.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402


def _xlogx(a):
    out = np.zeros_like(a, dtype=float)
    m = a > 0
    out[m] = a[m] * np.log(a[m])
    return out


class Tech:
    def __init__(self, alpha_l, LS0, intercept="derived"):
        self.alpha_l = np.array(alpha_l, float)
        self.LS0 = np.asarray(LS0, float)
        self.intercept = intercept
        self.slices = []                     # (task, alpha_m (O,), zt)
        self.logGamma = np.zeros(len(LS0))
        self.extra = np.zeros(len(LS0))      # used only by --dmu printed

    def copy(self):
        t = Tech(self.alpha_l, self.LS0, self.intercept)
        t.slices = list(self.slices)
        t.logGamma = self.logGamma.copy()
        t.extra = self.extra.copy()
        return t

    @property
    def LS(self):
        return self.alpha_l.sum(1)

    @property
    def A(self):
        return self.alpha_l / self.LS[:, None]

    def const(self, zt_last=None):
        """Everything in mu except log P / LS. zt_last overrides the productivity of the last slice."""
        mach = 1 - self.LS0
        if self.intercept == "derived":
            comp = _xlogx(mach)
        else:
            comp = mach * np.log(self.LS0)
        tot = _xlogx(self.alpha_l).sum(1) + comp + self.logGamma
        for k, (tau, am, zt) in enumerate(self.slices):
            if zt_last is not None and k == len(self.slices) - 1:
                zt = zt_last
            tot = tot + _xlogx(am) + am * zt
        return tot / self.LS + self.extra

    def mu(self, logP, zt_last=None):
        return logP / self.LS + self.const(zt_last)

    def automate(self, tau, zeta, zt, logP_prev=None, dmu="direct"):
        new = self.copy()
        a = self.alpha_l[:, tau].copy()
        if zeta <= 0:
            return new
        LS_prev = self.LS
        new.alpha_l[:, tau] = a * (1 - zeta)
        new.slices.append((tau, zeta * a, zt))
        g = 0.0
        if zeta < 1:
            g = (1 - zeta) * np.log(1 - zeta)
        g += zeta * np.log(zeta)
        new.logGamma = self.logGamma - a * g
        if dmu == "printed":
            new.extra = self.extra + zeta * a * logP_prev / (LS_prev * new.LS)
        return new


def wages(tech, logP, s, zt_last=None):
    return tech.mu(logP, zt_last)[None, :] + s @ tech.A.T


def occ_output(tech, logP, s, nu):
    x = wages(tech, logP, s)
    pi = M._softmax(x / nu)
    y = pi * np.exp(x - np.log(tech.LS)[None, :] - logP[None, :])
    Y = y.mean(0)
    return Y, (np.exp(logP) * Y).sum(), x, pi, y


def solve_prices(tech, s, nu, ref, logP0, sigma=M.SIGMA, tol=1e-11, maxit=100):
    """New log prices against the pre-shock state ref = (log Y_o0, log Y0, log P0)."""
    lY0, lT0, lP0 = ref
    x = logP0.copy()
    LS = tech.LS
    for it in range(maxit):
        Y, T, _, pi, y = occ_output(tech, x, s, nu)
        h = (x - lP0) + (np.log(Y) - lY0 - np.log(T) + lT0) / sigma
        if np.abs(h).max() < tol:
            return x, it, np.abs(h).max()
        N = y.shape[0]
        Mx = (y.T @ pi) / N
        dY = np.diag(Y * ((1 / nu + 1) / LS - 1)) - Mx / (nu * LS[None, :])
        P = np.exp(x)
        J = np.eye(len(x)) + (dY / Y[:, None] - ((P * Y + P @ dY) / T)[None, :]) / sigma
        x = x - np.linalg.solve(J, h)
    raise RuntimeError(f"prices not solved: max |h| {np.abs(h).max():.1e}")


def choose(x, G, nu):
    return np.argmax(x + nu * G, 1)


def threshold(tech_new, logP, s, occ, w_now):
    """zt of the last slice such that mean exp(w) over workers (choices and prices fixed) is unchanged."""
    idx = np.arange(len(occ))
    base = wages(tech_new, logP, s, zt_last=0.0)[idx, occ] - w_now
    am = tech_new.slices[-1][1]
    slope = (am / tech_new.LS)[occ]
    target = np.exp(w_now).mean()
    if not np.any(slope > 0):
        return 0.0, 0.0, "no worker in an occupation using the task: threshold set to 0"
    f = lambda z: np.exp(w_now + base + slope * z).mean() - target
    lo, hi = -1.0, 1.0
    while f(lo) > 0:
        lo *= 2
    while f(hi) < 0:
        hi *= 2
    z = 0.0
    for _ in range(200):
        z = 0.5 * (lo + hi)
        if f(z) > 0:
            hi = z
        else:
            lo = z
        if hi - lo < 1e-13:
            break
    return z, f(z) / target, ""


def run(params, scores, zeta_constant=1.0, dmu="direct", intercept="derived", n_workers=50000, seed=0,
        n_pop=5000):
    LS = np.asarray(params["LS"], float)
    A1, A2 = np.asarray(params["A1"], float), np.asarray(params["A2"], float)
    eco = M.Economy(LS, A1, A2, intercept=intercept)
    p = M.Params(params["nu"], params["varsigma"], params["sbar"], params["L"], params["logP"])
    pop = M.Population(eco.K, n_pop=n_pop, seed=seed + 100)
    logP0, _ = M.solve_P2(eco, p, pop)
    rng = np.random.default_rng(seed)
    s = p.sbar + rng.standard_normal((n_workers, eco.K)) @ p.L.T
    G = rng.gumbel(size=(n_workers, eco.O))
    nu = p.nu
    tech0 = Tech(A2 * LS[:, None], LS, intercept)
    assert np.allclose(tech0.mu(logP0), eco.mu(logP0, 1)), "shock intercept differs from model intercept"
    Y0, T0, x0, _, _ = occ_output(tech0, logP0, s, nu)
    ref = (np.log(Y0), np.log(T0), logP0)
    occ0 = choose(x0, G, nu)
    idx = np.arange(n_workers)
    w0 = x0[idx, occ0]
    zeta = np.zeros(eco.K)
    for t, sc in scores.items():
        zeta[t] = min(max(zeta_constant * sc, 0.0), 1.0)
    order = [t for t in np.argsort(-zeta, kind="stable") if zeta[t] > 0]
    tech, logP, occ, x = tech0, logP0, occ0, x0
    steps = []
    for tau in order:
        w_now = x[idx, occ]
        cand = tech.automate(tau, zeta[tau], 0.0, logP_prev=logP, dmu=dmu)
        zt, gap, note = threshold(cand, logP, s, occ, w_now)
        tech = tech.automate(tau, zeta[tau], zt, logP_prev=logP, dmu=dmu)
        # check of A.6: choices and prices fixed, mean exp(w) unchanged
        w_chk = wages(tech, logP, s)[idx, occ]
        a6 = np.exp(w_chk).mean() / np.exp(w_now).mean() - 1
        logP, it, res = solve_prices(tech, s, nu, ref, logP)
        x = wages(tech, logP, s)
        occ = choose(x, G, nu)
        steps.append(dict(task=int(tau), zeta=zeta[tau], zt_threshold=zt, a6_gap=a6, price_newton_steps=it,
                          price_residual=res, switchers=int((occ != occ0).sum()), note=note))
    w1 = x[idx, occ]
    dw = w1 - w0
    stay = occ == occ0
    dmu_o = tech.mu(logP) - tech0.mu(logP0)
    dA = tech.A - tech0.A
    noJT = dmu_o[occ0]
    JT = np.einsum("ik,ik->i", dA[occ0], s)
    exposure = (zeta[None, :] * A2).sum(1)
    rows = []
    for o in range(eco.O):
        m = occ0 == o
        ms = m & stay
        ml = m & ~stay
        rows.append(dict(occupation=o, exposure=exposure[o], emp_share=m.mean(), n=int(m.sum()),
                         dw_all=dw[m].mean() if m.any() else np.nan,
                         stayers=int(ms.sum()), dw_stayers=dw[ms].mean() if ms.any() else np.nan,
                         noJT_stayers=noJT[ms].mean() if ms.any() else np.nan,
                         JT_stayers=JT[ms].mean() if ms.any() else np.nan,
                         leavers=int(ml.sum()), dw_leavers=dw[ml].mean() if ml.any() else np.nan,
                         dlogP=logP[o] - logP0[o]))
    ident = np.abs(dw[stay] - noJT[stay] - JT[stay]).max() if stay.any() else 0.0
    return dict(rows=rows, steps=steps, stay_identity=ident, dw=dw, stay=stay, occ0=occ0, occ1=occ,
                logP0=logP0, logP1=logP, zeta=zeta, exposure=exposure, s=s, tech0=tech0, tech1=tech)


def quadratic_fit(rows):
    """Quadratic of dw_all on exposure, weighted by pre-shock employment shares (line 1418)."""
    r = [x for x in rows if x["n"] > 0]
    x = np.array([v["exposure"] for v in r])
    y = np.array([v["dw_all"] for v in r])
    w = np.array([v["emp_share"] for v in r])
    return np.polyfit(x, y, 2, w=np.sqrt(w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params")
    ap.add_argument("exposure")
    ap.add_argument("outdir")
    ap.add_argument("--zeta-constant", type=float, default=1.0)
    ap.add_argument("--dmu", choices=["direct", "printed"], default="direct")
    ap.add_argument("--intercept", choices=["derived", "printed"], default="derived")
    ap.add_argument("--n-workers", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with open(a.params) as f:
        params = json.load(f)
    scores = {}
    with open(a.exposure) as f:
        head = f.readline().strip().split(",")
        it, isc = head.index("task"), head.index("score")
        for line in f:
            c = line.strip().split(",")
            scores[int(c[it])] = float(c[isc])
    res = run(params, scores, a.zeta_constant, a.dmu, a.intercept, a.n_workers, a.seed)
    os.makedirs(a.outdir, exist_ok=True)
    write_outputs(res, a.outdir)


def write_outputs(res, outdir):
    import csv
    with open(os.path.join(outdir, "occupations.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res["rows"][0].keys()))
        w.writeheader()
        for r in res["rows"]:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(outdir, "steps.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res["steps"][0].keys()))
        w.writeheader()
        for r in res["steps"]:
            w.writerow({k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in r.items()})
    c = quadratic_fit(res["rows"])
    ex = res["exposure"]
    grid = np.linspace(ex.min(), ex.max(), 100)
    with open(os.path.join(outdir, "fit.csv"), "w") as f:
        f.write(f"# quadratic weighted fit: {c[0]:.6f} x^2 + {c[1]:.6f} x + {c[2]:.6f}\nexposure,fitted\n")
        for g in grid:
            f.write(f"{g:.5f},{np.polyval(c, g):.6f}\n")
    with open(os.path.join(outdir, "workers_summary.txt"), "w") as f:
        f.write(f"workers {len(res['dw'])}; stayers {res['stay'].sum()}; "
                f"largest |dw - (noJT + JT)| over stayers {res['stay_identity']:.2e}\n")


if __name__ == "__main__":
    main()
