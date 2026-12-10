"""Model and simulated-likelihood estimator of Freund and Mann (March 18, 2026 version).

Written from the paper, read on the rendered PDF pages (page numbers below are PDF pages):
  wage equation (5) and intercept, PDF page 10, Appendix A.1 PDF page 44 to 45, and B.1 PDF page 51
  choice probabilities (8), PDF page 11
  final-good demand (9) and zero profits (10), PDF page 12; Appendix A.2, PDF pages 45 to 47
  price restriction across the two A regimes (B.2), PDF pages 47 and 53
  simulated likelihood (B.1), (B.3), PDF pages 51 to 53; implicit-function gradient, PDF page 53;
  stochastic gradient descent over batches and epochs, PDF page 54.

Objects. O occupations, K labor tasks (one skill per task). LS (O,) occupational labor shares
(Appendix B.4). A1, A2 (O, K): the task weight matrices before and after 2000 (equation (7)), rows
summing to one. In the estimation the machine side is one composite task with productivity
normalized to log r (PDF page 51), so the intercept is
    mu_o = log P_o / LS_o + sum_tau A_o,tau log(A_o,tau LS_o) + comp_o,
with comp_o = (1 - LS_o)/LS_o * log(1 - LS_o) from the derivation in Appendix A.1 (switch
intercept="derived", default) or (1 - LS_o)/LS_o * log(LS_o) as printed in the second line of the
B.1 intercept (intercept="printed"). The two differ by a constant per occupation that is the same
in both regimes; tests show it folds into the price levels.

Wages: w_i,o,t = mu_o,t + A_o s_i + eps_i,t, with s_i ~ N(sbar, Sigma_s) and eps_i,t ~ N(delta_t,
varsigma^2), one shock per worker and year common to all occupations (equation (5) and the
vector form on PDF page 11; B.1 step (iii) computes it from the chosen occupation's wage).
Choice: P(o | w) = exp(w_o/nu) / sum exp(w_o'/nu), equation (8); eps cancels.
Occupational output (3): Y_o = E[P(o|w) Y_i,o], with exp(w_i,o) = LS_o P_o Y_i,o (PDF page 45),
so Y_i,o = exp(w_i,o) / (LS_o P_o). The common factor exp(eps) cancels in (B.2) and is left out.
Final-good weights omega_o are implied by the first regime: omega_o = Y_o P_o^sigma / Y, with
Y = sum_o P_o Y_o, so (10) holds by construction in both regimes once (B.2) holds.
B.2: H_o(P, P') = dlog P_o + (1/sigma) (dlog Y_o - dlog Y) = 0, solved for P' by Newton.

Recorded choices (the paper prints none of these):
- Prices are parameters in logs. log P of occupation `norm` (default 0) is fixed at 0: a common
  shift of sbar by c with log P_o moved by -c LS_o leaves every wage, choice and H unchanged
  (shown by a test), so one price level is not identified.
- delta_t (year means of eps) is held fixed (default 0): the estimated parameter list on PDF page 53
  is (nu, varsigma, sbar, Sigma_s, P).
- Conditional skill draws use Matheron's rule: with fixed u ~ N(0, I_K) and e ~ N(0, I_T),
  s = sbar + L u + Sigma B' C^-1 (r - B L u - varsigma e), which is exactly N(mu_cond, Sigma_cond).
  The paper writes s = mu_cond + L_cond u (PDF page 53); the draws have the same distribution
  (moments test) and the gradient needs no derivative of a Cholesky factor.
- Sigma_s = L L' with L lower triangular, its diagonal in logs; nu and varsigma in logs.
- Y_o is the mean over a fixed set of population draws (n_pop, default 5,000).
- Optimizer: plain stochastic gradient ascent on the mean log likelihood of a batch (PDF page 54);
  step size, batch count, epochs and starting values are switches (not printed by the paper).
"""
import numpy as np

SIGMA = 2.0  # elasticity across occupational outputs, lines 848 to 850 of the text


def _xlogx_safe(a, b):
    """a * log(b) with 0 where a == 0."""
    out = np.zeros_like(a, dtype=float)
    m = a > 0
    out[m] = a[m] * np.log(b[m])
    return out


def _lse(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def _softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


class Economy:
    """Observables of the estimation: LS, A1 (before 2000), A2 (after 2000)."""

    def __init__(self, LS, A1, A2, sigma=SIGMA, intercept="derived", norm=0):
        self.LS = np.asarray(LS, float)
        self.A = [np.asarray(A1, float), np.asarray(A2, float)]
        self.O, self.K = self.A[0].shape
        self.sigma = sigma
        self.norm = norm
        if intercept not in ("derived", "printed"):
            raise ValueError(intercept)
        self.intercept = intercept
        for A in self.A:
            if not np.allclose(A.sum(1), 1):
                raise ValueError("rows of A must sum to one")
        self.c = [self.constant(A) for A in self.A]

    def constant(self, A):
        LS = self.LS
        c = _xlogx_safe(A, A * LS[:, None]).sum(1)
        mach = 1 - LS
        if self.intercept == "derived":
            comp = np.where(mach > 0, mach / LS * np.log(np.where(mach > 0, mach, 1)), 0.0)
        else:
            comp = mach / LS * np.log(LS)
        return c + comp

    def mu(self, logP, reg):
        return logP / self.LS + self.c[reg]


# ---------------------------------------------------------------- parameters
class Params:
    def __init__(self, nu, varsigma, sbar, L, logP):
        self.nu, self.varsigma = float(nu), float(varsigma)
        self.sbar = np.asarray(sbar, float)
        self.L = np.tril(np.asarray(L, float))
        self.logP = np.asarray(logP, float)

    @property
    def Sigma(self):
        return self.L @ self.L.T

    def copy(self):
        return Params(self.nu, self.varsigma, self.sbar.copy(), self.L.copy(), self.logP.copy())


def pack(p, eco):
    K = eco.K
    il = np.tril_indices(K)
    Lv = p.L[il].copy()
    diag = il[0] == il[1]
    Lv[diag] = np.log(Lv[diag])
    free = np.delete(p.logP, eco.norm)
    return np.concatenate([[np.log(p.nu), np.log(p.varsigma)], p.sbar, Lv, free])


def unpack(v, eco):
    K, O = eco.K, eco.O
    il = np.tril_indices(K)
    nL = len(il[0])
    nu, vs = np.exp(v[0]), np.exp(v[1])
    sbar = v[2:2 + K]
    Lv = v[2 + K:2 + K + nL].copy()
    diag = il[0] == il[1]
    Lv[diag] = np.exp(Lv[diag])
    L = np.zeros((K, K))
    L[il] = Lv
    logP = np.insert(v[2 + K + nL:], eco.norm, 0.0)
    return Params(nu, vs, sbar, L, logP)


def chain_to_vector(p, eco, g):
    """Gradient dict (nu, varsigma, sbar, L, logP) -> gradient on the packed vector."""
    K = eco.K
    il = np.tril_indices(K)
    gL = g["L"][il].copy()
    diag = il[0] == il[1]
    gL[diag] = gL[diag] * p.L[il][diag]
    return np.concatenate([[g["nu"] * p.nu, g["varsigma"] * p.varsigma], g["sbar"], gL,
                           np.delete(g["logP"], eco.norm)])


# ---------------------------------------------------------------- occupational output and prices
class Population:
    """Fixed standard-normal draws for the population integral in (3)."""

    def __init__(self, K, n_pop=5000, seed=0):
        self.U = np.random.default_rng(seed).standard_normal((n_pop, K))


def occ_output(eco, p, logP, reg, pop):
    """Y_o (O,), total Y, and the cached arrays for derivatives."""
    A = eco.A[reg]
    s = p.sbar + pop.U @ p.L.T
    x = eco.mu(logP, reg)[None, :] + s @ A.T
    pi = _softmax(x / p.nu)
    y = pi * np.exp(x - np.log(eco.LS)[None, :] - logP[None, :])
    Y = y.mean(0)
    Ytot = (np.exp(logP) * Y).sum()
    return Y, Ytot, dict(x=x, pi=pi, y=y, s=s)


def jac_logY(eco, p, logP, reg, pop, out=None):
    """d log Y_o / d log P_k (O, O) and d log Y / d log P_k (O,)."""
    Y, Ytot, c = out if out is not None else occ_output(eco, p, logP, reg, pop)
    y, pi, LS, nu = c["y"], c["pi"], eco.LS, p.nu
    N = y.shape[0]
    M = (y.T @ pi) / N                                   # M_ok = mean_n y_no pi_nk
    dY = np.diag(Y * ((1 / nu + 1) / LS - 1)) - M / (nu * LS[None, :])
    J = dY / Y[:, None]
    P = np.exp(logP)
    g = (P * Y + P @ dY) / Ytot
    return J, g


def H(eco, p, logP1, logP2, pop):
    Y1, T1, _ = occ_output(eco, p, logP1, 0, pop)
    Y2, T2, _ = occ_output(eco, p, logP2, 1, pop)
    return (logP2 - logP1) + (np.log(Y2) - np.log(Y1) - np.log(T2) + np.log(T1)) / eco.sigma


def dH_dlogP2(eco, p, logP2, pop):
    J, g = jac_logY(eco, p, logP2, 1, pop)
    return np.eye(eco.O) + (J - g[None, :]) / eco.sigma


def solve_P2(eco, p, pop, logP2=None, tol=1e-12, maxit=100):
    """Solve (B.2) for log P' given log P (= p.logP), by Newton with the analytic Jacobian."""
    logP1 = p.logP
    x = logP1.copy() if logP2 is None else logP2.copy()
    for it in range(maxit):
        h = H(eco, p, logP1, x, pop)
        if np.abs(h).max() < tol:
            return x, it
        x = x - np.linalg.solve(dH_dlogP2(eco, p, x, pop), h)
    raise RuntimeError(f"B.2 not solved: max |H| = {np.abs(h).max():.2e}")


def vjp_logY(eco, p, logP, reg, pop, cvec, d):
    """Gradient of Phi = sum_o c_o log Y_o + d log Y with respect to nu, sbar, L and log P."""
    Y, Ytot, c = occ_output(eco, p, logP, reg, pop)
    x, pi, y = c["x"], c["pi"], c["y"]
    N = y.shape[0]
    P = np.exp(logP)
    Ybar = cvec / Y + d * P / Ytot
    glogP = d * P * Y / Ytot
    z = y * Ybar[None, :] / N
    zs = z.sum(1, keepdims=True)
    xbar = z * (1 / p.nu + 1) - pi * zs / p.nu
    xm = (pi * x).sum(1, keepdims=True)
    gnu = (z * (-(x - xm) / p.nu ** 2)).sum()
    glogP = glogP + xbar.sum(0) / eco.LS - z.sum(0)
    gs = xbar @ eco.A[reg]
    return dict(nu=gnu, sbar=gs.sum(0), L=np.tril(gs.T @ pop.U), logP=glogP)


# ---------------------------------------------------------------- data and likelihood
class Panel:
    """Workers with occupations occ (I, T) (-1 where not observed), wages w (I, T), and the regime
    of each period reg (T,) (0 before 2000, 1 after). Workers are grouped by the set of periods
    they are observed in, so each group is a balanced block."""

    def __init__(self, occ, w, reg, delta=None):
        self.occ, self.w = np.asarray(occ, int), np.asarray(w, float)
        self.reg = np.asarray(reg, int)
        self.delta = np.zeros(len(self.reg)) if delta is None else np.asarray(delta, float)
        obs = self.occ >= 0
        keys = [tuple(np.where(r)[0]) for r in obs]
        self.groups = {}
        for i, k in enumerate(keys):
            if k:
                self.groups.setdefault(k, []).append(i)

    def __len__(self):
        return len(self.occ)


class Draws:
    """Fixed draws for the simulated likelihood: u (I, n0, K) and e (I, n0, T)."""

    def __init__(self, I, T, K, n0=40, seed=1):
        rng = np.random.default_rng(seed)
        self.U = rng.standard_normal((I, n0, K))
        self.E = rng.standard_normal((I, n0, T))


def _block(eco, p, logP2, panel, draws, idx, periods, grad):
    """Log likelihood of a balanced block of workers (and its gradient if grad)."""
    idx = np.asarray(idx)
    per = np.asarray(periods)
    occ = panel.occ[np.ix_(idx, per)]
    w = panel.w[np.ix_(idx, per)]
    regs = panel.reg[per]
    delta = panel.delta[per]
    U = draws.U[idx]
    E = draws.E[np.ix_(idx, np.arange(draws.E.shape[1]), per)]
    I, T = occ.shape
    K = eco.K
    logPs = [p.logP, logP2]
    mus = [eco.mu(logPs[0], 0), eco.mu(logPs[1], 1)]
    B = np.stack([eco.A[regs[t]][occ[:, t]] for t in range(T)], 1)          # (I, T, K)
    mobs = np.stack([mus[regs[t]][occ[:, t]] for t in range(T)], 1)          # (I, T)
    Sig = p.Sigma
    m = mobs + B @ p.sbar + delta[None, :]
    r = w - m
    C = np.einsum("itk,kl,isl->its", B, Sig, B) + p.varsigma ** 2 * np.eye(T)[None]
    Ci = np.linalg.inv(C)
    _, logdet = np.linalg.slogdet(C)
    q = np.einsum("its,is->it", Ci, r)
    logf = -0.5 * (T * np.log(2 * np.pi) + logdet + (r * q).sum(1))
    LU = U @ p.L.T                                                          # (I, J, K)
    BLu = np.einsum("itk,ijk->ijt", B, LU)
    v = r[:, None, :] - BLu - p.varsigma * E
    Cv = np.einsum("its,ijs->ijt", Ci, v)
    BtCv = np.einsum("itk,ijt->ijk", B, Cv)
    s = p.sbar + LU + BtCv @ Sig.T                                          # (I, J, K)
    lp = 0.0
    xs, pis = [], []
    for t in range(T):
        A, mu = eco.A[regs[t]], mus[regs[t]]
        x = mu[None, None, :] + s @ A.T                                     # (I, J, O)
        z = x / p.nu
        lp = lp + np.take_along_axis(z, occ[:, t][:, None, None].repeat(z.shape[1], 1), 2)[..., 0] - _lse(z)
        xs.append(x)
        pis.append(_softmax(z))
    J = U.shape[1]
    l2 = _lse(lp, 1) - np.log(J)
    ll = l2 + logf
    if not grad:
        return ll, None
    # ---- backward pass (gradient of the sum of ll over the block)
    rho = _softmax(lp, 1)                                                   # (I, J)
    g = dict(nu=0.0, varsigma=0.0, sbar=np.zeros(K), L=np.zeros((K, K)), Sig=np.zeros((K, K)),
             mu=[np.zeros(eco.O), np.zeros(eco.O)])
    gs = np.zeros_like(s)
    for t in range(T):
        x, pi, A = xs[t], pis[t], eco.A[regs[t]]
        oh = np.zeros_like(pi)
        np.put_along_axis(oh, occ[:, t][:, None, None].repeat(pi.shape[1], 1), 1.0, 2)
        xbar = rho[..., None] * (oh - pi) / p.nu
        xo = (oh * x).sum(-1)
        g["nu"] += (-rho * (xo - (pi * x).sum(-1)) / p.nu ** 2).sum()
        g["mu"][regs[t]] += xbar.sum((0, 1))
        gs += xbar @ A
    g["sbar"] += gs.sum((0, 1))
    g["L"] += np.einsum("ijk,ijl->kl", gs, U)
    g["Sig"] += np.einsum("ijk,ijl->kl", gs, BtCv)
    a = np.einsum("itk,kl,ijl->ijt", B, Sig, gs)
    vbar = np.einsum("its,ijs->ijt", Ci, a)
    Cbar = -np.einsum("ijt,ijs->its", vbar, Cv)
    rbar = vbar.sum(1)
    g["L"] += -np.einsum("ijt,itk,ijl->kl", vbar, B, U)
    g["varsigma"] += -(vbar * E).sum()
    rbar += -q
    Cbar += 0.5 * (np.einsum("it,is->its", q, q) - Ci)
    g["Sig"] += np.einsum("itk,its,isl->kl", B, Cbar, B)
    g["varsigma"] += 2 * p.varsigma * np.trace(Cbar, axis1=1, axis2=2).sum()
    g["sbar"] += -np.einsum("itk,it->k", B, rbar)
    for t in range(T):
        np.add.at(g["mu"][regs[t]], occ[:, t], -rbar[:, t])
    return ll, g


def loglik(eco, p, panel, draws, pop, idx=None, grad=False, logP2=None, implicit=True):
    """Mean log likelihood over workers idx, with log P' solved from (B.2) unless given.
    With grad, returns the gradient dict; if implicit, log P' moves with the parameters
    (implicit-function term, PDF page 53), else log P' is held fixed."""
    if logP2 is None:
        logP2, _ = solve_P2(eco, p, pop)
    sel = set(range(len(panel))) if idx is None else set(np.asarray(idx).tolist())
    total, n = 0.0, 0
    G = None
    for per, members in panel.groups.items():
        mem = [i for i in members if i in sel]
        if not mem:
            continue
        ll, g = _block(eco, p, logP2, panel, draws, mem, per, grad)
        total += ll.sum()
        n += len(mem)
        if grad:
            if G is None:
                G = g
            else:
                for k in ("nu", "varsigma", "sbar", "L", "Sig"):
                    G[k] = G[k] + g[k]
                G["mu"] = [G["mu"][0] + g["mu"][0], G["mu"][1] + g["mu"][1]]
    if not grad:
        return total / n
    out = dict(nu=G["nu"] / n, varsigma=G["varsigma"] / n, sbar=G["sbar"] / n,
               L=np.tril(G["L"] + (G["Sig"] + G["Sig"].T) @ p.L) / n,
               logP=G["mu"][0] / eco.LS / n)
    gP2 = G["mu"][1] / eco.LS / n
    if implicit:
        Jh = dH_dlogP2(eco, p, logP2, pop)
        lam = np.linalg.solve(Jh.T, gP2)
        s = eco.sigma
        v1 = vjp_logY(eco, p, p.logP, 0, pop, -lam / s, lam.sum() / s)
        v2 = vjp_logY(eco, p, logP2, 1, pop, lam / s, -lam.sum() / s)
        # lambda' dH/dx: H has -log P directly, plus the two regimes' output terms
        out["logP"] = out["logP"] - (-lam + v1["logP"])
        for k in ("nu", "sbar", "L"):
            out[k] = out[k] - (v1[k] + v2[k])
        out["L"] = np.tril(out["L"])
    out["logP2"] = gP2
    return total / n, out, logP2


# ---------------------------------------------------------------- simulation and estimation
def simulate_panel(eco, p, logP2, reg, I, seed=0, delta=None):
    """Made-up panel from the model (for tests only): s ~ N(sbar, Sigma_s), eps ~ N(delta_t,
    varsigma^2), preference shocks Gumbel with scale nu, choice by (2)."""
    rng = np.random.default_rng(seed)
    T = len(reg)
    delta = np.zeros(T) if delta is None else delta
    s = p.sbar + rng.standard_normal((I, eco.K)) @ p.L.T
    occ = np.zeros((I, T), int)
    w = np.zeros((I, T))
    logPs = [p.logP, logP2]
    for t in range(T):
        rg = reg[t]
        eps = delta[t] + p.varsigma * rng.standard_normal(I)
        wall = eco.mu(logPs[rg], rg)[None, :] + s @ eco.A[rg].T + eps[:, None]
        u = rng.gumbel(size=wall.shape) * p.nu
        occ[:, t] = np.argmax(wall + u, 1)
        w[:, t] = wall[np.arange(I), occ[:, t]]
    return Panel(occ, w, reg, delta), s


def estimate(eco, panel, p0, pop, n0=40, epochs=200, batches=4, step=0.05, seed=2, method="sgd",
             log_every=0, draws=None):
    """Stochastic gradient ascent on the mean log likelihood, batches of workers per epoch
    (PDF page 54). method "sgd" is the paper's update; "adam" is offered as a switch."""
    rng = np.random.default_rng(seed)
    T = panel.occ.shape[1]
    draws = draws or Draws(len(panel), T, eco.K, n0=n0, seed=seed + 1)
    v = pack(p0, eco)
    m1 = np.zeros_like(v)
    m2 = np.zeros_like(v)
    hist = []
    logP2 = None
    it = 0
    for ep in range(epochs):
        perm = rng.permutation(len(panel))
        for b in np.array_split(perm, batches):
            p = unpack(v, eco)
            logP2, _ = solve_P2(eco, p, pop, logP2)
            ll, g, _ = loglik(eco, p, panel, draws, pop, idx=b, grad=True, logP2=logP2)
            gv = chain_to_vector(p, eco, g)
            it += 1
            if method == "sgd":
                v = v + step * gv
            else:
                m1 = 0.9 * m1 + 0.1 * gv
                m2 = 0.999 * m2 + 0.001 * gv ** 2
                v = v + step * (m1 / (1 - 0.9 ** it)) / (np.sqrt(m2 / (1 - 0.999 ** it)) + 1e-8)
        if log_every and (ep + 1) % log_every == 0:
            p = unpack(v, eco)
            hist.append((ep + 1, loglik(eco, p, panel, draws, pop)))
    return unpack(v, eco), hist
