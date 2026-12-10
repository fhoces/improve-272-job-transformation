"""Unit tests of code/model.py on a small made-up economy (code tests only; no number here is a
result). Nothing is written to disk.

Usage: python3 -I tests/test_model.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import model as M  # noqa: E402

FAIL = []


def check(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail)
    if not ok:
        FAIL.append(name)


def made_up(K=3, O=4, seed=0, intercept="derived"):
    rng = np.random.default_rng(seed)
    A1 = rng.dirichlet(np.ones(K) * 0.8, size=O)
    A2 = 0.6 * A1 + 0.4 * rng.dirichlet(np.ones(K), size=O)
    LS = rng.uniform(0.5, 0.8, O)
    eco = M.Economy(LS, A1, A2, intercept=intercept)
    L = np.tril(rng.normal(0, 0.15, (K, K))) + np.diag(rng.uniform(0.3, 0.5, K))
    p = M.Params(0.3, 0.2, rng.normal(0, 0.3, K), L, np.r_[0.0, rng.normal(0, 0.2, O - 1)])
    return eco, p


def main():
    eco, p = made_up()
    pop = M.Population(eco.K, n_pop=3000, seed=5)
    reg = np.array([0, 0, 1, 1])

    # 1. Prices solve (B.2); zero profits (10) hold in both regimes with omega from regime 1.
    logP2, it = M.solve_P2(eco, p, pop)
    h = M.H(eco, p, p.logP, logP2, pop)
    Y1, T1, _ = M.occ_output(eco, p, p.logP, 0, pop)
    Y2, T2, _ = M.occ_output(eco, p, logP2, 1, pop)
    omega = Y1 * np.exp(p.logP) ** eco.sigma / T1
    z1 = (omega * np.exp(p.logP) ** (1 - eco.sigma)).sum()
    z2 = (omega * np.exp(logP2) ** (1 - eco.sigma)).sum()
    check("B.2 solved", np.abs(h).max() < 1e-10, f"max |H| {np.abs(h).max():.1e} after {it} Newton steps")
    check("zero profits (10) in both regimes", abs(z1 - 1) < 1e-10 and abs(z2 - 1) < 1e-10,
          f"sum omega P^(1-sigma) = {z1:.12f}, {z2:.12f}")
    om2 = Y2 * np.exp(logP2) ** eco.sigma / T2
    check("omega the same in both regimes", np.allclose(omega, om2, rtol=1e-9), f"largest gap {np.abs(omega - om2).max():.1e}")

    # 2. Jacobian of H against finite differences.
    Jh = M.dH_dlogP2(eco, p, logP2, pop)
    Jfd = np.zeros_like(Jh)
    for k in range(eco.O):
        d = np.zeros(eco.O)
        d[k] = 1e-6
        Jfd[:, k] = (M.H(eco, p, p.logP, logP2 + d, pop) - M.H(eco, p, p.logP, logP2 - d, pop)) / 2e-6
    check("dH/dlogP' analytic vs finite differences", np.abs(Jh - Jfd).max() < 1e-7, f"largest gap {np.abs(Jh - Jfd).max():.1e}")

    # 3. Matheron draws reproduce the conditional mean and covariance of s given w.
    panel, _ = M.simulate_panel(eco, p, logP2, reg, I=5, seed=3)
    i = 0
    per = list(range(len(reg)))
    occ, w = panel.occ[i], panel.w[i]
    B = np.stack([eco.A[reg[t]][occ[t]] for t in per])
    mus = [eco.mu(p.logP, 0), eco.mu(logP2, 1)]
    m = np.array([mus[reg[t]][occ[t]] for t in per]) + B @ p.sbar
    S = p.Sigma
    C = B @ S @ B.T + p.varsigma ** 2 * np.eye(len(per))
    mc = p.sbar + S @ B.T @ np.linalg.solve(C, w - m)
    Sc = S - S @ B.T @ np.linalg.solve(C, B @ S)
    rng = np.random.default_rng(9)
    n = 200000
    u, e = rng.standard_normal((n, eco.K)), rng.standard_normal((n, len(per)))
    v = (w - m)[None, :] - (u @ p.L.T) @ B.T - p.varsigma * e
    s = p.sbar + u @ p.L.T + np.linalg.solve(C, v.T).T @ B @ S.T
    se_m = np.sqrt(np.diag(Sc) / n)
    gap_m = np.abs(s.mean(0) - mc) / se_m
    gap_c = np.abs(np.cov(s.T) - Sc).max()
    check("Matheron draws: conditional mean", gap_m.max() < 4.5, f"largest gap {gap_m.max():.2f} standard errors")
    check("Matheron draws: conditional covariance", gap_c < 5e-3 * np.abs(Sc).max() + 1e-4,
          f"largest gap {gap_c:.1e} (largest entry {np.abs(Sc).max():.3f})")

    # 4. Simulated likelihood against a brute-force integral over the prior of s.
    n0 = 20000
    one = M.Panel(panel.occ[:1], panel.w[:1], reg)
    dr = M.Draws(1, len(reg), eco.K, n0=n0, seed=11)
    ll_sim = M.loglik(eco, p, one, dr, pop, logP2=logP2)
    nb = 400000
    sb = p.sbar + np.random.default_rng(12).standard_normal((nb, eco.K)) @ p.L.T
    lik = np.ones(nb)
    for t in per:
        A, mu = eco.A[reg[t]], mus[reg[t]]
        x = mu[None, :] + sb @ A.T
        pr = M._softmax(x / p.nu)[:, occ[t]]
        resid = w[t] - x[:, occ[t]]
        lik *= pr * np.exp(-0.5 * (resid / p.varsigma) ** 2) / (np.sqrt(2 * np.pi) * p.varsigma)
    bf, bf_se = lik.mean(), lik.std() / np.sqrt(nb)
    gap = abs(np.exp(ll_sim) - bf) / bf
    check("simulated likelihood vs brute-force integral", gap < 0.03 and abs(np.exp(ll_sim) - bf) < 5 * bf_se + 0.02 * bf,
          f"exp(ll) {np.exp(ll_sim):.4e}, brute force {bf:.4e} (se {bf_se:.1e}), relative gap {gap:.3f}")

    # 5. Gradients against central finite differences on the packed vector.
    panel, _ = M.simulate_panel(eco, p, logP2, reg, I=30, seed=4)
    dr = M.Draws(len(panel), len(reg), eco.K, n0=20, seed=13)
    v0 = M.pack(p, eco)

    def f(v, P2=None):
        q = M.unpack(v, eco)
        return M.loglik(eco, q, panel, dr, pop, logP2=P2)

    for implicit in (False, True):
        q = M.unpack(v0, eco)
        _, g, P2 = M.loglik(eco, q, panel, dr, pop, grad=True, logP2=logP2, implicit=implicit)
        ga = M.chain_to_vector(q, eco, g)
        gf = np.zeros_like(v0)
        for k in range(len(v0)):
            d = np.zeros_like(v0)
            d[k] = 1e-5
            if implicit:
                gf[k] = (f(v0 + d) - f(v0 - d)) / 2e-5
            else:
                gf[k] = (f(v0 + d, logP2) - f(v0 - d, logP2)) / 2e-5
        rel = np.abs(ga - gf).max() / max(np.abs(gf).max(), 1e-12)
        name = "with the implicit-function term (P' re-solved)" if implicit else "P' held fixed"
        check(f"gradient, {name}", rel < 1e-5, f"{len(v0)} entries, largest gap relative to largest entry {rel:.1e}")

    # 6. Printed and derived intercepts give the same likelihood once prices absorb the constant.
    ecp, _ = made_up(intercept="printed")
    ll_p = M.loglik(ecp, p, panel, dr, pop)
    q = p.copy()
    q.logP = p.logP + eco.LS * (ecp.c[0] - eco.c[0])
    ll_d = M.loglik(eco, q, panel, dr, pop)
    check("intercept printed vs derived: same likelihood after a price shift", abs(ll_p - ll_d) < 1e-9,
          f"{ll_p:.10f} vs {ll_d:.10f}")
    check("intercept constants differ by the same amount in both regimes",
          np.allclose(ecp.c[0] - eco.c[0], ecp.c[1] - eco.c[1]), "per occupation")

    # 7. The flat direction that motivates the price normalization.
    q = p.copy()
    q.sbar = p.sbar + 0.3
    q.logP = p.logP - 0.3 * eco.LS
    ll_q = M.loglik(eco, q, panel, dr, pop)
    ll_0 = M.loglik(eco, p, panel, dr, pop)
    check("flat direction (sbar + c, log P - c LS) leaves the likelihood unchanged", abs(ll_q - ll_0) < 1e-9,
          f"{ll_0:.10f} vs {ll_q:.10f}; hence one log P is fixed at 0")

    print("\nALL PASS" if not FAIL else f"\nFAILED: {FAIL}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
