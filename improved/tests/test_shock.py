"""Unit tests of code/shock.py on small made-up economies (code tests only; no number here is a
result). Nothing is written to disk.

Usage: python3 -I tests/test_shock.py
"""
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import model as M  # noqa: E402
import shock as S  # noqa: E402

FAIL = []


def check(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail)
    if not ok:
        FAIL.append(name)


def made_up(K, O, identity=False, seed=0):
    rng = np.random.default_rng(seed)
    if identity:
        A1 = np.eye(K)
        A2 = np.eye(K)
    else:
        A1 = rng.dirichlet(np.ones(K) * 0.8, size=O)
        A2 = 0.6 * A1 + 0.4 * rng.dirichlet(np.ones(K), size=O)
    LS = rng.uniform(0.5, 0.8, O)
    L = np.tril(rng.normal(0, 0.1, (K, K))) + np.diag(rng.uniform(0.3, 0.5, K))
    return dict(LS=LS.tolist(), A1=A1.tolist(), A2=A2.tolist(), nu=0.3, varsigma=0.2,
                sbar=rng.normal(0, 0.3, K).tolist(), L=L.tolist(),
                logP=np.r_[0.0, rng.normal(0, 0.2, O - 1)].tolist())


def main():
    # 1. Wage intercept after partial automation (with Gamma) against a numerical solution of the
    #    firm problem: exp(w) = max over labor shares and machine inputs of P Y - r M.
    rng = np.random.default_rng(3)
    K = 3
    alpha = rng.dirichlet(np.ones(K)) * 0.7
    LS0 = alpha.sum()
    tech = S.Tech(alpha[None, :], np.array([LS0]))
    tech = tech.automate(1, 0.4, 0.25)
    tech = tech.automate(0, 0.15, -0.1)
    logP = np.array([0.2])
    s = rng.normal(0, 0.3, (1, K))
    w_formula = S.wages(tech, logP, s)[0, 0]
    r = 0.05
    al = tech.alpha_l[0]
    am = [(sl[1][0], sl[2]) for sl in tech.slices]
    ac = 1 - LS0

    def neg_profit(v):
        ell = np.exp(v[:K]) / np.exp(v[:K]).sum()
        lm = v[K:]
        logY = tech.logGamma[0] + (al * (s[0] + np.log(ell))).sum() + ac * (np.log(r) + lm[0])
        for k, (a, zt) in enumerate(am):
            logY += a * (zt + np.log(r) + lm[1 + k])
        return -(np.exp(logP[0] + logY) - r * np.exp(lm).sum())

    best = min((minimize(neg_profit, np.r_[np.zeros(K), np.full(1 + len(am), x0)], method="BFGS",
                         options=dict(gtol=1e-12, maxiter=5000)) for x0 in (0.0, 2.0, 4.0)), key=lambda z: z.fun)
    w_num = np.log(-best.fun)
    check("wage after partial automation (A.3 with Gamma) vs numerical firm problem", abs(w_formula - w_num) < 1e-6,
          f"formula {w_formula:.8f}, numerical {w_num:.8f}")

    # 2. Full run on a made-up economy: A.6 holds at each step, prices clear, the stayer identity holds.
    params = made_up(K=4, O=6, seed=1)
    scores = {0: 0.5, 1: 0.2, 2: 0.05, 3: 0.0}
    res = S.run(params, scores, n_workers=20000, seed=2, n_pop=3000)
    a6 = max(abs(st["a6_gap"]) for st in res["steps"])
    pr = max(st["price_residual"] for st in res["steps"])
    check("threshold: mean exp(w), choices and prices fixed, unchanged by each step (A.6)", a6 < 1e-10,
          f"{len(res['steps'])} steps, largest relative gap {a6:.1e}")
    check("new prices solve market clearing with omega fixed", pr < 1e-10, f"largest residual {pr:.1e}")
    check("stayers: wage change = no-job-transformation term + job-transformation term", res["stay_identity"] < 1e-10,
          f"largest gap {res['stay_identity']:.1e}")
    check("order of automation: most exposed first", [st["task"] for st in res["steps"]] == [0, 1, 2],
          str([st["task"] for st in res["steps"]]))
    tech1 = res["tech1"]
    check("A' rows sum to one and the automated weight falls", np.allclose(tech1.A.sum(1), 1)
          and np.all(tech1.alpha_l[:, 0] <= res["tech0"].alpha_l[:, 0] + 1e-15), "")

    # 3. One task per occupation (A = I): no job transformation, every stayer of an occupation has
    #    the same wage change (equation (12)).
    params = made_up(K=4, O=4, identity=True, seed=5)
    res = S.run(params, {0: 0.5, 1: 0.3, 2: 0.0, 3: 0.1}, n_workers=20000, seed=6, n_pop=3000)
    dA = np.abs(res["tech1"].A - res["tech0"].A).max()
    spread = 0.0
    for o in range(4):
        m = (res["occ0"] == o) & res["stay"]
        if m.sum() > 1:
            spread = max(spread, res["dw"][m].max() - res["dw"][m].min())
    check("A = I: task weights unchanged by the shock", dA < 1e-12, f"largest change {dA:.1e}")
    check("A = I: stayers of an occupation share one wage change (12)", spread < 1e-10, f"largest spread {spread:.1e}")

    # 4. The printed form of (11) as a switch: runs, and differs from the direct form unless log P = 0.
    params = made_up(K=4, O=6, seed=1)
    r1 = S.run(params, scores, n_workers=5000, seed=2, n_pop=2000, dmu="direct")
    r2 = S.run(params, scores, n_workers=5000, seed=2, n_pop=2000, dmu="printed")
    d = max(abs(a["dw_all"] - b["dw_all"]) for a, b in zip(r1["rows"], r2["rows"]) if a["n"] > 0)
    check("switch --dmu printed runs and changes the result (pre-shock log P not 0)", d > 1e-6,
          f"largest change in an occupation average {d:.2e}")

    print("\nALL PASS" if not FAIL else f"\nFAILED: {FAIL}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
