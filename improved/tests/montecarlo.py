"""Monte Carlo test of the whole code, in the manner of Section 3.3 of the paper (PDF pages 19 to 20).

THIS IS A CODE TEST ON MADE-UP DATA, NOT A RESULT. Made-up parameters and a small made-up economy
(two A regimes) generate a made-up panel; the estimator is run on it from a neutral start; the
estimates are compared with the made-up values; then the automation scenario (shock.py, through its
command line) is run on the estimates and on the made-up values with made-up exposure scores.

Usage: python3 -I tests/montecarlo.py [--workers 8000] [--epochs 300] [--step 0.02]

Kept (in the folder of this script): montecarlo.csv (parameter, made-up value, estimate),
montecarlo_settings.txt (settings, seed, likelihoods, correlation, largest gap, timing),
montecarlo_fig10a.png (layout of Figure 10a). The made-up panel and the inputs and outputs of the
shock run are written to a temporary folder that is deleted at the end.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")
sys.path.insert(0, CODE)
import model as M  # noqa: E402

BANNER = "code test on made-up data, not a result"


def names(eco):
    il = np.tril_indices(eco.K)
    return (["log nu", "log varsigma"] + [f"sbar[{k}]" for k in range(eco.K)]
            + [f"L[{i},{j}]" + (" (log)" if i == j else "") for i, j in zip(*il)]
            + [f"log P[{o}]" for o in range(eco.O) if o != eco.norm])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--n0", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    K, O = 4, 6
    A1 = rng.dirichlet(np.ones(K) * 0.7, size=O)
    A2 = 0.6 * A1 + 0.4 * rng.dirichlet(np.ones(K), size=O)
    LS = rng.uniform(0.5, 0.8, O)
    eco = M.Economy(LS, A1, A2)
    L = np.tril(rng.normal(0, 0.1, (K, K)), -1) + np.diag(rng.uniform(0.25, 0.45, K))
    truth = M.Params(0.25, 0.3, rng.normal(0, 0.3, K), L, np.r_[0.0, rng.normal(0, 0.2, O - 1)])
    pop = M.Population(K, n_pop=3000, seed=a.seed + 7)
    P2, _ = M.solve_P2(eco, truth, pop)
    reg = np.array([0, 0, 0, 1, 1, 1])
    panel, _ = M.simulate_panel(eco, truth, P2, reg, I=a.workers, seed=a.seed + 3)
    draws = M.Draws(len(panel), len(reg), K, n0=a.n0, seed=a.seed + 4)
    p0 = M.Params(0.5, 0.5, np.zeros(K), 0.5 * np.eye(K), np.zeros(O))
    t0 = time.time()
    est, hist = M.estimate(eco, panel, p0, pop, n0=a.n0, epochs=a.epochs, batches=a.batches, step=a.step,
                           seed=a.seed + 5, method="sgd", log_every=max(a.epochs // 10, 1), draws=draws)
    secs = time.time() - t0
    vt, ve = M.pack(truth, eco), M.pack(est, eco)
    ll_t = M.loglik(eco, truth, panel, draws, pop)
    ll_e = M.loglik(eco, est, panel, draws, pop)
    corr = np.corrcoef(vt, ve)[0, 1]
    gaps = np.abs(vt - ve)
    nm = names(eco)
    # standard errors at the estimate: numerical Hessian of the mean log likelihood (central
    # differences of the analytic gradient, P' re-solved); simulation error is ignored
    def grad(v):
        q = M.unpack(v, eco)
        _, g, _ = M.loglik(eco, q, panel, draws, pop, grad=True)
        return M.chain_to_vector(q, eco, g)
    h = 1e-4
    Hs = np.zeros((len(ve), len(ve)))
    for k in range(len(ve)):
        d = np.zeros_like(ve)
        d[k] = h
        Hs[:, k] = (grad(ve + d) - grad(ve - d)) / (2 * h)
    Hs = 0.5 * (Hs + Hs.T)
    eig = np.linalg.eigvalsh(-Hs)
    se = np.sqrt(np.clip(np.diag(np.linalg.inv(-Hs)), 0, None) / a.workers)
    z = (ve - vt) / se
    with open(os.path.join(HERE, "montecarlo.csv"), "w", newline="") as f:
        f.write(f"# {BANNER}\n")
        w = csv.writer(f)
        w.writerow(["parameter", "made_up_value", "estimate", "gap", "standard_error", "gap_in_se"])
        for n, x, y, e, zz in zip(nm, vt, ve, se, z):
            w.writerow([n, f"{x:.5f}", f"{y:.5f}", f"{y - x:+.5f}", f"{e:.5f}", f"{zz:+.2f}"])

    # the automation scenario on the estimates and on the made-up values (shock.py command line)
    tmp = tempfile.mkdtemp(prefix="tmp-montecarlo-", dir=HERE)
    try:
        scores = {0: 0.45, 1: 0.15, 2: 0.05, 3: 0.0}
        with open(os.path.join(tmp, "exposure.csv"), "w") as f:
            f.write("task,score\n" + "".join(f"{k},{v}\n" for k, v in scores.items()))
        fits = {}
        occs = {}
        for lab, p in (("estimate", est), ("made-up values", truth)):
            js = dict(LS=LS.tolist(), A1=A1.tolist(), A2=A2.tolist(), nu=p.nu, varsigma=p.varsigma,
                      sbar=p.sbar.tolist(), L=p.L.tolist(), logP=p.logP.tolist())
            d = os.path.join(tmp, lab.replace(" ", "_"))
            os.makedirs(d)
            with open(os.path.join(d, "params.json"), "w") as f:
                json.dump(js, f)
            r = subprocess.run([sys.executable, "-I", os.path.join(CODE, "shock.py"), os.path.join(d, "params.json"),
                                os.path.join(tmp, "exposure.csv"), d, "--n-workers", "50000", "--seed", "1"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(r.stderr)
            fits[lab] = np.loadtxt(os.path.join(d, "fit.csv"), delimiter=",", skiprows=2)
            occs[lab] = list(csv.DictReader(open(os.path.join(d, "occupations.csv"))))
            with open(os.path.join(d, "workers_summary.txt")) as f:
                occs[lab + " summary"] = f.read().strip()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for lab, col in (("estimate", "#1f4e79"), ("made-up values", "#c55a11")):
            rows = [r for r in occs[lab] if int(r["n"]) > 0]
            x = [float(r["exposure"]) for r in rows]
            y = [float(r["dw_all"]) for r in rows]
            sz = [3000 * float(r["emp_share"]) for r in rows]
            ax.scatter(x, y, s=sz, color=col, alpha=0.35)
            ax.plot(fits[lab][:, 0], fits[lab][:, 1], color=col, label=f"weighted quadratic fit ({lab})")
        ax.axhline(0, color="grey", lw=0.5, ls=":")
        ax.set_xlabel("Shock exposure")
        ax.set_ylabel("change in avg. log wage")
        ax.set_title(BANNER, fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, "montecarlo_fig10a.png"), dpi=130)
        sum_est, sum_tru = occs["estimate summary"], occs["made-up values summary"]
    finally:
        shutil.rmtree(tmp)
    lines = [
        BANNER.upper(),
        f"made-up economy: {K} tasks, {O} occupations, two A regimes, panel of {a.workers} workers x {len(reg)} years "
        f"(3 before and 3 after the regime change)",
        f"estimator: plain stochastic gradient ascent (method sgd), step {a.step}, {a.batches} batches per epoch, "
        f"{a.epochs} epochs, n0 = {a.n0} draws per worker, 3,000 population draws, seed {a.seed}",
        "start: nu 0.5, varsigma 0.5, sbar 0, L = 0.5 I, log P 0 (log P[0] fixed at 0 by the normalization)",
        f"time {secs:.0f} s",
        f"mean log likelihood: at the made-up values {ll_t:.5f}, at the estimate {ll_e:.5f}",
        "likelihood path (epoch, mean log likelihood): " + "; ".join(f"{e} {v:.5f}" for e, v in hist),
        f"{len(vt)} parameters: correlation of estimates with made-up values {corr:.4f}; largest gap {gaps.max():.4f} "
        f"({nm[int(gaps.argmax())]}); mean absolute gap {gaps.mean():.4f}",
        f"standard errors from the numerical Hessian at the estimate (simulation error ignored): largest |gap| "
        f"{np.abs(z).max():.2f} standard errors ({nm[int(np.abs(z).argmax())]}); {int((np.abs(z) > 2).sum())} of "
        f"{len(z)} beyond 2; eigenvalues of the negative Hessian from {eig.min():.2e} to {eig.max():.2e}",
        f"shock run on the estimate: {sum_est}",
        f"shock run on the made-up values: {sum_tru}",
        "temporary folder deleted: " + str(not os.path.exists(tmp)),
    ]
    with open(os.path.join(HERE, "montecarlo_settings.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
