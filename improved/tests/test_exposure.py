"""Test of code/exposure.py on the public Eloundou label file with a made-up assignment of tasks to
38 clusters (code test only: the clusters are random, so no cluster score is a result).
The made-up assignment and the output are written to a temporary folder that is deleted at the end.

Usage: python3 -I tests/test_exposure.py LABELS.tsv
"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")
sys.path.insert(0, CODE)
import exposure as E  # noqa: E402


def main():
    labels = sys.argv[1]
    tmp = tempfile.mkdtemp(prefix="tmp-exposure-test-", dir=os.path.dirname(os.path.abspath(__file__)))
    fails = []
    try:
        ids = []
        with open(labels, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                ids.append(r["Task ID"])
        rng = np.random.default_rng(0)
        assign = os.path.join(tmp, "made_up_assignment.csv")
        with open(assign, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["task_id", "cluster"])
            for t in ids:
                w.writerow([t, f"c{rng.integers(38):02d}"])
        for labs, expect in [(("T4",), 358 / 19265), (("T3", "T4"), 3004 / 19265)]:
            out, info = E.scores(labels, assign, labels=labs)
            tot = sum(r["n_automatable"] for r in out) / sum(r["n_tasks"] for r in out)
            ok = abs(tot - expect) < 1e-12 and len(out) == 38 and info["matched"] == len(ids)
            print(("PASS" if ok else "FAIL") + f" overall share with labels {labs}: {tot:.4f} (expected {expect:.4f}); "
                  f"{len(out)} clusters; matched {info['matched']}")
            fails += [] if ok else [labs]
        res = subprocess.run([sys.executable, "-I", os.path.join(CODE, "exposure.py"), labels, assign,
                              os.path.join(tmp, "out.csv")], capture_output=True, text=True)
        n = sum(1 for _ in open(os.path.join(tmp, "out.csv"))) - 1 if res.returncode == 0 else -1
        ok = res.returncode == 0 and n == 38
        print(("PASS" if ok else "FAIL") + f" command line run: {n} cluster lines; {res.stderr.strip()}")
        fails += [] if ok else ["cli"]
    finally:
        shutil.rmtree(tmp)
    print("temporary folder deleted:", not os.path.exists(tmp))
    print("\nALL PASS" if not fails else f"\nFAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
