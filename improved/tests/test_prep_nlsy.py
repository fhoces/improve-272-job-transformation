"""Test of code/prep_nlsy.py on a small made-up file in the layout of a wide NLS Investigator extract
(code test only). The made-up files are written to a temporary folder deleted at the end.

Usage: python3 -I tests/test_prep_nlsy.py
"""
import csv
import math
import os
import shutil
import subprocess
import sys
import tempfile

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")
sys.path.insert(0, CODE)
import prep_nlsy as P  # noqa: E402


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    tmp = tempfile.mkdtemp(prefix="tmp-nlsy-test-", dir=os.path.dirname(os.path.abspath(__file__)))
    fails = []

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""))
        if not ok:
            fails.append(name)

    try:
        years = [1993, 1994, 1996]
        header = ["R0000100", "R0173600"]
        vm = [("id", "", "", "R0000100"), ("sample_id", "", "", "R0173600")]
        for y in years:
            vm.append(("scheme", y, "", "=census1980" if y < 1996 else "=census1990"))
            for j in (1, 2):
                for c in ("occ", "wage", "hours"):
                    col = f"{c.upper()}_{j}_{y}"
                    header.append(col)
                    vm.append((c, y, j, col))
        # respondent: id, sample, then per year (occ1, wage1, hours1, occ2, wage2, hours2)
        people = [
            ("1", 3, [(313, 1500, 40, 905, 900, 10), (313, 1600, 40, -4, -4, -4), (313, 1800, 45, -4, -4, -4)]),
            ("2", 12, [(313, 1500, 40, -4, -4, -4)] * 3),          # minority oversample: dropped
            ("3", 17, [(313, 1500, 40, -4, -4, -4)] * 3),          # military: dropped
            ("4", 5, [(905, 800, 30, -4, -4, -4), (905, 900, 40, 313, 1200, 40), (-5, -5, -5, -5, -5, -5)]),
            ("5", 1, [(777, 2000, 50, -4, -4, -4)] + [(-5, -5, -5, -5, -5, -5)] * 2),  # rare: dropped by the share cut
        ] + [(str(10 + k), 2, [(313, 1000 + k, 40, -4, -4, -4)] * 3) for k in range(300)] \
          + [(str(400 + k), 4, [(905, 900 + k, 40, -4, -4, -4)] * 3) for k in range(20)]
        rows = []
        for pid, sid, yrs in people:
            r = [pid, sid]
            for t in yrs:
                r += list(t)
            rows.append(r)
        files = {k: os.path.join(tmp, k + ".csv") for k in ("extract", "varmap", "crosswalk", "cpi", "out")}
        write(files["extract"], header, rows)
        write(files["varmap"], ["concept", "year", "job", "column"], vm)
        write(files["crosswalk"], ["scheme", "code", "soc2000"],
              [("census1980", 313, "43-6014"), ("census1990", 313, "43-6014"), ("census1980", 905, "35-2014"),
               ("census1990", 905, "35-2014"), ("census1980", 777, "17-2011"), ("census1990", 777, "17-2011")])
        write(files["cpi"], ["year", "cpi"], [(1993, 144.5), (1994, 148.2), (1995, 152.4), (1996, 156.9)])
        out, counts = P.build(P._read(files["extract"]), P._read(files["varmap"]), P._read(files["crosswalk"]),
                              P._read(files["cpi"]), log=lambda s: None)
        ids = {r["id"] for r in out}
        check("military and minority oversample dropped", "2" not in ids and "3" not in ids)
        r4 = [r for r in out if r["id"] == "4"]
        check("hours rule (strictly above 35) and the tie to the lowest job number",
              [(r["year"], r["soc2000"]) for r in r4] == [(1994, "35-2014")], str([(r["year"], r["soc2000"]) for r in r4]))
        r1 = [r for r in out if r["id"] == "1" and r["year"] == 1993][0]
        check("deflation to 1982-1984 dollars", abs(r1["real_log_wage"] - math.log(15.00 / 1.445)) < 1e-12,
              f"{r1['real_log_wage']:.6f}")
        check("minor group built from the SOC-2000 code", r1["minor"] == "43-6000")
        check("rare minor group dropped by the share cut", "5" not in ids, f"share cut dropped {counts['minor groups dropped: share']}")
        out2, c2 = P.build(P._read(files["extract"]), P._read(files["varmap"]), P._read(files["crosswalk"]),
                           P._read(files["cpi"]), ties="highest-wage", gap_years="carry", log=lambda s: None)
        r4b = [(r["year"], r["soc2000"]) for r in out2 if r["id"] == "4"]
        check("switch ties=highest-wage", r4b == [(1994, "43-6014")], str(r4b))
        check("switch gap-years=carry fills 1995 for same-group neighbours",
              any(r["year"] == 1995 for r in out2) and c2["worker-years carried into gap years"] > 0,
              f"{c2['worker-years carried into gap years']} carried")
        res = subprocess.run([sys.executable, "-I", os.path.join(CODE, "prep_nlsy.py"), files["extract"], files["varmap"],
                              files["crosswalk"], files["cpi"], files["out"]], capture_output=True, text=True)
        n = sum(1 for _ in open(files["out"])) - 1 if res.returncode == 0 else -1
        check("command line run", res.returncode == 0 and n == len(out), f"{n} lines")
    finally:
        shutil.rmtree(tmp)
    print("temporary folder deleted:", not os.path.exists(tmp))
    print("\nALL PASS" if not fails else f"\nFAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
