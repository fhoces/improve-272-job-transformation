"""Worker panel of Freund and Mann (March 18, 2026 version), lines 785 to 794 of the text:
NLSY79, an annual panel of each individual's primary job, worker-years with weekly hours above 35,
wages deflated with the CPI (1982-1984 = 100), the military sample and the minority oversample
dropped, occupations harmonized to SOC-2000 with the crosswalks of Sanders (2012) following Lise
and Postel-Vinay (2020), SOC-2000 minor groups, occupations with an employment share of at least
0.3 percent (61 left in the paper; 6,033 workers and 110,618 observations).

Not run on NLSY79 data (no extract under the project lead's answer 38). Tested on a made-up file.

Usage:
    python3 -I prep_nlsy.py EXTRACT.csv VARMAP.csv CROSSWALK.csv CPI.csv OUT.csv [switches]

EXTRACT.csv  a wide NLS Investigator extract, one line per respondent; negative values are the
             NLS missing codes (-1 refused, -2 don't know, -3 invalid skip, -4 valid skip,
             -5 non-interview).
VARMAP.csv   columns concept, year, job, column: which extract column holds each concept.
             Concepts: id and sample_id (year and job blank); occ, wage, hours (per year and job);
             scheme (per year, job blank): the occupation code scheme of that year, as a column
             name or a fixed value written as "=name" (for example "=census1970").
             wage is the hourly rate of pay in cents; hours the usual weekly hours at the job.
CROSSWALK.csv columns scheme, code, soc2000 (a detailed SOC-2000 code such as 43-6014). The
             crosswalks of Sanders (2012) are not on the disk; the file is built from them.
CPI.csv      columns year, cpi (CPI-U annual average, 1982-1984 = 100).

Switches (the paper is silent on each; defaults first):
  --samples 1-8          sample_id codes kept: the cross-sectional sample (as far as I know, not
                         checked: 1 to 8 cross-sectional, 9 to 14 supplemental minority and poor
                         white oversample, 15 to 20 military)
  --hours-min 35         weekly hours strictly above this (the paper: "exceeding 35 hours")
  --primary hours        primary job: the job with the most weekly hours that year
  --ties lowest-job      a tie in hours goes to the lowest job number (or highest-wage)
  --topcode keep         wage at or above --topcode-value cents: keep, or drop the worker-year
  --topcode-value 0      0 means no top code is applied
  --wage-min 0           hourly wages (cents) at or below this are treated as missing
  --gap-years skip       NLSY79 is biennial after 1994: skip the years with no interview, or
                         carry the previous year's job forward when the same minor group is
                         observed in the next interview (carry)
  --min-share 0.003      minor groups with a share of worker-years below this are dropped
Writes OUT.csv (id, year, soc2000, minor, real_log_wage, hours) and prints counts at each rule.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict

import numpy as np


def parse_samples(s):
    keep = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            keep.update(range(int(a), int(b) + 1))
        elif part:
            keep.add(int(part))
    return keep


def minor_group(soc):
    return soc[:4] + "000"


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x < 0 else x


def build(extract, varmap, crosswalk, cpi, samples="1-8", hours_min=35.0, primary="hours", ties="lowest-job",
          topcode="keep", topcode_value=0.0, wage_min=0.0, gap_years="skip", min_share=0.003, log=print):
    vm = defaultdict(dict)
    scheme_col = {}
    idc = sc = None
    for r in varmap:
        c = r["concept"]
        if c == "id":
            idc = r["column"]
        elif c == "sample_id":
            sc = r["column"]
        elif c == "scheme":
            scheme_col[int(r["year"])] = r["column"]
        else:
            vm[(int(r["year"]), int(r["job"]))][c] = r["column"]
    xw = {(r["scheme"], str(r["code"]).strip()): r["soc2000"] for r in crosswalk}
    cpi = {int(r["year"]): float(r["cpi"]) for r in cpi}
    keep = parse_samples(samples)
    years = sorted({y for y, _ in vm})
    counts = Counter()
    rows = []
    for rec in extract:
        counts["respondents"] += 1
        sid = num(rec.get(sc))
        if sid is None or int(sid) not in keep:
            counts["respondents dropped: sample"] += 1
            continue
        pid = rec[idc]
        for y in years:
            jobs = []
            for (yy, j), cols in vm.items():
                if yy != y:
                    continue
                occ = rec.get(cols.get("occ"), "")
                w = num(rec.get(cols.get("wage")))
                h = num(rec.get(cols.get("hours")))
                if num(occ) is None or w is None or h is None or w <= wage_min:
                    continue
                jobs.append((j, str(int(float(occ))), w, h))
            if not jobs:
                continue
            counts["worker-years with a job"] += 1
            if ties == "lowest-job":
                jobs.sort(key=lambda t: (-t[3], t[0]))
            else:
                jobs.sort(key=lambda t: (-t[3], -t[2], t[0]))
            j, occ, w, h = jobs[0]
            if h <= hours_min:
                counts["worker-years dropped: hours"] += 1
                continue
            if topcode == "drop" and topcode_value > 0 and w >= topcode_value:
                counts["worker-years dropped: top code"] += 1
                continue
            scol = scheme_col.get(y)
            scheme = scol[1:] if scol and scol.startswith("=") else rec.get(scol, "")
            soc = xw.get((scheme, occ))
            if soc is None:
                counts["worker-years dropped: no crosswalk"] += 1
                continue
            if y not in cpi:
                counts["worker-years dropped: no CPI"] += 1
                continue
            rows.append(dict(id=pid, year=y, soc2000=soc, minor=minor_group(soc),
                             real_log_wage=np.log(w / 100.0 / (cpi[y] / 100.0)), hours=h))
    if gap_years == "carry":
        by = defaultdict(dict)
        for r in rows:
            by[r["id"]][r["year"]] = r
        add = []
        for pid, d in by.items():
            ys = sorted(d)
            for a, b in zip(ys, ys[1:]):
                if b - a == 2 and (a + 1) not in d and d[a]["minor"] == d[b]["minor"] and a + 1 in cpi:
                    add.append({**d[a], "year": a + 1})
        rows += add
        counts["worker-years carried into gap years"] = len(add)
    share = Counter(r["minor"] for r in rows)
    n = sum(share.values())
    small = {m for m, c in share.items() if c / n < min_share}
    rows = [r for r in rows if r["minor"] not in small]
    counts["minor groups dropped: share"] = len(small)
    counts["minor groups kept"] = len({r["minor"] for r in rows})
    counts["worker-years kept"] = len(rows)
    counts["workers kept"] = len({r["id"] for r in rows})
    for k, v in counts.items():
        log(f"{k}: {v}")
    return sorted(rows, key=lambda r: (r["id"], r["year"])), counts


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    for x in ("extract", "varmap", "crosswalk", "cpi", "out"):
        ap.add_argument(x)
    ap.add_argument("--samples", default="1-8")
    ap.add_argument("--hours-min", type=float, default=35.0)
    ap.add_argument("--primary", choices=["hours"], default="hours")
    ap.add_argument("--ties", choices=["lowest-job", "highest-wage"], default="lowest-job")
    ap.add_argument("--topcode", choices=["keep", "drop"], default="keep")
    ap.add_argument("--topcode-value", type=float, default=0.0)
    ap.add_argument("--wage-min", type=float, default=0.0)
    ap.add_argument("--gap-years", choices=["skip", "carry"], default="skip")
    ap.add_argument("--min-share", type=float, default=0.003)
    a = ap.parse_args()
    rows, _ = build(_read(a.extract), _read(a.varmap), _read(a.crosswalk), _read(a.cpi), a.samples, a.hours_min,
                    a.primary, a.ties, a.topcode, a.topcode_value, a.wage_min, a.gap_years, a.min_share,
                    log=lambda s: print(s, file=sys.stderr))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "year", "soc2000", "minor", "real_log_wage", "hours"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "real_log_wage": f"{r['real_log_wage']:.6f}"})


if __name__ == "__main__":
    main()
