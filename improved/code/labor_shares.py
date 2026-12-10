"""Occupational labor shares, Appendix B.4 of Freund and Mann (March 18, 2026 version).

Equations (read on PDF pages 69 and 71):
    (B.4) s_oj   = wage payments to o in j / sum_o wage payments to o in j     (OES 2002)
    (B.5) VA_oj  = s_oj * VA_j                                                (BEA-BLS)
    (B.6) LS_o   = sum_j (wage payments to o in j) / sum_j VA_oj
The text says the numerator of (B.6) uses "the same apportionment method as in (B.5)" (footnote
B.5: OES wage bills differ in magnitude from the BEA-BLS accounts), so the numerator is
sum_j s_oj * Comp_j, with Comp_j the industry's labor compensation (college plus non-college)
in the BEA-BLS account. Industry data are averaged across sample years. OES and BEA-BLS are
merged at the 2-digit NAICS level, keeping industries with a one-to-one mapping (PDF page 71).

Usage:
    python3 -I labor_shares.py INPUTS OUTDIR

INPUTS must hold:
    nat4d_2002_dl.csv                                           (BLS OES 2002, national, 4-digit NAICS)
    BEA-BLS-industry-level-production-account-1987-2020.xlsx    (release covering 1987 to 2020)
    BEA-BLS-industry-level-production-account-1987-1998.xlsx    (older vintage, first part)
    BEA-BLS-industry-level-production-account-1998-2016.xlsx    (older vintage, second part)

Runs every variant of a list fixed before any run (see VARIANTS below) and writes:
    labor_shares_major.csv, labor_shares_minor.csv   the default variant, one line per group
    labor_shares_variants.csv                       every variant, one line per group
    labor_shares_summary.csv                        per variant: count, unweighted mean, min, max
    labor_shares_notes.txt                          counts of lines dropped or filled
The paper's three numbers (unweighted mean 0.61, minimum 0.49 Farming, Fishing, and Forestry
Occupations, maximum 0.75 Legal Occupations) are printed next to each major-group variant.
No variant is chosen on the result.

Switches (each one a column of the variant list):
    level       major: OES XX-0000 lines. minor: SOC-2000 minor groups XX-X000 built from the
                detailed lines (lines whose code ends in 0 stand in for detailed codes and are
                counted with them, unless the same industry also lists detailed codes under them).
    suppressed  drop: lines with suppressed employment ("**") or no usable wage are left out
                (default; the paper states no fill). fill: in each industry and parent group, the
                parent line's wage bill minus the reported lines' bill is split equally across the
                suppressed lines (parent of a detailed line: its major line; of a major line: the
                industry total). A negative remainder is set to zero.
    years       1987-2020 on the 1987-2020 release (default; the paper's words), 1987-2018 on the
                same release (the overlap with the NLSY sample, 1979 to 2018), 1987-2016 on the
                older vintage (1998 taken from the later file).
    sector11    keep (default; sector 11 maps by code at 2 digits, although OES 2002 covers only
                logging and agricultural support while BEA-BLS sector 11 includes farms) or drop.
Wage payments: tot_emp times a_mean. When a_mean is not a number, h_mean times 2080 is used if
h_mean is a number; otherwise the line has no usable wage. Government (OES sector 99; BEA-BLS
Federal and State and local, which carry no NAICS code) has no one-to-one match and is dropped.
Averaging: the arithmetic mean of the yearly values (millions of current dollars) over the years.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import openpyxl
import pandas as pd

PAPER = {"mean": 0.61, "min": 0.49, "min_name": "Farming, Fishing, and Forestry Occupations",
         "max": 0.75, "max_name": "Legal Occupations"}

NEW = "BEA-BLS-industry-level-production-account-1987-2020.xlsx"
OLD = ["BEA-BLS-industry-level-production-account-1987-1998.xlsx",
       "BEA-BLS-industry-level-production-account-1998-2016.xlsx"]
YEARS = {"1987-2020": ([NEW], 1987, 2020), "1987-2018": ([NEW], 1987, 2018), "1987-2016": (OLD, 1987, 2016)}
VARIANTS = list(itertools.product(["major", "minor"], ["drop", "fill"], list(YEARS), ["keep", "drop"]))
DEFAULT = ("drop", "1987-2020", "keep")  # suppressed, years, sector11


# Two value-added and compensation rows carry longer names than their line in the 'NAICS codes'
# sheet of the same workbook (both are in sector 51). Any other unmatched private industry stops the run.
ALIASES = {"Publishing industries, except internet (includes software)": "Publishing industries (includes software)",
           "Data processing, internet publishing, and other information services":
               "Information and data processing services"}
GOVERNMENT = {"Federal", "State and local"}


def sector(code2):
    code2 = str(code2)[:2]
    for grp in (("31", "32", "33"), ("44", "45"), ("48", "49")):
        if code2 in grp:
            return "-".join((grp[0], grp[-1]))
    return code2


# ---------------------------------------------------------------- BEA-BLS
def _sheet(wb, name):
    """Industry description -> {year: value} from one sheet of the production account."""
    ws = wb[name]
    rows = list(ws.iter_rows(values_only=True))
    hdr = next(i for i, r in enumerate(rows) if r and r[0] == "Industry Description")
    years = {}
    for k, v in enumerate(rows[hdr][1:], start=1):
        try:
            years[k] = int(str(v).strip())
        except (TypeError, ValueError):
            pass
    out = {}
    for r in rows[hdr + 1:]:
        if not r or not r[0] or not str(r[0]).strip():
            continue
        vals = {years[k]: float(r[k]) for k in years if k < len(r) and isinstance(r[k], (int, float))}
        if vals:
            out[str(r[0]).strip()] = vals
    return out


def _naics(wb):
    """Industry description -> 2-digit sector, from the 'NAICS codes' sheet (2007 NAICS)."""
    out = {}
    for r in wb["NAICS codes"].iter_rows(values_only=True):
        if not r or r[0] is None or r[2] is None:
            continue
        codes = [c.strip() for c in str(r[2]).replace("-", ",").split(",") if c.strip()]
        if not codes or not codes[0][:2].isdigit():
            continue
        secs = {sector(c[:2]) for c in codes}
        if len(secs) != 1:
            sys.exit(f"BEA-BLS industry {r[0]!r} spans sectors {secs}")
        out[str(r[0]).strip()] = secs.pop()
    return out


def bea_sectors(inputs, files, y0, y1, notes):
    """Average VA_j and Comp_j by 2-digit sector over years y0..y1."""
    va, col, nocol, naics = {}, {}, {}, {}
    for f in files:  # later files overwrite earlier ones on shared years (1998 in the old vintage)
        wb = openpyxl.load_workbook(os.path.join(inputs, f), read_only=True, data_only=True)
        for d, s in ((va, "Value Added"), (col, "Labor_Col Compensation"), (nocol, "Labor_NoCol Compensation")):
            for ind, vals in _sheet(wb, s).items():
                d.setdefault(ind, {}).update(vals)
        naics.update(_naics(wb))
    rows, unmatched = [], []
    for ind in va:
        key = ALIASES.get(ind, ind)
        if key not in naics:
            if ind not in GOVERNMENT:
                sys.exit(f"BEA-BLS industry {ind!r} has no line in the 'NAICS codes' sheet")
            unmatched.append(ind)
            continue
        yrs = range(y0, y1 + 1)
        miss = [y for y in yrs if y not in va[ind] or y not in col.get(ind, {}) or y not in nocol.get(ind, {})]
        if miss:
            sys.exit(f"{ind}: years {miss} missing in {files}")
        rows.append(dict(industry=ind, sector=naics[key],
                         VA=np.mean([va[ind][y] for y in yrs]),
                         Comp=np.mean([col[ind][y] + nocol[ind][y] for y in yrs])))
    notes.append(f"BEA-BLS {'+'.join(files)} {y0}-{y1}: {len(rows)} industries with a NAICS code; "
                 f"left out (government, no NAICS code): {unmatched}")
    df = pd.DataFrame(rows)
    return df.groupby("sector")[["VA", "Comp"]].sum()


# ---------------------------------------------------------------- OES 2002
def _num(s):
    return pd.to_numeric(s, errors="coerce")


def oes_lines(path, notes):
    o = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    o["sector"] = o.naics.str[:2].map(sector)
    o["emp"] = _num(o.tot_emp)
    wage = _num(o.a_mean)
    alt = _num(o.h_mean) * 2080
    o["wage"] = wage.where(wage.notna(), alt)
    o["bill"] = o.emp * o.wage
    o["level"] = np.select([o.occ_code == "00-0000", o.occ_code.str[-4:] == "0000"], ["total", "major"], "detailed")
    o["major"] = o.occ_code.str[:2] + "-0000"
    o["minor"] = o.occ_code.str[:4] + "000"
    notes.append(f"OES 2002: {len(o)} lines; {o.naics.nunique()} industries; "
                 f"a_mean not a number on {wage.isna().sum()} lines, of which h_mean*2080 used on "
                 f"{(wage.isna() & alt.notna()).sum()}; employment suppressed on {o.emp.isna().sum()} lines")
    # Lines ending in 0 (for example 11-3040) stand in for detailed codes. Drop one only if the same
    # industry also lists detailed codes under it (double counting).
    det = o[o.level == "detailed"]
    ends0 = det[det.occ_code.str[-1] == "0"]
    keys = set(zip(det.naics, det.occ_code))
    clash = [i for i, r in ends0.iterrows()
             if any((r.naics, r.occ_code[:6] + str(k)) in keys for k in range(1, 10))]
    notes.append(f"OES 2002: {len(ends0)} detailed-level lines end in 0; {len(clash)} share an industry "
                 f"with detailed codes under them and are dropped")
    o = o.drop(index=clash)
    return o


def wage_bills(o, level, suppressed, notes):
    """Wage payments by (sector, group) after the suppression rule."""
    o = o[o.sector != "99"].copy()  # government: no one-to-one match
    if level == "major":
        lines, parent, pkey = o[o.level == "major"].copy(), o[o.level == "total"], ["naics"]
        lines["group"] = lines.occ_code
    else:
        lines, parent, pkey = o[o.level == "detailed"].copy(), o[o.level == "major"], ["naics", "major"]
        lines["group"] = lines.minor
    bad = lines.bill.isna()
    if suppressed == "fill":
        rep = lines[~bad].groupby(pkey).bill.sum()
        par = parent.set_index(pkey).bill
        nsup = lines[bad].groupby(pkey).size()
        rem = (par.reindex(nsup.index) - rep.reindex(nsup.index).fillna(0)).clip(lower=0)
        share = (rem / nsup).fillna(0)
        idx = pd.MultiIndex.from_frame(lines.loc[bad, pkey]) if len(pkey) > 1 else lines.loc[bad, pkey[0]]
        lines.loc[bad, "bill"] = share.reindex(idx).fillna(0).values
        notes.append(f"{level}/fill: {bad.sum()} suppressed lines given {lines.loc[bad, 'bill'].sum() / 1e9:.1f} "
                     f"billion dollars; parent remainders below zero set to zero: {(par.reindex(nsup.index) - rep.reindex(nsup.index).fillna(0) < 0).sum()}")
    else:
        notes.append(f"{level}/drop: {bad.sum()} lines without employment or usable wage left out "
                     f"({lines.loc[~bad, 'bill'].sum() / 1e9:.1f} billion dollars kept)")
        lines = lines[~bad]
    return lines.groupby(["sector", "group"]).bill.sum()


def labor_shares(bills, bea, sector11):
    b = bills.reset_index()
    if sector11 == "drop":
        b = b[b.sector != "11"]
    b = b[b.sector.isin(bea.index)]
    b["s"] = b.bill / b.groupby("sector").bill.transform("sum")          # (B.4)
    b = b.join(bea, on="sector")
    b["VA_oj"] = b.s * b.VA                                              # (B.5)
    b["Comp_oj"] = b.s * b.Comp                                          # same apportionment
    g = b.groupby("group")[["Comp_oj", "VA_oj"]].sum()
    g["LS"] = g.Comp_oj / g.VA_oj                                        # (B.6)
    g["sectors"] = b.groupby("group").sector.nunique()
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("outdir")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    notes = []
    o = oes_lines(os.path.join(a.inputs, "nat4d_2002_dl.csv"), notes)
    titles = o[o.level == "major"].groupby("occ_code").occ_title.first()
    bea = {y: bea_sectors(a.inputs, f, y0, y1, notes) for y, (f, y0, y1) in YEARS.items()}
    oes_secs = set(o.sector) - {"99"}
    for y, df in bea.items():
        notes.append(f"sectors {y}: BEA-BLS {sorted(df.index)}; OES (no government) {sorted(oes_secs)}; "
                     f"in both {len(set(df.index) & oes_secs)}")
    bills = {(lv, sp): wage_bills(o, lv, sp, notes) for lv in ("major", "minor") for sp in ("drop", "fill")}
    allrows, summ = [], []
    for lv, sp, yr, s11 in VARIANTS:
        g = labor_shares(bills[(lv, sp)], bea[yr], s11)
        g = g.assign(level=lv, suppressed=sp, years=yr, sector11=s11,
                     title=[titles.get(k, "") if lv == "major" else titles.get(k[:2] + "-0000", "") + " (major group)"
                            for k in g.index])
        g.index.name = "group"
        allrows.append(g.reset_index())
        lo, hi = g.LS.idxmin(), g.LS.idxmax()
        summ.append(dict(level=lv, suppressed=sp, years=yr, sector11=s11, groups=len(g),
                         mean=g.LS.mean(), min=g.LS.min(), min_group=lo, min_title=g.title[lo],
                         max=g.LS.max(), max_group=hi, max_title=g.title[hi],
                         farming_45=g.LS.get("45-0000", np.nan), legal_23=g.LS.get("23-0000", np.nan),
                         default=int((sp, yr, s11) == DEFAULT)))
        if (sp, yr, s11) == DEFAULT:
            g.reset_index()[["group", "title", "LS", "Comp_oj", "VA_oj", "sectors"]].to_csv(
                os.path.join(a.outdir, f"labor_shares_{lv}.csv"), index=False, float_format="%.6f")
    pd.concat(allrows).to_csv(os.path.join(a.outdir, "labor_shares_variants.csv"), index=False, float_format="%.6f")
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(a.outdir, "labor_shares_summary.csv"), index=False, float_format="%.4f")
    with open(os.path.join(a.outdir, "labor_shares_notes.txt"), "w") as f:
        f.write("\n".join(notes) + "\n")
    print("\n".join(notes))
    print(f"\npaper: mean {PAPER['mean']}, min {PAPER['min']} ({PAPER['min_name']}), "
          f"max {PAPER['max']} ({PAPER['max_name']})")
    pd.set_option("display.width", 250)
    print(s[["level", "suppressed", "years", "sector11", "groups", "mean", "min", "min_title", "max", "max_title",
             "farming_45", "legal_23", "default"]].round(3).to_string(index=False))
    hit = s[(s.level == "major") & (s["mean"].round(2) == PAPER["mean"]) & (s["min"].round(2) == PAPER["min"])
            & (s["max"].round(2) == PAPER["max"]) & (s.min_group == "45-0000") & (s.max_group == "23-0000")]
    print(f"\nmajor-group variants giving all three printed numbers to two decimals, with the printed groups: "
          f"{len(hit)} of {(s.level == 'major').sum()}")


if __name__ == "__main__":
    main()
