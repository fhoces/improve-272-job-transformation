"""Read Figure 10 of Freund and Mann (March 18, 2026 version) from the PDF's vector drawing.

Usage:
    python3 -I read_fig10.py PDF OUTDIR [--page 29]

PDF is the authors' March 2026 PDF (87 pages). Page 29 of the PDF holds Figure 10
(printed page number 28). Writes to OUTDIR:
    fig10a_dots.csv   one line per filled dot of panel (a): exposure, wage change (log points),
                      dot width in points, ringed (1 if a black ring sits on the dot)
    fig10a_line.csv   the points of the fitted quadratic line of panel (a)
    fig10b_lines.csv  the three lines of panel (b): total effect, No Job Transformation,
                      Job Transformation (identified by matching the stroke dash pattern
                      with the legend)
    fig10b_dots.csv   the filled dots of panel (b) (stayers), same columns as panel (a)
    fig10_calibration.txt  the tick calibration of each axis and its largest residual

Each axis is calibrated on its own tick strokes: a tick is paired with the nearest tick
label printed on the page, and a straight line is fitted through (position, label value).
The script stops with an error if a tick misses the fitted line by more than 0.05 points.
"""
import argparse
import csv
import os
import sys

import fitz  # PyMuPDF
import numpy as np


def tick_labels(page):
    """Numeric text spans with their centres."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                t = s["text"].strip().replace("−", "-")
                try:
                    v = float(t)
                except ValueError:
                    continue
                x0, y0, x1, y1 = s["bbox"]
                out.append((v, (x0 + x1) / 2, (y0 + y1) / 2, x1))
    return out


def fit_axis(pairs, name, log):
    pos = np.array([p for p, _ in pairs])
    val = np.array([v for _, v in pairs])
    a, b = np.polyfit(pos, val, 1)
    resid_pts = np.abs((val - b) / a - pos)
    log.append(f"{name}: value = {a:.8f} * position + {b:.8f}; ticks {len(pairs)}; "
               f"largest residual {resid_pts.max():.4f} points")
    if resid_pts.max() > 0.05:
        sys.exit(f"STOP 7: calibration of {name} does not fit its own ticks")
    return lambda p: a * p + b


def calibrate(frame, ticks, labels, name, log):
    """frame: the plot rectangle (x0, y0, x1, y1). ticks: list of short tick strokes."""
    x0, y0, x1, y1 = frame
    xt, yt = set(), set()
    for (p, q) in ticks:
        if abs(p.x - q.x) < 1e-3 and abs(p.y - y1) < 1e-2:   # bottom x tick
            xt.add(round(p.x, 3))
        if abs(p.y - q.y) < 1e-3 and abs(p.x - x0) < 1e-2:   # left y tick
            yt.add(round(p.y, 3))
    xpairs, ypairs = [], []
    for x in sorted(xt):
        c = [l for l in labels if y1 < l[2] < y1 + 20 and abs(l[1] - x) < 6]
        if c:
            xpairs.append((x, min(c, key=lambda l: abs(l[1] - x))[0]))
    for y in sorted(yt):
        c = [l for l in labels if x0 - 25 < l[3] <= x0 + 1 and abs(l[2] - y) < 6]
        if c:
            ypairs.append((y, min(c, key=lambda l: abs(l[2] - y))[0]))
    fx = fit_axis(xpairs, name + " x", log)
    fy = fit_axis(ypairs, name + " y", log)
    return fx, fy


def polyline_points(dr):
    it = dr["items"]
    pts = [it[0][1]] + [i[2] for i in it]
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("outdir")
    ap.add_argument("--page", type=int, default=29, help="1-based PDF page of Figure 10")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    page = fitz.open(a.pdf)[a.page - 1]
    dr = page.get_drawings()
    labels = tick_labels(page)
    log = []

    # Plot frames: the white filled rectangles whose sides carry the full-length axis strokes.
    whites = [d["rect"] for d in dr if d["type"] == "f" and d.get("fill") == (1.0, 1.0, 1.0)
              and d["items"][0][0] == "l" and d["rect"].width > 150 and d["rect"].width < 200]
    whites = sorted(whites, key=lambda r: r.x0)
    if len(whites) != 2:
        sys.exit(f"expected two plot frames, found {len(whites)}")
    frames = [(r.x0, r.y0, r.x1, r.y1) for r in whites]
    mid = (frames[0][2] + frames[1][0]) / 2

    thin = [d for d in dr if d["type"] == "s" and len(d["items"]) == 1 and d["items"][0][0] == "l"
            and abs((d.get("width") or 0) - 0.38) < 0.02]
    ticks = [(d["items"][0][1], d["items"][0][2]) for d in thin]
    cal = []
    for k, fr in enumerate(frames):
        tk = [t for t in ticks if (t[0].x < mid) == (k == 0)]
        cal.append(calibrate(fr, tk, labels, "panel " + "ab"[k], log))

    # Lines: long polylines; legend strokes carry the same dash pattern as the line they name.
    polys = [d for d in dr if d["type"] == "s" and len(d["items"]) > 50]
    legend = [d for d in dr if d["type"] == "s" and len(d["items"]) == 1
              and d.get("color") and d["color"][2] > 0.3 and d["rect"].x0 > mid]
    names = {}
    for lg in legend:
        y = lg["items"][0][1].y
        x = lg["items"][0][2].x
        txt = [s for b in page.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"]
               if abs((s["bbox"][1] + s["bbox"][3]) / 2 - y) < 3 and s["bbox"][0] >= x]
        names[lg.get("dashes")] = " ".join(t["text"].strip() for t in sorted(txt, key=lambda t: t["bbox"][0]))

    pa = [p for p in polys if p["rect"].x0 < mid]
    pb = [p for p in polys if p["rect"].x0 > mid]
    if len(pa) != 1 or len(pb) != 3:
        sys.exit(f"expected 1 line in panel (a) and 3 in panel (b), found {len(pa)} and {len(pb)}")
    fx, fy = cal[0]
    pts = polyline_points(pa[0])
    with open(os.path.join(a.outdir, "fig10a_line.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point", "exposure", "wage_change_log"])
        for i, p in enumerate(pts):
            w.writerow([i + 1, f"{fx(p.x):.5f}", f"{fy(p.y):.5f}"])
    log.append(f"panel (a) line: {len(pts)} points")

    fx, fy = cal[1]
    with open(os.path.join(a.outdir, "fig10b_lines.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["line", "point", "exposure", "wage_change_log"])
        for p in pb:
            nm = names.get(p.get("dashes"), "unnamed")
            q = polyline_points(p)
            log.append(f"panel (b) line '{nm}' (dashes {p.get('dashes')}): {len(q)} points")
            for i, pt in enumerate(q):
                w.writerow([nm, i + 1, f"{fx(pt.x):.5f}", f"{fy(pt.y):.5f}"])

    # Dots: grey filled circles (four Bezier curves). Rings: black stroked circles.
    dots = [d["rect"] for d in dr if d["type"] == "f" and d["items"][0][0] == "c"]
    rings = [d["rect"] for d in dr if d["type"] == "s" and d["items"][0][0] == "c"]
    ring_c = [((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2) for r in rings]
    for k, fname in enumerate(["fig10a_dots.csv", "fig10b_dots.csv"]):
        fx, fy = cal[k]
        fr = frames[k]
        sel = [r for r in dots if (r.x0 < mid) == (k == 0)]
        n_in = 0
        with open(os.path.join(a.outdir, fname), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dot", "exposure", "wage_change_log", "width_pt", "ringed", "inside_axes"])
            for i, r in enumerate(sorted(sel, key=lambda r: r.x0 + r.x1)):
                cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                ringed = int(any(abs(cx - x) < 0.5 and abs(cy - y) < 0.5 for x, y in ring_c))
                inside = int(fr[0] <= cx <= fr[2] and fr[1] <= cy <= fr[3])
                n_in += inside
                w.writerow([i + 1, f"{fx(cx):.5f}", f"{fy(cy):.5f}", f"{r.width:.3f}", ringed, inside])
        log.append(f"panel ({'ab'[k]}) dots: {len(sel)} filled, {n_in} with centre inside the axes, "
                   f"{sum(1 for x, y in ring_c if (x < mid) == (k == 0))} rings")
    # Checks on panel (a): values of the line, and a refit of the weighted quadratic on the dots
    # read here (dot area, width squared, as the weight: the paper says dot sizes are pre-shock
    # employment shares and the line is the weighted quadratic fit, line 1418 of the text).
    la = np.loadtxt(os.path.join(a.outdir, "fig10a_line.csv"), delimiter=",", skiprows=1)
    da = np.loadtxt(os.path.join(a.outdir, "fig10a_dots.csv"), delimiter=",", skiprows=1)
    lx, ly = la[:, 1], la[:, 2]
    i = int(np.argmax(ly))
    log.append(f"panel (a) line: {ly[0]:+.4f} at exposure {lx[0]:.4f}; {np.interp(0.10, lx, ly):+.4f} at 0.10; "
               f"peak {ly[i]:+.4f} at {lx[i]:.4f}; {ly[-1]:+.4f} at {lx[-1]:.4f}")
    c_line = np.polyfit(lx, ly, 2)
    log.append(f"panel (a) line is a quadratic: {c_line[0]:.4f} x^2 + {c_line[1]:.4f} x + {c_line[2]:.4f}, "
               f"largest gap {np.abs(np.polyval(c_line, lx) - ly).max():.6f}")
    for nm, w in [("dot area", da[:, 3] ** 2), ("dot width", da[:, 3]), ("equal", np.ones(len(da)))]:
        c = np.polyfit(da[:, 1], da[:, 2], 2, w=np.sqrt(w))
        log.append(f"refit on the {len(da)} dots, weight {nm}: {c[0]:.4f} x^2 + {c[1]:.4f} x + {c[2]:.4f}; "
                   f"at the line's right end {np.polyval(c, lx[-1]):+.4f}")
    with open(os.path.join(a.outdir, "fig10_calibration.txt"), "w") as f:
        f.write("Figure 10, PDF page %d, read from the vector drawing by read_fig10.py\n" % a.page)
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
