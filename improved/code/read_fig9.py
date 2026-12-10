"""Read Figure 9 of Freund and Mann (March 18, 2026 version): cluster exposure scores.

Usage:
    python3 -I read_fig9.py PDF OUTDIR [--page 28]

Figure 9 (PDF page 28) is a raster image (3,422 by 1,953 pixels) embedded in the PDF. The script
takes the embedded image at full resolution, finds the axis frame, the y tick marks and the x tick
marks, and fits a circle to each bubble. Each bubble sits on an x tick; its centre height is read
against the y ticks, which are printed as 0.0 to 0.6 in steps of 0.1 (read on the rendered page).

The 15 names are typed in from the rendered page, left to right, as printed (three are cut short
by the authors with "..."). They are not read by the script; the script checks only that it finds
15 x ticks and 15 bubbles.

The bubble size is the number of O*NET micro-tasks in the cluster (figure notes); the diameter in
pixels is written out, not converted.

Values read off a raster are approximate: about 0.002 on the score scale (one pixel is 1/1140 of
the 0.0 to 0.6 range). Bubbles cut by the frame (the top one) or by the horizontal axis (the
bottom five) are fitted from their visible rows only.

Writes OUTDIR/fig9.csv and prints the checks.
"""
import argparse
import csv
import os
import sys

import fitz  # PyMuPDF
import numpy as np
from scipy import ndimage

NAMES = [  # left to right, as printed on PDF page 28
    "Processing and Analyzing Records",
    "Maintaining and Managing Records",
    "Reviewing and Editing Information",
    "Maintaining Records and Inventory",
    "Ensuring Regulatory Compliance",
    "Managing Safety Operations",
    "Operating, Calibrating, and Inspect...",
    "Negotiating and Coordinating Contra...",
    "Administering Regulatory Compliance",
    "Delivering Public Presentations",
    "Performing Physical Labor",
    "Engaging in Continuous Learning",
    "Mediating and Consulting Clients",
    "Coordinating Project Initiatives",
    "Performing Precision Finishing Task...",
]
GROUPS = ["top five"] * 5 + ["middle five"] * 5 + ["bottom five"] * 5
Y_LABELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]  # bottom to top, as printed


def runs(mask_1d):
    """Start and end (exclusive) of each run of True."""
    d = np.diff(np.concatenate([[0], mask_1d.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("outdir")
    ap.add_argument("--page", type=int, default=28)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    doc = fitz.open(a.pdf)
    imgs = doc[a.page - 1].get_images(full=True)
    if len(imgs) != 1:
        sys.exit(f"expected one image on page {a.page}, found {len(imgs)}")
    pix = fitz.Pixmap(doc, imgs[0][0])
    if pix.n - pix.alpha != 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3].astype(int)
    dark = img.sum(2) < 250

    # Frame: the two longest dark columns (left and right sides) and rows (top and bottom).
    cols = np.argsort(dark.sum(0))[::-1]
    rows = np.argsort(dark.sum(1))[::-1]
    left = min(c for c in cols[:6] if dark[:, c].sum() > 0.4 * dark.shape[0] * 0.5)
    left_axis = max(c for c in cols[:6] if abs(c - left) <= 3)        # right-most pixel of the left side
    bottom = max(r for r in rows[:6] if dark[r].sum() > 0.5 * dark.shape[1])
    bottom_axis = min(r for r in rows[:6] if abs(r - bottom) <= 3)    # top pixel of the bottom side
    top = min(r for r in rows[:6] if dark[r].sum() > 0.5 * dark.shape[1])

    # y ticks: short dark horizontal strokes just left of the left side.
    lcol = min(c for c in cols[:6] if abs(c - left) <= 3)
    band = dark[:, lcol - 12:lcol - 2].sum(1) >= 8
    ytick = [(s + e - 1) / 2 for s, e in runs(band) if e - s <= 6]
    ytick = sorted(ytick, reverse=True)  # bottom first
    if len(ytick) != len(Y_LABELS):
        sys.exit(f"STOP 7: found {len(ytick)} y ticks, expected {len(Y_LABELS)}")
    ya, yb = np.polyfit(ytick, Y_LABELS, 1)
    yres = np.abs(np.array(Y_LABELS) - (ya * np.array(ytick) + yb)).max()
    spacing = np.diff(ytick)

    # x ticks: short dark vertical strokes just below the bottom side.
    xband = dark[bottom + 3:bottom + 12, :].sum(0) >= 6
    xtick = [(s + e - 1) / 2 for s, e in runs(xband) if e - s <= 6 and s > left_axis]
    if len(xtick) != len(NAMES):
        sys.exit(f"found {len(xtick)} x ticks, expected {len(NAMES)}")

    # Bubbles: blue fill, components that are round (fill ratio of the bounding box above 0.5).
    blue = (img[..., 2] - img[..., 0] > 25) & (img.sum(2) < 720)
    lab, n = ndimage.label(blue)
    keep = np.zeros(n + 1, bool)
    for i, s in enumerate(ndimage.find_objects(lab)):
        area = (lab[s] == i + 1).sum()
        if area > 500 and area / ((s[0].stop - s[0].start) * (s[1].stop - s[1].start)) > 0.5:
            keep[i + 1] = True
    bub = keep[lab]

    out = []
    for k, xt in enumerate(xtick):
        xi = int(round(xt))
        ys, ws = [], []
        for y in range(top + 2, bottom_axis - 1):
            if not bub[y, xi]:
                continue
            rr = [(s, e) for s, e in runs(bub[y]) if s <= xi < e][0]
            w = min(xi - rr[0], rr[1] - 1 - xi) + 0.5   # half-width on the side with no neighbour
            ys.append(y)
            ws.append(w)
        ys, ws = np.array(ys, float), np.array(ws, float)
        # w^2 = r^2 - (y - yc)^2  =>  w^2 + y^2 = 2 yc y + (r^2 - yc^2)
        A = np.c_[ys, np.ones_like(ys)]
        coef, *_ = np.linalg.lstsq(A, ws ** 2 + ys ** 2, rcond=None)
        yc = coef[0] / 2
        r = np.sqrt(coef[1] + yc ** 2)
        fit_gap = np.abs(np.sqrt(ws ** 2 + (ys - yc) ** 2) - r).max()   # radial distance, pixels
        cut = "top frame" if ys.min() <= top + 3 else ("x axis" if ys.max() >= bottom_axis - 3 else "")
        out.append(dict(order=k + 1, group=GROUPS[k], name=NAMES[k], score=ya * yc + yb,
                        diameter_px=2 * r, centre_x_px=xt, centre_y_px=yc, rows_used=len(ys),
                        largest_fit_gap_px=fit_gap, cut_by=cut))

    with open(os.path.join(a.outdir, "fig9.csv"), "w", newline="") as f:
        f.write("# Figure 9, PDF page %d, read from the embedded raster by read_fig9.py. Approximate: about "
                "0.002 on the score scale. Names typed from the rendered page.\n" % a.page)
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        for o in out:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in o.items()})

    print(f"image {pix.width} x {pix.height}; frame rows {top} to {bottom}, left side column {left}")
    print(f"y ticks (rows, bottom first): {[round(t, 1) for t in ytick]}; spacing {spacing.round(1).tolist()}; "
          f"largest calibration residual {yres:.5f}")
    for o in out:
        print(f"{o['order']:2d} {o['group']:11s} {o['score']:.3f}  d={o['diameter_px']:.0f}px  "
              f"fit gap {o['largest_fit_gap_px']:.1f}px  {o['cut_by']:9s} {o['name']}")
    tol = 0.003  # reading error on the score scale
    bad = [(out[g * 5 + i]["name"], out[g * 5 + i + 1]["name"], out[g * 5 + i + 1]["score"] - out[g * 5 + i]["score"])
           for g in range(3) for i in range(4) if out[g * 5 + i]["score"] < out[g * 5 + i + 1]["score"]]
    print("check: scores fall (or tie) left to right within each group of five:",
          "yes, strictly" if not bad else
          ("yes, within reading error (%.3f); rises: " % tol if all(d <= tol for *_, d in bad) else "NO; rises: ")
          + "; ".join(f"{a} to {b} +{d:.4f}" for a, b, d in bad))
    print(f"check: top bubble ({out[0]['name']}) at {out[0]['score']:.3f} (plan: near 0.62)")


if __name__ == "__main__":
    main()
