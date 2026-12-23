"""Intracellular antigen stains (4 Nov), antibody titration (10 Nov) and NY-ESO-1 stain (26 Nov),
redrawn from raw FCS files with the scatter gates of the FlowJo workspaces.

Usage:  python stain_flow_figures.py [DATA_FOLDER] [OUT_FOLDER]
Defaults: DATA_FOLDER = ../DATA next to this script's folder, OUT_FOLDER = this script's folder.
Writes: intracellular_stain_4nov.pdf, antibody_titration_10nov.pdf, nyeso_stain_26nov.pdf, stain_summary.csv
Needs numpy, pandas, scipy, matplotlib, flowutils.

All gates come from the FlowJo workspaces: FlowAI (4 Nov only; its FlowAI files sit in the workspace's
FlowAI folder), cells, single cells and, in the 4 Nov and 26 Nov figures, each sample's own quadrant gate on
antibody against mCherry, with FlowJo's quadrant percentages (4 Nov), or one NY-ESO-1 gate at the 99th
percentile of the stained FM3 WT cells (26 Nov). In the 4 Nov figure each cell line's axis ranges are shifted so
that its gate crosses at the same point of the panel. stain_summary.csv adds the median antibody
signal of each sample as a multiple of the unstained sample of the same cell line. The titration figure
uses one mCherry threshold (511) for every well, because the workspace's quadrant gates differ between wells.
"""
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import flowutils.transforms as FT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MPath
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "DATA"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE

COL = {"FM3": "#0072B2", "FM93/2": "#B97A00", "A375": "#00795A"}
GREY = "#A6A6A6"
BOX = dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.8)


# ------------------------------------------------------------------ FCS / workspace
def strip(t):
    return t.split("}")[-1]


def attr(el, name):
    for k, v in el.attrib.items():
        if k.split("}")[-1] == name:
            return v


def read_fcs(path):
    b = open(path, "rb").read()
    ts, te, ds, de = [int(b[i:i + 8]) for i in (10, 18, 26, 34)]
    txt = b[ts:te + 1].decode("latin1")
    parts = txt[1:].split(txt[0])
    kw = {parts[i].upper(): parts[i + 1] for i in range(0, len(parts) - 1, 2)}
    if ds == 0:
        ds, de = int(kw["$BEGINDATA"]), int(kw["$ENDDATA"])
    n, tot = int(kw["$PAR"]), int(kw["$TOT"])
    endian = "<" if kw["$BYTEORD"].startswith("1,2") else ">"
    arr = np.frombuffer(b[ds:de + 1], dtype=endian + "f4", count=n * tot).reshape(tot, n)
    return pd.DataFrame(arr.astype(float), columns=[kw[f"$P{i}N"] for i in range(1, n + 1)])


def parse_gate(pop):
    gs = [c for c in pop if strip(c.tag) == "Gate"]
    if not gs:
        return None
    ge = list(gs[0])[0]
    out = {"type": strip(ge.tag), "dims": []}
    for d in ge:
        if strip(d.tag) == "dimension":
            nm = [attr(x, "name") for x in d if strip(x.tag) == "fcs-dimension"][0]
            out["dims"].append((nm, attr(d, "min"), attr(d, "max")))
    if out["type"] == "PolygonGate":
        out["verts"] = [[float(attr(c, "value")) for c in v] for v in ge if strip(v.tag) == "vertex"]
    if out["type"] == "EllipsoidGate":
        out["foci"] = [[float(attr(c, "value")) for c in v] for v in [e for e in ge if strip(e.tag) == "foci"][0]]
        out["edge"] = [[float(attr(c, "value")) for c in v] for v in [e for e in ge if strip(e.tag) == "edge"][0]]
    return out


class Workspace:
    """Spillover matrices, each sample's matrix name and its gate tree."""
    def __init__(self, wsp):
        root = ET.parse(wsp).getroot()
        self.mats, self.samples, self.comp_of = {}, {}, {}
        for m in root.iter():
            if strip(m.tag) == "spilloverMatrix" and attr(m, "name"):
                self.mats.setdefault(attr(m, "name"), {attr(sp, "parameter"): {
                    attr(c, "parameter"): float(attr(c, "value")) for c in sp if strip(c.tag) == "coefficient"}
                    for sp in m if strip(sp.tag) == "spillover"})
        for s in root.iter():
            if strip(s.tag) != "Sample":
                continue
            ds = [c for c in s if strip(c.tag) == "DataSet"]
            if not ds:
                continue
            fn = urllib.parse.unquote(attr(ds[0], "uri")).split("/")[-1]
            sm = [c for c in s if strip(c.tag) == "spilloverMatrix"]
            self.comp_of[fn] = attr(sm[0], "name") if sm else None
            pops = []

            def walk(node, path):
                for ch in node:
                    if strip(ch.tag) == "Subpopulations":
                        for pop in ch:
                            if strip(pop.tag) == "Population":
                                p = path + [pop.get("name")]
                                pops.append(("/".join(p), int(pop.get("count")), parse_gate(pop)))
                                walk(pop, p)
            walk([c for c in s if strip(c.tag) == "SampleNode"][0], [])
            self.samples[fn] = pops

    def singlets(self, path, ai=None):
        """Compensated single cells of one FCS file, gated with the workspace's scatter gates and,
        when its FlowAI file 'ai' is given, with the workspace's FlowAI gate as well."""
        fn = path.name
        df = read_fcs(path)
        if ai is not None:
            df["FlowAI"] = pd.read_csv(ai)["FlowAI"].values
        M = self.mats[self.comp_of[fn]]
        ch = [c for c in M if c in df.columns]
        comp = df[ch].values @ np.linalg.inv(np.array([[M[a][b] for b in ch] for a in ch]))
        for i, c in enumerate(ch):
            df["Comp-" + c] = comp[:, i]
        masks = {}
        for p, _, g in self.samples[fn]:
            if g is None:
                continue
            dims = [d[0] for d in g["dims"]]
            if any("Comp-" in d or d in ch for d in dims) or ("FlowAI" in dims and ai is None):
                continue
            if ai is None:
                p = p.replace("FlowAIGoodEvents/", "")
            parent = "/".join(p.split("/")[:-1])
            masks[p] = (masks[parent] if parent else np.ones(len(df), bool)) & in_gate(df, g)
        key = [k for k in masks if k.lower().endswith("single cells/single cells")][0]
        return df[masks[key]]

    def quadrants(self, fn, ab_key):
        """The sample's own FlowJo quadrant gates on antibody (channel name containing ab_key) against
        mCherry, directly below single cells: both thresholds and each quadrant's % of single cells
        (FlowJo's counts). Keys: antibody sign + mCherry sign, e.g. '+-' = antibody+ mCherry-."""
        pops = self.samples[fn]
        sp, sn = [(p, n) for p, n, g in pops if p.lower().endswith("single cells/single cells")][0]
        ab_thr = mc_thr = None
        pct = {}
        for p, n, g in pops:
            if g is None or g["type"] != "RectangleGate" or "/".join(p.split("/")[:-1]) != sp:
                continue
            d = {x[0]: (x[1], x[2]) for x in g["dims"]}
            a = [k for k in d if ab_key in k]
            m = [k for k in d if "PE-CF594" in k]
            if not a or not m:
                continue
            (alo, ahi), (mlo, mhi) = d[a[0]], d[m[0]]
            ab_thr, mc_thr = float(alo or ahi), float(mlo or mhi)
            pct[("+" if alo else "-") + ("+" if mlo else "-")] = 100 * n / sn
        return ab_thr, mc_thr, pct, sn


def in_gate(df, g):
    d = [x[0] for x in g["dims"]]
    if g["type"] == "RectangleGate":
        m = np.ones(len(df), bool)
        for nm, lo, hi in g["dims"]:
            if lo is not None:
                m &= df[nm].values >= float(lo)
            if hi is not None:
                m &= df[nm].values < float(hi)
        return m
    if g["type"] == "PolygonGate":
        return MPath(np.array(g["verts"])).contains_points(np.c_[df[d[0]].values, df[d[1]].values])
    if g["type"] == "EllipsoidGate":   # FlowJo stores ellipses in 256-channel display units
        xy = np.c_[df[d[0]].values, df[d[1]].values] / 1024.0
        f, e = np.array(g["foci"]), np.array(g["edge"])
        return np.linalg.norm(xy - f[0], axis=1) + np.linalg.norm(xy - f[1], axis=1) <= np.linalg.norm(e[0] - e[1])
    raise ValueError(g["type"])


def L(v):
    """Logicle display approximating FlowJo's biexponential scale (T 262144, M 4.42, W 0.5)."""
    return FT.logicle(np.asarray(v, float).reshape(-1, 1), [0], t=262144, m=4.42, w=0.5, a=0).ravel()


XLO, XHI = L([-600])[0], 1.0
TICKS, TICKL = L([0, 1e3, 1e4, 1e5]), ["0", "10$^3$", "10$^4$", "10$^5$"]


def contour_outliers(ax, x, y, xr, yr, color, nbins=180, sigma=2.0, step=0.05, outer=0.02, lw=0.45, dots=True):
    """FlowJo-style 'contour with outliers': equal-probability contours on the display scale
    (each line encloses a further 5 % of events), events outside the 98 % line as dots."""
    H, xe, ye = np.histogram2d(x, y, bins=nbins, range=[xr, yr])
    Hs = gaussian_filter(H, sigma)
    flat = np.sort(Hs.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    probs = np.r_[np.arange(step, 1.0 - outer + 1e-9, step), 1.0 - outer]
    levels = np.unique([flat[min(np.searchsorted(cum, p), len(flat) - 1)] for p in probs])
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    ax.contour(xc, yc, Hs.T, levels=levels, colors=[color], linewidths=lw)
    if dots:
        ix = np.clip(np.digitize(x, xe) - 1, 0, nbins - 1)
        iy = np.clip(np.digitize(y, ye) - 1, 0, nbins - 1)
        out = Hs[ix, iy] < levels[0]
        ax.scatter(x[out], y[out], s=0.6, color=color, linewidths=0, rasterized=True)


def boxed(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
    ax.tick_params(length=2, pad=1.5)


plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "xtick.direction": "out",
                     "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
summary = []


YLO_M = L([-1500])[0]
QPOS = {"-+": (0.03, 0.97, "left", "top"), "++": (0.97, 0.97, "right", "top"),
        "--": (0.03, 0.03, "left", "bottom"), "+-": (0.97, 0.03, "right", "bottom")}
QUAD_COLS = {"-+": "pct_ab_neg_mcherry_pos", "++": "pct_ab_pos_mcherry_pos",
             "--": "pct_ab_neg_mcherry_neg", "+-": "pct_ab_pos_mcherry_neg"}


TICK_CAND = [(0, "0"), (1e2, ""), (1e3, "10$^3$"), (1e4, ""), (1e5, "10$^5$")]


def log_ticks(lo, hi):
    vals = [(L([v])[0], lab) for v, lab in TICK_CAND]
    vals = [(t, lab) for t, lab in vals if lo + 0.04 <= t <= hi]   # skip a tick that would sit on the spine
    return [t for t, _ in vals], [lab for _, lab in vals]


def quad_panel(ax, sc, chan, ab_thr, mc_thr, pct, color, xlim=(XLO, XHI), ylim=None):
    """Antibody against mCherry with the sample's FlowJo quadrant gate and its percentages: equal-probability
    contours of all single cells in the cell line's colour, with the events outside the outermost line as dots.
    Returns the largest gap between FlowJo's % and the % of the events drawn."""
    ylim = ylim or (YLO_M, 1.14)
    x, y = L(sc[chan]), L(sc[MCH])
    gx, gy = L([ab_thr])[0], L([mc_thr])[0]
    H, xe, ye = np.histogram2d(x, y, bins=180, range=[xlim, ylim])
    Hs = gaussian_filter(H, 2.0)
    flat = np.sort(Hs.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    probs = np.r_[np.arange(0.05, 0.98 + 1e-9, 0.05), 0.98]
    levels = np.unique([flat[min(np.searchsorted(cum, q), len(flat) - 1)] for q in probs])
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    ax.contour(xc, yc, Hs.T, levels=levels, colors=[color], linewidths=0.45)
    ix = np.clip(np.digitize(x, xe) - 1, 0, len(xc) - 1)
    iy = np.clip(np.digitize(y, ye) - 1, 0, len(yc) - 1)
    out = Hs[ix, iy] < levels[0]
    ax.scatter(x[out], y[out], s=0.6, color=color, linewidths=0, rasterized=True)
    ax.axvline(gx, color="black", lw=0.7)
    ax.axhline(gy, color="black", lw=0.7)
    gap = 0.0
    for q, (tx, ty, ha, va) in QPOS.items():
        ax.text(tx, ty, f"{pct[q]:.1f}", transform=ax.transAxes, ha=ha, va=va, fontsize=7, bbox=BOX, zorder=5)
        a = sc[chan].values >= ab_thr if q[0] == "+" else sc[chan].values < ab_thr
        m = sc[MCH].values >= mc_thr if q[1] == "+" else sc[MCH].values < mc_thr
        gap = max(gap, abs(100 * np.mean(a & m) - pct[q]))
    boxed(ax)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(log_ticks(*xlim)[0])
    ax.set_xticklabels(log_ticks(*xlim)[1])
    ax.set_yticks(log_ticks(*ylim)[0])
    ax.set_yticklabels(log_ticks(*ylim)[1])
    return gap


def stain_row(exp, ab, dil, ln, st, fname, sc, u, chan, pct, sn):
    row = {"experiment": exp, "antibody": ab, "dilution": dil, "cell_line": ln, "sample": st, "file": fname,
           "n_single_cells_flowjo": sn}
    row.update({QUAD_COLS[q]: round(v, 1) for q, v in pct.items()})
    row["pct_antibody_pos"] = round(pct["++"] + pct["+-"], 1)
    row["median_fold_over_unstained"] = round(np.median(sc[chan]) / np.median(u[chan]), 2)
    return row


MCH = "Comp-PE-CF594-A"


# =========================================================================== 4 November
# Methods: intracellular_stain_4nov.pdf
# 1. Round 1 KO pools and unedited (WT) FM3, FM93/2 and A375, fixed, permeabilised and stained intracellularly (4 Nov) with anti-gp100 or anti-PRAME (Alexa Fluor 647, 1:500) or anti-NY-ESO-1 (FITC, 1:200); one well each.
# 2. Compensated with the workspace matrix; gated with the FlowAI, cells and single-cell gates of Flow_jo_intra_stain_05-Nov-2026.wsp.
# 3. Antibody signal against mCherry on logicle scales, as equal-probability contours (5 % per line) of all single cells, outliers as dots.
# 4. Lines: the quadrant gate set in FlowJo for each cell line; numbers: FlowJo's % of single cells in each quadrant.
# 5. Each cell line's axis ranges are shifted so that its gate crosses at the same point of the panel; all ranges have the same width on the display scale.
B4 = DATA / "041026_CC17_Intra_stain"
AI4 = B4 / "Flow_jo_intra_stain_05-Nov-2026" / "FlowAI"
W4 = Workspace(DATA / "Flow_jo_intra_stain_05-Nov-2026.wsp")
LINES4 = {"FM3": ("D", "A", "Specimen_001_FM3_unstained.fcs", "FM3"),
          "FM93/2": ("E", "B", "Specimen_001_FM93,2f,2_unstained.fcs", "FM93,2f,2"),
          "A375": ("F", "C", "Specimen_001_A375_unstained.fcs", "A375")}
ROWS4 = [("gp100", "1:500", 5, "Comp-Alexa Fluor 647-A", "Alexa Fluor 647"),
         ("PRAME", "1:500", 1, "Comp-Alexa Fluor 647-A", "Alexa Fluor 647"),
         ("NY-ESO-1", "1:200", 3, "Comp-FITC-A", "FITC")]


def well4(line, wt, col):
    r_wt, r_ko, _, stem = LINES4[line]
    r = r_wt if wt else r_ko
    name = f"{stem} WT_{r}{col}_{r}0{col}.fcs" if wt else f"{stem}_{r}{col}_{r}0{col}.fcs"
    return B4 / "96 Well - V bottom" / name


def ai4(path):
    hits = sorted(AI4.glob(path.name[:-4].replace(" ", "_") + ".flowAI.*.csv"))
    if not hits:
        print("no FlowAI file for", path.name, "- FlowAI gate not applied")
    return hits[0] if hits else None


def singlets4(path):
    return W4.singlets(path, ai4(path))


unst4 = {ln: singlets4(B4 / v[2]) for ln, v in LINES4.items()}
cols4 = [(ln, wt) for ln in LINES4 for wt in (True, False)]
# Each panel's axis window is placed around its own gate, so every gate crosses at the same point of its panel.
# All windows have the same width on the display scale, chosen to hold every event of every panel.
GATE_LEFT, GATE_RIGHT, GATE_DOWN, GATE_UP = 0.32, 0.52, 0.37, 0.62
gaps, wins = [], {}
fig = plt.figure(figsize=(6.3, 4.35))
gs = fig.add_gridspec(4, 8, width_ratios=[1, 1, 0.3, 1, 1, 0.3, 1, 1], height_ratios=[1, 1, 0.3, 1],
                      wspace=0.07, hspace=0.1)
GCOL, GROW = [0, 1, 3, 4, 6, 7], [0, 1, 3]
for ri, (ab, dil, col, chan, fl) in enumerate(ROWS4):
    for ci, (ln, wt) in enumerate(cols4):
        ax = fig.add_subplot(gs[GROW[ri], GCOL[ci]])
        path = well4(ln, wt, col)
        sc, u = singlets4(path), unst4[ln]
        ab_thr, mc_thr, pct, sn = W4.quadrants(path.name, fl)
        gx, gy = L([ab_thr])[0], L([mc_thr])[0]
        xlim, ylim = (gx - GATE_LEFT, gx + GATE_RIGHT), (gy - GATE_DOWN, gy + GATE_UP)
        x_, y_ = L(sc[chan]), L(sc[MCH])
        assert x_.min() > xlim[0] and x_.max() < xlim[1] and y_.min() > ylim[0] and y_.max() < ylim[1], path.name
        wins[(ri, ci)] = (round(gx, 6), round(gy, 6))
        gaps.append(quad_panel(ax, sc, chan, ab_thr, mc_thr, pct, COL[ln], xlim, ylim))
        summary.append(stain_row("4 Nov stain", ab, dil, ln, "WT" if wt else "KO", path.name, sc, u, chan, pct, sn))
        # tick labels only where the window differs from the neighbour that already shows them
        if ci % 2 == 1 and wins[(ri, ci - 1)][1] == wins[(ri, ci)][1]:
            ax.tick_params(labelleft=False)
        if ri == 0:
            ax.tick_params(labelbottom=False)
            ax.set_title(f"{ln} {'WT' if wt else 'KO'}", color=COL[ln], pad=3, fontweight="bold")
        if ci == 5:
            ax.text(1.06, 0.5, f"{ab}\n{dil}", transform=ax.transAxes, rotation=270, ha="left", va="center",
                    fontsize=8, fontweight="bold", linespacing=1.1)
        if ci == 0 and ri == 1:
            ax.set_ylabel("mCherry (PE-CF594)")
# rows 0 and 1 use the same gates in every column, so row 0 can leave its x labels to row 1
assert all(wins[(0, c)][0] == wins[(1, c)][0] for c in range(6))
for ab, dil, col, chan, fl in (("gp100", "1:5000", 6, "Comp-Alexa Fluor 647-A", "Alexa Fluor 647"),
                               ("PRAME", "1:5000", 2, "Comp-Alexa Fluor 647-A", "Alexa Fluor 647")):
    for ln, wt in cols4:
        path = well4(ln, wt, col)
        ab_thr, mc_thr, pct, sn = W4.quadrants(path.name, fl)
        summary.append(stain_row("4 Nov stain", ab, dil, ln, "WT" if wt else "KO", path.name, singlets4(path),
                                 unst4[ln], chan, pct, sn))
fig.text(0.5, 0.03, "Antibody signal (Alexa Fluor 647 for gp100 and PRAME; FITC for NY-ESO-1)", ha="center", va="top", fontsize=8)
fig.savefig(OUT / "intracellular_stain_4nov.pdf")
FIG_4NOV = fig
print(f"4 Nov: largest gap between FlowJo's quadrant % and the events drawn: {max(gaps):.2f} percentage points")


# =========================================================================== 10 November
# Methods: antibody_titration_10nov.pdf
# 1. Anti-gp100 and anti-PRAME (Alexa Fluor 647) titrated 1:100-1:12800 on FM3 WT, A375 WT and the FM3 PRAME KO pool (one well per dilution; the protocol lists 1:50-1:6400, the dilutions used were one step further), with 50,000 mCherry- HEK 293T cells added to every well.
# 2. Compensated with the workspace matrix; gated with the FlowAI, cells and single-cell gates of 16-Nov-2026_DATABEHANDLING.wsp; melanoma cells = mCherry+ (compensated mCherry above 511), the rest mCherry-.
# 3. a: antibody signal on a logicle scale, one column per well after an unstained column (unstained melanoma cells and the separate unstained HEK 293T sample); mCherry- cells (grey) drawn first, mCherry+ melanoma cells (cell-line colour) on top; 2,500 random events of each, horizontal position random within the column; shade = density along the signal axis.
# 4. b: staining index = (median of the mCherry+ melanoma cells - median of the HEK 293T cells) / (2 x robust SD of the HEK 293T cells), robust SD = half the distance between the 15.87th and 84.13th percentiles (Maecker et al. 2004).
# 5. The HEK 293T cells for b come from the A375 well of the same antibody and dilution, because the mCherry- gate of the FM3 wells also holds FM3 cells with little mCherry; A375 has almost none.
BT = DATA / "111126_CC17_intra_titer"
AIT = BT / "16-Nov-2026_DATABEHANDLING" / "FlowAI"
WT_ = Workspace(BT / "16-Nov-2026_DATABEHANDLING.wsp")
AF, MCH_THR = "Comp-Alexa Fluor 647-A", 511.15
DIL = {"A": 100, "B": 200, "C": 400, "D": 800, "E": 1600, "F": 3200, "G": 6400, "H": 12800}   # wells A-H as used (not as in the protocol)
STRIPS = [("gp100", "FM3", "WT", 1, "Specimen_001_Fm3 unstained.fcs"),
          ("gp100", "A375", "WT", 2, "Specimen_001_A375 WT unstained.fcs"),
          ("PRAME", "FM3", "WT", 4, "Specimen_001_Fm3 unstained.fcs"),
          ("PRAME", "A375", "WT", 5, "Specimen_001_A375 WT unstained.fcs"),
          ("PRAME", "FM3", "PRAME KO", 6, "Specimen_001_FM3 PRAM KO unstained.fcs")]
NEG_COL = {"gp100": 2, "PRAME": 5}          # A375 wells: their mCherry- cells are almost only HEK 293T cells
EXPECT = {("gp100", "FM3"): "+", ("gp100", "A375"): "-", ("PRAME", "FM3"): "+", ("PRAME", "A375"): "+"}


def ai_t(fn):
    hits = sorted(AIT.glob(fn[:-4].replace(" ", "_") + ".flowAI.*.csv"))
    if not hits:
        print("no FlowAI file for", fn, "- FlowAI gate not applied")
    return hits[0] if hits else None


_tcache = {}


def tit_cells(fn, plate=True):
    if fn not in _tcache:
        _tcache[fn] = WT_.singlets((BT / "96 Well - V bottom" / fn) if plate else (BT / fn), ai_t(fn))
    return _tcache[fn]


def well_t(row, col):
    return tit_cells(f"SAMPLES_{row}{col}_{row}0{col}.fcs")


def rsd(v):
    p16, p84 = np.percentile(v, [15.87, 84.13])
    return (p84 - p16) / 2


tit, checks = [], []
for ab, ln, st, col, unst in STRIPS:
    for row, d in DIL.items():
        sc, ref = well_t(row, col), well_t(row, NEG_COL[ab])
        pos = sc.loc[sc[MCH] > MCH_THR, AF].values
        hek = ref.loc[ref[MCH] <= MCH_THR, AF].values
        si = (np.median(pos) - np.median(hek)) / (2 * rsd(hek))
        tit.append(dict(antibody=ab, cell_line=ln, status=st, dilution=d, SI=si))
        if col != NEG_COL[ab] and ab == "gp100":
            # mCherry- cells with low side scatter are mostly HEK 293T cells: compare them between this well and the A375 well
            small = [np.median(w.loc[(w[MCH] <= MCH_THR) & (w["SSC-A"] < 50000), AF]) for w in (sc, ref)]
            checks.append(small[0] / small[1])
        summary.append({"experiment": "10 Nov titration", "antibody": ab, "dilution": f"1:{d}", "cell_line": ln,
                        "sample": st, "file": f"SAMPLES_{row}{col}_{row}0{col}.fcs", "n_single_cells": len(sc),
                        "n_melanoma_mcherry_pos": len(pos), "median_melanoma": round(float(np.median(pos)), 1),
                        "n_hek_a375_well": len(hek), "median_hek": round(float(np.median(hek)), 1),
                        "rsd_hek": round(float(rsd(hek)), 1), "staining_index": round(float(si), 2)})
tit = pd.DataFrame(tit)
print(f"gp100, FM3 wells: small mCherry- cells, median relative to the same cells in the A375 well: "
      f"{min(checks):.2f}-{max(checks):.2f}")

HW, NMAX = 0.36, 2500     # half-width of a column, events shown per population
YLO_T = L([-400])[0]
GREY_D, GREY_L = "#6B6B6B", "#DCDCDC"
rng = np.random.default_rng(1)


def tint(c, f=0.78):
    r, g_, b = matplotlib.colors.to_rgb(c)
    return (r + (1 - r) * f, g_ + (1 - g_) * f, b + (1 - b) * f)


def cloud(ax, y, xc, light, dark, alpha=1.0):
    y = np.asarray(y)
    if len(y) > NMAX:
        y = rng.choice(y, NMAX, replace=False)
    x = xc + rng.uniform(-HW, HW, len(y))
    h, e = np.histogram(y, bins=160, range=(YLO_T, 1.0))
    h = gaussian_filter(h.astype(float), 2.5)
    dens = h[np.clip(np.digitize(y, e) - 1, 0, 159)] / max(h.max(), 1e-9)
    o = np.argsort(dens)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", [light, dark])
    ax.scatter(x[o], y[o], c=dens[o], cmap=cmap, vmin=0, vmax=1, s=0.35, linewidths=0, alpha=alpha, rasterized=True)


hek_unst = tit_cells("Specimen_001_Hek unstained.fcs", plate=False)
fig = plt.figure(figsize=(6.3, 6.3))
outer = fig.add_gridspec(2, 1, height_ratios=[2.5, 1.25], hspace=0.5)
ga = outer[0].subgridspec(2, 3, hspace=0.16, wspace=0.1)
gb = outer[1].subgridspec(1, 2, wspace=0.28)
POS = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
XLAB = ["unst."] + [f"1:{d}" for d in DIL.values()]
for k, (ab, ln, st, col, unst) in enumerate(STRIPS):
    r, c = POS[k]
    ax = fig.add_subplot(ga[r, c])
    u = tit_cells(unst, plate=False)
    cols_data = [(hek_unst.loc[hek_unst[MCH] <= MCH_THR, AF], u.loc[u[MCH] > MCH_THR, AF])]
    for row in DIL:
        w = well_t(row, col)
        cols_data.append((w.loc[w[MCH] <= MCH_THR, AF], w.loc[w[MCH] > MCH_THR, AF]))
    for i, (neg, pos) in enumerate(cols_data):
        cloud(ax, L(neg), i, GREY_L, GREY_D)
        cloud(ax, L(pos), i, tint(COL[ln]), COL[ln], alpha=0.85)
    boxed(ax)
    ax.set_xlim(-0.6, 8.6)
    ax.set_ylim(YLO_T, 1.0)
    ax.set_yticks(TICKS)
    ax.set_yticklabels(TICKL if c == 0 else [])
    ax.set_xticks(range(9))
    ax.set_xticklabels(XLAB if r == 1 else [], rotation=90)
    ax.tick_params(axis="x", length=2)
    ax.set_title(f"{ln} {st}", color=COL[ln], pad=3, fontweight="bold")
    if c == 0:
        ax.set_ylabel(f"{ab} antibody\n(Alexa Fluor 647)", linespacing=1.1)
    if k == 0:
        ax.text(-0.42, 1.1, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")
lg = fig.add_subplot(ga[0, 2])
lg.axis("off")
lg.legend(handles=[Patch(facecolor=GREY_D, label="mCherry$^{-}$ cells (HEK 293T, gp100$^{-}$)"),
                   Patch(facecolor=COL["FM3"], label="FM3, mCherry$^{+}$"),
                   Patch(facecolor=COL["A375"], label="A375 (gp100$^{-}$), mCherry$^{+}$")],
          loc="upper left", bbox_to_anchor=(0.04, 0.98), handlelength=1.2, borderaxespad=0, labelspacing=0.5)
lg.text(0.04, 0.3, "Each column is one well;\nmCherry$^{+}$ cells drawn\non top of mCherry$^{-}$ cells",
        transform=lg.transAxes, ha="left", va="top", fontsize=7, linespacing=1.2)
for j, ab in enumerate(["gp100", "PRAME"]):
    ax = fig.add_subplot(gb[0, j])
    for (ln, st), g in tit[tit.antibody == ab].groupby(["cell_line", "status"], sort=False):
        ko = st != "WT"
        ax.plot(g.dilution, g.SI, color=COL[ln], ls="--" if ko else "-", lw=1.0, marker="o", ms=3.5,
                mfc="white" if ko else COL[ln], mec=COL[ln], mew=0.9,
                label=f"{ln} {st}" + ("" if ko else f" ({ab}$^{{{EXPECT[(ab, ln)]}}}$)"))
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(DIL.values()))
    ax.set_xticklabels([f"1:{d}" for d in DIL.values()], rotation=45, ha="right")
    ax.minorticks_off()
    ax.set_ylim(-1.5, 12.5)
    ax.set_yticks([0, 4, 8, 12])
    ax.set_title(f"{ab} antibody", loc="left", pad=3, fontsize=8)
    ax.set_xlabel("Antibody dilution")
    if j == 0:
        ax.set_ylabel("Staining index\n(melanoma vs HEK 293T)", linespacing=1.1)
        ax.text(-0.3, 1.12, "b", transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax.legend(loc="upper right", handlelength=2.2, borderaxespad=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.savefig(OUT / "antibody_titration_10nov.pdf")
FIG_TITER = fig


# =========================================================================== 26 November
# Methods: nyeso_stain_26nov.pdf
# 1. Round 2 FM3 and FM93/2 KO pools and unedited (WT) cells stained intracellularly with anti-NY-ESO-1 (PE, 1:20), each with an unstained sample; one well each.
# 2. Compensated with the workspace matrix; gated with the scatter and single-cell gates of 27-Nov-NY-ESO-STAIN.wsp (no FlowAI step in this workspace). The workspace's quadrant gates (NY-ESO-1 against mCherry) are not used: no HEK cells were added, and the mCherry line cut through the FM3 population.
# 3. NY-ESO-1 signal on a logicle scale against side scatter, as equal-probability contours (5 % per line) with outliers as dots.
# 4. Gate (dashed line): the 99th percentile of the stained FM3 WT cells, the expected NY-ESO-1-negative line stained with the same antibody; numbers: % of single cells left and right of it.
BN = DATA / "271126_NY-eso-ko-save"
WN = Workspace(BN / "27-Nov-NY-ESO-STAIN.wsp")
NY = [("FM3", "WT", "Specimen_001_FM3 WT.fcs", "Specimen_001_FM3 WT unstained.fcs"),
      ("FM3", "KO", "Specimen_001_FM3 KO.fcs", "Specimen_001_FM3 KO unstained.fcs"),
      ("FM93/2", "WT", "Specimen_001_FM93,2f,2 WT.fcs", "Specimen_001_FM93 WT unstained.fcs"),
      ("FM93/2", "KO", "Specimen_001_FM93,2f,2 KO.fcs", "Specimen_001_FM93,2f,2 KO unstained.fcs")]
PE = "Comp-PE-A"
ny_cells = {fs: WN.singlets(BN / fs) for _, _, fs, _ in NY}
NY_GATE = float(np.percentile(ny_cells["Specimen_001_FM3 WT.fcs"][PE], 99))
print(f"26 Nov: NY-ESO-1 gate (99th percentile of stained FM3 WT) = {NY_GATE:.0f}")
fig, axs = plt.subplots(1, 4, figsize=(6.3, 1.9), sharey=True, gridspec_kw=dict(wspace=0.07))
for i, (ln, st, fs, fu) in enumerate(NY):
    ax = axs[i]
    sc, u = ny_cells[fs], WN.singlets(BN / fu)
    contour_outliers(ax, L(sc[PE]), sc["SSC-A"].values / 1e3, (XLO, XHI), (0, 250), COL[ln])
    ax.axvline(L([NY_GATE])[0], color="black", lw=0.7, ls="--")
    pos = 100 * np.mean(sc[PE].values > NY_GATE)
    ax.text(0.03, 0.96, f"{100 - pos:.1f}", transform=ax.transAxes, ha="left", va="top", fontsize=7, bbox=BOX, zorder=5)
    ax.text(0.97, 0.96, f"{pos:.1f}", transform=ax.transAxes, ha="right", va="top", fontsize=7, bbox=BOX, zorder=5)
    summary.append({"experiment": "26 Nov NY-ESO-1 stain", "antibody": "NY-ESO-1", "dilution": "1:20", "cell_line": ln,
                    "sample": st, "file": fs, "n_single_cells": len(sc), "pct_antibody_pos": round(pos, 1),
                    "median_fold_over_unstained": round(float(np.median(sc[PE]) / np.median(u[PE])), 2)})
    boxed(ax)
    ax.set_xlim(XLO, XHI)
    ax.set_ylim(0, 250)
    ax.set_xticks(TICKS)
    ax.set_xticklabels(TICKL)
    ax.set_yticks([0, 100, 200])
    ax.set_title(f"{ln} {st}", color=COL[ln], pad=3, fontweight="bold")
    if i == 0:
        ax.set_ylabel("SSC-A (×10$^3$)")
fig.text(0.5, -0.06, "NY-ESO-1 (PE)", ha="center", va="top", fontsize=8)
fig.savefig(OUT / "nyeso_stain_26nov.pdf")
FIG_NY = fig

pd.DataFrame(summary).to_csv(OUT / "stain_summary.csv", index=False)
